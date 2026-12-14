# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import builtins
import contextlib
import ctypes
import enum
import functools
import hashlib
import inspect
import itertools
import linecache
import math
import os
import re
import struct
import textwrap
import threading
import types
import weakref
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import copy as shallowcopy
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, NamedTuple, get_args, get_origin

import numpy as np

import warp.config
from warp._src.deterministic import DeterministicCodegen, WarpDeterminismError
from warp._src.logger import log_debug, log_warning
from warp._src.types import *
from warp._src.types import (
    _ARRAY_ANNOTATION_MAP,
    _ArrayAnnotationBase,
    _resolve_array_family,
    _validate_array_subclass_descriptor,
)

# used as a globally accessible copy
# of current compile options (block_dim) etc
options = {}

# wp.tid() coordinates are signed 32-bit integers. An extent of 2**31 is
# valid because its largest coordinate is 2**31 - 1.
_TID_MAX_EXTENT = 2**31

# Extraction products shared across Adjoints of one code object, populated
# lazily by Adjoint.__init__ (see _SharedFunctionSource).
# id(code object) -> (weakref to the code object, _SharedFunctionSource).
# Keyed by identity, not equality: equal code objects can have divergent current
# source text (a stale .pyc reused after an in-process file rewrite), so each new
# code object re-extracts through linecache's checkcache refresh (test_reload_references).
_shared_function_sources = {}


def _escape_line_directive_filename(filename: str) -> str:
    """Return ``filename`` escaped for the quoted filename field of a C/CUDA ``#line`` directive."""

    escaped = []
    for c in filename.replace("\\", "/"):
        if c == '"':
            escaped.append('\\"')
        elif c == "\n":
            escaped.append("\\n")
        elif c == "\r":
            escaped.append("\\r")
        elif c == "\t":
            escaped.append("\\t")
        elif ord(c) < 32 or ord(c) == 127:
            # Use fixed-width octal so following filename characters cannot be consumed by the escape.
            escaped.append(f"\\{ord(c):03o}")
        else:
            escaped.append(c)

    return "".join(escaped)


def get_node_name_safe(node):
    """Safely get a string representation of an AST node for error messages.

    This handles different AST node types (Name, Subscript, etc.) without
    raising AttributeError when accessing attributes that may not exist.
    """
    if hasattr(node, "id"):
        return node.id
    elif hasattr(node, "value") and hasattr(node, "slice"):
        # Subscript node like inputs[tid]
        base_name = get_node_name_safe(node.value)
        return f"{base_name}[...]"
    else:
        return f"<{type(node).__name__}>"


class WarpCodegenError(RuntimeError):
    """General error during Warp kernel code generation."""

    def __init__(self, message):
        super().__init__(message)


class WarpCodegenTypeError(TypeError):
    """Type error during Warp kernel code generation."""

    def __init__(self, message):
        super().__init__(message)


class WarpCodegenAttributeError(AttributeError):
    """Attribute error during Warp kernel code generation."""

    def __init__(self, message):
        super().__init__(message)


class WarpCodegenIndexError(IndexError):
    """Index error during Warp kernel code generation."""

    def __init__(self, message):
        super().__init__(message)


class WarpCodegenKeyError(KeyError):
    """Key error during Warp kernel code generation."""

    def __init__(self, message):
        super().__init__(message)


class WarpCodegenValueError(ValueError):
    """Value error during Warp kernel code generation."""

    def __init__(self, message):
        super().__init__(message)


# map operator to function name
builtin_operators: dict[type[ast.AST], str] = {}

# see https://www.ics.uci.edu/~pattis/ICS-31/lectures/opexp.pdf for a
# nice overview of python operators

builtin_operators[ast.Add] = "add"
builtin_operators[ast.Sub] = "sub"
builtin_operators[ast.Mult] = "mul"
builtin_operators[ast.MatMult] = "mul"
builtin_operators[ast.Div] = "div"
builtin_operators[ast.FloorDiv] = "floordiv"
builtin_operators[ast.Pow] = "pow"
builtin_operators[ast.Mod] = "mod"
builtin_operators[ast.UAdd] = "pos"
builtin_operators[ast.USub] = "neg"
builtin_operators[ast.Not] = "unot"

builtin_operators[ast.Gt] = ">"
builtin_operators[ast.Lt] = "<"
builtin_operators[ast.GtE] = ">="
builtin_operators[ast.LtE] = "<="
builtin_operators[ast.Eq] = "=="
builtin_operators[ast.NotEq] = "!="

builtin_operators[ast.BitAnd] = "bit_and"
builtin_operators[ast.BitOr] = "bit_or"
builtin_operators[ast.BitXor] = "bit_xor"
builtin_operators[ast.Invert] = "invert"
builtin_operators[ast.LShift] = "lshift"
builtin_operators[ast.RShift] = "rshift"


def values_check_equal(a, b):
    if isinstance(a, Sequence) and isinstance(b, Sequence):
        if len(a) != len(b):
            return False

        return all(x == y for x, y in zip(a, b, strict=True))

    return a == b


def get_closure_vars(func: Callable) -> dict[str, Any]:
    """Return a dict of the function's closure variables, skipping empty cells."""
    result = {}
    closure = func.__closure__
    if closure is not None:
        for name, cell in zip(func.__code__.co_freevars, closure, strict=True):
            try:
                result[name] = cell.cell_contents
            except ValueError:
                pass
    return result


def resolve_closure_or_global(func: Callable, name: str):
    """Look up *name* in the function's closure variables, falling back to globals."""
    closure_vars = get_closure_vars(func)
    if name in closure_vars:
        return closure_vars[name]
    return func.__globals__.get(name)


def get_annotations(obj: Any) -> Mapping[str, Any]:
    """Same as `inspect.get_annotations()` but always returning un-stringized annotations."""
    return inspect.get_annotations(obj, eval_str=True)


def get_full_arg_spec(func: Callable) -> inspect.FullArgSpec:
    """Same as `inspect.getfullargspec()` but always returning un-stringized annotations."""
    spec = inspect.getfullargspec(func)
    closure_vars = get_closure_vars(func)
    return spec._replace(annotations=inspect.get_annotations(func, eval_str=True, locals=closure_vars))


def struct_instance_repr_recursive(inst: StructInstance, depth: int, use_repr: bool) -> str:
    indent = "\t"

    # handle empty structs
    if len(inst._cls.vars) == 0:
        return f"{inst._cls.key}()"

    lines = []
    lines.append(f"{inst._cls.key}(")

    for field_name, _ in inst._cls.ctype._fields_:
        field_value = getattr(inst, field_name, None)

        if is_struct(field_value):
            field_value = struct_instance_repr_recursive(field_value, depth + 1, use_repr)

        if use_repr:
            lines.append(f"{indent * (depth + 1)}{field_name}={field_value!r},")
        else:
            lines.append(f"{indent * (depth + 1)}{field_name}={field_value!s},")

    lines.append(f"{indent * depth})")
    return "\n".join(lines)


class StructInstance:
    def __init__(self, ctype):
        # maintain a c-types object for the top-level instance the struct
        super().__setattr__("_ctype", ctype)

        # create Python attributes for each of the struct's variables
        for k, cst in type(self)._constructors:
            self.__dict__[k] = cst(ctype)

    def __setattr__(self, name, value):
        try:
            self._setters[name](self, value)
        except KeyError as err:
            raise RuntimeError(f"Trying to set Warp struct attribute that does not exist {name}") from err

    def __ctype__(self):
        return self._ctype

    def __repr__(self):
        return struct_instance_repr_recursive(self, 0, use_repr=True)

    def __str__(self):
        return struct_instance_repr_recursive(self, 0, use_repr=False)

    def assign(self, value):
        """Assigns the values of another struct instance to this one."""
        if not is_struct(value):
            raise RuntimeError(
                f"Trying to assign a non-structure value to a struct attribute with type: {self._cls.key}"
            )

        if self._cls.key is not value._cls.key:
            raise RuntimeError(
                f"Trying to assign a structure of type {value._cls.key} to an attribute of {self._cls.key}"
            )

        # update all nested ctype vars by deep copy
        for n in self._cls.vars:
            setattr(self, n, getattr(value, n))

    def to(self, device):
        """Copies this struct with all array members moved onto the given device.

        Arrays already living on the desired device are referenced as-is, while
        arrays being moved are copied. Fabric array members must already live
        on the requested device because their descriptors reference external
        Fabric storage that Warp cannot move.
        """
        device = warp.get_device(device)
        out = self._cls()
        stack = [(self, out, k, v) for k, v in self._cls.vars.items()]
        while stack:
            src, dst, name, var = stack.pop()
            value = getattr(src, name)
            if matches_array_class(var.type, array):
                # array_t
                setattr(dst, name, value.to(device))
            elif matches_array_class(var.type, indexedarray):
                # indexedarray_t
                # `.to` returns an array if on different device, force to identity indexedarray
                cloned = value.to(device)
                setattr(dst, name, cloned if isinstance(cloned, indexedarray) else indexedarray(cloned))
            elif matches_array_class(var.type, fabricarray):
                if value is not None and value.device is not None and value.device != device:
                    raise ValueError(
                        f"Cannot move struct field '{name}' containing a Warp Fabric array "
                        f"from device {value.device} to {device}"
                    )
                setattr(dst, name, value)
            elif matches_array_class(var.type, indexedfabricarray):
                if value is not None and value.device is not None and value.device != device:
                    raise ValueError(
                        f"Cannot move struct field '{name}' containing a Warp indexed Fabric array "
                        f"from device {value.device} to {device}"
                    )
                setattr(dst, name, value)
            elif isinstance(var.type, Struct):
                # nested struct
                new_struct = var.type()
                setattr(dst, name, new_struct)
                # The call to `setattr()` just above makes a copy of `new_struct`
                # so we need to reference that new instance of the struct.
                new_struct = getattr(dst, name)
                stack.extend((value, new_struct, k, v) for k, v in var.type.vars.items())
            else:
                setattr(dst, name, value)

        return out

    # type description used in numpy structured arrays
    def numpy_dtype(self):
        return self._cls.numpy_dtype()

    # value usable in numpy structured arrays of .numpy_dtype(), e.g. (42, 13.37, [1.0, 2.0, 3.0])
    def numpy_value(self):
        npvalue = []
        for name, var in self._cls.vars.items():
            # get the attribute value
            value = getattr(self._ctype, name)

            if matches_array_class(var.type, array):
                # array_t
                npvalue.append(value.numpy_value())
            elif matches_array_class(var.type, indexedarray):
                # indexedarray_t
                npvalue.append(value.numpy_value())
            elif matches_array_class(var.type, fabricarray):
                # fabricarray_t
                npvalue.append(value.numpy_value())
            elif matches_array_class(var.type, indexedfabricarray):
                # indexedfabricarray_t
                npvalue.append(value.numpy_value())
            elif isinstance(var.type, Struct):
                # nested struct
                npvalue.append(value.numpy_value())
            elif issubclass(var.type, ctypes.Array):
                if len(var.type._shape_) == 1:
                    # vector
                    npvalue.append(list(value))
                else:
                    # matrix
                    npvalue.append([list(row) for row in value])
            else:
                # scalar
                if var.type == warp.float16:
                    npvalue.append(half_bits_to_float(value))
                elif var.type == warp.bfloat16:
                    npvalue.append(bfloat16_bits_to_float(value))
                else:
                    npvalue.append(value)

        return tuple(npvalue)


def _substitute_nodes(root, replacements, ancestors):
    """Return a copy of ``root`` with ``replacements`` (node -> new node) applied.

    Only ``ancestors`` (the nodes on the paths to replaced nodes) are copied;
    every other subtree is aliased from the original, so substituting into a
    shared tree is cheap and never mutates it. Keying by node identity requires
    a proper tree, as produced by ``ast.parse``.
    """

    def rebuild(node):
        new = replacements.get(node)
        if new is not None:
            return new
        if node not in ancestors:
            return node
        fields = {}
        for name, value in ast.iter_fields(node):
            if isinstance(value, list):
                # A loop, not a comprehension: comprehensions add a frame per level before Python 3.12.
                items = []
                for item in value:
                    items.append(rebuild(item) if isinstance(item, ast.AST) else item)
                fields[name] = items
            elif isinstance(value, ast.AST):
                fields[name] = rebuild(value)
            else:
                fields[name] = value
        clone = type(node)(**fields)
        for attr in node._attributes:
            if hasattr(node, attr):
                setattr(clone, attr, getattr(node, attr))
        return clone

    return rebuild(root)


_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def is_valid_cpp_identifier(value: str) -> bool:
    """Return True if ``value`` is a non-empty C++ identifier."""
    return _IDENTIFIER_RE.fullmatch(value) is not None


def _is_tid_call(
    node,
    adj=None,
    local_variables=frozenset(),
    tid_aliases=frozenset(),
    callable_arg_values=None,
) -> bool:
    """Return whether ``node`` semantically calls ``wp.tid()``.

    Args:
        node: AST node to inspect.
        adj: Adjoint whose scope is used to resolve the call. If omitted, only
            direct ``wp.tid()`` and ``warp.tid()`` syntax is recognized.
        local_variables: Names assigned in the function scope.
        tid_aliases: Local names known to reference ``wp.tid()``.
        callable_arg_values: Specialized function targets keyed by callable
            parameter name.
    """
    if not isinstance(node, ast.Call):
        return False

    if adj is None:
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "tid":
            return False

        receiver = node.func.value
        return isinstance(receiver, ast.Name) and receiver.id in ("wp", "warp")

    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
        receiver = adj.resolve_external_reference(node.func.value.id)
        if receiver is warp:
            func = warp._src.context.builtin_functions.get(node.func.attr)
        else:
            func = getattr(receiver, node.func.attr, None)
    elif isinstance(node.func, ast.Name) and node.func.id in local_variables:
        return node.func.id in tid_aliases
    else:
        func = resolve_reference_call_func(adj, node, callable_arg_values)

    return func is warp._src.context.builtin_functions["tid"]


def is_external_constant_params_arg(arg) -> bool:
    """Return True if ``arg`` can be bound from the constant params symbol."""
    return isinstance(arg.type, Struct)


def iter_ast_nodes_of_types(root: ast.AST, *types: type):
    """Like ``(n for n in ast.walk(root) if type(n) in types)`` but faster.

    Inlines ``ast.walk``'s field iteration over a ``deque``, preserving its
    breadth-first order, so it is a drop-in even where order matters. Exact-type
    match; AST node classes are never subclassed in practice.
    """
    todo = deque((root,))
    while todo:
        node = todo.popleft()
        if type(node) in types:
            yield node
        for field in node._fields:
            value = getattr(node, field, None)
            if type(value) is list:
                for child in value:
                    if isinstance(child, ast.AST):
                        todo.append(child)
            elif isinstance(value, ast.AST):
                todo.append(value)


def _uses_tid_call(adj) -> bool:
    """Return whether ``adj`` calls ``wp.tid()`` directly or through an alias."""
    local_variables = adj.syntax().assigned_name_ids
    tid_aliases = resolve_reference_tid_aliases(adj, local_variables)
    callable_arg_values = getattr(adj, "callable_arg_values", None) or {}
    return any(
        _is_tid_call(node, adj, local_variables, tid_aliases, callable_arg_values)
        for node in iter_ast_nodes_of_types(adj.tree, ast.Call)
    )


def _is_texture_type(var_type: type) -> bool:
    """Check if var_type is a Texture subclass (Texture2D, Texture3D, etc.)."""
    from warp._src.texture import Texture  # noqa: PLC0415

    try:
        return issubclass(var_type, Texture)
    except TypeError:
        return False


def _aggregate_vars(var_type):
    if warp._src.types.is_native_type(var_type):
        return var_type._wp_native_vars_
    return var_type.vars


def _make_struct_field_constructor(field: str, var_type: type):
    if isinstance(var_type, Struct):
        return lambda ctype: var_type.instance_type(ctype=getattr(ctype, field))
    elif warp._src.types.is_native_type(var_type):
        return lambda ctype: getattr(ctype, field)
    elif matches_array_class(var_type, warp._src.types.array):
        return lambda ctype: None
    elif matches_array_class(var_type, warp._src.types.indexedarray):
        return lambda ctype: None
    elif matches_array_class(var_type, warp._src.types.fabricarray):
        return lambda ctype: None
    elif matches_array_class(var_type, warp._src.types.indexedfabricarray):
        return lambda ctype: None
    elif _is_texture_type(var_type):
        return lambda ctype: None
    elif issubclass(var_type, ctypes.Array):
        # for vector/matrices, the Python attribute aliases the ctype one
        return lambda ctype: getattr(ctype, field)
    else:
        return lambda ctype: var_type()


def _validate_array_parameter_annotation(annotation, context):
    """Keep application subclasses out of source-level array annotations."""
    cls = type(annotation)
    if issubclass(cls, _ArrayAnnotationBase):
        return
    try:
        family = _resolve_array_family(annotation)
    except TypeError as error:
        raise TypeError(f"{context}: {error}") from error
    if family is fixedarray and cls is not fixedarray:
        raise TypeError(
            f"{context} uses a fixedarray subclass instance as an annotation; "
            "use a built-in wp.fixedarray type descriptor instead"
        )
    if family in _ARRAY_ANNOTATION_MAP and cls is not family:
        raise TypeError(
            f"{context} uses an array subclass instance as an annotation; "
            f"use the native parent annotation wp.{family.__name__}[dtype] instead"
        )


def _make_struct_field_setter(cls, field: str, var_type: type):
    def check_array_family(value, family, description):
        try:
            actual_family = _resolve_array_family(value)
        except TypeError as error:
            raise TypeError(f"Struct field '{field}': {error}") from error
        if actual_family is not family:
            raise TypeError(f"Struct field '{field}' expects {description}, got {type(value).__name__}")

    def get_array_descriptor(value, family):
        try:
            descriptor = value.__ctype__()
            return _validate_array_subclass_descriptor(value, descriptor, family, var_type.ndim)
        except Exception as error:
            raise TypeError(f"Struct field '{field}': {error}") from error

    def check_array_ndim(value):
        if var_type.ndim is not Any and value.ndim != var_type.ndim:
            raise TypeError(
                f"Struct field '{field}' expects an array with {var_type.ndim} dimension(s), "
                f"got {value.ndim} dimension(s)"
            )

    def set_array_value(inst, value):
        if value is None:
            # create array with null pointer
            setattr(inst._ctype, field, array_t())
        else:
            # wp.array
            if type(value) is not array:
                check_array_family(value, array, "a Warp array")
            if not types_equal(value.dtype, var_type.dtype):
                raise TypeError(
                    f"Struct field '{field}' expects dtype {type_repr(var_type.dtype)}, got {type_repr(value.dtype)}"
                )
            check_array_ndim(value)
            descriptor = value.__ctype__() if type(value) is array else get_array_descriptor(value, array)
            setattr(inst._ctype, field, descriptor)

        # Keep gradient buffers alive while the struct's native array
        # descriptor may reference them. Clear any previous keepalive when
        # this field no longer points at a grad-tracked array.
        grad_attr = "_" + field + "_grad"
        if value is not None and value.requires_grad:
            cls.__setattr__(inst, grad_attr, value.grad)
        else:
            # clear any previous keepalive
            cls.__setattr__(inst, grad_attr, None)

        cls.__setattr__(inst, field, value)

    def set_indexedarray_value(inst, value):
        if value is None:
            setattr(inst._ctype, field, var_type.__ctype__())
        else:
            if type(value) is not indexedarray:
                check_array_family(value, indexedarray, "a Warp indexed array")
            if not types_equal(value.dtype, var_type.dtype):
                raise TypeError(
                    f"Struct field '{field}' expects dtype {type_repr(var_type.dtype)}, got {type_repr(value.dtype)}"
                )
            check_array_ndim(value)
            descriptor = value.__ctype__() if type(value) is indexedarray else get_array_descriptor(value, indexedarray)
            setattr(inst._ctype, field, descriptor)

        # workaround to prevent gradient buffers being garbage collected
        # (indexedarray_t embeds an array_t)
        grad_attr = "_" + field + "_grad"
        if value is not None and value.data is not None and value.data.requires_grad:
            cls.__setattr__(inst, grad_attr, value.data.grad)
        else:
            # clear any previous keepalive
            cls.__setattr__(inst, grad_attr, None)

        cls.__setattr__(inst, field, value)

    def set_fabricarray_value(inst: StructInstance, value: fabricarray | None) -> None:
        """Assign a Fabric array to the struct field."""
        if value is None:
            setattr(inst._ctype, field, var_type.__ctype__())
        else:
            if type(value) is not fabricarray:
                check_array_family(value, fabricarray, "a Warp Fabric array")
            if not types_equal(value.dtype, var_type.dtype):
                raise TypeError(
                    f"Struct field '{field}' expects dtype {type_repr(var_type.dtype)}, got {type_repr(value.dtype)}"
                )
            check_array_ndim(value)
            descriptor = value.__ctype__() if type(value) is fabricarray else get_array_descriptor(value, fabricarray)
            setattr(inst._ctype, field, descriptor)

        cls.__setattr__(inst, field, value)

    def set_indexedfabricarray_value(inst: StructInstance, value: indexedfabricarray | None) -> None:
        """Assign an indexed Fabric array to the struct field."""
        if value is None:
            setattr(inst._ctype, field, var_type.__ctype__())
        else:
            if type(value) is not indexedfabricarray:
                check_array_family(value, indexedfabricarray, "a Warp indexed Fabric array")
            if not types_equal(value.dtype, var_type.dtype):
                raise TypeError(
                    f"Struct field '{field}' expects dtype {type_repr(var_type.dtype)}, got {type_repr(value.dtype)}"
                )
            check_array_ndim(value)
            descriptor = (
                value.__ctype__()
                if type(value) is indexedfabricarray
                else get_array_descriptor(value, indexedfabricarray)
            )
            setattr(inst._ctype, field, descriptor)

        cls.__setattr__(inst, field, value)

    def set_struct_value(inst, value):
        getattr(inst, field).assign(value)

    def set_native_value(inst, value):
        if value is None:
            value = var_type()
        if not isinstance(value, var_type):
            raise TypeError(f"Struct field '{field}' expects {var_type.__name__}, got {type(value).__name__}")
        setattr(inst._ctype, field, value)

    def set_vector_value(inst, value):
        # vector/matrix type, e.g. vec3
        if value is None:
            setattr(inst._ctype, field, var_type())
        elif type(value) is var_type:
            setattr(inst._ctype, field, value)
        else:
            if isinstance(value, (builtins.bool, warp.bool, np.bool_, np.integer, np.floating)):
                log_warning(
                    f"Implicit conversion from a value of type `{type(value).__name__}` to the composite type "
                    f"`{type_repr(var_type)}` for struct field '{field}' is deprecated. "
                    f"Construct the value explicitly, e.g.: `{type_repr(var_type)}(...)`.",
                    category=DeprecationWarning,
                    stacklevel=3,
                )
                # Normalize values so transformations broadcast like the other composite types.
                value = float(value) if isinstance(value, np.floating) else int(value)
            elif not hasattr(value, "__len__"):
                raise TypeError(
                    f"Struct field '{field}' expects {type_repr(var_type)} but got a single "
                    f"value of type {type(value).__name__}. Construct the value explicitly, "
                    f"e.g.: {type_repr(var_type)}(...)."
                )
            # conversion from list/tuple, ndarray, etc.
            setattr(inst._ctype, field, var_type(value))

        # no need to update the Python attribute,
        # it's already aliasing the ctype one

    def set_primitive_value(inst, value):
        # primitive type
        if value is None:
            # zero initialize
            setattr(inst._ctype, field, var_type._type_())
            cls.__setattr__(inst, field, var_type())
        else:
            is_warp_scalar = hasattr(value, "_type_")
            if is_warp_scalar:
                # assigning warp type value (e.g.: wp.float32)
                value = value.value
            # float16/bfloat16 needs conversion to uint16 bits
            if var_type == warp.float16:
                setattr(inst._ctype, field, float_to_half_bits(value))
            elif var_type == warp.bfloat16:
                setattr(inst._ctype, field, float_to_bfloat16_bits(value))
            else:
                setattr(inst._ctype, field, value)

            # Re-wrap in the Warp scalar type so the Python attribute preserves
            # the declared type (e.g. wp.uint8) instead of decaying to plain
            # int/float, but only when the caller passed a Warp scalar.
            cls.__setattr__(inst, field, var_type(value) if is_warp_scalar else value)

    def set_texture_value(inst, value):
        # Texture2D, Texture3D, etc.
        if value is None:
            # create texture with null/default handle
            setattr(inst._ctype, field, var_type._wp_ctype_())
        else:
            # texture instance
            setattr(inst._ctype, field, value.__ctype__())

        cls.__setattr__(inst, field, value)

    if matches_array_class(var_type, array):
        return set_array_value
    elif matches_array_class(var_type, indexedarray):
        return set_indexedarray_value
    elif matches_array_class(var_type, fabricarray):
        return set_fabricarray_value
    elif matches_array_class(var_type, indexedfabricarray):
        return set_indexedfabricarray_value
    elif isinstance(var_type, Struct):
        return set_struct_value
    elif warp._src.types.is_native_type(var_type):
        return set_native_value
    elif _is_texture_type(var_type):
        return set_texture_value
    elif issubclass(var_type, ctypes.Array):
        return set_vector_value
    else:
        return set_primitive_value


class Struct:
    hash: bytes

    def __init__(self, key: str, cls: type, module: warp._src.context.Module):
        self.key = key
        self.cls = cls
        self.module = module
        self.vars: dict[str, Var] = {}

        if isinstance(self.cls, Sequence):
            raise RuntimeError("Warp structs must be defined as base classes")

        annotations = get_annotations(self.cls)
        for label, type_ in annotations.items():
            _validate_array_parameter_annotation(type_, f"Struct field '{label}'")
            self.vars[label] = Var(label, type_)

        fields = []
        for label, var in self.vars.items():
            if matches_array_class(var.type, array):
                fields.append((label, array_t))
            elif matches_array_class(var.type, indexedarray):
                fields.append((label, indexedarray_t))
            elif matches_array_class(var.type, fabricarray):
                fields.append((label, fabricarray_t))
            elif matches_array_class(var.type, indexedfabricarray):
                fields.append((label, indexedfabricarray_t))
            elif isinstance(var.type, Struct):
                fields.append((label, var.type.ctype))
            elif warp._src.types.is_native_type(var.type):
                fields.append((label, var.type))
            elif issubclass(var.type, ctypes.Array):
                fields.append((label, var.type))
            elif _is_texture_type(var.type):
                fields.append((label, var.type._wp_ctype_))
            else:
                # HACK: fp16/bf16 requires conversion functions from warp.so
                if var.type is warp.float16 or var.type is warp.bfloat16:
                    warp.init()
                fields.append((label, var.type._type_))

        class StructType(ctypes.Structure):
            # if struct is empty, add a dummy field to avoid launch errors on CPU device ("ffi_prep_cif failed")
            _fields_ = fields or [("_dummy_", ctypes.c_byte)]

        self.ctype = StructType

        # Compute the hash.  We can cache the hash because it's static, even with nested structs.
        # All field types are specified in the annotations, so they're resolved at declaration time.
        ch = hashlib.sha256()

        ch.update(bytes(self.key, "utf-8"))

        for name, type_hint in annotations.items():
            s = f"{name}:{warp._src.types.get_type_code(type_hint)}"
            ch.update(bytes(s, "utf-8"))

            # recurse on nested structs
            if isinstance(type_hint, Struct):
                ch.update(type_hint.hash)

        self.hash = ch.digest()

        # generate unique identifier for structs in native code
        hash_suffix = f"{self.hash.hex()[:8]}"
        self.native_name = f"{self.key}_{hash_suffix}"

        # create default constructor (zero-initialize)
        self.default_constructor = warp._src.context.Function(
            func=None,
            key=self.native_name,
            namespace="",
            value_func=lambda *_: self,
            input_types={},
            initializer_list_func=lambda *_: False,
            native_func=self.native_name,
        )

        # build a constructor that takes each param as a value
        input_types = {label: var.type for label, var in self.vars.items()}

        self.value_constructor = warp._src.context.Function(
            func=None,
            key=self.native_name,
            namespace="",
            value_func=lambda *_: self,
            input_types=input_types,
            initializer_list_func=lambda *_: False,
            native_func=self.native_name,
        )

        self.default_constructor.add_overload(self.value_constructor)

        if isinstance(module, warp._src.context.Module):
            module.register_struct(self)

        # Define class for instances of this struct
        # To enable autocomplete on s, we inherit from self.cls.
        # For example,

        # @wp.struct
        # class A:
        #     # annotations
        #     ...

        # The type annotations are inherited in A(), allowing autocomplete in kernels
        class NewStructInstance(self.cls, StructInstance):
            cls: ClassVar[type] = self.cls
            native_name: ClassVar[str] = self.native_name

            _cls: ClassVar[type] = self
            _constructors: ClassVar[list[tuple[str, Callable]]] = [
                (field, _make_struct_field_constructor(field, var.type)) for field, var in self.vars.items()
            ]
            _setters: ClassVar[dict[str, Callable]] = {
                field: _make_struct_field_setter(self.cls, field, var.type) for field, var in self.vars.items()
            }

            def __init__(inst, ctype=None):
                StructInstance.__init__(inst, ctype or self.ctype())

        self.instance_type = NewStructInstance

    def __call__(self):
        """
        This function returns s = StructInstance(self)
        s uses self.cls as template.
        """
        return self.instance_type()

    def initializer(self):
        return self.default_constructor

    # return structured NumPy dtype, including field names, formats, and offsets
    def numpy_dtype(self):
        names = []
        formats = []
        offsets = []
        for name, var in self.vars.items():
            names.append(name)
            offsets.append(getattr(self.ctype, name).offset)
            if matches_array_class(var.type, array):
                # array_t
                formats.append(array_t.numpy_dtype())
            elif matches_array_class(var.type, indexedarray):
                # indexedarray_t
                formats.append(indexedarray_t.numpy_dtype())
            elif matches_array_class(var.type, fabricarray):
                # fabricarray_t
                formats.append(fabricarray_t.numpy_dtype())
            elif matches_array_class(var.type, indexedfabricarray):
                # indexedfabricarray_t
                formats.append(indexedfabricarray_t.numpy_dtype())
            elif isinstance(var.type, Struct):
                # nested struct
                formats.append(var.type.numpy_dtype())
            elif warp._src.types.is_native_type(var.type):
                formats.append(np.dtype(var.type))
            elif issubclass(var.type, ctypes.Array):
                scalar_typestr = type_typestr(var.type._wp_scalar_type_)
                if len(var.type._shape_) == 1:
                    # vector
                    formats.append(f"{var.type._length_}{scalar_typestr}")
                else:
                    # matrix
                    formats.append(f"{var.type._shape_}{scalar_typestr}")
            else:
                # scalar
                formats.append(type_typestr(var.type))

        return {"names": names, "formats": formats, "offsets": offsets, "itemsize": ctypes.sizeof(self.ctype)}

    # constructs a Warp struct instance from a pointer to the ctype
    def from_ptr(self, ptr):
        if not ptr:
            raise RuntimeError("NULL pointer exception")

        # create a new struct instance
        instance = self()

        for name, var in self.vars.items():
            offset = getattr(self.ctype, name).offset
            if matches_array_class(var.type, array):
                # We could reconstruct wp.array from array_t, but it's problematic.
                # There's no guarantee that the original wp.array is still allocated and
                # no easy way to make a backref.
                # Instead, we just create a stub annotation, which is not a fully usable array object.
                setattr(instance, name, array(dtype=var.type.dtype, ndim=var.type.ndim))
            elif matches_array_class(var.type, indexedarray):
                # Same as regular arrays: return an annotation stub only.
                setattr(instance, name, indexedarray(dtype=var.type.dtype, ndim=var.type.ndim))
            elif matches_array_class(var.type, fabricarray):
                # Same as regular arrays: return an annotation stub only.
                setattr(instance, name, fabricarray(dtype=var.type.dtype, ndim=var.type.ndim))
            elif matches_array_class(var.type, indexedfabricarray):
                # Same as regular arrays: return an annotation stub only.
                setattr(instance, name, indexedfabricarray(dtype=var.type.dtype, ndim=var.type.ndim))
            elif isinstance(var.type, Struct):
                # nested struct
                value = var.type.from_ptr(ptr + offset)
                setattr(instance, name, value)
            elif warp._src.types.is_native_type(var.type):
                value = ctypes.cast(ptr + offset, ctypes.POINTER(var.type)).contents
                setattr(instance, name, value)
            elif issubclass(var.type, ctypes.Array):
                # vector/matrix
                value = var.type.from_ptr(ptr + offset)
                setattr(instance, name, value)
            else:
                # scalar
                cvalue = ctypes.cast(ptr + offset, ctypes.POINTER(var.type._type_)).contents
                if var.type == warp.float16:
                    setattr(instance, name, half_bits_to_float(cvalue.value))
                elif var.type == warp.bfloat16:
                    setattr(instance, name, bfloat16_bits_to_float(cvalue.value))
                else:
                    setattr(instance, name, cvalue.value)

        return instance


def compute_type_str(base_name, template_params):
    if not template_params:
        return base_name

    def param2str(p):
        if isinstance(p, builtins.bool):
            return "true" if p else "false"
        if isinstance(p, int):
            return str(p)
        elif hasattr(p, "_wp_generic_type_str_"):
            return compute_type_str(f"wp::{p._wp_generic_type_str_}", p._wp_type_params_)
        elif hasattr(p, "_type_"):
            if p.__name__ == "bool":
                return "bool"
            else:
                return f"wp::{p.__name__}"
        elif is_tile(p):
            return p.ctype()
        elif isinstance(p, Struct):
            return p.native_name

        return p.__name__

    return f"{base_name}<{', '.join(map(param2str, template_params))}>"


@dataclass(frozen=True)
class _LValueStep:
    """One access step from an addressable root to a nested lvalue."""

    kind: Literal["field", "array", "view", "index"]
    payload: str | tuple[Var, ...]
    pointer_cast: str = ""
    adjoint_pointer_cast: str = ""


@dataclass(frozen=True)
class _LValueOrigin:
    """A recursive path from an addressable root to a ``Reference(T)`` value."""

    root: Var
    root_is_ref_parameter: bool = False
    steps: tuple[_LValueStep, ...] = ()

    @classmethod
    def from_ref_parameter(cls, parameter: Var) -> _LValueOrigin:
        return cls(parameter, root_is_ref_parameter=True)

    @classmethod
    def from_local(cls, local: Var) -> _LValueOrigin:
        return cls(local)

    def extend(self, step: _LValueStep) -> _LValueOrigin:
        return _LValueOrigin(
            self.root,
            root_is_ref_parameter=self.root_is_ref_parameter,
            steps=(*self.steps, step),
        )

    def extend_field(
        self,
        field_label: str,
        pointer_cast: str = "",
        adjoint_pointer_cast: str = "",
    ) -> _LValueOrigin:
        return self.extend(
            _LValueStep(
                "field",
                field_label,
                pointer_cast=pointer_cast,
                adjoint_pointer_cast=adjoint_pointer_cast,
            )
        )

    def extend_array(self, indices: Sequence[Var]) -> _LValueOrigin:
        return self.extend(_LValueStep("array", tuple(indices)))

    def extend_view(self, indices: Sequence[Var]) -> _LValueOrigin:
        return self.extend(_LValueStep("view", tuple(indices)))

    def extend_index(self, indices: Var | Sequence[Var]) -> _LValueOrigin:
        if isinstance(indices, Var):
            indices = (indices,)
        return self.extend(_LValueStep("index", tuple(indices)))

    @staticmethod
    def _emit_indices(step: _LValueStep) -> str:
        if not isinstance(step.payload, tuple):
            raise WarpCodegenError(
                f"An indexed lvalue step must contain a tuple payload, got {type(step.payload).__name__}"
            )
        return ", ".join(x.emit() for x in step.payload)

    @classmethod
    def _emit_step_lvalue(cls, base_expr: str, step: _LValueStep) -> str:
        if step.kind == "field":
            return f"({base_expr}).{step.payload}"
        if step.kind == "array":
            return f"(*wp::address({base_expr}, {cls._emit_indices(step)}))"
        if step.kind == "view":
            return f"wp::view({base_expr}, {cls._emit_indices(step)})"
        if step.kind == "index":
            return f"(*wp::index({base_expr}, {cls._emit_indices(step)}))"
        raise WarpCodegenError(f"Unsupported reference lvalue access kind: {step.kind}")

    @classmethod
    def _emit_step_pointer(cls, base_expr: str, step: _LValueStep, adjoint: bool = False) -> str:
        pointer_cast = step.adjoint_pointer_cast if adjoint else step.pointer_cast
        if step.kind == "array":
            return f"{pointer_cast}wp::address({base_expr}, {cls._emit_indices(step)})"
        if step.kind == "index":
            return f"{pointer_cast}wp::index({base_expr}, {cls._emit_indices(step)})"
        return f"{pointer_cast}&({cls._emit_step_lvalue(base_expr, step)})"

    def emit_lvalue(self, adjoint: bool = False) -> str:
        if self.root_is_ref_parameter:
            root_expr = self.root.emit("adj") if adjoint else self.root.emit()
            expr = f"*({root_expr})"
        else:
            expr = self.root.emit("adj" if adjoint else "var")

        for step in self.steps:
            expr = self._emit_step_lvalue(expr, step)

        return expr

    @classmethod
    def _emit_materialized_view(cls, adj, prelude: list[str], base_expr: str, step: _LValueStep) -> str:
        name = f"_wp_ref_view_{adj.label_count}"
        adj.label_count += 1
        prelude.append(f"auto {name} = {cls._emit_step_lvalue(base_expr, step)};")
        return name

    def emit_pointer(self, adjoint: bool = False, adj=None, prelude: list[str] | None = None) -> str:
        if not self.steps:
            if self.root_is_ref_parameter:
                # Root is already a pointer — return it directly.
                root_expr = self.root.emit("adj") if adjoint else self.root.emit()
                return root_expr
            return f"&({self.emit_lvalue(adjoint)})"

        # Walk all but the last step as lvalue expressions, then let the
        # terminal step emit its pointer (avoids &(*ptr) for array steps).
        if self.root_is_ref_parameter:
            root_expr = self.root.emit("adj") if adjoint else self.root.emit()
            expr = f"*({root_expr})"
        else:
            expr = self.root.emit("adj" if adjoint else "var")

        for step in self.steps[:-1]:
            if prelude is not None and step.kind == "view":
                expr = self._emit_materialized_view(adj, prelude, expr, step)
            else:
                expr = self._emit_step_lvalue(expr, step)

        return self._emit_step_pointer(expr, self.steps[-1], adjoint=adjoint)

    def emit_adjoint_pointer(self, adj, var: Var, prelude: list[str] | None = None) -> str:
        return self.emit_pointer(adjoint=True, adj=adj, prelude=prelude)


class Var:
    def __init__(
        self,
        label: str,
        type: type,
        requires_grad: builtins.bool = False,
        constant: builtins.bool | None = None,
        prefix: builtins.bool = True,
        relative_lineno: int | None = None,
    ):
        # convert built-in types to wp types
        if type == float:
            type = float32
        elif type == int:
            type = int32
        elif type == builtins.bool:
            type = bool

        self.label = label
        self.type = type
        self.requires_grad = requires_grad
        self.constant = constant
        self.prefix = prefix

        # records whether this Var has been read from in a kernel function (array only)
        self.is_read = False
        # records whether this Var has been written to in a kernel function (array only)
        self.is_write = False

        # used to associate a view array Var with its parent array Var
        self.parent = None

        # True for kernel and function parameters, whose type comes from the annotation rather
        # than from the operation that produced the value
        self.is_parameter = False

        # For Reference(T) vars, records the lvalue provenance used to derive
        # the adjoint storage pointer on demand.
        self.ref_origin: _LValueOrigin | None = None
        self.array_slot: _ArraySlot | None = None
        # Array and index count of an array element reference, so that loading it can use the array.
        self.element_source: tuple[Var, int] | None = None

        # Used to associate the variable with the Python statement that resulted in it being created.
        self.relative_lineno = relative_lineno

    def __str__(self):
        return self.label

    @staticmethod
    def dtype_to_ctype(t: type) -> str:
        if hasattr(t, "_wp_generic_type_str_"):
            return compute_type_str(f"wp::{t._wp_generic_type_str_}", t._wp_type_params_)
        elif isinstance(t, Struct):
            return t.native_name
        elif warp._src.types.is_native_type(t):
            return t._wp_native_type_.native_name
        elif hasattr(t, "_wp_native_name_"):
            return f"wp::{t._wp_native_name_}"
        elif t.__name__ in ("bool", "int", "float"):
            return t.__name__

        return f"wp::{t.__name__}"

    @staticmethod
    def type_to_ctype(t: type, value_type: builtins.bool = False) -> str:
        if isinstance(t, fixedarray):
            template_args = (str(t.size), Var.dtype_to_ctype(t.dtype))
            dtypestr = ", ".join(template_args)
            classstr = f"wp::{type(t).__name__}"
            return f"{classstr}_t<{dtypestr}>"
        elif is_array(t):
            dtypestr = Var.dtype_to_ctype(t.dtype)
            classstr = f"wp::{concrete_array_type(t).__name__}"
            return f"{classstr}_t<{dtypestr}>"
        elif get_origin(t) is tuple:
            dtypestr = ", ".join(Var.type_to_ctype(x) for x in get_args(t))
            return f"wp::tuple_t<{dtypestr}>"
        elif is_tuple(t):
            dtypestr = ", ".join(Var.type_to_ctype(x) for x in t.types)
            classstr = f"wp::{type(t).__name__}"
            return f"{classstr}<{dtypestr}>"
        elif is_tile(t):
            return t.ctype()
        elif is_tile_stack(t):
            return t.ctype()
        elif isinstance(t, type) and issubclass(t, StructInstance):
            # ensure the actual Struct name is used instead of "NewStructInstance"
            return t.native_name
        elif is_reference(t):
            if not value_type:
                return Var.type_to_ctype(t.value_type) + "*"

            return Var.type_to_ctype(t.value_type)

        return Var.dtype_to_ctype(t)

    def ctype(self, value_type: builtins.bool = False) -> str:
        return Var.type_to_ctype(self.type, value_type)

    def emit(self, prefix: str = "var"):
        if self.prefix:
            return f"{prefix}_{self.label}"
        else:
            return self.label

    def emit_adj(self):
        return self.emit("adj")

    def mark_read(self):
        """Marks this Var as having been read from in a kernel (array only)."""
        if not is_array(self.type):
            return

        self.is_read = True

        # recursively update all parent states
        parent = self.parent
        while parent is not None:
            parent.is_read = True
            parent = parent.parent

    def mark_write(self, **kwargs):
        """Marks this Var has having been written to in a kernel (array only)."""
        if not is_array(self.type):
            return

        # detect if we are writing to an array after reading from it within the same kernel
        if self.is_read and warp._src.codegen.options.get("verify_autograd_array_access", False):
            if "kernel_name" in kwargs and "filename" in kwargs and "lineno" in kwargs:
                log_warning(
                    f"Array passed to argument {self.label} in kernel {kwargs['kernel_name']} at {kwargs['filename']}:{kwargs['lineno']} is being written to after it has been read from within the same kernel. This may corrupt gradient computation in the backward pass."
                )
            else:
                log_warning(
                    f"Array {self} is being written to after it has been read from within the same kernel. This may corrupt gradient computation in the backward pass."
                )
        self.is_write = True

        # recursively update all parent states
        parent = self.parent
        while parent is not None:
            parent.is_write = True
            parent = parent.parent


class Block:
    # Represents a basic block of instructions, e.g.: list
    # of straight line instructions inside a for-loop or conditional

    def __init__(self):
        # list of statements inside this block
        self.body_forward = []
        self.hip_cholesky_factor = None
        self.body_replay = []
        self.body_reverse = []
        # Track the calls that actually execute during backward so validation
        # catches unsafe mutations without rejecting forward-only calls protected
        # by custom callbacks. Each edge is (function, call_adjoint). Keeping edges
        # with their statements also handles loop conditions, whose reverse
        # statements are discarded while their replay statements still execute.
        self.replay_calls = set()
        self.reverse_calls = set()

        # list of vars declared in this block
        self.vars = []


def apply_defaults(
    bound_args: inspect.BoundArguments,
    values: Mapping[str, Any],
):
    # Similar to Python's `inspect.BoundArguments.apply_defaults()`
    # but with the possibility to pass an augmented set of default values.
    arguments = bound_args.arguments
    new_arguments = []
    for name in bound_args._signature.parameters.keys():
        if name in arguments:
            new_arguments.append((name, arguments[name]))
        elif name in values:
            new_arguments.append((name, values[name]))

    bound_args.arguments = dict(new_arguments)


def _plain_parameter_count(signature: inspect.Signature) -> int | None:
    """Return the number of parameters if all are positional-or-keyword without a default, else ``None``."""
    params = signature.parameters.values()
    if all(p.kind is p.POSITIONAL_OR_KEYWORD and p.default is p.empty for p in params):
        return len(params)
    return None


def func_match_args(func, arg_types, kwarg_types, allow_erasure=False):
    signature = func.signature
    if type(arg_types) is tuple and kwarg_types == {} and func.defaults == {}:
        # binding positional arguments to such parameters succeeds exactly when the counts are equal,
        # so skip Signature.bind(), which is costly on this hot path
        count = func.__dict__.get("_plain_parameter_count")
        if count is None or count[0] is not signature:
            count = func._plain_parameter_count = (signature, _plain_parameter_count(signature))
        if count[1] is not None:
            return len(arg_types) == count[1] and _match_bound_arg_types(func, arg_types, allow_erasure)

    try:
        # Try to bind the given arguments to the function's signature.
        # This is not checking whether the argument types are matching,
        # rather it's just assigning each argument to the corresponding
        # function parameter.
        bound_arg_types = signature.bind(*arg_types, **kwarg_types)
    except TypeError:
        return False

    # Populate the bound arguments with any default values.
    default_arg_types = {
        k: None if v is None else get_arg_type(v)
        for k, v in func.defaults.items()
        if k not in bound_arg_types.arguments
    }
    apply_defaults(bound_arg_types, default_arg_types)
    return _match_bound_arg_types(func, tuple(bound_arg_types.arguments.values()), allow_erasure)


def _match_bound_arg_types(func, bound_arg_types, allow_erasure):
    # Check the given argument types against the ones defined on the function.
    for bound_arg_type, func_arg_type in zip(bound_arg_types, func.input_types.values(), strict=True):
        # Let the `value_func` callback infer the type.
        if bound_arg_type is None:
            continue

        # if arg type registered as Any, treat as
        # template allowing any type to match
        if func_arg_type is Any:
            continue

        # Function parameters are type-erased during overload matching. User
        # functions spell those slots with `wp.Function`; some existing
        # builtins spell them with `Callable` for operator arguments.
        if isinstance(bound_arg_type, warp._src.context.Function) and (
            warp._src.types.is_warp_function_annotation(func_arg_type)
            or (func.is_builtin() and warp._src.types.is_builtin_callable_annotation(func_arg_type))
        ):
            continue

        bound_arg_type_stripped = strip_reference(bound_arg_type)

        # Strip Reference(T) from the parameter so that an argument of type T matches.
        param_type = strip_reference(func_arg_type)

        # Handle array polymorphism (e.g., passing a fixed array to a function taking an array).
        func_concrete = concrete_array_type(param_type)
        bound_concrete = concrete_array_type(bound_arg_type_stripped)
        if (
            is_array(param_type)
            and (issubclass(func_concrete, bound_concrete) or issubclass(bound_concrete, func_concrete))
            and types_equal_generic(param_type.dtype, bound_arg_type_stripped.dtype, match_generic=True)
        ):
            continue

        # check arg type matches input variable type
        if not types_equal_generic(param_type, bound_arg_type_stripped):
            # A concrete query-kind argument may bind to a parameter annotated with
            # its erased parent, but only on the second resolution pass
            # (allow_erasure) so exact overloads always win over parent-typed ones.
            if allow_erasure and type_erased_parent(bound_arg_type_stripped) is param_type:
                continue
            return False

    return True


def is_regular_builtin_callable_target(func):
    """Return whether ``func`` is a simple built-in function target.

    Function parameters can specialize on built-ins that lower directly through
    the normal built-in function path. Built-ins that need variadic handling,
    dispatch callbacks, replay suppression, or LTO dispatch are excluded because
    they need special codegen behavior that cannot be represented by replacing a
    callable parameter with a direct function call.

    User functions registered as extra overloads of a built-in, such as the jet
    overloads added by :class:`warp.JetSpace`, do not disqualify it: a call
    through the parameter resolves among all overloads like a direct call to the
    built-in, and a matching user overload is emitted as a regular user function
    call.

    Args:
        func: Function object to check.

    Returns:
        ``True`` if every built-in overload of ``func`` is supported as a function
        target.
    """

    if not isinstance(func, warp._src.context.Function) or not func.is_builtin():
        return False

    overloads = getattr(func, "overloads", None) or (func,)
    for overload in overloads:
        if not overload.is_builtin():
            continue

        if (
            overload.variadic
            or overload.dispatch_func is not None
            or overload.lto_dispatch_func is not None
            or overload.skip_replay
        ):
            return False

    return True


def get_callable_arg_values(func, bound_args):
    """Return concrete function targets for ``wp.Function`` parameters.

    ``bound_args`` already includes defaults. A non-empty result means the call
    needs a specialized clone where callable parameter names resolve directly to
    function objects during codegen instead of runtime variables.

    Args:
        func: Function being called.
        bound_args: Bound argument values for the call, including defaults.

    Returns:
        A mapping from function parameter names to concrete Warp functions, or
        ``None`` when the call has no concrete function targets.
    """

    if func.is_builtin():
        return None

    callable_arg_values = {}

    for name, value in bound_args.items():
        if not warp._src.types.is_warp_function_annotation(func.input_types.get(name)):
            continue

        if not isinstance(value, warp._src.context.Function):
            continue

        if value.is_builtin() and not is_regular_builtin_callable_target(value):
            raise WarpCodegenError(
                "wp.Function parameters support user-defined Warp functions and simple built-in Warp functions "
                "such as wp.sin() and wp.min(), "
                f"but parameter '{name}' of '{func.key}' received unsupported built-in function '{value.key}'."
            )

        callable_arg_values[name] = value

    if callable_arg_values:
        return callable_arg_values

    return None


def get_default_arg_value(func, name, value):
    """Return the codegen value for a default argument.

    Function defaults are specialization inputs, not runtime constants, so they
    stay as raw function objects. Other defaults are represented as constant
    variables and emitted through the regular default-argument path.

    Args:
        func: Function that owns the default argument.
        name: Parameter name for ``value``.
        value: Python default value from the function signature.

    Returns:
        A Warp function for function defaults, otherwise a constant ``Var``.
    """

    if warp._src.types.is_warp_function_annotation(func.input_types.get(name)) and isinstance(
        value, warp._src.context.Function
    ):
        # Function defaults need the same specialization path as explicit
        # function arguments.
        return value

    return Var(None, type=type(value), constant=value)


def bind_call_arg_nodes(func, call_node):
    """Bind a call AST to ``func`` and return AST/default arguments by name."""

    try:
        bound_args = func.signature.bind(*call_node.args, **{kw.arg: kw.value for kw in call_node.keywords})
    except TypeError:
        return {}

    default_args = {k: v for k, v in func.defaults.items() if k not in bound_args.arguments and v is not None}
    apply_defaults(bound_args, default_args)
    return bound_args.arguments


def resolve_callable_arg_target(adj, arg_node, callable_arg_values=None):
    """Resolve a callable argument node or default to a concrete Warp function.

    Args:
        adj: Adjoint whose symbols and globals should be used for resolution.
        arg_node: AST node or default value bound to a function parameter.
        callable_arg_values: Specialized function targets already bound in the
            caller, keyed by parameter name.

    Returns:
        The resolved Warp function, or the unresolved object when resolution
        does not produce a function.
    """

    if isinstance(arg_node, warp._src.context.Function):
        return arg_node

    if callable_arg_values and isinstance(arg_node, ast.Name):
        callable_func = callable_arg_values.get(arg_node.id)
        if callable_func is not None:
            return callable_func

    callable_func, _ = adj.resolve_static_expression(arg_node, eval_types=False)
    return callable_func


_UNRESOLVED_CALL_ARG = object()


def resolve_call_arg_type(adj, arg_node, callable_arg_values=None):
    """Best-effort static type resolution for call arguments during reference scans."""

    if isinstance(arg_node, ast.Name):
        if callable_arg_values:
            callable_func = callable_arg_values.get(arg_node.id)
            if callable_func is not None:
                return get_arg_type(callable_func)

        symbol = adj.symbols.get(arg_node.id)
        if symbol is not None:
            return get_arg_type(symbol)

        obj = adj.resolve_external_reference(arg_node.id)
        if obj is not None:
            return get_arg_type(obj)

        return _UNRESOLVED_CALL_ARG

    if isinstance(arg_node, ast.Attribute):
        obj, _ = adj.resolve_static_expression(arg_node, eval_types=False)
        if obj is not None:
            return get_arg_type(obj)

        return _UNRESOLVED_CALL_ARG

    if isinstance(arg_node, ast.Constant):
        return get_arg_type(arg_node.value)

    try:
        return get_arg_type(ast.literal_eval(arg_node))
    except (TypeError, ValueError):
        return _UNRESOLVED_CALL_ARG


def resolve_call_arg_types(adj, call_node, callable_arg_values=None):
    """Return static call argument types and whether every type was resolved."""

    arg_types = []
    resolved = True

    for arg_node in call_node.args:
        if isinstance(arg_node, ast.Starred):
            resolved = False
            continue

        arg_type = resolve_call_arg_type(adj, arg_node, callable_arg_values)
        if arg_type is _UNRESOLVED_CALL_ARG:
            resolved = False
        else:
            arg_types.append(arg_type)

    kwarg_types = {}
    for kw_node in call_node.keywords:
        if kw_node.arg is None:
            resolved = False
            continue

        arg_type = resolve_call_arg_type(adj, kw_node.value, callable_arg_values)
        if arg_type is _UNRESOLVED_CALL_ARG:
            resolved = False
        else:
            kwarg_types[kw_node.arg] = arg_type

    return tuple(arg_types), kwarg_types, resolved


def iter_call_func_overload_candidates(func, call_node):
    """Yield overloads whose signatures can bind ``call_node`` arguments."""

    overloads = []
    if hasattr(func, "user_overloads"):
        overloads.extend(func.user_overloads.values())
    if hasattr(func, "user_templates"):
        overloads.extend(func.user_templates.values())
    if not overloads:
        overloads.append(func)

    yielded = set()
    for overload in overloads:
        if overload in yielded:
            continue

        yielded.add(overload)
        if bind_call_arg_nodes(overload, call_node):
            yield overload


def resolve_grad_call_reference_func(adj, func_node, callable_arg_values=None):
    """Return the function wrapped by a ``wp.grad(...)`` callee, if any."""

    if not isinstance(func_node, ast.Call) or len(func_node.args) != 1 or func_node.keywords:
        return None

    grad_func, _ = adj.resolve_static_expression(func_node.func, eval_types=False)
    if not adj.is_grad_expression(grad_func):
        return None

    target_func = resolve_callable_arg_target(adj, func_node.args[0], callable_arg_values)
    if isinstance(target_func, warp._src.context.Function):
        return target_func

    return None


def resolve_reference_call_func(adj, call_node, callable_arg_values=None):
    """Resolve the Warp function called by ``call_node`` during reference scans."""

    if callable_arg_values is None:
        callable_arg_values = {}

    func, path = adj.resolve_static_expression(call_node.func, eval_types=False)
    if path and not isinstance(func, warp._src.context.Function):
        attr = path[-1]
        if func is warp:
            func = warp._src.context.builtin_functions.get(attr)
    if func is None and isinstance(call_node.func, ast.Name):
        func = callable_arg_values.get(call_node.func.id)

    if func is None:
        func = resolve_grad_call_reference_func(adj, call_node.func, callable_arg_values)
    elif isinstance(func, warp._src.context.GradWrapper):
        func = func.func

    return func


def resolve_reference_call_func_once(adj, call_node, key, call_funcs, callable_arg_values):
    """Resolve the function called by ``call_node``, once per callee name ``key`` in ``call_funcs``."""
    if key in call_funcs:
        return call_funcs[key]
    func = resolve_reference_call_func(adj, call_node, callable_arg_values)
    if key is not None:
        call_funcs[key] = func
    return func


def resolve_reference_tid_aliases(adj, local_variables) -> frozenset[str]:
    """Return local names that can resolve to ``wp.tid()`` during reference scans."""

    tid_func = warp._src.context.builtin_functions["tid"]
    tid_aliases = set()
    aliases_by_source = {}

    # Pair assignment targets with matching values, including nested tuple/list
    # unpacking, so each local binding can be analyzed independently.
    def iter_bindings(target, value):
        if isinstance(target, ast.Name):
            yield target.id, value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
            for target_item, value_item in zip(target.elts, value.elts, strict=False):
                yield from iter_bindings(target_item, value_item)

    # Seed direct ``wp.tid()`` aliases and record local-to-local edges in reverse
    # so resolved sources can propagate to their dependent names.
    for node in adj.syntax().reference_nodes:
        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:
            for name, value_node in iter_bindings(target, node.value):
                if isinstance(value_node, ast.Name) and value_node.id in local_variables:
                    aliases_by_source.setdefault(value_node.id, set()).add(name)
                else:
                    func, path = adj.resolve_static_expression(value_node, eval_types=False)
                    if path and func is warp:
                        func = warp._src.context.builtin_functions.get(path[-1])

                    if func is tid_func:
                        tid_aliases.add(name)

    # Compute the transitive closure (for example, ``f = wp.tid; g = f; h = g``).
    pending = list(tid_aliases)
    while pending:
        source = pending.pop()
        for name in aliases_by_source.get(source, ()):
            if name not in tid_aliases:
                tid_aliases.add(name)
                pending.append(name)

    return frozenset(tid_aliases)


def iter_call_callable_arg_targets(adj, func, call_node, callable_arg_values=None):
    """Yield Warp function targets passed to ``wp.Function`` parameters.

    Args:
        adj: Adjoint whose symbols and globals should be used for resolution.
        func: Function object referenced by the call.
        call_node: AST call node whose arguments may include function targets.
        callable_arg_values: Specialized function targets already bound in the
            caller, keyed by parameter name.

    Yields:
        Concrete Warp functions supplied to function parameters by explicit
        arguments or defaults.
    """

    if not isinstance(func, warp._src.context.Function) or func.is_builtin():
        return

    arg_types, kwarg_types, resolved = resolve_call_arg_types(adj, call_node, callable_arg_values)

    # Binding is costly; skip it unless an overload can take a function. Templates can when
    # instantiated, and a custom get_overload() may dispatch anywhere. Checked after resolving
    # the arguments, since resolving them may register overloads.
    if (
        type(func).get_overload is warp._src.context.Function.get_overload
        and not func.user_templates
        and not any(
            warp._src.types.is_warp_function_annotation(arg_type)
            for candidate in (func, *func.user_overloads.values())
            for arg_type in candidate.input_types.values()
        )
    ):
        return

    if resolved:
        overload = func.get_overload(arg_types, kwarg_types)
        func_candidates = (overload or func,)
    else:
        func_candidates = iter_call_func_overload_candidates(func, call_node)

    yielded = set()
    for func_candidate in func_candidates:
        bound_arg_nodes = bind_call_arg_nodes(func_candidate, call_node)

        for arg_name, arg_node in bound_arg_nodes.items():
            if not warp._src.types.is_warp_function_annotation(func_candidate.input_types.get(arg_name)):
                continue

            callable_func = resolve_callable_arg_target(adj, arg_node, callable_arg_values)
            if isinstance(callable_func, warp._src.context.Function) and callable_func not in yielded:
                yielded.add(callable_func)
                yield callable_func


def specialize_callable_func(func, callable_arg_values):
    """Clone ``func`` for a concrete set of function parameter targets.

    Function targets affect generated code but are omitted from the native C++
    signature, so each target set needs a cached specialization with a distinct
    native function name. The clone keeps the original Python source and arg
    types while storing the concrete function targets on the new adjoint.

    Args:
        func: User-defined function to specialize.
        callable_arg_values: Mapping from function parameter names to concrete
            Warp functions.

    Returns:
        A cached specialized clone of ``func`` for ``callable_arg_values``.
    """

    if func.custom_grad_func is not None or func.custom_replay_func is not None:
        raise WarpCodegenError(
            "wp.Function parameters are not supported on functions with custom gradients or replay functions: "
            f"'{func.key}'"
        )

    specialization_key = tuple(
        (name, callable_arg_values[name]) for name in func.input_types if name in callable_arg_values
    )

    specializations = getattr(func, "_callable_specializations", None)
    if specializations is None:
        specializations = {}
        func._callable_specializations = specializations

    specialized_func = specializations.get(specialization_key)
    if specialized_func is not None:
        return specialized_func

    # The callable targets are inlined by name while being omitted from the C++
    # function parameters, so each target set needs a distinct native name.
    suffix_hash = hashlib.sha256()
    suffix_hash.update(bytes(func.native_func, "utf-8"))
    for name, callable_func in specialization_key:
        suffix_hash.update(bytes(name, "utf-8"))
        suffix_hash.update(bytes(callable_func.key, "utf-8"))
        suffix_hash.update(bytes(callable_func.native_func, "utf-8"))

    specialized_func = shallowcopy(func)
    # Specialization clones should not share the parent specialization cache.
    specialized_func.__dict__.pop("_callable_specializations", None)
    specialized_func.native_func = f"{func.native_func}_callable_{suffix_hash.hexdigest()[:12]}"
    specialized_func.value_func = None
    specialized_func.adj = Adjoint(
        func.func,
        overload_annotations=func.adj.arg_types,
        is_user_function=func.adj.is_user_function,
        skip_forward_codegen=func.adj.skip_forward_codegen,
        skip_reverse_codegen=func.adj.skip_reverse_codegen,
        custom_reverse_mode=func.adj.custom_reverse_mode,
        custom_reverse_num_input_args=func.adj.custom_reverse_num_input_args,
        transformers=func.adj.transformers,
        source=func.adj.source,
    )
    specialized_func.adj.callable_arg_values = dict(callable_arg_values)
    specialized_func.adj.used_by_backward_kernel = func.adj.used_by_backward_kernel
    specialized_func.adj.force_adjoint_codegen = func.adj.force_adjoint_codegen

    specializations[specialization_key] = specialized_func
    return specialized_func


def get_arg_type(arg: Var | Any) -> type:
    arg = strip_reference(arg)

    if isinstance(arg, Var):
        if get_origin(arg.type) is tuple:
            return get_args(arg.type)

        return get_arg_type(arg.type)

    if isinstance(arg, str):
        return str

    if is_struct(arg):
        return arg._cls

    if isinstance(
        arg,
        (
            type,
            *array_types,
            warp._src.types._ArrayAnnotationBase,
            warp._src.codegen.Struct,
            warp._src.context.Function,
            tuple_t,
            slice_t,
            tile,
            tile_stack,
        ),
    ):
        return arg

    if isinstance(arg, Sequence):
        return tuple(get_arg_type(x) for x in arg)

    if get_origin(arg) is tuple:
        return tuple(get_arg_type(x) for x in get_args(arg))

    return type(arg)


def get_arg_value(arg: Any) -> Any:
    arg = strip_reference(arg)

    if isinstance(arg, (type, str, warp._src.context.Function)):
        return arg

    if isinstance(arg, Sequence):
        return tuple(get_arg_value(x) for x in arg)

    if isinstance(arg, Var):
        if is_tuple(arg.type):
            return tuple(get_arg_value(x) for x in arg.type.values)

        if arg.constant is not None:
            return arg.constant

    return arg


# Re-entrant lock guarding mutation and reading of shared per-Adjoint
# state. ``@wp.func`` helpers share one ``Adjoint`` object across every
# module that references them; ``Adjoint.build`` rewrites ``adj.blocks``,
# ``adj.symbols``, ``adj.variables``, ``adj.deferred_static_expressions``
# from scratch, and ``ModuleBuilder.codegen`` later reads those same
# fields. Holding this lock across the full build+emit window in
# ``Module._compile`` stops a parallel ``Module.load`` (e.g. from
# ``wp.force_load(max_workers > 1)``) from clobbering the state mid-emit.
# Re-entrant so ``Module._compile`` -> ``ModuleBuilder.build_kernel`` ->
# ``Adjoint.build`` on the same thread doesn't deadlock.
_codegen_lock = threading.RLock()


def synchronized(rlock: threading.RLock | None = None):
    """Decorator that serializes calls to the wrapped function under a re-entrant lock.

    ``@synchronized()`` mints a fresh private ``RLock`` for this decoration.
    ``@synchronized(rlock)`` uses the given ``RLock``; pass the same lock to
    every decoration that must mutually exclude. The lock is re-entrant, so
    nested calls from the same thread do not deadlock.
    """
    if rlock is None:
        rlock = threading.RLock()

    def decorator(func):
        @functools.wraps(func)
        def locked_call(*args, **kwargs):
            with rlock:
                return func(*args, **kwargs)

        return locked_call

    return decorator


class _ArraySlot(NamedTuple):
    """An evaluated array location, shared by stores and atomic updates.

    Indices are values, never AST nodes: resolving a target evaluates each
    index once. ``access`` selects a component of the indexed array element.
    Only target expressions carry a slot; copying a value detaches it.
    """

    root: Var
    indices: tuple[Var, ...]
    access: str
    type: object


class _NonUnrolledConstantRange(NamedTuple):
    """A constant ``range()`` lowered as a loop instead of being unrolled."""

    start: int
    stop: int
    step: int

    @property
    def last(self):
        """Return the last value visited by the range."""
        return range(self.start, self.stop, self.step)[-1]

    def forward_exit_condition(self, iterator):
        """Return the C++ condition that terminates forward iteration."""
        comparison = ">=" if self.step > 0 else "<="
        return f"{iterator} {comparison} {self.stop}"

    def reverse_exit_condition(self, iterator):
        """Return the C++ condition that terminates reverse iteration."""
        comparison = "<" if self.step > 0 else ">"
        return f"{iterator} {comparison} {self.start}"


def _dotted_name(node) -> str | None:
    """Return ``"a.b.c"`` for a ``Name``-rooted attribute chain, else ``None``."""
    parts = []
    while type(node) is ast.Attribute:
        parts.append(node.attr)
        node = node.value
    if type(node) is not ast.Name:
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


class _TreeSyntax:
    """Syntax-only facts about a function tree: pure functions of the tree, so shareable across adjoints."""

    __slots__ = (
        "assigned_name_ids",
        "assignment_call_dims",
        "assignment_call_name_ids",
        "reference_keys",
        "reference_nodes",
    )

    def __init__(self, tree):
        self.reference_nodes = tuple(iter_ast_nodes_of_types(tree, ast.Name, ast.Attribute, ast.Call, ast.Assign))
        # per node, the dotted name it resolves (a call's callee); scans resolve each one once, so
        # resolution must depend on nothing else from the node
        self.reference_keys = tuple(
            _dotted_name(node.func if type(node) is ast.Call else node) if type(node) is not ast.Assign else None
            for node in self.reference_nodes
        )
        names = set()
        # Unpacking arity of direct assignment calls, for ``wp.tid()`` dimension inference, and
        # their bare callee names, so ``get_references()`` only resolves tid aliases when needed.
        call_dims = {}
        call_name_ids = set()
        for node in self.reference_nodes:
            if not isinstance(node, ast.Assign):
                continue
            pending = list(node.targets)
            while pending:
                target = pending.pop()
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    pending.extend(target.elts)
            if isinstance(node.value, ast.Call):
                target = node.targets[0]
                call_dims[node.value] = len(target.elts) if isinstance(target, ast.Tuple) else 1
                if isinstance(node.value.func, ast.Name):
                    call_name_ids.add(node.value.func.id)
        self.assigned_name_ids = frozenset(names)
        self.assignment_call_dims = call_dims
        self.assignment_call_name_ids = frozenset(call_name_ids)


class _SharedFunctionSource:
    """Extraction products shared by every Adjoint built from one code object.

    Source, tree, and syntax are pure functions of the code object;
    only reference *resolution* is rebind-sensitive and stays per-adjoint.
    ``wp.static`` substitution never mutates this tree: it produces a
    per-adjoint view (see ``replace_static_expressions``). Sharing requires
    an unmutated tree, so transformers and explicit ``source=`` exclude an
    adjoint.
    """

    __slots__ = ("fun_lineno", "source", "syntax", "tree")

    def __init__(self, source, fun_lineno, tree):
        self.source = source
        self.fun_lineno = fun_lineno
        self.tree = tree
        self.syntax = None


def _shared_source_for_code(code):
    rec = _shared_function_sources.get(id(code))
    if rec is not None and rec[0]() is code:
        return rec[1]
    return None


def _store_shared_source(code, entry):
    # Concurrent first declarations may both store (dict ops are GIL-atomic); the
    # last one wins and the loser keeps a private, equally valid entry.
    key = id(code)

    def _remove(ref, _key=key):
        # The id may already back a newer entry; only remove our own record.
        rec = _shared_function_sources.get(_key)
        if rec is not None and rec[0] is ref:
            del _shared_function_sources[_key]

    _shared_function_sources[key] = (weakref.ref(code, _remove), entry)


class AdjointUnsupportedError(TypeError):
    """Raised by an ``lto_dispatch_func`` that cannot build adjoint LTOs for the call it was given.

    The error only reaches the user if the adjoint of the calling code is emitted, see
    :meth:`Adjoint.lto_dispatch`.
    """


class LtoDispatchOptions(Mapping):
    """Options for an ``lto_dispatch_func`` that note whether it was told to skip adjoint LTOs.

    Not every dispatch has adjoint LTOs to build. Reading ``enable_backward``, or iterating
    over the options, counts as asking.
    """

    def __init__(self, options: dict[str, Any]):
        self._options = options
        self.skipped_backward = False
        """Whether the dispatch asked for ``enable_backward`` and the answer was ``False``."""

    def __getitem__(self, key: str) -> Any:
        if key == "enable_backward" and not self._options[key]:
            self.skipped_backward = True
        return self._options[key]

    def __iter__(self) -> Iterator[str]:
        self.skipped_backward = not self._options["enable_backward"]
        return iter(self._options)

    def __len__(self) -> int:
        return len(self._options)


_HIP_GATHER_REDUCTION_LOOP = ast.parse(
    """for member in range(count):
    row = base + member
    if state[world, row] == active_value:
        address = row_address[world, row]
        left = data[world, 0, address + left_index]
        right = data[world, 0, address + right_index]
        total += left * weight[world, row] * right
"""
).body[0]


_HIP_CSR_SCATTER_LOOP = ast.parse(
    """for i in range(count):
    index = base + i
    col = columns[world, 0, index]
    if False:
        col = mapping[world, col]
        if col < 0:
            continue
    wp.atomic_add(out[world], col, values[world, 0, index] * force)
"""
).body[0]


def _match_hip_gather_loop(pattern, node, names):
    """Match the data dependencies of the reduction, independently of local identifiers."""
    if isinstance(pattern, ast.Name):
        if pattern.id == "active_value":
            names[pattern.id] = node
            while isinstance(node, ast.Attribute):
                node = node.value
            return isinstance(node, (ast.Constant, ast.Name))
        if not isinstance(node, ast.Name):
            return False
        if pattern.id == "range":
            return node.id == "range"
        return names.setdefault(pattern.id, node.id) == node.id
    if type(pattern) is not type(node):
        return False
    if isinstance(pattern, list):
        return len(pattern) == len(node) and all(
            _match_hip_gather_loop(x, y, names) for x, y in zip(pattern, node)
        )
    if isinstance(pattern, ast.AST):
        return all(_match_hip_gather_loop(value, getattr(node, field), names) for field, value in ast.iter_fields(pattern))
    return pattern == node


# Resolved, lane-local operations allowed while hoisting predicate reads.
_HIP_SCALAR_READ_BUILTINS = frozenset(
    "address load copy assign tid extract range iter_next add sub mod mul neg float dot where vector "
    "cross spatial_top spatial_bottom".split()
)


class Adjoint:
    # Source code transformer, this class takes a Python function and
    # generates forward and backward SSA forms of the function instructions

    def __init__(
        adj,
        func: Callable[..., Any],
        overload_annotations=None,
        is_user_function=False,
        skip_forward_codegen=False,
        skip_reverse_codegen=False,
        custom_reverse_mode=False,
        custom_reverse_num_input_args=-1,
        transformers: list[ast.NodeTransformer] | None = None,
        source: str | None = None,
    ):
        adj.func = func

        adj.is_user_function = is_user_function

        # whether the generation of the forward code is skipped for this function
        adj.skip_forward_codegen = skip_forward_codegen
        # whether the generation of the adjoint code is skipped for this function
        adj.skip_reverse_codegen = skip_reverse_codegen
        # Whether this function is used by a kernel that has has the backward pass enabled.
        adj.used_by_backward_kernel = False
        # Whether to force adjoint code generation regardless of enable_backward setting.
        # This is used by warp.grad() to ensure the adjoint exists even in forward-only modules.
        adj.force_adjoint_codegen = False
        # Whether this function uses warp.grad() calls. Such functions are generated in a
        # separate pass after adjoints, and don't have their own adjoints generated.
        adj.uses_grad_call = False
        adj.hip_blocked_cholesky_lds = None

        # extract name of source file
        adj.filename = inspect.getsourcefile(func) or "unknown source file"
        # get source file line number where function starts
        adj.fun_lineno = 0
        adj._shared_source = None
        if source is None:
            code = getattr(inspect.unwrap(func), "__code__", None)
            shared = _shared_source_for_code(code) if code is not None and not transformers else None
            if shared is not None:
                adj.source, adj.fun_lineno, adj.tree = shared.source, shared.fun_lineno, shared.tree
                adj._shared_source = shared
            else:
                adj.source, adj.fun_lineno, adj.tree = adj.extract_function_source(func)
                if code is not None and not transformers:
                    adj._shared_source = _SharedFunctionSource(adj.source, adj.fun_lineno, adj.tree)
                    _store_shared_source(code, adj._shared_source)
        else:
            # ensures that indented class methods can be parsed as kernels
            adj.source = textwrap.dedent(source)
            adj.tree = ast.parse(adj.source)

        if adj.source is None:
            raise WarpCodegenError(f"Expected source code for function '{func.__name__}', got None")

        # Indicates where the function definition starts (excludes decorators)
        adj.fun_def_lineno = None

        adj.source_lines = adj.source.splitlines()

        if transformers is None:
            transformers = []

        adj.transformers = transformers
        for transformer in transformers:
            adj.tree = transformer.visit(adj.tree)

        adj.fun_name = adj.tree.body[0].name

        # for keeping track of line number in function code
        adj.lineno = None

        # whether the forward code shall be used for the reverse pass and a custom
        # function signature is applied to the reverse version of the function
        adj.custom_reverse_mode = custom_reverse_mode
        # the number of function arguments that pertain to the forward function
        # input arguments (i.e. the number of arguments that are not adjoint arguments)
        adj.custom_reverse_num_input_args = custom_reverse_num_input_args

        # parse argument types
        argspec = get_full_arg_spec(func)

        # ensure all arguments are annotated
        if overload_annotations is None:
            # use source-level argument annotations
            if len(argspec.annotations) < len(argspec.args):
                raise WarpCodegenError(f"Incomplete argument annotations on function {adj.fun_name}")
            adj.arg_types = {k: v for k, v in argspec.annotations.items() if not (k == "return" and v is None)}
        else:
            # use overload argument annotations
            for arg_name in argspec.args:
                if arg_name not in overload_annotations:
                    raise WarpCodegenError(f"Incomplete overload annotations for function {adj.fun_name}")
            adj.arg_types = overload_annotations.copy()

        adj.args = []
        adj.symbols = {}
        # Names of parameters declared as wp.ref[T]. These are Reference(T) vars in
        # both adj.args and adj.symbols; generated C++ treats them as pointer
        # IR while Python-level semantics expose pass-by-reference.
        adj.ref_params: dict[str, Var] = {}

        for name, type in adj.arg_types.items():
            # skip return hint
            if name == "return":
                if issubclass(builtins.type(type), fixedarray):
                    _validate_array_parameter_annotation(type, f"Return annotation of '{adj.fun_name}'")
                continue

            _validate_array_parameter_annotation(type, f"Argument '{name}' of '{adj.fun_name}'")

            # add variable for argument
            arg = Var(name, type, requires_grad=False)
            arg.is_parameter = True
            adj.args.append(arg)

            if is_reference(type):
                adj.symbols[name] = arg
                adj.ref_params[name] = arg
                arg.ref_origin = _LValueOrigin.from_ref_parameter(arg)
            else:
                if is_array(type):
                    arg.ref_origin = _LValueOrigin.from_local(arg)
                # pre-populate symbol dictionary with function argument names
                # this is to avoid registering false references to overshadowed modules
                adj.symbols[name] = arg

        # Indicates whether there are unresolved static expressions in the function.
        # These stem from wp.static() expressions that could not be evaluated at declaration time.
        # This will signal to the module builder that this module needs to be rebuilt even if the module hash is unchanged.
        adj.has_unresolved_static_expressions = False

        # wp.static() expressions resolved at declaration time (replace_static_expressions),
        # keyed by source code string. Used for hashing. Immutable after __init__.
        adj.resolved_static_expressions: dict[str, Any] = {}
        if "static" in adj.source:
            adj.replace_static_expressions()

        # wp.static() expressions resolved during codegen (emit_Call) for expressions that
        # depend on loop variables; reset at the start of each build(). Used for hashing.
        # This is a list (not a dict) because the same source expression can evaluate to
        # different values across loop iterations — e.g. wp.static(values[i]) always has
        # key "values[i]" but a different value per iteration.
        adj.deferred_static_expressions: list[tuple[str, Any]] = []

        # Feature-specific deterministic lowering state.  Keep its policy and
        # helper metadata behind a small integration object so the core codegen
        # paths do not need to coordinate deterministic internals directly.
        adj.deterministic = DeterministicCodegen(adj)

        # Derived from ``adj.tree``; reset if the tree is mutated after it is populated.
        adj._syntax = None

    # allocate extra space for a builtin call that requires its
    # own shared memory space, we treat shared memory as a stack
    # where each call pushes and pops space off, the extra
    # quantity is the 'roofline' amount required for the entire kernel;
    # user-function calls are added by get_total_required_shared()
    def alloc_shared_extra(adj, num_bytes):
        adj.max_required_extra_shared_memory = max(adj.max_required_extra_shared_memory, num_bytes)

    # backward-pass counterpart of alloc_shared_extra()
    def alloc_shared_extra_backward(adj, num_bytes):
        adj.max_required_extra_shared_memory_backward = max(adj.max_required_extra_shared_memory_backward, num_bytes)

    # returns the number of bytes of shared memory required by this function's own tile
    # variables, excluding anything required by callees
    def get_own_required_shared(adj):
        own_shared = 0
        for var in adj.variables:
            if is_tile(var.type) and var.type.storage == "shared" and var.type.owner:
                if (
                    var not in adj.hip_register_indices
                    and var not in adj.hip_factor_rows
                    and var not in adj.hip_elided_indices
                ):
                    own_shared += var.type.size_in_bytes()
            elif is_tile_stack(var.type):
                own_shared += var.type.size_in_bytes()
        return own_shared

    # returns the total number of bytes for a function
    # based on it's own requirements + worst case
    # requirements of any dependent functions
    def get_total_required_shared(adj, memo=None):
        # callee frames are read here rather than at the call site: a tile returned by a callee shares its
        # type with the caller's variable, so the caller can still move it to shared storage afterwards
        if memo is None:
            # per traversal by default, so a callee is walked once and no total outlives a storage change;
            # pass one memo to several calls only when no storage can change between them
            memo = {}
        total = memo.get(adj)
        if total is None:
            extra = adj.max_required_extra_shared_memory
            for callee in adj.called_user_functions:
                extra = max(extra, callee.adj.get_total_required_shared(memo))
            total = adj.get_own_required_shared() + extra
            if (
                getattr(adj, "hip_blocked_cholesky_lds", None) is not None
                and not adj.emits_adjoint()
                and not adj.used_by_backward_kernel
                and not adj.force_adjoint_codegen
            ):
                from warp._src.hip_blocked_cholesky import WORKSPACE_BYTES  # noqa: PLC0415

                total = max(total, WORKSPACE_BYTES)
            memo[adj] = total
        return total

    # backward counterpart of get_total_required_shared();
    # callee frames come from ModuleBuilder._propagate_backward_shared_memory
    def get_total_required_shared_backward(adj):
        # x2: the reverse pass declares own tiles requires_grad, pairing each with an equal-sized gradient buffer
        return adj.get_own_required_shared() * 2 + adj.max_required_extra_shared_memory_backward

    @staticmethod
    def extract_function_source(func: Callable) -> tuple[str, int, ast.Module]:
        """Extract a function's source as ``inspect.getsourcelines`` would, but faster.

        Uses a ``co_lines()``-based heuristic to find the function's source slice
        without tokenizing, then verifies the slice by parsing it and checking
        that the parsed block starts with the target function. On any parse or
        validation failure the implementation falls back transparently to
        ``inspect.getsourcelines`` — so the only observable difference from the
        upstream behavior is throughput.

        Returns ``(source, fun_lineno, tree)`` where ``source`` is dedented and
        ``tree == ast.parse(source)``. Callers can rely on ``tree.body[0]`` being
        a ``FunctionDef`` / ``AsyncFunctionDef`` with ``name == func.__code__.co_name``.

        ``inspect.unwrap`` is applied before reading ``__code__`` so the fast path
        matches ``inspect.getsourcelines``'s semantics for ``__wrapped__`` chains
        (e.g. ``functools.wraps``-decorated functions).

        **Correctness.** The fast path's slice either parses to the target
        function or it is rejected. The argument:

        - The slice always covers ``[co_firstlineno, max_line]`` where
          ``max_line = max(line for *,*,line in code.co_lines())``. By PEP 626
          every bytecode instruction has a line in ``co_lines()``, so the slice
          contains every executable statement of ``func``.
        - If ``ast.parse`` succeeds and ``body[0]`` is a ``FunctionDef`` /
          ``AsyncFunctionDef`` whose ``name == code.co_name``, the parsed block
          starts at the target function and its body contains every executable
          statement of ``func``. Any content the forward walk overshot into
          ``body[1:]`` is ignored by downstream code, which only ever reads
          ``body[0]``.
        - The slice can be *wrong* only if the forward walk stops *inside* the
          function body. The walk stops at the first non-blank line at indent
          ``<= base_indent`` (a comment at that indent counts — it terminates
          the suite just as code would), and it only ever scans forward from
          ``max_line``, the last line carrying bytecode. So by Python's grammar
          such a stop can land inside the function only if the line lies within
          an unclosed multi-line string or bracket expression that began at or
          before ``max_line``. Either case leaves the slice ending in an
          unclosed token, so ``ast.parse`` raises ``SyntaxError``.
        - ``SyntaxError`` triggers the fallback to
          :meth:`_inspect_extract_function_source`, which is the upstream
          ``inspect.getsourcelines`` behavior.

        So: parse + target-function validation success ⟹ correct slice; parse or
        validation failure ⟹ fallback. The slow path is also parsed; if *that*
        fails, the function itself has a syntax error and we let it propagate.
        """
        try:
            code = inspect.unwrap(func).__code__
        except (AttributeError, ValueError):
            code = None
        if code is not None:
            fast = Adjoint._try_extract_function_source(code)
            if fast is not None:
                fast_source, fast_lineno = fast
                dedented = textwrap.dedent(fast_source)
                try:
                    tree = ast.parse(dedented)
                except SyntaxError:
                    pass
                else:
                    if (
                        tree.body
                        and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
                        and tree.body[0].name == code.co_name
                    ):
                        return dedented, fast_lineno, tree
        source, fun_lineno = Adjoint._inspect_extract_function_source(func)
        dedented = textwrap.dedent(source)
        return dedented, fun_lineno, ast.parse(dedented)

    @staticmethod
    def _inspect_extract_function_source(func: Callable) -> tuple[str, int]:
        """Tokenizer-driven extraction via ``inspect.getsourcelines``. Default slow
        path for :meth:`extract_function_source` and the recovery path used when
        the fast extractor produces an unparsable slice.
        """
        try:
            source_lines, fun_lineno = inspect.getsourcelines(func)
        except OSError as e:
            raise RuntimeError(
                "Directly evaluating Warp code defined as a string using `exec()` is not supported, "
                "please save it to a file and use `importlib` if needed."
            ) from e
        return "".join(source_lines), fun_lineno

    @staticmethod
    def _try_extract_function_source(code: types.CodeType) -> tuple[str, int] | None:
        """Best-effort extraction of a function's source slice via ``co_lines()`` + linecache.

        Returns ``None`` when the file isn't in ``linecache``, ``co_firstlineno``
        is out of range, the def line is blank, or ``max_line < co_firstlineno``.
        Otherwise returns ``(source, co_firstlineno)`` where ``source`` covers
        ``[co_firstlineno, end]`` for some ``end >= max_line``. The slice is *not*
        guaranteed parseable — the parse-time fallback in
        :meth:`extract_function_source` catches every heuristic miss (see that
        method's docstring for the proof).
        """
        if not (code.co_filename.startswith("<") and code.co_filename.endswith(">")):
            linecache.checkcache(code.co_filename)
        lines = linecache.getlines(code.co_filename)
        start = code.co_firstlineno - 1
        if not lines or not (0 <= start < len(lines)):
            return None
        first = lines[start]
        stripped = first.lstrip()
        if not stripped:
            return None
        base_indent = len(first) - len(stripped)

        max_line = max((ln for _, _, ln in code.co_lines() if ln is not None), default=0)
        if max_line < code.co_firstlineno:
            return None

        # End at the first non-blank line at indent <= base_indent past max_line.
        end = max_line
        while end < len(lines):
            s = lines[end].lstrip()
            if s and len(lines[end]) - len(s) <= base_indent:
                break
            end += 1
        # inspect.getblock excludes trailing blanks; match that.
        while end > max_line and not lines[end - 1].strip():
            end -= 1

        return "".join(lines[start:end]), code.co_firstlineno

    # generate function ssa form and adjoint
    @synchronized(_codegen_lock)
    def build(adj, builder, default_builder_options=None, callable_arg_values=None):
        # arg Var read/write flags are held during module rebuilds, so we reset here before rebuilding
        for arg in adj.args:
            arg.is_read = False
            arg.is_write = False

        if callable_arg_values is None:
            callable_arg_values = getattr(adj, "callable_arg_values", None)

        adj.builder = builder

        if default_builder_options is None:
            default_builder_options = {}

        if adj.builder:
            adj.builder_options = adj.builder.options
        else:
            adj.builder_options = default_builder_options

        global options
        options = adj.builder_options

        adj.deterministic.begin_build(adj.builder_options)

        adj.symbols = {}  # map from symbols to adjoint variables
        adj.variables = []  # list of local variables (in order)
        adj.hip_scalar_reads_only = (
            str(adj.builder_options.get("output_arch")).partition(":")[0] in ("gfx1036", "gfx1201")
            and adj.builder_options.get("mode") != "debug"
            and not adj.builder_options.get("verify_autograd_array_access")
            and not adj.builder_options.get("verify_fp")
        )
        adj.hip_scalar_calls = (
            set() if options.get("output_arch") == "gfx1201" and options.get("hip_coalesce_local_fp32") else None
        )
        adj.hip_coordinate_accesses = [] if adj.hip_scalar_calls is not None else None
        adj.hip_tid_statement = None
        adj.hip_gather_candidates = []
        adj.hip_direct_cholesky_candidates = []
        adj.hip_index_gather_candidates = []
        adj.hip_csr_candidates = []
        adj.hip_sparse_pair = None
        adj.hip_blocked_cholesky_lds = None
        adj.hip_register_indices = set()
        adj.hip_elided_indices = set()
        adj.hip_factor_rows = set()
        adj.deferred_static_expressions = []
        # A constant range above max_unroll can justify a linear/contiguous
        # CPU source specialization. LLVM's loop vectorizer runs independently
        # at O2/O3; this flag does not restrict which loops it may vectorize.
        adj.has_non_unrolled_constant_loop = False

        adj.return_var = None  # return type for function or kernel
        adj.loop_symbols = []  # symbols at the start of each loop
        adj.loop_const_iter_symbols = (
            set()
        )  # constant iteration variables for static loops (mutating them does not raise an error)

        # blocks
        adj.blocks = [Block()]
        adj.loop_blocks = []
        adj.hip_predict_rows = set()
        adj.hip_wave_lds_disqualified = set()
        adj.hip_wave_lds_row_sites = []
        adj.hip_lane_col_sites = []
        adj.hip_tid_axis0_mutated = False
        adj.hip_lane_col_mutated = False
        adj.hip_chol_h_inc_sites = []
        adj.hip_chol_h_inc_disqualified = set()
        adj.hip_chol_user_calls = []
        adj.hip_chol_tid0_mutated = False
        adj.hip_chol_inc_fast = None

        # holds current indent level
        adj.indentation = ""

        # used to generate new label indices
        adj.label_count = 0

        # tracks how much additional shared memory is required by any dependent function calls
        adj.max_required_extra_shared_memory = 0

        # backward-pass counterpart, resolved by ModuleBuilder._propagate_backward_shared_memory
        adj.max_required_extra_shared_memory_backward = 0

        # recorded at call sites for ModuleBuilder's post-build propagation passes
        adj.called_user_functions = {}

        # Exact launch metadata derived from calls reached by this build.
        adj.uses_tid = False
        adj.uses_scalar_tid = False

        # wp.ref[T] callees lacking a manual adjoint; rejected post-build, once used_by_backward_kernel is final
        adj.unvalidated_ref_calls = []

        # Slot overwrites that cannot generate an adjoint. Backward use may
        # only become known after a shared helper has already been built.
        adj.slot_augassign_error: str | None = None

        # Function-specialized functions replace selected argument Vars with
        # Function objects so calls like `op(x)` resolve statically.
        for a in adj.args:
            if callable_arg_values is not None and a.label in callable_arg_values:
                adj.symbols[a.label] = callable_arg_values[a.label]
            else:
                adj.symbols[a.label] = a

        # recursively evaluate function body
        try:
            adj.eval(adj.tree.body[0])

            # After evaluating the whole function we can validate the return
            # type. This needs to happen before actually writing the generated
            # code to the CUDA/C++ file to avoid a broken function from affecting
            # the compilation of valid ones.
            adj._validate_return_type()
            if (
                adj.hip_gather_candidates
                or adj.hip_index_gather_candidates
                or adj.hip_direct_cholesky_candidates
            ) and adj.builder_options.get("mode", "release") == "release":
                adj.finalize_hip_gather_storage()
            if adj.hip_csr_candidates:
                adj.finalize_hip_csr_burst()
            if adj.hip_sparse_pair:
                from warp._src.hip_sparse_pair import finish_pair
                finish_pair(adj)
            if (
                adj.builder is not None
                and not adj.builder._is_kernel(adj)
                and str(adj.builder_options.get("output_arch", "")).partition(":")[0] == "gfx1201"
                and adj.builder_options.get("block_dim") == 32
            ):
                from warp._src.hip_blocked_cholesky import match_blocked_cholesky  # noqa: PLC0415

                adj.hip_blocked_cholesky_lds = match_blocked_cholesky(adj)
            adj.deterministic.end_build()

        except Exception as original_exc:
            try:
                # Enhance the original exception with parser context before re-raising.
                # 'from None' is used to suppress Python's chained exceptions for a cleaner error output.
                raise adj.with_location(original_exc).with_traceback(original_exc.__traceback__) from None
            finally:
                adj.builder = None

        if builder is not None:
            for a in adj.args:
                if isinstance(a.type, Struct):
                    builder.build_struct_recursive(a.type)
                elif warp._src.types.is_array(a.type) and isinstance(a.type.dtype, Struct):
                    builder.build_struct_recursive(a.type.dtype)

            # release builder reference for GC
            adj.builder = None

    def _validate_return_type(adj):
        """Validate function return type annotation against actual return values.

        This validation happens during build() (before C++ code generation) so the
        error names the annotation that is wrong, rather than surfacing later as a
        C++ reference to a function the module never emitted.
        """
        if adj.return_var is not None and "return" in adj.arg_types:
            if get_origin(adj.arg_types["return"]) is tuple:
                if len(get_args(adj.arg_types["return"])) != len(adj.return_var):
                    raise WarpCodegenError(
                        f"The function `{adj.fun_name}` has its return type "
                        f"annotated as a tuple of {len(get_args(adj.arg_types['return']))} elements "
                        f"but the code returns {len(adj.return_var)} values."
                    )
                elif not types_equal_generic(adj.arg_types["return"], tuple(x.type for x in adj.return_var)):
                    raise WarpCodegenError(
                        f"The function `{adj.fun_name}` has its return type "
                        f"annotated as `{warp._src.context.type_str(adj.arg_types['return'])}` "
                        f"but the code returns a tuple with types `({', '.join(warp._src.context.type_str(x.type) for x in adj.return_var)})`."
                    )
            elif len(adj.return_var) > 1 and get_origin(adj.arg_types["return"]) is not tuple:
                raise WarpCodegenError(
                    f"The function `{adj.fun_name}` has its return type "
                    f"annotated as `{warp._src.context.type_str(adj.arg_types['return'])}` "
                    f"but the code returns {len(adj.return_var)} values."
                )
            elif (
                isinstance(adj.return_var[0].type, warp._src.types.fixedarray)
                and concrete_array_type(adj.arg_types["return"]) is warp._src.types.array
            ):
                # If the return statement yields a `fixedarray` while the function is annotated
                # to return a standard `array`, then raise an error since the `fixedarray` storage
                # allocated on the stack will be freed once the function exits, meaning that the
                # resulting `array` instance will point to an invalid data.
                raise WarpCodegenError(
                    f"The function `{adj.fun_name}` returns a fixed-size array "
                    f"whereas it has its return type annotated as "
                    f"`{warp._src.context.type_str(adj.arg_types['return'])}`."
                )
            elif not types_equal(adj.arg_types["return"], adj.return_var[0].type):
                # A concrete query-kind value may be returned where the annotation
                # is its erased parent; the annotation decides what callers see.
                if type_erased_parent(adj.return_var[0].type) is not adj.arg_types["return"]:
                    raise WarpCodegenError(
                        f"The function `{adj.fun_name}` has its return type "
                        f"annotated as `{warp._src.context.type_str(adj.arg_types['return'])}` "
                        f"but the code returns a value of type `{warp._src.context.type_str(adj.return_var[0].type)}`."
                    )

    # code generation methods
    def format_template(adj, template, input_vars, output_var):
        # output var is always the 0th index
        args = [output_var, *input_vars]
        s = template.format(*args)

        return s

    # generates a list of formatted args
    def format_args(adj, prefix, args, *, call_mode="forward"):
        arg_strs = []

        for a in args:
            if isinstance(a, str):
                arg_strs.append(a)
            elif isinstance(a, warp._src.context.Function):
                # functions don't have a var_ prefix so strip it off here
                if prefix == "var":
                    if call_mode == "forward":
                        arg_strs.append(f"{a.namespace}{a.native_func}")
                    else:
                        arg_strs.append(adj.replay_function(a, reverse=call_mode == "reverse"))
                else:
                    arg_strs.append(f"{a.namespace}{prefix}_{a.native_func}")
            elif is_reference(a.type):
                arg_strs.append(a.emit(prefix))
            elif isinstance(a, Var):
                arg_strs.append(a.emit(prefix))
            else:
                raise WarpCodegenTypeError(f"Arguments must be variables or functions, got {type(a)}")

        return arg_strs

    def replay_function(adj, func, native_name=None, *, reverse=False):
        """Select the emitted replay target and record any automatic forward call."""
        name = native_name or func.native_func
        if func.custom_replay_func is not None or func.replay_snippet is not None:
            return f"{func.namespace}replay_{name}"
        if not func.is_builtin() or getattr(func, "_external_builtin_contract", None) is not None:
            calls = adj.blocks[-1].reverse_calls if reverse else adj.blocks[-1].replay_calls
            calls.add((func, False))
        return f"{func.namespace}{name}"

    # generates argument string for a forward function call
    def format_forward_call_args(adj, args, use_initializer_list, *, replay=False):
        arg_str = ", ".join(adj.format_args("var", args, call_mode="replay" if replay else "forward"))
        if use_initializer_list:
            return f"{{{arg_str}}}"
        return arg_str

    # generates argument string for a reverse function call
    def format_reverse_call_args(
        adj,
        args_var,
        args,
        args_out,
        use_initializer_list,
        extra_args=None,
        has_output_args=True,
        require_original_output_arg=False,
    ):
        if extra_args is None:
            extra_args = []
        # Native adjoints can invoke their primal callable to recompute outputs.
        # Use its replay implementation while retaining adj_<original> below.
        formatted_var = adj.format_args("var", args_var, call_mode="reverse")
        formatted_extra = adj.format_args("var", extra_args)
        formatted_out = []
        if has_output_args and (require_original_output_arg or len(args_out) > 1):
            formatted_out = adj.format_args("var", args_out)
        formatted_var_adj = adj.format_args(
            "&adj" if use_initializer_list else "adj",
            args,
        )
        formatted_out_adj = adj.format_args("adj", args_out)

        if len(formatted_var_adj) == 0 and len(formatted_out_adj) == 0:
            # there are no adjoint arguments, so we don't need to call the reverse function
            return None

        if use_initializer_list:
            var_str = f"{{{', '.join(formatted_var)}}}"
            extra_str = ", ".join(formatted_extra)
            out_str = f"{{{', '.join(formatted_out)}}}"
            adj_str = f"{{{', '.join(formatted_var_adj)}}}"
            out_adj_str = ", ".join(formatted_out_adj)
            if len(args_out) > 1:
                arg_str = ", ".join(x for x in [var_str, extra_str, out_str, adj_str, out_adj_str] if x)
            else:
                arg_str = ", ".join(x for x in [var_str, extra_str, adj_str, out_adj_str] if x)
        else:
            arg_str = ", ".join(formatted_var + formatted_extra + formatted_out + formatted_var_adj + formatted_out_adj)
        return arg_str

    def indent(adj):
        adj.indentation = adj.indentation + "    "

    def dedent(adj):
        adj.indentation = adj.indentation[:-4]

    def begin_block(adj, name="block"):
        b = Block()

        # give block a unique id
        b.label = name + "_" + str(adj.label_count)
        adj.label_count += 1

        adj.blocks.append(b)
        return b

    def end_block(adj):
        return adj.blocks.pop()

    def add_var(adj, type=None, constant=None):
        index = len(adj.variables)
        name = str(index)

        # allocate new variable
        v = Var(name, type=type, constant=constant, relative_lineno=adj.lineno)

        adj.variables.append(v)

        adj.blocks[-1].vars.append(v)

        return v

    def register_var(adj, var):
        # We sometimes initialize `Var` instances that might be thrown away
        # afterwards, so this method allows to defer their registration among
        # the list of primal vars until later on, instead of registering them
        # immediately if we were to use `adj.add_var()` or `adj.add_constant()`.

        if isinstance(var, (Reference, warp._src.context.Function)):
            return var

        if isinstance(var, int):
            return adj.add_constant(var)

        if isinstance(var, float):
            return adj.add_constant(var)

        if var.label is None:
            return adj.add_var(var.type, var.constant)

        return var

    def get_line_directive(adj, statement: str, relative_lineno: int | None = None) -> str | None:
        """Get a line directive for the given statement.

        Args:
            statement: The statement to get the line directive for.
            relative_lineno: The line number of the statement relative to the function.

        Returns:
            A line directive for the given statement, or None if no line directive is needed.
        """

        if adj.filename == "unknown source file" or adj.fun_lineno == 0:
            # Early return if function is not associated with a source file or is otherwise invalid
            # TODO: Get line directives working with wp.map() functions
            return None

        # lineinfo is enabled by default in debug mode regardless of the builder option, don't want to unnecessarily
        # emit line directives in generated code if it's not being compiled with line information
        build_mode = adj.builder_options.get("mode", "release")

        lineinfo_enabled = adj.builder_options.get("lineinfo", False) or build_mode == "debug"

        if relative_lineno is not None and lineinfo_enabled and adj.builder_options.get("line_directives", True):
            is_comment = statement.strip().startswith("//")
            if not is_comment:
                line = relative_lineno + adj.fun_lineno
                escaped_path = _escape_line_directive_filename(adj.filename)
                return f'#line {line} "{escaped_path}"'
        return None

    def add_forward(adj, statement: str, replay: str | None = None, skip_replay: builtins.bool = False) -> None:
        """Append a statement to the forward pass."""

        if line_directive := adj.get_line_directive(statement, adj.lineno):
            adj.blocks[-1].body_forward.append(line_directive)

        adj.blocks[-1].body_forward.append(adj.indentation + statement)

        if not skip_replay:
            if line_directive:
                adj.blocks[-1].body_replay.append(line_directive)

            if replay:
                # if custom replay specified then output it
                adj.blocks[-1].body_replay.append(adj.indentation + replay)
            else:
                # by default just replay the original statement
                adj.blocks[-1].body_replay.append(adj.indentation + statement)

    # append a statement to the reverse pass
    def add_reverse(adj, statement: str) -> None:
        """Append a statement to the reverse pass."""

        adj.blocks[-1].body_reverse.append(adj.indentation + statement)

        if line_directive := adj.get_line_directive(statement, adj.lineno):
            adj.blocks[-1].body_reverse.append(line_directive)

    def array_slot_adjoint(adj, root: Var) -> str:
        """Resolve gradient storage for a component update without rebinding descriptors.

        A missing enclosing gradient falls back to the primal array's ``grad``
        pointer in the native slot adjoint, matching whole-array stores.
        """
        origin = adj.reference_origin_for_var(root)
        if origin is None:
            return root.emit_adj()
        array_type = strip_reference(root.type)
        adjoint_expression = origin.root.emit_adj()
        if origin.root_is_ref_parameter:
            adjoint_expression = f"*({adjoint_expression})"
        if not origin.steps:
            return adjoint_expression

        current_type = strip_reference(origin.root.type)
        statements = [f"auto slot_adj_0 = {adjoint_expression};"]
        for index, step in enumerate(origin.steps):
            source = f"slot_adj_{index}"
            if step.kind in ("array", "view"):
                # Fabric views return plain arrays, but their source descriptors
                # do not carry gradient storage. Use the native slot fallback.
                if not warp._src.types.matches_array_class(current_type, warp._src.types.array):
                    return root.emit_adj()
                statements.append(f"if (!{source}.data) return {{}};")
                if step.kind == "array":
                    current_type = current_type.dtype
            elif step.kind == "field":
                current_type = strip_reference(_aggregate_vars(current_type)[step.payload].type)
            else:
                return root.emit_adj()
            # Integer-indexed views require an lvalue descriptor. Materialize
            # each step locally so chained views remain valid C++ expressions.
            statements.append(f"auto slot_adj_{index + 1} = {origin._emit_step_lvalue(source, step)};")
        statements.append(f"return slot_adj_{len(origin.steps)};")
        return f"([&]() -> {Var.type_to_ctype(array_type)} {{ {' '.join(statements)} }}())"

    def add_constant(adj, n):
        output = adj.add_var(type=get_arg_type(n), constant=n)
        return output

    @functools.cached_property
    def has_source_loop(adj):
        return any(isinstance(node, (ast.For, ast.While)) for node in ast.walk(adj.tree))

    def load(adj, var):
        if is_reference(var.type):
            if var.element_source is None:
                var = adj.add_builtin_call("load", [var])
            else:
                array, ndim = var.element_source
                var = adj.add_builtin_call("load", [var, array, adj.add_constant(ndim)])
        return var

    def add_comp(adj, op_strings, left, comps):
        output = adj.add_var(builtins.bool)

        left = adj.load(left)
        s = output.emit() + " = " + ("(" * len(comps)) + left.emit() + " "

        prev_comp_var = None

        for op, comp in zip(op_strings, comps, strict=True):
            if prev_comp_var:
                # We restrict chaining to operands of the same type
                if prev_comp_var.type is comp.type:
                    prev_comp_var = adj.load(prev_comp_var)
                    comp_var = adj.load(comp)
                    s += "&& (" + prev_comp_var.emit() + " " + op + " " + comp_var.emit() + ")) "
                else:
                    raise WarpCodegenTypeError(
                        f"Cannot chain comparisons of unequal types: {prev_comp_var.type} {op} {comp.type}."
                    )
            else:
                comp_var = adj.load(comp)
                s += op + " " + comp_var.emit() + ") "

            prev_comp_var = comp_var

        s = s.rstrip() + ";"

        adj.add_forward(s)

        return output

    def resolve_func(adj, func, arg_types, kwarg_types, min_outputs):
        if not func.is_builtin():
            # user-defined function
            overload = func.get_overload(arg_types, kwarg_types)
            if overload is not None:
                return overload
        else:
            # if func is overloaded then perform overload resolution here
            # we validate argument types before they go to generated native code
            # Two passes: exact type matches first, then let concrete query-kind
            # arguments bind to parameters typed as their erased parent, so a
            # parent-typed overload can never steal a call from a specialized one.
            for allow_erasure in (False, True):
                for f in func.overloads:
                    # skip type checking for variadic functions
                    if not f.variadic:
                        # check argument counts match are compatible (may be some default args)
                        if len(f.input_types) < len(arg_types) + len(kwarg_types):
                            continue

                        if not func_match_args(f, arg_types, kwarg_types, allow_erasure=allow_erasure):
                            continue

                    # check output dimensions match expectations
                    if min_outputs:
                        value_type = f.value_func(None, None)
                        if not isinstance(value_type, Sequence) or len(value_type) != min_outputs:
                            continue

                    # found a match, use it
                    return f

        # unresolved function, report error
        arg_type_reprs = []

        for x in itertools.chain(arg_types, kwarg_types.values()):
            if isinstance(x, warp._src.context.Function):
                arg_type_reprs.append("function")
            else:
                # shorten Warp primitive type names
                if isinstance(x, Sequence):
                    if len(x) != 1:
                        raise WarpCodegenError("Argument must not be the result from a multi-valued function")
                    arg_type = x[0]
                else:
                    arg_type = x

                arg_type_reprs.append(type_repr(arg_type))

        raise WarpCodegenError(
            f"Couldn't find function overload for '{func.key}' that matched inputs with types: [{', '.join(arg_type_reprs)}]"
        )

    @staticmethod
    def has_manual_ref_adjoint(func):
        if func.custom_grad_func is not None:
            return True

        return func.native_snippet is not None and func.adj_native_snippet is not None

    def emit_ref_adjoint_pointer(adj, var, prelude: list[str] | None = None):
        if var.ref_origin is None:
            raise WarpCodegenError(
                f"Internal error: missing adjoint storage expression for reference argument '{var.label}'"
            )

        return var.ref_origin.emit_adjoint_pointer(adj, var, prelude=prelude)

    def reference_origin_for_var(adj, var):
        """Return the lvalue origin for *var*, or ``None`` if it is not addressable.

        For Reference(T) vars the origin is stored directly on the var.
        For value-typed vars:
        - Named locals (in adj.symbols) are copies; their lvalue is their own
          storage regardless of any ref_origin inherited from the expression
          they were initialised from.
        - Anonymous temporaries propagate ref_origin (enabling chained access
          like ``arr[i].vec.y`` where intermediate results are never named).
        """
        if not isinstance(var, Var):
            return None

        if is_reference(var.type):
            return var.ref_origin  # Reference: stored origin (may be None)

        # Array-typed vars are descriptors, so named aliases and views keep
        # the provenance of the array storage they reference.
        if is_array(var.type) and var.ref_origin is not None:
            return var.ref_origin

        # Value-typed: named locals are copies — address their own storage.
        for symbol in adj.symbols.values():
            if symbol is var:
                return _LValueOrigin.from_local(var)

        # Anonymous temp: propagate ref_origin for chaining (may be None).
        return var.ref_origin

    def emit_addressable_reference(adj, node, var=None, expected_type=None, purpose="reference argument"):
        _err = (
            f"{purpose} requires an addressable expression "
            "(local variable, array element, struct field, or wp.ref[T] parameter)"
        )

        if node is None and var is None:
            raise WarpCodegenError(_err)

        if var is None:
            if not isinstance(node, (ast.Name, ast.Subscript, ast.Attribute)):
                raise WarpCodegenError(_err)
            var = adj.eval(node)

        if not isinstance(var, Var):
            raise WarpCodegenError(_err)

        if isinstance(node, ast.Name) and var.constant is not None:
            constructor = type_repr(var.type)
            if var.type in scalar_types:
                constructor = f"wp.{constructor}"
            raise WarpCodegenError(
                f"Error taking a mutable reference to constant local '{node.id}', use the following syntax: "
                f"{node.id} = {constructor}({var.constant!r}) to declare a dynamic variable"
            )

        if is_reference(var.type):
            # Already a Reference(T): struct fields, array elements, ref params.
            if var.ref_origin is None:
                raise WarpCodegenError(_err)
            ref_var = var
        elif var.ref_origin is not None and not isinstance(node, ast.Name):
            # Value-typed SSA with a traced lvalue origin from a direct expression
            # (ast.Attribute or ast.Subscript). Named local bindings (ast.Name) are
            # copies — their storage is addressed via Branch 3, not through the origin.
            ref_var = Var(var.ref_origin.emit_pointer(), Reference(var.type), prefix=False)
            ref_var.ref_origin = var.ref_origin
        elif isinstance(node, ast.Name):
            # Plain value-typed local variable (including named bindings of extracted
            # components): var came from adj.symbols[node.id] and its storage is
            # directly addressable. Named variables are copies, never aliases.
            ref_origin = _LValueOrigin.from_local(var)
            ref_var = Var(ref_origin.emit_pointer(), Reference(var.type), prefix=False)
            ref_var.ref_origin = ref_origin
        else:
            raise WarpCodegenError(_err)

        if expected_type is not None and not types_equal(ref_var.type.value_type, expected_type.value_type):
            raise WarpCodegenTypeError(
                f"{purpose} expects {type_repr(expected_type.value_type)}, got {type_repr(ref_var.type.value_type)}"
            )

        return ref_var

    def resolve_call(adj, func, args, kwargs, type_args=None, min_outputs=None, arg_nodes=None, kwarg_nodes=None):
        # Extract the types and values passed as arguments to the function call.
        arg_types = tuple(get_arg_type(x) for x in args)
        kwarg_types = {k: get_arg_type(v) for k, v in kwargs.items()}

        # Resolve the exact function signature among any existing overload.
        func = adj.resolve_func(func, arg_types, kwarg_types, min_outputs)

        # Bind the positional and keyword arguments to the function's signature
        # in order to process them as Python does it.
        bound_args: inspect.BoundArguments = func.signature.bind(*args, **kwargs)
        if arg_nodes is not None or kwarg_nodes is not None:
            bound_arg_nodes = func.signature.bind(*(arg_nodes or ()), **(kwarg_nodes or {})).arguments
        else:
            bound_arg_nodes = {}

        if type_args is None:
            type_args = {}

        # Type args are the "compile time" argument values we get from codegen.
        # For example, when calling `wp.vec3f(...)` from within a kernel,
        # this translates in fact to calling the `vector()` built-in augmented
        # with the type args `length=3, dtype=float`.
        # Eventually, these need to be passed to the underlying C++ function,
        # so we update the arguments with the type args here.
        if type_args:
            for arg in type_args:
                if arg in bound_args.arguments:
                    # In case of conflict, ideally we'd throw an error since
                    # what comes from codegen should be the source of truth
                    # and users also passing the same value as an argument
                    # is redundant (e.g.: `wp.mat22(shape=(2, 2))`).
                    # However, for backward compatibility, we allow that form
                    # as long as the values are equal.
                    if values_check_equal(get_arg_value(bound_args.arguments[arg]), type_args[arg]):
                        continue

                    raise RuntimeError(
                        f"Remove the extraneous `{arg}` parameter "
                        f"when calling the templated version of "
                        f"`wp.{func.native_func}()`"
                    )

            type_vars = {k: Var(None, type=type(v), constant=v) for k, v in type_args.items()}
            apply_defaults(bound_args, type_vars)

        if func.defaults:
            default_vars = {
                k: get_default_arg_value(func, k, v)
                for k, v in func.defaults.items()
                if k not in bound_args.arguments and v is not None
            }
            apply_defaults(bound_args, default_vars)

        bound_args = bound_args.arguments
        callable_arg_values = get_callable_arg_values(func, bound_args)
        if callable_arg_values is not None:
            func = specialize_callable_func(func, callable_arg_values)

        return func, bound_args, bound_arg_nodes

    def emits_adjoint(adj) -> bool:
        """Return whether the adjoint of this function is generated.

        A custom gradient replaces the generated adjoint of its function, and a function that
        calls ``wp.grad()`` has none. Whether a kernel with the backward pass enabled or
        ``wp.grad()`` reaches the function is only final once
        :class:`~warp._src.context.ModuleBuilder` has built the whole module.

        This does not describe a kernel, whose adjoint follows its ``enable_backward`` option.
        """
        if adj.skip_reverse_codegen or adj.custom_reverse_mode:
            return False
        return (adj.used_by_backward_kernel or adj.force_adjoint_codegen) and not adj.uses_grad_call

    def with_location(adj, error: Exception) -> Exception:
        """Return a copy of ``error`` whose message starts with the line of this code being built."""
        lineno = adj.lineno + adj.fun_lineno
        line = adj.source_lines[adj.lineno]
        msg = f'Error while parsing function "{adj.fun_name}" at {adj.filename}:{lineno}:\n{line}\n'
        return type(error)(";".join([msg] + [str(a) for a in error.args]))

    def lto_dispatch_options(adj) -> LtoDispatchOptions:
        """Return the options for a builtin's ``lto_dispatch_func`` called while building this code.

        These are the builder options with ``enable_backward`` replaced by whether this code's
        adjoint can be emitted, which decides whether the dispatch builds adjoint LTOs. The module
        option alone misses a kernel's own ``enable_backward``.
        """
        # builds without a module builder only infer types and metadata, and their code is not compiled
        enable_backward = adj.builder is not None and adj.builder.lto_enable_backward(adj)
        return LtoDispatchOptions(adj.builder_options | {"enable_backward": enable_backward})

    def lto_dispatch(adj, func, return_type, output_list, bound_args):
        """Return the result of a builtin's ``lto_dispatch_func`` for a call in this code.

        A dispatch that cannot build the adjoint LTOs it is asked for raises
        :class:`AdjointUnsupportedError`. That only matters if the adjoint of this code is emitted,
        so the builder gets the error and the dispatch runs again without adjoint LTOs.
        """
        options = adj.lto_dispatch_options()
        args = (func.input_types, return_type, output_list, bound_args)
        try:
            dispatched = func.lto_dispatch_func(*args, options=options, builder=adj.builder)
        except AdjointUnsupportedError as refusal:
            adj.builder.adjoint_unsupported(adj, TypeError(*refusal.args))
            options = LtoDispatchOptions(adj.builder_options | {"enable_backward": False})
            dispatched = func.lto_dispatch_func(*args, options=options, builder=adj.builder)

        # only a dispatch that asked can have left out adjoint LTOs
        if adj.builder is not None and options.skipped_backward:
            adj.builder.adjoints_without_adjoint_ltos.add(adj)
        return dispatched

    def finalize_hip_gather_storage(adj):
        """Keep single-use indices in registers only when the entire forward body proves they cannot escape."""
        body = adj.blocks[0].body_forward
        statements = [(i, stmt) for i, stmt in enumerate(body) if not stmt.lstrip().startswith(("//", "#line"))]
        # A loop back-edge can extend a tile's lifetime across iterations.
        if any(re.search(r"\bgoto\b", stmt) for _, stmt in statements):
            return
        has_cf_anywhere = any("{" in stmt or "}" in stmt or re.search(r"\breturn\b", stmt) for _, stmt in statements)

        def has_cf_from(start_idx):
            return any(
                "{" in stmt or "}" in stmt or re.search(r"\breturn\b", stmt)
                for i, stmt in statements
                if i >= start_idx
            )

        def uses(var):
            token = re.compile(rf"\b{re.escape(var.emit())}\b")
            return [i for i, stmt in statements if token.search(stmt)]

        for item in adj.hip_gather_candidates:
            if len(item) == 6:
                if has_cf_anywhere:
                    continue
                candidate, matrix, upper, solve, rhs, result = item
                (indices, load, gather), flat, reshape = candidate
                if uses(indices) != [load[0], gather[0]]:
                    continue
                if upper and uses(flat) == [gather[0], reshape] and uses(matrix) == [reshape, solve]:
                    # The flat allocation and its only reshape have no observer of the in-place factor.
                    # Gather the live triangle directly into the lanes that consume its columns.
                    adj.hip_factor_rows.update((indices, flat))
                    body[load[0]] = load[2]
                    body[gather[0]] = gather[2]
                    body[reshape] = ""
                    pivots = "" if adj.builder_options.get("fast_math", False) else "<true>"
                    body[solve] = f"wp::hip_cholesky_solve_rows{pivots}({flat.emit()}, {rhs.emit()}, {result.emit()});"
                else:
                    adj.hip_register_indices.add(indices)
                    body[load[0]] = load[1]
                    body[gather[0]] = gather[1]
            else:
                candidate, matrix, upper, solve, rhs, result, factor_index, n = item
                (indices, load, gather), flat, reshape = candidate
                if has_cf_from(load[0]):
                    continue
                idx_args = getattr(indices, "hip_index_load_args", None)
                gather_args = getattr(flat, "hip_indexed_gather_args", None)
                if (
                    idx_args is not None
                    and gather_args is not None
                    and uses(indices) == [load[0], gather[0]]
                    and uses(flat) == [gather[0], reshape]
                    and uses(matrix) == [reshape, solve]
                ):
                    adj.hip_elided_indices.update((indices, flat, matrix))
                    body[load[0]] = ""
                    body[gather[0]] = ""
                    body[reshape] = ""
                    body[factor_index] = ""
                    upper_str = "true" if upper else "false"
                    bc_str = "true" if idx_args[2] else "false"
                    body[solve] = (
                        f"{result.emit()} = wp::hip_wave32_cholesky_solve_indexed<{n}, {upper_str}, {bc_str}>("
                        f"{gather_args[0].emit()}, {idx_args[0].emit()}, {idx_args[1].emit()}, "
                        f"{gather_args[1].emit()}, {rhs.emit()}, {result.emit()});"
                    )

        for direct, matrix, upper, solve, rhs, result, factor_index, n in adj.hip_direct_cholesky_candidates:
            load_idx, src_2d, off0, off1, mat_bc = direct
            if has_cf_from(load_idx):
                continue
            if any(not line.lstrip().startswith(("//", "#line")) for line in body[load_idx + 1 : factor_index]):
                continue
            if uses(matrix) == [load_idx, solve]:
                adj.hip_elided_indices.add(matrix)
                body[load_idx] = ""
                body[factor_index] = ""
                upper_str = "true" if upper else "false"
                bc_str = "true" if mat_bc else "false"
                body[solve] = (
                    f"{result.emit()} = wp::hip_wave32_cholesky_solve_direct<{n}, {upper_str}, {bc_str}>("
                    f"{src_2d.emit()}, {off0.emit()}, {off1.emit()}, {rhs.emit()}, {result.emit()});"
                )

        if has_cf_anywhere:
            return
        pure_between = re.compile(r"^\s*(var_\d+)\s*=\s*wp::(?:view|tuple|copy|add|sub|mul)\(")
        for indices, load, gather, direct_gather in adj.hip_index_gather_candidates:
            if (
                indices in adj.hip_factor_rows
                or indices in adj.hip_register_indices
                or indices in adj.hip_elided_indices
            ):
                continue
            if uses(indices) != [load[0], gather[0]]:
                continue
            between = [stmt for i, stmt in statements if load[0] < i < gather[0]]
            if all(
                (m := pure_between.match(stmt)) is not None
                and not re.search(rf"\b{re.escape(m.group(1))}\b", load[3])
                for stmt in between
            ):
                adj.hip_elided_indices.add(indices)
                body[load[0]] = ""
                body[gather[0]] = direct_gather
            elif indices.type.shape[0] <= 1024:
                adj.hip_register_indices.add(indices)
                body[load[0]] = load[1]
                body[gather[0]] = gather[1]

    def fuse_hip_cholesky_solve(adj, key, args, template_args, outputs):
        """Fuse a local FP32 factorization with a disjoint vector solve.

        The forward RHS may be loaded between the operations. Its array must come from a
        kernel parameter, and the matrix must reside in an owning shared tile or its reshape.
        Unknown statements, including branches and loop bodies, cancel the pairing.
        """
        block = adj.blocks[-1]
        body = block.body_forward
        index = len(body) - 1
        pending = block.hip_cholesky_factor
        block.hip_cholesky_factor = None
        if key == "tile_cholesky_inplace":
            matrix = args[-1]
            shape = matrix.type.shape
            n = shape[0] if len(shape) == 2 and shape[0] == shape[1] else 0
            arch = str(adj.builder_options.get("output_arch")).partition(":")[0]
            n_ok = (n == 27) or (arch == "gfx1201" and 2 <= n <= 48 and n != 16)
            if (
                getattr(matrix, "hip_local_tile", False)
                and matrix.type.storage == "shared"
                and matrix.type.dtype == float32
                and n_ok
                and tuple(matrix.type.strides) == (n, 1)
            ):
                block.hip_cholesky_factor = (index, index, matrix, template_args, None, n)
            return
        if pending is None:
            return
        factor_index, previous, matrix, modes, rhs, n = pending
        if any(not line.lstrip().startswith(("//", "#line")) for line in body[previous + 1 : index]):
            return
        if key == "tuple" and all(arg.type == int32 for arg in args):
            pass
        elif key == "view" and args[0].is_parameter and is_array(args[0].type):
            pass
        elif key == "tile_load" and rhs is None and outputs[0].type.shape == (n,):
            source = args[0]
            origin = source.ref_origin
            if not (
                source.is_parameter
                or (origin is not None and origin.root.is_parameter and all(step.kind == "view" for step in origin.steps))
            ):
                return
            rhs = outputs[0]
        elif key == "tile_cholesky_solve" and args[1] is matrix and args[2] is rhs:
            if template_args[0] == modes[0] and rhs.type.owner and tuple(rhs.type.strides) == (1,):
                upper, zero = ("true" if mode else "false" for mode in modes)
                # Preserve the original block memory fence before reading the global RHS.
                body[factor_index] = adj.indentation + "WP_TILE_SYNC();"
                arch = str(adj.builder_options.get("output_arch")).partition(":")[0]
                gather = getattr(matrix, "hip_matrix_gather", None)
                if gather is not None:
                    if n == 27 and arch != "gfx1201":
                        adj.hip_gather_candidates.append((gather, matrix, modes[0], index, rhs, outputs[0]))
                    else:
                        adj.hip_gather_candidates.append((gather, matrix, modes[0], index, rhs, outputs[0], factor_index, n))
                elif n != 27 or arch == "gfx1201":
                    direct = getattr(matrix, "hip_direct_matrix_load", None)
                    if direct is not None:
                        adj.hip_direct_cholesky_candidates.append(
                            (direct, matrix, modes[0], index, rhs, outputs[0], factor_index, n)
                        )
                out = outputs[0].emit()
                body[index] = (
                    f"{adj.indentation}{out} = wp::hip_cholesky_factor_solve<{upper}, {zero}>"
                    f"({matrix.emit()}, {rhs.emit()}, {out});"
                )
            return
        else:
            return
        block.hip_cholesky_factor = (factor_index, index, matrix, modes, rhs, n)

    def add_call(
        adj,
        func,
        args,
        kwargs,
        type_args,
        min_outputs=None,
        return_value_used=True,
        arg_nodes=None,
        kwarg_nodes=None,
        return_resolved=False,
    ):
        func, bound_args, bound_arg_nodes = adj.resolve_call(
            func,
            args,
            kwargs,
            type_args,
            min_outputs,
            arg_nodes=arg_nodes,
            kwarg_nodes=kwarg_nodes,
        )

        func_is_builtin = func.is_builtin()
        if func_is_builtin and adj.hip_scalar_reads_only:
            adj.hip_scalar_reads_only = (
                func.key in _HIP_SCALAR_READ_BUILTINS and getattr(func, "_external_builtin_contract", None) is None
            )
        if adj.hip_scalar_calls is not None and func_is_builtin:
            external = getattr(func, "_external_builtin_contract", None) is not None
            op = func.native_func if func.key == "tid" else func.key
            adj.hip_scalar_calls.add(None if external else op)

        def return_value(output):
            if return_resolved:
                return output, func, bound_args
            return output

        # Constant precision preservation: when calling a 64-bit scalar type
        # constructor with a single compile-time constant argument, emit
        # a variable of the target type initialized directly from the
        # literal value.  This avoids precision loss from the intermediate
        # variable being narrowed to int32/float32.
        # The variable is NOT marked as a constant (via add_var's constant=
        # parameter) because emit_Assign maps symbols directly to the Var
        # returned here, and a const-qualified C++ variable cannot be passed
        # by non-const reference to functions that write through it.
        if (
            func_is_builtin
            and func.value_type in (float64, int64, uint64)
            and func.native_func == func.value_type.__name__
            and len(bound_args) == 1
        ):
            arg = next(iter(bound_args.values()))
            if isinstance(arg, Var) and arg.constant is not None:
                raw = arg.constant
                # Unwrap Warp scalar type instances to their raw Python value
                if type(raw) in warp._src.types.scalar_types:
                    raw = raw.value
                if isinstance(raw, builtins.int) or (isinstance(raw, builtins.float) and not math.isnan(raw)):
                    # A literal argument's Var belongs to this call alone, so
                    # repurpose it as the 64-bit output: it then never emits a
                    # narrowing constant initializer. Any other constant Var
                    # (a named or global constant, an unrolled loop index) is
                    # shared through the symbol table, and retyping it would
                    # change every other use, e.g. `BINS - 1` after
                    # `wp.float64(BINS)`; give the result its own Var instead.
                    arg_node = next(iter(bound_arg_nodes.values()), None)
                    owned_literal = isinstance(arg_node, ast.Constant) or (
                        isinstance(arg_node, ast.UnaryOp)
                        and isinstance(arg_node.op, ast.USub)
                        and isinstance(arg_node.operand, ast.Constant)
                    )
                    output = arg if owned_literal else adj.add_var(func.value_type)
                    output.type = func.value_type
                    output.constant = None
                    adj.add_forward(f"var_{output} = {constant_str(func.value_type(raw))};")
                    return return_value(output)

        # if it is a user-function then build it recursively
        if not func_is_builtin:
            # record the call-graph edge for the post-build propagation passes
            adj.called_user_functions.setdefault(func, None)
            # If the function called is a user function,
            # we need to ensure its adjoint is also being generated.
            if adj.used_by_backward_kernel:
                func.adj.used_by_backward_kernel = True
            if adj.force_adjoint_codegen:
                func.adj.force_adjoint_codegen = True

            if adj.builder is None:
                func.build(None, adj.builder_options)

            elif func not in adj.builder.functions:
                adj.builder.build_function(func)

            adj.deterministic.include_function_call(func, bound_args)

        # Resolve the return value based on the types and values of the given arguments.
        bound_arg_types = {k: get_arg_type(v) for k, v in bound_args.items()}
        bound_arg_values = {k: get_arg_value(v) for k, v in bound_args.items()}

        return_type = func.value_func(
            {k: strip_reference(v) for k, v in bound_arg_types.items()},
            bound_arg_values,
        )

        # Handle the special case where a Var instance is returned from the `value_func`
        # callback, in which case we replace the call with a reference to that variable.
        if isinstance(return_type, Var):
            return return_value(adj.register_var(return_type))
        elif isinstance(return_type, Sequence) and all(isinstance(x, Var) for x in return_type):
            return return_value(tuple(adj.register_var(x) for x in return_type))

        if get_origin(return_type) is tuple:
            types = get_args(return_type)
            return_type = warp._src.types.tuple_t(types=types, values=(None,) * len(types))

        # immediately allocate output variables so we can pass them into the dispatch method
        if return_type is None:
            # void function
            output = None
            output_list = []
        elif not isinstance(return_type, Sequence) or len(return_type) == 1:
            # single return value function
            if isinstance(return_type, Sequence):
                return_type = return_type[0]
            output = adj.add_var(return_type)
            output_list = [output]
        else:
            # multiple return value function
            output = [adj.add_var(v) for v in return_type]
            output_list = output

        # Deterministic mode: intercept atomic builtins and emit scatter or
        # two-pass code instead of the normal atomic call.
        adj.deterministic.track_array_access(func, bound_args)
        det_output = adj.deterministic.emit_atomic_call(
            func, bound_args, return_type, output, output_list, return_value_used=return_value_used
        )
        if det_output is not None:
            return return_value(det_output)

        # If we have a built-in that requires special handling to dispatch
        # the arguments to the underlying C++ function, then we can resolve
        # these using the `dispatch_func`. Since this is only called from
        # within codegen, we pass it directly `codegen.Var` objects,
        # which allows for some more advanced resolution to be performed,
        # for example by checking whether an argument corresponds to
        # a literal value or references a variable.
        extra_shared_memory = 0
        func_arg_names = tuple(bound_args.keys())
        if func.lto_dispatch_func is not None:
            func_args, template_args, _ltoirs, extra_shared_memory = adj.lto_dispatch(
                func, return_type, output_list, bound_args
            )
        elif func.dispatch_func is not None:
            func_args, template_args = func.dispatch_func(func.input_types, return_type, bound_args)
        else:
            func_arg_names = tuple(
                name
                for name in bound_args
                if func_is_builtin or not warp._src.types.is_warp_function_annotation(func.input_types.get(name))
            )
            func_args = tuple(bound_args[name] for name in func_arg_names)
            # Function parameters are specialization inputs, not C++ arguments.
            template_args = ()

        func_args = tuple(adj.register_var(x) for x in func_args)
        func_name = compute_type_str(func.native_func, template_args)
        use_initializer_list = func.initializer_list_func(bound_args, return_type)

        # User functions take pointer-shaped references. External native functions
        # bind the same addressable storage through ordinary C++ reference parameters.
        external_builtin = getattr(func, "_external_builtin_contract", None) is not None

        parameter_types = func.input_types if not func_is_builtin or external_builtin else {}
        func_has_ref_params = any(is_reference(t) for t in parameter_types.values())

        # Non-differentiable external calls still run during replay. Record mutable
        # references independently of reverse-call generation so backward use is
        # rejected after the full call graph is known.
        if external_builtin and func_has_ref_params:
            adj.unvalidated_ref_calls.append(func)

        fwd_args = []
        reverse_adj_args = []
        reverse_prelude = []
        callable_args = ()
        for i, func_arg in enumerate(func_args):
            arg_name = func_arg_names[i] if i < len(func_arg_names) else None
            parameter_type = parameter_types.get(arg_name)
            parameter_is_ref = is_reference(parameter_type)

            if parameter_is_ref:
                arg_node = bound_arg_nodes.get(arg_name)
                func_arg_var = adj.emit_addressable_reference(
                    arg_node,
                    var=func_arg,
                    expected_type=parameter_type,
                    purpose=f"wp.ref[{type_repr(parameter_type.value_type)}] parameter",
                )
                if external_builtin:
                    func_arg_var = Var(f"*({func_arg_var.emit()})", parameter_type.value_type, prefix=False)
                    reverse_arg_var = func_arg_var
                else:
                    reverse_arg_var = Var(
                        adj.emit_ref_adjoint_pointer(func_arg_var, prelude=reverse_prelude),
                        parameter_type,
                        prefix=False,
                    )
            elif not isinstance(func_arg, (Reference, warp._src.context.Function)):
                func_arg_var = adj.load(func_arg)
                reverse_arg_var = strip_reference(func_arg)
            else:
                func_arg_var = func_arg
                reverse_arg_var = strip_reference(func_arg)

            if isinstance(func_arg_var, warp._src.context.Function):
                callable_args += (func_arg_var,)
                adj.validate_external_adjoint(func_arg_var)
                if getattr(func_arg_var, "_external_builtin_contract", None) is not None and any(
                    is_reference(typ) for typ in func_arg_var.input_types.values()
                ):
                    adj.unvalidated_ref_calls.append(func_arg_var)

            # if the argument is a function (and not a builtin), then build it recursively
            if isinstance(func_arg_var, warp._src.context.Function) and not func_arg_var.is_builtin():
                # a function-valued argument is a call-graph edge too
                adj.called_user_functions.setdefault(func_arg_var, None)
                if adj.used_by_backward_kernel:
                    func_arg_var.adj.used_by_backward_kernel = True
                if adj.force_adjoint_codegen:
                    func_arg_var.adj.force_adjoint_codegen = True

                if adj.builder is None:
                    func_arg_var.build(None, adj.builder_options)
                else:
                    adj.builder.build_function(func_arg_var)

            if parameter_is_ref:
                fwd_args.append(func_arg_var)
            else:
                fwd_args.append(strip_reference(func_arg_var))
            reverse_adj_args.append(reverse_arg_var)

        det_args = adj.deterministic.call_args(func, bound_args)
        replay_det_args = adj.deterministic.replay_call_args(func, bound_args, det_args)

        # Select the same replay target for void, scalar, and multiple outputs.
        # Function-valued arguments follow that selection too, including when
        # the enclosing native implementation invokes them during its adjoint.
        call_outputs = output_list if len(output_list) > 1 else []
        assignment = f"var_{output} = " if len(output_list) == 1 else ""
        if (
            func_is_builtin
            and func.key == "printf"
            and adj.builder is not None
            and adj.builder.target == "cuda"
            and isinstance(adj.builder.options.get("output_arch"), str)
        ):
            if not isinstance(fwd_args[0].constant, str):
                raise WarpCodegenError(
                    "HIP wp.printf requires a compile-time format string at the printf call. "
                    "Place the format literal in the helper and pass the values as arguments."
                )
            func_name = adj.builder.hip_printf_name(fwd_args[0].constant, fwd_args[1:])
            fwd_args = fwd_args[1:]
        if (
            func_is_builtin and func.native_func in ("builtin_tid1d", "builtin_tid2d", "builtin_tid3d") and adj.builder is not None
            and adj.builder._is_kernel(adj) and str(adj.builder_options.get("output_arch")).partition(":")[0] == "gfx1201"
            and (adj.builder_options.get("hip_coalesce_local_fp32") or adj.builder_options.get("hip_streaming_vector_loads"))
        ):
            for axis, coordinate in enumerate(output_list):
                coordinate.hip_tid_axis = axis
        if func_is_builtin and adj.hip_scalar_calls is not None and len(output_list) == 1:
            if func.native_func == "builtin_block_dim":
                output_list[0].hip_block_step = True
            elif (
                func.key == "range"
                and len(fwd_args) == 3
                and getattr(fwd_args[0], "hip_tid_axis", None) == 1
                and getattr(fwd_args[2], "hip_block_step", False)
            ):
                output_list[0].hip_lane_range = True
            elif func.key == "iter_next" and getattr(fwd_args[0], "hip_lane_range", False):
                output_list[0].hip_lane_column = True
        streaming_args = ""
        if (
            func_is_builtin
            and adj.builder_options.get("hip_streaming_vector_loads")
            and adj.builder_options.get("output_arch") == "gfx1201"
            and adj.builder_options.get("enable_wide_array_access", True)
            and adj.builder is not None
            and adj.builder._is_kernel(adj)
        ):
            if func.key == "load" and len(func_args) == 3:
                stream_mode = adj.builder_options["hip_streaming_vector_loads"]
                widths = (10,) if stream_mode == "vec10" else (6, 10)
                origin = fwd_args[0].ref_origin
                if (
                    origin is not None
                    and origin.root.is_parameter
                    and matches_array_class(origin.root.type, array)
                    and origin.root.type.ndim == 2
                    and type_is_vector(origin.root.type.dtype)
                    and origin.root.type.dtype._wp_scalar_type_ is float32
                    and origin.root.type.dtype._length_ in widths
                    and len(origin.steps) == 1
                    and origin.steps[0].kind == "array"
                    and tuple(getattr(index, "hip_tid_axis", None) for index in origin.steps[0].payload) == (0, 1)
                    and not adj.has_source_loop
                ):
                    # A physical thread consumes one element along the contiguous launch dimension.
                    vec_len = origin.root.type.dtype._length_
                    if stream_mode in ("vec10", "vec6_10"):
                        func_name = f"hip_load_streaming_vector<{vec_len}, true>"
                    else:
                        func_name = "hip_load_streaming_vector"
                    streaming_args = ", dim"
        sparse_row_args = ""
        if (
            func_is_builtin
            and func.key == "atomic_add"
            and len(fwd_args) in (3, 4)
            and adj.builder_options.get("hip_coalesce_local_fp32")
            and str(adj.builder_options.get("output_arch")).partition(":")[0] == "gfx1201"
            and adj.builder is not None
            and adj.builder._is_kernel(adj)
        ):
            # Restrict sparse row atomics to ordinary array arguments and their kernel views.
            # The native helper separately checks the storage's memory-domain provenance.
            target = fwd_args[0]
            origin = target.ref_origin
            if (
                len(fwd_args) == 4 and target.is_parameter and not adj.has_source_loop and not adj.indentation
                and matches_array_class(target.type, array) and target.type.ndim == 2 and target.type.dtype == float32
                and getattr(fwd_args[1], "hip_tid_axis", None) == 0
                and getattr(fwd_args[2], "hip_tid_axis", None) is None and fwd_args[2].constant is None
            ):
                func_name = "hip_atomic_add_indirect_column"
                sparse_row_args = ", dim"
            elif (
                len(fwd_args) == 3 and origin is not None
                and len(origin.steps) == 1
                and origin.steps[0].kind == "view"
                and len(origin.steps[0].payload) in (1, 2)
                and warp._src.types.matches_array_class(target.type, warp._src.types.array)
                and target.type.ndim == 1
                and target.type.dtype == float32
                and warp._src.types.matches_array_class(origin.root.type, warp._src.types.array)
                and origin.root.type.ndim == len(origin.steps[0].payload) + 1
                and origin.root.is_parameter
            ):
                if origin.root.type.ndim == 2:
                    func_name = "hip_atomic_add_distinct_row"
                    row = origin.steps[0].payload[0]
                    sparse_row_args = f", {origin.root.emit()}, {row.emit()}, _idx, dim"
                else:
                    func_name = "hip_atomic_add_row"
                    sparse_row_args = f", {origin.root.emit()}, _idx, dim"
        if (
            func_is_builtin
            and func_name == "atomic_add"
            and len(fwd_args) == 3
            and adj.builder is not None
            and adj.builder_options.get("output_arch") == "gfx1201"
            and adj.builder_options.get("hip_coalesce_local_fp32")
            and getattr(fwd_args[1], "constant", None) is None
            and not adj.deterministic.enabled
            and not adj.emits_adjoint()
            and not adj.builder_options.get("verify_fp")
            and matches_array_class(fwd_args[0].type, array)
            and fwd_args[0].type.ndim == 1
            and fwd_args[0].type.dtype == int32
        ):
            func_name = "hip_atomic_add_i32_coalesced"
        use_hip_f32_noret = (
            func_is_builtin
            and func_name == "atomic_add"
            and not return_value_used
            and len(fwd_args) in (3, 4, 5, 6)
            and adj.builder is not None
            and not adj.builder._is_kernel(adj)
            and str(adj.builder_options.get("output_arch")).partition(":")[0] == "gfx1201"
            and not adj.deterministic.enabled
            and not adj.emits_adjoint()
            and not adj.builder_options.get("verify_fp")
            and matches_array_class(fwd_args[0].type, array)
            and fwd_args[0].type.ndim == len(fwd_args) - 2
            and fwd_args[0].type.dtype == float32
        )
        use_hip_vec_f32_noret = (
            not use_hip_f32_noret
            and func_is_builtin
            and func_name == "atomic_add"
            and not return_value_used
            and len(fwd_args) in (3, 4, 5, 6)
            and adj.builder is not None
            and str(adj.builder_options.get("output_arch")).partition(":")[0] == "gfx1201"
            and not adj.deterministic.enabled
            and not adj.emits_adjoint()
            and not adj.builder_options.get("verify_fp")
            and matches_array_class(fwd_args[0].type, array)
            and fwd_args[0].type.ndim == len(fwd_args) - 2
            and type_is_vector(fwd_args[0].type.dtype)
            and fwd_args[0].type.dtype._wp_scalar_type_ == float32
            and int(fwd_args[0].type.dtype._length_) in (2, 3, 4)
        )
        use_hip_mat_f32_noret = (
            not use_hip_f32_noret
            and not use_hip_vec_f32_noret
            and func_is_builtin
            and func_name == "atomic_add"
            and not return_value_used
            and len(fwd_args) in (3, 4, 5, 6)
            and adj.builder is not None
            and str(adj.builder_options.get("output_arch")).partition(":")[0] == "gfx1201"
            and not adj.deterministic.enabled
            and not adj.emits_adjoint()
            and not adj.builder_options.get("verify_fp")
            and matches_array_class(fwd_args[0].type, array)
            and fwd_args[0].type.ndim == len(fwd_args) - 2
            and type_is_matrix(fwd_args[0].type.dtype)
            and fwd_args[0].type.dtype._wp_scalar_type_ == float32
            and int(fwd_args[0].type.dtype._length_) <= 16
        )
        forward_args = adj.format_forward_call_args(fwd_args + det_args + call_outputs, use_initializer_list)
        forward_args += sparse_row_args + streaming_args
        if use_hip_f32_noret:
            noret_idx = ", ".join(a.emit() for a in fwd_args[:-1])
            forward_call = f"wp_hip_atomic_add_f32_noret(&wp::index({noret_idx}), {fwd_args[-1].emit()});"
        elif use_hip_vec_f32_noret:
            noret_idx = ", ".join(a.emit() for a in fwd_args[:-1])
            forward_call = f"wp_hip_atomic_add_vec_noret(&wp::index({noret_idx}), {fwd_args[-1].emit()});"
        elif use_hip_mat_f32_noret:
            noret_idx = ", ".join(a.emit() for a in fwd_args[:-1])
            forward_call = f"wp_hip_atomic_add_mat_noret(&wp::index({noret_idx}), {fwd_args[-1].emit()});"
        else:
            forward_call = f"{assignment}{func.namespace}{func_name}({forward_args});"
        if adj.hip_coordinate_accesses is not None and func_is_builtin and func.key in ("array_store", "address"):
            adj.hip_coordinate_accesses.append((func.key, forward_call, tuple(fwd_args)))
        if func.skip_replay:
            replay_call = forward_call
        elif (
            not callable_args
            and replay_det_args == det_args
            and func.custom_replay_func is None
            and func.replay_snippet is None
        ):
            # Most calls replay verbatim. Reuse their formatted arguments and
            # record only calls whose bodies need backward-safety validation.
            replay_call = forward_call
            if not func_is_builtin or external_builtin:
                adj.blocks[-1].replay_calls.add((func, False))
        else:
            replay_name = adj.replay_function(func, func_name)
            replay_args = adj.format_forward_call_args(
                fwd_args + replay_det_args + call_outputs, use_initializer_list, replay=True
            )
            replay_call = f"{assignment}{replay_name}({replay_args});"

        if (
            func_is_builtin and func.key == "atomic_add" and func_name == "hip_atomic_add_distinct_row"
            and len(adj.loop_blocks) >= 2
            and adj.builder_options.get("block_dim") == 256 and adj.kernel_dim == 2
            and getattr(row, "hip_tid_axis", None) == 0
        ):
            adj.hip_predict_rows.add(origin.root.emit())
            forward_call = f"{assignment}{func.namespace}hip_atomic_add_predicted_row({forward_args}, wp_predictions);"

        if (
            func_is_builtin
            and adj.builder is not None
            and adj.builder._is_kernel(adj)
            and adj.builder_options.get("hip_coalesce_local_fp32")
            and str(adj.builder_options.get("output_arch")).partition(":")[0] == "gfx1201"
            and adj.kernel_dim == 2
        ):
            if func.key == "assign" and fwd_args:
                if getattr(fwd_args[0], "hip_tid_axis", None) == 0:
                    adj.hip_tid_axis0_mutated = True
                if getattr(fwd_args[0], "hip_lane_column", False):
                    adj.hip_lane_col_mutated = True
            for arg_idx, arg_var in enumerate(fwd_args):
                arg_origin = getattr(arg_var, "ref_origin", None)
                arg_root = arg_origin.root if arg_origin is not None else (arg_var if getattr(arg_var, "is_parameter", False) else None)
                if (
                    arg_root is None
                    or not getattr(arg_root, "is_parameter", False)
                    or not matches_array_class(arg_root.type, array)
                    or arg_root.type.dtype != float32
                    or arg_root.type.ndim != 2
                ):
                    continue
                if (
                    func.key == "view"
                    and arg_idx == 0
                    and arg_var is arg_root
                    and len(fwd_args) == 2
                    and getattr(fwd_args[1], "hip_tid_axis", None) == 0
                ):
                    continue
                if func.key == "atomic_add" and arg_idx == 0 and not return_value_used:
                    if (
                        len(fwd_args) == 4
                        and arg_var is arg_root
                        and adj.loop_blocks
                        and getattr(fwd_args[1], "hip_tid_axis", None) == 0
                        and getattr(fwd_args[2], "hip_lane_column", False)
                        and adj.builder_options.get("block_dim") == 32
                    ):
                        adj.hip_lane_col_sites.append(
                            (
                                arg_root.label,
                                forward_call,
                                f"wp::hip_atomic_add_lane_exclusive(&wp::index({arg_root.emit()}, {fwd_args[1].emit()}, {fwd_args[2].emit()}), {fwd_args[3].emit()});",
                            )
                        )
                        adj.hip_wave_lds_disqualified.add(arg_root.label)
                        continue
                    if (
                        len(fwd_args) == 3
                        and arg_origin is not None
                        and len(arg_origin.steps) == 1
                        and arg_origin.steps[0].kind == "view"
                        and len(arg_origin.steps[0].payload) == 1
                        and getattr(arg_origin.steps[0].payload[0], "hip_tid_axis", None) == 0
                    ):
                        adj.hip_wave_lds_row_sites.append(
                            (arg_root.label, forward_call, f"wp_lds_accum.add({fwd_args[1].emit()}, {fwd_args[2].emit()});")
                        )
                        continue
                    if (
                        len(fwd_args) == 4
                        and arg_var is arg_root
                        and getattr(fwd_args[1], "hip_tid_axis", None) == 0
                    ):
                        adj.hip_wave_lds_row_sites.append(
                            (arg_root.label, forward_call, f"wp_lds_accum.add({fwd_args[2].emit()}, {fwd_args[3].emit()});")
                        )
                        continue
                adj.hip_wave_lds_disqualified.add(arg_root.label)

        if (
            adj.builder is not None
            and adj.builder._is_kernel(adj)
            and str(adj.builder_options.get("output_arch")).partition(":")[0] == "gfx1201"
        ):
            if func_is_builtin and func.key == "assign" and fwd_args and adj.kernel_dim in (1, 3):
                if getattr(fwd_args[0], "hip_tid_axis", None) == 0:
                    adj.hip_chol_tid0_mutated = True
            elif (
                not func_is_builtin
                and adj.kernel_dim == 1
                and adj.builder_options.get("block_dim") == 32
                and len(fwd_args) in (4, 5)
            ):
                adj.hip_chol_user_calls.append(
                    (func, forward_call, assignment, f"{func.namespace}{func_name}", forward_args, tuple(fwd_args))
                )
            elif func_is_builtin and adj.kernel_dim == 3:
                for arg_idx, arg_var in enumerate(fwd_args):
                    arg_origin = getattr(arg_var, "ref_origin", None)
                    arg_root = (
                        arg_origin.root
                        if arg_origin is not None
                        else (arg_var if getattr(arg_var, "is_parameter", False) else None)
                    )
                    if (
                        arg_root is None
                        or not getattr(arg_root, "is_parameter", False)
                        or not matches_array_class(arg_root.type, array)
                        or arg_root.type.dtype != float32
                        or arg_root.type.ndim != 3
                    ):
                        continue
                    if (
                        func.key == "view"
                        and arg_idx == 0
                        and arg_var is arg_root
                        and len(fwd_args) == 3
                        and getattr(fwd_args[1], "hip_tid_axis", None) == 0
                    ):
                        continue
                    if func.key == "atomic_add" and arg_idx == 0 and not return_value_used:
                        if (
                            len(fwd_args) == 3
                            and arg_origin is not None
                            and len(arg_origin.steps) == 1
                            and arg_origin.steps[0].kind == "view"
                            and len(arg_origin.steps[0].payload) == 2
                            and getattr(arg_origin.steps[0].payload[0], "hip_tid_axis", None) == 0
                        ):
                            adj.hip_chol_h_inc_sites.append(
                                (
                                    arg_root.label,
                                    forward_call,
                                    arg_origin.steps[0].payload[1].emit(),
                                    fwd_args[1].emit(),
                                )
                            )
                            continue
                        if (
                            len(fwd_args) == 5
                            and arg_var is arg_root
                            and getattr(fwd_args[1], "hip_tid_axis", None) == 0
                        ):
                            adj.hip_chol_h_inc_sites.append(
                                (arg_root.label, forward_call, fwd_args[2].emit(), fwd_args[3].emit())
                            )
                            continue
                    adj.hip_chol_h_inc_disqualified.add(arg_root.label)

        if adj.hip_scalar_calls is not None and func_is_builtin and func.native_func == "builtin_tid2d":
            adj.hip_tid_statement = (
                forward_call,
                f"wp::hip_grouped_tid_2d(_idx, dim, {forward_args});",
            ) if adj.hip_tid_statement is None else False

        forward_call, replay_call = adj.deterministic.wrap_unintercepted_side_effect_atomic(
            func, forward_call, replay_call, return_value_used=return_value_used
        )
        adj.add_forward(forward_call, replay="// " + replay_call if func.skip_replay else replay_call)
        if func_is_builtin and func.key in ("tile_load", "tile_load_indexed", "tile_reshape"):
            # A reshape aliases its source. Other producers can construct a tile from an external pointer.
            if func.key == "tile_reshape":
                output.hip_local_tile = getattr(fwd_args[0], "hip_local_tile", False)
            else:
                output.hip_local_tile = bool(output.type.owner)
            if (
                adj.blocks[-1] is adj.blocks[0] and not adj.indentation
                and adj.builder is not None and adj.builder._is_kernel(adj)
                and str(adj.builder_options.get("output_arch")).partition(":")[0] in ("gfx1036", "gfx1201")
                and adj.builder_options.get("block_dim") == 32 and not adj.builder.lto_enable_backward(adj)
                and not adj.builder_options.get("verify_fp")
            ):
                index = len(adj.blocks[0].body_forward) - 1
                arch = str(adj.builder_options.get("output_arch")).partition(":")[0]
                if func.key == "tile_load" and output.hip_local_tile and output.type.dtype == int32:
                    load_expr = f"{func.namespace}{func_name}({forward_args})"
                    output.hip_index_load = (
                        index,
                        f"{adj.indentation}wp::hip_load_index_registers({output.emit()}, {load_expr});",
                        f"wp::hip_load_cholesky_indices({output.emit()}, {load_expr});",
                        load_expr,
                    )
                    if len(fwd_args) == 2 and len(template_args) >= 2:
                        output.hip_index_load_args = (fwd_args[0], fwd_args[1], bool(template_args[1]))
                elif (
                    func.key == "tile_load"
                    and arch == "gfx1201"
                    and output.hip_local_tile
                    and output.type.dtype == float32
                    and len(output.type.shape) == 2
                    and output.type.shape[0] == output.type.shape[1]
                    and 2 <= output.type.shape[0] <= 48
                    and output.type.shape[0] != 16
                    and tuple(output.type.strides) == (output.type.shape[0], 1)
                    and len(fwd_args) == 3
                    and len(template_args) >= 2
                ):
                    output.hip_direct_matrix_load = (
                        index,
                        fwd_args[0],
                        fwd_args[1],
                        fwd_args[2],
                        bool(template_args[1]),
                    )
                elif func.key == "tile_load_indexed" and output.hip_local_tile:
                    indices = fwd_args[1]
                    load = getattr(indices, "hip_index_load", None)
                    if (
                        load is not None
                        and fwd_args[2].constant == 0
                        and output.type.dtype == float32
                        and len(output.type.shape) == 1
                        and output.type.shape == indices.type.shape
                        and tuple(output.type.strides) == tuple(indices.type.strides) == (1,)
                    ):
                        name = compute_type_str("hip_tile_gather_register_indices", template_args)
                        gather = (
                            index, f"{adj.indentation}{output.emit()} = wp::{name}({forward_args});",
                            f"wp::hip_gather_cholesky_rows({output.emit()}, {forward_args});",
                        )
                        direct_name = compute_type_str("hip_tile_gather_direct_shared", template_args)
                        direct_args = ", ".join(
                            (output.emit(), fwd_args[0].emit(), load[3], fwd_args[2].emit(), fwd_args[3].emit())
                        )
                        direct_gather = f"{adj.indentation}wp::{direct_name}({direct_args});"
                        output.hip_indexed_materialization = (indices, load, gather)
                        output.hip_indexed_gather_args = (fwd_args[0], fwd_args[3])
                        adj.hip_index_gather_candidates.append((indices, load, gather, direct_gather))
                elif func.key == "tile_reshape":
                    flat = fwd_args[0]
                    gather = getattr(flat, "hip_indexed_materialization", None)
                    if gather is not None:
                        if flat.type.shape == (729,) and arch != "gfx1201":
                            output.hip_matrix_gather = (gather, flat, index)
                        elif (
                            arch == "gfx1201"
                            and len(output.type.shape) == 2
                            and output.type.shape[0] == output.type.shape[1]
                            and 2 <= output.type.shape[0] <= 48
                            and output.type.shape[0] != 16
                            and flat.type.shape == (output.type.shape[0] * output.type.shape[0],)
                        ):
                            output.hip_matrix_gather = (gather, flat, index)

        if adj.blocks[-1].hip_cholesky_factor is not None or (
            func_is_builtin
            and func.key == "tile_cholesky_inplace"
            and adj.builder is not None
            and adj.builder._is_kernel(adj)
            and str(adj.builder_options.get("output_arch")).partition(":")[0] in ("gfx1036", "gfx1201")
            and adj.builder_options.get("block_dim") == 32
            and not adj.builder.lto_enable_backward(adj)
        ):
            adj.fuse_hip_cholesky_solve(func.key if func_is_builtin else None, fwd_args, template_args, output_list)

        # Skip reverse call generation for functions that use warp.grad() - they don't have
        # meaningful adjoints (the gradient of a gradient call is not supported).
        skip_reverse = not func_is_builtin and func.adj.uses_grad_call
        # Higher-order built-ins pass callable args to native adjoint helpers.
        # Only generate the reverse call when those callables have adjoints.
        has_nondifferentiable_callable_arg = callable_args and any(not arg.is_differentiable for arg in callable_args)
        if external_builtin and func.is_differentiable:
            adj.validate_external_adjoint(
                func, (arg.type for arg in (*func_args, *output_list) if isinstance(arg, Var))
            )

        requests_reverse = (
            func.is_differentiable and func_args and not skip_reverse and not has_nondifferentiable_callable_arg
        )
        # Ordinary Warp calls need no native-boundary analysis. Native snippets
        # also need the deeper check for native values nested in Warp structs.
        supports_native_adjoint = requests_reverse and (
            (
                func.native_snippet is None
                and not any(
                    isinstance(arg, Var) and adj.type_contains_native_value(arg.type)
                    for arg in (*func_args, *output_list)
                )
            )
            or adj.supports_native_adjoint(
                func,
                (arg.type for arg in func_args if isinstance(arg, Var)),
                (out.type for out in output_list),
            )
        )
        if (
            requests_reverse
            and not supports_native_adjoint
            and not func_is_builtin
            and (
                any(not adj.type_contains_native_value(out.type) for out in output_list)
                or any(adj.type_has_ordinary_array(arg.type) for arg in func_args if isinstance(arg, Var))
            )
        ):
            # Ordinary return values and potential array writes must not lose
            # derivatives at an unsupported boundary. Native-only results are
            # inactive, but do not establish that array arguments are read-only.
            # Validate this requested edge only if backward execution reaches
            # it; calls used forward inside custom callbacks remain legal.
            adj.blocks[-1].reverse_calls.add((func, True))

        if requests_reverse and supports_native_adjoint:
            # Ref-param functions are not automatically differentiable and a silent skip would
            # produce wrong gradients, but used_by_backward_kernel is not known yet (callers may
            # still be built); ModuleBuilder rejects the recorded calls once it is final
            if func_has_ref_params and not external_builtin and not adj.has_manual_ref_adjoint(func):
                adj.unvalidated_ref_calls.append(func)
            adj_args = tuple(reverse_adj_args)
            reverse_has_output_args = (
                func.require_original_output_arg or len(output_list) > 1
            ) and func.custom_grad_func is None
            reverse_extra_args = adj.deterministic.reverse_call_args(func, bound_args, det_args)
            arg_str = adj.format_reverse_call_args(
                fwd_args,
                adj_args,
                output_list,
                use_initializer_list,
                extra_args=reverse_extra_args,
                has_output_args=reverse_has_output_args,
                require_original_output_arg=func.require_original_output_arg,
            )
            if arg_str is not None:
                if func.lto_dispatch_func is not None or func.adjoint_uses_template_args:
                    adj_func_name = compute_type_str(func.native_func, template_args)
                else:
                    adj_func_name = func.native_func
                reverse_call = f"{func.namespace}adj_{adj_func_name}({arg_str});"
                if adj.deterministic.enabled and func_is_builtin and func.key == "address":
                    reverse_call = adj.deterministic.adjoint_address_call(fwd_args, output_list, reverse_call)
                adj.add_reverse(reverse_call)
                if not func_is_builtin:
                    adj.blocks[-1].reverse_calls.add((func, True))
                for target in callable_args:
                    if not target.is_builtin():
                        adj.blocks[-1].reverse_calls.add((target, True))
                for statement in reversed(reverse_prelude):
                    adj.add_reverse(statement)

        # update our smem roofline requirements based on any shared memory required by the builtin;
        # user-function callee frames are added by get_total_required_shared() in the forward pass
        # and folded in post-build by ModuleBuilder._propagate_backward_shared_memory in the backward pass
        adj.alloc_shared_extra(extra_shared_memory)
        # HIP FFT replay and its adjoint use one row of scratch successively.
        # Other LTO builtins retain their forward and adjoint workspace allowance.
        hip_fft = func_is_builtin and func.key in ("tile_fft", "tile_ifft") and isinstance(
            adj.builder_options.get("output_arch"), str
        )
        adj.alloc_shared_extra_backward(extra_shared_memory if hip_fft else extra_shared_memory * 2)

        return return_value(output)

    def add_builtin_call(adj, func_name, args, min_outputs=None, return_value_used=True):
        func = warp._src.context.builtin_functions[func_name]
        return adj.add_call(func, args, {}, {}, min_outputs=min_outputs, return_value_used=return_value_used)

    @staticmethod
    def supports_native_adjoint(func, input_types, output_types):
        """Keep native context inactive without suppressing generated Warp derivatives."""
        if not warp._src.types._native_value_types:
            return True
        input_types = tuple(input_types)
        output_types = tuple(output_types)
        if func.custom_grad_func is not None or func.adj_native_snippet is not None:
            return True
        # Warp structs can hold differentiable fields beside native context.
        # That context still needs an explicit derivative in native snippets.
        if func.native_snippet is not None and any(
            Adjoint.type_contains_native_context(typ) for typ in (*input_types, *output_types)
        ):
            return False
        native_output = any(Adjoint.type_contains_native_value(typ) for typ in output_types)
        if not native_output and not any(Adjoint.type_contains_native_value(typ) for typ in input_types):
            return True
        if native_output and (
            func.is_builtin() or any(not Adjoint.type_contains_native_value(typ) for typ in output_types)
        ):
            return False
        if not func.is_builtin():
            # Native-only returns stay inactive, but a Warp body may also write
            # ordinary arrays whose derivatives must not be suppressed.
            return True
        # Generated struct adjoints already omit native fields while retaining
        # ordinary differentiable fields. Other builtins need a native contract.
        return any(isinstance(typ, Struct) and func is typ.value_constructor for typ in output_types)

    @staticmethod
    def type_contains_native_context(var_type):
        """Include native fields inside otherwise differentiable Warp aggregates."""
        var_type = strip_reference(var_type)
        if is_array(var_type):
            return Adjoint.type_contains_native_context(var_type.dtype)
        if isinstance(var_type, Struct):
            return any(Adjoint.type_contains_native_context(var.type) for var in var_type.vars.values())
        if isinstance(var_type, tuple_t):
            return any(Adjoint.type_contains_native_context(typ) for typ in var_type.types)
        return warp._src.types.is_native_type(var_type)

    @staticmethod
    def type_has_ordinary_array(var_type):
        """Find potential ordinary array outputs, including nested Warp fields."""
        var_type = strip_reference(var_type)
        if is_array(var_type):
            return not Adjoint.type_contains_native_value(var_type)
        if isinstance(var_type, Struct):
            return any(Adjoint.type_has_ordinary_array(var.type) for var in var_type.vars.values())
        if isinstance(var_type, tuple_t):
            return any(Adjoint.type_has_ordinary_array(typ) for typ in var_type.types)
        return False

    @staticmethod
    def validate_external_adjoint(func, argument_types=()):
        """Reject native-value signatures without an external adjoint contract."""
        if (
            getattr(func, "_external_builtin_contract", None) is not None
            and func.is_differentiable
            and any(
                Adjoint.type_contains_native_value(typ)
                for typ in (*func.input_types.values(), func.value_type, *argument_types)
            )
        ):
            raise WarpCodegenError(
                f"External function '{func.key}' uses native value types without adjoint storage; "
                "register it as non-differentiable and use a @wp.func_grad wrapper "
                "to differentiate its Warp arguments."
            )

    def add_grad_call(adj, func, args, kwargs):
        """Generate code for calling the gradient of a function via warp.grad().

        This generates inline code in the forward pass that:
        1. Creates local variables for adjoint inputs (initialized to 0)
        2. Creates local variable(s) for adjoint output (initialized to 1.0)
        3. Calls the function's auto-generated adjoint
        4. Returns the adjoint inputs as a tuple (or single value if 1 input)

        Note:
            This gradient call is forward-only and does NOT participate in automatic
            differentiation.
        """
        func, bound_args, _ = adj.resolve_call(func, args, kwargs)

        if not func.is_differentiable:
            raise WarpCodegenError(f"Cannot compute gradient of non-differentiable function '{func.key}'")

        # Mark this function as using grad() - it will be generated in a later pass
        # and won't have its own adjoint generated.
        # Exception: Custom gradient functions (custom_reverse_mode=True) ARE adjoints,
        # so they don't need their own adjoints and should be generated in the adjoint pass.
        if not adj.custom_reverse_mode:
            adj.uses_grad_call = True

        # Warn if this kernel has backward enabled, since the gradient call
        # is forward-only and won't participate in automatic differentiation.
        if adj.used_by_backward_kernel:
            log_warning(
                f'grad() call for function "{func.key}" is used in a kernel with enable_backward=True. The gradient call does NOT participate in automatic differentiation - gradients will not flow through this call in the backward pass.'
            )

        # Ensure the function is built so its adjoint code exists.
        if not func.is_builtin():
            # Force adjoint code generation for the function.
            func.adj.force_adjoint_codegen = True
            if adj.builder is not None:
                adj.builder.wp_grad_targets.add(func)

            # Build the function if not already built
            if adj.builder is None:
                func.build(None, adj.builder_options)
            elif func not in adj.builder.functions:
                adj.builder.build_function(func)

        # Get return type
        bound_arg_types = {k: get_arg_type(v) for k, v in bound_args.items()}
        bound_arg_values = {k: get_arg_value(v) for k, v in bound_args.items()}
        return_type = func.value_func(
            {k: strip_reference(v) for k, v in bound_arg_types.items()},
            bound_arg_values,
        )

        if return_type is None:
            raise WarpCodegenError(f"Cannot compute gradient of void function '{func.key}'")

        # Function parameters are specialization inputs, not native function
        # arguments, and their adjoints are not representable.
        input_types = {
            name: typ for name, typ in func.input_types.items() if not warp._src.types.is_warp_function_annotation(typ)
        }

        # Load input arguments into variables
        fwd_args_loaded = [adj.load(bound_args[name]) for name in input_types.keys()]

        # Determine return type structure
        if isinstance(return_type, Sequence):
            return_types = list(return_type)
        else:
            return_types = [return_type]

        # Determine if we need to include the forward output in the adjoint call.
        # Builtins with require_original_output_arg=True or multiple outputs need it.
        # User functions don't include it (unless multiple outputs).
        adj.validate_external_adjoint(func, (*bound_arg_types.values(), *return_types))
        if any(adj.type_contains_native_value(typ) for typ in return_types):
            raise WarpCodegenError(
                f"Cannot compute gradient of '{func.key}': native value outputs do not have a gradient seed."
            )

        if not adj.supports_native_adjoint(func, bound_arg_types.values(), return_types):
            raise WarpCodegenError(
                f"Cannot compute gradient of '{func.key}': native context requires a Warp function body "
                "or an explicit custom gradient."
            )

        include_fwd_output = (
            func.require_original_output_arg or len(return_types) > 1
        ) and func.custom_grad_func is None

        # Call the forward function first to get the output value(s)
        # (needed for adjoint functions that require the original output)
        fwd_output_vars = []
        if include_fwd_output:
            if not func.is_builtin():
                adj.called_user_functions.setdefault(func, None)
            fwd_output_vars = [adj.add_var(typ) for typ in return_types]
            call_outputs = fwd_output_vars if len(return_types) > 1 else []
            assignment = f"{fwd_output_vars[0].emit()} = " if len(return_types) == 1 else ""
            arg_str = ", ".join(arg.emit() for arg in (*fwd_args_loaded, *call_outputs))
            replay_name = adj.replay_function(func)
            adj.add_forward(
                f"{assignment}{func.namespace}{func.native_func}({arg_str});",
                replay=f"{assignment}{replay_name}({arg_str});",
            )

        # Create local variables for adjoint inputs initialized to 0
        adj_input_vars = []
        for typ in input_types.values():
            local_var = adj.add_var(typ)
            adj.add_forward(f"{local_var.emit()} = {{}};")  # Zero-initialize
            adj_input_vars.append(local_var)

        # Create local variable(s) for adjoint return initialized to 1.0
        adj_ret_vars = []
        for ret_type in return_types:
            local_var = adj.add_var(ret_type)
            adj.add_forward(f"{local_var.emit()} = {local_var.ctype()}(1);")
            adj_ret_vars.append(local_var)

        # Build arguments for calling the adjoint function.
        # Signature varies:
        # - Builtins: adj_func(primal_inputs..., primal_output, adj_inputs..., adj_ret)
        # - User funcs: adj_func(primal_inputs..., adj_inputs..., adj_ret)
        adj_call_args = []
        for arg in fwd_args_loaded:
            adj_call_args.append(arg.emit())
        if include_fwd_output:
            for fwd_out in fwd_output_vars:
                adj_call_args.append(fwd_out.emit())
        for local_var in adj_input_vars:
            adj_call_args.append(local_var.emit())
        for local_var in adj_ret_vars:
            adj_call_args.append(local_var.emit())

        adj_call_args_str = ", ".join(adj_call_args)

        # Call the function's adjoint (accumulates into local vars)
        adj.add_forward(f"{func.namespace}adj_{func.native_func}({adj_call_args_str});")

        # Return the accumulated adjoint(s)
        if len(adj_input_vars) == 1:
            return adj_input_vars[0]
        else:
            # Return as a tuple
            result_var = adj.add_var(
                warp._src.types.tuple_t(
                    types=tuple(input_types.values()),
                    values=(None,) * len(input_types),
                )
            )
            ctypes_str = ", ".join(Var.type_to_ctype(t) for t in input_types.values())
            adj_returns = ", ".join(v.emit() for v in adj_input_vars)
            adj.add_forward(f"{result_var.emit()} = wp::tuple_t<{ctypes_str}>({adj_returns});")
            return result_var

    def add_return(adj, var):
        if var is None or len(var) == 0:
            # Rewritten to `continue;` for CUDA grid-stride kernels by codegen_func_forward().
            adj.add_forward("return;", f"goto label{adj.label_count};")
        elif len(var) == 1:
            adj.add_forward(f"return {var[0].emit()};", f"goto label{adj.label_count};")
            if not adj.type_contains_native_value(var[0].type):
                adj.add_reverse("adj_" + str(var[0]) + " += adj_ret;")
        else:
            for i, v in enumerate(var):
                adj.add_forward(f"ret_{i} = {v.emit()};")
                if not adj.type_contains_native_value(v.type):
                    adj.add_reverse(f"adj_{v} += adj_ret_{i};")
            adj.add_forward("return;", f"goto label{adj.label_count};")

        adj.add_reverse(f"label{adj.label_count}:;")

        adj.label_count += 1

    # define an if statement
    def begin_if(adj, cond):
        cond = adj.load(cond)
        adj.add_forward(f"if ({cond.emit()}) {{")
        adj.add_reverse("}")

        adj.indent()

    def end_if(adj, cond):
        adj.dedent()

        adj.add_forward("}")
        cond = adj.load(cond)
        adj.add_reverse(f"if ({cond.emit()}) {{")

    def begin_else(adj, cond):
        # Reference guards can emit loads between branches; keep them as paired ifs.
        if is_reference(cond.type):
            cond = adj.load(cond)
            adj.add_forward(f"if (!{cond.emit()}) {{")
        else:
            # A real else avoids excess reconvergence and register copies in CUDA loops.
            adj.add_forward("else {")
        adj.add_reverse("}")

        adj.indent()

    def end_else(adj, cond):
        adj.dedent()

        adj.add_forward("}")
        cond = adj.load(cond)
        adj.add_reverse(f"if (!{cond.emit()}) {{")

    # define a for-loop
    def begin_for(adj, iter, constant_range=None):
        if constant_range is not None:
            adj.add_forward(f"{iter.emit()} = {constant_range.start};")

        cond_block = adj.begin_block("for")
        adj.loop_blocks.append(cond_block)
        adj.add_forward(f"start_{cond_block.label}:;")
        adj.indent()

        # evaluate cond
        if constant_range is None:
            adj.add_forward(f"if (iter_cmp({iter.emit()}) == 0) goto end_{cond_block.label};")
        else:
            exit_condition = constant_range.forward_exit_condition(iter.emit())
            adj.add_forward(f"if ({exit_condition}) goto end_{cond_block.label};")

        # evaluate iter
        if constant_range is None:
            val = adj.add_builtin_call("iter_next", [iter])
        else:
            val = adj.add_var(int32)
            adj.add_forward(f"{val.emit()} = {iter.emit()};")
            adj.add_forward(f"{iter.emit()} += {constant_range.step};")

        adj.begin_block()

        return val

    def end_for(adj, iter, constant_range=None, value=None, unroll_count=0, masked=None):
        body_block = adj.end_block()
        cond_block = adj.end_block()
        adj.loop_blocks.pop()

        ####################
        # forward pass

        if unroll_count:
            # Keep the range iterator's normal semantics, including the final
            # value of the loop target. The hint only overlaps independent loads.
            dst = adj.blocks[-1].body_forward
            pad = adj.indentation
            if masked:
                src, out = masked
                cursor = iter.emit()
                dst.append("#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1201__) || defined(__gfx1036__))")
                dst.append(f"{pad}{{")
                dst.append(f"{pad}auto visit = [&](int index) __attribute__((always_inline)) {{")
                dst.append(f"{pad}    {value.emit()} = index;")
                dst.extend(body_block.body_forward)
                dst.append(f"{pad}}};")
                dst.append(f"{pad}unsigned long long pending = 0;")
                dst.append(f"{pad}if ({cursor}.step == 1 && {cursor}.i == {cursor}.start")
                dst.append(f"{pad}    && wp::hip_disjoint_broadcast_output({src.emit()}, {out.emit()})")
                dst.append(f"{pad}    && wp::hip_broadcast_nonzero_mask({src.emit()}, {cursor}.start, {cursor}.end, pending)) {{")
                dst.append(f"{pad}    while (pending) {{")
                dst.append(f"{pad}        visit(__builtin_ctzll(pending));")
                dst.append(f"{pad}        pending &= pending - 1;")
                dst.append(f"{pad}    }}")
                dst.append(f"{pad}}} else {{")
                dst.append(f"#pragma clang loop unroll_count({unroll_count})")
                dst.append(f"{pad}    while (wp::iter_cmp({cursor})) visit(wp::iter_next({cursor}));")
                dst.append(f"{pad}}}")
                dst.append(f"{pad}}}")
                dst.append("#else")
            dst.append("#if defined(__gfx1201__) || defined(__gfx1036__)")
            dst.append(f"#pragma clang loop unroll_count({unroll_count})")
            dst.append("#endif")
            dst.append(f"{pad}while (wp::iter_cmp({iter.emit()})) {{")
            dst.append(f"{pad}    {value.emit()} = wp::iter_next({iter.emit()});")
            dst.extend(body_block.body_forward)
            dst.append(pad + "}")
            if masked:
                dst.append("#endif")
            adj.dedent()
        else:
            for i in cond_block.body_forward:
                adj.blocks[-1].body_forward.append(i)

            for i in body_block.body_forward:
                adj.blocks[-1].body_forward.append(i)

            adj.add_forward(f"goto start_{cond_block.label};", skip_replay=True)

            adj.dedent()
            adj.add_forward(f"end_{cond_block.label}:;", skip_replay=True)

        ####################
        # reverse pass

        reverse = []

        if constant_range is None:
            # reverse iterator
            reverse.append(adj.indentation + f"{iter.emit()} = wp::iter_reverse({iter.emit()});")
            for i in cond_block.body_forward:
                reverse.append(i)
        else:
            reverse.append(adj.indentation + f"{iter.emit()} = {constant_range.last};")
            reverse.append(adj.indentation + f"start_{cond_block.label}:;")
            exit_condition = constant_range.reverse_exit_condition(iter.emit())
            reverse.append(adj.indentation + f"\tif ({exit_condition}) goto end_{cond_block.label};")
            reverse.append(adj.indentation + f"\t{value.emit()} = {iter.emit()};")
            reverse.append(adj.indentation + f"\t{iter.emit()} -= {constant_range.step};")

        # zero adjoints
        for i in body_block.vars:
            if is_tile(i.type):
                if i.type.owner:
                    reverse.append(adj.indentation + f"\t{i.emit_adj()}.grad_zero();")
                # Non-owner tile adjoints are alias handles - their grad pointer
                # references storage owned by another tile (typically a
                # loop-invariant accumulator). Resetting here would corrupt that
                # storage and null the alias pointers in this local handle.
            else:
                reverse.append(adj.indentation + f"\t{i.emit_adj()} = {{}};")

        # replay
        for i in body_block.body_replay:
            reverse.append(i)

        # reverse
        for i in reversed(body_block.body_reverse):
            reverse.append(i)

        reverse.append(adj.indentation + f"\tgoto start_{cond_block.label};")
        reverse.append(adj.indentation + f"end_{cond_block.label}:;")

        adj.blocks[-1].body_reverse.extend(reversed(reverse))
        adj.blocks[-1].reverse_calls.update(body_block.replay_calls | body_block.reverse_calls)

        # An enclosing loop must also zero this loop's adjoints at each of its reverse iterations:
        # a later sibling loop that reassigns one of these vars reads its adjoint via adj_assign.
        adj.blocks[-1].vars.extend(cond_block.vars)
        adj.blocks[-1].vars.extend(body_block.vars)

    # define a while loop
    def begin_while(adj, cond):
        # evaluate condition in its own block
        # so we can control replay
        cond_block = adj.begin_block("while")
        adj.loop_blocks.append(cond_block)
        adj.add_forward(f"start_{cond_block.label}:;")

        c = adj.eval(cond)
        c = adj.load(c)

        adj.add_forward(f"if (({c.emit()}) == false) goto end_{cond_block.label};")

        # being block around loop
        adj.begin_block()
        adj.indent()

    def end_while(adj):
        adj.dedent()
        body_block = adj.end_block()
        cond_block = adj.end_block()
        adj.loop_blocks.pop()

        ####################
        # forward pass

        for i in cond_block.body_forward:
            adj.blocks[-1].body_forward.append(i)

        for i in body_block.body_forward:
            adj.blocks[-1].body_forward.append(i)

        adj.blocks[-1].body_forward.append(f"goto start_{cond_block.label};")
        adj.blocks[-1].body_forward.append(f"end_{cond_block.label}:;")

        ####################
        # reverse pass
        reverse = []

        # Re-evaluate the condition using its replay calls, including callbacks.
        for i in cond_block.body_replay:
            reverse.append(i)

        # zero adjoints of local vars
        for i in body_block.vars:
            if is_tile(i.type):
                if i.type.owner:
                    reverse.append(f"{i.emit_adj()}.grad_zero();")
                # Non-owner tile adjoints are alias handles - their grad pointer
                # references storage owned by another tile (typically a
                # loop-invariant accumulator). Resetting here would corrupt that
                # storage and null the alias pointers in this local handle.
            else:
                reverse.append(f"{i.emit_adj()} = {{}};")

        # replay
        for i in body_block.body_replay:
            reverse.append(i)

        # reverse
        for i in reversed(body_block.body_reverse):
            reverse.append(i)

        reverse.append(f"goto start_{cond_block.label};")
        reverse.append(f"end_{cond_block.label}:;")

        # output
        adj.blocks[-1].body_reverse.extend(reversed(reverse))
        adj.blocks[-1].reverse_calls.update(body_block.replay_calls | body_block.reverse_calls)
        adj.blocks[-1].reverse_calls.update(cond_block.replay_calls)

    def emit_FunctionDef(adj, node):
        adj.fun_def_lineno = node.lineno

        for f in node.body:
            # Skip variable creation for standalone constants, including docstrings
            if isinstance(f, ast.Expr) and isinstance(f.value, ast.Constant):
                continue
            adj.eval(f)

        if adj.return_var is not None and len(adj.return_var) == 1:
            if not isinstance(node.body[-1], ast.Return):
                adj.add_forward("return {};", skip_replay=True)

        # native function case: return type is specified, eg -> int or -> wp.float32
        is_func_native = False
        if node.decorator_list is not None and len(node.decorator_list) == 1:
            obj = node.decorator_list[0]
            if isinstance(obj, ast.Call):
                if isinstance(obj.func, ast.Attribute):
                    if obj.func.attr == "func_native":
                        is_func_native = True
        if is_func_native and "return" in adj.arg_types:
            ret_type = adj.arg_types["return"]
            if not (type_is_value(ret_type) or warp._src.types.is_native_type(ret_type) or is_array(ret_type)):
                raise WarpCodegenError(
                    f"Native function '{adj.fun_name}' has unsupported return type `{ret_type}`. "
                    "Expected a Warp value, native value, array, or fixedarray type."
                )
            var = Var(label="return_type", type=ret_type)
            adj.return_var = (var,)

    def emit_If(adj, node):
        if len(node.body) == 0:
            return None

        # eval condition
        cond = adj.eval(node.test)

        if cond.constant is not None:
            # resolve constant condition
            if cond.constant:
                for stmt in node.body:
                    adj.eval(stmt)
            else:
                for stmt in node.orelse:
                    adj.eval(stmt)
            return None

        if not is_reference(cond.type) and any(var is cond for var in adj.symbols.values()):
            # A dynamic loop can overwrite a named value guard. Snapshot it so branch
            # execution, merging, and reverse guards share the same decision. Unnamed
            # guards cannot be overwritten, and extra copies can slow CUDA compilation.
            cond = adj.add_builtin_call("copy", [cond])

        # save the symbol map from before the conditional
        symbols_prev = adj.symbols.copy()

        # eval the 'if' body as `if (cond)`
        adj.begin_if(cond)

        for stmt in node.body:
            adj.eval(stmt)

        adj.end_if(cond)

        # capture the symbol versions produced by the 'if' branch, then restore the
        # pre-conditional symbol map so the 'else' branch is lowered independently.
        #
        # This matters for variables that are first assigned inside the 'if' branch
        # (i.e. they have no version prior to the conditional): lowering the 'else'
        # branch on top of the 'if' branch's symbol map would let those branch-local
        # versions be referenced from inside the 'else' branch (e.g. as the "previous"
        # operand of a nested phi/select), even though they are never assigned on the
        # 'else' path. That produces selects over locals that are only defined on the
        # opposite path, which miscompiles on CUDA under register pressure and
        # corrupts the merged value.
        symbols_if = adj.symbols
        adj.symbols = symbols_prev.copy()

        # evaluate 'else' statement as if (!cond)
        if len(node.orelse) > 0:
            adj.begin_else(cond)

            for stmt in node.orelse:
                adj.eval(stmt)

            adj.end_else(cond)

        symbols_else = adj.symbols

        # detect symbols with conflicting definitions across the two branches and
        # resolve them with a phi (select) function based on `cond`
        merged = symbols_prev.copy()
        for sym in dict.fromkeys((*symbols_if.keys(), *symbols_else.keys())):
            prev_var = symbols_prev.get(sym)
            if_var = symbols_if.get(sym, prev_var)
            else_var = symbols_else.get(sym, prev_var)

            if if_var is else_var:
                # not modified relative to the shared pre-conditional version
                if if_var is not None:
                    merged[sym] = if_var
            elif if_var is None:
                # only assigned on the 'else' path
                merged[sym] = else_var
            elif else_var is None:
                # only assigned on the 'if' path
                merged[sym] = if_var
            else:
                # insert a phi function that selects the 'if'/'else' version based on cond
                merged[sym] = adj.add_builtin_call("where", [cond, if_var, else_var])

        adj.symbols = merged

    def emit_IfExp(adj, node):
        cond = adj.eval(node.test)

        if cond.constant is not None:
            return adj.eval(node.body) if cond.constant else adj.eval(node.orelse)

        def load_ifexp_branch(var):
            if is_reference(var.type):
                return adj.add_builtin_call("copy", [var])
            return adj.load(var)

        adj.begin_if(cond)
        body = adj.eval(node.body)
        body = load_ifexp_branch(body)
        adj.end_if(cond)

        adj.begin_else(cond)
        orelse = adj.eval(node.orelse)
        orelse = load_ifexp_branch(orelse)
        adj.end_else(cond)

        return adj.add_builtin_call("where", [cond, body, orelse])

    def emit_Compare(adj, node):
        # node.left, node.ops (list of ops), node.comparators (things to compare to)
        # e.g. (left ops[0] node.comparators[0]) ops[1] node.comparators[1]

        left = adj.eval(node.left)
        comps = [adj.eval(comp) for comp in node.comparators]
        gather = getattr(adj, "_hip_gather_predicate", None)
        if gather is not None and node is gather[0]:
            # Reuse the exact RHS produced by the ordinary typed frontend,
            # including its existing handling of enum or module constants.
            gather[1] = comps[0] if isinstance(comps[0], Var) else None
        op_strings = [builtin_operators[type(op)] for op in node.ops]

        return adj.add_comp(op_strings, left, comps)

    def emit_BoolOp(adj, node):
        # op, expr list values

        op = node.op
        if isinstance(op, ast.And):
            is_and = True
        elif isinstance(op, ast.Or):
            is_and = False
        else:
            raise WarpCodegenKeyError(f"Op {op} is not supported")

        # Short-circuit evaluation: only evaluate subsequent operands
        # if the result so far permits it (true for 'and', false for 'or').
        output = adj.add_var(builtins.bool)
        first = adj.eval(node.values[0])
        first = adj.load(first)
        adj.add_forward(f"{output.emit()} = {first.emit()};")

        for expr in node.values[1:]:
            # Guard: only evaluate next operand if short-circuit condition holds
            if is_and:
                adj.add_forward(f"if ({output.emit()}) {{")
                adj.add_reverse("}")
            else:
                adj.add_forward(f"if (!{output.emit()}) {{")
                adj.add_reverse("}")
            adj.indent()

            val = adj.eval(expr)
            val = adj.load(val)
            op_str = "&&" if is_and else "||"
            adj.add_forward(f"{output.emit()} = {output.emit()} {op_str} {val.emit()};")

            adj.dedent()
            adj.add_forward("}")
            if is_and:
                adj.add_reverse(f"if ({output.emit()}) {{")
            else:
                adj.add_reverse(f"if (!{output.emit()}) {{")

        return output

    def emit_Name(adj, node):
        # a static expression that resolved to a Warp function is rewritten to an `__warp_func__`
        # Name node carrying the function on `warp_func` (see replace_static_expressions). Return it
        # directly so it can be bound to a local, e.g. `func = wp.static(...)`.
        if hasattr(node, "warp_func"):
            return node.warp_func

        # lookup symbol, if it has already been assigned to a variable then return the existing mapping
        if node.id in adj.symbols:
            return adj.symbols[node.id]

        obj = adj.resolve_external_reference(node.id)

        if obj is None:
            raise WarpCodegenKeyError("Referencing undefined symbol: " + str(node.id))

        if warp._src.types.is_value(obj):
            # evaluate constant
            out = adj.add_constant(obj)
            adj.symbols[node.id] = out
            return out

        # the named object is either a function, class name, or module
        # pass it back to the caller for processing
        if isinstance(obj, warp._src.context.Function):
            return obj
        if isinstance(obj, type):
            return obj
        if isinstance(obj, Struct):
            if adj.builder is not None:
                adj.builder.build_struct_recursive(obj)
            return obj
        if isinstance(obj, types.ModuleType):
            return obj

        raise TypeError(f"Invalid external reference type: {type(obj)}")

    @staticmethod
    def resolve_type_attribute(var_type: type, attr: str):
        if type_is_value(var_type):
            if attr == "dtype":
                return type_scalar_type(var_type)
            elif attr == "length":
                return type_size(var_type)

        return getattr(var_type, attr, None)

    def vector_component_index(adj, component, vector_type):
        if len(component) != 1:
            raise WarpCodegenAttributeError(f"Vector swizzle must be single character, got .{component}")

        dim = vector_type._shape_[0]
        swizzles = "xyzw"[0:dim]
        if component not in swizzles:
            raise WarpCodegenAttributeError(
                f"Vector swizzle for {vector_type} must be one of {swizzles}, got {component}"
            )

        index = swizzles.index(component)
        index = adj.add_constant(index)
        return index

    def transform_component(adj, component):
        if len(component) != 1:
            raise WarpCodegenAttributeError(f"Transform attribute must be single character, got .{component}")

        if component not in ("p", "q"):
            raise WarpCodegenAttributeError(f"Attribute for transformation must be either 'p' or 'q', got {component}")

        return component

    @staticmethod
    def is_differentiable_value_type(var_type):
        # checks that the argument type is a value type (i.e, not an array)
        # possibly holding differentiable values (for which gradients must be accumulated)
        return type_scalar_type(var_type) in float_types or isinstance(var_type, Struct)

    @staticmethod
    def type_contains_native_value(var_type):
        # Read the live registry so later addon registrations activate these checks.
        if not warp._src.types._native_value_types:
            return False
        var_type = strip_reference(var_type)
        if warp._src.types.is_native_type(var_type):
            return True
        if is_array(var_type):
            return Adjoint.type_contains_native_value(var_type.dtype)
        return False

    def emit_Attribute(adj, node, aggregate=None, *, as_target=False):
        if hasattr(node, "is_adjoint"):
            node.value.is_adjoint = True

        if aggregate is None:
            aggregate = adj.eval(node.value)

        try:
            if isinstance(aggregate, Var) and aggregate.constant is not None:
                # this case may occur when the attribute is a constant, e.g.: `IntEnum.A.value`
                if warp._src.types.is_native_type(type(aggregate.constant)):
                    try:
                        return adj.add_constant(getattr(aggregate.constant, node.attr))
                    except AttributeError as e:
                        raise WarpCodegenAttributeError(
                            f"Native type '{type(aggregate.constant).__name__}' has no field '{node.attr}'"
                        ) from e

                if isinstance(aggregate.constant, StructInstance):
                    # read the field at compile time, keeping its declared type
                    field_type = _aggregate_vars(aggregate.type)[node.attr].type
                    value = getattr(aggregate.constant, node.attr)
                    if field_type is warp._src.types.handle:
                        field_type = warp._src.types.uint64
                    if field_type in warp._src.types.scalar_and_bool_types:
                        # unwrap Warp scalars first so that e.g. wp.float64(inf) is not wrapped twice
                        value = field_type(getattr(value, "value", value))
                    return adj.add_constant(value)

                # vector, quaternion, and transform constants use the regular component access below
                if not isinstance(aggregate.constant, ctypes.Array):
                    return aggregate

            if isinstance(aggregate, types.ModuleType) or isinstance(aggregate, type):
                out = getattr(aggregate, node.attr)

                if isinstance(out, (enum.IntEnum, enum.IntFlag)):
                    return adj.add_constant(int(out))

                if warp._src.types.is_value(out):
                    return adj.add_constant(out)

                return out

            if hasattr(node, "is_adjoint"):
                # create a Var that points to the struct attribute, i.e.: directly generates `struct.attr` when used
                attr_name = aggregate.label + "." + node.attr
                attr_type = _aggregate_vars(aggregate.type)[node.attr].type

                attr = Var(attr_name, attr_type)
                if isinstance(aggregate, Var):
                    attr_var = aggregate.type.vars[node.attr]
                    if origin := adj.reference_origin_for_var(aggregate):
                        attr.ref_origin = origin.extend_field(node.attr)
                    adj.deterministic.propagate_attribute_reference(attr, aggregate, attr_var, attr_type)
                    adj.apply_struct_array_field_metadata(attr, aggregate, (attr_var.label,))
                return attr

            aggregate_type = strip_reference(aggregate.type)

            if as_target and (slot := adj.select_array_slot(aggregate, attr=node.attr)) is not None:
                origin = adj.reference_origin_for_var(aggregate)
                if origin is not None:
                    if type_is_vector(aggregate_type) or type_is_quaternion(aggregate_type):
                        origin = origin.extend_index(adj.vector_component_index(node.attr, aggregate_type))
                    else:
                        origin = origin.extend_field(node.attr)
                return adj.array_slot_reference(slot, origin)

            # reading a vector or quaternion component
            if type_is_vector(aggregate_type) or type_is_quaternion(aggregate_type):
                index = adj.vector_component_index(node.attr, aggregate_type)
                out = adj.add_builtin_call("extract", [aggregate, index])

                if origin := adj.reference_origin_for_var(aggregate):
                    out.ref_origin = origin.extend_index(index)

                return out

            elif type_is_transformation(aggregate_type):
                component = adj.transform_component(node.attr)

                if component == "p":
                    out = adj.add_builtin_call("transform_get_translation", [aggregate])
                else:
                    out = adj.add_builtin_call("transform_get_rotation", [aggregate])

                if origin := adj.reference_origin_for_var(aggregate):
                    out.ref_origin = origin.extend_field(component)

                return out

            else:
                attr_var = _aggregate_vars(aggregate_type)[node.attr]

                # represent pointer types as uint64
                if isinstance(attr_var.type, pointer_t):
                    cast = f"({Var.dtype_to_ctype(uint64)}*)"
                    adj_cast = f"({Var.dtype_to_ctype(attr_var.type.dtype)}*)"
                    attr_type = Reference(uint64)
                else:
                    cast = ""
                    adj_cast = ""
                    attr_type = Reference(attr_var.type)

                attr = adj.add_var(attr_type)
                # Array descriptor fields, such as ``shape``, must be taken from
                # the descriptor Var itself; replaying an origin may reconstruct
                # an rvalue view like ``wp::view(...).shape``.
                origin = None if is_array(aggregate_type) else adj.reference_origin_for_var(aggregate)

                if origin is not None:
                    attr.ref_origin = origin.extend_field(
                        attr_var.label,
                        pointer_cast=cast,
                        adjoint_pointer_cast=adj_cast,
                    )
                    adj.add_forward(f"{attr.emit()} = {attr.ref_origin.emit_pointer()};")
                elif is_reference(aggregate.type):
                    adj.add_forward(f"{attr.emit()} = {cast}&({aggregate.emit()}->{attr_var.label});")
                else:
                    adj.add_forward(f"{attr.emit()} = {cast}&({aggregate.emit()}.{attr_var.label});")

                adj.deterministic.propagate_attribute_reference(attr, aggregate, attr_var, attr_type)
                adj.apply_struct_array_field_metadata(attr, aggregate, (attr_var.label,))

                # Native members are primal context, including when reached
                # through a Warp struct. Their placeholder adjoints stay inactive.
                if warp._src.types.is_native_type(aggregate_type) or adj.type_contains_native_value(attr_type):
                    return attr
                # Skip placeholder adjoints for descriptor fields to preserve the
                # shape and pointer used for gradient writes to the adjoint array.
                if is_array(aggregate_type):
                    return attr
                if adj.is_differentiable_value_type(strip_reference(attr_type)):
                    adj.add_reverse(f"{aggregate.emit_adj()}.{attr_var.label} += {adj_cast}{attr.emit_adj()};")
                else:
                    adj.add_reverse(f"{aggregate.emit_adj()}.{attr_var.label} = {adj_cast}{attr.emit_adj()};")

                return attr

        except (KeyError, AttributeError) as e:
            # Try resolving as type attribute
            aggregate_type = strip_reference(aggregate.type) if isinstance(aggregate, Var) else aggregate

            type_attribute = adj.resolve_type_attribute(aggregate_type, node.attr)
            if type_attribute is not None:
                return type_attribute

            if isinstance(aggregate, Var):
                node_name = get_node_name_safe(node.value)
                raise WarpCodegenAttributeError(
                    f"Error, `{node.attr}` is not an attribute of '{node_name}' ({type_repr(aggregate.type)})"
                ) from e
            raise WarpCodegenAttributeError(f"Error, `{node.attr}` is not an attribute of '{aggregate}'") from e

    def emit_Assert(adj, node):
        # eval condition
        cond = adj.eval(node.test)
        cond = adj.load(cond)

        source_segment = ast.get_source_segment(adj.source, node)
        # If a message was provided with the assert, " marks can interfere with the generated code
        escaped_segment = source_segment.replace('"', '\\"')

        adj.add_forward(f'assert(((void)"{escaped_segment}",{cond.emit()}));')

    def emit_Constant(adj, node):
        if node.value is None:
            raise WarpCodegenTypeError("None type unsupported")
        else:
            return adj.add_constant(node.value)

    def emit_BinOp(adj, node):
        # evaluate binary operator arguments

        if adj.builder_options.get("verify_autograd_array_access", False):
            # array overwrite tracking: in-place operators are a special case
            # x[tid] = x[tid] + 1 is a read followed by a write, but we only want to record the write
            # so we save the current arg read flags and restore them after lhs eval
            is_read_states = []
            for arg in adj.args:
                is_read_states.append(arg.is_read)

        # evaluate lhs binary operator argument
        left = adj.eval(node.left)

        if adj.builder_options.get("verify_autograd_array_access", False):
            # restore arg read flags
            for i, arg in enumerate(adj.args):
                arg.is_read = is_read_states[i]

        # evaluate rhs binary operator argument
        right = adj.eval(node.right)

        name = builtin_operators[type(node.op)]

        try:
            # Check if there is any user-defined overload for this operator
            user_func = adj.resolve_external_reference(name)
            if isinstance(user_func, warp._src.context.Function):
                return adj.add_call(user_func, (left, right), {}, {})
        except WarpCodegenError:
            pass

        return adj.add_builtin_call(name, [left, right])

    def emit_UnaryOp(adj, node):
        # evaluate unary op arguments
        arg = adj.eval(node.operand)

        # evaluate expression to a compile-time constant if arg is a constant
        if isinstance(arg.constant, (builtins.int, builtins.float)):
            if isinstance(node.op, ast.USub):
                # When the operand is a literal constant (ast.Constant), the
                # arg Var was just created and is not referenced by any symbol,
                # so we can safely repurpose it with the negated value to avoid
                # emitting a dead variable with a potentially truncating
                # constant initializer (e.g. int32 assigned a 64-bit literal).
                if isinstance(node.operand, ast.Constant):
                    arg.constant = -arg.constant
                    return arg
                return adj.add_constant(-arg.constant)

        name = builtin_operators[type(node.op)]

        return adj.add_builtin_call(name, [arg])

    def materialize_redefinitions(adj, symbols):
        # detect symbols with conflicting definitions (assigned inside the for loop)
        for items in symbols.items():
            sym = items[0]
            var1 = items[1]
            var2 = adj.symbols[sym]

            if var1 != var2:
                # the `var1.constant is not None` half of this guard is load-bearing: a name
                # re-declared as an ordinary variable (e.g. `i = int(0)`) has a non-constant
                # loop-entry value, so it fails the test and is materialized below like any
                # other mutated local; only a genuine leftover iterator constant is skipped.
                if adj.is_constant_iter_symbol(sym) and var1.constant is not None:
                    # ignore constant overwriting in for-loops if it is a loop iterator
                    # (it is no problem to unroll static loops multiple times in sequence)
                    continue

                if not adj.custom_reverse_mode:
                    lineno = adj.lineno + adj.fun_lineno
                    line = adj.source_lines[adj.lineno]
                    msg = f'Warning: detected mutated variable {sym} during a dynamic for-loop in function "{adj.fun_name}" at {adj.filename}:{lineno}: this may not be a differentiable operation.\n{line}'
                    log_debug(msg)

                if var1.constant is not None:
                    raise WarpCodegenError(
                        f"Error mutating a constant {sym} inside a dynamic loop, use the following syntax: pi = float(3.141) to declare a dynamic variable"
                    )

                # overwrite the old variable value (violates SSA)
                adj.add_builtin_call("assign", [var1, var2])

                # reset the symbol to point to the original variable
                adj.symbols[sym] = var1

    def _promote_mutated_iter_constants(adj, body):
        # Before a dynamic loop, demote any leftover static-loop iterator constant that the
        # loop body reassigns into a mutable local, so the mutation is carried across
        # iterations (materialized) like a normal Python variable. Iterator constants the body
        # only reads are left untouched, so compile-time uses such as `range(i)` still unroll.
        # Nothing to promote unless an unrolled static loop has recorded an iterator constant;
        # this early-out keeps the scan off the common path (loops with no preceding static loop).
        if not adj.loop_const_iter_symbols:
            return
        mutated = {
            n.id for stmt in body for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        for name in mutated:
            var = adj.symbols.get(name)
            if adj.is_constant_iter_symbol(name) and isinstance(var, Var) and var.constant is not None:
                adj.symbols[name] = adj.add_builtin_call("copy", [var])

    def emit_While(adj, node):
        adj._promote_mutated_iter_constants(node.body)
        adj.begin_while(node.test)

        adj.loop_symbols.append(adj.symbols.copy())

        # eval body
        for s in node.body:
            adj.eval(s)

        adj.materialize_redefinitions(adj.loop_symbols[-1])
        adj.loop_symbols.pop()

        adj.end_while()

    def eval_num(adj, a):
        if isinstance(a, ast.Constant):
            return True, a.value
        if isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.USub) and isinstance(a.operand, ast.Constant):
            # Negative constant
            return True, -a.operand.value

        # try and resolve the expression to an object
        # e.g.: wp.constant in the globals scope
        obj, _ = adj.resolve_static_expression(a)

        if obj is None:
            obj = adj.eval(a)

        if isinstance(obj, Var) and obj.constant is not None:
            obj = obj.constant

        return warp._src.types.is_int(obj), obj

    def contains_loop_control(adj, body, control_type):
        """Check for a transfer targeting this loop, excluding nested loops."""
        for statement in body:
            if isinstance(statement, control_type):
                return True
            if isinstance(statement, ast.If) and (
                adj.contains_loop_control(statement.body, control_type)
                or adj.contains_loop_control(statement.orelse, control_type)
            ):
                return True
        return False

    def lower_unrolled_continues(adj, body, active_name):
        """Guard the remainder of an unrolled iteration after each continue.

        Ordinary conditionals preserve SSA versions for reverse-mode AD, including
        writes before a continue. Each remaining statement is emitted only once.
        Nested loops handle their own transfers. Copy modified nodes because the
        original AST is shared by subsequent builds and specializations.
        """
        result = []
        for index, statement in enumerate(body):
            if isinstance(statement, ast.Continue):
                assignment = ast.Assign(
                    targets=[ast.Name(id=active_name, ctx=ast.Store())], value=ast.Constant(value=False)
                )
                result.append(ast.copy_location(assignment, statement))
                return result, True

            may_continue = False
            if isinstance(statement, ast.If):
                conditional = shallowcopy(statement)
                conditional.body, body_continues = adj.lower_unrolled_continues(statement.body, active_name)
                conditional.orelse, else_continues = adj.lower_unrolled_continues(statement.orelse, active_name)
                may_continue = body_continues or else_continues
                result.append(conditional)
            else:
                result.append(statement)

            if may_continue:
                tail, _ = adj.lower_unrolled_continues(body[index + 1 :], active_name)
                if tail:
                    guard = ast.If(test=ast.Name(id=active_name, ctx=ast.Load()), body=tail, orelse=[])
                    result.append(ast.copy_location(guard, body[index + 1]))
                return result, True
        return result, False

    # returns a constant range() if unrollable, otherwise None
    def get_unroll_range(adj, loop):
        if (
            not isinstance(loop.iter, ast.Call)
            or not isinstance(loop.iter.func, ast.Name)
            or loop.iter.func.id != "range"
            or len(loop.iter.args) == 0
            or len(loop.iter.args) > 3
        ):
            return None

        # if all range() arguments are numeric constants we will unroll
        # note that this only handles trivial constants, it will not unroll
        # constant compile-time expressions e.g.: range(0, 3*2)

        # Evaluate the arguments and check that they are numeric constants
        # It is important to do that in one pass, so that if evaluating these arguments have side effects
        # the code does not get generated more than once
        range_args = [adj.eval_num(arg) for arg in loop.iter.args]
        arg_is_numeric, arg_values = zip(*range_args, strict=True)

        if all(arg_is_numeric):
            # All argument are numeric constants

            # len() gives the exact trip count, including for steps that don't divide the span
            # and for empty ranges
            constant_range = range(*arg_values)
            max_iters = len(constant_range)

            # test if we're above max unroll count
            max_unroll = adj.builder_options.get("max_unroll", 16)

            ok_to_unroll = True

            contains_static = False
            static_depends_on_loop = False
            loop_assigned_names: set[str] = set()
            if isinstance(loop.target, ast.Name):
                loop_assigned_names.add(loop.target.id)
            for stmt in loop.body:
                for sub_n in ast.walk(stmt):
                    if isinstance(sub_n, ast.Name) and isinstance(sub_n.ctx, ast.Store):
                        loop_assigned_names.add(sub_n.id)

            _spatial_query_names = (
                "bvh_query_ray",
                "bvh_query_aabb",
                "bvh_query_sphere",
                "bvh_query_capsule",
                "mesh_query_ray",
                "mesh_query_point",
                "mesh_query_aabb",
            )

            def _func_uses_spatial_query(fn_obj, seen=None) -> builtins.bool:
                if seen is None:
                    seen = set()
                if (
                    getattr(fn_obj, "key", None) in _spatial_query_names
                    or getattr(fn_obj, "native_func", None) in _spatial_query_names
                ):
                    return True
                pyfn = getattr(fn_obj, "func", fn_obj)
                if not hasattr(pyfn, "__code__") or id(pyfn) in seen:
                    return False
                seen.add(id(pyfn))
                cnames = pyfn.__code__.co_names
                if any(qn in cnames for qn in _spatial_query_names):
                    return True
                for cell in pyfn.__closure__ or ():
                    try:
                        val = cell.cell_contents
                    except ValueError:
                        continue
                    if hasattr(val, "func") or hasattr(val, "__code__"):
                        if _func_uses_spatial_query(val, seen):
                            return True
                globs = getattr(pyfn, "__globals__", None) or {}
                for nm in cnames:
                    val = globs.get(nm)
                    if val is not None and (hasattr(val, "func") or hasattr(val, "__code__")):
                        if _func_uses_spatial_query(val, seen):
                            return True
                return False

            body_calls_spatial_query = False
            for node in ast.walk(loop):
                if not isinstance(node, ast.Call):
                    continue
                try:
                    func, _ = adj.resolve_static_expression(node.func, eval_types=False)
                except Exception:
                    continue
                if adj.is_static_expression(func):
                    contains_static = True
                elif max_iters >= 2 and not body_calls_spatial_query:
                    if _func_uses_spatial_query(func):
                        body_calls_spatial_query = True

            if contains_static and body_calls_spatial_query:
                for stmt in loop.body:
                    for node in ast.walk(stmt):
                        if not isinstance(node, ast.Call):
                            continue
                        try:
                            func, _ = adj.resolve_static_expression(node.func, eval_types=False)
                        except Exception:
                            continue
                        if adj.is_static_expression(func):
                            for arg_n in node.args:
                                for sub_n in ast.walk(arg_n):
                                    if isinstance(sub_n, ast.Name) and sub_n.id in loop_assigned_names:
                                        static_depends_on_loop = True
                                        break
                                if static_depends_on_loop:
                                    break
                        if static_depends_on_loop:
                            break
                    if static_depends_on_loop:
                        break

            # Avoid statically unrolling constant loops whose body invokes BVH/mesh spatial
            # queries (which allocate per-query traversal stacks and large intersection code)
            # unless a wp.static() in the loop body depends on the loop variable.
            if (
                body_calls_spatial_query
                and not static_depends_on_loop
                and max_iters >= 2
                and not adj.emits_adjoint()
                and not adj.deterministic.enabled
            ):
                adj.has_non_unrolled_constant_loop = True
                ok_to_unroll = False
            elif contains_static:
                # Forced unrolling for loops with static expressions regardless of max_unroll
                if max_iters > max_unroll:
                    log_debug(
                        f"Notice: Forcing unroll of loop with {max_iters} iterations because it contains wp.static expressions."
                    )
                return constant_range

            # Apply max_unroll check only for regular loops (no static expressions)
            if ok_to_unroll and max_iters > max_unroll:
                adj.has_non_unrolled_constant_loop = True
                log_debug(
                    f"Warning: fixed-size loop count of {max_iters} is larger than the module 'max_unroll' limit of {max_unroll}, will generate dynamic loop."
                )
                ok_to_unroll = False

            elif adj.contains_loop_control(loop.body, ast.Break):
                log_debug("Warning: 'break' found in loop body, will generate dynamic loop.")
                ok_to_unroll = False

            if ok_to_unroll:
                return constant_range

            if not adj.contains_loop_control(loop.body, (ast.Break, ast.Continue)):
                return _NonUnrolledConstantRange(
                    constant_range.start,
                    constant_range.stop,
                    constant_range.step,
                )

        # Unroll is not possible, range needs to be valuated dynamically
        range_call = adj.add_builtin_call(
            "range",
            [adj.add_constant(val) if is_numeric else val for is_numeric, val in range_args],
        )
        return range_call

    def record_constant_iter_symbol(adj, sym):
        adj.loop_const_iter_symbols.add(sym)

    def is_constant_iter_symbol(adj, sym):
        return sym in adj.loop_const_iter_symbols

    def is_hip_gather_dot_loop(adj, node):
        # Match a straight-line gather with one final FP32 accumulator update.
        *prefix, update = node.body
        if not (
            isinstance(update, ast.AugAssign)
            and isinstance(update.op, ast.Add)
            and isinstance(update.target, ast.Name)
            and getattr(adj.symbols.get(update.target.id), "type", None) == float32
            and isinstance(update.value, ast.BinOp)
            and isinstance(update.value.op, ast.Mult)
            and prefix
            and all(isinstance(stmt, ast.Assign) for stmt in prefix)
        ):
            return False
        product_indices = set()
        for operand in (update.value.left, update.value.right):
            if not isinstance(operand, ast.Subscript) or not isinstance(operand.value, ast.Name):
                return False
            source = getattr(adj.symbols.get(operand.value.id), "type", None)
            if not (matches_array_class(source, array) and source.dtype == float32):
                return False
            product_indices.update(n.id for n in ast.walk(operand.slice) if isinstance(n, ast.Name))
        for stmt in prefix:
            if any(isinstance(n, (ast.Attribute, ast.Subscript)) for target in stmt.targets for n in ast.walk(target)):
                return False
        for stmt in prefix:
            assigned = {n.id for target in stmt.targets for n in ast.walk(target) if isinstance(n, ast.Name)}
            if assigned.isdisjoint(product_indices):
                continue
            for load in ast.walk(stmt.value):
                if isinstance(load, ast.Subscript) and isinstance(load.value, ast.Name):
                    source = getattr(adj.symbols.get(load.value.id), "type", None)
                    if matches_array_class(source, array) and warp._src.types.type_is_int(source.dtype):
                        return True
        return False

    def hip_range_unroll_count(adj, node):
        if str(adj.builder_options.get("output_arch")).partition(":")[0] not in ("gfx1201", "gfx1036"):
            return 0
        if adj.is_hip_gather_dot_loop(node):
            return 4

        # Overlap predicate loads in a gated FP32 reduction. Both the loop and
        # the gated body must fall through, because this lowering removes the
        # original range loop's break and continue labels.
        if len(node.body) != 2:
            return 0
        load, branch = node.body
        if not (
            isinstance(load, ast.Assign)
            and len(load.targets) == 1
            and isinstance(load.targets[0], ast.Name)
            and isinstance(load.value, ast.Subscript)
            and isinstance(load.value.value, ast.Name)
            and isinstance(branch, ast.If)
            and not branch.orelse
        ):
            return 0
        source = getattr(adj.symbols.get(load.value.value.id), "type", None)
        predicate = branch.test
        update = branch.body[-1]
        if (
            matches_array_class(source, array)
            and source.dtype == float32
            and isinstance(predicate, ast.Compare)
            and isinstance(predicate.left, ast.Name)
            and predicate.left.id == load.targets[0].id
            and len(predicate.ops) == 1
            and isinstance(predicate.ops[0], ast.NotEq)
            and isinstance(predicate.comparators[0], ast.Constant)
            and predicate.comparators[0].value == 0
            and all(isinstance(stmt, ast.Assign) for stmt in branch.body[:-1])
            and isinstance(update, ast.AugAssign)
            and isinstance(update.op, ast.Add)
            and isinstance(update.target, ast.Name)
            and getattr(adj.symbols.get(update.target.id), "type", None) == float32
        ):
            return 2
        return 0

    def hip_masked_range_arrays(adj, node, previous_symbols):
        # Only a terminal reduction followed by one scalar array store may elide
        # zero iterations. Neither the index nor any other loop local escapes.
        body = adj.tree.body[0].body
        if adj.is_user_function or len(body) < 2 or body[-2] is not node:
            return None
        last = body[-1]
        if not isinstance(last, ast.Assign) or len(last.targets) != 1 or not isinstance(last.value, ast.Name):
            return None
        dest = last.targets[0]
        if not isinstance(dest, ast.Subscript) or not isinstance(dest.value, ast.Name):
            return None
        predicate, branch = node.body
        acc = branch.body[-1].target.id
        if predicate.targets[0].id == acc or last.value.id != acc or not isinstance(dest.slice, ast.Tuple):
            return None
        assigned = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        if any(not isinstance(n, ast.Name) or n.id in assigned for n in dest.slice.elts):
            return None
        if (assigned - {acc, node.target.id}) & previous_symbols.keys() or not all(
            isinstance(stmt, ast.Assign) for stmt in body[:-2]
        ):
            return None
        row_col = predicate.value.slice
        if not isinstance(row_col, ast.Tuple) or len(row_col.elts) != 2:
            return None
        row, col = row_col.elts
        if not (
            isinstance(col, ast.Name)
            and col.id == node.target.id
            and isinstance(row, ast.BinOp)
            and isinstance(row.op, ast.Mod)
            and isinstance(row.left, ast.Name)
            and isinstance(row.right, ast.Subscript)
            and isinstance(row.right.value, ast.Attribute)
            and row.right.value.attr == "shape"
            and isinstance(row.right.value.value, ast.Name)
            and row.right.value.value.id == predicate.value.value.id
            and isinstance(row.right.slice, ast.Constant)
            and row.right.slice.value == 0
        ):
            return None
        if isinstance(adj.resolve_external_reference("mod"), warp._src.context.Function):
            return None
        row_index = adj.symbols.get(row.left.id)
        if not isinstance(row_index, Var) or not warp._src.types.type_is_int(strip_reference(row_index.type)):
            return None

        def local_targets(stmt):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            return all(isinstance(n, (ast.Name, ast.Tuple, ast.Store)) for t in targets for n in ast.walk(t))

        def pure_region(owner, stmts):
            if not owner.hip_scalar_reads_only or owner.ref_params:
                return False
            for v in owner.args:
                t = v.type.dtype if matches_array_class(v.type, array) else v.type
                if not (warp._src.types.type_is_scalar(t) or warp._src.types.type_is_vector(t)):
                    return False
            for v in owner.variables:
                t = strip_reference(v.type)
                if not (
                    t in (warp._src.types.shape_t, warp._src.types.range_t, warp._src.types.bool)
                    or warp._src.types.type_is_scalar(t)
                    or warp._src.types.type_is_vector(t)
                ):
                    return False
            for stmt in stmts:
                for n in ast.walk(stmt):
                    if isinstance(n, (ast.Assign, ast.AugAssign)) and not local_targets(n):
                        return False
                    if not isinstance(
                        n,
                        (
                            ast.Assign,
                            ast.AugAssign,
                            ast.Return,
                            ast.If,
                            ast.For,
                            ast.Name,
                            ast.Constant,
                            ast.Tuple,
                            ast.Subscript,
                            ast.Attribute,
                            ast.Call,
                            ast.Compare,
                            ast.BinOp,
                            ast.UnaryOp,
                            ast.Load,
                            ast.Store,
                            ast.operator,
                            ast.unaryop,
                            ast.cmpop,
                        ),
                    ):
                        return False
            for func in owner.called_user_functions:
                if func.native_snippet is not None or not pure_region(func.adj, func.adj.tree.body[0].body):
                    return False
            return True

        if not pure_region(adj, body[:-1]):
            return None
        src_var = adj.symbols.get(predicate.value.value.id)
        dst_var = adj.symbols.get(dest.value.id)
        if not all(
            any(arg is v for arg in adj.args)
            and matches_array_class(v.type, array)
            and v.type.ndim == 2
            and v.type.dtype == float32
            for v in (src_var, dst_var)
        ):
            return None
        return src_var, dst_var

    def hip_phased_gather_loop(adj, node):
        """Issue predicated plain loads before an ordered four-term FP32 reduction."""
        opt = adj.builder_options
        if (
            str(opt.get("output_arch")).partition(":")[0] != "gfx1201"
            or opt.get("mode", "release") != "release"
            or opt.get("fast_math", False)
            or not opt.get("fuse_fp", True)
            or opt.get("optimization_level", 3) not in (None, 3)
            or opt.get("verify_fp", False)
            or opt.get("verify_autograd_array_access", False)
            or options.get("verify_autograd_array_access", False)
            or opt.get("lineinfo", False)
            or opt.get("deterministic", 0)
            or not adj.builder
            or not adj.builder._is_kernel(adj)
            or adj.builder.lto_enable_backward(adj)
            or len(node.body) != 2
            or not isinstance(node.body[1], ast.If)
        ):
            return None

        names = {}
        if not _match_hip_gather_loop(_HIP_GATHER_REDUCTION_LOOP, node, names):
            return None
        if adj.resolve_path(["range"]) is not builtins.range:
            return None
        names.pop("active_value")
        # The slow path rebinds iteration-local symbols. Skip this lowering if
        # those bindings can escape the loop, or if two roles share a symbol.
        if len(set(names.values())) != len(names):
            return None
        temporaries = {names[k] for k in ("member", "row", "address", "left", "right")}
        inside = set(ast.walk(node))
        if any(isinstance(n, ast.Name) and n.id in temporaries and n not in inside for n in ast.walk(adj.tree)):
            return None
        for key, dtype, ndim in (
            ("state", int32, 2), ("row_address", int32, 2), ("data", float32, 3), ("weight", float32, 2)
        ):
            typ = getattr(adj.symbols.get(names[key]), "type", None)
            if not matches_array_class(typ, array) or typ.dtype != dtype or typ.ndim != ndim:
                return None
        for key in ("count", "base", "world", "left_index", "right_index", "total"):
            typ = getattr(adj.symbols.get(names[key]), "type", None)
            if typ != (float32 if key == "total" else int32):
                return None

        var = {k: adj.symbols[v].emit() for k, v in names.items() if v in adj.symbols}
        # Every state is read, but an inactive member never reads address,
        # weight or either gathered value. No writes occur in this loop body.
        return f"""if ({var["count"]} == 4) {{
    int state[4], adr[4];
    float scale[4], jrow[4], jcol[4];
    #pragma unroll
    for (int m=0; m<4; ++m)
        state[m] = wp::load(wp::address({var["state"]}, {var["world"]}, {var["base"]}+m), {var["state"]}, 2);
    #pragma unroll
    for (int m=0; m<4; ++m) if (state[m] == @PREDICATE@) {{
        adr[m] = wp::load(wp::address({var["row_address"]}, {var["world"]}, {var["base"]}+m), {var["row_address"]}, 2);
        scale[m] = wp::load(wp::address({var["weight"]}, {var["world"]}, {var["base"]}+m), {var["weight"]}, 2);
    }}
    #pragma unroll
    for (int m=0; m<4; ++m) if (state[m] == @PREDICATE@)
        jrow[m] = wp::load(wp::address({var["data"]}, {var["world"]}, 0, adr[m]+{var["left_index"]}), {var["data"]}, 3);
    #pragma unroll
    for (int m=0; m<4; ++m) if (state[m] == @PREDICATE@)
        jcol[m] = wp::load(wp::address({var["data"]}, {var["world"]}, 0, adr[m]+{var["right_index"]}), {var["data"]}, 3);
    #pragma unroll
    for (int m=0; m<4; ++m) if (state[m] == @PREDICATE@) {{
        const float product = wp::mul(jrow[m], scale[m]);
        {var["total"]} = wp::add({var["total"]}, wp::mul(product, jcol[m]));
    }}
}}"""

    def hip_csr_burst_loop(adj, node):
        """Recognize an ordered sparse scatter over two typed, consecutive input streams."""
        opt = adj.builder_options
        if (
            adj.hip_scalar_calls is None or len(adj.loop_blocks) != 1 or len(node.body) != 4
            or opt.get("block_dim") != 256 or opt.get("mode") != "release" or opt.get("fast_math")
            or opt.get("verify_fp") or opt.get("verify_autograd_array_access") or options.get("verify_autograd_array_access")
            or opt.get("lineinfo") or not opt.get("fuse_fp", True) or opt.get("optimization_level") not in (None, 3)
            or adj.deterministic.enabled or not adj.builder or not adj.builder._is_kernel(adj)
            or adj.builder.lto_enable_backward(adj) or adj.used_by_backward_kernel or adj.force_adjoint_codegen
        ):
            return None
        names = {}
        if not _match_hip_gather_loop(_HIP_CSR_SCATTER_LOOP, node, names) or len(set(names.values())) != len(names):
            return None
        if (
            adj.resolve_path(["range"]) is not builtins.range or adj.resolve_path([names["wp"]]) is not warp
        ):
            return None
        # Branch folding must not discard any observable bindings from the scalar loop.
        inside = set(ast.walk(node))
        local = {names[k] for k in ("i", "index", "col")}
        if any(isinstance(n, ast.Name) and n.id in local and n not in inside for n in ast.walk(adj.tree)):
            return None
        var = {k: adj.symbols.get(v) for k, v in names.items()}
        for key, dtype, ndim in (("out", float32, 2), ("values", float32, 3), ("columns", int32, 3)):
            arg = var[key]
            if arg not in adj.args or not matches_array_class(arg.type, array) or arg.type.ndim != ndim or arg.type.dtype != dtype:
                return None
        for key in ("world", "count", "base", "force"):
            if getattr(var[key], "type", None) != (float32 if key == "force" else int32):
                return None
        return {k: v.emit() for k, v in var.items() if isinstance(v, Var)}

    def finalize_hip_csr_burst(adj):
        """Keep the original forward loop whenever an unclassified side effect can change an input."""
        if len(adj.hip_csr_candidates) != 1 or adj.called_user_functions or adj.uses_grad_call:
            return
        ops = {"builtin_tid2d", "address", "view", "load", "copy", "min", "add", "mul", "range", "iter_next", "atomic_add"}
        if not adj.hip_scalar_calls <= ops:
            return
        v, start, end = adj.hip_csr_candidates[0]
        body = adj.blocks[0].body_forward
        first, last = body.index(start), body.index(end)
        # This is the only global side effect in the kernel. Confirm the actual selected
        # native atomic as it may have been redirected by another compiler feature.
        atomic = [i for i, line in enumerate(body) if "atomic_" in line and not line.lstrip().startswith("//")]
        if len(atomic) != 1 or not first <= atomic[0] <= last or "wp::hip_atomic_add_predicted_row(" not in body[atomic[0]]:
            return
        h, j, c, w, n, off, f = (v[k] for k in ("out", "values", "columns", "world", "count", "base", "force"))
        gate = (
            "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_FUSE_ELEMENTWISE_OPS)"
            " && defined(NDEBUG) && defined(__OPTIMIZE__) && !defined(__FAST_MATH__) && !defined(WP_VERIFY_FP)"
        )
        # Every participating lane must take the same arm: the predicted atomic combines
        # equal-address peers. Splitting a wave could change its original addition order.
        burst = f"""if (__all(wp_csr_disjoint && {n} > 0 && {n} < 0x7fffffff - 4 &&
    {w} >= 0 && {w} < {h}.shape[0] && {w} < {j}.shape[0] && {w} < {c}.shape[0] &&
    {j}.shape[1] > 0 && {c}.shape[1] > 0 && {j}.strides[2] == 4 && {c}.strides[2] == 4 &&
    {off} >= 0 && {n} <= {j}.shape[2] && {off} <= {j}.shape[2] - {n} &&
    {n} <= {c}.shape[2] && {off} <= {c}.shape[2] - {n})) {{
    const auto row = wp::view({h}, {w});
    for (int i = 0; i < {n}; i += 4) {{
        int cols[4];
        float vals[4];
        const int rem = {n} - i;
        if (rem >= 4) {{
            __builtin_memcpy(cols, wp::address({c}, {w}, 0, {off} + i), sizeof(cols));
            __builtin_memcpy(vals, wp::address({j}, {w}, 0, {off} + i), sizeof(vals));
        }} else {{
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (k < rem) {{
                cols[k] = wp::load(wp::address({c}, {w}, 0, {off} + i + k), {c}, 3);
                vals[k] = wp::load(wp::address({j}, {w}, 0, {off} + i + k), {j}, 3);
            }}
        }}
        #pragma unroll
        for (int k = 0; k < 4; ++k) if (k < rem)
            wp::hip_atomic_add_predicted_row(row, cols[k], wp::mul(vals[k], {f}), {h}, {w}, _idx, dim, wp_predictions);
    }}
}} else"""
        body.insert(last + 1, "}")
        body[first:first] = [gate, burst, "#endif", "{"]
        body[0:0] = [gate, f"const bool wp_csr_disjoint = wp::hip_csr_disjoint({h}, {j}, {c});", "#endif"]

    def emit_For(adj, node):
        # try and unroll simple range() statements that use constant args
        unroll_range = adj.get_unroll_range(node)

        if isinstance(unroll_range, range):
            const_iter_sym = node.target.id
            # prevent constant conflicts in `materialize_redefinitions()`; an empty range never
            # binds its target, so recording it would hide mutations of a same-named constant
            if unroll_range:
                adj.record_constant_iter_symbol(const_iter_sym)

            body = node.body
            active_name = None
            if unroll_range and adj.contains_loop_control(body, ast.Continue):
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | adj.symbols.keys()
                active_name = f"_wp_continue_{adj.label_count}"
                while active_name in names:
                    adj.label_count += 1
                    active_name = f"_wp_continue_{adj.label_count}"
                adj.label_count += 1
                body, _ = adj.lower_unrolled_continues(body, active_name)

            try:
                # Unroll with a fresh continuation condition for each iteration.
                for i in unroll_range:
                    adj.symbols[const_iter_sym] = adj.add_constant(i)
                    if active_name is not None:
                        adj.symbols[active_name] = adj.add_constant(True)
                    for statement in body:
                        adj.eval(statement)
            finally:
                if active_name is not None:
                    adj.symbols.pop(active_name, None)

        # otherwise generate a dynamic loop
        else:
            # evaluate the Iterable -- only if not previously evaluated when trying to unroll
            if isinstance(unroll_range, _NonUnrolledConstantRange):
                iter = adj.add_var(int32)
            elif unroll_range is not None:
                # Range has already been evaluated when trying to unroll, do not re-evaluate
                iter = unroll_range
            else:
                iter = adj.eval(node.iter)

            if (
                adj.hip_scalar_calls is not None
                and not adj.loop_blocks
                and len(node.body) >= 6
                and adj.builder_options.get("block_dim") == 128
                and isinstance(node.target, ast.Name)
            ):
                from warp._src.hip_sparse_pair import begin_pair

                adj.hip_sparse_pair = begin_pair(adj, node, iter)
            elif adj.hip_sparse_pair and len(adj.loop_blocks) == 1:
                from warp._src.hip_sparse_pair import mark_pair

                mark_pair(adj, node)
            if (
                getattr(adj, "kernel_dim", None) == 3
                and not adj.loop_blocks
                and str(adj.builder_options.get("output_arch", "")).partition(":")[0] == "gfx1201"
                and isinstance(node.target, ast.Name)
            ):
                from warp._src.hip_cholesky_sideband import begin_inc_hessian_sb  # noqa: PLC0415

                adj.hip_chol_inc_fast = begin_inc_hessian_sb(adj, node, iter)
            elif adj.hip_chol_inc_fast and len(adj.loop_blocks) == 1:
                from warp._src.hip_cholesky_sideband import mark_inc_hessian_sb  # noqa: PLC0415

                mark_inc_hessian_sb(adj, node)
            adj._promote_mutated_iter_constants(node.body)
            constant_range = unroll_range if isinstance(unroll_range, _NonUnrolledConstantRange) else None
            phased = adj.hip_phased_gather_loop(node) if iter.type is warp._src.types.range_t else None
            if phased:
                parent_forward = adj.blocks[-1].body_forward
                insertion = len(parent_forward)
                previous_predicate = getattr(adj, "_hip_gather_predicate", None)
                predicate = [node.body[1].test, None]
                adj._hip_gather_predicate = predicate
            csr = adj.hip_csr_burst_loop(node) if iter.type is warp._src.types.range_t else None
            if csr:
                csr_parent = adj.blocks[-1].body_forward
                csr_start = len(csr_parent)
            loop_value = adj.begin_for(iter, constant_range)
            adj.symbols[node.target.id] = loop_value

            # for loops should be side-effect free, here we store a copy
            adj.loop_symbols.append(adj.symbols.copy())

            # eval body
            try:
                for s in node.body:
                    adj.eval(s)
            finally:
                if phased:
                    adj._hip_gather_predicate = previous_predicate

            adj.materialize_redefinitions(adj.loop_symbols[-1])
            previous_symbols = adj.loop_symbols.pop()

            unroll_count = (
                constant_range is None
                and iter.type is warp._src.types.range_t
                and isinstance(node.iter, ast.Call)
                and len(node.iter.args) in (1, 2)
                and adj.hip_range_unroll_count(node)
            )
            masked = adj.hip_masked_range_arrays(node, previous_symbols) if unroll_count == 2 else None
            adj.end_for(iter, constant_range, loop_value, unroll_count, masked)
            if csr:
                adj.hip_csr_candidates.append((csr, csr_parent[csr_start], csr_parent[-1]))
            if phased:
                # Only replace the forward block. The original replay and
                # reverse blocks and symbol bindings retain their normal IR.
                value = predicate[1]
                if value is not None and value.type == int32 and value.constant is not None:
                    if (
                        adj.hip_sparse_pair
                        and isinstance(node.target, ast.Name)
                        and node.target.id == adj.hip_sparse_pair["names"]["member"]
                    ):
                        adj.hip_sparse_pair["predicate"] = value.emit()
                        adj.hip_sparse_pair["predicate_val"] = int(value.constant)
                    parent_forward[insertion:insertion] = [
                        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_FUSE_ELEMENTWISE_OPS)"
                        " && defined(NDEBUG) && defined(__OPTIMIZE__) && !defined(WP_VERIFY_FP) && !defined(__FAST_MATH__)",
                        phased.replace("@PREDICATE@", value.emit()), "else", "#endif", "{",
                    ]
                    parent_forward.append("}")

    def emit_Break(adj, node):
        adj.materialize_redefinitions(adj.loop_symbols[-1])

        adj.add_forward(f"goto end_{adj.loop_blocks[-1].label};")

    def emit_Continue(adj, node):
        adj.materialize_redefinitions(adj.loop_symbols[-1])

        adj.add_forward(f"goto start_{adj.loop_blocks[-1].label};")

    def emit_Expr(adj, node):
        if isinstance(node.value, ast.Call):
            return adj.emit_Call(node.value, return_value_used=False)
        return adj.eval(node.value)

    def check_tid_in_func_error(adj, func):
        if adj.is_user_function and func is warp._src.context.builtin_functions["tid"]:
            lineno = adj.lineno + adj.fun_lineno
            line = adj.source_lines[adj.lineno]
            raise WarpCodegenError(
                "tid() may only be called from a Warp kernel, not a Warp function. "
                "Instead, obtain the indices from a @wp.kernel and pass them as "
                f"arguments to the function {adj.fun_name}, {adj.filename}:{lineno}:\n{line}\n"
            )

    def resolve_arg(adj, arg):
        # Always try to start with evaluating the argument since it can help
        # detecting some issues such as global variables being accessed.
        try:
            var = adj.eval(arg)
        except (WarpCodegenError, WarpCodegenKeyError) as e:
            error = e
        else:
            error = None

        # Check if we can resolve the argument as a static expression.
        # If not, return the variable resulting from evaluating the argument.
        expr, _ = adj.resolve_static_expression(arg)
        if expr is None:
            if error is not None:
                raise error

            return var

        if isinstance(expr, (type, Struct, Var, warp._src.context.Function)):
            return expr

        if isinstance(expr, (enum.IntEnum, enum.IntFlag)):
            return adj.add_constant(int(expr))

        return adj.add_constant(expr)

    def eval_const_slice_component(adj, node) -> int:
        """Evaluate a slice component, returning its constant value."""
        var = adj.eval(node)

        if not isinstance(var, Var) or var.constant is None:
            raise WarpCodegenValueError("Slice component must be a compile-time constant.")

        if not isinstance(var.constant, int):
            raise WarpCodegenTypeError("Slice component must be an integer.")

        return var.constant

    def eval_const_slice(adj, node, length) -> tuple[int, int, int]:
        """Evaluate a slice, returning its constant (start, stop, step) components.

        When ``length`` is known the bounds follow CPython ``slice.indices``
        semantics exactly (negative-index wrapping and per-step clamping), so
        downstream shape math matches NumPy for both positive and negative
        steps. Without a known ``length`` the raw components are returned with
        the usual open-ended defaults.
        """
        step = 1 if node.step is None else adj.eval_const_slice_component(node.step)
        if step == 0:
            raise WarpCodegenValueError("Slice step cannot be zero.")

        if length is None:
            if step < 0 and (node.lower is None or node.upper is None):
                # There is no integer that can stand in for an open bound of a
                # reverse slice without a known length, and callers treat the
                # returned bounds as integers.
                raise WarpCodegenValueError(
                    "Reverse slices require explicit start and stop bounds when the sequence length "
                    "is not known at compile time (e.g. slicing an array)."
                )
            start = adj.eval_const_slice_component(node.lower) if node.lower is not None else 0
            stop = adj.eval_const_slice_component(node.upper) if node.upper is not None else None
            return (start, stop, step)

        # CPython slice.indices() clamp bounds: [0, length] for a positive step,
        # [-1, length-1] for a negative step (so a reversed slice can reach index 0).
        lower, upper = (0, length) if step > 0 else (-1, length - 1)

        def resolve(component, default):
            if component is None:
                return default
            value = adj.eval_const_slice_component(component)
            if value < 0:
                return max(value + length, lower)
            return min(value, upper)

        start = resolve(node.lower, lower if step > 0 else upper)
        stop = resolve(node.upper, upper if step > 0 else lower)

        return (start, stop, step)

    def eval_raw_const_slice(adj, node) -> tuple[int, int, int]:
        """Evaluate a slice to constant components without wrapping against a length.

        Open bounds become ``SLICE_BEGIN``/``SLICE_END`` sentinels and provided
        bounds are returned as-is (possibly negative or out of range). Used for tile
        slicing so that subscript syntax and explicit ``wp.tile_view()`` slice
        offsets share a single normalization site (``_normalize_tile_slice``) in the
        ``tile_view`` builtin, keeping their semantics identical.
        """
        step = 1 if node.step is None else adj.eval_const_slice_component(node.step)
        if step == 0:
            raise WarpCodegenValueError("Slice step cannot be zero.")
        start = SLICE_BEGIN if node.lower is None else adj.eval_const_slice_component(node.lower)
        stop = SLICE_END if node.upper is None else adj.eval_const_slice_component(node.upper)
        return (start, stop, step)

    def unpack_starred(adj, node):
        """Unpack a starred expression into individual elements."""
        value = node.value

        if isinstance(value, ast.Subscript) and isinstance(value.slice, ast.Slice):
            target = adj.eval(value.value)
            target_type = strip_reference(target.type)

            if hasattr(target_type, "_wp_generic_type_hint_"):
                # Compound slicing.
                length = target_type._shape_[0]
                bounds = adj.eval_const_slice(value.slice, length)
            elif is_array(target_type):
                # Array slicing.
                if target_type.ndim != 1:
                    raise WarpCodegenValueError(
                        f"Starred expressions with slices are only supported for 1D arrays, got {target_type.ndim}D array."
                    )

                length = None
                bounds = adj.eval_const_slice(value.slice, length)

                # Arrays don't have a length known at compile-time so the slice bounds need to be fully defined:
                # - The upper bound needs to be provided.
                # - Only non-negative indices can be passed.

                if value.slice.upper is None:
                    raise WarpCodegenValueError(
                        "Starred expression on arrays requires explicit upper bound (e.g., *array[0:3], not *array[0:])."
                    )

                if bounds[0] < 0 or bounds[1] < 0:
                    raise WarpCodegenValueError("Starred expression slice bounds cannot be negative for arrays.")

                if bounds[2] < 0:
                    raise WarpCodegenValueError("Starred expression slice step cannot be negative for arrays.")
            else:
                raise WarpCodegenTypeError(
                    f"Starred expressions with slices are only supported for arrays, vectors, quaternions, and matrices. "
                    f"Got {type_repr(target_type)}."
                )
        else:
            target = adj.eval(value)
            target_type = strip_reference(target.type)

            if hasattr(target_type, "_wp_generic_type_hint_"):
                # Whole composite type.
                bounds = (0, target_type._shape_[0], 1)
            elif is_array(target_type):
                raise WarpCodegenTypeError(
                    "Starred expressions apply to arrays only if they are sliced with bounds known at compile-time."
                )
            else:
                raise WarpCodegenTypeError(
                    f"Starred expressions are only supported for arrays (with slice), vectors, quaternions, and matrices. "
                    f"Got {type_repr(target_type)}."
                )

        if is_array(target_type):
            builtin_name = "address"
            if adj.builder_options.get("verify_autograd_array_access", False):
                target.mark_read()
        else:
            builtin_name = "extract"

        elements = tuple(adj.add_builtin_call(builtin_name, (target, adj.add_constant(i))) for i in range(*bounds))
        if not elements:
            raise WarpCodegenError("Starred expression results in empty sequence.")

        return elements

    def emit_address_of(adj, node):
        """Handle wp.address_of(expr) -> wp.uint64 as a codegen special form."""
        if len(node.args) != 1 or node.keywords:
            raise WarpCodegenError("wp.address_of() takes exactly one positional argument")

        adj.hip_coordinate_accesses = None
        arg_node = node.args[0]
        var = adj.emit_addressable_reference(arg_node, purpose="wp.address_of()")

        ctype_uint64 = Var.type_to_ctype(warp.uint64)  # "wp::uint64"
        addr_expr = f"({ctype_uint64})({var.emit()})"

        result = adj.add_var(warp.uint64)
        adj.add_forward(f"{result.emit()} = {addr_expr};")
        return result

    def emit_native_type_constructor(adj, native_type, node):
        """Emit default or explicitly enabled aggregate construction."""
        adj.hip_coordinate_accesses = None
        info = native_type._wp_native_type_
        if not node.args and not node.keywords:
            output = adj.add_var(native_type)
            adj.add_forward(f"{output.emit()} = {info.native_name}();")
            return output

        if info.initializer != "aggregate":
            raise WarpCodegenError(
                f"Native type '{info.native_name}' only supports default construction; "
                "register it with initializer='aggregate' to expose field construction"
            )

        fields = dict(info.fields)
        values = {}
        if len(node.args) > len(fields):
            raise WarpCodegenError(
                f"Native type '{info.native_name}' expects {len(fields)} constructor arguments, got {len(node.args)}"
            )
        for name, arg_node in zip(fields, node.args, strict=False):
            values[name] = adj.resolve_arg(arg_node)
        for keyword in node.keywords:
            if keyword.arg is None:
                raise WarpCodegenError("Native type constructors do not support **kwargs")
            if keyword.arg not in fields:
                raise WarpCodegenError(f"Native type '{info.native_name}' has no exposed field '{keyword.arg}'")
            if keyword.arg in values:
                raise WarpCodegenError(f"Native type constructor got multiple values for field '{keyword.arg}'")
            values[keyword.arg] = adj.resolve_arg(keyword.value)
        missing = [name for name in fields if name not in values]
        if missing:
            raise WarpCodegenError(
                f"Native type '{info.native_name}' aggregate construction requires all exposed fields; "
                f"missing {', '.join(missing)}"
            )

        args = []
        for name, expected_type in fields.items():
            value = adj.load(values[name])
            actual_type = warp._src.types.type_to_warp(strip_reference(value.type))
            if not types_equal(actual_type, expected_type):
                raise WarpCodegenTypeError(
                    f"Native field '{name}' expects {type_repr(expected_type)}, got {type_repr(actual_type)}"
                )
            args.append(value.emit())

        output = adj.add_var(native_type)
        adj.add_forward(f"{output.emit()} = {info.native_name}{{{', '.join(args)}}};")
        return output

    def emit_Call(adj, node, return_value_used=True):
        # try and lookup function in globals by
        # resolving path (e.g.: module.submodule.attr)
        if hasattr(node.func, "warp_func"):
            func = node.func.warp_func
            path = []
        else:
            func, path = adj.resolve_static_expression(node.func)
        if func is None:
            func = adj.eval(node.func)

        if warp._src.types.is_native_type(func):
            return adj.emit_native_type_constructor(func, node)

        # wp.address_of() is a codegen-only special form; intercept it here
        # regardless of how it was resolved (via module path or direct ref).
        if func is warp.address_of:
            return adj.emit_address_of(node)

        if adj.is_static_expression(func):
            # try to evaluate wp.static() expressions
            obj, code = adj.evaluate_static_expression(node)
            if obj is not None:
                adj.deferred_static_expressions.append((code, obj))
                if isinstance(obj, warp._src.context.Function):
                    # special handling for wp.static() evaluating to a function
                    return obj
                else:
                    out = adj.add_constant(obj)
                    return out

        # Check if this is a warp.grad() call
        if adj.is_grad_expression(func):
            # warp.grad(some_func) should return a GradWrapper
            if len(node.args) != 1 or node.keywords:
                raise WarpCodegenError("grad() expects exactly one function argument")

            target_func = adj.resolve_arg(node.args[0])
            if not isinstance(target_func, warp._src.context.Function):
                raise WarpCodegenError(f"grad() expects a Warp function, got {type(target_func).__name__}")

            return warp._src.context.GradWrapper(target_func)

        # Check if we're calling a GradWrapper (result of warp.grad(func))
        if isinstance(func, warp._src.context.GradWrapper):
            # Evaluate arguments and generate gradient call
            args = tuple(adj.resolve_arg(x) for x in node.args)
            kwargs = {x.arg: adj.resolve_arg(x.value) for x in node.keywords}
            return adj.add_grad_call(func.func, args, kwargs)

        type_args = {}

        if len(path) > 0 and not isinstance(func, warp._src.context.Function):
            attr = path[-1]
            caller = func
            func = None

            # Handle module callers: check if attribute exists on the module
            if isinstance(caller, types.ModuleType):
                if hasattr(caller, attr):
                    # Attribute exists on the module - use it
                    func = getattr(caller, attr)
                    if not isinstance(func, warp._src.context.Function):
                        # It's not a Function, might be a type - let subsequent logic handle it
                        caller = func
                        func = None
                elif caller is warp and attr in warp._src.context.builtin_functions:
                    # Fallback: for the warp module, check builtin_functions
                    # (builtins like tid() are not actual attributes of the warp module)
                    func = warp._src.context.builtin_functions[attr]
                else:
                    # Attribute doesn't exist on this module
                    raise WarpCodegenAttributeError(
                        f"Could not find function {'.'.join(path)} as a built-in or user-defined function. "
                        "Note that user functions must be annotated with a @wp.func decorator to be called from a kernel."
                    )

            # try and lookup function name in builtins (e.g.: using `dot` directly without wp prefix)
            if func is None and attr in warp._src.context.builtin_functions:
                func = warp._src.context.builtin_functions[attr]

            # vector class type e.g.: wp.vec3f constructor
            if func is None and hasattr(caller, "_wp_generic_type_str_"):
                func = warp._src.context.builtin_functions.get(caller._wp_constructor_)

            # scalar class type e.g.: wp.int8 constructor
            if func is None and hasattr(caller, "__name__") and caller.__name__ in warp._src.context.builtin_functions:
                func = warp._src.context.builtin_functions.get(caller.__name__)

            # struct constructor
            if func is None and isinstance(caller, Struct):
                if adj.builder is not None:
                    adj.builder.build_struct_recursive(caller)
                if node.args or node.keywords:
                    func = caller.value_constructor
                else:
                    func = caller.default_constructor

            if func is None and warp._src.types.is_native_type(caller):
                return adj.emit_native_type_constructor(caller, node)

            # lambda function
            if func is None and getattr(caller, "__name__", None) == "<lambda>":
                raise NotImplementedError("Lambda expressions are not yet supported")

            if hasattr(caller, "_wp_type_args_"):
                type_args = caller._wp_type_args_

            if func is None:
                raise WarpCodegenError(
                    f"Could not find function {'.'.join(path)} as a built-in or user-defined function. Note that user functions must be annotated with a @wp.func decorator to be called from a kernel."
                )

        adj.check_tid_in_func_error(func)

        # get expected return count, e.g.: for multi-assignment
        min_outputs = None
        if hasattr(node, "expects"):
            min_outputs = node.expects

        if func is warp._src.context.builtin_functions["tid"]:
            adj.uses_tid = True
            if min_outputs is None or min_outputs <= 1:
                adj.uses_scalar_tid = True

        # Evaluate positional arguments.
        args = []
        arg_nodes = []
        for x in node.args:
            if isinstance(x, ast.Starred):
                # Handle starred expressions by unpacking them into multiple arguments.
                unpacked = adj.unpack_starred(x)
                args.extend(unpacked)
                arg_nodes.extend([None] * len(unpacked))
            else:
                args.append(adj.resolve_arg(x))
                arg_nodes.append(x)

        # Evaluate keyword arguments.
        kwargs = {x.arg: adj.resolve_arg(x.value) for x in node.keywords}
        kwarg_nodes = {x.arg: x.value for x in node.keywords}

        if adj.builder_options.get("verify_autograd_array_access", False):
            out, resolved_func, resolved_bound_args = adj.add_call(
                func,
                args,
                kwargs,
                type_args,
                min_outputs=min_outputs,
                return_value_used=return_value_used,
                arg_nodes=arg_nodes,
                kwarg_nodes=kwarg_nodes,
                return_resolved=True,
            )

            # update arg read/write states according to what happens to that arg in the called function
            if hasattr(resolved_func, "adj"):
                resolved_args_by_name = {arg.label: arg for arg in resolved_func.adj.args}
                for name, arg in resolved_bound_args.items():
                    if warp._src.types.is_warp_function_annotation(resolved_func.input_types.get(name)):
                        continue

                    resolved_arg = resolved_args_by_name.get(name)
                    if resolved_arg is None or not isinstance(arg, Var):
                        continue

                    if resolved_arg.is_write:
                        kernel_name = adj.fun_name
                        filename = adj.filename
                        lineno = adj.lineno + adj.fun_lineno
                        arg.mark_write(kernel_name=kernel_name, filename=filename, lineno=lineno)
                    if resolved_arg.is_read:
                        arg.mark_read()
        else:
            out = adj.add_call(
                func,
                args,
                kwargs,
                type_args,
                min_outputs=min_outputs,
                return_value_used=return_value_used,
                arg_nodes=arg_nodes,
                kwarg_nodes=kwarg_nodes,
            )

        return out

    @staticmethod
    def tile_index_kinds(indices):
        """Classify evaluated tile subscript ``indices`` for dispatch.

        Returns ``(has_slice, has_index_tile)`` so the read, assign, and
        augmented-assign paths route tile subscripts identically.
        """
        index_types = [strip_reference(x.type) for x in indices]
        has_slice = any(warp._src.types.is_slice(t) for t in index_types)
        has_index_tile = any(is_tile(t) for t in index_types)
        return has_slice, has_index_tile

    def resolve_tile_int_index(adj, idx, shape, dim):
        """Wrap and bounds-check an integer tile index.

        Integer indices into a tile collapse their dimension and contribute the
        view origin along that axis. NumPy-style negative indices are wrapped
        against the axis length for both compile-time-constant and runtime
        indices, and out-of-range constant indices are rejected at code-gen time.
        A runtime index is wrapped once (not by modulo), so a value of ``-length``
        maps to ``0`` while ``-length - 1`` stays negative and reaches the
        debug-only bounds check. Index tiles pass through unchanged. Non-integer
        scalar indices (e.g. floats) are rejected.
        """
        if not isinstance(idx, Var):
            return idx
        idx_type = strip_reference(idx.type)
        if is_tile(idx_type):
            # index tiles are resolved by tile_slice_indexed
            return idx
        if not warp._src.types.type_is_int(idx_type):
            # The native tile_coord() would silently truncate a float index to
            # int; reject it like NumPy does instead.
            raise WarpCodegenTypeError(f"Tile indices must be integers or slices, got {type_repr(idx_type)}.")
        if dim >= len(shape):
            # No known axis length for this dimension; pass through unchanged.
            return idx

        length = shape[dim]

        if idx.constant is None:
            # Runtime scalar index: wrap negatives against the axis length so a
            # runtime ``i == -1`` selects the last element just like the constant
            # ``t[-1]``. Typed constants keep the arithmetic in the index's own
            # integer type. This lowers to ``i < 0 ? i + length : i``.
            zero = adj.add_var(type=idx_type, constant=0)
            length_var = adj.add_var(type=idx_type, constant=length)
            is_negative = adj.add_comp(["<"], idx, [zero])
            wrapped_idx = adj.add_builtin_call("add", [idx, length_var])
            return adj.add_builtin_call("where", [is_negative, wrapped_idx, idx])

        value = idx.constant
        wrapped = value + length if value < 0 else value
        if wrapped < 0 or wrapped >= length:
            raise WarpCodegenValueError(f"Tile index {value} is out of bounds for axis {dim} with size {length}.")
        if wrapped == value:
            return idx
        return adj.add_constant(wrapped)

    def eval_indices(adj, target_type, indices):
        nodes = indices
        if type_is_composite(target_type):
            indices = []
            for dim, node in enumerate(nodes):
                if isinstance(node, ast.Slice):
                    # In the context of slicing a vec/mat type, indices are expected
                    # to be compile-time constants, hence we can infer the actual slice
                    # bounds also at compile-time.
                    length = target_type._shape_[dim]
                    bounds = adj.eval_const_slice(node, length)
                    slice = adj.add_builtin_call("slice", bounds)
                    indices.append(slice)
                else:
                    indices.append(adj.eval(node))

            return tuple(indices)
        elif is_tile(target_type):
            # Tile slicing follows the same compile-time-constant rule as composite
            # types: the resulting view shape must be known at code-gen time so the
            # native tile type can be instantiated. Non-slice indices (integers for
            # element/row access, or index tiles for advanced indexing) are evaluated
            # normally.
            indices = []
            for dim, node in enumerate(nodes):
                if isinstance(node, ast.Slice):
                    # Pass raw bounds through to tile_view, which normalizes them
                    # against the axis length (shared with explicit slice offsets).
                    bounds = adj.eval_raw_const_slice(node)
                    slice = adj.add_builtin_call("slice", bounds)
                    slice.type.start_omitted = node.lower is None
                    slice.type.stop_omitted = node.upper is None
                    indices.append(slice)
                else:
                    indices.append(adj.resolve_tile_int_index(adj.eval(node), target_type.shape, dim))

            return tuple(indices)
        else:
            return tuple(adj.eval(x) for x in nodes)

    def emit_indexing(adj, target, indices, *, as_target=False):
        target_type = strip_reference(target.type)
        indices = adj.eval_indices(target_type, indices)

        if is_array(target_type):
            # Intermediate subscripts may form views on the way to a slot.
            if as_target and not all(
                adj._is_integer_index_var(index) or is_slice(strip_reference(index.type)) for index in indices
            ):
                raise WarpCodegenTypeError("Array slot write indices must be integers or slices")
            if len(indices) == target_type.ndim and all(
                warp._src.types.type_is_int(strip_reference(x.type)) for x in indices
            ):
                indices = tuple(adj.load(x) for x in indices)
                if (
                    as_target
                    and warp._src.types.matches_array_class(target_type, warp._src.types.array)
                    and (type_is_composite(target_type.dtype) or isinstance(target_type.dtype, Struct))
                ):
                    origin = adj.reference_origin_for_var(target)
                    return adj.array_slot_reference(
                        _ArraySlot(target, indices, "", target_type.dtype),
                        origin.extend_array(indices) if origin is not None else None,
                    )
                # handles array loads (where each dimension has an index specified)
                array = adj.load(target)
                out = adj.add_builtin_call("address", [array, *indices])
                out.element_source = (array, len(indices))
                adj.deterministic.track_array_reference(out, target)
                if origin := adj.reference_origin_for_var(target):
                    out.ref_origin = origin.extend_array(indices)

                if adj.builder_options.get("verify_autograd_array_access", False):
                    target.mark_read()

            else:
                indices = tuple(adj.load(index) for index in indices)
                # handles array views (fewer indices than dimensions)
                out = adj.add_builtin_call("view", [target, *indices])
                adj.deterministic.track_view(out, target, indices)
                if origin := adj.reference_origin_for_var(target):
                    out.ref_origin = origin.extend_view(indices)

                if adj.builder_options.get("verify_autograd_array_access", False):
                    # store reference to target Var to propagate downstream read/write state back to root arg Var
                    out.parent = target

                    # view arg inherits target Var's read/write states
                    out.is_read = target.is_read
                    out.is_write = target.is_write

        elif is_tile(target_type):
            has_slice, has_index_tile = adj.tile_index_kinds(indices)

            if has_index_tile:
                # advanced indexing, e.g.: t[indices, :] gathers the elements selected
                # by an integer index tile along a single axis
                out = adj.add_builtin_call("tile_slice_indexed", [target, indices])
            elif has_slice:
                # slice syntax, e.g.: t[a:b, :] / t[::2, :] / t[5, :]. Integer indices
                # that co-occur with a slice collapse their dimension (NumPy semantics)
                # and are handled inside tile_view.
                out = adj.add_builtin_call("tile_view", [target, indices])
            elif len(indices) >= len(target_type.shape):  # equality for scalars, inequality for composite types
                # handles extracting a single element from a tile
                out = adj.add_builtin_call("tile_extract", [target, *indices])
            elif len(indices) < len(target_type.shape):
                # handles tile views (fewer integer indices than dimensions)
                out = adj.add_builtin_call("tile_view", [target, indices])
            else:
                raise RuntimeError(
                    f"Incorrect number of indices specified for a tile view/extract, got {len(indices)} indices for a {len(target_type.shape)} dimensional tile."
                )

        else:
            if as_target and (slot := adj.select_array_slot(target, indices=indices)) is not None:
                origin = adj.reference_origin_for_var(target)
                if origin is not None:
                    origin = origin.extend_index(indices if type_is_matrix(target_type) else indices[0])
                return adj.array_slot_reference(slot, origin)
            # handles non-array type indexing, e.g: vec3, mat33, etc
            out = adj.add_builtin_call("extract", [target, *indices])
            if origin := adj.reference_origin_for_var(target):
                index_types_are_int = all(warp._src.types.type_is_int(strip_reference(x.type)) for x in indices)
                if type_is_matrix(target_type) and len(indices) in (1, 2) and index_types_are_int:
                    out.ref_origin = origin.extend_index(indices)
                elif (
                    (
                        type_is_vector(target_type)
                        or type_is_quaternion(target_type)
                        or type_is_transformation(target_type)
                    )
                    and len(indices) == 1
                    and index_types_are_int
                ):
                    out.ref_origin = origin.extend_index(indices[0])

        return out

    # from a list of lists of indices, strip the first `count` indices
    @staticmethod
    def strip_indices(indices, count):
        dim = count
        while count > 0:
            ij = indices[0]
            indices = indices[1:]
            count -= len(ij)

        # report straddling like in `arr2d[0][1,2]` as a syntax error
        if count < 0:
            raise WarpCodegenError(
                f"Incorrect number of indices specified for array indexing, got {dim - count} indices for a {dim} dimensional array."
            )

        return indices

    def recurse_subscript(adj, node, indices, *, as_target=False):
        if isinstance(node, ast.Name):
            target = adj.eval(node)
            return target, indices

        if isinstance(node, ast.Subscript):
            if hasattr(node.value, "attr") and node.value.attr == "adjoint":
                return adj.eval(node), indices

            if isinstance(node.slice, ast.Tuple):
                ij = node.slice.elts
            else:
                ij = [node.slice]

            indices = [ij, *indices]  # prepend

            target, indices = adj.recurse_subscript(node.value, indices, as_target=as_target)

            target_type = strip_reference(target.type)
            if is_array(target_type):
                flat_indices = [i for ij in indices for i in ij]
                if len(flat_indices) > target_type.ndim:
                    target = adj.emit_indexing(target, flat_indices[: target_type.ndim], as_target=as_target)
                    indices = adj.strip_indices(indices, target_type.ndim)

            return target, indices

        target = adj.eval_store_target(node) if as_target else adj.eval(node)
        return target, indices

    def _tile_type_probe_copy_type(adj, arg_type):
        if is_tile(arg_type) or is_tile_stack(arg_type):
            return shallowcopy(arg_type)
        if is_reference(arg_type):
            copied_type = shallowcopy(arg_type)
            copied_type.value_type = adj._tile_type_probe_copy_type(arg_type.value_type)
            return copied_type
        if is_tuple(arg_type):
            return tuple_t(
                types=tuple(adj._tile_type_probe_copy_type(t) for t in arg_type.types),
                values=arg_type.values,
            )
        return arg_type

    def _tile_type_probe_copy_var(adj, var):
        probe_var = shallowcopy(var)
        probe_var.type = adj._tile_type_probe_copy_type(var.type)
        return probe_var

    def _tile_type_probe_value(adj, node):
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError):
            pass
        else:
            if isinstance(value, (tuple, list)):
                return tuple(Var(None, type=get_arg_type(x), constant=x) for x in value)
            return Var(None, type=get_arg_type(value), constant=value)

        if isinstance(node, ast.Name):
            if node.id in adj.symbols:
                symbol = adj.symbols[node.id]
                if isinstance(symbol, Var):
                    return adj._tile_type_probe_copy_var(symbol)
                return symbol

            expr, _ = adj.resolve_static_expression(node)
            if expr is None:
                return None
            if isinstance(expr, Var):
                return adj._tile_type_probe_copy_var(expr)
            if isinstance(expr, (type, Struct, warp._src.context.Function, str)):
                return expr
            if isinstance(expr, (enum.IntEnum, enum.IntFlag)):
                expr = int(expr)
            return Var(None, type=get_arg_type(expr), constant=expr)

        if isinstance(node, ast.Attribute):
            expr, _ = adj.resolve_static_expression(node)
            if expr is None:
                return None
            if isinstance(expr, Var):
                return adj._tile_type_probe_copy_var(expr)
            if isinstance(expr, (type, Struct, warp._src.context.Function, str)):
                return expr
            if isinstance(expr, (enum.IntEnum, enum.IntFlag)):
                expr = int(expr)
            return Var(None, type=get_arg_type(expr), constant=expr)

        if isinstance(node, ast.Tuple):
            values = tuple(adj._tile_type_probe_value(x) for x in node.elts)
            if any(x is None for x in values):
                return None
            return values

        if isinstance(node, ast.UnaryOp | ast.BinOp | ast.Call | ast.Subscript):
            node_type = adj._tile_type_probe(node)
            if node_type is not None:
                return Var(None, type=node_type)

        return None

    def _tile_resolve_call_for_type_probe(adj, node):
        if hasattr(node.func, "warp_func"):
            return node.func.warp_func, {}

        func, path = adj.resolve_static_expression(node.func, eval_types=False)
        if func is None:
            return None, {}

        type_args = {}

        if len(path) > 0 and not isinstance(func, warp._src.context.Function):
            attr = path[-1]
            caller = func
            func = None

            if isinstance(caller, types.ModuleType):
                if hasattr(caller, attr):
                    func = getattr(caller, attr)
                    if not isinstance(func, warp._src.context.Function):
                        caller = func
                        func = None
                elif caller is warp and attr in warp._src.context.builtin_functions:
                    func = warp._src.context.builtin_functions[attr]
                else:
                    return None, {}

            if func is None and attr in warp._src.context.builtin_functions:
                func = warp._src.context.builtin_functions[attr]

            if func is None and hasattr(caller, "_wp_generic_type_str_"):
                func = warp._src.context.builtin_functions.get(caller._wp_constructor_)

            if func is None and hasattr(caller, "__name__") and caller.__name__ in warp._src.context.builtin_functions:
                func = warp._src.context.builtin_functions.get(caller.__name__)

            if func is None and isinstance(caller, Struct):
                if node.args or node.keywords:
                    func = caller.value_constructor
                else:
                    func = caller.default_constructor

            if hasattr(caller, "_wp_type_args_"):
                type_args = caller._wp_type_args_

        if isinstance(func, warp._src.context.Function):
            return func, type_args

        return None, {}

    def _tile_call_type_probe(adj, node):
        func, type_args = adj._tile_resolve_call_for_type_probe(node)
        if func is None:
            return None

        args = tuple(adj._tile_type_probe_value(x) for x in node.args)
        if any(x is None for x in args):
            return None

        kwargs = {x.arg: adj._tile_type_probe_value(x.value) for x in node.keywords}
        if any(x is None for x in kwargs.values()):
            return None

        try:
            func, bound_args, _ = adj.resolve_call(func, args, kwargs, type_args)
        except Exception:
            return None

        if not func.is_builtin() and func.value_func is None:
            try:
                probe_adj = Adjoint(
                    func.func,
                    overload_annotations=func.input_types,
                    is_user_function=True,
                    skip_forward_codegen=func.adj.skip_forward_codegen,
                    skip_reverse_codegen=func.adj.skip_reverse_codegen,
                    custom_reverse_mode=func.adj.custom_reverse_mode,
                    custom_reverse_num_input_args=func.adj.custom_reverse_num_input_args,
                    transformers=func.adj.transformers,
                    source=func.adj.source,
                )
                probe_adj.used_by_backward_kernel = func.adj.used_by_backward_kernel
                probe_adj.force_adjoint_codegen = func.adj.force_adjoint_codegen
                probe_adj.build(None, adj.builder_options)
            except Exception:
                return None

            if probe_adj.return_var is None or len(probe_adj.return_var) == 0:
                return None
            if len(probe_adj.return_var) == 1:
                return_type = probe_adj.return_var[0].type
            else:
                return_type = [v.type for v in probe_adj.return_var]
        else:
            if func.value_func is None:
                return None

            bound_arg_types = {k: get_arg_type(v) for k, v in bound_args.items()}
            bound_arg_values = {k: get_arg_value(v) for k, v in bound_args.items()}

            try:
                return_type = func.value_func(
                    {k: strip_reference(v) for k, v in bound_arg_types.items()},
                    bound_arg_values,
                )
            except Exception:
                return None

        if get_origin(return_type) is tuple:
            types = get_args(return_type)
            return warp._src.types.tuple_t(types=types, values=(None,) * len(types))

        if isinstance(return_type, Sequence):
            return None

        return strip_reference(return_type)

    def _tile_operator_type_probe(adj, op_name, args):
        func = warp._src.context.builtin_functions[op_name]
        try:
            func, bound_args, _ = adj.resolve_call(func, args, {}, {})
        except Exception:
            return None

        bound_arg_types = {k: get_arg_type(v) for k, v in bound_args.items()}
        bound_arg_values = {k: get_arg_value(v) for k, v in bound_args.items()}

        try:
            return_type = func.value_func(
                {k: strip_reference(v) for k, v in bound_arg_types.items()},
                bound_arg_values,
            )
        except Exception:
            return None

        if isinstance(return_type, Sequence):
            return None

        return strip_reference(return_type)

    def _tile_subscript_type_probe(adj, node):
        target_type = adj._tile_type_probe(node.value)
        if target_type is None or not is_tile(target_type):
            return None

        target_shape = target_type.shape
        if not isinstance(target_shape, (tuple, list)):
            return None

        if isinstance(node.slice, ast.Tuple):
            index_nodes = node.slice.elts
        else:
            index_nodes = [node.slice]

        result_shape = []

        for dim, index_node in enumerate(index_nodes):
            if dim >= len(target_shape):
                return None
            if isinstance(index_node, ast.Slice):
                result_shape.append(1)
                continue

            index_type = adj._tile_type_probe(index_node)
            if index_type is not None and is_tile(index_type):
                index_shape = index_type.shape if isinstance(index_type.shape, (tuple, list)) else (1,)
                if len(index_shape) != 1:
                    return None
                result_shape.append(index_shape[0])

        result_shape.extend(target_shape[len(index_nodes) :])

        if result_shape:
            return tile(dtype=target_type.dtype, shape=tuple(result_shape), storage=target_type.storage)
        return target_type.dtype

    def _tile_type_probe(adj, node):
        if isinstance(node, ast.Slice):
            return slice_t

        if isinstance(node, ast.Call):
            return adj._tile_call_type_probe(node)

        if isinstance(node, ast.UnaryOp):
            arg = adj._tile_type_probe_value(node.operand)
            if arg is None:
                return None
            op_name = builtin_operators.get(type(node.op))
            if op_name is None:
                return None
            return adj._tile_operator_type_probe(op_name, (arg,))

        if isinstance(node, ast.BinOp):
            left = adj._tile_type_probe_value(node.left)
            right = adj._tile_type_probe_value(node.right)
            if left is None or right is None:
                return None
            op_name = builtin_operators.get(type(node.op))
            if op_name is None:
                return None
            return adj._tile_operator_type_probe(op_name, (left, right))

        if isinstance(node, ast.Subscript):
            return adj._tile_subscript_type_probe(node)

        value = adj._tile_type_probe_value(node)
        if isinstance(value, Var):
            return strip_reference(value.type)
        if value is not None:
            return get_arg_type(value)

        return None

    def _tile_group_produces_view(adj, group):
        """Whether a chained tile subscript group yields a tile the next bracket
        re-indexes -- a slice or a 1D integer index tile -- rather than collapsing
        the tile to a scalar/element.

        Side-effect-free: type probing uses already-bound symbols, static
        references, and function overload metadata only. It does not evaluate
        index nodes or emit code, so the accepted path still evaluates each
        index expression exactly once.
        """
        for n in group:
            if isinstance(n, ast.Slice):
                return True
            if isinstance(n, ast.Name) and n.id in adj.symbols:
                v = adj.symbols[n.id]
                if isinstance(v, Var) and is_tile(strip_reference(v.type)):
                    return True
            n_type = adj._tile_type_probe(n)
            if n_type is not None and is_tile(strip_reference(n_type)):
                return True
        return False

    def _tile_later_group_produces_view(adj, groups):
        """Whether any later chained tile subscript group is known to need a view.

        Used to decide when a partial integer-only prefix such as ``t[2]`` must
        be emitted before applying a later slice/gather, e.g. ``t[2][idx]``.
        Pure integer chains such as ``t[2][3]`` stay flattened.
        """
        return any(adj._tile_group_produces_view(group) for group in groups)

    # returns the object being indexed, and the list of indices
    def eval_subscript(adj, node, *, as_target=False):
        target, indices = adj.recurse_subscript(node, [], as_target=as_target)

        # Chained tile subscripts (a[X][Y]...) apply each bracket group to the
        # result of the previous one, innermost group first, for arbitrary depth.
        # A single flat index list cannot express e.g. a[::-1][::2] (two successive
        # views), so a group that produces a view/gather is materialized here.
        # Pure integer groups are left for the flat path so a[i][j] still lowers
        # to one tile_extract (and a[i][k] into a tile of vectors keeps working),
        # unless that integer group is a partial index whose resulting row/slice
        # is then re-indexed by a later slice/gather, e.g. t[2][idx].
        while len(indices) > 1 and is_tile(strip_reference(target.type)):
            target_type = strip_reference(target.type)
            group = indices[0]
            group_produces_view = adj._tile_group_produces_view(group)
            partial_integer_view_before_later_view = (
                not group_produces_view
                and len(group) < len(target_type.shape)
                and adj._tile_later_group_produces_view(indices[1:])
            )
            if not (group_produces_view or partial_integer_view_before_later_view):
                break
            target = adj.emit_indexing(target, group)
            indices = indices[1:]

        flat_indices = [i for ij in indices for i in ij]
        return target, flat_indices

    def emit_Subscript(adj, node):
        if hasattr(node.value, "attr") and node.value.attr == "adjoint":
            # handle adjoint of a variable, i.e. wp.adjoint[var]
            node.slice.is_adjoint = True
            return adj.make_adjoint_target_var(adj.eval(node.slice))

        target, indices = adj.eval_subscript(node)

        return adj.emit_indexing(target, indices)

    def eval_store_target(adj, node: ast.expr) -> Any:
        """Resolve a location without generating read adjoints for its address.

        Only the attribute/subscript spine is a target. Calls and index
        expressions are evaluated normally, including their side effects and
        gradients. The same traversal handles named arrays, views, struct
        descriptors, and call results; there is no speculative AST fast path.
        """
        if isinstance(node, ast.Attribute):
            return adj.emit_Attribute(node, aggregate=adj.eval_store_target(node.value), as_target=True)
        if isinstance(node, ast.Subscript) and not (hasattr(node.value, "attr") and node.value.attr == "adjoint"):
            target, indices = adj.eval_subscript(node, as_target=True)
            return adj.emit_indexing(target, indices, as_target=True)
        return adj.eval(node)

    def emit_Slice(adj, node):
        start = SLICE_BEGIN if node.lower is None else adj.eval(node.lower)
        stop = SLICE_END if node.upper is None else adj.eval(node.upper)
        step = 1 if node.step is None else adj.eval(node.step)
        if isinstance(step, Var) and step.constant == 0:
            raise WarpCodegenValueError("Slice step cannot be zero.")
        return adj.add_builtin_call("slice", (start, stop, step))

    def store_ref_param_value(adj, name, value, *, augmented=False):
        ref_var = adj.ref_params[name]
        value = adj.load(value)
        value_type = value.type if isinstance(value, Var) else None
        if value_type is not None and not types_equal(value_type, ref_var.type.value_type):
            if augmented:
                raise WarpCodegenTypeError(
                    f"Error, augmented assignment to ref parameter `{name}` ({ref_var.type.value_type}) "
                    f"produces different type ({value_type})"
                )
            raise WarpCodegenTypeError(
                f"Error, assigning to ref parameter '{name}' ({ref_var.type.value_type}) "
                f"with value of different type ({value_type})"
            )

        adj.add_forward(f"*{ref_var.emit()} = {value.emit()};")

    def _struct_array_field_paths(
        adj,
        struct_type: Any,
        prefix: tuple[str, ...] = (),
    ) -> Iterator[tuple[tuple[str, ...], Any]]:
        """Yield array-typed field paths inside ``struct_type``."""
        if not isinstance(struct_type, Struct):
            return

        for field_name, field_var in struct_type.vars.items():
            field_path = (*prefix, field_name)
            field_type = strip_reference(field_var.type)
            if is_array(field_type):
                yield field_path, field_type
            elif isinstance(field_type, Struct):
                yield from adj._struct_array_field_paths(field_type, field_path)

    def propagate_struct_array_alias_metadata(adj, destination_var: Any, source_var: Any) -> Any:
        """Carry array-field storage provenance through struct aliases."""
        if not isinstance(destination_var, Var) or not isinstance(source_var, Var):
            return destination_var

        destination_type = strip_reference(destination_var.type)
        source_type = strip_reference(source_var.type)
        if not isinstance(destination_type, Struct) or not isinstance(source_type, Struct):
            return destination_var

        inherited_targets = getattr(source_var, "array_field_deterministic_targets", {})
        base_root_label = getattr(source_var, "deterministic_ref_root_label", None)
        base_attr_path = tuple(getattr(source_var, "deterministic_ref_attr_path", ()))
        if base_root_label is None and any(source_var is arg for arg in adj.args):
            base_root_label = source_var.label

        deterministic_targets = {}
        for field_path, array_type in adj._struct_array_field_paths(destination_type):
            if field_path in inherited_targets:
                deterministic_targets[field_path] = inherited_targets[field_path]
            elif base_root_label is not None:
                deterministic_targets[field_path] = (base_root_label, (*base_attr_path, *field_path), array_type)

        if deterministic_targets:
            destination_var.array_field_deterministic_targets = deterministic_targets

        return destination_var

    @staticmethod
    def apply_struct_array_field_metadata(
        field_reference: Var,
        aggregate_var: Var,
        field_path: Sequence[str],
    ) -> Var:
        """Apply field-specific array provenance after a struct attribute read."""
        field_path = tuple(field_path)
        deterministic_targets = getattr(aggregate_var, "array_field_deterministic_targets", {})
        if field_path in deterministic_targets:
            root_label, attr_path, array_type = deterministic_targets[field_path]
            field_reference.deterministic_ref_root_label = root_label
            field_reference.deterministic_ref_attr_path = tuple(attr_path)
            field_reference.deterministic_ref_array_type = array_type

        nested_targets = {}
        for path, target in deterministic_targets.items():
            if len(path) > len(field_path) and path[: len(field_path)] == field_path:
                nested_targets[path[len(field_path) :]] = target
        if nested_targets:
            field_reference.array_field_deterministic_targets = nested_targets

        return field_reference

    def propagate_array_alias_metadata(adj, destination_var: Any, source_var: Any) -> Any:
        """Carry array storage provenance through descriptor aliases."""
        if not isinstance(destination_var, Var) or not isinstance(source_var, Var):
            return destination_var
        if not is_array(strip_reference(destination_var.type)):
            return destination_var

        destination_var.ref_origin = getattr(source_var, "ref_origin", None)
        for metadata_name in (
            "deterministic_ref_root_label",
            "deterministic_ref_attr_path",
            "deterministic_ref_array_type",
            "deterministic_view_alias_source",
            "deterministic_view_reduction_parent",
            "deterministic_view_indices",
            "deterministic_adjoint_target",
            "deterministic_adjoint_root_label",
        ):
            if hasattr(source_var, metadata_name):
                setattr(destination_var, metadata_name, getattr(source_var, metadata_name))

        if (
            not hasattr(destination_var, "deterministic_ref_root_label")
            and not hasattr(destination_var, "deterministic_view_reduction_parent")
            and not getattr(destination_var, "deterministic_adjoint_target", False)
            and any(source_var is arg for arg in adj.args)
        ):
            destination_var.deterministic_ref_root_label = source_var.label
            destination_var.deterministic_ref_attr_path = ()
            destination_var.deterministic_ref_array_type = strip_reference(source_var.type)

        return destination_var

    def make_adjoint_target_var(adj, source_var: Any) -> Var | None:
        """Return the storage expression represented by ``wp.adjoint[source_var]``."""
        if not isinstance(source_var, Var):
            return None

        source_type = strip_reference(source_var.type)
        if not is_array(source_type):
            return Var(f"adj_{source_var.label}", type=source_var.type, constant=None, prefix=False)

        alias_source = getattr(source_var, "deterministic_view_alias_source", None)
        if alias_source is not None:
            adjoint_source = adj.make_adjoint_target_var(alias_source)
            if adjoint_source is None:
                return None
            view_indices = tuple(adj.load(idx) for idx in getattr(source_var, "deterministic_view_indices", ()))
            adjoint_target = adj.add_builtin_call("view", (adjoint_source, *view_indices))
            adj.deterministic.track_view(adjoint_target, adjoint_source, view_indices)
            return adjoint_target

        origin = getattr(source_var, "ref_origin", None)
        if origin is not None:
            adjoint_target = Var(origin.emit_lvalue(adjoint=True), type=source_type, constant=None, prefix=False)
        else:
            adjoint_target = Var(f"adj_{source_var.label}", type=source_type, constant=None, prefix=False)

        root_label = getattr(source_var, "deterministic_ref_root_label", None)
        if root_label is not None:
            adjoint_target.deterministic_adjoint_target = True
            adjoint_target.deterministic_adjoint_root_label = root_label
            adjoint_target.deterministic_ref_attr_path = tuple(getattr(source_var, "deterministic_ref_attr_path", ()))
            adjoint_target.deterministic_ref_array_type = source_type
        elif origin is None or not any(step.kind == "view" for step in origin.steps):
            adj.deterministic.mark_adjoint_target(adjoint_target, source_var.label)

        return adjoint_target

    def emit_Assign(adj, node):
        if len(node.targets) != 1:
            raise WarpCodegenError("Assigning the same value to multiple variables is not supported")

        # Check if the rhs corresponds to an unsupported construct.
        # Tuples are supported in the context of assigning multiple variables
        # at once, but not for simple assignments like `x = (1, 2, 3)`.
        # Therefore, we need to catch this specific case here instead of
        # more generally in `adj.eval()`.
        if isinstance(node.value, ast.List):
            raise WarpCodegenError(
                "List constructs are not supported in kernels. Use vectors like `wp.vec3()` for small fixed-size collections, or `wp.zeros(shape=N, dtype=...)` for stack-allocated arrays."
            )

        lhs = node.targets[0]

        if isinstance(lhs, ast.Tuple) and isinstance(node.value, ast.Call):
            # record the expected number of outputs on the node
            # we do this so we can decide which function to
            # call based on the number of expected outputs
            node.value.expects = len(lhs.elts)

        # evaluate rhs
        if isinstance(lhs, ast.Tuple) and isinstance(node.value, ast.Tuple):
            rhs = [adj.eval(v) for v in node.value.elts]
        else:
            rhs = adj.eval(node.value)

        # handle the case where we are assigning multiple output variables
        if isinstance(lhs, ast.Tuple):
            subtype = getattr(rhs, "type", None)

            if isinstance(subtype, warp._src.types.tuple_t):
                if len(rhs.type.types) != len(lhs.elts):
                    raise WarpCodegenError(
                        f"Invalid number of values to unpack (expected {len(lhs.elts)}, got {len(rhs.type.types)})."
                    )
                rhs = tuple(adj.add_builtin_call("extract", (rhs, adj.add_constant(i))) for i in range(len(lhs.elts)))

            names = []
            for v in lhs.elts:
                if isinstance(v, ast.Name):
                    names.append(v.id)
                else:
                    raise WarpCodegenError(
                        "Multiple return functions can only assign to simple variables, e.g.: x, y = func()"
                    )

            if len(names) != len(rhs):
                raise WarpCodegenError(
                    f"Multiple return functions need to receive all their output values, incorrect number of values to unpack (expected {len(rhs)}, got {len(names)})"
                )

            if any(name in adj.ref_params for name in names):
                # Snapshot reference-valued RHS entries before binding or
                # storing any ref target so tuple assignment keeps its
                # simultaneous semantics, e.g. `old, x = x, 2.0`.
                out = tuple(
                    adj.load(value) if isinstance(value, Var) and is_reference(value.type) else value for value in rhs
                )
            else:
                out = rhs

            for name, rhs in zip(names, out, strict=True):
                # A tuple-unpack target that is a wp.ref[T] parameter mutates
                # the referenced storage in place, like a scalar `name = rhs`
                # assignment, rather than rebinding the symbol to a value of a
                # different type (the parameter's type is Reference(T), not T).
                if name in adj.ref_params:
                    adj.store_ref_param_value(name, rhs)
                    continue

                if name in adj.symbols:
                    if isinstance(adj.symbols[name], warp._src.context.GradWrapper):
                        raise WarpCodegenError(
                            f"Cannot reassign local '{name}' after binding it to wp.grad(...). Warp treats "
                            "wp.grad(...) results as static function handles; use a different local variable "
                            "for the new value."
                        )

                    # Sibling query-kind types may rebind over one another: a later
                    # branch merge decays the symbol to their shared erased parent.
                    if not types_equal(rhs.type, adj.symbols[name].type) and not type_erasure_join(
                        rhs.type, adj.symbols[name].type
                    ):
                        raise WarpCodegenTypeError(
                            f"Error, assigning to existing symbol {name} ({adj.symbols[name].type}) with different type ({rhs.type})"
                        )

                adj.symbols[name] = rhs

        # handles the case where we are assigning to an array index (e.g.: arr[i] = 2.0)
        elif isinstance(lhs, ast.Subscript):
            if hasattr(lhs.value, "attr") and lhs.value.attr == "adjoint":
                # handle adjoint of a variable, i.e. wp.adjoint[var]
                lhs.slice.is_adjoint = True
                src_var = adj.eval(lhs.slice)
                adjoint_target = adj.make_adjoint_target_var(src_var)
                if adjoint_target is None:
                    return
                adj.add_forward(f"{adjoint_target.emit()} = {rhs.emit()};")
                return

            # Materialize an rhs reference (e.g. ``src[j]`` -> ``address(src, j)``)
            # before evaluating the (possibly side-effecting) target index
            # expression. Python evaluates the rhs of a plain assignment before
            # the assignment target, so ``dst[mutate(src)] = src[0]`` must store
            # the original ``src[0]``. ``_store_subscript`` would otherwise route
            # the rhs reference through a builtin call that loads it only after
            # the target index has been emitted. Use ``copy`` (not ``load``):
            # ``load``'s adjoint is a nop, which would drop the read-side
            # gradient for ``dst[i] = src[j]``; ``copy`` keeps the adjoint chain
            # back to the source array intact.
            if is_reference(rhs.type):
                rhs = adj.add_builtin_call("copy", [rhs])

            target, indices = adj.eval_subscript(lhs, as_target=True)
            target_type = strip_reference(target.type)
            indices = adj.eval_indices(target_type, indices)
            if adj.store_array_slot(adj.select_array_slot(target, indices=indices), rhs):
                return
            adj._store_subscript(lhs, target, indices, rhs)

        elif isinstance(lhs, ast.Name):
            # symbol name
            name = lhs.id

            # If this name is a wp.ref[T] parameter, emit a direct mutation
            # of the referenced storage rather than creating a new SSA variable.
            if name in adj.ref_params:
                adj.store_ref_param_value(name, rhs)
                return

            # handle GradWrapper specially - just store it in symbols for later use
            # this allows patterns like: func_handle = warp.grad(square); func_handle(x)
            if isinstance(rhs, warp._src.context.GradWrapper):
                adj.symbols[name] = rhs
                return

            # handle Warp functions specially - bind the name directly to the function
            # so later calls through the local resolve to it. This covers `f = my_func`,
            # `f = mod.func`, and `f = wp.static(...)` returning a function. Without this the
            # function would be routed through Var-shaped logic and miscompiled.
            if isinstance(rhs, warp._src.context.Function):
                if name in adj.symbols and isinstance(adj.symbols[name], warp._src.context.Function):
                    if adj.symbols[name] is not rhs:
                        raise WarpCodegenError(
                            f"Error, rebinding function-valued local '{name}' to a different function is not "
                            "supported. Warp does not have function pointers, so a local bound to a function "
                            "must refer to the same function throughout the kernel."
                        )
                adj.symbols[name] = rhs
                return

            # check type matches if symbol already defined
            if name in adj.symbols:
                # a local previously bound to a function cannot be reassigned to a value. Warp does
                # not have function pointers, so a mixed function/value local has no codegen-able
                # meaning. Guard here before the generic type check below, which would otherwise read
                # `adj.symbols[name].type` and fail with an opaque AttributeError on the Function.
                if isinstance(adj.symbols[name], warp._src.context.Function):
                    raise WarpCodegenError(
                        f"Error, rebinding function-valued local '{name}' to a non-function value is not "
                        "supported. Warp does not have function pointers, so a local bound to a function "
                        "must refer to a function throughout the kernel."
                    )

                if isinstance(adj.symbols[name], warp._src.context.GradWrapper):
                    raise WarpCodegenError(
                        f"Cannot reassign local '{name}' after binding it to wp.grad(...). Warp treats "
                        "wp.grad(...) results as static function handles; use a different local variable "
                        "for the new value."
                    )

                # Sibling query-kind types may rebind over one another: a later
                # branch merge decays the symbol to their shared erased parent.
                if not types_equal(strip_reference(rhs.type), adj.symbols[name].type) and not type_erasure_join(
                    strip_reference(rhs.type), adj.symbols[name].type
                ):
                    raise WarpCodegenTypeError(
                        f"Error, assigning to existing symbol {name} ({adj.symbols[name].type}) with different type ({rhs.type})"
                    )

            if isinstance(node.value, ast.Tuple):
                out = rhs
            elif isinstance(rhs, Sequence):
                out = adj.add_builtin_call("tuple", rhs)
            elif isinstance(node.value, ast.Name) or is_reference(rhs.type):
                out = adj.add_builtin_call("copy", [rhs])
            else:
                out = rhs

            if isinstance(out, Var) and is_array(out.type):
                adj.propagate_array_alias_metadata(out, rhs)
            elif isinstance(out, Var) and isinstance(strip_reference(out.type), Struct):
                adj.propagate_struct_array_alias_metadata(out, rhs)

            # update symbol map (assumes lhs is a Name node)
            adj.symbols[name] = out

        elif isinstance(lhs, ast.Attribute):
            if isinstance(rhs, Var) and is_reference(rhs.type):
                rhs = adj.add_builtin_call("copy", [rhs])
            aggregate = adj.resolve_attribute_store_aggregate(lhs.value)
            if adj.store_array_slot(adj.select_array_slot(aggregate, attr=lhs.attr), rhs):
                return
            adj._store_attribute(lhs, aggregate, rhs)

        else:
            raise WarpCodegenError("Error, unsupported assignment statement.")

    @staticmethod
    def _is_integer_index_var(index: Any) -> bool:
        """Return whether ``index`` is an integer-typed code-generation variable."""
        return hasattr(index, "type") and warp._src.types.type_is_int(strip_reference(index.type))

    @staticmethod
    def _atomic_slot_augassign_op_name(op: ast.operator) -> str | None:
        """Return the builtin atomic name for ``op``, if supported."""
        if isinstance(op, ast.Add):
            return "add"
        if isinstance(op, ast.Sub):
            return "sub"
        if isinstance(op, ast.BitAnd):
            return "and"
        if isinstance(op, ast.BitOr):
            return "or"
        if isinstance(op, ast.BitXor):
            return "xor"
        return None

    def _is_supported_atomic_slot_type(adj, slot_type: Any, op: ast.operator | str) -> bool:
        """Return whether ``slot_type`` supports the requested atomic update."""
        scalar_type = getattr(slot_type, "_wp_scalar_type_", slot_type)
        if isinstance(op, str):
            op_name = op
        else:
            op_name = adj._atomic_slot_augassign_op_name(op)

        if op_name in ("add", "sub"):
            supported_atomic_types = (int32, uint32, int64, uint64, float16, bfloat16, float32, float64)
        elif op_name in ("and", "or", "xor"):
            supported_atomic_types = (int32, uint32, int64, uint64)
        else:
            return False
        return any(types_equal_generic(scalar_type, t) for t in supported_atomic_types)

    def _composite_subscript_slot_access(
        adj,
        target_type: Any,
        indices: Sequence[Var],
    ) -> tuple[str, Any] | None:
        """Return the native accessor and type for a composite subscript slot."""
        if type_is_matrix(target_type):
            if len(indices) == 1:
                indices = tuple(adj.load(idx) for idx in indices)
                if not adj._is_integer_index_var(indices[0]):
                    return None
                return f".row_ref({indices[0].emit()})", getattr(target_type, "_wp_row_type_", None)
            if len(indices) == 2:
                indices = tuple(adj.load(idx) for idx in indices)
                if not all(adj._is_integer_index_var(idx) for idx in indices):
                    return None
                return (
                    f".element_ref({indices[0].emit()}, {indices[1].emit()})",
                    getattr(target_type, "_wp_scalar_type_", None),
                )
        elif type_is_vector(target_type) or type_is_quaternion(target_type) or type_is_transformation(target_type):
            if len(indices) != 1:
                return None
            indices = tuple(adj.load(idx) for idx in indices)
            if not adj._is_integer_index_var(indices[0]):
                return None
            # Route through component_ref() so negative indices are normalized;
            # raw operator[] would index before storage.
            return f".component_ref({indices[0].emit()})", getattr(target_type, "_wp_scalar_type_", None)

        return None

    def _composite_attribute_slot_access(adj, attr: str, aggregate_type: Any) -> tuple[str, Any] | None:
        """Return the native accessor and type for a composite attribute slot."""
        if type_is_vector(aggregate_type) or type_is_quaternion(aggregate_type):
            index = adj.vector_component_index(attr, aggregate_type)
            return f".component_ref({index.emit()})", getattr(aggregate_type, "_wp_scalar_type_", None)
        if type_is_transformation(aggregate_type):
            component = adj.transform_component(attr)
            scalar_t = getattr(aggregate_type, "_wp_scalar_type_", None)
            if scalar_t is None:
                return None
            slot_type = vector(length=3, dtype=scalar_t) if component == "p" else quaternion(dtype=scalar_t)
            return f".{component}", slot_type
        if isinstance(aggregate_type, Struct):
            if attr not in aggregate_type.vars:
                return None
            attr_var = aggregate_type.vars[attr]
            if is_array(attr_var.type):
                return None
            return f".{attr_var.label}", attr_var.type

        return None

    def array_slot_reference(adj, slot: _ArraySlot, origin: _LValueOrigin | None) -> Var:
        """Materialize an address, not a read, while resolving a store target."""
        slot_reference = adj.add_var(Reference(slot.type))
        slot_reference.array_slot = slot
        slot_reference.ref_origin = origin
        array_expression = adj._array_slot_root_expr(slot.root)
        index_expressions = ", ".join(index.emit() for index in slot.indices)
        adj.add_forward(
            f"{slot_reference.emit()} = &(wp::index({array_expression}, {index_expressions}){slot.access});"
        )
        return slot_reference

    def select_array_slot(
        adj,
        evaluated_target: Any,
        *,
        indices: Sequence[Var] | None = None,
        attr: str | None = None,
    ) -> _ArraySlot | None:
        """Project an evaluated array location onto one field or component."""
        if not isinstance(evaluated_target, Var) or evaluated_target.array_slot is None:
            return None
        source_slot = evaluated_target.array_slot
        if strip_reference(source_slot.root.type).dtype in warp._src.types.non_atomic_types:
            return None
        if attr is None:
            selected_access = adj._composite_subscript_slot_access(source_slot.type, indices)
        else:
            selected_access = adj._composite_attribute_slot_access(attr, source_slot.type)
        if selected_access is None:
            return None
        access_suffix, slot_type = selected_access
        return _ArraySlot(source_slot.root, source_slot.indices, source_slot.access + access_suffix, slot_type)

    def store_array_slot(adj, slot: _ArraySlot | None, rhs: Var) -> bool:
        """Store ``rhs`` in ``slot`` and report whether the slot was resolved."""
        if slot is None:
            return False
        return adj.emit_array_slot(slot, rhs)

    def atomic_array_slot(
        adj,
        slot: _ArraySlot | None,
        eval_rhs: Callable[[], Var],
        op: ast.operator,
    ) -> bool:
        """Lower a supported atomic slot update and report whether it was emitted."""
        if slot is None or not adj._is_supported_atomic_slot_type(slot.type, op):
            return False
        return adj.emit_array_slot(slot, eval_rhs(), adj._atomic_slot_augassign_op_name(op))

    @staticmethod
    def _array_slot_root_expr(root_var: Var) -> str:
        """Return a C++ array descriptor expression for a slot root."""
        if is_reference(root_var.type):
            return f"*({root_var.emit()})"
        return root_var.emit()

    def emit_array_slot(
        adj,
        slot: _ArraySlot,
        rhs: Var,
        operation: str | None = None,
    ) -> bool:
        """Emit one store or atomic update from the resolved location.

        Both operations mutate only the selected slot and never replay.
        An overwrite consumes and clears that slot's gradient; an atomic
        update accumulates without clearing it.

        Args:
            slot: Evaluated array element and composite-slot selection.
            rhs: Value assigned to or accumulated into the slot.
            operation: Native atomic operation, or ``None`` for assignment.

        Returns:
            ``True`` after emitting the slot update.
        """
        if is_reference(rhs.type):
            rhs = adj.add_builtin_call("copy", [rhs])
        if not types_equal(strip_reference(rhs.type), slot.type):
            raise WarpCodegenTypeError(
                f"Composite slot assignment expects value of type {type_repr(slot.type)}, "
                f"got {type_repr(strip_reference(rhs.type))}"
            )

        adj.hip_coordinate_accesses = None
        array_root = slot.root
        array_expression = adj._array_slot_root_expr(array_root)
        index_expressions = ", ".join(index.emit() for index in slot.indices)
        slot_accessor = f"[&](auto& _e) -> auto& {{ return _e{slot.access}; }}"
        if operation is None:
            slot_lvalue = f"wp::index({array_expression}, {index_expressions}){slot.access}"
            forward_statement = adj.deterministic.wrap_slot_store(slot_lvalue, rhs.emit())
            adj.deterministic.mark_store_target(array_root)
            reverse_operation = "store"
        else:
            forward_statement = (
                f"wp::array_atomic_{operation}_slot("
                f"{array_expression}, {rhs.emit()}, {slot_accessor}, {index_expressions});"
            )
            if adj.deterministic.enabled:
                if adj.deterministic.emit_adjoint_slot_scatter(
                    array_root, slot.indices, slot.access, rhs, operation, forward_statement
                ):
                    return True
                scalar_type = getattr(slot.type, "_wp_scalar_type_", slot.type)
                if operation in ("add", "sub") and type_is_float(scalar_type):
                    raise WarpDeterminismError(
                        "Deterministic mode cannot compile this kernel. Cause: floating-point composite slot "
                        "augmented assignment atomics are not supported. Fix: accumulate whole composite values "
                        "with atomic_add(), use separate scalar arrays, or disable deterministic mode for this kernel."
                    )
                forward_statement = adj.deterministic.wrap_side_effect_call(forward_statement)
            reverse_operation = f"atomic_{operation}"

        adj.add_forward(forward_statement, replay=f"// {forward_statement}")
        adj.add_reverse(
            f"wp::adj_array_{reverse_operation}_slot({array_expression}, {adj.array_slot_adjoint(array_root)}, "
            f"{rhs.emit_adj()}, {slot_accessor}, {index_expressions});"
        )
        adj._mark_array_write(array_root)
        return True

    def _mark_array_write(adj, target):
        """Record an array write for the autograd access verifier.

        No-op unless ``builder_options['verify_autograd_array_access']`` is set.
        ``target`` must be the array ``Var`` being written.
        """
        if not adj.builder_options.get("verify_autograd_array_access", False):
            return
        target.mark_write(
            kernel_name=adj.fun_name,
            filename=adj.filename,
            lineno=adj.lineno + adj.fun_lineno,
        )

    def _store_subscript(adj, lhs, target, indices, rhs):
        """Store ``rhs`` into a subscript target using pre-evaluated ``target`` and ``indices``.

        Shared by ``emit_Assign`` and ``emit_AugAssign`` to avoid duplicating
        the store-dispatch logic for array, tile, and vector/matrix subscripts.
        """
        target_type = strip_reference(target.type)

        if is_array(target_type):
            # Deterministic two-pass mode must suppress normal array writes in
            # phase 0 so the counting pass does not introduce side effects.
            if adj.deterministic.needs_store_guard():
                adj.deterministic.add_array_store(target, indices, rhs)
            else:
                adj.add_builtin_call("array_store", [target, *indices, rhs])
                adj.deterministic.mark_store_target(target)

            adj._mark_array_write(target)

        elif is_tile(target_type):
            has_slice, has_index_tile = adj.tile_index_kinds(indices)

            if has_index_tile:
                # advanced-index assignment (t[indices, :] = src) is not supported: a
                # scatter with duplicate indices is ambiguous. Users should build the
                # result explicitly instead.
                raise WarpCodegenError(
                    "Advanced-index assignment on tiles (e.g. `t[indices, :] = src`) is not supported. "
                    "Use slice assignment (`t[a:b, :] = src`) or construct the tile explicitly."
                )
            elif has_slice or len(indices) < len(target_type.shape):
                # view assignment, e.g.: t[a:b, :] = src (slice) or t[0] = row
                # (partial integer indexing, fewer indices than the tile rank).
                # Both build a view over the destination sub-range (handling
                # offsets, strides, and dimension collapse) and assign the source
                # into it in place. A full-rank integer index (t[i, j] = x) instead
                # falls through to scalar element assignment below.
                rhs_type = strip_reference(rhs.type)
                if not is_tile(rhs_type):
                    # A non-tile rhs (scalar, vector, matrix, ...) would fall through
                    # to tile_assign with no matching overload; broadcasting into a
                    # view is not supported.
                    raise WarpCodegenError(
                        f"Tile view assignment requires a tile of matching shape on the right-hand side "
                        f"(e.g. `t[a:b, :] = src` or `t[0] = row`), but got a value of type {type_repr(rhs_type)}."
                    )
                view = adj.add_builtin_call("tile_view", [target, indices])
                view_type = strip_reference(view.type)
                if tuple(view_type.shape) != tuple(rhs_type.shape):
                    # NumPy requires the assigned value to match the destination
                    # view exactly; a mismatched source would otherwise write
                    # outside the view (silent corruption or out-of-bounds).
                    raise WarpCodegenError(
                        f"Tile view assignment shape mismatch: destination view has shape "
                        f"{tuple(view_type.shape)} but source has shape {tuple(rhs_type.shape)}."
                    )
                adj.add_builtin_call("tile_assign", [view, rhs])
            else:
                adj.add_builtin_call("assign", [target, *indices, rhs])

        elif (
            type_is_vector(target_type)
            or type_is_quaternion(target_type)
            or type_is_matrix(target_type)
            or type_is_transformation(target_type)
        ):
            # recursively unwind AST, stopping at penultimate node
            root = lhs
            while hasattr(root.value, "value"):
                root = root.value
            # lhs is updating a variable adjoint (i.e. wp.adjoint[var])
            if hasattr(root, "attr") and root.attr == "adjoint":
                attr = adj.add_builtin_call("index", [target, *indices])
                adj.add_builtin_call("store", [attr, rhs])
                return

            # TODO: array vec component case
            if is_reference(target.type):
                attr = adj.add_builtin_call("indexref", [target, *indices])
                adj.add_builtin_call("store", [attr, rhs])

                if not adj.custom_reverse_mode:
                    lineno = adj.lineno + adj.fun_lineno
                    line = adj.source_lines[adj.lineno]
                    node_source = adj.get_node_source(lhs.value)
                    log_debug(
                        f"Warning: mutating {node_source} in function {adj.fun_name} at {adj.filename}:{lineno}: this is a non-differentiable operation.\n{line}"
                    )
            else:
                if adj.builder_options.get("enable_vector_component_overwrites", False):
                    out = adj.add_builtin_call("assign_copy", [target, *indices, rhs])

                    # re-point target symbol to out var
                    for symbol_name in adj.symbols:
                        if adj.symbols[symbol_name] == target:
                            adj.symbols[symbol_name] = out
                            break
                else:
                    adj.add_builtin_call("assign_inplace", [target, *indices, rhs])

        elif isinstance(target_type, Struct) and not is_reference(target.type) and isinstance(lhs.value, ast.Name):
            # A local struct value supports subscript assignment only through an
            # ``assign_copy`` overload registered for it, such as a forward-mode
            # jet. The copy is rebound to the assigned name only: after ``b = a``
            # both names share one variable, and ``b[i] = x`` must leave ``a`` alone.
            try:
                out = adj.add_builtin_call("assign_copy", [target, *indices, rhs])
            except WarpCodegenError as e:
                raise WarpCodegenError(
                    f"Can only subscript assign array, vector, quaternion, transformation, and matrix types, "
                    f"or structs with a matching 'assign_copy' overload, got {type_repr(target_type)}: {e}"
                ) from e
            adj.symbols[lhs.value.id] = out

        else:
            raise WarpCodegenError(
                f"Can only subscript assign array, vector, quaternion, transformation, and matrix types, got {target_type}"
            )

    def resolve_attribute_store_aggregate(adj, node):
        """Resolve the aggregate that an attribute store/augmented-store writes into.

        For a nested struct chain rooted at a local variable (e.g. ``out.inner`` in
        ``out.inner.x = ...``), return a flat dotted member ``Var`` (``Var("0.inner",
        Inner)``) instead of evaluating it to a ``Reference``. Routing struct-field
        stores through a value-typed member Var lets them reuse the value-type
        assignment branch in :meth:`_store_attribute`, which emits correct root-to-leaf
        adjoints. Evaluating to a reference instead only flushes leaf-to-root, which is
        correct for reads but silently drops the write gradient (the parent's adjoint is
        never read back into the stored value).

        Falls back to :meth:`eval` for anything that is not a pure local-struct chain
        (array-rooted writes, vector/transform components, function-argument
        references), preserving the existing reference-based paths.
        """
        member = adj._resolve_struct_member_lvalue(node)
        if member is not None and isinstance(member.type, Struct):
            return member
        return adj.eval_store_target(node)

    def _resolve_struct_member_lvalue(adj, node):
        """Resolve a struct attribute chain rooted at a local variable to a flat dotted
        ``Var``, or return ``None`` if ``node`` is not such a chain.

        Each level must be a non-reference struct field so the result can be written as
        a direct ``a.b.c`` member access. Used by :meth:`resolve_attribute_store_aggregate`.
        """
        if not isinstance(node, ast.Attribute):
            return None

        if isinstance(node.value, ast.Name):
            base = adj.eval(node.value)
        else:
            base = adj._resolve_struct_member_lvalue(node.value)

        if not isinstance(base, Var) or is_reference(base.type) or not isinstance(base.type, Struct):
            return None
        if node.attr not in base.type.vars:
            return None

        attr_type = base.type.vars[node.attr].type
        return Var(f"{base.label}.{node.attr}", attr_type, prefix=base.prefix)

    def _store_attribute(adj, lhs, aggregate, rhs):
        """Store ``rhs`` into an attribute target using pre-evaluated ``aggregate``.

        Shared by ``emit_Assign`` and ``emit_AugAssign`` to avoid duplicating
        the store-dispatch logic for vector/quaternion/transform/struct attributes.
        """
        aggregate_type = strip_reference(aggregate.type)

        # assigning to a vector or quaternion component
        if type_is_vector(aggregate_type) or type_is_quaternion(aggregate_type):
            index = adj.vector_component_index(lhs.attr, aggregate_type)

            if is_reference(aggregate.type):
                attr = adj.add_builtin_call("indexref", [aggregate, index])
                adj.add_builtin_call("store", [attr, rhs])
            else:
                if adj.builder_options.get("enable_vector_component_overwrites", False):
                    out = adj.add_builtin_call("assign_copy", [aggregate, index, rhs])

                    # re-point target symbol to out var
                    for id in adj.symbols:
                        if adj.symbols[id] == aggregate:
                            adj.symbols[id] = out
                            break
                else:
                    adj.add_builtin_call("assign_inplace", [aggregate, index, rhs])

        elif type_is_transformation(aggregate_type):
            component = adj.transform_component(lhs.attr)

            # TODO: x[i,j].p = rhs case
            if is_reference(aggregate.type):
                raise WarpCodegenError(f"Error, assigning transform attribute {component} to an array element")

            if component == "p":
                return adj.add_builtin_call("transform_set_translation", [aggregate, rhs])
            else:
                return adj.add_builtin_call("transform_set_rotation", [aggregate, rhs])

        elif isinstance(aggregate_type, Struct) and not is_reference(aggregate.type):
            attr_var = aggregate_type.vars[lhs.attr]

            if is_reference(rhs.type):
                rhs = adj.add_builtin_call("copy", [rhs])

            if not types_equal(strip_reference(rhs.type), attr_var.type):
                raise WarpCodegenTypeError(
                    f"Error, assigning to struct field `{lhs.attr}` ({attr_var.type}) with different type ({rhs.type})"
                )

            adj.add_forward(f"{aggregate.emit()}.{attr_var.label} = {rhs.emit()};")

            adj.add_reverse(f"{aggregate.emit_adj()}.{attr_var.label} = {{}};")
            if adj.is_differentiable_value_type(attr_var.type):
                adj.add_reverse(f"{rhs.emit_adj()} += {aggregate.emit_adj()}.{attr_var.label};")

        else:
            attr = adj.emit_Attribute(lhs, aggregate=aggregate)
            if is_reference(attr.type):
                adj.add_builtin_call("store", [attr, rhs])
            else:
                adj.add_builtin_call("assign", [attr, rhs])

            if not adj.custom_reverse_mode:
                lineno = adj.lineno + adj.fun_lineno
                line = adj.source_lines[adj.lineno]
                msg = f'Warning: detected mutated struct {attr.label} during function "{adj.fun_name}" at {adj.filename}:{lineno}: this is a non-differentiable operation.\n{line}'
                log_debug(msg)

    def emit_Return(adj, node):
        if node.value is None:
            var = None
        elif isinstance(node.value, ast.Tuple):
            var = tuple(adj.eval(arg) for arg in node.value.elts)
        else:
            var = adj.eval(node.value)
            if not isinstance(var, list) and not isinstance(var, tuple):
                var = (var,)

        if adj.return_var is not None:
            old_ctypes = tuple(v.ctype(value_type=True) for v in adj.return_var)
            new_ctypes = tuple(v.ctype(value_type=True) for v in var)
            if old_ctypes != new_ctypes:
                raise WarpCodegenTypeError(
                    f"Error, function returned different types, previous: [{', '.join(old_ctypes)}], new [{', '.join(new_ctypes)}]"
                )

        prev_return_var = adj.return_var
        if var is not None:
            adj.return_var = ()
            for i, ret in enumerate(var):
                if is_reference(ret.type):
                    ret_var = adj.add_builtin_call("copy", [ret])
                else:
                    ret_var = ret
                # Return paths may carry sibling query-kind types over the same C++
                # type (e.g. a ray query on one path, an AABB query on another).
                # Widen the recorded return type to their erased parent so callers
                # dispatch on the stored kind instead of assuming one path's kind.
                if prev_return_var is not None and prev_return_var[i].type is not ret_var.type:
                    joined = type_erasure_join(prev_return_var[i].type, ret_var.type)
                    if joined is not None:
                        ret_var.type = joined
                adj.return_var += (ret_var,)

        adj.add_return(adj.return_var)

    @contextlib.contextmanager
    def suppress_read_tracking(adj):
        """Save and restore ``is_read`` states on function arguments.

        Used by augmented assignment emission to prevent the LHS load from
        registering as a read in the autograd verification system, since the
        overall operation is a write, not a read.
        """
        if adj.builder_options.get("verify_autograd_array_access", False):
            is_read_states = [arg.is_read for arg in adj.args]
        else:
            is_read_states = None
        try:
            yield
        finally:
            if is_read_states is not None:
                for i, arg in enumerate(adj.args):
                    arg.is_read = is_read_states[i]

    def emit_AugAssign(adj, node: ast.AugAssign) -> None:
        """Emit code for an augmented assignment.

        Name targets rebind a local or reference parameter directly. Attribute
        and subscript targets first evaluate their complete location, then
        evaluate the right-hand side once. Those compound targets honor user
        operator overloads before selecting an atomic array-slot update or the
        general load-operator-store path.

        Args:
            node: Augmented-assignment syntax tree node to lower.
        """
        lhs = node.target

        # For simple name targets (x += expr), evaluate the RHS once and
        # apply the operation directly to avoid double-evaluation.
        if isinstance(lhs, ast.Name):
            rhs = adj.eval(node.value)
            target = adj.eval(lhs)
            if isinstance(target, warp._src.context.GradWrapper):
                raise WarpCodegenError(
                    f"Cannot reassign local '{lhs.id}' after binding it to wp.grad(...). Warp treats "
                    "wp.grad(...) results as static function handles; use a different local variable "
                    "for the new value."
                )

            # In-place tile ops mutate target directly; no symbol table update needed.
            if is_tile(target.type) and is_tile(rhs.type):
                if isinstance(node.op, ast.Add):
                    adj.add_builtin_call("add_inplace", [target, rhs])
                    return
                if isinstance(node.op, ast.Sub):
                    adj.add_builtin_call("sub_inplace", [target, rhs])
                    return
                if isinstance(node.op, ast.BitAnd):
                    adj.add_builtin_call("bit_and_inplace", [target, rhs])
                    return
                if isinstance(node.op, ast.BitOr):
                    adj.add_builtin_call("bit_or_inplace", [target, rhs])
                    return
                if isinstance(node.op, ast.BitXor):
                    adj.add_builtin_call("bit_xor_inplace", [target, rhs])
                    return

            # Non-inplace: produces a new value, rebind the symbol.
            # Check for user-defined operator overloads first (same as emit_BinOp).
            operator_name = builtin_operators[type(node.op)]

            try:
                user_operator = adj.resolve_external_reference(operator_name)
                if isinstance(user_operator, warp._src.context.Function):
                    result = adj.add_call(user_operator, (target, rhs), {}, {})
            except WarpCodegenError:
                pass
            else:
                if isinstance(user_operator, warp._src.context.Function):
                    if lhs.id in adj.ref_params:
                        adj.store_ref_param_value(lhs.id, result, augmented=True)
                    else:
                        adj.symbols[lhs.id] = result
                    return

            result = adj.add_builtin_call(operator_name, [target, rhs])

            if lhs.id in adj.ref_params:
                # Write the computed result back into the referenced storage.
                adj.store_ref_param_value(lhs.id, result, augmented=True)
            else:
                # Validate type consistency (same as emit_Assign for Name targets).
                if lhs.id in adj.symbols:
                    if not types_equal(strip_reference(result.type), adj.symbols[lhs.id].type):
                        raise WarpCodegenTypeError(
                            f"Error, augmented assignment to `{lhs.id}` ({adj.symbols[lhs.id].type}) "
                            f"produces different type ({result.type})"
                        )

                adj.symbols[lhs.id] = result
            return

        # Evaluate the RHS lazily (once, on first use) for non-Name targets.
        # Python evaluates an augmented assignment's target -- including any
        # side-effecting index subexpressions -- before the RHS, so the RHS
        # must not be emitted until the target and its indices have been
        # evaluated. Each path below evaluates its indices first, then calls
        # ``eval_rhs()``.
        rhs_cache: list[Var] = []

        def eval_rhs() -> Var:
            """Evaluate and cache the augmented-assignment right-hand side."""
            if not rhs_cache:
                rhs_cache.append(adj.eval(node.value))
            return rhs_cache[0]

        operator_name = builtin_operators[type(node.op)]
        user_operator_cache: list[warp._src.context.Function | None] = []

        def find_user_operator() -> warp._src.context.Function | None:
            """Find the operator's user-defined overload set without evaluating the RHS."""
            if not user_operator_cache:
                user_operator = None
                try:
                    candidate = adj.resolve_external_reference(operator_name)
                    if isinstance(candidate, warp._src.context.Function):
                        user_operator = candidate
                except WarpCodegenError:
                    pass
                user_operator_cache.append(user_operator)
            return user_operator_cache[0]

        def resolve_user_operator(current: Var) -> warp._src.context.Function | None:
            """Select a user overload matching the evaluated operand types."""
            candidate = find_user_operator()
            if candidate is None:
                return None
            return candidate.get_overload((get_arg_type(current), get_arg_type(eval_rhs())), {})

        def apply_operator(current: Var) -> Var:
            """Compute ``current <op> rhs`` using user-defined overloads or builtins."""
            rhs = eval_rhs()
            user_operator = resolve_user_operator(current)
            if user_operator is not None:
                return adj.add_call(user_operator, (current, rhs), {}, {})
            return adj.add_builtin_call(operator_name, [current, rhs])

        def record_unsupported_slot_adjoint(result: Var, target: Any) -> None:
            """Record an unsupported slot overwrite for backward code generation."""
            # Supported atomics return before reaching this fallback. Even +=
            # and -= can be arbitrary computations when user-overloaded.
            if not isinstance(target, Var) or target.array_slot is None:
                return
            if not adj.is_differentiable_value_type(strip_reference(result.type)):
                return
            if adj.slot_augassign_error is None:
                adj.slot_augassign_error = (
                    f"In function '{adj.fun_name}' at {adj.filename}:{adj.lineno + adj.fun_lineno}: "
                    "Differentiable composite slot augmented assignments with this operator are not supported "
                    "with backward code generation enabled. Write the result to a separate array, or use "
                    "enable_backward=False for forward-only code."
                )
            if adj.custom_reverse_mode:
                raise WarpCodegenError(adj.slot_augassign_error)

        def lower_subscript_augassign(target: Var, indices: Sequence[Var]) -> None:
            """Load current value via pre-evaluated target/indices, apply op, store back."""
            indices = tuple(adj.load(idx) for idx in indices)
            slot = adj.select_array_slot(target, indices=indices)
            if find_user_operator() is None and adj.atomic_array_slot(slot, eval_rhs, node.op):
                return

            target_type = strip_reference(target.type)

            with adj.suppress_read_tracking():
                if is_reference(target.type):
                    current = adj.add_builtin_call("extract", [target, *indices])
                elif is_array(target_type):
                    current = adj.add_builtin_call("address", [target, *indices])
                elif is_tile(target_type):
                    current = adj.add_builtin_call("tile_extract", [target, *indices])
                else:
                    current = adj.add_builtin_call("extract", [target, *indices])

            # Snapshot the current value before evaluating a user operator's RHS.
            # An unrelated overload must still take the builtin atomic path.
            if resolve_user_operator(current) is None and adj.atomic_array_slot(slot, eval_rhs, node.op):
                return
            result = apply_operator(current)
            record_unsupported_slot_adjoint(result, target)
            if not adj.store_array_slot(slot, result):
                adj._store_subscript(lhs, target, indices, result)

        def lower_attribute_augassign() -> None:
            """Load current value of attribute target, apply op, store back."""
            aggregate = adj.resolve_attribute_store_aggregate(lhs.value)
            slot = adj.select_array_slot(aggregate, attr=lhs.attr)
            if find_user_operator() is None and adj.atomic_array_slot(slot, eval_rhs, node.op):
                return

            with adj.suppress_read_tracking():
                current = adj.emit_Attribute(lhs, aggregate=aggregate)

            if resolve_user_operator(current) is None and adj.atomic_array_slot(slot, eval_rhs, node.op):
                return
            result = apply_operator(current)
            record_unsupported_slot_adjoint(result, aggregate)
            if not adj.store_array_slot(slot, result):
                adj._store_attribute(lhs, aggregate, result)

        if isinstance(lhs, ast.Subscript):
            # wp.adjoint[var] appears in custom grad functions; handle the
            # adjoint store inline rather than through lower_subscript_augassign.
            if hasattr(lhs.value, "attr") and lhs.value.attr == "adjoint":
                with adj.suppress_read_tracking():
                    current = adj.eval(lhs)

                result = apply_operator(current)
                lhs.slice.is_adjoint = True
                src_var = adj.eval(lhs.slice)
                adjoint_target = adj.make_adjoint_target_var(src_var)
                if adjoint_target is None:
                    return
                adj.add_forward(f"{adjoint_target.emit()} = {result.emit()};")
                return

            target, indices = adj.eval_subscript(lhs, as_target=True)

            target_type = strip_reference(target.type)
            indices = adj.eval_indices(target_type, indices)

            if is_array(target_type):
                # target_types int8, uint8, int16, uint16 are not suitable for atomic array accumulation
                if target_type.dtype in warp._src.types.non_atomic_types:
                    lower_subscript_augassign(target, indices)
                    return

                # the same holds true for vecs/mats/quats that are composed of these types
                if (
                    type_is_vector(target_type.dtype)
                    or type_is_quaternion(target_type.dtype)
                    or type_is_matrix(target_type.dtype)
                    or type_is_transformation(target_type.dtype)
                ):
                    scalar_dtype = getattr(target_type.dtype, "_wp_scalar_type_", None)
                    if scalar_dtype in warp._src.types.non_atomic_types:
                        lower_subscript_augassign(target, indices)
                        return

                # Array augmented assignment lowers to a Warp atomic, e.g.
                # ``arr[i] += value`` -> ``wp.atomic_add(arr, i, value)``.
                # The Python expression has no visible return value, so the
                # generated atomic return is intentionally discarded.
                if isinstance(node.op, ast.Add):
                    adj.add_builtin_call("atomic_add", [target, *indices, eval_rhs()], return_value_used=False)
                    adj._mark_array_write(target)
                elif isinstance(node.op, ast.Sub):
                    adj.add_builtin_call("atomic_sub", [target, *indices, eval_rhs()], return_value_used=False)
                    adj._mark_array_write(target)
                elif isinstance(node.op, ast.BitAnd):
                    adj.add_builtin_call("atomic_and", [target, *indices, eval_rhs()], return_value_used=False)
                    adj._mark_array_write(target)
                elif isinstance(node.op, ast.BitOr):
                    adj.add_builtin_call("atomic_or", [target, *indices, eval_rhs()], return_value_used=False)
                    adj._mark_array_write(target)
                elif isinstance(node.op, ast.BitXor):
                    adj.add_builtin_call("atomic_xor", [target, *indices, eval_rhs()], return_value_used=False)
                    adj._mark_array_write(target)
                else:
                    log_debug(f"Warning: in-place op {node.op} is not differentiable")
                    lower_subscript_augassign(target, indices)
                    return

            elif (
                type_is_vector(target_type)
                or type_is_quaternion(target_type)
                or type_is_matrix(target_type)
                or type_is_transformation(target_type)
            ):
                # When the target is a reference (i.e. an array element accessed via
                # arr[i]), the ``*_inplace`` builtins operate on a loaded copy and
                # silently discard the result. Fall back to the load-op-store path
                # so the resolved slot can write back to the array element.
                if is_reference(target.type):
                    lower_subscript_augassign(target, indices)
                    return
                if isinstance(node.op, ast.Add):
                    adj.add_builtin_call("add_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.Sub):
                    adj.add_builtin_call("sub_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.BitAnd):
                    adj.add_builtin_call("bit_and_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.BitOr):
                    adj.add_builtin_call("bit_or_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.BitXor):
                    adj.add_builtin_call("bit_xor_inplace", [target, *indices, eval_rhs()])
                else:
                    log_debug(f"Warning: in-place op {node.op} is not differentiable")
                    lower_subscript_augassign(target, indices)
                    return

            elif is_tile(target.type):
                has_slice, has_index_tile = adj.tile_index_kinds(indices)
                # In-place tile ops operate element-wise on whole-tile coordinates,
                # so any subscript that produces a view — a slice, an index tile, or
                # fewer integer indices than dimensions (e.g. a row) — has no in-place
                # read path. Reject it with a clear message instead of an opaque
                # overload error.
                if has_slice or has_index_tile or len(indices) < len(target.type.shape):
                    raise WarpCodegenError(
                        "Compound assignment to a tile view (e.g. `t[a:b, :] += x` or `t[i] += x`) is not "
                        "supported. Read the view, update it, and assign it back explicitly."
                    )
                if isinstance(node.op, ast.Add):
                    adj.add_builtin_call("tile_add_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.Sub):
                    adj.add_builtin_call("tile_sub_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.BitAnd):
                    adj.add_builtin_call("tile_bit_and_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.BitOr):
                    adj.add_builtin_call("tile_bit_or_inplace", [target, *indices, eval_rhs()])
                elif isinstance(node.op, ast.BitXor):
                    adj.add_builtin_call("tile_bit_xor_inplace", [target, *indices, eval_rhs()])
                else:
                    log_debug(f"Warning: in-place op {node.op} is not differentiable")
                    lower_subscript_augassign(target, indices)
                    return

            else:
                raise WarpCodegenError("Can only subscript in-place assign array, vector, quaternion, and matrix types")

        elif isinstance(lhs, ast.Attribute):
            lower_attribute_augassign()
            return

        else:
            raise WarpCodegenError("Error, unsupported target for augmented assignment.")

    def emit_Tuple(adj, node):
        elements = tuple(adj.eval(x) for x in node.elts)
        return adj.add_builtin_call("tuple", elements)

    def emit_Pass(adj, node):
        pass

    node_visitors: ClassVar[dict[type[ast.AST], Callable]] = {
        ast.FunctionDef: emit_FunctionDef,
        ast.If: emit_If,
        ast.IfExp: emit_IfExp,
        ast.Compare: emit_Compare,
        ast.BoolOp: emit_BoolOp,
        ast.Name: emit_Name,
        ast.Attribute: emit_Attribute,
        ast.Constant: emit_Constant,
        ast.BinOp: emit_BinOp,
        ast.UnaryOp: emit_UnaryOp,
        ast.While: emit_While,
        ast.For: emit_For,
        ast.Break: emit_Break,
        ast.Continue: emit_Continue,
        ast.Expr: emit_Expr,
        ast.Call: emit_Call,
        ast.Subscript: emit_Subscript,
        ast.Slice: emit_Slice,
        ast.Assign: emit_Assign,
        ast.Return: emit_Return,
        ast.AugAssign: emit_AugAssign,
        ast.Tuple: emit_Tuple,
        ast.Pass: emit_Pass,
        ast.Assert: emit_Assert,
    }

    def eval(adj, node):
        if hasattr(node, "lineno"):
            adj.set_lineno(node.lineno - 1)

        try:
            emit_node = adj.node_visitors[type(node)]
        except KeyError as e:
            type_name = type(node).__name__
            namespace = "ast." if isinstance(node, ast.AST) else ""
            raise WarpCodegenError(f"Construct `{namespace}{type_name}` not supported in kernels.") from e

        return emit_node(adj, node)

    # helper to evaluate expressions of the form
    # obj1.obj2.obj3.attr in the function's global scope
    def resolve_path(adj, path):
        if len(path) == 0:
            return None

        # if root is overshadowed by local symbols, bail out
        if path[0] in adj.symbols:
            return None

        # look up in closure/global variables
        expr = adj.resolve_external_reference(path[0])

        # Support Warp types in kernels without the module suffix (e.g. v = vec3(0.0,0.2,0.4)):
        if expr is None:
            expr = getattr(warp, path[0], None)

        # look up in builtins
        if expr is None:
            expr = __builtins__.get(path[0])

        if expr is not None:
            for i in range(1, len(path)):
                if hasattr(expr, path[i]):
                    expr = getattr(expr, path[i])
                elif i < len(path) - 1:
                    # Intermediate attribute doesn't exist - path is invalid.
                    # Only the last element is allowed to be missing (e.g., for builtin functions
                    # like wp.tid() where 'tid' is not an attribute of the warp module but is
                    # looked up in builtin_functions by emit_Call).
                    return None

        return expr

    # retrieves a dictionary of all closure and global variables and their values
    # to be used in the evaluation context of wp.static() expressions
    def get_static_evaluation_context(adj):
        # variables captured in closure have precedence over global vars
        vars_dict = adj.func.__globals__ | get_closure_vars(adj.func)

        return vars_dict

    def is_static_expression(adj, func):
        return (
            isinstance(func, types.FunctionType)
            and func.__module__ == "warp._src.builtins"
            and func.__qualname__ == "static"
        )

    def is_grad_expression(adj, func):
        """Check if func is a warp.grad function."""
        return (
            isinstance(func, types.FunctionType)
            and func.__module__ == "warp._src.context"
            and func.__qualname__ == "grad"
        )

    # verify the return type of a wp.static() expression is supported inside a Warp kernel
    def verify_static_return_value(adj, value):
        if value is None:
            raise ValueError("None is returned")
        if warp._src.types.is_value(value):
            return True
        if warp._src.types.is_array(value):
            # more useful explanation for the common case of creating a Warp array
            raise ValueError("a Warp array cannot be created inside Warp kernels")
        if isinstance(value, str):
            # we want to support cases such as `print(wp.static("test"))`
            return True
        if isinstance(value, warp._src.context.Function):
            return True

        def verify_struct(s: StructInstance, attr_path: list[str]):
            for key in s._cls.vars.keys():
                v = getattr(s, key)
                if issubclass(type(v), StructInstance):
                    verify_struct(v, [*attr_path, key])
                else:
                    try:
                        adj.verify_static_return_value(v)
                    except ValueError as e:
                        raise ValueError(
                            f"the returned Warp struct contains a data type that cannot be constructed inside Warp kernels: {e} at {value._cls.key}.{'.'.join(attr_path)}"
                        ) from e

        if issubclass(type(value), StructInstance):
            return verify_struct(value, [])

        raise ValueError(f"value of type {type(value)} cannot be constructed inside Warp kernels")

    # find the source code string of an AST node
    @staticmethod
    def extract_node_source_from_lines(source_lines, node) -> str | None:
        if not hasattr(node, "lineno") or not hasattr(node, "col_offset"):
            return None

        start_line = node.lineno - 1  # line numbers start at 1
        start_col = node.col_offset

        if hasattr(node, "end_lineno") and hasattr(node, "end_col_offset"):
            end_line = node.end_lineno - 1
            end_col = node.end_col_offset
        else:
            # fallback for Python versions before 3.8
            # we have to find the end line and column manually
            end_line = start_line
            end_col = start_col
            parenthesis_count = 1
            for lineno in range(start_line, len(source_lines)):
                if lineno == start_line:
                    c_start = start_col
                else:
                    c_start = 0
                line = source_lines[lineno]
                for i in range(c_start, len(line)):
                    c = line[i]
                    if c == "(":
                        parenthesis_count += 1
                    elif c == ")":
                        parenthesis_count -= 1
                        if parenthesis_count == 0:
                            end_col = i
                            end_line = lineno
                            break
                if parenthesis_count == 0:
                    break

        if start_line == end_line:
            # single-line expression
            return source_lines[start_line][start_col:end_col]
        else:
            # multi-line expression
            lines = []
            # first line (from start_col to the end)
            lines.append(source_lines[start_line][start_col:])
            # middle lines (entire lines)
            lines.extend(source_lines[start_line + 1 : end_line])
            # last line (from the start to end_col)
            lines.append(source_lines[end_line][:end_col])
            return "".join(lines).strip()

    @staticmethod
    def extract_lambda_source(func, only_body=False) -> str | None:
        try:
            source_lines = inspect.getsourcelines(func)[0]
            source_lines[0] = source_lines[0][source_lines[0].index("lambda") :]
        except OSError as e:
            raise WarpCodegenError(
                "Could not access lambda function source code. Please use a named function instead."
            ) from e
        source = "".join(source_lines)
        source = source[source.index("lambda") :].rstrip()
        # Remove trailing unbalanced parentheses
        while source.count("(") < source.count(")"):
            source = source[:-1]
        # extract lambda expression up until a comma, e.g. in the case of
        # "map(lambda a: (a + 2.0, a + 3.0), a, return_kernel=True)"
        si = max(source.rfind(")"), source.find(":"))
        ci = source.find(",", si)
        if ci != -1:
            source = source[:ci]
        tree = ast.parse(source)
        lambda_source = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Lambda):
                if only_body:
                    # extract the body of the lambda function
                    lambda_source = Adjoint.extract_node_source_from_lines(source_lines, node.body)
                    if lambda_source is not None and "\n" in lambda_source:
                        try:
                            # Probe parseability; missing outer parentheses are the only fixable case.
                            ast.parse(lambda_source, mode="eval")
                        except SyntaxError:
                            lambda_source = f"({lambda_source})"
                else:
                    # extract the entire lambda function
                    lambda_source = Adjoint.extract_node_source_from_lines(source_lines, node)
                    break
        return lambda_source

    def extract_node_source(adj, node) -> str | None:
        return adj.extract_node_source_from_lines(adj.source_lines, node)

    # handles a wp.static() expression and returns the resulting object and a string representing the code
    # of the static expression
    def evaluate_static_expression(adj, node) -> tuple[Any, str]:
        if len(node.args) == 1:
            static_code = adj.extract_node_source(node.args[0])
        elif len(node.keywords) == 1:
            static_code = adj.extract_node_source(node.keywords[0])
        else:
            raise WarpCodegenError("warp.static() requires a single argument or keyword")
        if static_code is None:
            raise WarpCodegenError("Error extracting source code from wp.static() expression")

        # Since this is an expression, we can enforce it to be defined on a single line.
        static_code = static_code.replace("\n", "")
        code_to_eval = static_code  # code to be evaluated

        vars_dict = adj.get_static_evaluation_context()
        # add constant variables to the static call context
        constant_vars = {k: v.constant for k, v in adj.symbols.items() if isinstance(v, Var) and v.constant is not None}
        vars_dict.update(constant_vars)

        # Replace all constant `len()` expressions with their value.
        if "len" in static_code:
            constant_types = {k: v.type for k, v in adj.symbols.items() if isinstance(v, Var) and v.type is not None}
            len_expr_ctx = vars_dict | constant_types | {"len": warp._src.types.type_length}

            # We want to replace the expression code in-place,
            # so reparse it to get the correct column info.
            len_value_locs: list[tuple[int, int, int]] = []
            expr_tree = ast.parse(static_code)
            if len(expr_tree.body) != 1 or not isinstance(expr_tree.body[0], ast.Expr):
                node_types = [type(node).__name__ for node in expr_tree.body]
                raise WarpCodegenError(
                    f"Expected wp.static() source to contain one expression, got {len(expr_tree.body)} "
                    f"statements with node types {node_types}"
                )
            expr_root = expr_tree.body[0].value
            for expr_node in ast.walk(expr_root):
                if (
                    isinstance(expr_node, ast.Call)
                    and getattr(expr_node.func, "id", None) == "len"
                    and len(expr_node.args) == 1
                ):
                    len_expr = static_code[expr_node.col_offset : expr_node.end_col_offset]
                    try:
                        len_value = eval(len_expr, len_expr_ctx)
                    except Exception:
                        pass
                    else:
                        len_value_locs.append((len_value, expr_node.col_offset, expr_node.end_col_offset))

            if len_value_locs:
                new_static_code = ""
                loc = 0
                for value, start, end in len_value_locs:
                    new_static_code += f"{static_code[loc:start]}{value}"
                    loc = end

                new_static_code += static_code[len_value_locs[-1][2] :]
                code_to_eval = new_static_code

        try:
            value = eval(code_to_eval, vars_dict)
            if isinstance(value, (enum.IntEnum, enum.IntFlag)):
                value = int(value)
            log_debug(f"Evaluated static command: {static_code} = {value}")
        except NameError as e:
            raise WarpCodegenError(
                f"Error evaluating static expression: {e}. Make sure all variables used in the static expression are constant."
            ) from e
        except Exception as e:
            raise WarpCodegenError(
                f"Error evaluating static expression: {e} while evaluating the following code generated from the static expression:\n{static_code}"
            ) from e

        try:
            adj.verify_static_return_value(value)
        except ValueError as e:
            raise WarpCodegenError(
                f"Static expression returns an unsupported value: {e} while evaluating the following code generated from the static expression:\n{static_code}"
            ) from e

        return value, static_code

    # try to replace wp.static() expressions by their evaluated value if the
    # expression can be evaluated
    def replace_static_expressions(adj):
        # ``visit_For`` and ``visit_Call`` below are the upstream
        # ``ast.NodeTransformer`` subclass's methods lifted into closures —
        # bodies are unchanged except for the trailing ``self.generic_visit(node)``,
        # which becomes ``_walk_children(node)`` in ``visit_For`` and ``None`` in
        # ``visit_Call`` (where ``None`` means "no replacement, recurse normally").
        # ``_walk_children`` replaces ``generic_visit``: same DFS over
        # ``node._fields``, but dispatching Calls/Fors inline by class identity
        # (no ``'visit_' + cls.__name__`` + ``getattr``) and never descending
        # into a replaced call.
        # Replacements are collected and applied after the walk. A shared tree
        # is never mutated: it gets a per-adjoint *view* instead (see
        # ``_substitute_nodes``).
        loop_vars = {}  # was: self.loop_vars
        replacements = []  # (container, key, old_node, new_node); applied after the walk
        path = []  # nodes enclosing the one being walked
        ancestors = set()  # nodes on the paths to replacements; only these are copied

        def record(container, key, old_node, new_node):
            replacements.append((container, key, old_node, new_node))
            # A node already recorded implies all of its ancestors are too.
            for parent in reversed(path):
                if parent in ancestors:
                    break
                ancestors.add(parent)

        def _walk_children(node):
            path.append(node)
            for field_name in node._fields:
                value = getattr(node, field_name, None)
                if value is None:
                    continue
                if type(value) is list:
                    for i, child in enumerate(value):
                        if not isinstance(child, ast.AST):
                            continue
                        cls = type(child)
                        if cls is ast.Call:
                            result = visit_Call(child)
                            if result is not None:
                                record(value, i, child, result)
                                continue
                        elif cls is ast.For:
                            visit_For(child)
                            continue
                        _walk_children(child)
                elif isinstance(value, ast.AST):
                    cls = type(value)
                    if cls is ast.Call:
                        result = visit_Call(value)
                        if result is not None:
                            record(node, field_name, value, result)
                            continue
                    elif cls is ast.For:
                        visit_For(value)
                        continue
                    _walk_children(value)
            path.pop()

        def visit_For(node):
            # Track loop variable while visiting loop body (simple names only;
            # tuple unpacking like `for x, y in ...` is rare in Warp kernels)
            var_name = node.target.id if isinstance(node.target, ast.Name) else None
            if var_name:
                loop_vars[var_name] = loop_vars.get(var_name, 0) + 1
            _walk_children(node)  # was: self.generic_visit(node)
            if var_name:
                loop_vars[var_name] -= 1
                if loop_vars[var_name] == 0:
                    del loop_vars[var_name]

        def visit_Call(node):
            func, _ = adj.resolve_static_expression(node.func, eval_types=False)
            if adj.is_static_expression(func):
                # If the static expression references an enclosing loop variable,
                # defer evaluation to codegen time when the loop constant is available
                expr_node = node.args[0] if node.args else (node.keywords[0].value if node.keywords else None)
                if expr_node:
                    referenced = {n.id for n in ast.walk(expr_node) if isinstance(n, ast.Name)}
                    if referenced & loop_vars.keys():
                        adj.has_unresolved_static_expressions = True
                        return None  # was: return self.generic_visit(node)

                try:
                    # the static expression will execute as long as the static expression is valid and
                    # only depends on global or captured variables
                    obj, code = adj.evaluate_static_expression(node)
                    if code is not None:
                        adj.resolved_static_expressions[code] = obj
                        if isinstance(obj, warp._src.context.Function):
                            name_node = ast.Name("__warp_func__", ctx=ast.Load())
                            # we add a pointer to the Warp function here so that we can refer to it later at
                            # codegen time (note that the function key itself is not sufficient to uniquely
                            # identify the function, as the function may be redefined between the current time
                            # of wp.static() declaration and the time of codegen during module building)
                            name_node.warp_func = obj
                            return ast.copy_location(name_node, node)
                        else:
                            return ast.copy_location(ast.Constant(value=obj), node)
                except Exception:
                    # Ignoring failing static expressions should generally not be an issue because only
                    # one of these cases should be possible:
                    #   1) the static expression itself is invalid code, in which case the module cannot be
                    #      built all,
                    #   2) the static expression contains a reference to a local (even if constant) variable
                    #      (and is therefore not executable and raises this exception), in which
                    #      case changing the constant, or the code affecting this constant, would lead to
                    #      a different module hash anyway.
                    # In any case, we mark this Adjoint to have unresolvable static expressions.
                    # This will trigger a code generation step even if the module hash is unchanged.
                    adj.has_unresolved_static_expressions = True

            return None  # was: return self.generic_visit(node)

        # Walk the tree, then substitute in one pass. ``adj.tree`` is
        # always a Module, so we go straight into ``_walk_children``.
        _walk_children(adj.tree)
        if not replacements:
            return
        if adj._shared_source is None:
            # A private tree may come from a transformer that reuses nodes or attaches
            # custom attributes, which a view keyed by node identity can't reproduce.
            for container, key, _old_node, new_node in replacements:
                if isinstance(container, list):
                    container[key] = new_node
                else:
                    setattr(container, key, new_node)
        else:
            adj.tree = _substitute_nodes(
                adj.tree, {old_node: new_node for _, _, old_node, new_node in replacements}, ancestors
            )
            # The view's nodes differ from the shared tree's, so caches derived from it can't be shared.
            adj._shared_source = None

    # Evaluates a static expression that does not depend on runtime values
    # if eval_types is True, try resolving the path using evaluated type information as well
    def resolve_static_expression(adj, root_node, eval_types=True):
        attributes = []

        node = root_node
        while isinstance(node, ast.Attribute):
            attributes.append(node.attr)
            node = node.value

        if eval_types and isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            # support for operators returning modules
            # i.e. operator_name(*operator_args).x.y.z
            operator_args = node.args
            operator_name = node.func.id

            if operator_name == "type":
                if len(operator_args) != 1:
                    raise WarpCodegenError(f"type() operator expects exactly one argument, got {len(operator_args)}")

                # type() operator
                var = adj.eval(operator_args[0])

                if isinstance(var, Var):
                    var_type = strip_reference(var.type)
                    # Allow accessing type attributes, for instance array.dtype
                    while attributes:
                        attr_name = attributes.pop()
                        var_type, prev_type = adj.resolve_type_attribute(var_type, attr_name), var_type

                        if var_type is None:
                            raise WarpCodegenAttributeError(
                                f"{attr_name} is not an attribute of {type_repr(prev_type)}"
                            )

                    return var_type, [str(var_type)]
                else:
                    raise WarpCodegenError(f"Cannot deduce the type of {var}")

        # reverse list since ast presents it in backward order
        path = [*reversed(attributes)]
        if isinstance(node, ast.Name):
            path.insert(0, node.id)
            # resolve_path traverses a dotted name chain starting from a root
            # name — only valid when the root expression is actually a name.
            # A non-Name root (e.g. boxes[i].quat.w where boxes[i] is a
            # Subscript) has no static root to look up; calling resolve_path
            # with the bare attribute suffix would match warp module names
            # (e.g. 'quat' → warp.quat) and return the wrong object.
            captured_obj = adj.resolve_path(path)
            if captured_obj is not None:
                return captured_obj, path

        return None, path

    def resolve_external_reference(adj, name: str):
        return resolve_closure_or_global(adj.func, name)

    # annotate generated code with the original source code line
    def set_lineno(adj, lineno):
        if adj.lineno is None or adj.lineno != lineno:
            line = lineno + adj.fun_lineno
            source = adj.source_lines[lineno].strip().ljust(80 - len(adj.indentation), " ")
            adj.add_forward(f"// {source}       <L {line}>")
            adj.add_reverse(f"// adj: {source}  <L {line}>")
        adj.lineno = lineno

    def get_node_source(adj, node):
        # return the Python code corresponding to the given AST node
        return ast.get_source_segment(adj.source, node)

    def syntax(adj) -> _TreeSyntax:
        """Return the syntax-only facts of ``adj.tree``, walked once and shared per tree.

        ``Adjoint.get_references`` (module hashing) and ``Module._find_references`` (dependency
        tracking) share this traversal but resolve its nodes separately, each at its own time:
        resolving at hash time would miss transitive dependency edges at registration, and
        resolving at registration would make hashes stale if a referenced global is rebound
        before the first build.

        Assumes ``adj.tree`` is structurally final before the first call. Adjoints whose tree is
        transformed never share it, and ``wp.static`` substitution gives the adjoint its own
        tree view and detaches it from the shared entry.
        """
        if adj._syntax is None:
            shared = adj._shared_source
            if shared is None:
                adj._syntax = _TreeSyntax(adj.tree)
            else:
                if shared.syntax is None:
                    shared.syntax = _TreeSyntax(shared.tree)
                adj._syntax = shared.syntax
        return adj._syntax

    def get_references(adj) -> tuple[dict[str, Any], dict[Any, Any], dict[warp._src.context.Function, Any]]:
        """Traverse ``adj.tree`` for referenced constants, types, and user-defined functions.

        As a side effect, also sets ``adj.kernel_dim`` (the thread-grid dimension inferred from
        ``wp.tid()``) and ``adj.tid_extent_limit_candidate``. They are folded into this
        traversal rather than walked separately because ``get_references`` already visits every
        ``Assign`` and runs for every adjoint during module hashing. The candidate is conservative;
        code generation records exact reachability before an oversized launch is rejected.
        """

        # ``syntax.reference_nodes`` is breadth-first, not source-ordered. Collect locals
        # up front to match Python's function-scope semantics and avoid resolving a
        # local call target as an unrelated global before visiting its assignment.
        syntax = adj.syntax()
        local_variables = syntax.assigned_name_ids

        constants: dict[str, Any] = {}
        types: dict[Struct | type, Any] = {}
        functions: dict[warp._src.context.Function, Any] = {}
        max_dim = 0  # thread-grid dimension, inferred from wp.tid() unpack arity
        assignment_call_dims = syntax.assignment_call_dims
        if local_variables.isdisjoint(syntax.assignment_call_name_ids):
            tid_aliases = frozenset()
        else:
            tid_aliases = resolve_reference_tid_aliases(adj, local_variables)
        tid_func = warp._src.context.builtin_functions["tid"]
        callable_arg_values = getattr(adj, "callable_arg_values", None) or {}
        # Shared single traversal (see syntax()); resolved here at hash time. A dotted name resolves
        # to the same object throughout a scan, as the module hash assumes until code generation,
        # so each is resolved once.
        resolved_names = set()
        call_funcs = {}
        for node, key in zip(syntax.reference_nodes, syntax.reference_keys, strict=True):
            if key is not None and type(node) is not ast.Call:
                if key in resolved_names:
                    continue
                resolved_names.add(key)

            if isinstance(node, ast.Name) and node.id not in local_variables:
                # look up in closure/global variables
                obj = adj.resolve_external_reference(node.id)
                if warp._src.types.is_value(obj):
                    constants[node.id] = obj

            elif isinstance(node, ast.Attribute):
                obj, path = adj.resolve_static_expression(node, eval_types=False)
                if warp._src.types.is_value(obj):
                    constants[".".join(path)] = obj

            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in local_variables:
                    func = callable_arg_values.get(node.func.id)
                    if func is None and node.func.id in tid_aliases:
                        func = tid_func
                else:
                    func = resolve_reference_call_func_once(adj, node, key, call_funcs, callable_arg_values)

                if func is tid_func:
                    call_dim = assignment_call_dims.get(node)
                    if call_dim is not None:
                        max_dim = max(max_dim, call_dim)

                if isinstance(func, warp._src.context.Function):
                    if not func.is_builtin():
                        # User-defined calls contribute their transitive implementation hash.
                        functions[func] = None

                        # Function targets are passed as values, so they must be
                        # added explicitly to the function reference set. Built-in
                        # targets are hash inputs too, but they are filtered out by
                        # module dependency discovery because they have no module.
                        for callable_func in iter_call_callable_arg_targets(adj, func, node, callable_arg_values):
                            functions[callable_func] = None
                    elif _builtin_affects_module_hash(func):
                        functions[func] = None
                elif isinstance(func, Struct):
                    # calling struct constructor
                    types[func] = None
                elif warp._src.types.type_is_value(func) or warp._src.types.is_native_type(func):
                    # calling value type constructor
                    types[func] = None

            elif isinstance(node, ast.Assign):
                # A function bound to a local (`f = mod.func`) or to several locals via tuple
                # unpacking (`f, g = mod.a, mod.b`) is referenced only through the local(s)
                # afterwards, so it would otherwise be missed here and left out of the module
                # hash. Register each bound function explicitly to keep the hash sound.
                rhs_nodes = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
                for rhs_node in rhs_nodes:
                    rhs_func, path = adj.resolve_static_expression(rhs_node, eval_types=False)
                    if path and rhs_func is warp:
                        rhs_func = warp._src.context.builtin_functions.get(path[-1])
                    if isinstance(rhs_func, warp._src.context.Function) and (
                        not rhs_func.is_builtin() or _builtin_affects_module_hash(rhs_func)
                    ):
                        functions[rhs_func] = None

        adj.kernel_dim = max_dim if max_dim > 0 else 1
        # Treat every kernel as a potential `wp.tid()` user until exact code
        # generation proves otherwise. This conservative gate cannot miss
        # aliases or transformer-generated calls, and only launch extents above
        # the coordinate limit pay for metadata-only code generation.
        adj.tid_extent_limit_candidate = _TID_MAX_EXTENT
        return constants, types, functions


def _builtin_affects_module_hash(func) -> bool:
    """Return whether a builtin's metadata must be part of the hash of modules that call it.

    External builtins, LTO-dispatched calls, and templated native adjoints can change the
    generated calls without changing the kernel source. Other Warp builtins rely on the
    versioned cache directory instead.
    """
    return func._has_external_builtin_contract or any(
        overload.adjoint_uses_template_args or overload.lto_dispatch_func is not None for overload in func.overloads
    )


# ----------------
# code generation

codegen_cast_macros = """
// avoid namespacing of float type for casting to float type, this is to avoid wp::float(x), which is not valid in C++
#define float(x) cast_float(x)
#define adj_float(x, adj_x, adj_ret) adj_cast_float(x, adj_x, adj_ret)

#define int(x) cast_int(x)
#define adj_int(x, adj_x, adj_ret) adj_cast_int(x, adj_x, adj_ret)

"""

cpu_module_header = """
#define WP_TILE_BLOCK_DIM {block_dim}
#define WP_NO_CRT
#include "builtin.h"
#include "deterministic.h"

#define builtin_tid1d() wp::linear_tid<wp_linear_tid>(task_index, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, task_index, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, task_index, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, task_index, dim)

#define builtin_block_dim() wp::block_dim()

"""

cuda_module_header = """
#define WP_TILE_BLOCK_DIM {block_dim}
#define WP_NO_CRT
#include "builtin.h"
#include "deterministic.h"

// Map wp.breakpoint() to a device brkpt at the call site so the debugger attributes the stop to the generated source line
#if defined(__CUDACC__) && !defined(_MSC_VER)
#define __debugbreak() __brkpt()
#elif defined(__HIPCC__) && !defined(_MSC_VER)
#define __debugbreak() __builtin_trap()
#endif

// Fast branchless IEEE-754 nextafterf on HIP device (replaces slow ~60-inst
// branchy OCML __ocml_nextafter_f32) and map __builtin_nextafter* so
// @wp.func_native snippets do not emit unresolved libcalls.
// Also widen 32-bit CUDA warp masks (e.g. 0xffffffffu) to 64-bit for HIP's
// __shfl*_sync templates which static_assert sizeof(MaskT) == 8.
#if defined(__HIP_DEVICE_COMPILE__)
static inline __device__ float wp_hip_nextafterf(float x, float y)
{{
    const unsigned int ux = __float_as_uint(x);
    const unsigned int uy = __float_as_uint(y);
    const unsigned int step = ((x < y) == (x > 0.0f)) ? (ux + 1u) : (ux - 1u);
    const unsigned int from_zero = (uy & 0x80000000u) | 1u;
    const float moved = __uint_as_float((x == 0.0f) ? from_zero : step);
    const float eq_or_moved = (x == y) ? y : moved;
    return (__builtin_isnan(x) || __builtin_isnan(y)) ? (x + y) : eq_or_moved;
}}
#define nextafterf(x, y) wp_hip_nextafterf((x), (y))
#define __builtin_nextafterf(x, y) wp_hip_nextafterf((x), (y))
#define __builtin_nextafter(x, y) nextafter((x), (y))
#define __shfl_sync(mask, ...) __shfl_sync(static_cast<unsigned long long>(mask), __VA_ARGS__)
#define __shfl_up_sync(mask, ...) __shfl_up_sync(static_cast<unsigned long long>(mask), __VA_ARGS__)
#define __shfl_down_sync(mask, ...) __shfl_down_sync(static_cast<unsigned long long>(mask), __VA_ARGS__)
#define __shfl_xor_sync(mask, ...) __shfl_xor_sync(static_cast<unsigned long long>(mask), __VA_ARGS__)
#endif

#define builtin_tid1d() wp::tid(_idx, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, _idx, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, _idx, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, _idx, dim)

#define builtin_block_dim() wp::block_dim()

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)
static inline __device__ void wp_hip_atomic_add_f32_noret(float* addr, float val)
{{
    if (__builtin_amdgcn_wavefrontsize() == 32) {{
        const unsigned long long active = __activemask();
        const int lane = __lane_id();
        const unsigned int low = static_cast<unsigned int>(reinterpret_cast<unsigned long long>(addr));
        const unsigned int prev = __shfl_up(low, 1, 32);
        const bool prev_active = ((active << 1) & (1ull << lane)) != 0;
        if (__any(prev_active && low == prev)) {{
            const unsigned long long peers = __match_any(reinterpret_cast<unsigned long long>(addr));
            if (__builtin_popcountll(peers) > 1) {{
                const int leader = __builtin_ctzll(peers);
                float total = 0.0f;
                unsigned long long rem = peers;
                while (rem != 0ull) {{
                    const int src = __builtin_ctzll(rem);
                    rem &= rem - 1ull;
                    total += __shfl(val, src);
                }}
                if (lane == leader) {{
                    int offset = 0;
                    asm("" : "+v"(offset));
                    __builtin_amdgcn_global_atomic_fadd_f32(
                        (float __attribute__((address_space(1)))*)(addr + offset),
                        total
                    );
                }}
                return;
            }}
        }}
    }}
    int offset = 0;
    asm("" : "+v"(offset));
    __builtin_amdgcn_global_atomic_fadd_f32(
        (float __attribute__((address_space(1)))*)(addr + offset),
        val
    );
}}
template <unsigned Length>
static inline __device__ void wp_hip_atomic_add_vec_noret(wp::vec_t<Length, float>* addr, wp::vec_t<Length, float> val)
{{
    float* base = reinterpret_cast<float*>(addr);
    if (__builtin_amdgcn_wavefrontsize() == 32) {{
        const unsigned long long peers = __match_any(reinterpret_cast<unsigned long long>(addr));
        if (__builtin_popcountll(peers) > 1) {{
            const int lane = __lane_id();
            const int leader = __builtin_ctzll(peers);
            wp::vec_t<Length, float> total;
            #pragma unroll
            for (unsigned c = 0; c < Length; ++c) total[c] = 0.0f;
            unsigned long long rem = peers;
            while (rem != 0ull) {{
                const int src = __builtin_ctzll(rem);
                rem &= rem - 1ull;
                #pragma unroll
                for (unsigned c = 0; c < Length; ++c) {{
                    total[c] += __shfl(val[c], src);
                }}
            }}
            if (lane == leader) {{
                int offset = 0;
                asm("" : "+v"(offset));
                float __attribute__((address_space(1)))* gbase = (float __attribute__((address_space(1)))*)(base + offset);
                #pragma unroll
                for (unsigned c = 0; c < Length; ++c) {{
                    __builtin_amdgcn_global_atomic_fadd_f32(gbase + c, total[c]);
                }}
            }}
            return;
        }}
    }}
    int offset = 0;
    asm("" : "+v"(offset));
    float __attribute__((address_space(1)))* gbase = (float __attribute__((address_space(1)))*)(base + offset);
    #pragma unroll
    for (unsigned c = 0; c < Length; ++c) {{
        __builtin_amdgcn_global_atomic_fadd_f32(gbase + c, val[c]);
    }}
}}
template <unsigned Rows, unsigned Cols>
static inline __device__ void wp_hip_atomic_add_mat_noret(wp::mat_t<Rows, Cols, float>* addr, wp::mat_t<Rows, Cols, float> val)
{{
    constexpr unsigned N = Rows * Cols;
    float* base = reinterpret_cast<float*>(addr);
    const float* vptr = reinterpret_cast<const float*>(&val);
    if (__builtin_amdgcn_wavefrontsize() == 32) {{
        const unsigned long long peers = __match_any(reinterpret_cast<unsigned long long>(addr));
        if (__builtin_popcountll(peers) > 1) {{
            const int lane = __lane_id();
            const int leader = __builtin_ctzll(peers);
            float total[N];
            #pragma unroll
            for (unsigned c = 0; c < N; ++c) total[c] = 0.0f;
            unsigned long long rem = peers;
            while (rem != 0ull) {{
                const int src = __builtin_ctzll(rem);
                rem &= rem - 1ull;
                #pragma unroll
                for (unsigned c = 0; c < N; ++c) {{
                    total[c] += __shfl(vptr[c], src);
                }}
            }}
            if (lane == leader) {{
                int offset = 0;
                asm("" : "+v"(offset));
                float __attribute__((address_space(1)))* gbase = (float __attribute__((address_space(1)))*)(base + offset);
                #pragma unroll
                for (unsigned c = 0; c < N; ++c) {{
                    __builtin_amdgcn_global_atomic_fadd_f32(gbase + c, total[c]);
                }}
            }}
            return;
        }}
    }}
    int offset = 0;
    asm("" : "+v"(offset));
    float __attribute__((address_space(1)))* gbase = (float __attribute__((address_space(1)))*)(base + offset);
    #pragma unroll
    for (unsigned c = 0; c < N; ++c) {{
        __builtin_amdgcn_global_atomic_fadd_f32(gbase + c, vptr[c]);
    }}
}}
template <typename T>
struct wp_hip_f32_elem_count;
template <typename T>
struct wp_hip_f32_elem_count<const T> : wp_hip_f32_elem_count<T> {{}};
template <>
struct wp_hip_f32_elem_count<float> {{ static constexpr unsigned value = 1u; }};
template <unsigned Length>
struct wp_hip_f32_elem_count<wp::vec_t<Length, float>> {{ static constexpr unsigned value = Length; }};
template <unsigned Rows, unsigned Cols>
struct wp_hip_f32_elem_count<wp::mat_t<Rows, Cols, float>> {{ static constexpr unsigned value = Rows * Cols; }};
static inline __device__ void wp_hip_load_f32_elems(float* dst, float val)
{{
    dst[0] = val;
}}
template <unsigned Length>
static inline __device__ void wp_hip_load_f32_elems(float* dst, const wp::vec_t<Length, float>& val)
{{
    #pragma unroll
    for (unsigned c = 0; c < Length; ++c) dst[c] = val.c[c];
}}
template <unsigned Rows, unsigned Cols>
static inline __device__ void wp_hip_load_f32_elems(float* dst, const wp::mat_t<Rows, Cols, float>& val)
{{
    #pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {{
        #pragma unroll
        for (unsigned c = 0; c < Cols; ++c) dst[r * Cols + c] = val.data[r][c];
    }}
}}
static inline __device__ void wp_hip_shfl_add(float* total, float val, int src)
{{
    total[0] += __shfl(val, src);
}}
template <unsigned Length>
static inline __device__ void wp_hip_shfl_add(float* total, const wp::vec_t<Length, float>& val, int src)
{{
    #pragma unroll
    for (unsigned c = 0; c < Length; ++c) total[c] += __shfl(val.c[c], src);
}}
template <unsigned Rows, unsigned Cols>
static inline __device__ void wp_hip_shfl_add(float* total, const wp::mat_t<Rows, Cols, float>& val, int src)
{{
    #pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {{
        #pragma unroll
        for (unsigned c = 0; c < Cols; ++c) total[r * Cols + c] += __shfl(val.data[r][c], src);
    }}
}}
template <typename T>
static inline __device__ void wp_hip_atomic_flush(T* addr, const float* total)
{{
    constexpr unsigned N = wp_hip_f32_elem_count<T>::value;
    float* base = reinterpret_cast<float*>(addr);
    int offset = 0;
    asm("" : "+v"(offset));
    float __attribute__((address_space(1)))* gbase = (float __attribute__((address_space(1)))*)(base + offset);
    #pragma unroll
    for (unsigned c = 0; c < N; ++c) {{
        __builtin_amdgcn_global_atomic_fadd_f32(gbase + c, total[c]);
    }}
}}
template <typename T>
static inline __device__ void wp_hip_atomic_add_direct_noret(T* addr, const T& val)
{{
    constexpr unsigned N = wp_hip_f32_elem_count<T>::value;
    float elems[N];
    wp_hip_load_f32_elems(elems, val);
    wp_hip_atomic_flush(addr, elems);
}}
template <typename T>
struct wp_hip_atomic_slot {{
    static constexpr unsigned N = wp_hip_f32_elem_count<T>::value;
    T* addr;
    T val;
    float total[N];
    __device__ wp_hip_atomic_slot(T* a, const T& v) : addr(a), val(v) {{}}
    __device__ void zero_total() {{
        #pragma unroll
        for (unsigned c = 0; c < N; ++c) total[c] = 0.0f;
    }}
    __device__ void init_total_from_val() {{
        wp_hip_load_f32_elems(total, val);
    }}
    __device__ void wave32_xor_reduce() {{
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {{
            #pragma unroll
            for (unsigned c = 0; c < N; ++c) total[c] += __shfl_xor(total[c], off, 32);
        }}
    }}
    __device__ void shfl_add(int src) {{ wp_hip_shfl_add(total, val, src); }}
    __device__ void flush() {{ wp_hip_atomic_flush(addr, total); }}
    __device__ void direct() {{ wp_hip_atomic_add_direct_noret(addr, val); }}
}};
template <typename T>
static inline __device__ wp_hip_atomic_slot<T> wp_hip_make_atomic_slot(T* a, const T& v)
{{
    return wp_hip_atomic_slot<T>(a, v);
}}
template <typename IdxT, typename... Slots>
static inline __device__ void wp_hip_atomic_add_slots_noret(IdxT idx, Slots... slots)
{{
    if (__builtin_amdgcn_wavefrontsize() == 32) {{
        const unsigned long long peers = __match_any(idx);
        if (__builtin_popcountll(peers) > 1) {{
            const int lane = __lane_id();
            if (peers == 0xffffffffull) {{
                (slots.init_total_from_val(), ...);
                (slots.wave32_xor_reduce(), ...);
                if (lane == 0) {{
                    (slots.flush(), ...);
                }}
                return;
            }}
            const int leader = __builtin_ctzll(peers);
            (slots.zero_total(), ...);
            unsigned long long rem = peers;
            while (rem != 0ull) {{
                const int src = __builtin_ctzll(rem);
                rem &= rem - 1ull;
                (slots.shfl_add(src), ...);
            }}
            if (lane == leader) {{
                (slots.flush(), ...);
            }}
            return;
        }}
    }}
    (slots.direct(), ...);
}}
static inline __device__ wp::quat_t<float> wp_hip_fast_normalize(const wp::quat_t<float>& q)
{{
    const float l_sq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (l_sq > 0.0f) {{
        const float inv_l = rsqrtf(l_sq);
        return wp::quat_t<float>(q.x * inv_l, q.y * inv_l, q.z * inv_l, q.w * inv_l);
    }}
    return wp::quat_t<float>(0.0f, 0.0f, 0.0f, 1.0f);
}}
template <unsigned Length>
static inline __device__ wp::vec_t<Length, float> wp_hip_fast_normalize(const wp::vec_t<Length, float>& v)
{{
    float l_sq = 0.0f;
    #pragma unroll
    for (unsigned i = 0; i < Length; ++i)
        l_sq += v[i] * v[i];
    if (l_sq > 0.0f) {{
        const float inv_l = rsqrtf(l_sq);
        wp::vec_t<Length, float> r;
        #pragma unroll
        for (unsigned i = 0; i < Length; ++i)
            r[i] = v[i] * inv_l;
        return r;
    }}
    return wp::vec_t<Length, float>(0.0f);
}}
template <typename T>
static inline __device__ T wp_hip_fast_normalize(const T& v)
{{
    return wp::normalize(v);
}}
static inline __device__ float wp_hip_fast_div(float a, float b)
{{
    return a * __builtin_amdgcn_rcpf(b);
}}
template <unsigned Length>
static inline __device__ wp::vec_t<Length, float> wp_hip_fast_div(const wp::vec_t<Length, float>& a, float b)
{{
    const float inv_b = __builtin_amdgcn_rcpf(b);
    wp::vec_t<Length, float> r;
    #pragma unroll
    for (unsigned i = 0; i < Length; ++i)
        r[i] = a[i] * inv_b;
    return r;
}}
template <typename A, typename B>
static inline __device__ auto wp_hip_fast_div(const A& a, const B& b) -> decltype(wp::div(a, b))
{{
    return wp::div(a, b);
}}
static inline __device__ wp::vec3 wp_hip_fast_closest_point_edge_edge(
    wp::vec3 p1, wp::vec3 q1, wp::vec3 p2, wp::vec3 q2, wp::float32 epsilon
)
{{
    const wp::vec3 d1 = q1 - p1;
    const wp::vec3 d2 = q2 - p2;
    const wp::vec3 r = p1 - p2;

    const float a = wp::dot(d1, d1);
    const float e = wp::dot(d2, d2);
    const float f = wp::dot(d2, r);

    float s = 0.0f;
    float t = 0.0f;

    const bool degen1 = (a <= epsilon);
    const bool degen2 = (e <= epsilon);

    if (degen1 | degen2) {{
        s = degen1 ? 0.0f : wp::clamp(-wp::dot(d1, r) * __builtin_amdgcn_rcpf(a), 0.0f, 1.0f);
        t = degen2 ? 0.0f : wp::clamp(f * __builtin_amdgcn_rcpf(e), 0.0f, 1.0f);
    }} else {{
        const float c = wp::dot(d1, r);
        const float b = wp::dot(d1, d2);
        const float denom = wp::diff_product(a, e, b, b);

        float s_init = 0.0f;
        if (denom > 0.0f) {{
            const float num = wp::diff_product(b, f, c, e);
            s_init = wp::clamp(num * __builtin_amdgcn_rcpf(denom), 0.0f, 1.0f);
        }}

        const float t_init = fmaf(b, s_init, f) * __builtin_amdgcn_rcpf(e);

        const bool below = t_init < 0.0f;
        const bool above = t_init > 1.0f;
        if (below | above) {{
            s = wp::clamp((below ? -c : b - c) * __builtin_amdgcn_rcpf(a), 0.0f, 1.0f);
            t = above ? 1.0f : 0.0f;
        }} else {{
            s = s_init;
            t = t_init;
        }}
    }}

    const wp::vec3 c1 = p1 + s * d1;
    const wp::vec3 c2 = p2 + t * d2;
    const float dist = wp::length(c2 - c1);

    return wp::vec3(s, t, dist);
}}
static inline __device__ float wp_hip_fast_atan2(float y, float x)
{{
    const float ax = fabsf(x);
    const float ay = fabsf(y);
    const float mn = fminf(ax, ay);
    const float mx = fmaxf(ax, ay);
    const float z = (mx > 0.0f) ? (mn * __builtin_amdgcn_rcpf(mx)) : 0.0f;
    const float z2 = z * z;
    float r = fmaf(z2, 0.00696677668f, -0.0340659246f);
    r = fmaf(z2, r, 0.0801464021f);
    r = fmaf(z2, r, -0.132613182f);
    r = fmaf(z2, r, 0.198149487f);
    r = fmaf(z2, r, -0.333181262f);
    r = fmaf(z2, r, 0.999996305f);
    r *= z;
    if (ay > ax) r = 1.5707963267948966f - r;
    if (x < 0.0f) r = 3.1415926535897932f - r;
    return copysignf(r, y);
}}
template <typename A, typename B>
static inline __device__ auto wp_hip_fast_atan2(const A& y, const B& x) -> decltype(wp::atan2(y, x))
{{
    return wp::atan2(y, x);
}}
#else
static inline CUDA_CALLABLE void wp_hip_atomic_add_f32_noret(float* addr, float val)
{{
    wp::atomic_add(addr, val);
}}
template <unsigned Length>
static inline CUDA_CALLABLE void wp_hip_atomic_add_vec_noret(wp::vec_t<Length, float>* addr, wp::vec_t<Length, float> val)
{{
    wp::atomic_add(addr, val);
}}
template <unsigned Rows, unsigned Cols>
static inline CUDA_CALLABLE void wp_hip_atomic_add_mat_noret(wp::mat_t<Rows, Cols, float>* addr, wp::mat_t<Rows, Cols, float> val)
{{
    wp::atomic_add(addr, val);
}}
template <typename T>
struct wp_hip_atomic_slot {{
    T* addr;
    T val;
    CUDA_CALLABLE wp_hip_atomic_slot(T* a, const T& v) : addr(a), val(v) {{}}
    CUDA_CALLABLE void direct() {{ wp::atomic_add(addr, val); }}
}};
template <typename T>
static inline CUDA_CALLABLE wp_hip_atomic_slot<T> wp_hip_make_atomic_slot(T* a, const T& v)
{{
    return wp_hip_atomic_slot<T>(a, v);
}}
template <typename IdxT, typename... Slots>
static inline CUDA_CALLABLE void wp_hip_atomic_add_slots_noret(IdxT, Slots... slots)
{{
    (slots.direct(), ...);
}}
template <typename T>
static inline CUDA_CALLABLE T wp_hip_fast_normalize(const T& v)
{{
    return wp::normalize(v);
}}
template <typename A, typename B>
static inline CUDA_CALLABLE auto wp_hip_fast_div(const A& a, const B& b) -> decltype(wp::div(a, b))
{{
    return wp::div(a, b);
}}
template <typename A, typename B>
static inline CUDA_CALLABLE auto wp_hip_fast_atan2(const A& y, const B& x) -> decltype(wp::atan2(y, x))
{{
    return wp::atan2(y, x);
}}
static inline CUDA_CALLABLE wp::vec3 wp_hip_fast_closest_point_edge_edge(
    wp::vec3 p1, wp::vec3 q1, wp::vec3 p2, wp::vec3 q2, wp::float32 epsilon
)
{{
    return wp::closest_point_edge_edge(p1, q1, p2, q2, epsilon);
}}
#endif

// CUDA Thread Block Cluster shape declaration. Expands to __cluster_dims__
// only on devices that support clusters (compute capability 9.0+); otherwise
// expands to nothing so the same source compiles cleanly for any target arch.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define WP_CLUSTER_DIMS(x, y, z) __cluster_dims__(x, y, z)
#else
#define WP_CLUSTER_DIMS(x, y, z)
#endif

// Maximum registers per thread. __maxnreg__ was added in CUDA Toolkit 12.4;
// older toolkits ignore the opt-in so the same source remains compilable.
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 4))
#define WP_MAXNREG(n) __maxnreg__(n)
#else
#define WP_MAXNREG(n)
#endif

// Allow PTXAS to spill registers into shared memory. CUDA Toolkit 13.0
// introduced the pragma, which is unavailable in device-debug compilation.
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13) && !defined(_DEBUG)
#define WP_ENABLE_SMEM_SPILLING() asm volatile(".pragma \\\"enable_smem_spilling\\\";");
#else
#define WP_ENABLE_SMEM_SPILLING()
#endif

"""

struct_template = """
struct {name}
{{
{struct_body}

    {defaulted_constructor_def}
    CUDA_CALLABLE {name}({forward_args})
    {forward_initializers}
    {{
    }}

    CUDA_CALLABLE {name}& operator += (const {name}& rhs)
    {{{prefix_add_body}
        return *this;}}
{tile_member_ops}
}};

static CUDA_CALLABLE void adj_{name}({reverse_args})
{{
{reverse_body}}}

// Required when compiling adjoints. Struct helpers are static: a generated
// struct may be instantiated in more than one translation unit that is later
// linked into one program (e.g. two Warp foreign functions sharing a struct),
// so they must not be strong external symbols.
static CUDA_CALLABLE {name} add(const {name}& a, const {name}& b)
{{
{add_body}
}}

static CUDA_CALLABLE void adj_atomic_add({name}* p, {name} t)
{{
{atomic_add_body}}}

{tile_helper_body}

"""

tile_struct_member_ops_template = """

    CUDA_CALLABLE {name}& operator -= (const {name}& rhs)
    {{{prefix_sub_body}
        return *this;}}

    CUDA_CALLABLE {name} operator - () const
    {{
        {name} ret = *this;
{prefix_neg_body}
        return ret;
    }}
"""

tile_struct_helpers_template = """
// Required by tile templates. The overloads are found by ADL when tile.h is
// instantiated with a generated struct type.
static CUDA_CALLABLE void adj_add(const {name}& a, const {name}& b, {name}& adj_a, {name}& adj_b, const {name}& adj_ret)
{{
    adj_a += adj_ret;
    adj_b += adj_ret;
}}

static CUDA_CALLABLE {name} sub(const {name}& a, const {name}& b)
{{
    {name} ret = a;
    ret -= b;
    return ret;
}}

static CUDA_CALLABLE void adj_sub(const {name}& a, const {name}& b, {name}& adj_a, {name}& adj_b, const {name}& adj_ret)
{{
    adj_a += adj_ret;
    adj_b -= adj_ret;
}}

static CUDA_CALLABLE {name} atomic_add({name}* p, {name} t)
{{
    {name} old {{}};
{atomic_add_forward_body}
    return old;
}}

static CUDA_CALLABLE {name} tile_atomic_add_value({name}* p, {name} t)
{{
    return atomic_add(p, t);
}}

static CUDA_CALLABLE {name} tile_adj_atomic_add_value({name}* p, {name} t)
{{
    // Tile adjoint struct atomics accumulate only for side effects; callers
    // currently ignore the returned old value, so avoid a second atomic here.
    {name} old {{}};
    adj_atomic_add(p, t);
    return old;
}}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
static CUDA_CALLABLE {name} warp_shuffle_down({name} val, int offset, wp_tile_lane_mask_bits_t mask)
{{
    {name} ret {{}};
{shuffle_down_body}
    return ret;
}}

static CUDA_CALLABLE {name} warp_shuffle_xor({name} val, int lane_mask)
{{
    {name} ret {{}};
{shuffle_xor_body}
    return ret;
}}
#endif
"""

cpu_forward_function_template = """
// {filename}:{lineno}
static {inline_attr}{return_type} {name}(
    {forward_args})
{{
{forward_body}}}

"""

cpu_reverse_function_template = """
// {filename}:{lineno}
static {inline_attr}void adj_{name}(
    {reverse_args})
{{
{reverse_body}}}

"""

cuda_forward_function_template = """
// {filename}:{lineno}
{line_directive}static {inline_attr}CUDA_CALLABLE {return_type} {name}(
    {forward_args})
{{
{forward_body}{line_directive}}}

"""

cuda_reverse_function_template = """
// {filename}:{lineno}
{line_directive}static {inline_attr}CUDA_CALLABLE void adj_{name}(
    {reverse_args})
{{
{reverse_body}{line_directive}}}

"""

# Fills the {inline_attr} slot in the four function templates above. Both macros are defined
# by builtin.h, so a hinted @wp.func stays valid for CPU and CUDA alike.
_INLINE_ATTRS = {"noinline": "WP_NOINLINE ", "forceinline": "WP_FORCEINLINE "}

# Lean (grid_stride=False) templates: 3D grid with a per-thread early return, no grid-stride loop.
# The index flattens blockIdx.{z,y,x}; the grid shape (and its uint32 cap) is built in wp_cuda_launch_kernel.
cuda_kernel_template_forward = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{forward_smem_spilling_str}{line_directive}    {forward_tile_storage_str}

{line_directive}    const size_t _idx = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * static_cast<size_t>(gridDim.x * blockDim.x) + static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);
{line_directive}    if (_idx >= dim.size) return;
            // reset shared memory allocator
{line_directive}    {forward_tile_reset_str}

{forward_body}{line_directive}}}

"""

cuda_kernel_template_forward_wg_compact = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{forward_body}{line_directive}}}

"""

cuda_kernel_template_backward = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{backward_name}(
    {reverse_args})
{{
{backward_smem_spilling_str}{line_directive}    {backward_tile_storage_str}

{line_directive}    const size_t _idx = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * static_cast<size_t>(gridDim.x * blockDim.x) + static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);
{line_directive}    if (_idx >= dim.size) return;
            // reset shared memory allocator
{line_directive}    {backward_tile_reset_str}

{reverse_body}{line_directive}}}

"""

cuda_kernel_template_forward_grid_stride = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{forward_smem_spilling_str}{line_directive}    {forward_tile_storage_str}

{layout_begin}{line_directive}    for ({grid_index_init};
{line_directive}         _idx < dim.size;
{line_directive}         {grid_index_advance})
    {{
            // reset shared memory allocator
{line_directive}        {forward_tile_reset_str}

{forward_body}{line_directive}    }}
{layout_end}{line_directive}}}

"""

# Two-loop 2D grid-stride template for HIP (gfx1036/gfx1201): hoists the incremental
# coordinate check out of the loop so the fast 32-bit carry loop never carries the
# 64-bit division fallback or its SGPR pressure.
cuda_kernel_template_forward_grid_stride_2d_hip = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{forward_smem_spilling_str}{line_directive}    {forward_tile_storage_str}

{layout_begin}{line_directive}    if (__builtin_expect(WP_GRID_STRIDE_2D_FAST_COND(dim), 1))
    {{
        for (WP_GRID_STRIDE_2D_FAST_INIT;
             _idx < dim.size;
             WP_GRID_STRIDE_2D_FAST_NEXT)
        {{
            // reset shared memory allocator
{line_directive}            {forward_tile_reset_str}

{forward_body}{line_directive}        }}
    }}
    else
    {{
        for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
             _idx < dim.size;
             _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
        {{
            // reset shared memory allocator
{line_directive}            {forward_tile_reset_str}

{forward_body}{line_directive}        }}
    }}
{layout_end}{line_directive}}}

"""

# 1D non-grid-stride sibling template for high-argument grid_stride=True kernels on gfx1201.
# Eliminates the grid-stride loop backedge so kernel descriptors are not held live across iterations.
cuda_kernel_template_forward_nogs_1d = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{line_directive}    const size_t _idx = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
{line_directive}    if (_idx >= dim.size) return;

{forward_body}{line_directive}}}

"""

# 2D non-grid-stride sibling template using 32-bit unsigned division for tid2d on gfx1201.
cuda_kernel_template_forward_nogs_2d = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{line_directive}    const unsigned int _idx_u32 = blockDim.x * blockIdx.x + threadIdx.x;
{line_directive}    if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;
{line_directive}    const size_t _idx = static_cast<size_t>(_idx_u32);

{forward_body}{line_directive}}}

"""

cuda_kernel_template_forward_nogs_2d_lds = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{line_directive}    const unsigned int _idx_u32 = blockDim.x * blockIdx.x + threadIdx.x;
{line_directive}    const size_t _idx = static_cast<size_t>(_idx_u32);

{forward_body}{line_directive}}}

"""

# Small-grid 1-workgroup-per-logical-thread cooperative reduction sibling template for gfx1201.
cuda_kernel_template_forward_coop_1blk = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{forward_name}(
    {forward_args})
{{
{line_directive}    const size_t _idx = static_cast<size_t>(blockIdx.x);
{line_directive}    if (_idx >= dim.size) return;

{forward_body}{line_directive}}}

"""

cuda_kernel_template_backward_grid_stride = """

{line_directive}extern "C" {launch_bounds_str}{cluster_dims_str}__global__ void {max_registers_str}{backward_name}(
    {reverse_args})
{{
{backward_smem_spilling_str}{line_directive}    {backward_tile_storage_str}

{line_directive}    for ({grid_index_init};
{line_directive}         _idx < dim.size;
{line_directive}         {grid_index_advance})
    {{
            // reset shared memory allocator
{line_directive}        {backward_tile_reset_str}

{reverse_body}{line_directive}    }}
{line_directive}}}

"""

cuda_external_constant_params_kernel_template_forward = """

{line_directive}extern "C" {launch_bounds_str}__global__ void {forward_name}()
{{
{constant_params_alias}{forward_body}{line_directive}}}

"""


def cuda_kernel_forward_name(kernel, name=None):
    if name is None:
        name = kernel.get_mangled_name()
    if kernel.options.get("entry_point_abi") == "external_constant_params":
        return name
    return f"{name}_cuda_kernel_forward"


def cuda_kernel_backward_name(kernel, name=None):
    if name is None:
        name = kernel.get_mangled_name()
    return f"{name}_cuda_kernel_backward"


cpu_kernel_template_forward = """

template <bool wp_linear_contiguous>
static void {name}_cpu_kernel_forward(
    {forward_args},
    wp_args_{name} *_wp_args)
{{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
{forward_array_setup}
{forward_body}}}

"""

cpu_kernel_template_backward = """

template <bool wp_linear_contiguous>
static void {name}_cpu_kernel_backward(
    {reverse_args},
    wp_args_{name} *_wp_args,
    wp_args_{name} *_wp_adj_args)
{{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
{backward_array_setup}
{reverse_body}}}

"""


def cpu_linear_tid_specialization_candidate(adj):
    """Return whether a generated kernel can use the linear CPU entry point."""
    if adj.has_non_unrolled_constant_loop:
        return True
    return any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)


_HIP_SPATIAL_BRANCH_LOOP = ast.parse("""w, branch = wp.tid()
start = starts[branch]
end = starts[branch + 1]
b = bodies[start]
parent = parents[b]
acc = out[w, parent]
for i in range(start, end):
    b = bodies[i]
    count = counts[b]
    base = offsets[b]
    for j in range(count):
        acc += data[w, base + j] * weights[w, base + j]
        if second:
            acc += other[w, base + j] * scales[w, base + j]
    out[w, b] = acc
""").body


def hip_stage_spatial_branch_rows(adj, body, options):
    """Stage the repeated dense vector input of an ordered, two-level branch reduction."""
    if (
        options.get("output_arch") != "gfx1201" or options.get("block_dim") != 256
        or not options.get("hip_coalesce_local_fp32") or options.get("hip_streaming_vector_loads") is True
        or options.get("mode") != "release" or options.get("verify_fp") or options.get("fast_math")
        or options.get("lineinfo") or options.get("verify_autograd_array_access") or not options.get("fuse_fp", True)
        or options.get("optimization_level") not in (None, 3) or not options.get("enable_wide_array_access", True)
        or adj.deterministic.enabled or adj.uses_grad_call or adj.used_by_backward_kernel or adj.force_adjoint_codegen
        or adj.kernel_dim != 2 or adj.called_user_functions or adj.get_total_required_shared()
    ):
        return None
    names = {}
    if (
        not _match_hip_gather_loop(_HIP_SPATIAL_BRANCH_LOOP, adj.tree.body[0].body, names)
        or len(set(names.values())) != len(names)
        or adj.resolve_path([names["wp"]]) is not warp or adj.resolve_path(["range"]) is not builtins.range
    ):
        return None
    # All writes in this loop go to one explicit array. Only an authenticated source
    # and destination can qualify at runtime, so other branches cannot mutate staged words.
    args = {a.label: a for a in adj.args}
    for key, rank, dtype in (
        ("bodies", 1, int32), ("starts", 1, int32), ("parents", 1, int32), ("counts", 1, int32),
        ("offsets", 1, int32), ("data", 2, spatial_vector), ("out", 2, spatial_vector),
        ("other", 2, spatial_vector), ("weights", 2, float32), ("scales", 2, float32),
    ):
        arg = args.get(names[key])
        if not arg or not matches_array_class(arg.type, array) or arg.type.ndim != rank or arg.type.dtype != dtype:
            return None
    if names["second"] not in args or args[names["second"]].type != warp.bool:
        return None
    source = args[names["data"]]
    reads = [
        var for var in adj.variables if is_reference(var.type) and var.ref_origin
        and var.ref_origin.root is source and len(var.ref_origin.steps) == 1 and var.ref_origin.steps[0].kind == "array"
    ]
    if len(reads) != 1:
        return None
    ptr = reads[0]
    row, column = ptr.ref_origin.steps[0].payload
    plain = f"wp::load({ptr.emit()}, {source.emit()}, "
    if body.count(plain) != 1:
        return None
    keys = ("data", "out", "second", "starts", "bodies", "counts", "offsets")
    operands = [args[names[key]] for key in keys]
    setup = "auto wp_staged_rows = wp::hip_stage_spatial_rows(" + ", ".join(a.emit() for a in operands) + ", dim);"
    staged = f"wp::hip_load_spatial_row(wp_staged_rows, {row.emit()}, {column.emit()}, {ptr.emit()}, {source.emit()}, "
    return setup, body.replace(plain, staged, 1), tuple(adj.args.index(a) for a in operands)


def hip_group_scalar_branches(adj):
    """Group neighboring rows when branch-heavy scalar rotation kernels share a column discriminator."""
    calls = adj.hip_scalar_calls
    if (
        not calls or not adj.hip_tid_statement or adj.kernel_dim != 2 or adj.used_by_backward_kernel
        or adj.deterministic.enabled or adj.uses_grad_call
        or adj.has_source_loop or adj.builder_options.get("block_dim") != 256
        or adj.builder_options.get("mode", "release") != "release" or adj.builder_options.get("verify_fp")
        or adj.builder_options.get("fast_math") or not adj.builder_options.get("fuse_fp", True)
        or adj.builder_options.get("optimization_level") not in (None, 3)
        or not {"quaternion", "vector", "array_store", "view"}.issubset(calls)
    ):
        return False

    tables = {a.label for a in adj.args if matches_array_class(a.type, array) and a.type.ndim == 1 and a.type.dtype is int32}
    discriminators = {
        n.targets[0].id for n in ast.walk(adj.tree)
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Subscript)
        and isinstance(n.value.value, ast.Name) and n.value.value.id in tables
    }
    branches = [
        n.test.left.id for n in ast.walk(adj.tree) if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name) and n.test.left.id in discriminators
        and len(n.test.ops) == 1 and isinstance(n.test.ops[0], ast.Eq)
    ]
    if len(set(branches)) == len(branches):
        return False

    # The physical workgroup membership changes. No cooperative operation, hidden lane
    # access or opaque native call may observe it, including inside transitive callees.
    scalar = {
        "add", "sub", "mul", "mod", "length", "normalize", "sin", "cos", "extract", "copy",
        "vector", "quaternion", "where", "load", "address", "view", "array_store",
    }
    if not calls <= scalar | {"builtin_tid2d"}:
        return False
    seen = set()
    pending = list(adj.called_user_functions)
    while pending:
        f = pending.pop()
        if f in seen:
            continue
        seen.add(f)
        if f.native_snippet is not None or f.adj.hip_scalar_calls is None or not f.adj.hip_scalar_calls <= scalar:
            return False
        pending.extend(f.adj.called_user_functions)
    return True


def hip_group_matrix_outputs(adj, body, layout, opts):
    """Tile column-dependent per-element transforms with private matrix and vector outputs."""
    calls = adj.hip_scalar_calls
    if (
        not calls
        or not adj.hip_coordinate_accesses
        or not {"matrix", "vector", "array_store", "builtin_tid2d"} <= calls
        or not adj.hip_tid_statement
        or not layout
        or adj.kernel_dim != 2
        or opts.get("output_arch") != "gfx1201"
        or opts.get("block_dim") != 256
        or not opts.get("hip_coalesce_local_fp32")
        or opts.get("hip_streaming_vector_loads") is True
        or opts.get("mode") != "release"
        or opts.get("verify_fp")
        or opts.get("fast_math")
        or opts.get("lineinfo")
        or opts.get("verify_autograd_array_access")
        or not opts.get("fuse_fp", True)
        or opts.get("optimization_level") not in (None, 3)
        or not opts.get("enable_wide_array_access", True)
        or opts.get("enable_backward")
        or adj.deterministic.enabled
        or adj.uses_grad_call
        or adj.used_by_backward_kernel
        or opts.get("extra_build_options")
        or opts.get("cluster_dim")
        or adj.force_adjoint_codegen
        or adj.has_source_loop
        or adj.get_total_required_shared()
        or any(not matches_array_class(a.type, array) for a in adj.args)
        or any(Adjoint.type_contains_native_context(v.type) for v in (*adj.args, *adj.variables))
    ):
        return None
    scalar = {
        "add",
        "sub",
        "mul",
        "div",
        "mod",
        "where",
        "extract",
        "copy",
        "length",
        "cross",
        "dot",
        "vector",
        "quaternion",
        "matrix",
    }
    if not calls <= scalar | {"address", "load", "array_store", "builtin_tid2d"}:
        return None
    pending, seen = list(adj.called_user_functions), set()
    while pending:
        f = pending.pop()
        if f in seen:
            continue
        seen.add(f)
        if (
            f.native_snippet is not None
            or f.adj.hip_coordinate_accesses is None
            or f.adj.hip_scalar_calls is None
            or not f.adj.hip_scalar_calls <= scalar
            or f.adj.uses_grad_call
            or f.adj.custom_reverse_mode
            or any(Adjoint.type_contains_native_context(v.type) for v in (*f.adj.args, *f.adj.variables))
            or any(matches_array_class(a.type, array) or is_reference(a.type) for a in f.adj.args)
        ):
            return None
        pending.extend(f.adj.called_user_functions)
    if any(operands[0] not in adj.args for _, _, operands in adj.hip_coordinate_accesses):
        return None
    # Multiple branches on the same column value benefit from traversing
    # 128 rows at once. Keep ordinary scheduling for straight-line kernels.
    column_reads = {}
    for op, _, args in adj.hip_coordinate_accesses:
        if (
            op == "address"
            and len(args) == 2
            and args[0].type.dtype is int32
            and getattr(args[1], "hip_tid_axis", None) == 1
        ):
            column_reads[args[0]] = 1 + column_reads.get(args[0], 0)
    if max(column_reads.values(), default=0) < 3 or sum(isinstance(n, ast.If) for n in ast.walk(adj.tree)) < 3:
        return None
    outputs = tuple(dict.fromkeys(args[0] for op, _, args in adj.hip_coordinate_accesses if op == "array_store"))
    if len(outputs) != 2 or {a.type.dtype for a in outputs} != {warp.vec3, warp.mat33}:
        return None
    if any(a.type.ndim != 2 for a in outputs):
        return None
    # A private output can be reread by its own work item. Reject escaped
    # arrays and accesses to another item's element before reordering work items.
    names = {a.label for a in outputs}
    for parent in ast.walk(adj.tree):
        for child in ast.iter_child_nodes(parent):
            if (
                isinstance(child, ast.Name)
                and child.id in names
                and not (isinstance(parent, ast.Subscript) and parent.value is child)
            ):
                return None
    coordinates = None
    for op, original, args in adj.hip_coordinate_accesses:
        a = args[0]
        if a not in outputs:
            continue
        if len(args) != (4 if op == "array_store" else 3) or tuple(
            getattr(x, "hip_tid_axis", None) for x in args[1:3]
        ) != (0, 1):
            return None
        r, c = args[1:3]
        if coordinates is not None and coordinates != (r, c):
            return None
        coordinates = r, c
        arr, row, col = a.emit(), r.emit(), c.emit()
        address = f"wp::address({arr}, {row}, {col})"
        dest = f"(compact? {arr}.data+(size_t({row})*dim.shape[1]+{col}):wp::address({arr},{row},{col}))"
        if op == "address":
            if address not in original:
                return None
            new = original.replace(address, dest)
        else:
            new = f"wp::element_store({dest}, {args[-1].emit()}, {arr}, 2);"
        if original not in body:
            return None
        body = body.replace(original, new)
    tid = adj.hip_tid_statement[0]
    if coordinates is None or body.count(tid) != 1:
        return None
    r, c = (v.emit() for v in coordinates)
    body = body.replace(
        tid,
        f"""if (dim.coord_mult==1 && dim.size<=0xffffffffull && dim.shape[0]%128u==0 && dim.size<=size_t(blockDim.x)*gridDim.x) {{
    const unsigned x=unsigned(_idx), pack=x/128;
    const unsigned row=(pack/dim.shape[1])*128+x%128;
    {r}=row;{c}=pack%dim.shape[1];
   }}else{{{tid}}}""",
    )
    guards = ["dim.coord_mult==1", "dim.size<=0x7fffffffull"]
    for output in outputs:
        a = output.emit()
        guards.append(
            f"{a}.shape[0]==static_cast<int>(dim.shape[0]) && {a}.shape[1]==static_cast<int>(dim.shape[1]) && size_t({a}.strides[0])==sizeof(*{a}.data)*dim.shape[1]"
        )
    layout = layout.replace("    if (", "    if (" + " && ".join(guards) + " && ", 1)
    return body, layout, tuple(adj.args.index(a) for a in outputs)


def hip_broadcast_layout(adj):
    """Specialize repeated row broadcasts and element strides after checking kernel arguments."""
    # Avoid duplicating large kernel bodies (e.g. _actuator_force), which bloats
    # instruction count and causes SGPR spilling.
    if len(adj.blocks[0].body_forward) > 300:
        return "", ""
    arrays = {arg.label: arg for arg in adj.args if matches_array_class(arg.type, array)}
    broadcasts = set()
    # Loop-heavy kernels can lose occupancy to the second path. Count row
    # broadcasts in the straight-line part of the kernel (including branches).
    pending = [adj.tree]
    while pending:
        expr = pending.pop()
        if isinstance(expr, (ast.For, ast.While)):
            continue
        pending.extend(ast.iter_child_nodes(expr))
        if not isinstance(expr, ast.BinOp):
            continue
        shape = expr.right
        if not (
            isinstance(expr.op, ast.Mod)
            and isinstance(shape, ast.Subscript)
            and isinstance(shape.slice, ast.Constant)
            and shape.slice.value == 0
            and isinstance(shape.value, ast.Attribute)
            and shape.value.attr == "shape"
            and isinstance(shape.value.value, ast.Name)
        ):
            continue
        name = shape.value.value.id
        if name in arrays and arrays[name].type.ndim >= 2:
            broadcasts.add(name)
    # Single remainders rarely pay for a second compiled path. Restrict duplication
    # to kernels with multiple independent batched parameter arrays.
    if len(broadcasts) < 3:
        return "", ""
    checks = [f"{arg.emit()}.shape[0] == 1" for name, arg in arrays.items() if name in broadcasts]
    strides = [
        f"{arg.emit()}.strides[{arg.type.ndim - 1}] == sizeof({Var.dtype_to_ctype(arg.type.dtype)})"
        for arg in arrays.values()
    ]
    checks.extend(strides)
    assumptions = "\n".join(f"            __builtin_assume({test});" for test in strides)
    begin = "    auto wp_run = [&](bool compact) __attribute__((always_inline)) {\n        if (compact) {\n"
    begin += assumptions + "\n        }\n"
    end = "    };\n    if (" + " && ".join(checks) + ") wp_run(true); else wp_run(false);\n"
    return begin, end


def cpu_linear_contiguous_specialization_candidate(adj, block_dim):
    """Return whether a CPU kernel can specialize both coordinates and array strides."""
    array_args = [arg for arg in adj.args if matches_array_class(arg.type, array)]
    # Simple 1D kernels benefit even without rolled loops; mixed-dimensional
    # kernels retain the original loop and tile profitability gate.
    return (
        block_dim == 1
        and adj.kernel_dim == 1
        and adj.uses_scalar_tid
        and any(arg.type.ndim == 1 for arg in array_args)
        and (cpu_linear_tid_specialization_candidate(adj) or all(arg.type.ndim == 1 for arg in array_args))
    )


# Inline task wrappers before LLVM's general optimization passes. Otherwise
# the compiler spends time optimizing both the wrappers and the merged entry.
cpu_module_template_forward = """

template <bool wp_linear_contiguous>
static WP_FORCEINLINE void {name}_cpu_forward_tasks(
    wp::launch_bounds_t<{launch_ndim}> *dim,
    wp_args_{name} *_wp_args)
{{
    // Private launch state cannot alias stores through kernel array arguments.
    const auto bounds = *dim;
    auto args = *_wp_args;
    if constexpr (wp_linear_contiguous)
    {{
        // A signed counter keeps array addresses affine after wp.tid() casts to int.
        for (int task_index = 0; task_index < (int)bounds.size; ++task_index)
        {{
            {name}_cpu_kernel_forward<wp_linear_contiguous>(bounds, (size_t)task_index, &args);
        }}
    }}
    else
    {{
        for (size_t task_index = 0; task_index < bounds.size; ++task_index)
        {{
            {name}_cpu_kernel_forward<wp_linear_contiguous>(bounds, task_index, &args);
        }}
    }}
}}

static WP_FORCEINLINE void {name}_cpu_forward_dispatch(
    wp::launch_bounds_t<{launch_ndim}> *dim,
    wp_args_{name} *_wp_args)
{{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

{forward_dispatch}
}}

"""

cpu_block_module_template_forward = """

struct {name}_cpu_block_payload_forward
{{
    wp_args_{name}* args;
    wp::tile_shared_storage_t* tile_mem;
    size_t block_first;
}};

static void {name}_cpu_block_thunk_forward(
    void* dim_ptr, size_t, int lane, void* payload_ptr)
{{
    wp::launch_bounds_t<{launch_ndim}>* dim = (wp::launch_bounds_t<{launch_ndim}>*)dim_ptr;
    {name}_cpu_block_payload_forward* payload = ({name}_cpu_block_payload_forward*)payload_ptr;
    wp::tile_shared_storage_t::bind(payload->tile_mem);
    const size_t task_index = payload->block_first + (size_t)lane;
    {name}_cpu_kernel_forward<false>(*dim, task_index, payload->args);
}}

"""

cpu_module_entry_template_forward = """\
extern "C" {{

// Python CPU entry points
WP_API void {name}_cpu_forward(
    wp::launch_bounds_t<{launch_ndim}> *dim,
    wp_args_{name} *_wp_args)
{{
{forward_entry_body}
}}

}} // extern C

"""

cpu_block_entry_body_forward = """\
    constexpr size_t block_dim = (size_t)WP_TILE_BLOCK_DIM;
    const size_t total = dim->size;
    size_t block_first = 0;
    size_t block_id = 0;

    while (block_first < total)
    {{
        const size_t remaining = total - block_first;
        const int active_count = (int)(remaining < block_dim ? remaining : block_dim);
        wp::tile_shared_storage_t tile_mem;
        {name}_cpu_block_payload_forward payload = {{ _wp_args, &tile_mem, block_first }};
        if (!wp_cpu_run_block(
                WP_TILE_BLOCK_DIM, active_count, &{name}_cpu_block_thunk_forward, dim, block_id, &payload))
            return;
        block_first += (size_t)active_count;
        ++block_id;
    }}
"""

cpu_module_template_backward = """

template <bool wp_linear_contiguous>
static WP_FORCEINLINE void {name}_cpu_backward_tasks(
    wp::launch_bounds_t<{launch_ndim}> *dim,
    wp_args_{name} *_wp_args,
    wp_args_{name} *_wp_adj_args)
{{
    // Hoist both primal and adjoint descriptors out of the task loop.
    const auto bounds = *dim;
    auto args = *_wp_args;
    auto adj_args = *_wp_adj_args;
    if constexpr (wp_linear_contiguous)
    {{
        for (int task_index = 0; task_index < (int)bounds.size; ++task_index)
        {{
            {name}_cpu_kernel_backward<wp_linear_contiguous>(
                bounds, (size_t)task_index, &args, &adj_args);
        }}
    }}
    else
    {{
        for (size_t task_index = 0; task_index < bounds.size; ++task_index)
        {{
            {name}_cpu_kernel_backward<wp_linear_contiguous>(
                bounds, task_index, &args, &adj_args);
        }}
    }}
}}

static WP_FORCEINLINE void {name}_cpu_backward_dispatch(
    wp::launch_bounds_t<{launch_ndim}> *dim,
    wp_args_{name} *_wp_args,
    wp_args_{name} *_wp_adj_args)
{{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

{backward_dispatch}
}}

"""

cpu_block_module_template_backward = """

struct {name}_cpu_block_payload_backward
{{
    wp_args_{name}* args;
    wp_args_{name}* adj_args;
    wp::tile_shared_storage_t* tile_mem;
    size_t block_first;
}};

static void {name}_cpu_block_thunk_backward(
    void* dim_ptr, size_t, int lane, void* payload_ptr)
{{
    wp::launch_bounds_t<{launch_ndim}>* dim = (wp::launch_bounds_t<{launch_ndim}>*)dim_ptr;
    {name}_cpu_block_payload_backward* payload = ({name}_cpu_block_payload_backward*)payload_ptr;
    wp::tile_shared_storage_t::bind(payload->tile_mem);
    const size_t task_index = payload->block_first + (size_t)lane;
    {name}_cpu_kernel_backward<false>(*dim, task_index, payload->args, payload->adj_args);
}}

"""

cpu_module_entry_template_backward = """\
extern "C" {{

WP_API void {name}_cpu_backward(
    wp::launch_bounds_t<{launch_ndim}> *dim,
    wp_args_{name} *_wp_args,
    wp_args_{name} *_wp_adj_args)
{{
{backward_entry_body}
}}

}} // extern C

"""

cpu_block_entry_body_backward = """\
    constexpr size_t block_dim = (size_t)WP_TILE_BLOCK_DIM;
    const size_t total = dim->size;
    size_t block_first = 0;
    size_t block_id = 0;

    while (block_first < total)
    {{
        const size_t remaining = total - block_first;
        const int active_count = (int)(remaining < block_dim ? remaining : block_dim);
        wp::tile_shared_storage_t tile_mem;
        {name}_cpu_block_payload_backward payload = {{ _wp_args, _wp_adj_args, &tile_mem, block_first }};
        if (!wp_cpu_run_block(
                WP_TILE_BLOCK_DIM, active_count, &{name}_cpu_block_thunk_backward, dim, block_id, &payload))
            return;
        block_first += (size_t)active_count;
        ++block_id;
    }}
"""


# converts a constant Python value to equivalent C-repr
def constant_str(value):
    value_type = type(value)

    if value_type == bool or value_type == builtins.bool:
        if value:
            return "true"
        else:
            return "false"

    elif value_type == str:
        # ensure constant strings are correctly escaped
        return '"' + str(value.encode("unicode-escape").decode()) + '"'

    elif isinstance(value, ctypes.Array):
        if value_type._wp_scalar_type_ == float16:
            # special case for float16, which is stored as uint16 in the ctypes.Array
            scalar_value = warp._src.context.runtime.core.wp_half_bits_to_float
        elif value_type._wp_scalar_type_ == bfloat16:
            # special case for bfloat16, which is stored as uint16 in the ctypes.Array
            scalar_value = warp._src.context.runtime.core.wp_bfloat16_bits_to_float
        else:

            def scalar_value(x):
                return x

        # list of scalar initializer values
        initlist = []
        for i in range(value._length_):
            x = ctypes.Array.__getitem__(value, i)
            initlist.append(str(scalar_value(x)).lower())

        if value._wp_scalar_type_ is bool:
            dtypestr = f"wp::initializer_array<{value._length_},{value._wp_scalar_type_.__name__}>"
        else:
            dtypestr = f"wp::initializer_array<{value._length_},wp::{value._wp_scalar_type_.__name__}>"

        # construct value from initializer array, e.g. wp::initializer_array<4,wp::float32>{1.0, 2.0, 3.0, 4.0}
        return f"{dtypestr}{{{', '.join(initlist)}}}"

    elif value_type in warp._src.types.scalar_types:
        # Unwrap the raw value and handle special floats before applying
        # C++ literal suffixes for wide integer types.
        raw = value.value
        if isinstance(raw, (enum.IntEnum, enum.IntFlag)):
            raw = int(raw)
        elif isinstance(raw, builtins.float):
            if raw == math.inf:
                return "INFINITY"
            if raw == -math.inf:
                return "-INFINITY"
            if math.isnan(raw):
                return "NAN"
        s = str(raw)
        if isinstance(raw, builtins.int):
            if value_type is uint64:
                return s + "ull"
            elif value_type is int64:
                return s + "ll"
            elif value_type is uint32:
                return s + "u"
        return s

    elif warp._src.types.is_native_type(value_type):
        info = value_type._wp_native_type_
        if info.initializer != "aggregate":
            raise WarpCodegenError(
                f"Captured constants of opaque native type '{info.native_name}' are not supported; "
                "pass the value as a kernel argument"
            )
        arg_str = ", ".join(constant_str(getattr(value, name)) for name, _ in info.fields)
        return f"{info.native_name}{{{arg_str}}}"

    elif issubclass(value_type, StructInstance):
        # constant struct instance
        arg_strs = []
        for key, var in value._cls.vars.items():
            attr = getattr(value, key)
            arg_strs.append(f"{Var.type_to_ctype(var.type)}({constant_str(attr)})")
        arg_str = ", ".join(arg_strs)
        return f"{value.native_name}({arg_str})"

    elif value == math.inf:
        return "INFINITY"

    elif value == -math.inf:
        return "-INFINITY"

    elif math.isnan(value):
        return "NAN"

    else:
        # otherwise just convert constant to string
        return str(value)


def indent(args, stops=1):
    sep = ",\n"
    for _i in range(stops):
        sep += "    "

    # return sep + args.replace(", ", "," + sep)
    return sep.join(args)


# generates a C function name based on the python function name
def make_full_qualified_name(func: str | Callable) -> str:
    if not isinstance(func, str):
        func = func.__qualname__
    return re.sub("[^0-9a-zA-Z_]+", "", func.replace(".", "__"))


def codegen_struct(struct, device="cpu", indent_size=4, include_tile_helpers=False):
    name = struct.native_name

    body = []
    indent_block = " " * indent_size

    def field_type_supports_tile_value_ops(field_type):
        return type_is_value(field_type) or type_is_struct(field_type)

    def field_type_supports_tile_descriptor_shuffle(field_type):
        return is_array(field_type) and concrete_array_type(field_type) in (
            array,
            indexedarray,
            fabricarray,
            indexedfabricarray,
        )

    # Scalar leaf types that support additive accumulation: exactly the wp.atomic_add()
    # type set. Every field-wise operation (add, subtract, negate, reduction, atomic add)
    # accumulates a field only if its scalar type is here; other fields (arrays, bool,
    # narrow ints) ride along unchanged. This keeps the operations consistent with each
    # other and with Warp, which does not accumulate integral types (see the no-op
    # adj_atomic_add overloads in native code).
    accumulatable_scalar_types = (int32, int64, uint32, uint64, float32, float64, float16, bfloat16)

    def field_type_accumulates(field_type):
        # Nested structs recurse through their own (already-gated) helpers.
        if type_is_struct(field_type):
            return True
        if is_array(field_type):
            return False
        return type_scalar_type(field_type) in accumulatable_scalar_types

    if len(struct.vars) > 0:
        for label, var in struct.vars.items():
            body.append(var.ctype() + " " + label + ";\n")
    else:
        # for empty structs, emit the dummy attribute to avoid any compiler-specific alignment issues
        body.append("char _dummy_;\n")

    forward_args = []
    reverse_args = []
    forward_initializers = []
    reverse_body = []
    atomic_add_body = []
    atomic_add_forward_body = []
    prefix_add_body = []
    prefix_sub_body = []
    prefix_neg_body = []
    shuffle_down_body = []
    shuffle_xor_body = []

    # forward args
    for label, var in struct.vars.items():
        var_ctype = var.ctype()
        default_arg_def = " = {}" if forward_args else ""
        forward_args.append(f"{var_ctype} const& {label}{default_arg_def}")
        reverse_args.append(f"{var_ctype} const&")

        namespace = "wp::" if var_ctype.startswith("wp::") or var_ctype == "bool" else ""
        if not warp._src.types.is_native_type(var.type):
            atomic_add_body.append(f"{indent_block}{namespace}adj_atomic_add(&p->{label}, t.{label});\n")
        if field_type_supports_tile_descriptor_shuffle(var.type):
            atomic_add_forward_body.append(f"{indent_block}old.{label} = p->{label};\n")
            shuffle_down_body.append(f"{indent_block}ret.{label} = wp::warp_shuffle_down(val.{label}, offset, mask);\n")
            shuffle_xor_body.append(f"{indent_block}ret.{label} = wp::warp_shuffle_xor(val.{label}, lane_mask);\n")
        elif field_type_supports_tile_value_ops(var.type):
            if field_type_accumulates(var.type):
                atomic_add_forward_body.append(
                    f"{indent_block}old.{label} = {namespace}atomic_add(&p->{label}, t.{label});\n"
                )
            else:
                # No CUDA atomic add for this scalar type (e.g. bool, [u]int8/16); the field
                # rides along with the struct value but is not accumulated.
                atomic_add_forward_body.append(f"{indent_block}old.{label} = p->{label};\n")
            shuffle_namespace = "" if type_is_struct(var.type) else "wp::"
            shuffle_down_body.append(
                f"{indent_block}ret.{label} = {shuffle_namespace}warp_shuffle_down(val.{label}, offset, mask);\n"
            )
            shuffle_xor_body.append(
                f"{indent_block}ret.{label} = {shuffle_namespace}warp_shuffle_xor(val.{label}, lane_mask);\n"
            )
        else:
            atomic_add_forward_body.append(f"{indent_block}old.{label} = p->{label};\n")
            shuffle_down_body.append(f"{indent_block}ret.{label} = val.{label};\n")
            shuffle_xor_body.append(f"{indent_block}ret.{label} = val.{label};\n")

        prefix = f"{indent_block}," if forward_initializers else ":"
        forward_initializers.append(f"{indent_block}{prefix} {label}{{{label}}}\n")

    # Field-wise arithmetic. A field participates in addition, subtraction, and negation
    # only if its scalar type supports value accumulation; other fields (arrays, bool,
    # narrow ints) ride along unchanged, keeping +, -, reductions, and atomic add
    # consistent rather than silently producing meaningless integer/bool arithmetic.
    for label, var in struct.vars.items():
        if field_type_accumulates(var.type):
            prefix_add_body.append(f"{indent_block}{label} += rhs.{label};\n")
            prefix_sub_body.append(f"{indent_block}{label} -= rhs.{label};\n")
            prefix_neg_body.append(f"{indent_block}ret.{label} = -ret.{label};\n")

    # reverse args
    for label, var in struct.vars.items():
        reverse_args.append(var.ctype() + " & adj_" + label)
        if warp._src.types.is_native_type(var.type):
            continue
        elif is_array(var.type):
            reverse_body.append(f"{indent_block}adj_{label} = adj_ret.{label};\n")
        else:
            reverse_body.append(f"{indent_block}adj_{label} += adj_ret.{label};\n")

    reverse_args.append(name + " & adj_ret")

    # explicitly defaulted default constructor if no default constructor has been defined
    defaulted_constructor_def = f"{name}() = default;" if forward_args else ""

    tile_member_ops = ""
    tile_helper_body = ""
    if include_tile_helpers:
        tile_member_ops = tile_struct_member_ops_template.format(
            name=name,
            prefix_sub_body="".join(prefix_sub_body),
            prefix_neg_body="".join(prefix_neg_body),
        )
        tile_helper_body = tile_struct_helpers_template.format(
            name=name,
            atomic_add_forward_body="".join(atomic_add_forward_body),
            shuffle_down_body="".join(shuffle_down_body),
            shuffle_xor_body="".join(shuffle_xor_body),
        )

    if include_tile_helpers:
        add_body = f"    {name} ret = a;\n    ret += b;\n    return ret;"
    else:
        add_body = f"    return {name}();"

    return struct_template.format(
        name=name,
        struct_body="".join([indent_block + l for l in body]),
        forward_args=indent(forward_args),
        forward_initializers="".join(forward_initializers),
        reverse_args=indent(reverse_args),
        reverse_body="".join(reverse_body),
        prefix_add_body="".join(prefix_add_body),
        atomic_add_body="".join(atomic_add_body),
        tile_member_ops=tile_member_ops,
        add_body=add_body,
        tile_helper_body=tile_helper_body,
        defaulted_constructor_def=defaulted_constructor_def,
    )


_HIP_SINCOS_TRIG_RE = re.compile(r"^(var_\w+) = wp::(sin|cos)\((var_\w+)\);$")
_HIP_SINCOS_BINOP_RE = re.compile(r"^(var_\w+) = wp::(mul|div|add|sub)\((var_\w+), (var_\w+)\);$")
_HIP_SINCOS_ASSIGN_RE = re.compile(r"^(?:const\s+\S+\s+)?(var_\w+)\s*=|^wp::assign\((var_\w+),")
_HIP_SINCOS_ADDR_RE = re.compile(r"&\s*(var_\w+)\b")
_HIP_SINCOS_CF_PREFIXES = (
    "if ",
    "if(",
    "else",
    "goto ",
    "for ",
    "for(",
    "while ",
    "while(",
    "switch ",
    "switch(",
    "return",
    "continue",
    "break",
)


def _fuse_hip_sincosf(adj, body):
    """Fuse paired float32 wp::sin(x) and wp::cos(x) in a basic block into ::sincosf(x, &s, &c)."""
    opts = adj.builder_options
    if (
        str(opts.get("output_arch", "")).partition(":")[0] != "gfx1201"
        or opts.get("mode", "release") != "release"
        or opts.get("verify_fp")
        or warp.config.verify_fp
        or adj.deterministic.enabled
    ):
        return body
    if not any("wp::sin(" in line for line in body) or not any("wp::cos(" in line for line in body):
        return body

    f32_vars = set()
    const_bits = {}
    for v in itertools.chain(adj.args, adj.variables):
        if v.type is float32:
            name = v.emit()
            f32_vars.add(name)
            cval = getattr(v, "constant", None)
            if cval is not None:
                fval = float(cval)
                if not math.isnan(fval):
                    const_bits[name] = struct.pack("<f", fval)

    def _invalidate(var_name, expr_map, pending):
        for k in [k for k, v in expr_map.items() if k == var_name or var_name in v[3]]:
            del expr_map[k]
        for k in [k for k, v in pending.items() if v[2] == var_name or v[3] == var_name or var_name in v[4]]:
            del pending[k]

    expr_map = {}
    pending = {}
    replacements = {}
    removals = set()

    for i, line in enumerate(body):
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        if s.endswith(":;") or s.startswith(_HIP_SINCOS_CF_PREFIXES) or "{" in s or "}" in s:
            expr_map.clear()
            pending.clear()
            continue

        m = _HIP_SINCOS_TRIG_RE.match(s)
        if m:
            dst, kind, arg = m.groups()
            if dst in f32_vars and dst not in const_bits and arg in f32_vars:
                if arg in expr_map:
                    op, ka, kb, edeps = expr_map[arg]
                    arg_key = ("expr", op, ka, kb)
                    deps = edeps | {arg}
                elif arg in const_bits:
                    arg_key = ("const", const_bits[arg])
                    deps = frozenset()
                else:
                    arg_key = ("var", arg)
                    deps = frozenset((arg,))

                prev = pending.get(arg_key)
                if prev is not None:
                    other_idx, other_kind, other_dst, other_arg, _other_deps = prev
                    if other_kind != kind and dst != other_dst and dst != other_arg:
                        dst_pat = re.compile(rf"\b{re.escape(dst)}\b")
                        if not any(dst_pat.search(body[j]) for j in range(other_idx + 1, i)):
                            s_var, c_var = (other_dst, dst) if other_kind == "sin" else (dst, other_dst)
                            orig = body[other_idx]
                            pad = orig[: len(orig) - len(orig.lstrip())]
                            replacements[other_idx] = f"{pad}::sincosf({other_arg}, &{s_var}, &{c_var});"
                            removals.add(i)
                            del pending[arg_key]
                            _invalidate(dst, expr_map, pending)
                            continue

                _invalidate(dst, expr_map, pending)
                pending[arg_key] = (i, kind, dst, arg, deps)
                continue

        m = _HIP_SINCOS_BINOP_RE.match(s)
        if m:
            dst, op, a, b = m.groups()
            _invalidate(dst, expr_map, pending)
            if dst in f32_vars and dst not in const_bits and a in f32_vars and b in f32_vars and dst != a and dst != b:
                ka = ("const", const_bits[a]) if a in const_bits else ("var", a)
                kb = ("const", const_bits[b]) if b in const_bits else ("var", b)
                if op in ("mul", "add") and kb < ka:
                    ka, kb = kb, ka
                edeps = frozenset(x for x in (a, b) if x not in const_bits)
                expr_map[dst] = (op, ka, kb, edeps)
            continue

        m = _HIP_SINCOS_ASSIGN_RE.match(s)
        if m:
            w = m[1] or m[2]
            _invalidate(w, expr_map, pending)
        for w in _HIP_SINCOS_ADDR_RE.findall(s):
            _invalidate(w, expr_map, pending)

    if not replacements:
        return body
    return [replacements[i] if i in replacements else line for i, line in enumerate(body) if i not in removals]


def _apply_hip_wave_filter_compaction(adj, body: list[str], options: dict) -> list[str]:
    """Wave32 LDS filter compaction for 1D gfx1201 grid-stride loops with a pure filter prefix and heavy body.

    Transforms:
        for idx in range(tid, limit, stride):
            <pure filter>
            if skip: continue
            <heavy order-independent body>

    into a lockstep Wave32 refill loop that compacts passing indices into a small per-wave LDS queue
    (64 ints = 256 B per wave, zero __syncthreads) and executes the single copy of the heavy body at
    full Wave32 lane utilization. Dense waves where all active lanes pass bypass LDS completely.
    """
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or warp.config.verify_fp
        or options.get("verify_autograd_array_access")
        or warp.config.verify_autograd_array_access
        or adj.deterministic.enabled
        or adj.emits_adjoint()
        or adj.uses_grad_call
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.kernel_dim != 1
        or adj.get_total_required_shared() > 0
        or any(is_tile(v.type) or is_tile_stack(v.type) for v in adj.variables)
    ):
        return body

    # Require explicit `launch_bounds` so HIP guarantees `blockDim.x <= max_threads` at runtime
    # (prevents OOB on static `__shared__ wp_fc_q[64 * max_waves]`).
    if "launch_bounds" not in options:
        return body
    lb = options["launch_bounds"]
    max_threads = int(lb[0] if isinstance(lb, (tuple, list)) else lb)
    if max_threads < 32 or max_threads > 256 or (max_threads % 32) != 0:
        return body
    max_waves = max_threads // 32

    # Require a heavy loop body (either large body or large transitive callees) to justify compaction.
    seen_funcs: set = set()
    callee_lines = 0
    stack = list(adj.called_user_functions)
    while stack:
        fn = stack.pop()
        if fn in seen_funcs:
            continue
        seen_funcs.add(fn)
        fadj = getattr(fn, "adj", None)
        if fadj is not None and fadj.blocks:
            callee_lines += len(fadj.blocks[0].body_forward)
            stack.extend(fadj.called_user_functions)

    # Locate top-level `tid_var = builtin_tid1d();`, `start_for_0:;`, `end_for_0:;`.
    tid_re = re.compile(r"^(var_\d+) = builtin_tid1d\(\);$")
    rng_re = re.compile(r"^(var_\d+) = wp::range\((var_\w+), (var_\w+), (var_\w+)\);$")
    iter_cmp_re = re.compile(r"^if \(iter_cmp\((var_\d+)\) == 0\) goto end_for_0;$")
    iter_next_re = re.compile(r"^(var_\d+) = wp::iter_next\((var_\d+)\);$")
    lhs_re = re.compile(r"^(var_\d+)\s*=")
    var_tok_re = re.compile(r"\b(var_\d+)\b")

    tid_var = None
    tid_line = None
    start_for = None
    end_for = None
    for i, line in enumerate(body):
        s = line.strip()
        if tid_var is None:
            mt = tid_re.fullmatch(s)
            if mt:
                tid_var = mt[1]
                tid_line = i
        if s == "start_for_0:;":
            if start_for is not None:
                return body
            start_for = i
        elif s == "end_for_0:;":
            if end_for is not None:
                return body
            end_for = i

    if tid_var is None or start_for is None or end_for is None or not (tid_line < start_for < end_for):
        return body

    # Ensure nothing meaningful follows `end_for_0:;`.
    for i in range(end_for + 1, len(body)):
        s = body[i].strip()
        if s and not s.startswith("//") and not s.startswith("#line"):
            return body

    # Match `rng_var = wp::range(tid_var, lim_var, stride_var);` before `start_for_0:;`.
    rng_var = lim_var = stride_var = None
    for i in range(start_for - 1, tid_line, -1):
        s = body[i].strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        mr = rng_re.fullmatch(s)
        if mr and mr[2] == tid_var:
            rng_var, lim_var, stride_var = mr[1], mr[3], mr[4]
        break
    if rng_var is None:
        return body

    # Verify `lim_var` and `stride_var` are wave-uniform (do not transitively depend on `tid_var`)
    # and reject any early return or conditional branch between `tid_line` and `start_for`.
    tid_tainted = {tid_var}
    for i in range(tid_line + 1, start_for):
        s = body[i].strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        if re.search(r"\b(?:return|if)\b", s):
            return body
        ml = lhs_re.match(s)
        if ml and ml[1] != rng_var:
            rhs = s[ml.end() :]
            if any(tok in tid_tainted for tok in var_tok_re.findall(rhs)):
                tid_tainted.add(ml[1])
    if lim_var in tid_tainted or stride_var in tid_tainted:
        return body

    # Match `if (iter_cmp(rng_var) == 0) goto end_for_0;` and `idx_var = wp::iter_next(rng_var);`.
    idx_cmp = start_for + 1
    while idx_cmp < end_for and (not body[idx_cmp].strip() or body[idx_cmp].strip().startswith(("//", "#line"))):
        idx_cmp += 1
    mc = iter_cmp_re.fullmatch(body[idx_cmp].strip()) if idx_cmp < end_for else None
    if not mc or mc[1] != rng_var:
        return body

    idx_next = idx_cmp + 1
    while idx_next < end_for and (not body[idx_next].strip() or body[idx_next].strip().startswith(("//", "#line"))):
        idx_next += 1
    mn = iter_next_re.fullmatch(body[idx_next].strip()) if idx_next < end_for else None
    if not mn or mn[2] != rng_var:
        return body
    idx_var = mn[1]

    # Locate trailing `goto start_for_0;` right before `end_for_0:;`.
    back_goto = end_for - 1
    while back_goto > idx_next and (not body[back_goto].strip() or body[back_goto].strip().startswith(("//", "#line"))):
        back_goto -= 1
    if back_goto <= idx_next or body[back_goto].strip() != "goto start_for_0;":
        return body

    # Find first top-level `if (skip_var) { goto start_for_0; }` block.
    if_skip_re = re.compile(r"^if \((var_\d+)\) \{$")
    cont_start = cont_end = skip_var = None
    depth = 0
    for i in range(idx_next + 1, back_goto):
        s = body[i].strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        if depth == 0:
            ms = if_skip_re.fullmatch(s)
            if ms:
                j = i + 1
                while j < back_goto and (not body[j].strip() or body[j].strip().startswith(("//", "#line"))):
                    j += 1
                if j < back_goto and body[j].strip() == "goto start_for_0;":
                    k = j + 1
                    while k < back_goto and (not body[k].strip() or body[k].strip().startswith(("//", "#line"))):
                        k += 1
                    if k < back_goto and body[k].strip() == "}":
                        cont_start, cont_end, skip_var = i, k, ms[1]
                        break
        depth += s.count("{") - s.count("}")

    if cont_start is None or skip_var is None:
        return body

    filter_lines = body[idx_next + 1 : cont_start]
    heavy_lines = body[cont_end + 1 : back_goto]
    if not filter_lines or not heavy_lines:
        return body
    if callee_lines < 1000 and len(heavy_lines) < 200:
        return body

    # Verify filter_lines is pure & side-effect-free.
    callee_call_tokens = tuple(f"{fn.native_func}(" for fn in adj.called_user_functions)
    forbidden_filter = ("array_store(", "atomic_", "wp::store(", "__syncthreads", "tile_", "printf", "goto ", "return;")
    for line in filter_lines:
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        if any(tok in s for tok in forbidden_filter) or any(tok in s for tok in callee_call_tokens):
            return body

    # Verify heavy_lines has no barriers, returns, or jumps to start_for_0 / end_for_0.
    forbidden_heavy = ("__syncthreads", "tile_", "goto start_for_0;", "goto end_for_0;", "return;")
    for line in heavy_lines:
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        if any(tok in s for tok in forbidden_heavy):
            return body

    # Verify no loop-carried state: every var_N defined in the loop must be defined before its first use.
    loop_defined: set[str] = {idx_var}
    for line in filter_lines + heavy_lines:
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        ml = lhs_re.match(s)
        if ml:
            loop_defined.add(ml[1])

    seen_def: set[str] = {idx_var}
    for line in filter_lines + heavy_lines:
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        ml = lhs_re.match(s)
        rhs = s[ml.end() :] if ml else s
        for tok in var_tok_re.findall(rhs):
            if tok in loop_defined and tok not in seen_def:
                return body
        if ml:
            seen_def.add(ml[1])

    # Determine minimal prefix of filter_lines needed to materialize variables read by heavy_lines.
    heavy_uses: set[str] = set()
    for line in heavy_lines:
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        heavy_uses.update(var_tok_re.findall(s))
    heavy_uses.discard(idx_var)

    last_needed = -1
    depth = 0
    for i, line in enumerate(filter_lines):
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#line"):
            continue
        ml = lhs_re.match(s)
        if ml and ml[1] in heavy_uses:
            last_needed = i
        depth += s.count("{") - s.count("}")
    # Extend last_needed to close any open brace block if needed.
    if last_needed >= 0:
        d = 0
        for i in range(last_needed + 1):
            s = filter_lines[i].strip()
            if s and not s.startswith(("//", "#line")):
                d += s.count("{") - s.count("}")
        while d > 0 and last_needed + 1 < len(filter_lines):
            last_needed += 1
            s = filter_lines[last_needed].strip()
            if s and not s.startswith(("//", "#line")):
                d += s.count("{") - s.count("}")
        reload_lines = filter_lines[: last_needed + 1]
    else:
        reload_lines = []

    pad = body[start_for][: len(body[start_for]) - len(body[start_for].lstrip())]
    q_size = 64 * max_waves

    compacted = [
        f"{pad}__shared__ wp::int32 wp_fc_q[{q_size}];",
        f"{pad}const unsigned int wp_fc_max = __popc(static_cast<unsigned int>(__ballot(true)));",
        f"{pad}unsigned int wp_fc_cnt = 0u;",
        f"{pad}wp::int32 wp_fc_base = __builtin_amdgcn_readfirstlane({tid_var});",
        f"{pad}while ({stride_var} > 0) {{",
        f"{pad}    while (wp_fc_cnt < wp_fc_max && wp_fc_base < {lim_var}) {{",
        f"{pad}        const unsigned int wp_fc_lane = threadIdx.x & 31u;",
        f"{pad}        const wp::int32 wp_fc_idx = wp_fc_base + static_cast<wp::int32>(wp_fc_lane);",
        f"{pad}        wp_fc_base += {stride_var};",
        f"{pad}        bool wp_fc_pass = false;",
        f"{pad}        if (wp_fc_idx < {lim_var}) {{",
        f"{pad}            {idx_var} = wp_fc_idx;",
        *[f"        {l}" for l in filter_lines],
        f"{pad}            wp_fc_pass = !{skip_var};",
        f"{pad}        }}",
        f"{pad}        const unsigned int wp_fc_mask = static_cast<unsigned int>(__ballot(wp_fc_pass));",
        f"{pad}        const unsigned int wp_fc_npass = __popc(wp_fc_mask);",
        f"{pad}        if (wp_fc_pass) {{",
        f"{pad}            const unsigned int wp_fc_rank = __builtin_amdgcn_mbcnt_lo(wp_fc_mask, 0u);",
        f"{pad}            wp_fc_q[(threadIdx.x >> 5) * 64u + wp_fc_cnt + wp_fc_rank] = wp_fc_idx;",
        f"{pad}        }}",
        f"{pad}        wp_fc_cnt += wp_fc_npass;",
        f"{pad}    }}",
        f"{pad}    if (wp_fc_cnt == 0u) break;",
        f"{pad}    __builtin_amdgcn_wave_barrier();",
        f'{pad}    asm volatile("" ::: "memory");',
        f"{pad}    const unsigned int wp_fc_take = (wp_fc_cnt >= wp_fc_max) ? wp_fc_max : wp_fc_cnt;",
        f"{pad}    wp_fc_cnt -= wp_fc_take;",
        f"{pad}    const unsigned int wp_fc_lane2 = threadIdx.x & 31u;",
        f"{pad}    if (wp_fc_lane2 < wp_fc_take) {{",
        f"{pad}        {idx_var} = wp_fc_q[(threadIdx.x >> 5) * 64u + wp_fc_cnt + wp_fc_lane2];",
        *[f"    {l}" for l in reload_lines],
        *[f"    {l}" for l in heavy_lines],
        f"{pad}    }}",
        f"{pad}}}",
    ]

    return body[:start_for] + compacted + body[end_for + 1 :]


def _build_hip_wg_filter_compact_body(adj, forward_body: str, options: dict, block_dim: int = 128) -> str | None:
    """Workgroup-level LDS filter compaction for 1D non-grid-stride heavy gfx1201 kernels.

    Transforms a 1D kernel with a pure early-return filter prefix followed by a heavy body:
        tid = builtin_tid1d();
        <pure filter with early returns>
        <heavy order-independent body>

    into a block_dim=128 workgroup-compacted kernel that compacts passing threads' scalar
    live-outs across all waves in the workgroup into __shared__ memory, exits inactive waves
    immediately before the heavy body, and runs active waves at full Wave32 lane utilization.
    """
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or warp.config.verify_fp
        or options.get("verify_autograd_array_access")
        or warp.config.verify_autograd_array_access
        or adj.deterministic.enabled
        or adj.emits_adjoint()
        or adj.uses_grad_call
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.kernel_dim != 1
        or adj.get_total_required_shared() > 0
        or any(is_tile(v.type) or is_tile_stack(v.type) for v in adj.variables)
        or "threadIdx" in forward_body
        or "blockDim" in forward_body
        or "__syncthreads" in forward_body
    ):
        return None

    # Compute transitive callee line count and purity of called user functions.
    seen_funcs: set = set()
    callee_lines = 0
    stack = list(adj.called_user_functions)
    while stack:
        fn = stack.pop()
        if fn in seen_funcs:
            continue
        seen_funcs.add(fn)
        fadj = getattr(fn, "adj", None)
        if fadj is not None and fadj.blocks:
            callee_lines += len(fadj.blocks[0].body_forward)
            stack.extend(fadj.called_user_functions)

    lines = forward_body.splitlines()
    if len(lines) + callee_lines < 400:
        return None

    # Helper to determine whether a user @wp.func and all its transitive callees are side-effect-free.
    forbidden_side_effect = ("array_store(", "atomic_", "wp::store(", "__syncthreads", "tile_", "printf")
    pure_cache: dict = {}

    def _is_user_func_pure(fn, visiting: set) -> builtins.bool:
        if fn in pure_cache:
            return pure_cache[fn]
        if fn in visiting:
            return False
        fadj = getattr(fn, "adj", None)
        if fadj is None or not fadj.blocks:
            pure_cache[fn] = False
            return False
        visiting.add(fn)
        for bl in fadj.blocks:
            for ln in bl.body_forward:
                s = ln.strip()
                if not s or s.startswith(("//", "#line")):
                    continue
                if any(tok in s for tok in forbidden_side_effect):
                    visiting.remove(fn)
                    pure_cache[fn] = False
                    return False
        for sub in fadj.called_user_functions:
            if not _is_user_func_pure(sub, visiting):
                visiting.remove(fn)
                pure_cache[fn] = False
                return False
        visiting.remove(fn)
        pure_cache[fn] = True
        return True

    impure_callee_tokens = tuple(
        f"{fn.native_func}(" for fn in adj.called_user_functions if not _is_user_func_pure(fn, set())
    )

    tid_re = re.compile(r"^(var_\d+) = builtin_tid1d\(\);$")
    tid_var = None
    tid_line = None
    for i, line in enumerate(lines):
        mt = tid_re.fullmatch(line.strip())
        if mt:
            tid_var = mt[1]
            tid_line = i
            break
    if tid_var is None or tid_line is None:
        return None

    # Scan from tid_line + 1 for the last top-level early-return boundary before any side effect or loop.
    forbidden_prefix = forbidden_side_effect + ("goto ",)
    depth = 0
    split_idx = None
    saw_return = False
    for i in range(tid_line + 1, len(lines)):
        s = lines[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if any(tok in s for tok in forbidden_prefix) or any(tok in s for tok in impure_callee_tokens):
            break
        if s == "return;":
            saw_return = True
        depth += s.count("{") - s.count("}")
        if depth < 0:
            return None
        if depth == 0 and s == "}" and saw_return:
            split_idx = i + 1

    if split_idx is None or split_idx >= len(lines):
        return None

    decl_lines = lines[:tid_line]
    # Verify decl_lines contains only declarations/const/comments (no mutable non-const
    # assignments that would carry stale state across grid-stride refill iterations).
    for ln in decl_lines:
        s = ln.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if "=" in s and not s.startswith("const "):
            return None
    filter_lines = lines[tid_line:split_idx]
    heavy_lines = lines[split_idx:]
    heavy_text = "\n".join(heavy_lines)
    if not any(ln.strip() and not ln.strip().startswith(("//", "#line")) for ln in heavy_lines):
        return None
    if "builtin_tid" in heavy_text or "_idx" in heavy_text:
        return None

    # Task 1: Hoist a leading uniform bound check `if (tid_var >= bound_var) return;`
    # into `wp_wfc_limit = min(dim.size, max(0, bound_var))` so waves stop spinning
    # past the active element count (e.g., `ncollision_in[0]` vs `d.naconmax`).
    var_by_name = {v.emit(): v for v in adj.variables}
    arg_by_name = {a.emit(): a for a in adj.args}
    var_tok_re = re.compile(r"\b(var_\d+)\b")
    ge_re = re.compile(r"^(var_\d+) = \((var_\d+) >= (var_\w+)\);$")
    le_re = re.compile(r"^(var_\d+) = \((var_\w+) <= (var_\d+)\);$")
    hoist_bound_lines: list[str] = []
    hoist_bound_var: str | None = None
    _int_types = (builtins.int, int32, int64, uint32, uint64)
    _idx_scan = 1
    _uniform_prefix: list[str] = []
    while _idx_scan < len(filter_lines):
        _s = filter_lines[_idx_scan].strip()
        if not _s or _s.startswith(("//", "#line")):
            _uniform_prefix.append(filter_lines[_idx_scan])
            _idx_scan += 1
            continue
        _m_ge = ge_re.fullmatch(_s)
        _m_le = le_re.fullmatch(_s)
        _cmp_var = _bound_cand = None
        if _m_ge and _m_ge[2] == tid_var:
            _cmp_var, _bound_cand = _m_ge[1], _m_ge[3]
        elif _m_le and _m_le[3] == tid_var:
            _cmp_var, _bound_cand = _m_le[1], _m_le[2]
        if _cmp_var is not None and _bound_cand != tid_var:
            _bv = var_by_name.get(_bound_cand) or arg_by_name.get(_bound_cand)
            if _bv is not None and _bv.type in _int_types:
                # Expect `if (_cmp_var) { return; }` right after.
                _j = _idx_scan + 1
                while _j < len(filter_lines) and (
                    not filter_lines[_j].strip() or filter_lines[_j].strip().startswith(("//", "#line"))
                ):
                    _j += 1
                if _j < len(filter_lines) and filter_lines[_j].strip() == f"if ({_cmp_var}) {{":
                    _k = _j + 1
                    while _k < len(filter_lines) and (
                        not filter_lines[_k].strip() or filter_lines[_k].strip().startswith(("//", "#line"))
                    ):
                        _k += 1
                    if _k < len(filter_lines) and filter_lines[_k].strip() == "return;":
                        _m = _k + 1
                        while _m < len(filter_lines) and (
                            not filter_lines[_m].strip() or filter_lines[_m].strip().startswith(("//", "#line"))
                        ):
                            _m += 1
                        if _m < len(filter_lines) and filter_lines[_m].strip() == "}":
                            _rest_text = "\n".join(filter_lines[_m + 1 :]) + "\n" + heavy_text
                            if not re.search(rf"\b{re.escape(_cmp_var)}\b", _rest_text):
                                hoist_bound_lines = _uniform_prefix
                                hoist_bound_var = _bound_cand
                                filter_lines = [filter_lines[0], *filter_lines[_m + 1 :]]
            break
        # Still in leading uniform setup? Must be straight-line and not reference tid_var.
        if any(tok in _s for tok in ("{", "}", "if ", "return", "goto ")) or re.search(
            rf"\b{re.escape(tid_var)}\b", _s
        ):
            break
        _uniform_prefix.append(filter_lines[_idx_scan])
        _idx_scan += 1

    # Identify all non-constant variables from filter_lines that are read by heavy_lines.
    filter_vars = set(var_tok_re.findall("\n".join(filter_lines)))
    heavy_uses = set(var_tok_re.findall(heavy_text))

    live_out_vars = []  # list of (name, ctype, vec_len) where vec_len == 0 for scalar
    total_live_bytes = 0
    for name in sorted(filter_vars & heavy_uses, key=lambda x: int(x.split("_")[1])):
        v = var_by_name.get(name)
        if v is None:
            return None
        if v.constant is not None:
            continue
        if is_reference(v.type) or is_array(v.type):
            return None
        if warp._src.types.type_is_scalar(v.type) or v.type in (builtins.bool, builtins.int, builtins.float):
            if v.type in (builtins.bool, warp._src.types.bool):
                vbytes = 1
            elif v.type in (builtins.int, builtins.float):
                vbytes = 4
            else:
                vbytes = warp._src.types.type_size_in_bytes(v.type)
            total_live_bytes += vbytes
            live_out_vars.append((name, v.ctype(), 0))
        elif type_is_vector(v.type) and warp._src.types.type_is_scalar(v.type._wp_scalar_type_):
            vlen = int(v.type._length_)
            ebytes = warp._src.types.type_size_in_bytes(v.type._wp_scalar_type_)
            total_live_bytes += vlen * ebytes
            live_out_vars.append((name, Var.dtype_to_ctype(v.type._wp_scalar_type_), vlen))
        else:
            return None

    # Per-wave lockstep 64-entry LDS queue (ZERO __syncthreads):
    # Each Wave32 independently refills its 64-entry live-out queue until >= 32 passing items
    # are ready, then executes the heavy body at 32/32 full lane utilization.
    max_waves = block_dim // 32
    q_entries = 64 * max_waves
    if total_live_bytes * q_entries > 11264:
        return None

    rewritten_filter = []
    for ln in filter_lines:
        if ln.strip() == "return;":
            lead = ln[: len(ln) - len(ln.lstrip())]
            rewritten_filter.append(f"{lead}            {{ wp_wfc_pass = false; goto wp_wfc_filter_done; }}")
        else:
            rewritten_filter.append(f"            {ln}")

    rewritten_heavy = []
    for ln in heavy_lines:
        if ln.strip() == "return;":
            lead = ln[: len(ln) - len(ln.lstrip())]
            rewritten_heavy.append(f"{lead}        goto wp_wfc_heavy_done;")
        else:
            rewritten_heavy.append(f"        {ln}")

    pad = lines[tid_line][: len(lines[tid_line]) - len(lines[tid_line].lstrip())]
    smem_decls = []
    smem_stores = []
    smem_loads = []
    for name, ctype, vlen in live_out_vars:
        if vlen == 0:
            smem_decls.append(f"{pad}__shared__ {ctype} wp_wfc_{name}[{q_entries}];")
            smem_stores.append(f"{pad}                    wp_wfc_{name}[wp_wfc_slot] = {name};")
            smem_loads.append(f"{pad}        {name} = wp_wfc_{name}[wp_wfc_rslot];")
        else:
            for k in range(vlen):
                smem_decls.append(f"{pad}__shared__ {ctype} wp_wfc_{name}_{k}[{q_entries}];")
                smem_stores.append(f"{pad}                    wp_wfc_{name}_{k}[wp_wfc_slot] = {name}[{k}];")
                smem_loads.append(f"{pad}        {name}[{k}] = wp_wfc_{name}_{k}[wp_wfc_rslot];")

    limit_lines: list[str] = []
    if hoist_bound_var is not None:
        limit_lines.extend(hoist_bound_lines)
        limit_lines.append(
            f"{pad}const size_t wp_wfc_limit = ({hoist_bound_var} <= static_cast<decltype({hoist_bound_var})>(0)) ? static_cast<size_t>(0) : ((static_cast<size_t>({hoist_bound_var}) < dim.size) ? static_cast<size_t>({hoist_bound_var}) : dim.size);"
        )
    else:
        limit_lines.append(f"{pad}const size_t wp_wfc_limit = dim.size;")

    compacted = [
        *decl_lines,
        *smem_decls,
        *limit_lines,
        f"{pad}const unsigned int wp_wfc_lane = threadIdx.x & 31u;",
        f"{pad}const unsigned int wp_wfc_wave = threadIdx.x >> 5;",
        f"{pad}const size_t wp_wfc_blk = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x);",
        f"{pad}size_t wp_wfc_base = wp_wfc_blk * static_cast<size_t>(blockDim.x) + static_cast<size_t>(wp_wfc_wave << 5);",
        f"{pad}const size_t wp_wfc_stride = static_cast<size_t>(gridDim.z) * static_cast<size_t>(gridDim.y) * static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);",
        f"{pad}unsigned int wp_wfc_cnt = 0u;",
        f"{pad}while (true) {{",
        f"{pad}    while (wp_wfc_cnt < 32u && wp_wfc_base < wp_wfc_limit) {{",
        f"{pad}        const size_t _idx = wp_wfc_base + static_cast<size_t>(wp_wfc_lane);",
        f"{pad}        wp_wfc_base += wp_wfc_stride;",
        f"{pad}        bool wp_wfc_pass = (_idx < wp_wfc_limit);",
        f"{pad}        if (wp_wfc_pass) {{",
        *rewritten_filter,
        f"{pad}        }}",
        f"{pad}    wp_wfc_filter_done:;",
        f"{pad}        const unsigned int wp_wfc_mask = static_cast<unsigned int>(__ballot(wp_wfc_pass));",
        f"{pad}        const unsigned int wp_wfc_npass = __popc(wp_wfc_mask);",
        f"{pad}        if (wp_wfc_npass > 0u) {{",
        f"{pad}            if (wp_wfc_pass) {{",
        f"{pad}                const unsigned int wp_wfc_slot = (wp_wfc_wave << 6) + wp_wfc_cnt + __builtin_amdgcn_mbcnt_lo(wp_wfc_mask, 0u);",
        *smem_stores,
        f"{pad}            }}",
        f"{pad}            wp_wfc_cnt += wp_wfc_npass;",
        f"{pad}        }}",
        f"{pad}    }}",
        f"{pad}    if (wp_wfc_cnt == 0u) break;",
        f"{pad}    __builtin_amdgcn_wave_barrier();",
        f'{pad}    asm volatile("" ::: "memory");',
        f"{pad}    const unsigned int wp_wfc_take = (wp_wfc_cnt >= 32u) ? 32u : wp_wfc_cnt;",
        f"{pad}    wp_wfc_cnt -= wp_wfc_take;",
        f"{pad}    if (wp_wfc_lane < wp_wfc_take) {{",
        f"{pad}        const unsigned int wp_wfc_rslot = (wp_wfc_wave << 6) + wp_wfc_cnt + wp_wfc_lane;",
        *smem_loads,
        *rewritten_heavy,
        f"{pad}    }}",
        f"{pad}wp_wfc_heavy_done:;",
        f"{pad}}}",
    ]
    return "\n".join(compacted) + "\n"


def codegen_func_forward(
    adj,
    func_type="kernel",
    device="cpu",
    grid_stride=False,
    group_scalar=False,
    read_motion=False,
    lds_wrapper_out=None,
    hip_host_disjoint=False,
    kernel_options=None,
):
    if device == "cpu":
        indent = 4
    elif device == "cuda":
        if func_type == "kernel":
            indent = 8
        else:
            indent = 4
    else:
        raise ValueError(f"Device {device} not supported for codegen")

    indent_block = " " * indent

    lines = []

    # argument vars
    if device == "cpu" and func_type == "kernel":
        lines += ["//---------\n"]
        lines += ["// argument vars\n"]

        for var in adj.args:
            lines += [f"{var.ctype()} {var.emit()} = _wp_args->{var.label};\n"]

    # primal vars
    lines += ["//---------\n"]
    lines += ["// primal vars\n"]

    for var in adj.variables:
        if var in adj.hip_elided_indices:
            continue
        if var in adj.hip_factor_rows:
            lines += [f"{'int' if var.type.dtype == int32 else 'float'} {var.emit()}[27];\n"]
        elif var in adj.hip_register_indices:
            lines += [f"auto {var.emit()} = wp::tile_register<wp::int32, {var.type.shape[0]}>();\n"]
        elif is_tile(var.type):
            lines += [f"{var.ctype()} {var.emit()} = {var.type.cinit(requires_grad=False)};\n"]
        elif is_tile_stack(var.type):
            lines += [f"{var.ctype()} {var.emit()} = {var.type.cinit()};\n"]
        elif isinstance(var.type, fixedarray):
            lines += [f"{var.ctype()} {var.emit()}{{wp::no_init_t{{}}}};\n"]
        elif var.constant is None:
            lines += [f"{var.ctype()} {var.emit()};\n"]
        else:
            lines += [f"const {var.ctype()} {var.emit()} = {constant_str(var.constant)};\n"]

        if line_directive := adj.get_line_directive(lines[-1], var.relative_lineno):
            lines.insert(-1, f"{line_directive}\n")

    # forward pass
    lines += ["//---------\n"]
    lines += ["// forward\n"]

    body = adj.blocks[0].body_forward
    if device == "cuda":
        if read_motion and adj.hip_scalar_calls:
            from warp._src.hip_read_motion import forward_body, sink_branch_loads  # noqa: PLC0415

            body = forward_body(adj, body, func_type == "kernel")
            body = sink_branch_loads(adj, body, func_type == "kernel")
        if func_type == "kernel" and not adj.builder_options.get("enable_backward"):
            from warp._src.hip_branch_loop_opt import (  # noqa: PLC0415
                apply_loop_quat_reuse,
                apply_small_table_lds,
            )

            body = apply_loop_quat_reuse(adj, body, adj.builder_options, host_disjoint=hip_host_disjoint)
            from warp._src.hip_cjac_licm import apply_cjac_licm  # noqa: PLC0415

            body = apply_cjac_licm(adj, body, adj.builder_options)
            if lds_wrapper_out is not None:
                body, lds_begin, lds_end = apply_small_table_lds(
                    adj, body, adj.builder_options, has_layout_wrapper=bool(lds_wrapper_out[0])
                )
                if lds_begin:
                    lds_wrapper_out[:] = [lds_begin, lds_end]
        if func_type == "kernel" and not grid_stride and (lds_wrapper_out is None or not lds_wrapper_out[0]):
            body = _apply_hip_wave_filter_compaction(adj, body, kernel_options or adj.builder_options)

    for f in body:
        if group_scalar and f.strip() == adj.hip_tid_statement[0]:
            f = f.replace(*adj.hip_tid_statement)
        if grid_stride and func_type == "kernel" and device == "cuda" and f.lstrip().startswith("return;"):
            lines += [f.replace("return;", "continue;") + "\n"]
        else:
            lines += [f + "\n"]

    return "".join(l.lstrip() if l.lstrip().startswith("#line") else indent_block + l for l in lines)


def codegen_func_reverse(adj, func_type="kernel", device="cpu", grid_stride=False):
    if adj.slot_augassign_error is not None:
        raise WarpCodegenError(adj.slot_augassign_error)

    if device == "cpu":
        indent = 4
    elif device == "cuda":
        if func_type == "kernel":
            indent = 8
        else:
            indent = 4
    else:
        raise ValueError(f"Device {device} not supported for codegen")

    indent_block = " " * indent

    lines = []

    # argument vars
    if device == "cpu" and func_type == "kernel":
        lines += ["//---------\n"]
        lines += ["// argument vars\n"]

        for var in adj.args:
            lines += [f"{var.ctype()} {var.emit()} = _wp_args->{var.label};\n"]

        for var in adj.args:
            lines += [f"{var.ctype()} {var.emit_adj()} = _wp_adj_args->{var.label};\n"]

    # primal vars
    lines += ["//---------\n"]
    lines += ["// primal vars\n"]

    for var in adj.variables:
        if is_tile(var.type):
            lines += [f"{var.ctype()} {var.emit()} = {var.type.cinit(requires_grad=True)};\n"]
        elif is_tile_stack(var.type):
            lines += [f"{var.ctype()} {var.emit()} = {var.type.cinit()};\n"]
        elif isinstance(var.type, fixedarray):
            lines += [f"{var.ctype()} {var.emit()}{{wp::no_init_t{{}}}};\n"]
        elif var.constant is None:
            lines += [f"{var.ctype()} {var.emit()};\n"]
        else:
            lines += [f"const {var.ctype()} {var.emit()} = {constant_str(var.constant)};\n"]

        if line_directive := adj.get_line_directive(lines[-1], var.relative_lineno):
            lines.insert(-1, f"{line_directive}\n")

    # dual vars
    lines += ["//---------\n"]
    lines += ["// dual vars\n"]

    for var in adj.variables:
        name = var.emit_adj()
        ctype = var.ctype(value_type=True)

        if is_tile(var.type):
            if var.type.storage == "register":
                lines += [
                    f"{var.type.ctype()} {name}{{}};\n"
                ]  # reverse mode tiles alias the forward vars since shared tiles store both primal/dual vars together
            elif var.type.storage == "shared":
                lines += [
                    f"{var.type.ctype()}& {name} = {var.emit()};\n"
                ]  # reverse mode tiles alias the forward vars since shared tiles store both primal/dual vars together
        elif is_tile_stack(var.type):
            # Adjoint pointers are intentionally uninitialized -- all adj_tile_stack_* stubs are empty no-ops.
            lines += [f"{var.ctype()} {name};\n"]
        else:
            lines += [f"{ctype} {name} = {{}};\n"]

        if line_directive := adj.get_line_directive(lines[-1], var.relative_lineno):
            lines.insert(-1, f"{line_directive}\n")

    # forward pass
    lines += ["//---------\n"]
    lines += ["// forward\n"]

    for f in adj.blocks[0].body_replay:
        lines += [f + "\n"]

    # reverse pass
    lines += ["//---------\n"]
    lines += ["// reverse\n"]

    for l in reversed(adj.blocks[0].body_reverse):
        lines += [l + "\n"]

    if grid_stride and device == "cuda" and func_type == "kernel":
        lines += ["continue;\n"]
    else:
        lines += ["return;\n"]

    return "".join(l.lstrip() if l.lstrip().startswith("#line") else indent_block + l for l in lines)


_HIP_LOCAL_BVH_OPT_CACHE: dict[tuple[int, int], builtins.bool] = {}


def _hip_scalar_block_independent(adj) -> builtins.bool:
    """Reject block-sensitive builtins and opaque calls before resizing a launch."""
    calls = getattr(adj, "hip_scalar_calls", None)
    return calls is not None and all(
        op is not None and op != "block_dim" and not op.startswith("tile_") for op in calls
    )


def _uses_mesh_ray_query(adj) -> builtins.bool:
    """Include calls through user functions when choosing ray traversal launch bounds."""
    pending = [adj]
    seen = set()
    while pending:
        cur = pending.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        calls = getattr(cur, "hip_scalar_calls", None)
        if calls and ("mesh_query_ray" in calls or "mesh_query_ray_anyhit" in calls):
            return True
        pending.extend(getattr(fn, "adj", None) for fn in cur.called_user_functions)
    return False


def _module_prefers_local_bvh_stack(module, options, adj=None) -> builtins.bool:
    """Return True on gfx1201 release builds when BVH traversal should use a local
    stack (register stack_top + private stack) instead of the 32*block_dim*4B LDS
    stack, to avoid cutting CU occupancy when block_dim > 64 or the compiling module
    already has other LDS pressure (tiles, explicit shared memory, or large local
    vectors that LLVM promotes to LDS)."""
    if options is None:
        return False
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if arch != "gfx1201" or options.get("mode", "release") != "release" or options.get("verify_fp"):
        return False
    block_dim = int(options.get("block_dim", 256) or 256)
    if block_dim <= 32:
        return False
    if block_dim > 64:
        return True
    key = (id(options), block_dim)
    if _HIP_LOCAL_BVH_OPT_CACHE.get(key):
        return True
    from warp._src.hip_tendon_wave import large_local_vec_bytes  # noqa: PLC0415

    adjs = []
    if adj is not None:
        seen_adjs = set()
        stack_adjs = [adj]
        while stack_adjs:
            cur = stack_adjs.pop()
            if id(cur) in seen_adjs:
                continue
            seen_adjs.add(id(cur))
            adjs.append(cur)
            for sub in getattr(cur, "called_user_functions", ()):
                s_adj = getattr(sub, "adj", None)
                if s_adj is not None and id(s_adj) not in seen_adjs:
                    stack_adjs.append(s_adj)
    if module is not None:
        for k in getattr(module, "kernels", {}).values():
            if getattr(k, "adj", None) is not None:
                adjs.append(k.adj)
        for f in getattr(module, "functions", {}).values():
            if getattr(f, "adj", None) is not None:
                adjs.append(f.adj)
            for ov in getattr(f, "overloads", ()):
                if getattr(ov, "adj", None) is not None:
                    adjs.append(ov.adj)
    for f_adj in adjs:
        if (
            f_adj.get_total_required_shared() > 0
            or any(is_tile(v.type) or is_tile_stack(v.type) for v in getattr(f_adj, "variables", ()))
            or large_local_vec_bytes(f_adj, min_elem_bytes=64) >= 192
        ):
            if len(_HIP_LOCAL_BVH_OPT_CACHE) > 64:
                _HIP_LOCAL_BVH_OPT_CACHE.clear()
            _HIP_LOCAL_BVH_OPT_CACHE[key] = True
            return True
    return False


_LOCAL_BVH_QUERY_RE = re.compile(r"\bwp::bvh_query_(ray|aabb|capsule|sphere)\(")


def _rewrite_local_bvh_query(code: str) -> str:
    if "wp::bvh_query_" not in code:
        return code
    code = code.replace("wp::bvh_query_t", "wp::bvh_query_local_t")
    code = _LOCAL_BVH_QUERY_RE.sub(r"wp::bvh_query_\1_local(", code)
    if "wp::bvh_query_ray_local(" not in code:
        return code
    return _split_ray_stack(code, local=True)


def _split_ray_stack(code: str, *, local: builtins.bool) -> str:
    """Separate nonescaping query storage from its cursor on gfx1201."""
    suffix = "_local" if local else ""
    lines = code.split("\n")
    # Split only a ray initialized once and passed exclusively to ray_next.
    # Copied or escaping queries must retain their independently owned stack.
    uses = {}
    for i, line in enumerate(lines):
        for name in re.findall(r"\bvar_\d+\b", line.partition("//")[0]):
            uses.setdefault(name, []).append(i)
    for d, line in enumerate(lines):
        decl = re.fullmatch(rf"(\s*)wp::bvh_query{suffix}_t (var_\d+);", line)
        if decl is None:
            continue
        indent, name = decl.groups()
        refs = uses[name]
        if len(refs) < 3 or refs[0] != d or len(set(refs)) != len(refs):
            continue
        init = re.fullmatch(rf"(\s*){name} = wp::bvh_query_ray{suffix}\(([^;]*)\);", lines[refs[1]])
        if init is None or not all(
            re.fullmatch(rf"\s*var_\d+ = wp::bvh_query_ray_next\({name}, [^;]+\);", lines[i]) for i in refs[2:]
        ):
            continue
        if not local:
            pad, args = init.groups()
            lines[d] = (
                f"{indent}int {name}_tail[wp::bvh_query_short_ray_t::tail_size];\n"
                f"{indent}wp::bvh_query_short_ray_t {name};"
            )
            lines[refs[1]] = f"{pad}{name} = wp::bvh_query_short_ray({args});\n{pad}{name}.tail = {name}_tail;"
            continue
        lines[d] = ("\n" + indent).join((
            f"{indent}wp::bvh_query_ray_stack_t {name}_store;",
            f"wp::bvh_query_ray_cursor_t {name}{{}};",
        ))
        pad, args = init.groups()
        lines[refs[1]] = ("\n" + pad).join((
            f"{pad}{name}.ray_stack_nodes = {name}_store.nodes;",
            f"{name}.ray_stack_t = {name}_store.distances;",
            f"wp::bvh_query_ray_init_packed({name}, {args});",
        ))
    return "\n".join(lines)


_HIP_ATOMIC_NORET_RE = re.compile(
    r"^(\s*)wp_hip_atomic_add_(?:f32|vec|mat)_noret\(&wp::index\((var_\w+),\s*(var_\w+)\),\s*(var_\w+)\);\s*$"
)
_HIP_PURE_ASSIGN_RE = re.compile(r"^\s*(var_\w+)\s*=\s*([^;]+);\s*$")
_HIP_PURE_FORBIDDEN = (
    "wp::load",
    "wp::address",
    "array_store",
    "atomic_",
    "wp::store",
    "wp::index(",
    "__syncthreads",
    "wp::tile_",
    "printf",
    "goto ",
    "{",
    "}",
)


def _optimize_bvh_query_loops_hip(code: str) -> str:
    """Fold ternary bvh_query_aabb root selection and hoist loop-invariant filter-list range loads."""
    if "wp::bvh_query_aabb(" not in code:
        return code

    # 1. Fold if (c) { q1 = bvh_query_aabb(id, lo, hi, r1); } else { q2 = bvh_query_aabb(id, lo, hi, r2); } q = where(c, q1, q2);
    q_fold_re = re.compile(
        r"(?P<ind>[ \t]*)if\s*\(\s*(?P<c>var_\d+)\s*\)\s*\{\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<q1>var_\d+)\s*=\s*wp::bvh_query_aabb\(\s*(?P<id>var_\w+)\s*,\s*(?P<lo>var_\d+)\s*,\s*(?P<hi>var_\d+)\s*,\s*(?P<r1>var_\d+)\s*\);\n"
        r"[ \t]*\}\n"
        r"[ \t]*else\s*\{\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<q2>var_\d+)\s*=\s*wp::bvh_query_aabb\(\s*(?P=id)\s*,\s*(?P=lo)\s*,\s*(?P=hi)\s*,\s*(?P<r2>var_\d+)\s*\);\n"
        r"[ \t]*\}\n"
        r"[ \t]*(?P<q>var_\d+)\s*=\s*wp::where\(\s*(?P=c)\s*,\s*(?P=q1)\s*,\s*(?P=q2)\s*\);",
        re.DOTALL,
    )
    code = q_fold_re.sub(
        lambda m: (
            f"{m.group('ind')}{m.group('q')} = wp::bvh_query_aabb("
            f"{m.group('id')}, {m.group('lo')}, {m.group('hi')}, "
            f"({m.group('c')} ? {m.group('r1')} : {m.group('r2')}));"
        ),
        code,
    )

    # 2. Hoist loop-invariant filter-list offset & min/max endpoint loads out of bvh_query_next while loops.
    fl_re = re.compile(
        r"(?P<ind>[ \t]*)(?P<lbl>start_while_\d+):;\n"
        r"[ \t]*(?P<qcond>var_\d+)\s*=\s*wp::bvh_query_next\([^\n]+\);\n"
        r"[ \t]*if\s*\(\s*\(\s*(?P=qcond)\s*\)\s*==\s*false\s*\)\s*goto\s+(?P<endlbl>end_while_\d+);\n"
        r"(?P<pre>(?:(?!(?:start_while_|end_while_)).)*?)"
        r"(?P<fl_block>"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<fl_copy>var_\d+)\s*=\s*wp::copy\(\s*(?P<fl_arr>var_\w+)\s*\);\n"
        r"[ \t]*if\s*\(\s*(?P=fl_copy)\s*\)\s*\{\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P<off_arr>var_\w+)\s*,\s*(?P<tid_v>var_\d+)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<fl_s>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<tp1>var_\d+)\s*=\s*wp::add\(\s*(?P=tid_v)\s*,\s*(?P<one_a>var_\d+)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P=off_arr)\s*,\s*(?P=tp1)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<fl_e>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<has_fl>var_\d+)\s*=\s*\(\s*(?P=fl_e)\s*>\s*(?P=fl_s)\s*\);\n"
        r"[ \t]*if\s*\(\s*(?P=has_fl)\s*\)\s*\{\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P=fl_arr)\s*,\s*(?P=fl_s)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<fval>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<em1>var_\d+)\s*=\s*wp::sub\(\s*(?P=fl_e)\s*,\s*(?P<one_b>var_\d+)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P=fl_arr)\s*,\s*(?P=em1)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<lval>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r")",
        re.DOTALL,
    )

    def _hoist_fl(m: re.Match) -> str:
        tid_v = m.group("tid_v")
        fl_arr = m.group("fl_arr")
        off_arr = m.group("off_arr")
        fl_s = m.group("fl_s")
        fl_e = m.group("fl_e")
        has_fl = m.group("has_fl")
        fval = m.group("fval")
        lval = m.group("lval")
        fl_copy = m.group("fl_copy")
        pre = m.group("pre")
        if f"wp::assign({tid_v}," in pre or f"{tid_v} =" in pre:
            return m.group(0)
        hoist = (
            f"            {fl_copy} = wp::copy({fl_arr});\n"
            f"            {has_fl} = false;\n"
            f"            if ({fl_copy}) {{\n"
            f"                {fl_s} = {off_arr}.data[{tid_v}];\n"
            f"                {fl_e} = {off_arr}.data[{tid_v} + 1];\n"
            f"                {has_fl} = ({fl_e} > {fl_s});\n"
            f"                if ({has_fl}) {{\n"
            f"                    {fval} = {fl_arr}.data[{fl_s}];\n"
            f"                    {lval} = {fl_arr}.data[{fl_e} - 1];\n"
            f"                }}\n"
            f"            }}\n"
        )
        # Replace the inner fl_block header with just `if (fl_copy) { if (has_fl) {`
        inner_header = f"                if ({fl_copy}) {{\n                    if ({has_fl}) {{\n"
        full = m.group(0)
        fl_start_off = m.start("fl_block") - m.start(0)
        fl_end_off = m.end("fl_block") - m.start(0)
        return hoist + full[:fl_start_off] + inner_header + full[fl_end_off:]

    return fl_re.sub(_hoist_fl, code)


def _hoist_loop_invariant_color_filter_hip(code: str) -> str:
    """Hoist loop-invariant 2-endpoint tag/color filter and register-accumulate its atomics."""
    if "start_while_" not in code or "wp_hip_atomic_add_slots_noret(" not in code:
        return code

    pat = re.compile(
        r"(?P<indent>[ \t]*)(?P<lbl>start_while_\d+):;\n"
        r"[ \t]*(?P<cond_v>var_\d+)\s*=\s*\(\s*(?P<ctr>var_\d+)\s*<\s*(?P<cnt>var_\d+)\s*\);\n"
        r"[ \t]*if\s*\(\s*\(\s*(?P=cond_v)\s*\)\s*==\s*false\s*\)\s*goto\s+(?P<endlbl>end_while_\d+);\n"
        r"(?P<pre_e2>(?:(?!(?:start_while_|end_while_)).)*?)"
        r"[ \t]*(?P<ne1_v>var_\d+)\s*=\s*\(\s*(?P<e1>var_\d+)\s*!=\s*(?P<m1a>var_\d+)\s*\);\n"
        r"[ \t]*(?P<g_v>var_\d+)\s*=\s*(?P=ne1_v);\n"
        r"[ \t]*if\s*\(\s*(?P=g_v)\s*\)\s*\{\n"
        r"[ \t]*(?P<ne2_v>var_\d+)\s*=\s*\(\s*(?P<e2>var_\d+)\s*!=\s*(?P<m1b>var_\d+)\s*\);\n"
        r"[ \t]*(?P=g_v)\s*=\s*(?P=g_v)\s*&&\s*(?P=ne2_v);\n"
        r"[ \t]*\}\n"
        r"[ \t]*if\s*\(\s*(?P=g_v)\s*\)\s*\{\n"
        r"(?P<hoist_loads>"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P<idx_arr>var_\w+)\s*,\s*(?P=e1)\s*,\s*var_\d+\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<v1>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P=idx_arr)\s*,\s*(?P=e1)\s*,\s*var_\d+\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<v2>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P<col_arr>var_\w+)\s*,\s*(?P=v1)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<c1>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*var_\d+\s*=\s*wp::address\(\s*(?P=col_arr)\s*,\s*(?P=v2)\s*\);\n"
        r"[ \t]*var_\d+\s*=\s*wp::load\([^;\n]+\);\n"
        r"[ \t]*(?P<c2>var_\d+)\s*=\s*wp::copy\(var_\d+\);\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"[ \t]*(?P<eq1>var_\d+)\s*=\s*\(\s*(?P=c1)\s*==\s*(?P<tgt>var_\w+)\s*\);\n"
        r"[ \t]*(?P<or_v>var_\d+)\s*=\s*(?P=eq1);\n"
        r"[ \t]*if\s*\(\s*!(?P=or_v)\s*\)\s*\{\n"
        r"[ \t]*(?P<eq2>var_\d+)\s*=\s*\(\s*(?P=c2)\s*==\s*(?P=tgt)\s*\);\n"
        r"[ \t]*(?P=or_v)\s*=\s*(?P=or_v)\s*\|\|\s*(?P=eq2);\n"
        r"[ \t]*\}\n"
        r")"
        r"[ \t]*if\s*\(\s*(?P=or_v)\s*\)\s*\{\n"
        r"(?P<inner>(?:(?!(?:start_while_|end_while_)).)*?)"
        r"[ \t]*\}\n"
        r"[ \t]*\}\n"
        r"(?P<inc>(?:[ \t]*//[^\n]*\n)*[ \t]*var_\d+\s*=\s*wp::add\(\s*(?P=ctr)\s*,\s*var_\d+\s*\);\n[ \t]*wp::assign\(\s*(?P=ctr)\s*,\s*var_\d+\s*\);\n)"
        r"[ \t]*goto\s+(?P=lbl);\n"
        r"[ \t]*(?P=endlbl):;",
        re.DOTALL,
    )

    def _repl(m: re.Match) -> str:
        e1 = m.group("e1")
        e2 = m.group("e2")
        m1a = m.group("m1a")
        m1b = m.group("m1b")
        ctr = m.group("ctr")
        cnt = m.group("cnt")
        lbl = m.group("lbl")
        endlbl = m.group("endlbl")
        cond_v = m.group("cond_v")
        or_v = m.group("or_v")
        v1 = m.group("v1")
        v2 = m.group("v2")
        inner = m.group("inner")

        # Verify e1 is not modified inside the loop.
        if f"wp::assign({e1}," in inner or f"{e1} =" in inner:
            return m.group(0)

        # Check if inner ends with two loop-invariant atomic_add_slots_noret on v1 and v2.
        slot_re = re.compile(
            r"wp_hip_atomic_add_slots_noret\(\s*(?P<idx>var_\d+)\s*,\s*"
            r"wp_hip_make_atomic_slot\(&wp::index\((?P<a0>var_\w+),\s*(?P=idx)\),\s*(?P<val0>var_\d+)\),\s*"
            r"wp_hip_make_atomic_slot\(&wp::index\((?P<a1>var_\w+),\s*(?P=idx)\),\s*(?P<val1>var_\d+)\)\s*\);"
        )
        slot_matches = list(slot_re.finditer(inner))
        acc_decls = ""
        acc_flush = ""
        new_inner = inner
        if (
            len(slot_matches) == 2
            and slot_matches[0].group("idx") == v1
            and slot_matches[1].group("idx") == v2
        ):
            sm0, sm1 = slot_matches[0], slot_matches[1]
            a0_0, a1_0, f0, h0 = sm0.group("a0"), sm0.group("a1"), sm0.group("val0"), sm0.group("val1")
            a0_1, a1_1, f1, h1 = sm1.group("a0"), sm1.group("a1"), sm1.group("val0"), sm1.group("val1")
            acc_decls = (
                f"            decltype({f0}) _wp_acc_f0(0.0f); decltype({h0}) _wp_acc_h0(0.0f); bool _wp_hit0 = false;\n"
                f"            decltype({f1}) _wp_acc_f1(0.0f); decltype({h1}) _wp_acc_h1(0.0f); bool _wp_hit1 = false;\n"
            )
            new_inner = new_inner.replace(
                sm0.group(0),
                f"_wp_acc_f0 += {f0}; _wp_acc_h0 += {h0}; _wp_hit0 = true;",
                1,
            ).replace(
                sm1.group(0),
                f"_wp_acc_f1 += {f1}; _wp_acc_h1 += {h1}; _wp_hit1 = true;",
                1,
            )
            acc_flush = (
                f"            if (_wp_hit0) {{ wp_hip_atomic_add_slots_noret({v1}, "
                f"wp_hip_make_atomic_slot(&wp::index({a0_0}, {v1}), _wp_acc_f0), "
                f"wp_hip_make_atomic_slot(&wp::index({a1_0}, {v1}), _wp_acc_h0)); }}\n"
                f"            if (_wp_hit1) {{ wp_hip_atomic_add_slots_noret({v2}, "
                f"wp_hip_make_atomic_slot(&wp::index({a0_1}, {v2}), _wp_acc_f1), "
                f"wp_hip_make_atomic_slot(&wp::index({a1_1}, {v2}), _wp_acc_h1)); }}\n"
            )

        return (
            f"        if ({ctr} < {cnt} && {e1} != {m1a}) {{\n"
            f"{m.group('hoist_loads')}"
            f"            if ({or_v}) {{\n"
            f"{acc_decls}"
            f"                {lbl}:;\n"
            f"                {cond_v} = ({ctr} < {cnt});\n"
            f"                if (({cond_v}) == false) goto {endlbl};\n"
            f"{m.group('pre_e2')}"
            f"                if ({e2} != {m1b}) {{\n"
            f"{new_inner}"
            f"                }}\n"
            f"{m.group('inc')}"
            f"                goto {lbl};\n"
            f"                {endlbl}:;\n"
            f"{acc_flush}"
            f"            }}\n"
            f"        }}"
        )

    return pat.sub(_repl, code)


def _coalesce_shared_idx_hip_atomics(code: str) -> str:
    """Coalesce consecutive 1D `wp_hip_atomic_add_*_noret` calls sharing the same index."""
    if os.environ.get("WARP_HIP_COALESCE_SHARED_IDX_ATOMICS", "1") != "1":
        return code
    if "wp_hip_atomic_add_" not in code:
        return code

    lines = code.splitlines(keepends=True)
    out: list[str] = []
    n = len(lines)
    i = 0
    changed = False

    while i < n:
        m = _HIP_ATOMIC_NORET_RE.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue

        indent_str, arr0, idx_var, val0 = m.group(1), m.group(2), m.group(3), m.group(4)
        calls: list[tuple[str, str]] = [(arr0, val0)]
        hoisted: list[str] = []
        pending: list[str] = []
        j = i + 1
        last_call_end = j

        while j < n:
            ln = lines[j]
            s = ln.strip()
            if not s or s.startswith(("//", "#line")):
                pending.append(ln)
                j += 1
                continue
            mj = _HIP_ATOMIC_NORET_RE.match(ln)
            if mj and mj.group(3) == idx_var:
                hoisted.extend(pending)
                pending.clear()
                calls.append((mj.group(2), mj.group(4)))
                j += 1
                last_call_end = j
                continue
            mp = _HIP_PURE_ASSIGN_RE.match(ln)
            if mp and mp.group(1) != idx_var and not any(tok in mp.group(2) for tok in _HIP_PURE_FORBIDDEN):
                pending.append(ln)
                j += 1
                continue
            break

        if len(calls) >= 2:
            changed = True
            out.extend(hoisted)
            for start in range(0, len(calls), 5):
                chunk = calls[start : start + 5]
                if len(chunk) == 1:
                    a0, v0 = chunk[0]
                    out.append(
                        f"{indent_str}wp_hip_atomic_add_slots_noret({idx_var}, "
                        f"wp_hip_make_atomic_slot(&wp::index({a0}, {idx_var}), {v0}));\n"
                    )
                else:
                    slots = ", ".join(
                        f"wp_hip_make_atomic_slot(&wp::index({a}, {idx_var}), {v})" for a, v in chunk
                    )
                    out.append(f"{indent_str}wp_hip_atomic_add_slots_noret({idx_var}, {slots});\n")
            i = last_call_end
        else:
            out.append(lines[i])
            i += 1

    return "".join(out) if changed else code


_WG_CONST_ZERO_RE = re.compile(r"^\s*const\s+wp::(?:int32|int64|uint32)\s+(var_\w+)\s*=\s*0[uUlL]*;\s*$")
_WG_TID_RE = re.compile(r"^\s*(var_\w+)\s*=\s*builtin_tid1d\(\);\s*$")
_WG_FIELD_ADDR_RE = re.compile(r"^\s*(var_\w+)\s*=\s*&\(\((var_\w+)\)\.(\w+)\);\s*$")
_WG_LOAD_PLAIN_RE = re.compile(r"^\s*(var_\w+)\s*=\s*wp::load\((var_\w+)\);\s*$")
_WG_ADDR_1D_RE = re.compile(r"^\s*(var_\w+)\s*=\s*wp::address\((var_\w+),\s*(var_\w+)\);\s*$")
_WG_LOAD_ARR_RE = re.compile(r"^\s*(var_\w+)\s*=\s*wp::load\((var_\w+)(?:,\s*[^)]+)?\);\s*$")
_WG_COPY_RE = re.compile(r"^\s*(var_\w+)\s*=\s*wp::copy\((var_\w+)\);\s*$")
_WG_MIN_RE = re.compile(r"^\s*(var_\w+)\s*=\s*wp::min\((var_\w+),\s*(var_\w+)\);\s*$")
_WG_CMP_GE_RE = re.compile(r"^\s*(var_\w+)\s*=\s*\((var_\w+)\s*>=\s*(var_\w+)\);\s*$")
_WG_CMP_LE_RE = re.compile(r"^\s*(var_\w+)\s*=\s*\((var_\w+)\s*<=\s*(var_\w+)\);\s*$")
_WG_CMP_LT_RE = re.compile(r"^\s*(var_\w+)\s*=\s*\((var_\w+)\s*<\s*(var_\w+)\);\s*$")
_WG_CMP_GT_RE = re.compile(r"^\s*(var_\w+)\s*=\s*\((var_\w+)\s*>\s*(var_\w+)\);\s*$")
_WG_IF_RE = re.compile(r"^\s*if\s*\((var_\w+)\)\s*\{\s*$")
_WG_START_WHILE_RE = re.compile(r"^\s*start_while_(\d+):;\s*$")
_WG_WHILE_EXIT_RE = re.compile(r"^\s*if\s*\(\((var_\w+)\)\s*==\s*false\)\s*goto\s+end_while_(\d+);\s*$")
_WG_STOP_TOKS = ("array_store(", "atomic_", "wp::store(", "__syncthreads", "wp::tile_", "printf", "goto ", "start_for_")


def _maybe_inject_1d_wg_early_exit(adj, body: str, grid_stride: bool = False) -> str:
    """Inject a wave-uniform SGPR workgroup early-exit for dynamic-count 1D kernels.

    When a 1D kernel has a pure early guard `if (tid >= count_arr[0]) return;`
    (or `if (tid < count_arr[0]) { <entire body> }`), emits an SGPR-only check
    `if (blockIdx.x * blockDim.x >= readfirstlane(count_arr.data[0])) return;`
    at kernel entry to immediately retire inactive workgroups in over-provisioned
    dynamic-count grids.
    """
    if os.environ.get("WARP_HIP_NOGS_WG_EARLY_EXIT", "1") != "1":
        return body
    if getattr(adj, "kernel_dim", 1) != 1 or "__syncthreads" in body or "wp::tile_" in body:
        return body

    int_1d_arr_params: set[str] = set()
    struct_int_1d_fields: dict[tuple[str, str], tuple[str, str]] = {}
    for arg in getattr(adj, "args", ()):
        pname = f"var_{arg.label}"
        if (
            matches_array_class(arg.type, array)
            and arg.type.ndim == 1
            and arg.type.dtype in (int32, int64, uint32)
        ):
            int_1d_arr_params.add(pname)
        elif isinstance(arg.type, Struct):
            for fname, fvar in arg.type.vars.items():
                if (
                    matches_array_class(fvar.type, array)
                    and fvar.type.ndim == 1
                    and fvar.type.dtype in (int32, int64, uint32)
                ):
                    struct_int_1d_fields[(pname, fname)] = (f"{pname}.{fname}", pname)

    if not int_1d_arr_params and not struct_int_1d_fields:
        return body

    lines = body.splitlines()
    sep_indices = [idx for idx, ln in enumerate(lines) if ln.strip() == "//---------"]
    if len(sep_indices) < 2:
        return body
    decl_lines = lines[sep_indices[0] + 1 : sep_indices[1]]
    exec_lines = lines[sep_indices[1] + 1 :]

    const_zero_vars: set[str] = set()
    for ln in decl_lines:
        mz = _WG_CONST_ZERO_RE.match(ln)
        if mz:
            const_zero_vars.add(mz.group(1))
    if not const_zero_vars:
        return body

    tid_vars: set[str] = set()
    field_ptrs: dict[str, tuple[str, str]] = {}
    arr_aliases: dict[str, tuple[str, str]] = {p: (p, p) for p in int_1d_arr_params}
    addr_zero: dict[str, tuple[str, str]] = {}
    count_loads: dict[str, tuple[str, str]] = {}
    ge_conds: dict[str, tuple[str, str]] = {}
    lt_conds: dict[str, tuple[str, str]] = {}

    found: tuple[str, str] | None = None
    n_exec = len(exec_lines)
    exit_stmt = "continue;" if grid_stride else "return;"

    for i, ln in enumerate(exec_lines):
        s = ln.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if any(tok in s for tok in _WG_STOP_TOKS):
            break
        if m := _WG_TID_RE.match(ln):
            tid_vars.add(m.group(1))
            continue
        if m := _WG_FIELD_ADDR_RE.match(ln):
            key = (m.group(2), m.group(3))
            if key in struct_int_1d_fields:
                field_ptrs[m.group(1)] = struct_int_1d_fields[key]
            continue
        if m := _WG_LOAD_PLAIN_RE.match(ln):
            if m.group(2) in field_ptrs:
                arr_aliases[m.group(1)] = field_ptrs[m.group(2)]
            elif m.group(2) in addr_zero:
                count_loads[m.group(1)] = addr_zero[m.group(2)]
            continue
        if m := _WG_ADDR_1D_RE.match(ln):
            if m.group(2) in arr_aliases and m.group(3) in const_zero_vars:
                addr_zero[m.group(1)] = arr_aliases[m.group(2)]
            continue
        if m := _WG_LOAD_ARR_RE.match(ln):
            if m.group(2) in addr_zero:
                count_loads[m.group(1)] = addr_zero[m.group(2)]
            continue
        if m := _WG_COPY_RE.match(ln):
            if m.group(2) in tid_vars:
                tid_vars.add(m.group(1))
            if m.group(2) in count_loads:
                count_loads[m.group(1)] = count_loads[m.group(2)]
            continue
        if m := _WG_MIN_RE.match(ln):
            if m.group(2) in count_loads:
                count_loads[m.group(1)] = count_loads[m.group(2)]
            elif m.group(3) in count_loads:
                count_loads[m.group(1)] = count_loads[m.group(3)]
            continue
        if m := _WG_CMP_GE_RE.match(ln):
            if m.group(2) in tid_vars and m.group(3) in count_loads:
                ge_conds[m.group(1)] = count_loads[m.group(3)]
            continue
        if m := _WG_CMP_LE_RE.match(ln):
            if m.group(2) in count_loads and m.group(3) in tid_vars:
                ge_conds[m.group(1)] = count_loads[m.group(2)]
            continue
        if m := _WG_CMP_LT_RE.match(ln):
            if m.group(2) in tid_vars and m.group(3) in count_loads:
                lt_conds[m.group(1)] = count_loads[m.group(3)]
            continue
        if m := _WG_CMP_GT_RE.match(ln):
            if m.group(2) in count_loads and m.group(3) in tid_vars:
                lt_conds[m.group(1)] = count_loads[m.group(2)]
            continue
        if m := _WG_START_WHILE_RE.match(ln):
            wid = m.group(1)
            # Match `while (tid < count)` where `end_while_<wid>:;` is the final statement.
            k = i + 1
            while k < n_exec and (not exec_lines[k].strip() or exec_lines[k].strip().startswith(("//", "#line"))):
                k += 1
            cvar = None
            cand = None
            if k < n_exec:
                if mc := _WG_CMP_LT_RE.match(exec_lines[k]):
                    if mc.group(2) in tid_vars and mc.group(3) in count_loads:
                        cvar, cand = mc.group(1), count_loads[mc.group(3)]
                elif mc := _WG_CMP_GT_RE.match(exec_lines[k]):
                    if mc.group(2) in count_loads and mc.group(3) in tid_vars:
                        cvar, cand = mc.group(1), count_loads[mc.group(2)]
            if cvar is not None and cand is not None:
                k += 1
                while k < n_exec and (not exec_lines[k].strip() or exec_lines[k].strip().startswith(("//", "#line"))):
                    k += 1
                if k < n_exec:
                    me = _WG_WHILE_EXIT_RE.match(exec_lines[k])
                    if me and me.group(1) == cvar and me.group(2) == wid:
                        end_label = f"end_while_{wid}:;"
                        # Verify `end_while_<wid>:;` is the final non-comment line of exec_lines.
                        last_idx = n_exec - 1
                        while last_idx > k and (
                            not exec_lines[last_idx].strip()
                            or exec_lines[last_idx].strip().startswith(("//", "#line"))
                        ):
                            last_idx -= 1
                        if last_idx > k and exec_lines[last_idx].strip() == end_label:
                            found = cand
            break
        if m := _WG_IF_RE.match(ln):
            cvar = m.group(1)
            if cvar in ge_conds:
                # Verify body is purely `return;` (or `continue;` for grid_stride) then `}`.
                k = i + 1
                while k < n_exec and (not exec_lines[k].strip() or exec_lines[k].strip().startswith(("//", "#line"))):
                    k += 1
                if k < n_exec and exec_lines[k].strip() == exit_stmt:
                    k += 1
                    while k < n_exec and (not exec_lines[k].strip() or exec_lines[k].strip().startswith(("//", "#line"))):
                        k += 1
                    if k < n_exec and exec_lines[k].strip() == "}":
                        found = ge_conds[cvar]
            elif cvar in lt_conds:
                # Verify matching `}` is the final executable statement of the kernel.
                depth = 1
                k = i + 1
                while k < n_exec and depth > 0:
                    sk = exec_lines[k].strip()
                    depth += sk.count("{") - sk.count("}")
                    k += 1
                if depth == 0:
                    rest = [
                        exec_lines[r].strip()
                        for r in range(k, n_exec)
                        if exec_lines[r].strip() and not exec_lines[r].strip().startswith(("//", "#line"))
                    ]
                    if not rest:
                        found = lt_conds[cvar]
            break
        if "{" in s or "}" in s:
            break

    if found is None:
        return body

    arr_expr, root_param = found
    if grid_stride and (f"array_store({root_param}" in body or f"atomic_add({root_param}" in body):
        return body

    guard = (
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__)\n"
        f"    if (({arr_expr}).data != nullptr && ({arr_expr}).shape[0] > 0) {{\n"
        f"        if (static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x) >= "
        f"static_cast<long long>(__builtin_amdgcn_readfirstlane(({arr_expr}).data[0]))) return;\n"
        f"    }}\n"
        "#endif\n"
    )
    return guard + body


def codegen_func(
    adj,
    c_func_name: str,
    device="cpu",
    options=None,
    forward_only=False,
    reverse_only=False,
    inline_hint=None,
):
    if options is None:
        options = {}

    # The hint covers the adjoint too: keeping a large @wp.func out of line is pointless if the
    # adjoint generated from it is still inlined everywhere.
    inline_attr = _INLINE_ATTRS.get(inline_hint, "")

    # Build line directive for function definition (subtract 1 to account for 1-indexing of AST line numbers)
    # This is used as a catch-all C-to-Python source line mapping for any code that does not have
    # a direct mapping to a Python source line.
    func_line_directive = ""
    if line_directive := adj.get_line_directive("", adj.fun_def_lineno - 1):
        func_line_directive = f"{line_directive}\n"

    # forward header
    if adj.return_var is not None and len(adj.return_var) == 1:
        return_type = adj.return_var[0].ctype()
    else:
        return_type = "void"

    has_multiple_outputs = adj.return_var is not None and len(adj.return_var) != 1

    forward_args = []
    reverse_args = []

    # Tile parameters are emitted as C++ template parameters so that the
    # same @wp.func can accept tiles with any storage type (register or
    # shared) without requiring separate overloads.  The Python-level tile
    # annotation (e.g. wp.tile[float, M, N]) defaults to
    # register storage, but at the call site the tile may actually live in
    # shared memory.  By generating ``template<typename tile_t>`` instead
    # of the concrete ``tile_register_t<...>`` type, C++ template argument
    # deduction resolves the correct storage type automatically.
    #
    # Tile parameters are passed by non-const reference (not by value)
    # for two reasons: (1) owning shared tiles (tile_shared_t with
    # Owner=true) cannot be copied (static_assert in copy constructor),
    # and (2) adjoint built-ins like adj_tile_sum() expect non-const
    # Tile& parameters.
    #
    # This is a semantic change for register tiles, which were previously
    # passed by value.  The difference is observable for in-place tile
    # operations (e.g., a += b where both are tiles), which mutate the
    # parameter directly.  Simple rebinding (a = expr) creates a new C++
    # variable: for register tiles this is a full value copy, for shared
    # tiles a non-owning handle to the same shared memory (element-level
    # writes through either variable affect the same data).
    # The pass-by-reference behavior for in-place ops is intentional:
    # it matches the Python semantics where augmented assignment on a
    # mutable object modifies it in place.
    template_params = []

    # codegen body before building forward_args so we can detect non-mutated params
    forward_body = codegen_func_forward(adj, func_type="function", device=device, read_motion=not adj.emits_adjoint())
    if (
        device == "cuda"
        and getattr(adj, "hip_blocked_cholesky_lds", None) is not None
        and not adj.emits_adjoint()
        and not adj.used_by_backward_kernel
        and not adj.force_adjoint_codegen
    ):
        from warp._src.hip_blocked_cholesky import emit_fast_path  # noqa: PLC0415

        forward_body = emit_fast_path(adj.hip_blocked_cholesky_lds, adj) + forward_body

    arch = str(options.get("output_arch", "")).partition(":")[0]
    hip_const_ref_ok = (
        device == "cuda"
        and arch == "gfx1201"
        and not adj.custom_reverse_mode
        and getattr(adj, "hip_blocked_cholesky_lds", None) is None
        and not any(f.native_snippet is not None for f in adj.called_user_functions)
        and not any(is_reference(p.type) for f in adj.called_user_functions for p in f.adj.args)
    )

    # forward args
    for i, arg in enumerate(adj.args):
        if warp._src.types.is_warp_function_annotation(arg.type):
            continue
        if is_tile(arg.type) or is_tile_stack(arg.type):
            tname = f"tile_{arg.label}"
            template_params.append(tname)
            s = f"{tname}& {arg.emit()}"
            fwd_s = s
        else:
            s = f"{arg.ctype()} {arg.emit()}"
            fwd_s = s
            if (
                hip_const_ref_ok
                and not is_reference(arg.type)
                and (matches_array_class(arg.type, array) or isinstance(arg.type, Struct))
            ):
                pname = arg.emit()
                ep = re.escape(pname)
                mutated = bool(
                    re.search(rf"\b{ep}(?:\.\w+|\[\w+\])*\s*(?:[+\-*/%&|^]?=(?!=)|\+\+|--)", forward_body)
                    or re.search(rf"wp::(?:assign|\w+_inplace|atomic_\w+)\s*(?:<[^>]*>)?\s*\(\s*{ep}\b", forward_body)
                    or re.search(rf"wp::tile_\w+[^;]*\b{ep}\b", forward_body)
                )
                struct_field_ptrs = []
                if not mutated:
                    if isinstance(arg.type, Struct):
                        field_addr_pat = rf"&\(\({ep}\)\.\w+\)"
                        check_body = re.sub(field_addr_pat, "", forward_body)
                        if re.search(rf"&\s*\(*\s*{ep}\b", check_body):
                            mutated = True
                        else:
                            struct_field_ptrs = re.findall(rf"\b(var_\d+)\s*=\s*{field_addr_pat};", forward_body)
                            for ptr_var in set(struct_field_ptrs):
                                # Every non-decl/non-init use of ptr_var must be a pure wp::load(ptr_var).
                                for line in forward_body.splitlines():
                                    if re.search(rf"\b{ptr_var}\b", line):
                                        s_line = line.strip()
                                        if (
                                            s_line.endswith(f"* {ptr_var};")
                                            or re.fullmatch(rf"{ptr_var}\s*=\s*{field_addr_pat};", s_line)
                                            or re.search(rf"wp::load\(\s*{ptr_var}\s*(?:,|\))", s_line)
                                        ):
                                            continue
                                        mutated = True
                                        break
                                if mutated:
                                    break
                    elif re.search(rf"&\s*\(*\s*{ep}\b", forward_body):
                        mutated = True
                if not mutated:
                    fwd_s = f"const {arg.ctype()}& {pname}"
                    if struct_field_ptrs:
                        forward_body = forward_body.replace(
                            f"&(({pname}).", f"&((const_cast<{arg.ctype()}&>({pname}))."
                        )
        forward_args.append(fwd_s)
        if not adj.custom_reverse_mode or i < adj.custom_reverse_num_input_args:
            reverse_args.append(s)
    det_args = adj.deterministic.function_args()
    forward_args.extend(det_args)
    reverse_args.extend(det_args)
    if has_multiple_outputs:
        for i, arg in enumerate(adj.return_var):
            forward_args.append(arg.ctype() + " & ret_" + str(i))
            reverse_args.append(arg.ctype() + " & ret_" + str(i))

    # reverse args
    for i, arg in enumerate(adj.args):
        if warp._src.types.is_warp_function_annotation(arg.type):
            continue
        if adj.custom_reverse_mode and i >= adj.custom_reverse_num_input_args:
            break
        # indexed array gradients are regular arrays
        if matches_array_class(arg.type, indexedarray):
            _arg = Var(arg.label, array(dtype=arg.type.dtype, ndim=arg.type.ndim))
            reverse_args.append(_arg.ctype() + " & adj_" + arg.label)
        elif is_tile(arg.type) or is_tile_stack(arg.type):
            tname = f"tile_{arg.label}"
            reverse_args.append(f"{tname} & adj_{arg.label}")
        elif is_reference(arg.type):
            reverse_args.append(arg.ctype() + " adj_" + arg.label)
        else:
            reverse_args.append(arg.ctype() + " & adj_" + arg.label)
    if has_multiple_outputs:
        for i, arg in enumerate(adj.return_var):
            reverse_args.append(arg.ctype() + " & adj_ret_" + str(i))
    elif return_type != "void":
        reverse_args.append(return_type + " & adj_ret")
    # custom output reverse args (user-declared)
    if adj.custom_reverse_mode:
        for arg in adj.args[adj.custom_reverse_num_input_args :]:
            if is_tile(arg.type) or is_tile_stack(arg.type):
                tname = f"tile_{arg.label}"
                reverse_args.append(f"{tname} & {arg.emit()}")
            elif is_reference(arg.type):
                reverse_args.append(f"{arg.ctype()} {arg.emit()}")
            else:
                reverse_args.append(f"{arg.ctype()} & {arg.emit()}")

    # build template prefix for functions with tile parameters
    template_prefix = ""
    if template_params:
        template_prefix = "template<" + ", ".join(f"typename {t}" for t in template_params) + ">\n"

    if device == "cpu":
        forward_template = cpu_forward_function_template
        reverse_template = cpu_reverse_function_template
    elif device == "cuda":
        forward_template = cuda_forward_function_template
        reverse_template = cuda_reverse_function_template
    else:
        raise ValueError(f"Device {device} is not supported")

    s = ""
    if not adj.skip_forward_codegen and not reverse_only:
        if (
            device == "cuda"
            and arch == "gfx1201"
            and options.get("mode", "release") == "release"
            and not options.get("verify_fp")
            and not adj.emits_adjoint()
            and not adj.used_by_backward_kernel
            and not adj.force_adjoint_codegen
            and not template_params
        ):
            from warp._src.hip_cold_branch_split import maybe_outline_heavy_func_tail  # noqa: PLC0415

            outlined = maybe_outline_heavy_func_tail(
                c_func_name, return_type, forward_args, forward_body, adj=adj
            )
            if outlined is not None:
                s += outlined[0]
                forward_body = outlined[1]
            if "wp::bvh_query_" in forward_body and _module_prefers_local_bvh_stack(
                getattr(adj, "module", None), options, adj=adj
            ):
                forward_body = _rewrite_local_bvh_query(forward_body)
                forward_args = [_rewrite_local_bvh_query(a) for a in forward_args]
            elif "wp::bvh_query_ray(" in forward_body and options.get("block_dim") == 64:
                forward_body = _split_ray_stack(forward_body, local=False)
            if not adj.deterministic.enabled:
                if "wp::normalize(" in forward_body:
                    forward_body = forward_body.replace("wp::normalize(", "wp_hip_fast_normalize(")
                if "wp::atan2(" in forward_body:
                    forward_body = forward_body.replace("wp::atan2(", "wp_hip_fast_atan2(")
                if "wp::closest_point_edge_edge(" in forward_body:
                    forward_body = forward_body.replace(
                        "wp::closest_point_edge_edge(", "wp_hip_fast_closest_point_edge_edge("
                    )
                if "wp::div(" in forward_body and "tile_" not in forward_body:
                    forward_body = forward_body.replace("wp::div(", "wp_hip_fast_div(")
            forward_body = _coalesce_shared_idx_hip_atomics(forward_body)
        s += template_prefix + forward_template.format(
            name=c_func_name,
            return_type=return_type,
            inline_attr=inline_attr,
            forward_args=indent(forward_args),
            forward_body=forward_body,
            filename=adj.filename,
            lineno=adj.fun_lineno,
            line_directive=func_line_directive,
        )
        if (
            device == "cuda"
            and arch == "gfx1201"
            and options.get("mode", "release") == "release"
            and not options.get("verify_fp")
            and not adj.emits_adjoint()
            and not adj.used_by_backward_kernel
            and not adj.force_adjoint_codegen
            and not template_params
        ):
            from warp._src.hip_tendon_wave import (  # noqa: PLC0415
                maybe_emit_lds_atomic_func_sibling,
                maybe_emit_lds_dirty_func_sibling,
            )

            s += maybe_emit_lds_atomic_func_sibling(
                adj, c_func_name, return_type, forward_args, forward_body
            )
            s += maybe_emit_lds_dirty_func_sibling(
                adj, c_func_name, return_type, forward_args, forward_body
            )
        if (
            device == "cuda"
            and getattr(adj, "hip_blocked_cholesky_lds", None) is not None
            and adj.hip_blocked_cholesky_lds.kind == "augmented"
            and not adj.emits_adjoint()
            and not adj.used_by_backward_kernel
            and not adj.force_adjoint_codegen
        ):
            from warp._src.hip_cholesky_sideband import emit_sideband_helper  # noqa: PLC0415

            s += emit_sideband_helper(
                adj.hip_blocked_cholesky_lds, adj, c_func_name, return_type, indent(forward_args)
            )

    if not adj.skip_reverse_codegen and not forward_only:
        if adj.custom_reverse_mode:
            reverse_body = "\t// user-defined adjoint code\n" + forward_body
        else:
            # Generate adjoint code if:
            # - the function is used by a backward-enabled kernel, OR
            # - force_adjoint_codegen is True (set by warp.grad() to ensure adjoint exists)
            # Note: Functions using warp.grad() won't have their adjoints called anyway
            # (the reverse call is skipped in add_call), so we can skip generating them.
            if adj.emits_adjoint():
                reverse_body = codegen_func_reverse(adj, func_type="function", device=device)
            else:
                reverse_body = "\t// reverse mode disabled (no backward-enabled kernel depends on this function)\n"
        s += template_prefix + reverse_template.format(
            name=c_func_name,
            return_type=return_type,
            inline_attr=inline_attr,
            reverse_args=indent(reverse_args),
            forward_body=forward_body,
            reverse_body=reverse_body,
            filename=adj.filename,
            lineno=adj.fun_lineno,
            line_directive=func_line_directive,
        )

    return s


def codegen_snippet(adj, name, snippet, adj_snippet, replay_snippet, forward_only=False, reverse_only=False):
    if adj.return_var is not None and len(adj.return_var) == 1:
        return_type = adj.return_var[0].ctype()
    else:
        return_type = "void"

    forward_args = []
    reverse_args = []
    forward_ref_aliases = []
    reverse_ref_aliases = []

    # Tile parameters use C++ template parameters (matching codegen_func)
    # so that the same @wp.func_native can accept tiles with any storage
    # type (register or shared).  They are passed by non-const reference
    # for the same reasons as @wp.func: owning shared tiles cannot be
    # copied, and adjoint built-ins expect non-const Tile& parameters.
    template_params = []

    # forward args
    for _i, arg in enumerate(adj.args):
        if is_tile(arg.type):
            tname = f"tile_{arg.label}"
            template_params.append(tname)
            s = f"{tname}& {arg.emit().replace('var_', '')}"
        elif is_reference(arg.type):
            label = arg.emit().replace("var_", "")
            internal = f"_wp_ref_{label}"
            s = f"{arg.ctype()} {internal}"
            forward_ref_aliases.append(f"    {Var.type_to_ctype(arg.type.value_type)}& {label} = *{internal};\n")
            reverse_ref_aliases.append(f"    {Var.type_to_ctype(arg.type.value_type)}& {label} = *{internal};\n")
        else:
            s = f"{arg.ctype()} {arg.emit().replace('var_', '')}"
        forward_args.append(s)
        reverse_args.append(s)

    # reverse args
    for _i, arg in enumerate(adj.args):
        if matches_array_class(arg.type, indexedarray):
            _arg = Var(arg.label, array(dtype=arg.type.dtype, ndim=arg.type.ndim))
            reverse_args.append(_arg.ctype() + " & adj_" + arg.label)
        elif is_tile(arg.type):
            reverse_args.append(f"tile_{arg.label} & adj_{arg.label}")
        elif is_reference(arg.type):
            internal = f"_wp_ref_adj_{arg.label}"
            reverse_args.append(f"{arg.ctype()} {internal}")
            reverse_ref_aliases.append(
                f"    {Var.type_to_ctype(arg.type.value_type)}& adj_{arg.label} = *{internal};\n"
            )
        else:
            reverse_args.append(arg.ctype() + " & adj_" + arg.label)
    if return_type != "void":
        reverse_args.append(return_type + " & adj_ret")

    # build template prefix for snippets with tile parameters
    template_prefix = ""
    if template_params:
        template_prefix = "template<" + ", ".join(f"typename {t}" for t in template_params) + ">\n"

    forward_ref_aliases_str = "".join(forward_ref_aliases)
    reverse_ref_aliases_str = "".join(reverse_ref_aliases)

    forward_template = cuda_forward_function_template
    replay_template = cuda_forward_function_template
    reverse_template = cuda_reverse_function_template

    # @wp.func_native takes no inline hint, but the template slot still has to be filled.
    inline_attr = ""

    s = ""

    # Pass 1: Forward and replay (both are "forward-like" functions)
    if not reverse_only:
        s += template_prefix + forward_template.format(
            name=name,
            return_type=return_type,
            inline_attr=inline_attr,
            forward_args=indent(forward_args),
            forward_body=forward_ref_aliases_str + snippet,
            filename=adj.filename,
            lineno=adj.fun_lineno,
            line_directive="",
        )

        if replay_snippet is not None:
            s += template_prefix + replay_template.format(
                name="replay_" + name,
                return_type=return_type,
                inline_attr=inline_attr,
                forward_args=indent(forward_args),
                forward_body=forward_ref_aliases_str + replay_snippet,
                filename=adj.filename,
                lineno=adj.fun_lineno,
                line_directive="",
            )

    # Pass 2: Reverse/adjoint only
    if not forward_only:
        if adj_snippet:
            reverse_body = reverse_ref_aliases_str + adj_snippet
        else:
            reverse_body = reverse_ref_aliases_str

        s += template_prefix + reverse_template.format(
            name=name,
            return_type=return_type,
            inline_attr=inline_attr,
            reverse_args=indent(reverse_args),
            forward_body=snippet,
            reverse_body=reverse_body,
            filename=adj.filename,
            lineno=adj.fun_lineno,
            line_directive="",
        )

    return s


def resolve_grid_stride(kernel_options: dict, default_grid_stride: builtins.bool) -> builtins.bool:
    """Resolve a kernel's effective ``grid_stride``: an explicit ``@wp.kernel(grid_stride=...)`` choice in
    ``kernel_options`` wins, otherwise the kernel inherits the resolved ``default_grid_stride``.
    """
    # ``bool`` is shadowed by ``warp.bool`` in this module's namespace; use ``builtins.bool`` so this
    # returns a Python bool (callers cache and compare it as one), not a Warp scalar.
    explicit = kernel_options.get("grid_stride")
    return builtins.bool(default_grid_stride if explicit is None else explicit)


def codegen_kernel(kernel, device, options, hip_forward_param_roles=None):
    # Update the module's options with the ones defined on the kernel, if any.
    options = options | kernel.options

    adj = kernel.adj

    args_struct = ""
    if device == "cpu":
        args_struct = f"struct wp_args_{kernel.get_mangled_name()} {{\n"
        for i in adj.args:
            args_struct += f"    {i.ctype()} {i.label};\n"
        args_struct += "};\n"

    # Build line directive for function definition (subtract 1 to account for 1-indexing of AST line numbers)
    # This is used as a catch-all C-to-Python source line mapping for any code that does not have
    # a direct mapping to a Python source line.
    func_line_directive = ""
    if line_directive := adj.get_line_directive("", adj.fun_def_lineno - 1):
        func_line_directive = f"{line_directive}\n"

    entry_point_abi = kernel.options.get("entry_point_abi", "warp")
    if entry_point_abi not in ("warp", "external_constant_params"):
        raise WarpCodegenError(
            f"entry_point_abi for kernel '{kernel.key}' must be 'warp' or 'external_constant_params', got {entry_point_abi!r}"
        )
    if entry_point_abi == "external_constant_params" and device != "cuda":
        raise WarpCodegenError(
            f"Kernel '{kernel.key}' uses entry_point_abi='external_constant_params', which is not supported "
            f"by the {device.upper()} backend."
        )

    is_external_constant_params_entry = device == "cuda" and entry_point_abi == "external_constant_params"
    if is_external_constant_params_entry and options["enable_backward"]:
        raise WarpCodegenError(
            f"Kernel '{kernel.key}' with entry_point_abi='external_constant_params' does not support backward "
            "code generation; set enable_backward=False."
        )

    if is_external_constant_params_entry and adj.det_meta is not None and adj.det_meta.needs_deterministic:
        raise WarpCodegenError(
            f"Kernel '{kernel.key}' with entry_point_abi='external_constant_params' does not support "
            "deterministic lowering."
        )

    if is_external_constant_params_entry and _uses_tid_call(adj):
        raise WarpCodegenError(
            f"Kernel '{kernel.key}' with entry_point_abi='external_constant_params' cannot use wp.tid(); "
            "the external entry point does not define dim or _idx."
        )
    if is_external_constant_params_entry and adj.get_total_required_shared():
        raise WarpCodegenError(
            f"Kernel '{kernel.key}' with entry_point_abi='external_constant_params' cannot use shared-memory tiles; "
            "external entry-point runtimes such as OptiX do not accept Warp's shared-memory allocator."
        )

    cpu_linear_contiguous = False
    if device == "cpu":
        cpu_linear_contiguous = cpu_linear_contiguous_specialization_candidate(adj, options["block_dim"])
        template_forward = cpu_kernel_template_forward
        template_backward = cpu_kernel_template_backward
    elif is_external_constant_params_entry:
        template_forward = cuda_external_constant_params_kernel_template_forward
        template_backward = ""
    elif device == "cuda":
        if kernel.grid_stride:
            template_forward = cuda_kernel_template_forward_grid_stride
            template_backward = cuda_kernel_template_backward_grid_stride
        else:
            template_forward = cuda_kernel_template_forward
            template_backward = cuda_kernel_template_backward
    else:
        raise ValueError(f"Device {device} is not supported")

    template = ""
    template_fmt_args = {
        "name": kernel.get_mangled_name(),
        "forward_name": cuda_kernel_forward_name(kernel) if device == "cuda" else kernel.get_mangled_name(),
        "backward_name": cuda_kernel_backward_name(kernel) if device == "cuda" else kernel.get_mangled_name(),
        "launch_ndim": kernel.adj.kernel_dim,
        "constant_params_alias": "",
    }

    if device == "cuda" and kernel.grid_stride:
        arch = str(options.get("output_arch", "")).partition(":")[0]
        layout_begin, layout_end = "", ""
        if (
            arch in ("gfx1036", "gfx1201")
            and adj.kernel_dim == 2
            and not is_external_constant_params_entry
            and options.get("mode", "release") == "release"
            and not adj.get_total_required_shared()
            and not any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)
        ):
            layout_begin, layout_end = hip_broadcast_layout(adj)
        template_fmt_args.update(layout_begin=layout_begin, layout_end=layout_end)
        # Default grid-stride kernels often execute only one visit. Cooperative kernels
        # need their register budget for tile storage rather than loop-carried coordinates.
        if (
            adj.kernel_dim == 2
            and arch in ("gfx1036", "gfx1201")
            and kernel.options.get("grid_stride") is True
            and adj.get_total_required_shared() == 0
            and not any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)
        ):
            template_fmt_args["grid_index_init"] = "WP_GRID_STRIDE_2D_INIT"
            template_fmt_args["grid_index_advance"] = "WP_GRID_STRIDE_2D_NEXT"
        else:
            template_fmt_args["grid_index_init"] = (
                "size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) "
                "+ static_cast<size_t>(threadIdx.x)"
            )
            template_fmt_args["grid_index_advance"] = "_idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x)"

    contiguous_args = [arg for arg in adj.args if matches_array_class(arg.type, array) and arg.type.ndim == 1]
    forward_array_setup = ""
    backward_array_setup = ""
    if device == "cpu" and cpu_linear_contiguous:
        args_type = f"wp_args_{kernel.get_mangled_name()}"
        forward_lines = [
            f"    {args_type} wp_contiguous_args;",
            "    if constexpr (wp_linear_contiguous)",
            "    {",
            "        wp_contiguous_args = *_wp_args;",
        ]
        for arg in contiguous_args:
            dtype = Var.dtype_to_ctype(arg.type.dtype)
            forward_lines.append(f"        wp_contiguous_args.{arg.label}.strides[0] = sizeof({dtype});")
        forward_lines.extend(("        _wp_args = &wp_contiguous_args;", "    }"))
        forward_array_setup = "\n".join(forward_lines)

        backward_lines = [
            f"    {args_type} wp_contiguous_args;",
            f"    {args_type} wp_contiguous_adj_args;",
            "    if constexpr (wp_linear_contiguous)",
            "    {",
            "        wp_contiguous_args = *_wp_args;",
            "        wp_contiguous_adj_args = *_wp_adj_args;",
        ]
        for arg in contiguous_args:
            dtype = Var.dtype_to_ctype(arg.type.dtype)
            backward_lines.append(f"        wp_contiguous_args.{arg.label}.strides[0] = sizeof({dtype});")
            backward_lines.append(f"        wp_contiguous_adj_args.{arg.label}.strides[0] = sizeof({dtype});")
        backward_lines.extend(
            (
                "        _wp_args = &wp_contiguous_args;",
                "        _wp_adj_args = &wp_contiguous_adj_args;",
                "    }",
            )
        )
        backward_array_setup = "\n".join(backward_lines)

    template_fmt_args["forward_array_setup"] = forward_array_setup
    template_fmt_args["backward_array_setup"] = backward_array_setup

    # Generate launch_bounds string for CUDA kernels
    arch = str(options.get("output_arch", "")).partition(":")[0]
    explicit_launch_bounds = "launch_bounds" in options
    launch_bounds_str = ""
    if device == "cuda" and explicit_launch_bounds:
        launch_bounds = options["launch_bounds"]
        if isinstance(launch_bounds, int):
            launch_bounds_str = f"__launch_bounds__({launch_bounds}) "
        elif isinstance(launch_bounds, (tuple, list)):
            if len(launch_bounds) == 1:
                launch_bounds_str = f"__launch_bounds__({launch_bounds[0]}) "
            elif len(launch_bounds) == 2:
                lb_threads, lb_min_blocks = launch_bounds
                # On RDNA4 (gfx1201, Wave32, 256 VGPRs/SIMD), CUDA-tuned 2-arg
                # launch_bounds with threads * min_blocks >= 512 (e.g. (64, 8))
                # cap VGPRs to <=64/wave and cause severe register spilling.
                if arch == "gfx1201" and lb_threads * lb_min_blocks >= 512:
                    launch_bounds_str = f"__launch_bounds__({lb_threads}) "
                else:
                    launch_bounds_str = f"__launch_bounds__({lb_threads}, {lb_min_blocks}) "
            else:
                raise ValueError(f"launch_bounds must be an int or a tuple/list of 1-2 ints, got {launch_bounds}")
        else:
            raise ValueError(f"launch_bounds must be an int or a tuple/list of 1-2 ints, got {type(launch_bounds)}")
    elif (
        device == "cuda"
        and arch == "gfx1201"
        and options.get("block_dim") == 32
        and any(
            getattr(callee.adj, "hip_blocked_cholesky_lds", None) is not None
            and not callee.adj.emits_adjoint()
            and not callee.adj.used_by_backward_kernel
            and not callee.adj.force_adjoint_codegen
            for callee in adj.called_user_functions
        )
    ):
        launch_bounds_str = "__launch_bounds__(32) "
    elif device == "cuda" and arch == "gfx1201" and not is_external_constant_params_entry:
        # Bound flat workgroup size on gfx1201 so AMDGPUPromoteAlloca does not
        # assume 1024 threads/WG and allocate 48-64 KB of phantom LDS.
        block_dim = int(options.get("block_dim", 256) or 256)
        is_tiled = adj.get_total_required_shared() > 0 or any(
            is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables
        )
        default_max_threads = block_dim if is_tiled else max(block_dim, 256)
        launch_bounds_str = f"__launch_bounds__({default_max_threads}) "

    max_registers_str = ""
    if device == "cuda" and not options.get("llvm_cuda", False) and "cuda_max_registers" in options:
        max_registers_str = f"WP_MAXNREG({options['cuda_max_registers']}) "

    forward_smem_spilling_str = ""
    if (
        device == "cuda"
        and not options.get("llvm_cuda", False)
        and options.get("enable_cuda_smem_spilling", False)
        and adj.get_total_required_shared() == 0
    ):
        forward_smem_spilling_str = "    WP_ENABLE_SMEM_SPILLING();\n"

    # The tile allocator keeps per-thread offsets in static shared memory, so only entry points that use it get one.
    forward_tile_storage_str = forward_tile_reset_str = ""
    if adj.get_total_required_shared() > 0:
        forward_tile_storage_str = "wp::tile_shared_storage_t tile_mem;"
        forward_tile_reset_str = "wp::tile_shared_storage_t::init();"

    if device == "cuda" and adj.hip_predict_rows:
        # Bound static LDS use to plain kernels; opaque callees may reserve their own scratch.
        table = "nullptr"
        if (
            len(adj.hip_predict_rows) == 1 and not adj.called_user_functions
            and not adj.get_total_required_shared()
            and not any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)
        ):
            root = next(iter(adj.hip_predict_rows))
            table = f"wp::hip_atomic_prediction_table<256>({root}, dim)"
        forward_tile_storage_str += f" unsigned* wp_predictions = {table};"

    # Generate cluster_dims string for CUDA kernels.
    # 1 is the implicit default and is treated as a no-op so that
    # kernels without cluster_dim produce byte-identical source to pre-feature.
    cluster_dims_str = ""
    if device == "cuda":
        cluster_dim = options.get("cluster_dim", 1)
        if cluster_dim != 1:
            cluster_dims_str = f"WP_CLUSTER_DIMS({cluster_dim}, 1, 1) "

    # build forward signature
    forward_args = []
    if not is_external_constant_params_entry:
        forward_args.append(f"wp::launch_bounds_t<{adj.kernel_dim}> dim")
    if device == "cpu":
        forward_args.append("size_t task_index")
    elif not is_external_constant_params_entry:
        for arg in adj.args:
            forward_args.append(arg.ctype() + " var_" + arg.label)
    elif len(adj.args) == 1 and is_external_constant_params_arg(adj.args[0]):
        arg = adj.args[0]
        template_fmt_args["constant_params_alias"] = (
            f"    {arg.ctype()} var_{arg.label} = *reinterpret_cast<const {arg.ctype()}*>(params);\n"
        )
    else:
        raise WarpCodegenError(
            f"Kernel '{kernel.key}' with entry_point_abi='external_constant_params' must take exactly one "
            "Warp struct argument."
        )

    if not is_external_constant_params_entry and device != "cpu":
        forward_args.extend(adj.deterministic.kernel_args())

    forward_func_type = "function" if is_external_constant_params_entry else "kernel"
    lds_wrapper_out = (
        [template_fmt_args.get("layout_begin", ""), template_fmt_args.get("layout_end", "")]
        if (device == "cuda" and kernel.grid_stride and not is_external_constant_params_entry)
        else None
    )
    forward_body = ""
    forward_body += adj.deterministic.kernel_locals(device)
    forward_body += codegen_func_forward(
        adj,
        func_type=forward_func_type,
        device=device,
        grid_stride=kernel.grid_stride and not is_external_constant_params_entry,
        group_scalar=(device == "cuda" and kernel.grid_stride and not is_external_constant_params_entry
                      and hip_group_scalar_branches(adj)),
        read_motion=kernel.grid_stride and not options["enable_backward"] and not is_external_constant_params_entry,
        lds_wrapper_out=lds_wrapper_out,
        kernel_options=options,
    )
    if lds_wrapper_out is not None:
        template_fmt_args.update(layout_begin=lds_wrapper_out[0], layout_end=lds_wrapper_out[1])
    main_forward_body = forward_body
    if (
        device == "cuda"
        and arch == "gfx1201"
        and options.get("mode", "release") == "release"
        and not options.get("verify_fp")
        and not adj.deterministic.enabled
        and not is_external_constant_params_entry
    ):
        if not options.get("enable_backward"):
            for _sub in getattr(adj, "called_user_functions", ()):
                _s_adj = getattr(_sub, "adj", None)
                _fname = getattr(_s_adj, "hip_fast_func_name", None) if _s_adj is not None else None
                if _fname:
                    _base_c = _fname.rsplit("_hip_", 1)[0]
                    main_forward_body = re.sub(rf"\b{re.escape(_base_c)}\s*\(", f"{_fname}(", main_forward_body)
            if "wp::div(" in main_forward_body and "tile_" not in main_forward_body:
                main_forward_body = main_forward_body.replace("wp::div(", "wp_hip_fast_div(")
            if "wp::mod(" in main_forward_body or "wp::floordiv(" in main_forward_body:
                from warp._src.hip_tendon_wave import _fast_int32_mod1  # noqa: PLC0415

                main_forward_body = _fast_int32_mod1(main_forward_body)
            if "wp::bvh_query_" in main_forward_body and _module_prefers_local_bvh_stack(kernel.module, options, adj=adj):
                main_forward_body = _rewrite_local_bvh_query(main_forward_body)
            elif "wp::bvh_query_ray(" in main_forward_body and options.get("block_dim") == 64:
                main_forward_body = _split_ray_stack(main_forward_body, local=False)
            if adj.kernel_dim == 1 and not forward_tile_storage_str and not forward_smem_spilling_str:
                main_forward_body = _maybe_inject_1d_wg_early_exit(
                    adj, main_forward_body, grid_stride=kernel.grid_stride
                )
        if "wp::normalize(" in main_forward_body:
            main_forward_body = main_forward_body.replace("wp::normalize(", "wp_hip_fast_normalize(")
        if "wp::atan2(" in main_forward_body:
            main_forward_body = main_forward_body.replace("wp::atan2(", "wp_hip_fast_atan2(")
        if "wp::closest_point_edge_edge(" in main_forward_body:
            main_forward_body = main_forward_body.replace(
                "wp::closest_point_edge_edge(", "wp_hip_fast_closest_point_edge_edge("
            )
        main_forward_body = _coalesce_shared_idx_hip_atomics(main_forward_body)
        main_forward_body = _hoist_loop_invariant_color_filter_hip(main_forward_body)
        main_forward_body = _optimize_bvh_query_loops_hip(main_forward_body)
    if device == "cuda" and not is_external_constant_params_entry and getattr(adj, "hip_chol_inc_fast", None):
        from warp._src.hip_cholesky_sideband import rewrite_inc_hessian_forward  # noqa: PLC0415

        main_forward_body = rewrite_inc_hessian_forward(adj, forward_body)
    template_fmt_args.update(
        {
            "forward_args": indent(forward_args),
            "forward_body": main_forward_body,
            "line_directive": func_line_directive,
            "launch_bounds_str": launch_bounds_str,
            "cluster_dims_str": cluster_dims_str,
            "max_registers_str": max_registers_str,
            "forward_smem_spilling_str": forward_smem_spilling_str,
            "forward_tile_storage_str": forward_tile_storage_str,
            "forward_tile_reset_str": forward_tile_reset_str,
        }
    )
    if (
        device == "cuda"
        and kernel.grid_stride
        and not is_external_constant_params_entry
        and template_fmt_args.get("grid_index_init") == "WP_GRID_STRIDE_2D_INIT"
        and "goto " not in main_forward_body
        and main_forward_body.count("\n") <= 300
    ):
        template_forward = cuda_kernel_template_forward_grid_stride_2d_hip
    template += template_forward

    if options["enable_backward"] and not is_external_constant_params_entry:
        # build reverse signature
        reverse_args = [f"wp::launch_bounds_t<{adj.kernel_dim}> dim"]
        if device == "cpu":
            reverse_args.append("size_t task_index")
        else:
            for arg in adj.args:
                reverse_args.append(arg.ctype() + " var_" + arg.label)
            for arg in adj.args:
                # indexed array gradients are regular arrays
                if matches_array_class(arg.type, indexedarray):
                    _arg = Var(arg.label, array(dtype=arg.type.dtype, ndim=arg.type.ndim))
                    reverse_args.append(_arg.ctype() + " adj_" + arg.label)
                else:
                    reverse_args.append(arg.ctype() + " adj_" + arg.label)
            reverse_args.extend(adj.deterministic.kernel_args())

        reverse_body = ""
        reverse_body += adj.deterministic.kernel_locals(device)
        reverse_body += codegen_func_reverse(adj, func_type="kernel", device=device, grid_stride=kernel.grid_stride)
        backward_smem_spilling_str = ""
        if (
            device == "cuda"
            and not options.get("llvm_cuda", False)
            and options.get("enable_cuda_smem_spilling", False)
            and adj.get_total_required_shared_backward() == 0
        ):
            backward_smem_spilling_str = "    WP_ENABLE_SMEM_SPILLING();\n"
        backward_tile_storage_str = backward_tile_reset_str = ""
        if adj.get_total_required_shared_backward() > 0:
            backward_tile_storage_str = "wp::tile_shared_storage_t tile_mem;"
            backward_tile_reset_str = "wp::tile_shared_storage_t::init();"
        template_fmt_args.update(
            {
                "reverse_args": indent(reverse_args),
                "reverse_body": reverse_body,
                "backward_smem_spilling_str": backward_smem_spilling_str,
                "backward_tile_storage_str": backward_tile_storage_str,
                "backward_tile_reset_str": backward_tile_reset_str,
            }
        )
        template += template_backward

    wgc_body = None
    if (
        device == "cuda"
        and not is_external_constant_params_entry
        and hip_forward_param_roles is not None
        and not kernel.grid_stride
        and adj.kernel_dim == 1
        and not options["enable_backward"]
        and not adj.get_total_required_shared()
        and not any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)
        and not forward_tile_storage_str
        and not forward_smem_spilling_str
        and not explicit_launch_bounds
        and str(options.get("output_arch", "")).partition(":")[0] == "gfx1201"
        and options.get("mode", "release") == "release"
    ):
        wgc_body = _build_hip_wg_filter_compact_body(adj, forward_body, options, block_dim=128)
        if wgc_body is not None:
            template = cuda_kernel_template_forward_wg_compact
            template_fmt_args["forward_body"] = wgc_body
            template_fmt_args["launch_bounds_str"] = "__launch_bounds__(128) "
            hip_forward_param_roles[template_fmt_args["forward_name"] + "_wg_filter_compact"] = True

    s = template.format(**template_fmt_args)
    staged = None
    if device == "cuda" and kernel.grid_stride and not is_external_constant_params_entry:
        if hip_forward_param_roles is not None:
            result = hip_group_matrix_outputs(adj, forward_body, template_fmt_args["layout_end"], options)
            if result:
                body, layout, outputs = result
                name = template_fmt_args["forward_name"] + "_matrix_rows"
                alternate = template_fmt_args | {"forward_name": name, "forward_body": body, "layout_end": layout}
                checks = (
                    "defined(__HIP_DEVICE_COMPILE__) && defined(WP_HIP_FUSE_ELEMENTWISE_OPS) && "
                    "defined(NDEBUG) && defined(__OPTIMIZE__) && !defined(WP_VERIFY_FP) && !defined(__FAST_MATH__)"
                )
                ordinary = template_fmt_args | {"forward_name": name}
                s += "\n#if defined(__gfx1201__)\n#if " + checks + "\n" + template_forward.format(**alternate)
                s += "\n#else\n" + template_forward.format(**ordinary) + "\n#endif\n#endif\n"
                hip_forward_param_roles[name] = outputs
        pair = adj.hip_sparse_pair
        if pair and "fast" in pair and hip_forward_param_roles is not None:
            from warp._src.hip_sparse_pair import _MARKER, SPARSE_RUN15_HELPER, project_seed_fused_gram  # noqa: PLC0415

            if forward_body.count(_MARKER) == 1:
                name = template_fmt_args["forward_name"] + "_sparse_pair"
                extra = template_fmt_args | {
                    "forward_name": name,
                    "forward_body": forward_body.replace(_MARKER, pair["fast"]),
                }
                hip_forward_param_roles[name] = pair["indices"]
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**extra) + "\n#endif\n"

                fused = project_seed_fused_gram(
                    adj,
                    options,
                    forward_body,
                    template_fmt_args["forward_args"],
                    forward_tile_reset_str,
                )
                if fused is not None:
                    f_args, f_reset, f_body, f_meta = fused
                    f_name = template_fmt_args["forward_name"] + "_seed_fused"
                    f_extra = template_fmt_args | {
                        "forward_name": f_name,
                        "launch_bounds_str": "__launch_bounds__(128) ",
                        "forward_args": f_args,
                        "forward_tile_reset_str": f_reset,
                        "forward_body": f_body,
                    }
                    hip_forward_param_roles[f_name] = f_meta
                    s += (
                        "\n#if defined(__gfx1201__) && defined(WP_HIP_COALESCE_LOCAL_FP32)\n"
                        + SPARSE_RUN15_HELPER
                        + template_forward.format(**f_extra)
                        + "\n#endif\n"
                    )
        staged = hip_stage_spatial_branch_rows(adj, forward_body, options)
        if staged:
            setup, staged_body, indices = staged
            extra = template_fmt_args | {
                "forward_name": template_fmt_args["forward_name"] + "_spatial_rows",
                "forward_tile_storage_str": setup,
                "forward_body": staged_body,
            }
            if hip_forward_param_roles is not None:
                hip_forward_param_roles[extra["forward_name"]] = indices
            s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**extra) + "\n#endif\n"
    if device == "cuda" and not is_external_constant_params_entry and hip_forward_param_roles is not None:
        from warp._src.hip_cholesky_sideband import (  # noqa: PLC0415
            match_solve_done,
            project_chol_sideband,
            project_chol_sideband_done,
        )
        from warp._src.hip_linesearch_efc import (  # noqa: PLC0415
            LS_WAVE_SUM_HELPERS,
            match_update_constraint_efc,
            match_zero_change_counters,
            project_linesearch_efc,
            project_wave32_tile_reduce,
        )
        from warp._src.hip_muljac_efc import (  # noqa: PLC0415
            match_update_constraint_efc_init,
            project_mul_jac_vec_compact,
            project_mul_jac_vec_efc,
        )
        from warp._src.hip_stage_fusions import (  # noqa: PLC0415
            match_cacc_world,
            match_cfrc_subtree,
            match_cfrc_world,
            match_qfrc_passive,
            project_cacc_branch_world,
            project_passive_grav,
            project_rne_cfrc,
        )
        from warp._src.hip_wave_lds import (  # noqa: PLC0415
            match_grad_2d,
            match_zero_2d,
            match_zero_grad_dot,
            project_lane_column_cas,
            project_wave_lds_row,
            project_wave_lds_row_grad,
            project_wave_lds_row_store_only,
        )

        wave_lds = project_wave_lds_row(adj, options, forward_body)
        if wave_lds is not None:
            lds_storage, lds_reset, lds_body, lds_meta = wave_lds
            name = template_fmt_args["forward_name"] + "_wave_lds_row"
            extra = template_fmt_args | {
                "forward_name": name,
                "forward_tile_storage_str": lds_storage,
                "forward_tile_reset_str": lds_reset,
                "forward_body": lds_body,
            }
            hip_forward_param_roles[name] = lds_meta
            s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**extra) + "\n#endif\n"

            store_only = project_wave_lds_row_store_only(adj, options, wave_lds)
            if store_only is not None:
                so_storage, so_reset, so_body, so_meta = store_only
                so_name = template_fmt_args["forward_name"] + "_wave_lds_row_store_only"
                so_extra = template_fmt_args | {
                    "forward_name": so_name,
                    "forward_tile_storage_str": so_storage,
                    "forward_tile_reset_str": so_reset,
                    "forward_body": so_body,
                }
                hip_forward_param_roles[so_name] = so_meta
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**so_extra) + "\n#endif\n"

                grad_fused = project_wave_lds_row_grad(
                    adj, options, wave_lds, so_meta, template_fmt_args["forward_args"]
                )
                if grad_fused is not None:
                    gf_args, gf_storage, gf_reset, gf_body, gf_meta = grad_fused
                    gf_name = template_fmt_args["forward_name"] + "_wave_lds_row_grad"
                    gf_extra = template_fmt_args | {
                        "forward_name": gf_name,
                        "forward_args": gf_args,
                        "forward_tile_storage_str": gf_storage,
                        "forward_tile_reset_str": gf_reset,
                        "forward_body": gf_body,
                    }
                    hip_forward_param_roles[gf_name] = gf_meta
                    s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**gf_extra) + "\n#endif\n"
        else:
            zero_meta = match_zero_2d(adj, options)
            if zero_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_zero_2d"] = zero_meta
            zgd_meta = match_zero_grad_dot(adj, options)
            if zgd_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_zero_grad_dot"] = zgd_meta
            grad_2d_meta = match_grad_2d(adj, options)
            if grad_2d_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_grad_2d"] = grad_2d_meta
            solve_done_meta = match_solve_done(adj, options)
            if solve_done_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_solve_done"] = solve_done_meta
            zcc_meta = match_zero_change_counters(adj, options)
            if zcc_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_zero_change_counters"] = zcc_meta
            uefc_meta = match_update_constraint_efc(adj, options)
            if uefc_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_update_efc_pyramidal"] = uefc_meta
            uefc_init_meta = match_update_constraint_efc_init(adj, options)
            if uefc_init_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_update_efc_pyramidal_init"] = (
                    uefc_init_meta
                )
            mj_efc = project_mul_jac_vec_efc(
                adj,
                options,
                forward_body,
                template_fmt_args["forward_args"],
            )
            if mj_efc is not None:
                mj_args, mj_body, mj_meta = mj_efc
                mj_name = template_fmt_args["forward_name"] + "_muljac_efc_fused"
                mj_extra = template_fmt_args | {
                    "forward_name": mj_name,
                    "forward_args": mj_args,
                    "forward_body": mj_body,
                }
                hip_forward_param_roles[mj_name] = mj_meta
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**mj_extra) + "\n#endif\n"
            mj_cmp = project_mul_jac_vec_compact(
                adj,
                options,
                template_fmt_args["forward_name"],
                template_fmt_args["forward_args"],
            )
            if mj_cmp is not None:
                mj_cmp_src, mj_cmp_meta = mj_cmp
                hip_forward_param_roles[mj_cmp_meta["sib_name"]] = mj_cmp_meta
                s += "\n#if defined(__gfx1201__)\n" + mj_cmp_src + "\n#endif\n"
            from warp._src.hip_solve_init import (  # noqa: PLC0415
                match_solve_init_dof,
                match_solve_init_efc,
                project_inertia_scale_init_efc,
            )

            sid_meta = match_solve_init_dof(adj, options)
            if sid_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_solve_init_dof"] = sid_meta
            sie_meta = match_solve_init_efc(adj, options)
            if sie_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_solve_init_efc"] = sie_meta
            is_efc = project_inertia_scale_init_efc(
                adj,
                options,
                template_fmt_args["forward_name"],
                template_fmt_args["forward_args"],
            )
            if is_efc is not None:
                is_src, is_meta = is_efc
                hip_forward_param_roles[is_meta["sib_name"]] = is_meta
                s += "\n#if defined(__gfx1201__)\n" + is_src + "\n#endif\n"
            ls_efc = project_linesearch_efc(
                adj,
                options,
                forward_body,
                template_fmt_args["forward_args"],
            )
            lane_cas = project_lane_column_cas(adj, options, forward_body)
            if ls_efc is not None:
                ls_args, ls_body, ls_meta = ls_efc
                if lane_cas is not None:
                    for _lbl, _orig_call, _repl_call in getattr(adj, "hip_lane_col_sites", ()):
                        if _orig_call in ls_body:
                            ls_body = ls_body.replace(_orig_call, _repl_call, 1)
                ls_name = template_fmt_args["forward_name"] + "_efc_fused"
                if ls_meta.get("wave_block_dim") == 128:
                    ls_extra = template_fmt_args | {
                        "forward_name": ls_name,
                        "forward_args": ls_args,
                        "forward_body": ls_body,
                        "forward_tile_storage_str": "",
                        "forward_tile_reset_str": "",
                        "launch_bounds_str": "__launch_bounds__(128) ",
                    }
                    ls_helpers = LS_WAVE_SUM_HELPERS
                else:
                    ls_extra = template_fmt_args | {
                        "forward_name": ls_name,
                        "forward_args": ls_args,
                        "forward_body": ls_body,
                        "launch_bounds_str": "__launch_bounds__(32, 8) ",
                    }
                    ls_helpers = ""
                hip_forward_param_roles[ls_name] = ls_meta
                ls_tmpl = cuda_kernel_template_forward_nogs_1d if ls_meta.get("nogs") else template_forward
                s += "\n#if defined(__gfx1201__)\n" + ls_helpers + ls_tmpl.format(**ls_extra) + "\n#endif\n"
            from warp._src.hip_sparse_pair import match_seed_sparse_h  # noqa: PLC0415

            seed_meta = match_seed_sparse_h(adj, options)
            if seed_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_h_seed"] = seed_meta
            rne_sub_meta = match_cfrc_subtree(adj, options)
            if rne_sub_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_rne_cfrc_subtree"] = rne_sub_meta
            rne_wld_meta = match_cfrc_world(adj, options)
            if rne_wld_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_rne_cfrc_world"] = rne_wld_meta
            rne_fused = project_rne_cfrc(
                adj,
                options,
                forward_body,
                template_fmt_args["forward_args"],
            )
            if rne_fused is not None:
                rne_code, rne_meta = rne_fused
                rne_name = template_fmt_args["forward_name"] + "_rne_fused"
                hip_forward_param_roles[rne_name] = rne_meta
                s += "\n#if defined(__gfx1201__)\n" + rne_code.replace("__WP_RNE_FUSED_NAME__", rne_name) + "\n#endif\n"
            pas_sum_meta = match_qfrc_passive(adj, options)
            if pas_sum_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_passive_sum"] = pas_sum_meta
            pas_fused = project_passive_grav(
                adj,
                options,
                forward_body,
                template_fmt_args["forward_args"],
            )
            if pas_fused is not None:
                pas_args, pas_body, pas_meta = pas_fused
                pas_name = template_fmt_args["forward_name"] + "_passive_fused"
                pas_extra = template_fmt_args | {
                    "forward_name": pas_name,
                    "forward_args": pas_args,
                    "forward_body": pas_body,
                }
                hip_forward_param_roles[pas_name] = pas_meta
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**pas_extra) + "\n#endif\n"
            cacc_wld_meta = match_cacc_world(adj, options)
            if cacc_wld_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_cacc_world"] = cacc_wld_meta
            cacc_br_fused = project_cacc_branch_world(
                adj,
                options,
                forward_body,
                template_fmt_args["forward_args"],
            )
            if cacc_br_fused is not None:
                cb_args, cb_body, cb_meta = cacc_br_fused
                cb_name = template_fmt_args["forward_name"] + "_cacc_world_fused"
                cb_extra = template_fmt_args | {
                    "forward_name": cb_name,
                    "forward_args": cb_args,
                    "forward_body": cb_body,
                }
                hip_forward_param_roles[cb_name] = cb_meta
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**cb_extra) + "\n#endif\n"
                if staged:
                    sr_setup, sr_body_in, _sr_indices = staged
                    sr_cacc_fused = project_cacc_branch_world(
                        adj,
                        options,
                        sr_body_in,
                        template_fmt_args["forward_args"],
                    )
                    if sr_cacc_fused is not None:
                        sr_args, sr_body, sr_meta = sr_cacc_fused
                        sr_name = template_fmt_args["forward_name"] + "_spatial_rows_cacc_world_fused"
                        sr_extra = template_fmt_args | {
                            "forward_name": sr_name,
                            "forward_args": sr_args,
                            "forward_tile_storage_str": sr_setup,
                            "forward_body": sr_body,
                        }
                        hip_forward_param_roles[sr_name] = sr_meta
                        s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**sr_extra) + "\n#endif\n"
            if lane_cas is not None:
                cas_body, cas_targets = lane_cas
                name = template_fmt_args["forward_name"] + "_lane_column_cas"
                extra = template_fmt_args | {
                    "forward_name": name,
                    "forward_body": cas_body,
                }
                hip_forward_param_roles[name] = cas_targets
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**extra) + "\n#endif\n"
            wave_packed = project_wave32_tile_reduce(adj, options, forward_body, lane_cas=lane_cas)
            if wave_packed is not None:
                wp_body, wp_meta = wave_packed
                wp_name = template_fmt_args["forward_name"] + "_wave32_packed"
                wp_extra = template_fmt_args | {
                    "forward_name": wp_name,
                    "forward_body": wp_body,
                    "forward_tile_storage_str": "",
                    "forward_tile_reset_str": "",
                    "launch_bounds_str": "__launch_bounds__(128) ",
                }
                hip_forward_param_roles[wp_name] = wp_meta
                wp_tmpl = cuda_kernel_template_forward_nogs_1d if wp_meta.get("nogs") else template_forward
                s += "\n#if defined(__gfx1201__)\n" + LS_WAVE_SUM_HELPERS + wp_tmpl.format(**wp_extra) + "\n#endif\n"
            from warp._src.hip_tiled_wave_pack import project_tiled_wave_lds_row  # noqa: PLC0415

            tiled_wave_lds = project_tiled_wave_lds_row(adj, options, forward_body)
            if tiled_wave_lds is not None:
                tw_storage, tw_reset, tw_body, tw_target_idx = tiled_wave_lds
                tw_name = template_fmt_args["forward_name"] + "_tiled_wave_lds"
                tw_extra = template_fmt_args | {
                    "forward_name": tw_name,
                    "forward_body": tw_body,
                    "forward_tile_storage_str": tw_storage,
                    "forward_tile_reset_str": tw_reset,
                    "launch_bounds_str": "__launch_bounds__(128) ",
                }
                hip_forward_param_roles[tw_name] = tw_target_idx
                s += "\n#if defined(__gfx1201__)\n" + LS_WAVE_SUM_HELPERS + template_forward.format(**tw_extra) + "\n#endif\n"
                from warp._src.hip_persistent_solver import match_tiled_constraint_grad  # noqa: PLC0415

                tcg_meta = match_tiled_constraint_grad(adj, options)
                if tcg_meta is not None:
                    hip_forward_param_roles[template_fmt_args["forward_name"] + "_tiled_constraint_grad_meta"] = tcg_meta

        from warp._src.hip_cholesky_wave_pack import project_cholesky_wave32_packed  # noqa: PLC0415

        chol_wave_packed = project_cholesky_wave32_packed(adj, options, forward_body)
        if chol_wave_packed is not None:
            cw_name = template_fmt_args["forward_name"] + "_chol_wave32_packed"
            cw_extra = template_fmt_args | {
                "forward_name": cw_name,
                "forward_body": chol_wave_packed,
                "forward_tile_storage_str": "",
                "forward_tile_reset_str": "",
                "launch_bounds_str": "__launch_bounds__(128) ",
            }
            hip_forward_param_roles[cw_name] = True
            s += "\n#if defined(__gfx1201__)\n" + cuda_kernel_template_forward.format(**cw_extra) + "\n#endif\n"
            from warp._src.hip_persistent_solver import match_unblocked_chol_solve  # noqa: PLC0415

            ucs_meta = match_unblocked_chol_solve(adj, options, forward_body)
            if ucs_meta is not None:
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_unblocked_chol_solve_meta"] = ucs_meta

        if not kernel.grid_stride:
            from warp._src.hip_mul_m_wave import project_mul_m_wave  # noqa: PLC0415

            mul_m_wave = project_mul_m_wave(
                adj,
                options,
                forward_body,
                template_fmt_args["forward_name"],
                template_fmt_args["forward_args"],
            )
            if mul_m_wave is not None:
                mw_name, mw_src, mw_meta = mul_m_wave
                hip_forward_param_roles[mw_name] = mw_meta
                s += "\n#if defined(__gfx1201__)\n" + mw_src + "\n#endif\n"
            from warp._src.hip_contact_update_wave import project_contact_update_wave  # noqa: PLC0415

            cu_wave = project_contact_update_wave(adj, options)
            if cu_wave is not None:
                cu_body, cu_meta = cu_wave
                cu_name = template_fmt_args["forward_name"] + "_contact_update_wave"
                cu_extra = template_fmt_args | {
                    "forward_name": cu_name,
                    "forward_body": cu_body,
                    "launch_bounds_str": "__launch_bounds__(256) ",
                }
                hip_forward_param_roles[cu_name] = cu_meta
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**cu_extra) + "\n#endif\n"
            from warp._src.hip_cold_branch_split import project_cold_branch_split  # noqa: PLC0415

            cold_split = project_cold_branch_split(
                adj,
                options,
                template_fmt_args["forward_name"],
                template_fmt_args["forward_args"],
                forward_body,
                wgc_body=wgc_body,
            )
            if cold_split is not None:
                cs_src, cs_meta = cold_split
                hip_forward_param_roles[template_fmt_args["forward_name"] + "_cold_split"] = cs_meta
                s += "\n#if defined(__gfx1201__)\n" + cs_src + "\n#endif\n"
            chol_sb = project_chol_sideband(
                adj,
                options,
                forward_body,
                template_fmt_args["forward_args"],
                forward_tile_reset_str,
            )
            if chol_sb is not None:
                sb_args, sb_reset, sb_body, sb_meta = chol_sb
                sb_name = template_fmt_args["forward_name"] + "_chol_sideband"
                sb_extra = template_fmt_args | {
                    "forward_name": sb_name,
                    "forward_args": sb_args,
                    "forward_tile_reset_str": sb_reset,
                    "forward_body": sb_body,
                }
                if sb_meta.get("role") in ("chol_initial", "chol_loop"):
                    sb_extra["launch_bounds_str"] = "__launch_bounds__(32, 8) "
                elif sb_meta.get("role") == "h_incremental":
                    sb_extra["launch_bounds_str"] = "__launch_bounds__(256) "
                hip_forward_param_roles[sb_name] = sb_meta
                s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**sb_extra) + "\n#endif\n"
                if sb_meta.get("role") == "chol_loop":
                    chol_done = project_chol_sideband_done(sb_args, sb_reset, sb_body, sb_meta)
                    if chol_done is not None:
                        done_args, done_reset, done_body, done_meta = chol_done
                        done_name = template_fmt_args["forward_name"] + "_chol_sideband_done"
                        done_extra = template_fmt_args | {
                            "forward_name": done_name,
                            "forward_args": done_args,
                            "forward_tile_reset_str": done_reset,
                            "forward_body": done_body,
                            "launch_bounds_str": "__launch_bounds__(32, 8) ",
                        }
                        hip_forward_param_roles[done_name] = done_meta
                        s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**done_extra) + "\n#endif\n"
            if (
                not forward_tile_storage_str
                and not forward_smem_spilling_str
                and not template_fmt_args.get("layout_begin")
                and not any(
            k.startswith(template_fmt_args["forward_name"] + "_")
            and not (isinstance(v, dict) and v.get("role") == "reset_zero5_color")
            for k, v in hip_forward_param_roles.items()
        )
            ):
                from warp._src.hip_tendon_wave import (  # noqa: PLC0415
                    project_1d_reg_tile_wave32_packed,
                    project_small_grid_coop_minmax,
                )

                reg_tile_packed = project_1d_reg_tile_wave32_packed(adj, options, forward_body)
                if reg_tile_packed is not None:
                    rt_name = template_fmt_args["forward_name"] + "_reg_tile_wave32_packed"
                    rt_extra = template_fmt_args | {
                        "forward_name": rt_name,
                        "forward_body": reg_tile_packed,
                        "forward_tile_storage_str": "",
                        "forward_tile_reset_str": "",
                        "launch_bounds_str": "__launch_bounds__(128) ",
                    }
                    hip_forward_param_roles[rt_name] = True
                    s += (
                        "\n#if defined(__gfx1201__)\n"
                        + cuda_kernel_template_forward_nogs_1d.format(**rt_extra)
                        + "\n#endif\n"
                    )
                else:
                    coop_minmax = project_small_grid_coop_minmax(adj, options, forward_body)
                    if coop_minmax is not None:
                        cm_name = template_fmt_args["forward_name"] + "_coop_minmax"
                        cm_extra = template_fmt_args | {
                            "forward_name": cm_name,
                            "forward_body": coop_minmax,
                            "forward_tile_storage_str": "",
                            "forward_tile_reset_str": "",
                            "launch_bounds_str": "__launch_bounds__(256) ",
                        }
                        hip_forward_param_roles[cm_name] = True
                        s += (
                            "\n#if defined(__gfx1201__)\n"
                            + cuda_kernel_template_forward_coop_1blk.format(**cm_extra)
                            + "\n#endif\n"
                        )
    if (
        device == "cuda"
        and kernel.grid_stride
        and not is_external_constant_params_entry
        and options.get("hip_stage_exact_gathers")
        and not template_fmt_args.get("layout_begin")
        and template_fmt_args.get("grid_index_init", "").startswith("size_t _idx =")
        and not forward_tile_storage_str
        and not forward_smem_spilling_str
    ):
        from warp._src.hip_gather_stage import project  # noqa: PLC0415

        staged = project(adj, options, forward_body)
        if staged:
            setup, staged_body, indices = staged
            extra = template_fmt_args | {
                "forward_name": template_fmt_args["forward_name"] + "_staged_gathers",
                "forward_tile_storage_str": setup,
                "forward_body": staged_body,
            }
            if hip_forward_param_roles is not None:
                hip_forward_param_roles[extra["forward_name"]] = indices
            s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**extra) + "\n#endif\n"
    hip_nogs_eligible_base = (
        device == "cuda"
        and not is_external_constant_params_entry
        and hip_forward_param_roles is not None
        and not options["enable_backward"]
        and not adj.get_total_required_shared()
        and not any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)
        and not forward_tile_storage_str
        and not forward_smem_spilling_str
        and not template_fmt_args.get("layout_begin")
        and not any(
            k.startswith(template_fmt_args["forward_name"] + "_")
            and not (isinstance(v, dict) and v.get("role") == "reset_zero5_color")
            for k, v in hip_forward_param_roles.items()
        )
    )
    _nogs_1d_arr_count = sum(
        (
            1
            if is_array(arg.type)
            else (
                sum(1 for _v in arg.type.vars.values() if is_array(_v.type))
                if isinstance(arg.type, Struct)
                else 0
            )
        )
        for arg in adj.args
    )
    hip_nogs_1d = (
        hip_nogs_eligible_base
        and kernel.grid_stride
        and adj.kernel_dim == 1
        and _nogs_1d_arr_count >= 8
    )
    if (
        not hip_nogs_1d
        and device == "cuda"
        and not is_external_constant_params_entry
        and hip_forward_param_roles is not None
        and options["enable_backward"]
        and str(options.get("output_arch", "")).partition(":")[0] == "gfx1201"
        and options.get("mode", "release") == "release"
        and not options.get("verify_fp")
        and not adj.get_total_required_shared()
        and not any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)
        and not forward_tile_storage_str
        and not forward_smem_spilling_str
        and not template_fmt_args.get("layout_begin")
        and not any(
            k.startswith(template_fmt_args["forward_name"] + "_")
            and not (isinstance(v, dict) and v.get("role") == "reset_zero5_color")
            for k, v in hip_forward_param_roles.items()
        )
        and kernel.grid_stride
        and adj.kernel_dim == 1
        and _nogs_1d_arr_count >= 12
    ):
        from warp._src.hip_tendon_wave import rewrite_1d_batched_gemv_wave32  # noqa: PLC0415

        if rewrite_1d_batched_gemv_wave32(adj, forward_body) != forward_body:
            hip_nogs_1d = True
    _nogs_2d_heavy_callees = False
    _hip_large_2d_scalar = False
    if adj.kernel_dim == 2 and forward_body.count("\n") > 600 and adj.called_user_functions:
        _pending = list(adj.called_user_functions)
        _seen = set(_pending)
        while _pending:
            _fn = _pending.pop()
            _f_adj = getattr(_fn, "adj", None)
            if _f_adj is not None:
                for _sub in getattr(_f_adj, "called_user_functions", ()):
                    if _sub not in _seen:
                        _seen.add(_sub)
                        _pending.append(_sub)
        _nogs_2d_heavy_callees = len(_seen) >= 40
        if _nogs_2d_heavy_callees and not kernel.grid_stride:
            # Large inline call trees can exhaust registers with eight waves
            # per block. Only resize kernels whose callees are scalar Warp code.
            _hip_large_2d_scalar = _hip_scalar_block_independent(adj) and all(
                fn.native_snippet is None and _hip_scalar_block_independent(fn.adj) for fn in _seen
            )
    hip_nogs_2d = (
        hip_nogs_eligible_base
        and adj.kernel_dim == 2
        and str(options.get("output_arch", "")).partition(":")[0] == "gfx1201"
        and options.get("mode", "release") == "release"
        and not options.get("verify_fp")
        and not explicit_launch_bounds
        and not hip_group_scalar_branches(adj)
        and "threadIdx" not in forward_body
        and "blockDim" not in forward_body
        and "__syncthreads" not in forward_body
        and not _nogs_2d_heavy_callees
    )
    hip_nogs_3d = (
        hip_nogs_eligible_base
        and adj.kernel_dim == 3
        and str(options.get("output_arch", "")).partition(":")[0] == "gfx1201"
        and options.get("mode", "release") == "release"
        and not options.get("verify_fp")
        and not explicit_launch_bounds
        and not hip_group_scalar_branches(adj)
        and "threadIdx" not in forward_body
        and "blockDim" not in forward_body
        and "__syncthreads" not in forward_body
    )
    if hip_nogs_1d or hip_nogs_2d or hip_nogs_3d:
        nogs_name = template_fmt_args["forward_name"] + "_nogs"
        nogs_body = adj.deterministic.kernel_locals(device) + codegen_func_forward(
            adj,
            func_type="kernel",
            device=device,
            grid_stride=False,
            group_scalar=False,
            read_motion=True,
            lds_wrapper_out=None,
        )
        raw_nogs_body = nogs_body
        if hip_nogs_2d:
            from warp._src.hip_tendon_wave import (  # noqa: PLC0415
                rewrite_2d_large_wo_nt_stores,
                rewrite_2d_row_lds_atomics,
                rewrite_2d_row_lds_staging,
                rewrite_csr_row_copy_wave,
                rewrite_csr_spmv_wave,
                rewrite_tid2d_u32,
            )

            nogs_body, lds_staged = rewrite_2d_row_lds_staging(adj, nogs_body)
            if not lds_staged:
                nogs_body, lds_staged = rewrite_2d_row_lds_atomics(adj, nogs_body)
            if lds_staged:
                nogs_tmpl = cuda_kernel_template_forward_nogs_2d_lds
            else:
                nogs_body = rewrite_tid2d_u32(nogs_body)
                nogs_body, _ = rewrite_csr_row_copy_wave(adj, nogs_body)
                nogs_body, _ = rewrite_csr_spmv_wave(adj, nogs_body)
                nogs_body = rewrite_2d_large_wo_nt_stores(adj, nogs_body)
                nogs_tmpl = cuda_kernel_template_forward_nogs_2d
            nogs_meta = {"high_store": False, "dim": 2}
        elif hip_nogs_3d:
            from warp._src.hip_tendon_wave import rewrite_tid3d_u32  # noqa: PLC0415

            nogs_body = rewrite_tid3d_u32(nogs_body)
            nogs_tmpl = cuda_kernel_template_forward_nogs_2d
            nogs_meta = {"high_store": False, "dim": 3}
        else:
            from warp._src.hip_tendon_wave import rewrite_1d_batched_gemv_wave32  # noqa: PLC0415

            nogs_body = rewrite_1d_batched_gemv_wave32(adj, nogs_body)
            if "wp::bvh_query_" in nogs_body and _module_prefers_local_bvh_stack(kernel.module, options, adj=adj):
                nogs_body = _rewrite_local_bvh_query(nogs_body)
            elif "wp::bvh_query_ray(" in nogs_body and options.get("block_dim") == 64:
                nogs_body = _split_ray_stack(nogs_body, local=False)
            if "wp::mod(" in nogs_body or "wp::floordiv(" in nogs_body:
                from warp._src.hip_tendon_wave import _fast_int32_mod1  # noqa: PLC0415

                nogs_body = _fast_int32_mod1(nogs_body)
            nogs_tmpl = cuda_kernel_template_forward_nogs_1d
            nogs_meta = {"high_store": nogs_body.count("wp::array_store(") >= 4, "dim": 1}
        if not options.get("verify_fp") and not adj.deterministic.enabled:
            for _sub in getattr(adj, "called_user_functions", ()):
                _s_adj = getattr(_sub, "adj", None)
                _fname = getattr(_s_adj, "hip_fast_func_name", None) if _s_adj is not None else None
                if _fname:
                    _base_c = _fname.rsplit("_hip_", 1)[0]
                    nogs_body = re.sub(rf"\b{re.escape(_base_c)}\s*\(", f"{_fname}(", nogs_body)
            if "wp::normalize(" in nogs_body:
                nogs_body = nogs_body.replace("wp::normalize(", "wp_hip_fast_normalize(")
            if "wp::atan2(" in nogs_body:
                nogs_body = nogs_body.replace("wp::atan2(", "wp_hip_fast_atan2(")
            if "wp::closest_point_edge_edge(" in nogs_body:
                nogs_body = nogs_body.replace(
                    "wp::closest_point_edge_edge(", "wp_hip_fast_closest_point_edge_edge("
                )
            if "wp::div(" in nogs_body and "tile_" not in nogs_body:
                nogs_body = nogs_body.replace("wp::div(", "wp_hip_fast_div(")
            nogs_body = _coalesce_shared_idx_hip_atomics(nogs_body)
            nogs_body = _hoist_loop_invariant_color_filter_hip(nogs_body)
            nogs_body = _optimize_bvh_query_loops_hip(nogs_body)
        if hip_nogs_1d and not options.get("verify_fp") and not adj.deterministic.enabled:
            nogs_body = _maybe_inject_1d_wg_early_exit(adj, nogs_body, grid_stride=False)
        nogs_lb = launch_bounds_str or "__launch_bounds__(256) "
        if (
            not explicit_launch_bounds
            and hip_nogs_1d
            and int(options.get("block_dim", 256) or 256) == 64
            and _module_prefers_local_bvh_stack(kernel.module, options, adj=adj)
        ):
            # Ray traversal keeps a private BVH stack live across triangle tests.
            # Targeting 16 waves spills more registers than the extra occupancy saves.
            min_waves = 12 if _uses_mesh_ray_query(adj) else 16
            nogs_lb = f"__launch_bounds__(64) __attribute__((amdgpu_waves_per_eu({min_waves}, 16))) "
        if (
            not explicit_launch_bounds
            and hip_nogs_2d
            and lds_staged
            and getattr(adj, "hip_row_lds_grid_meta", None) is not None
            and adj.hip_row_lds_grid_meta.get("mode") == "atomics"
        ):
            nogs_lb = "__launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(16, 16))) "
        nogs_extra = template_fmt_args | {
            "forward_name": nogs_name,
            "forward_body": nogs_body,
            "launch_bounds_str": nogs_lb,
        }
        hip_forward_param_roles[nogs_name] = nogs_meta
        s += "\n#if defined(__gfx1201__)\n" + nogs_tmpl.format(**nogs_extra) + "\n#endif\n"
    if (
        device == "cuda"
        and not is_external_constant_params_entry
        and hip_forward_param_roles is not None
        and not options["enable_backward"]
        and not forward_tile_storage_str
        and not forward_smem_spilling_str
        and not template_fmt_args.get("layout_begin")
        and str(options.get("output_arch", "")).partition(":")[0] == "gfx1201"
        and options.get("mode", "release") == "release"
    ):
        from warp._src.hip_tendon_wave import (  # noqa: PLC0415
            analyze_zero_array_dead_branch,
            rewrite_2d_large_wo_nt_stores,
            rewrite_tid2d_u32,
        )

        za_base_body = raw_nogs_body if hip_nogs_2d else forward_body
        za_res = analyze_zero_array_dead_branch(adj, za_base_body, options)
        if za_res is not None:
            za_body, za_any_indices, za_all_indices = za_res
            za_name = template_fmt_args["forward_name"] + "_zero_arr"
            if hip_nogs_2d:
                za_body = rewrite_tid2d_u32(za_body)
                za_body = rewrite_2d_large_wo_nt_stores(adj, za_body)
                za_tmpl = cuda_kernel_template_forward_nogs_2d
                za_extra = template_fmt_args | {
                    "forward_name": za_name,
                    "forward_body": za_body,
                    "launch_bounds_str": launch_bounds_str or "__launch_bounds__(256) ",
                }
            else:
                za_tmpl = template_forward
                za_extra = template_fmt_args | {
                    "forward_name": za_name,
                    "forward_body": za_body,
                }
            hip_forward_param_roles[za_name] = {
                "any_indices": list(za_any_indices),
                "all_indices": list(za_all_indices),
                "nogs_2d": True if hip_nogs_2d else False,
            }
            s += "\n#if defined(__gfx1201__)\n" + za_tmpl.format(**za_extra) + "\n#endif\n"
    if (
        device == "cuda"
        and kernel.grid_stride
        and not is_external_constant_params_entry
        and not options["enable_backward"]
        and not template_fmt_args.get("layout_begin")
        and not forward_tile_storage_str
        and not forward_smem_spilling_str
        and hip_forward_param_roles is not None
    ):
        from warp._src.hip_branch_loop_opt import analyze_branch_loop_compact  # noqa: PLC0415

        bl_compact = analyze_branch_loop_compact(adj, options)
        if bl_compact is not None:
            compact_begin, compact_meta = bl_compact
            compact_body = adj.deterministic.kernel_locals(device) + codegen_func_forward(
                adj,
                func_type="kernel",
                device=device,
                grid_stride=True,
                group_scalar=hip_group_scalar_branches(adj),
                read_motion=True,
                lds_wrapper_out=None,
                hip_host_disjoint=True,
            )
            compact_name = template_fmt_args["forward_name"] + "_branch_loop_compact"
            compact_extra = template_fmt_args | {
                "forward_name": compact_name,
                "layout_begin": compact_begin,
                "layout_end": "",
                "forward_body": compact_body,
            }
            hip_forward_param_roles[compact_name] = compact_meta
            s += "\n#if defined(__gfx1201__)\n" + template_forward.format(**compact_extra) + "\n#endif\n"
    if (
        device == "cuda"
        and not is_external_constant_params_entry
        and hip_forward_param_roles is not None
        and str(options.get("output_arch", "")).partition(":")[0] == "gfx1201"
        and options.get("mode", "release") == "release"
    ):
        from warp._src.hip_graph_planner import extract_kernel_rw_meta  # noqa: PLC0415

        rw_meta = extract_kernel_rw_meta(adj, forward_body)
        if rw_meta is not None:
            hip_forward_param_roles[template_fmt_args["forward_name"] + "_rw_meta"] = rw_meta
        if (
            not kernel.grid_stride
            and (adj.kernel_dim == 1 or _hip_large_2d_scalar)
            and not options["enable_backward"]
            and not adj.get_total_required_shared()
            and not any(is_tile(var.type) or is_tile_stack(var.type) for var in adj.variables)
            and not forward_tile_storage_str
            and not forward_smem_spilling_str
            and not explicit_launch_bounds
            and "threadIdx" not in forward_body
            and "blockDim" not in forward_body
            and "__syncthreads" not in forward_body
        ):
            hip_forward_param_roles[template_fmt_args["forward_name"] + "_bd_agnostic"] = True
    return args_struct + s


def codegen_module(kernel, device, options):
    if device != "cpu":
        return ""

    # Update the module's options with the ones defined on the kernel, if any.
    options = options | kernel.options

    template = ""
    name = kernel.get_mangled_name()
    template_fmt_args = {
        "name": name,
        "launch_ndim": kernel.adj.kernel_dim,
    }

    if options["block_dim"] == 1:
        if cpu_linear_contiguous_specialization_candidate(kernel.adj, options["block_dim"]):
            contiguous_args = [
                arg for arg in kernel.adj.args if matches_array_class(arg.type, array) and arg.type.ndim == 1
            ]
            forward_conditions = []
            backward_conditions = []
            for arg in contiguous_args:
                dtype = Var.dtype_to_ctype(arg.type.dtype)
                forward_conditions.append(f"_wp_args->{arg.label}.strides[0] == (int)sizeof({dtype})")
                backward_conditions.append(f"_wp_args->{arg.label}.strides[0] == (int)sizeof({dtype})")
                backward_conditions.append(f"_wp_adj_args->{arg.label}.strides[0] == (int)sizeof({dtype})")

            # Read independent packed stride checks eagerly. A short-circuit chain can
            # make LLVM classify the contiguous task loop as cold and prevent inlining.
            # Retain the outer coordinate short circuit and keep launches larger than
            # INT_MAX on the size_t task loop.
            forward_condition = " & ".join(f"({condition})" for condition in forward_conditions)
            backward_condition = " & ".join(f"({condition})" for condition in backward_conditions)
            template_fmt_args["forward_dispatch"] = (
                "    const bool wp_linear_contiguous = dim->coord_mult == 1 && dim->size <= 0x7fffffff\n"
                f"        && ({forward_condition});\n"
                "    if (wp_linear_contiguous)\n"
                f"        {name}_cpu_forward_tasks<true>(dim, _wp_args);\n"
                "    else\n"
                f"        {name}_cpu_forward_tasks<false>(dim, _wp_args);"
            )
            template_fmt_args["backward_dispatch"] = (
                "    const bool wp_linear_contiguous = dim->coord_mult == 1 && dim->size <= 0x7fffffff\n"
                f"        && ({backward_condition});\n"
                "    if (wp_linear_contiguous)\n"
                f"        {name}_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);\n"
                "    else\n"
                f"        {name}_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);"
            )
        else:
            template_fmt_args["forward_dispatch"] = f"    {name}_cpu_forward_tasks<false>(dim, _wp_args);"
            template_fmt_args["backward_dispatch"] = (
                f"    {name}_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);"
            )

        template_fmt_args["forward_entry_body"] = f"    {name}_cpu_forward_dispatch(dim, _wp_args);"
        template_fmt_args["backward_entry_body"] = f"    {name}_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);"
        template += cpu_module_template_forward
    else:
        template_fmt_args["forward_entry_body"] = cpu_block_entry_body_forward.format(name=name).rstrip("\n")
        template_fmt_args["backward_entry_body"] = cpu_block_entry_body_backward.format(name=name).rstrip("\n")
        template += cpu_block_module_template_forward

    template += cpu_module_entry_template_forward
    if options["enable_backward"]:
        template += cpu_module_template_backward if options["block_dim"] == 1 else cpu_block_module_template_backward
        template += cpu_module_entry_template_backward

    s = template.format(**template_fmt_args)
    return s
