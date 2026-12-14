# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""General cold-branch two-kernel splitting for gfx1201 (HIP).

Splits monolithic 1D heavy kernels that have a pure fast path and a rarely-taken
heavy cold branch (e.g., GJK fast path vs EPA/multicontact/write_contact cold path)
into two sibling kernels in the same module:

  1. `<forward_name>_cold_fast`: executes only the pure fast path, dead-code
     eliminating the cold callees (dramatically reducing VGPR pressure and
     scratch spills) and wave-enqueuing indices that need the cold path into
     a persistent per-(device, kernel) device queue (`slow_q`, `slow_q_meta`).
  2. `<forward_name>_cold_slow`: exits immediately when `slow_q_meta[0] == 0`,
     otherwise drains `slow_q[0..n_q)` running the full original body, with a
     self-resetting last-block epilogue (zero `hipMemsetAsync` nodes).

Supports two general structural patterns:
  - Pattern 1: Grid-stride loop kernel (with optional wave filter compaction)
    calling a single heavy void `@wp.func` whose body has a pure prefix,
    a cold `if (cond_cold)` calling a heavy callee (`>= 500` transitive lines),
    `wp::where` phi merges, and a pure early-exit guard `if (cond_exit) return;`.
  - Pattern 2: 1D kernel (including `wg_filter_compact` kernels) containing a
    loop nest with no global writes inside the loop that calls a heavy `@wp.func`
    whose body has a pure fast branch `if (fast_cond) { ... return; }` before a
    heavy cold tail (`>= 500` transitive lines).
"""

from __future__ import annotations

import builtins
import os
import re

import warp.config
from warp._src.types import fixedarray, is_struct, is_tile, is_tile_stack

_FORBIDDEN_SIDE_EFFECT = ("array_store(", "atomic_", "wp::store(", "__syncthreads", "wp::tile_", "printf")
_LHS_RE = re.compile(r"^(var_\d+)\s*=")
_VAR_TOK_RE = re.compile(r"\b(var_\d+)\b")
_TID_RE = re.compile(r"^(var_\d+) = builtin_tid1d\(\);$")
_RNG_RE = re.compile(r"^(var_\d+) = wp::range\((var_\w+), (var_\w+), (var_\w+)\);$")
_ITER_CMP_RE = re.compile(r"^if \(iter_cmp\((var_\d+)\) == 0\) goto end_for_0;$")
_ITER_NEXT_RE = re.compile(r"^(var_\d+) = wp::iter_next\((var_\d+)\);$")
_IF_SKIP_RE = re.compile(r"^if \((var_\d+)\) \{$")
_IF_VAR_RE = re.compile(r"^if \((var_\d+)\) \{$")
_WHERE_RE = re.compile(r"^(var_\d+) = wp::where\((var_\d+), (var_\w+), (var_\w+)\);$")
_VOID_CALL_RE = re.compile(r"^([A-Za-z_]\w*)\((.*)\);$")
_START_FOR_RE = re.compile(r"^start_for_(\d+):;$")
_END_FOR_RE = re.compile(r"^end_for_(\d+):;$")
_VIEW_RE = re.compile(r"^(var_\d+) = wp::view\((var_\w+), (var_\d+)\);$")
_ATOMIC_ADD_RE = re.compile(r"^(var_\d+) = wp::atomic_add\(")


def _split_call_args(arg_str: str) -> list[str]:
    """Split a flat C++ argument list on top-level commas."""
    if not arg_str.strip():
        return []
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(arg_str):
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(arg_str[start:i].strip())
            start = i + 1
    parts.append(arg_str[start:].strip())
    return parts


def _transitive_lines(fn, cache: dict) -> int:
    if fn in cache:
        return cache[fn]
    seen: set = set()
    total = 0
    stack = [fn]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        fadj = getattr(cur, "adj", None)
        if fadj is not None and fadj.blocks:
            total += len(fadj.blocks[0].body_forward)
            stack.extend(fadj.called_user_functions)
    cache[fn] = total
    return total


def _is_func_pure(fn, cache: dict, visiting: set | None = None) -> builtins.bool:
    if fn in cache:
        return cache[fn]
    if visiting is None:
        visiting = set()
    if fn in visiting:
        return False
    fadj = getattr(fn, "adj", None)
    if fadj is None or not fadj.blocks:
        cache[fn] = False
        return False
    visiting.add(fn)
    for bl in fadj.blocks:
        for ln in bl.body_forward:
            s = ln.strip()
            if not s or s.startswith(("//", "#line")):
                continue
            if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT):
                visiting.remove(fn)
                cache[fn] = False
                return False
    for sub in fadj.called_user_functions:
        if not _is_func_pure(sub, cache, visiting):
            visiting.remove(fn)
            cache[fn] = False
            return False
    visiting.remove(fn)
    cache[fn] = True
    return True


def _emit_func_var_decls(fadj, indent: str = "    ") -> list[str] | None:
    from warp._src.codegen import constant_str  # noqa: PLC0415

    decls: list[str] = []
    for var in fadj.variables:
        if var in fadj.hip_elided_indices:
            continue
        if is_tile(var.type) or is_tile_stack(var.type):
            return None
        if isinstance(var.type, fixedarray):
            decls.append(f"{indent}{var.ctype()} {var.emit()}{{wp::no_init_t{{}}}};")
        elif var.constant is None:
            decls.append(f"{indent}{var.ctype()} {var.emit()};")
        else:
            decls.append(f"{indent}const {var.ctype()} {var.emit()} = {constant_str(var.constant)};")
    return decls


def _find_matching_brace(lines: list[str], open_idx: int) -> int | None:
    depth = 0
    for i in range(open_idx, len(lines)):
        s = lines[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        depth += s.count("{") - s.count("}")
        if depth == 0:
            return i
        if depth < 0:
            return None
    return None


def _next_code_idx(lines: list[str], start: int, end: int | None = None) -> int | None:
    lim = len(lines) if end is None else end
    i = start
    while i < lim:
        s = lines[i].strip()
        if s and not s.startswith(("//", "#line")):
            return i
        i += 1
    return None


def _wave_enqueue_snippet(pad: str, pred_expr: str, val_expr: str) -> list[str]:
    return [
        f"{pad}const unsigned int wp_cq_mask = static_cast<unsigned int>(__ballot({pred_expr}));",
        f"{pad}if (wp_cq_mask != 0u) {{",
        f"{pad}    const unsigned int wp_cq_cnt = __popc(wp_cq_mask);",
        f"{pad}    const unsigned int wp_cq_first = static_cast<unsigned int>(__ffs(wp_cq_mask) - 1);",
        f"{pad}    int wp_cq_base = 0;",
        f"{pad}    if ((threadIdx.x & 31u) == wp_cq_first) {{",
        f"{pad}        wp_cq_base = __hip_atomic_fetch_add(&var__wp_cold_meta.data[0], static_cast<int>(wp_cq_cnt), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
        f"{pad}    }}",
        f"{pad}    wp_cq_base = __shfl(wp_cq_base, static_cast<int>(wp_cq_first), 32);",
        f"{pad}    if ({pred_expr}) {{",
        f"{pad}        const int wp_cq_slot = wp_cq_base + static_cast<int>(__builtin_amdgcn_mbcnt_lo(wp_cq_mask, 0u));",
        f"{pad}        if (wp_cq_slot < var__wp_cold_q.shape[0]) {{",
        f"{pad}            var__wp_cold_q.data[wp_cq_slot] = {val_expr};",
        f"{pad}        }} else {{",
        f"{pad}            __hip_atomic_store(&var__wp_cold_meta.data[2], 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
        f"{pad}        }}",
        f"{pad}    }}",
        f"{pad}}}",
    ]


def _last_block_reset_snippet(pad: str) -> list[str]:
    return [
        f"{pad}__syncthreads();",
        f"{pad}if (threadIdx.x == 0) {{",
        f"{pad}    const int wp_cs_nblk = static_cast<int>(gridDim.x * gridDim.y * gridDim.z);",
        f"{pad}    if (__hip_atomic_fetch_add(&var__wp_cold_meta.data[1], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == wp_cs_nblk - 1) {{",
        f"{pad}        __hip_atomic_store(&var__wp_cold_meta.data[0], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
        f"{pad}        __hip_atomic_store(&var__wp_cold_meta.data[1], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
        f"{pad}        __hip_atomic_store(&var__wp_cold_meta.data[2], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
        f"{pad}        __hip_atomic_store(&var__wp_cold_meta.data[3], 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
        f"{pad}    }}",
        f"{pad}}}",
    ]


def _numeric_record_field(var):
    """Return a numeric object's size in 32-bit words, accepting no pointers or arrays."""
    ty = var.ctype()
    if ty in ("bool", "wp::float32", "wp::int32"):
        return 1
    vec = re.fullmatch(r"wp::vec_t<(\d+), wp::(?:float32|int32)>", ty)
    if vec:
        return int(vec[1])
    mat = re.fullmatch(r"wp::mat_t<(\d+), (\d+), wp::(?:float32|int32)>", ty)
    return int(mat[1]) * int(mat[2]) if mat else 0


# Recognize complete generated statements. Calls have flat SSA operands, and pointer
# temporaries may only be created by a typed address expression and consumed by load.
_RECORD_VALUE_OPS = frozenset(
    "abs add copy cross cw_mul div dot extract float int iter_next length max mul neg normalize range sign slice_t sqrt sub transpose unot where".split()
)
_RECORD_UPDATES = frozenset(("assign", "assign_inplace", "add_inplace"))
_RECORD_VAR = r"var_\w+"
_RECORD_CALL = re.compile(
    rf"((?:wp::)?[A-Za-z_]\w*(?:<[0-9]+>|<\d+, (?:\d+, )?wp::(?:float32|int32)>)?)"
    rf"\((({_RECORD_VAR})(?:, {_RECORD_VAR})*)?\)"
)
_RECORD_LABEL = r"(?:start|end)_(?:for|while)_\d+"
_RECORD_FLOW = re.compile(
    rf"(?:{_RECORD_LABEL}:;|goto {_RECORD_LABEL};|"
    rf"if \(iter_cmp\(({_RECORD_VAR})\) == 0\) goto {_RECORD_LABEL};|"
    rf"if \(\(({_RECORD_VAR})\) == false\) goto {_RECORD_LABEL};|if \(!?({_RECORD_VAR})\) \{{)"
)


def _checkpoint_pure_producer(fn):
    def supported_type(t):
        types = warp._src.types
        if types.is_native_type(t):
            return False
        if types.is_reference(t):
            return not types.is_reference(t.value_type) and supported_type(t.value_type)
        if types.is_array(t):
            return (
                types.matches_array_class(t, types.array)
                and not types.is_reference(t.dtype)
                and supported_type(t.dtype)
            )
        if isinstance(t, warp._src.codegen.Struct):
            return all(not types.is_reference(v.type) and supported_type(v.type) for v in t.vars.values())
        ctype = warp._src.codegen.Var.type_to_ctype(t)
        return ctype in ("bool", "wp::int32", "wp::float32", "wp::range_t", "wp::slice_t") or bool(
            re.fullmatch(r"wp::(?:vec_t<\d+, |mat_t<\d+, \d+, )wp::(?:int32|float32)>", ctype)
        )

    pending = [fn]
    seen = set()
    while pending:
        sub = pending.pop()
        if sub in seen:
            continue
        seen.add(sub)
        adj = sub.adj
        if (
            sub.native_snippet is not None
            or sub.replay_snippet is not None
            or not adj
            or len(adj.blocks) != 1
            or adj.ref_params
            or any("*" in v.ctype() or "&" in v.ctype() for v in [*adj.args, *(adj.return_var or ())])
        ):
            return False
        local = {v.emit(): v for v in [*adj.args, *adj.variables]}
        if any(not supported_type(v.type) for v in [*local.values(), *(adj.return_var or ())]):
            return False
        results = {f"ret_{i}": v for i, v in enumerate(adj.return_var or ())}
        funcs = {child.native_func: child for child in adj.called_user_functions}
        structs = {v.ctype() for v in local.values() if isinstance(v.type, warp._src.codegen.Struct)}
        # The builder records external builtin contracts as None. Require this independent
        # provenance check even when a custom builtin emits text identical to a Warp builtin.
        if adj.hip_scalar_calls is None or not adj.hip_scalar_calls <= (
            _RECORD_VALUE_OPS | _RECORD_UPDATES | structs | {"address", "load", "vector", "matrix", "slice", "bool"}
        ):
            return False
        args = {v.emit() for v in adj.args}
        pointers = {k for k, v in local.items() if "*" in v.ctype() or "&" in v.ctype()}
        defined_pointers = set()
        for line in adj.blocks[0].body_forward:
            code = line.strip()
            if "\n" in code or "\r" in code or code.endswith(("\\", "??/")):
                return False
            if not code or code.startswith("//") or re.fullmatch(r'#line [0-9]+(?: "[^"\n]*")?', code):
                continue
            if code in ("else {", "}", "return;"):
                continue
            flow = _RECORD_FLOW.fullmatch(code)
            if flow:
                if any(v not in local or v in pointers for v in flow.groups() if v is not None):
                    return False
                continue
            ret = re.fullmatch(rf"return ({_RECORD_VAR});", code)
            if ret:
                if ret[1] not in local or ret[1] in pointers:
                    return False
                continue
            field = re.fullmatch(rf"({_RECORD_VAR})\.(\w+) = ({_RECORD_VAR});", code)
            if field:
                instance = local.get(field[1])
                if not instance or not isinstance(instance.type, warp._src.codegen.Struct):
                    return False
                dst = instance.type.vars.get(field[2])
                src = local.get(field[3])
                if not dst or not src or not _numeric_record_field(dst) or dst.ctype() != src.ctype():
                    return False
                continue
            stmt = re.fullmatch(rf"(?:(ret_\d+|{_RECORD_VAR}) = )?([^;]+);", code)
            if not stmt:
                return False
            dest, rhs = stmt.groups()
            dv = local.get(dest) or results.get(dest)
            if dest is not None and (not dv or (dest in local and dv.constant is not None)):
                return False
            if rhs in local:
                if (
                    not dv
                    or rhs in pointers
                    or dest in pointers
                    or (
                        dv.ctype() != local[rhs].ctype()
                        and not {dv.ctype(), local[rhs].ctype()} <= {"bool", "wp::int32", "wp::float32"}
                    )
                ):
                    return False
                continue
            if dest in results:
                return False
            address = re.fullmatch(rf"&\(\(({_RECORD_VAR})\)\.(\w+)\)", rhs)
            if address:
                base = local.get(address[1])
                if (
                    dest not in pointers
                    or dest in defined_pointers
                    or not base
                    or not isinstance(base.type, warp._src.codegen.Struct)
                    or address[2] not in base.type.vars
                    or dv.ctype() != base.type.vars[address[2]].ctype() + "*"
                ):
                    return False
                defined_pointers.add(dest)
                continue
            comparison = re.fullmatch(rf"\(({_RECORD_VAR}) (?:==|!=|>|<|>=|<=) ({_RECORD_VAR})\)", rhs)
            logical = re.fullmatch(rf"({_RECORD_VAR}) (?:&&|\|\|) ({_RECORD_VAR})", rhs)
            if comparison or logical:
                if (
                    not dv
                    or dv.ctype() != "bool"
                    or any(
                        n not in local or not _numeric_record_field(local[n]) for n in (comparison or logical).groups()
                    )
                ):
                    return False
                continue
            call = _RECORD_CALL.fullmatch(rhs)
            if not call:
                return False
            name = call[1]
            ops = call[2].split(", ") if call[2] else []
            if any(v not in local for v in ops):
                return False
            if name == "wp::address":
                if (
                    dest not in pointers
                    or dest in defined_pointers
                    or len(ops) != 2
                    or pointers.intersection(ops)
                    or not warp._src.types.is_array(local[ops[0]].type)
                    or local[ops[1]].ctype() != "wp::int32"
                    or dv.ctype() != warp._src.codegen.Var.type_to_ctype(local[ops[0]].type.dtype) + "*"
                ):
                    return False
                defined_pointers.add(dest)
                continue
            if name == "wp::load":
                if (
                    not dv
                    or len(ops) not in (1, 3)
                    or ops[0] not in defined_pointers
                    or local[ops[0]].ctype() != dv.ctype() + "*"
                    or pointers.intersection(ops[1:])
                ):
                    return False
                continue
            if dest in pointers or pointers.intersection(ops):
                return False
            if name in funcs:
                callee = funcs[name].adj
                if not callee or callee.ref_params:
                    return False
                params = list(callee.args)
                outs = list(callee.return_var or ())
                if len(outs) == 1:
                    if not dv or dv.ctype() != outs[0].ctype():
                        return False
                elif dest is not None:
                    return False
                else:
                    out_actuals = ops[len(params) :]
                    if (
                        len(set(out_actuals)) != len(out_actuals)
                        or set(out_actuals) & (args | set(ops[: len(params)]))
                        or any(local[o].constant is not None for o in out_actuals)
                    ):
                        return False
                    params.extend(outs)
                if len(ops) != len(params) or any(
                    local[o].ctype() != p.ctype() for o, p in zip(ops, params, strict=True)
                ):
                    return False
            elif name.startswith("wp::") and name[4:] in _RECORD_UPDATES:
                if dest or not ops or not _numeric_record_field(local[ops[0]]) or local[ops[0]].constant is not None:
                    return False
            elif name.startswith("wp::") and (
                name[4:] in _RECORD_VALUE_OPS or re.fullmatch(r"wp::extract<[0-9]+>", name)
            ):
                if not dv:
                    return False
            elif dv and name == dv.ctype() and (name in structs or _numeric_record_field(dv)):
                pass
            else:
                return False
        pending.extend(adj.called_user_functions)
    return True


def _returned_input_fields(sub, result_i):
    """Prove the result is always a by-value input plus a finite set of direct field assignments."""
    adj = sub.adj
    lines = [l.strip() for l in adj.blocks[0].body_forward if l.strip() and not l.strip().startswith(("//", "#line"))]
    result = f"ret_{result_i}"
    arg_names = [a.emit() for a in adj.args]
    returned = set()
    for i, line in enumerate(lines):
        if line == "return;":
            n = len(adj.return_var)
            seq = lines[i - n : i]
            if len(seq) != n or not all(re.fullmatch(rf"ret_{j} = var_\w+;", x) for j, x in enumerate(seq)):
                return None
            returned.add(seq[result_i].split()[2][:-1])
    if lines[-1] != "return;" or len(returned) != 1:
        return None
    base = returned.pop()
    if base not in arg_names:
        return None
    formal = adj.args[arg_names.index(base)]
    if not isinstance(formal.type, warp._src.codegen.Struct) or formal.ctype() != adj.return_var[result_i].ctype():
        return None
    fields = set()
    readers = set()
    by_name = {s.native_func: s for s in adj.called_user_functions}
    for line in lines:
        if not re.search(rf"\b{base}\b", line):
            continue
        write = re.fullmatch(rf"{base}\.(\w+) = var_\w+;", line)
        if write:
            fields.add(write[1])
            continue
        read = re.fullmatch(rf"(var_\d+) = &\(\({base}\)\.\w+\);", line)
        if read:
            readers.add(read[1])
            continue
        if line == f"{result} = {base};":
            continue
        call = re.fullmatch(r"(?:var_\d+ = )?(\w+)\((.*)\);", line)
        if not call or call[1] not in by_name:
            return None
        operands = _split_call_args(call[2])
        if base not in operands or any(base in s and s != base for s in operands):
            return None
        args = by_name[call[1]].adj.args
        for ai, operand in enumerate(operands):
            if operand == base and (ai >= len(args) or args[ai].ctype() != formal.ctype()):
                return None
    # A pointer to an input field must be used exclusively by value loads.
    for ptr in readers:
        refs = [line for line in lines if re.search(rf"\b{ptr}\b", line)]
        if not all(
            re.fullmatch(rf"(?:{ptr} = &\(\({base}\)\.\w+\)|var_\d+ = wp::load\({ptr}\));", line) for line in refs
        ):
            return None
    if not fields.issubset(formal.type.vars):
        return None
    return arg_names.index(base), sorted(fields)


def _cold_record(fadj, cold_start, cold_end, cond, lines_cache, pure_cache):
    """Checkpoint a single heavy pure producer at top level immediately before the cold branch."""
    calls = {s.native_func: s for s in fadj.called_user_functions}
    lines = fadj.blocks[0].body_forward
    variables = {v.emit(): v for v in fadj.variables}
    candidates = []
    depth = 0
    for i, line in enumerate(lines[:cold_start]):
        code = line.strip()
        if not code or code.startswith(("//", "#line")):
            continue
        m = _VOID_CALL_RE.fullmatch(code)
        if depth == 0 and m and m[1] in calls and _transitive_lines(calls[m[1]], lines_cache) >= 500:
            candidates.append((i, calls[m[1]], _split_call_args(m[2])))
        depth += code.count("{") - code.count("}")
    if len(candidates) != 1:
        return None
    cut, sub, operands = candidates[0]
    if not _is_func_pure(sub, pure_cache) or not _checkpoint_pure_producer(sub):
        return None
    if any(
        "*" in a.ctype() or "&" in a.ctype() or warp._src.types.is_warp_function_annotation(a.type)
        for a in sub.adj.args
    ):
        return None
    n = len(sub.adj.args)
    actuals = {v.emit(): v for v in [*fadj.args, *fadj.variables]}
    if len(operands) < n or any(
        name not in actuals or actuals[name].ctype() != formal.ctype()
        for name, formal in zip(operands[:n], sub.adj.args, strict=True)
    ):
        return None
    outputs = operands[n:]
    if not outputs or len(outputs) != len(sub.adj.return_var or ()) or len(set(outputs)) != len(outputs):
        return None
    if set(outputs).intersection(operands[:n]) or not all(re.fullmatch(r"var_\w+", name) for name in operands):
        return None
    # Saving happens at the branch, so all producer outputs must still be unchanged there.
    for line in lines[cut + 1 : cold_start]:
        s = line.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        m = re.fullmatch(r"(var_\d+) = wp::(?:copy|int)\(var_\w+\);", s)
        if not m or m[1] in outputs:
            return None
    prior_tokens = {t for l in lines[:cut] if not l.strip().startswith(("//", "#line")) for t in _VAR_TOK_RE.findall(l)}
    if set(outputs) & prior_tokens:
        return None
    # The branch must preserve its predicate for the subsequent phi merges.
    if any(
        re.search(rf"\b{cond}\b", ln)
        for ln in lines[cold_start + 1 : cold_end]
        if not ln.strip().startswith(("//", "#line"))
    ):
        return None
    assignments = [m[1] for ln in lines[cut + 1 : cold_start] if (m := _LHS_RE.match(ln.strip()))]
    if assignments.count(cond) != 1:
        return None
    # For a recorded cold row, the false input to the immediate phi merges is dead.
    # Supply a defined numeric zero for where()'s unused argument.
    phi_indices = set()
    j = _next_code_idx(lines, cold_end + 1)
    while j is not None:
        m = _WHERE_RE.fullmatch(lines[j].strip())
        if not m or m[2] != cond:
            break
        if m[1] == cond:
            return None
        phi_indices.add(j)
        j = _next_code_idx(lines, j + 1)
    fields = []
    reconstruct = []

    def add_value(var, path):
        size = _numeric_record_field(var)
        if size:
            fields.append((path, size, var.ctype() == "bool"))
            return True
        if not isinstance(var.type, warp._src.codegen.Struct):
            return False
        return all(add_value(v, f"{path}.{name}") for name, v in var.type.vars.items())

    for i, name in enumerate(outputs):
        dst = variables.get(name)
        if dst is None or dst.ctype() != sub.adj.return_var[i].ctype():
            return None
        refs = {
            j
            for j in range(cut + 1, len(lines))
            if not lines[j].strip().startswith(("//", "#line")) and re.search(rf"\b{name}\b", lines[j])
        }
        if not refs:
            continue
        if (
            refs.issubset(phi_indices)
            and _numeric_record_field(dst)
            and all(
                (m := _WHERE_RE.fullmatch(lines[j].strip())) and m[4] == name and name not in m.groups()[:3]
                for j in refs
            )
        ):
            reconstruct.append(f"{name} = {{}};")
            continue
        if (
            dst.ctype() == "bool"
            and len(refs) == 1
            and lines[next(iter(refs))].strip() == f"{cond} = wp::copy({name});"
        ):
            reconstruct.append(f"{name} = true;")
            continue
        restore = _returned_input_fields(sub, i) if isinstance(dst.type, warp._src.codegen.Struct) else None
        if restore:
            arg_i, changed = restore
            reconstruct.append(f"{name} = {operands[arg_i]};")
            if not all(add_value(dst.type.vars[f], f"{name}.{f}") for f in changed):
                return None
        elif not add_value(dst, name):
            return None
    words = sum(n for _, n, _ in fields)
    if not 1 <= words <= 128:
        return None
    save, load = [], []
    offset = 0
    for path, size, is_bool in fields:
        index = f"wp_cp_slot + {offset} * wp_cp_stride"
        if is_bool:
            save.append(f"__builtin_memcpy(wp_cp_data + ({index}), &{path}, sizeof(bool));")
            load.append(f"__builtin_memcpy(&{path}, wp_cp_data + ({index}), sizeof(bool));")
        else:
            test = (
                f"static_assert(sizeof({path}) == {size} * sizeof(int) && __is_trivially_copyable(decltype({path})));"
            )
            save.append(test)
            # Use memcpy to preserve bits across integer storage. Adjacent replay lanes
            # access adjacent words in each component plane.
            for j in range(size):
                elt = f"wp_cp_data + (wp_cp_slot + {offset + j} * wp_cp_stride)"
                save.append(f"__builtin_memcpy({elt}, reinterpret_cast<const char*>(&{path}) + {4 * j}, 4);")
                load.append(f"__builtin_memcpy(reinterpret_cast<char*>(&{path}) + {4 * j}, {elt}, 4);")
        offset += size
    return cut, words, save, reconstruct + load


def _build_pattern1_fast_func(fn, lines_cache: dict, pure_cache: dict) -> tuple[str, str, str, int] | None:
    """Build `F_fast(...) -> bool` for Pattern 1.

    Matches a void `@wp.func` whose body has:
      1. Pure prefix (no side effects, no impure callees)
      2. First top-level `if (cond_cold) { ... }` (no `else`) calling a heavy callee (>= 500 lines)
      3. Contiguous `dst = wp::where(cond_cold, cold_v, fast_v);` phi merges
      4. Pure early-exit guard ending in `if (cond_exit) { return; }`
      5. Non-trivial tail after the early-exit guard.
    """
    fadj = getattr(fn, "adj", None)
    if (
        fadj is None
        or not fadj.blocks
        or fadj.uses_grad_call
        or (fadj.return_var is not None and len(fadj.return_var) > 0)
        or fadj.deterministic.enabled
    ):
        return None

    f_lines = fadj.blocks[0].body_forward
    impure_tokens = tuple(f"{sub.native_func}(" for sub in fadj.called_user_functions if not _is_func_pure(sub, pure_cache))
    heavy_tokens = tuple(
        f"{sub.native_func}(" for sub in fadj.called_user_functions if _transitive_lines(sub, lines_cache) >= 500
    )
    if not heavy_tokens:
        return None

    # 1. Scan pure prefix until first top-level `if (cond_cold) {` that contains a heavy callee.
    depth = 0
    cold_start = cold_end = None
    cond_cold = None
    i = 0
    while i < len(f_lines):
        s = f_lines[i].strip()
        if not s or s.startswith(("//", "#line")):
            i += 1
            continue
        if depth == 0:
            m_if = _IF_VAR_RE.fullmatch(s)
            if m_if:
                end_i = _find_matching_brace(f_lines, i)
                if end_i is None:
                    return None
                block_text = "\n".join(f_lines[i + 1 : end_i])
                if any(tok in block_text for tok in heavy_tokens):
                    # Reject if followed by an `else` branch.
                    nxt = _next_code_idx(f_lines, end_i + 1)
                    if nxt is not None and f_lines[nxt].strip().startswith("else"):
                        return None
                    cold_start, cold_end, cond_cold = i, end_i, m_if[1]
                    break
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or "goto " in s or s == "return;":
            return None
        if any(tok in s for tok in impure_tokens):
            return None
        depth += s.count("{") - s.count("}")
        if depth < 0:
            return None
        i += 1

    if cold_start is None or cold_end is None or cond_cold is None:
        return None

    # 2. Collect contiguous `dst = wp::where(cond_cold, cold_v, fast_v);` after cold_end.
    where_rewrites: list[str] = []
    pos = cold_end + 1
    while pos < len(f_lines):
        s = f_lines[pos].strip()
        if not s or s.startswith(("//", "#line")):
            pos += 1
            continue
        mw = _WHERE_RE.fullmatch(s)
        if mw and mw[2] == cond_cold:
            where_rewrites.append(f"    {mw[1]} = {mw[4]};")
            pos += 1
            continue
        break

    # 3. Scan pure statements after `wp::where` up to top-level `if (cond_exit) { return; }`.
    exit_lines: list[str] = []
    found_exit = False
    depth = 0
    while pos < len(f_lines):
        s = f_lines[pos].strip()
        if not s or s.startswith(("//", "#line")):
            pos += 1
            continue
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or "goto " in s or any(tok in s for tok in impure_tokens):
            return None
        if depth == 0:
            m_if = _IF_VAR_RE.fullmatch(s)
            if m_if:
                end_i = _find_matching_brace(f_lines, pos)
                if end_i is None:
                    return None
                inner_idx = _next_code_idx(f_lines, pos + 1, end_i)
                if inner_idx is not None and f_lines[inner_idx].strip() == "return;":
                    inner_after = _next_code_idx(f_lines, inner_idx + 1, end_i)
                    if inner_after is None:
                        exit_lines.append(f"    if ({m_if[1]}) return false;")
                        pos = end_i + 1
                        found_exit = True
                        break
        exit_lines.append("    " + f_lines[pos])
        depth += s.count("{") - s.count("}")
        if depth < 0:
            return None
        pos += 1

    if not found_exit:
        return None

    # Require non-trivial tail after the early-exit guard.
    tail_code = [
        ln.strip() for ln in f_lines[pos:] if ln.strip() and not ln.strip().startswith(("//", "#line"))
    ]
    if len(tail_code) < 5:
        return None

    var_decls = _emit_func_var_decls(fadj, indent="    ")
    if var_decls is None:
        return None

    # Build formal arguments (by value; function is __forceinline__ so copies are eliminated).
    formal_args: list[str] = []
    for arg in fadj.args:
        if warp._src.types.is_warp_function_annotation(arg.type):
            continue
        if is_tile(arg.type) or is_tile_stack(arg.type):
            return None
        formal_args.append(f"    {arg.ctype()} {arg.emit()}")

    fast_name = f"{fn.native_func}_wp_cold_fast"
    prefix_lines = ["    " + ln for ln in f_lines[:cold_start] if not ln.lstrip().startswith("#line")]

    func_lines = [
        f"static __device__ __forceinline__ bool {fast_name}(",
        ",\n".join(formal_args) + ")",
        "{",
        *var_decls,
        *prefix_lines,
        f"    if ({cond_cold}) return true;",
        *where_rewrites,
        *exit_lines,
        "    return true;",
        "}",
    ]
    record = _cold_record(fadj, cold_start, cold_end, cond_cold, lines_cache, pure_cache)
    if not record:
        return fast_name, "\n".join(func_lines) + "\n", "", 0
    cut, words, save, load = record
    record_args = [
        "    int wp_cp_idx",
        "    wp::array_t<wp::int32> var__wp_cold_q",
        "    wp::array_t<wp::int32> var__wp_cold_meta",
    ]
    # Classify and enqueue at a single call site so the producer results remain in scope.
    # A record is optional: excess rows retain the original index and replay the whole producer.
    write = "            var__wp_cold_q.data[wp_cq_slot] = wp_cp_idx;"
    enq = _wave_enqueue_snippet("", "true", "wp_cp_idx")
    enq[enq.index(write) : enq.index(write) + 1] = [
        "            if (wp_cp_cold && wp_cq_slot < wp_cp_stride) {",
        "                const int wp_cp_slot = wp_cq_slot;",
        "                int* wp_cp_data = var__wp_cold_meta.data + 4;",
        *["                " + line for line in save],
        "                var__wp_cold_q.data[wp_cq_slot] = ~wp_cp_idx;",
        "            } else {",
        "                var__wp_cold_q.data[wp_cq_slot] = wp_cp_idx;",
        "            }",
    ]
    fast_src = "\n".join(
        [
            f"static __device__ __forceinline__ void {fast_name}(",
            ",\n".join(formal_args + record_args) + ")",
            "{",
            *var_decls,
            *prefix_lines,
            f"    const bool wp_cp_cold = {cond_cold};",
            "    if (!wp_cp_cold) {",
            *where_rewrites,
            *[line.replace("return false;", "return;") for line in exit_lines],
            "    }",
            f"    const int wp_cp_stride = (var__wp_cold_meta.shape[0] - 4) / {words};",
            *enq,
            "}",
        ]
    )
    replay_src = "\n".join(
        [
            f"static __device__ __forceinline__ void {fast_name}_replay(",
            ",\n".join([*formal_args, "    const int* wp_cp_data", "    int wp_cp_stride", "    int wp_cp_slot"]) + ")",
            "{",
            *var_decls,
            *f_lines[:cut],
            "    if (wp_cp_slot >= 0) {",
            *["        " + line for line in load],
            "    } else {",
            "    " + f_lines[cut],
            "    }",
            *f_lines[cut + 1 :],
            "}",
        ]
    )
    return fast_name, fast_src + "\n", replay_src + "\n", words


def _only_range_uses_tid(body, tid_var, tid_line, rng_line):
    """Candidate compaction can change the physical thread running each iteration."""
    for i, line in enumerate(body):
        stmt = line.strip()
        if i in (tid_line, rng_line) or not stmt or stmt.startswith(("//", "#line")):
            continue
        # Include multi-result calls and predicates computed before the loop.
        if "builtin_tid" in stmt or tid_var in _VAR_TOK_RE.findall(stmt):
            return False
    return True


def _project_pattern1_grid_stride(
    adj,
    options: dict,
    forward_name: str,
    forward_args: str,
    lines_cache: dict,
    pure_cache: dict,
) -> tuple[str, dict] | None:
    """Pattern 1: Grid-stride loop calling a single heavy void `@wp.func`."""
    body = adj.blocks[0].body_forward

    tid_var = None
    tid_line = None
    start_for = None
    end_for = None
    for i, line in enumerate(body):
        s = line.strip()
        if tid_var is None:
            mt = _TID_RE.fullmatch(s)
            if mt:
                tid_var = mt[1]
                tid_line = i
        if s == "start_for_0:;":
            if start_for is not None:
                return None
            start_for = i
        elif s == "end_for_0:;":
            if end_for is not None:
                return None
            end_for = i

    if tid_var is None or tid_line is None or start_for is None or end_for is None or not (tid_line < start_for < end_for):
        return None

    # Nothing meaningful after end_for_0.
    if _next_code_idx(body, end_for + 1) is not None:
        return None

    # Match `rng_var = wp::range(tid_var, lim_var, stride_var);` before `start_for_0:;`.
    rng_var = lim_var = stride_var = None
    rng_line = None
    for i in range(start_for - 1, tid_line, -1):
        s = body[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        mr = _RNG_RE.fullmatch(s)
        if mr and mr[2] == tid_var:
            rng_var, lim_var, stride_var = mr[1], mr[3], mr[4]
            rng_line = i
        break
    if rng_var is None or rng_line is None:
        return None

    if tid_var in (lim_var, stride_var) or not _only_range_uses_tid(body, tid_var, tid_line, rng_line):
        return None

    uniform_pre_lines: list[str] = []
    for i in range(tid_line + 1, rng_line):
        s = body[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if re.search(r"\b(?:return|if)\b", s) or any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT):
            return None
        uniform_pre_lines.append(body[i])

    idx_cmp = _next_code_idx(body, start_for + 1, end_for)
    if idx_cmp is None:
        return None
    mc = _ITER_CMP_RE.fullmatch(body[idx_cmp].strip())
    if not mc or mc[1] != rng_var:
        return None

    idx_next = _next_code_idx(body, idx_cmp + 1, end_for)
    if idx_next is None:
        return None
    mn = _ITER_NEXT_RE.fullmatch(body[idx_next].strip())
    if not mn or mn[2] != rng_var:
        return None
    idx_var = mn[1]

    back_goto = end_for - 1
    while back_goto > idx_next and (not body[back_goto].strip() or body[back_goto].strip().startswith(("//", "#line"))):
        back_goto -= 1
    if back_goto <= idx_next or body[back_goto].strip() != "goto start_for_0;":
        return None

    # Detect optional leading `if (skip_var) { goto start_for_0; }` filter.
    cont_start = cont_end = skip_var = None
    depth = 0
    for i in range(idx_next + 1, back_goto):
        s = body[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if depth == 0:
            ms = _IF_SKIP_RE.fullmatch(s)
            if ms:
                j = _next_code_idx(body, i + 1, back_goto)
                if j is not None and body[j].strip() == "goto start_for_0;":
                    k = _next_code_idx(body, j + 1, back_goto)
                    if k is not None and body[k].strip() == "}":
                        cont_start, cont_end, skip_var = i, k, ms[1]
                        break
        depth += s.count("{") - s.count("}")

    if cont_start is not None and cont_end is not None and skip_var is not None:
        filter_lines = body[idx_next + 1 : cont_start]
        heavy_lines = body[cont_end + 1 : back_goto]
    else:
        filter_lines = []
        skip_var = None
        heavy_lines = body[idx_next + 1 : back_goto]

    if not heavy_lines:
        return None

    # Verify filter_lines is pure & side-effect-free.
    callee_by_name = {fn.native_func: fn for fn in adj.called_user_functions}
    callee_call_tokens = tuple(f"{name}(" for name in callee_by_name)
    forbidden_filter = _FORBIDDEN_SIDE_EFFECT + ("goto ", "return;")
    for line in filter_lines:
        s = line.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if any(tok in s for tok in forbidden_filter) or any(tok in s for tok in callee_call_tokens):
            return None

    # Find the single final void call `F(...)` in heavy_lines.
    last_code_idx = None
    for i in range(len(heavy_lines) - 1, -1, -1):
        s = heavy_lines[i].strip()
        if s and not s.startswith(("//", "#line")):
            last_code_idx = i
            break
    if last_code_idx is None:
        return None

    m_call = _VOID_CALL_RE.fullmatch(heavy_lines[last_code_idx].strip())
    if not m_call:
        return None
    target_fn = callee_by_name.get(m_call[1])
    if target_fn is None or _transitive_lines(target_fn, lines_cache) < 1500:
        return None

    # Verify all statements in heavy_lines before target_fn call are pure and have no jumps/returns.
    impure_callee_tokens = tuple(
        f"{name}(" for name, fn in callee_by_name.items() if not _is_func_pure(fn, pure_cache)
    )
    for i in range(last_code_idx):
        s = heavy_lines[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or "goto " in s or s == "return;":
            return None
        if any(tok in s for tok in impure_callee_tokens):
            return None

    # Verify no loop-carried state across iterations.
    loop_defined: set[str] = {idx_var}
    for line in filter_lines + heavy_lines:
        s = line.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        ml = _LHS_RE.match(s)
        if ml:
            loop_defined.add(ml[1])
    seen_def: set[str] = {idx_var}
    for line in filter_lines + heavy_lines:
        s = line.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        ml = _LHS_RE.match(s)
        rhs = s[ml.end() :] if ml else s
        for tok in _VAR_TOK_RE.findall(rhs):
            if tok in loop_defined and tok not in seen_def:
                return None
        if ml:
            seen_def.add(ml[1])

    # Build F_fast(...) -> bool.
    built = _build_pattern1_fast_func(target_fn, lines_cache, pure_cache)
    if built is None:
        return None
    fast_fn_name, fast_fn_src, replay_src, record_words = built

    # Compute reload_lines from filter_lines needed by heavy_lines.
    heavy_uses: set[str] = set()
    for line in heavy_lines:
        s = line.strip()
        if s and not s.startswith(("//", "#line")):
            heavy_uses.update(_VAR_TOK_RE.findall(s))
    heavy_uses.discard(idx_var)

    reload_lines: list[str] = []
    if filter_lines:
        last_needed = -1
        for i, line in enumerate(filter_lines):
            s = line.strip()
            if not s or s.startswith(("//", "#line")):
                continue
            ml = _LHS_RE.match(s)
            if ml and ml[1] in heavy_uses:
                last_needed = i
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

    var_decls = _emit_func_var_decls(adj, indent="    ")
    if var_decls is None:
        return None

    # Determine Kernel A block_dim (default 128, A/B testable via env var).
    fast_bd = int(os.environ.get("WARP_HIP_COLD_SPLIT_FAST_BD", "128"))
    if fast_bd not in (32, 64, 128, 256):
        fast_bd = 128
    max_waves = fast_bd // 32
    q_size = 64 * max_waves

    # Check if stride_var is a scalar int kernel arg not used in the loop body;
    # if so, Kernel A can use `gridDim.x * blockDim.x` as its stride and launch
    # at full CU occupancy (verified at runtime: `arg_val == bounds.size`).
    stride_arg_idx = None
    body_uses_stride = any(
        re.search(rf"\b{re.escape(stride_var)}\b", ln)
        for ln in (filter_lines + heavy_lines)
        if ln.strip() and not ln.strip().startswith(("//", "#line"))
    )
    if not body_uses_stride:
        for ai, arg in enumerate(adj.args):
            if arg.emit() == stride_var and arg.type in (builtins.int, warp._src.types.int32):
                stride_arg_idx = ai
                break

    heavy_prefix = [ln for ln in heavy_lines[:last_code_idx] if not ln.lstrip().startswith("#line")]
    reload_clean = [ln for ln in reload_lines if not ln.lstrip().startswith("#line")]
    filter_clean = [ln for ln in filter_lines if not ln.lstrip().startswith("#line")]
    pre_loop_clean = [ln for ln in body[:start_for] if not ln.lstrip().startswith("#line")]
    uniform_pre_clean = [ln for ln in uniform_pre_lines if not ln.lstrip().startswith("#line")]
    call_args_str = m_call[2]

    extra_args = (
        f"{forward_args},\n"
        f"    wp::array_t<wp::int32> var__wp_cold_q,\n"
        f"    wp::array_t<wp::int32> var__wp_cold_meta"
    )

    fast_name = forward_name + "_cold_fast"
    slow_name = forward_name + "_cold_slow"

    # Build Kernel A (`_cold_fast`).
    use_grid_stride_fast = stride_arg_idx is not None
    fast_stride_expr = "wp_fc_grid_stride" if use_grid_stride_fast else stride_var
    if record_words:
        fast_op = f"{fast_fn_name}({call_args_str}, {idx_var}, var__wp_cold_q, var__wp_cold_meta);"
        enq = []
    else:
        fast_op = f"wp_cold_need = {fast_fn_name}({call_args_str});"
        enq = _wave_enqueue_snippet("        ", "wp_cold_need", idx_var)
    if filter_clean and skip_var is not None:
        grid = ["    const wp::int32 wp_fc_grid_stride = static_cast<wp::int32>(gridDim.x * blockDim.x);"]
        if use_grid_stride_fast and record_words:
            # A nearly full single pass leaves the filter queue no work to
            # compact. Give each wave three or four chunks in that regime.
            # Keep the full grid for smaller inputs and multi-pass workloads.
            grid = [
                "    const wp::int32 wp_fc_width = static_cast<wp::int32>(gridDim.x * blockDim.x);",
                f"    const bool wp_fc_fold = {lim_var} > wp_fc_width / 2 && {lim_var} <= wp_fc_width;",
                "    const unsigned wp_fc_blocks = wp_fc_fold ? (gridDim.x + 3u) / 4u : gridDim.x;",
                "    if (blockIdx.x >= wp_fc_blocks) return;",
                "    const wp::int32 wp_fc_grid_stride = static_cast<wp::int32>(wp_fc_blocks * blockDim.x);",
            ]
        fast_loop = [
            f"    __shared__ wp::int32 wp_fc_q[{q_size}];",
            "    const unsigned int wp_fc_max = __popc(static_cast<unsigned int>(__ballot(true)));",
            "    unsigned int wp_fc_cnt = 0u;",
            *grid,
            f"    wp::int32 wp_fc_base = __builtin_amdgcn_readfirstlane({tid_var});",
            f"    while ({stride_var} > 0) {{",
            f"        while (wp_fc_cnt < wp_fc_max && wp_fc_base < {lim_var}) {{",
            "            const unsigned int wp_fc_lane = threadIdx.x & 31u;",
            "            const wp::int32 wp_fc_idx = wp_fc_base + static_cast<wp::int32>(wp_fc_lane);",
            f"            wp_fc_base += {fast_stride_expr};",
            "            bool wp_fc_pass = false;",
            f"            if (wp_fc_idx < {lim_var}) {{",
            f"                {idx_var} = wp_fc_idx;",
            *[f"                {ln.strip()}" for ln in filter_clean],
            f"                wp_fc_pass = !{skip_var};",
            "            }",
            "            const unsigned int wp_fc_mask = static_cast<unsigned int>(__ballot(wp_fc_pass));",
            "            const unsigned int wp_fc_npass = __popc(wp_fc_mask);",
            "            if (wp_fc_pass) {",
            "                const unsigned int wp_fc_rank = __builtin_amdgcn_mbcnt_lo(wp_fc_mask, 0u);",
            "                wp_fc_q[(threadIdx.x >> 5) * 64u + wp_fc_cnt + wp_fc_rank] = wp_fc_idx;",
            "            }",
            "            wp_fc_cnt += wp_fc_npass;",
            "        }",
            "        if (wp_fc_cnt == 0u) break;",
            "        __builtin_amdgcn_wave_barrier();",
            '        asm volatile("" ::: "memory");',
            "        const unsigned int wp_fc_take = (wp_fc_cnt >= wp_fc_max) ? wp_fc_max : wp_fc_cnt;",
            "        wp_fc_cnt -= wp_fc_take;",
            "        const unsigned int wp_fc_lane2 = threadIdx.x & 31u;",
            *([] if record_words else ["        bool wp_cold_need = false;"]),
            "        if (wp_fc_lane2 < wp_fc_take) {",
            f"            {idx_var} = wp_fc_q[(threadIdx.x >> 5) * 64u + wp_fc_cnt + wp_fc_lane2];",
            *[f"            {ln.strip()}" for ln in reload_clean],
            *[f"            {ln.strip()}" for ln in heavy_prefix],
            f"            {fast_op}",
            "        }",
            *enq,
            "    }",
        ]
    else:
        fast_loop = [
            "    const wp::int32 wp_fc_grid_stride = static_cast<wp::int32>(gridDim.x * blockDim.x);",
            f"    for ({idx_var} = {tid_var}; {stride_var} > 0 && {idx_var} < {lim_var}; {idx_var} += {fast_stride_expr}) {{",
            *[f"        {ln.strip()}" for ln in heavy_prefix],
            *([] if record_words else ["        bool wp_cold_need;"]),
            f"        {fast_op}",
            *enq,
            "    }",
        ]

    kernel_a_guard = (
        ""
        if use_grid_stride_fast
        else "    if (_idx >= dim.size) return;\n"
    )
    kernel_a = "\n".join(
        [
            f'extern "C" __launch_bounds__({fast_bd}) __global__ void {fast_name}(',
            f"    {extra_args})",
            "{",
            "    const size_t _idx = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * static_cast<size_t>(gridDim.x * blockDim.x) + static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);",
            *(["    if (_idx >= dim.size) return;"] if not use_grid_stride_fast else []),
            *var_decls,
            *[f"    {ln.strip()}" for ln in pre_loop_clean],
            *fast_loop,
            "}",
        ]
    )

    # Build Kernel B (`_cold_slow`) with a single unified call site and wave32 dynamic work-stealing
    # to avoid double-inlining `target_fn` and eliminate heavy tail-wave stragglers.
    heavy_all_clean = [ln for ln in heavy_lines if not ln.lstrip().startswith("#line")]
    ovf_filter_lines = (
        [
            *[f"                {ln.strip()}" for ln in filter_clean],
            f"                wp_cs_run = !{skip_var};",
        ]
        if (filter_clean and skip_var is not None)
        else []
    )
    if record_words:
        heavy_all_clean = [
            *heavy_prefix,
            f"{fast_fn_name}_replay({call_args_str}, var__wp_cold_meta.data + 4, (var__wp_cold_meta.shape[0] - 4) / {record_words}, wp_cp_slot);",
        ]
    kernel_b = "\n".join(
        [
            f'extern "C" __launch_bounds__(64) __global__ void {slow_name}(',
            f"    {extra_args})",
            "{",
            "    int wp_cs_nq = __hip_atomic_load(&var__wp_cold_meta.data[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq <= 0) return;",
            "    const int wp_cs_ovf = __hip_atomic_load(&var__wp_cold_meta.data[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq > var__wp_cold_q.shape[0]) wp_cs_nq = var__wp_cold_q.shape[0];",
            *var_decls,
            *[f"    {ln.strip()}" for ln in uniform_pre_clean],
            "    const unsigned int wp_cs_lane = threadIdx.x & 31u;",
            f"    const int wp_cs_lim = (wp_cs_ovf != 0) ? static_cast<int>({lim_var}) : wp_cs_nq;",
            # Spread sparse, divergent replays across the available waves. Use a
            # single queue-wide batch size so slots remain disjoint and exhaustive.
            # Moderately filled queues still limit contention on the counter.
            # Idle blocks still participate in the last-block reset.
            "    const bool wp_cs_small = wp_cs_lim <= static_cast<long long>(gridDim.x) * blockDim.x / 2;",
            "    const long long wp_cs_waves = static_cast<long long>(gridDim.x) * (blockDim.x >> 5);",
            "    const int wp_cs_batch = wp_cs_lim <= wp_cs_waves ? 1 : (wp_cs_lim <= 2 * wp_cs_waves ? 2 : (wp_cs_lim <= 4 * wp_cs_waves ? 4 : 32));",
            "    while (!wp_cs_small || wp_cs_batch < 32 || blockIdx.x < (gridDim.x + 3u) / 4u) {",
            "        int wp_cs_base = 0;",
            "        if (wp_cs_lane == 0u) {",
            "            wp_cs_base = __hip_atomic_fetch_add(&var__wp_cold_meta.data[3], wp_cs_batch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
            "        }",
            "        wp_cs_base = __builtin_amdgcn_readlane(wp_cs_base, 0);",
            "        if (wp_cs_base >= wp_cs_lim) break;",
            "        const int wp_cs_qi = wp_cs_base + static_cast<int>(wp_cs_lane);",
            "        if (static_cast<int>(wp_cs_lane) < wp_cs_batch && wp_cs_qi < wp_cs_lim) {",
            *(["            int wp_cp_slot = -1;"] if record_words else []),
            "            bool wp_cs_run = true;",
            "            if (wp_cs_ovf == 0) {",
            f"                {idx_var} = var__wp_cold_q.data[wp_cs_qi];",
            *([f"                if ({idx_var} < 0) {{ {idx_var} = ~{idx_var}; wp_cp_slot = wp_cs_qi; }}"] if record_words else []),
            *[f"                {ln.strip()}" for ln in reload_clean],
            "            } else {",
            f"                {idx_var} = wp_cs_qi;",
            *ovf_filter_lines,
            "            }",
            "            if (wp_cs_run) {",
            *[f"                {ln.strip()}" for ln in heavy_all_clean],
            "            }",
            "        }",
            "    }",
            *_last_block_reset_snippet("    "),
            "}",
        ]
    )

    force_inline_funcs = [target_fn.native_func]
    for sub in target_fn.adj.called_user_functions:
        if _transitive_lines(sub, lines_cache) >= 200 and f"{sub.native_func}(" in fast_fn_src:
            force_inline_funcs.append(sub.native_func)

    meta = {
        "pattern": 1,
        "record_words": record_words,
        "fast_name": fast_name,
        "slow_name": slow_name,
        "fast_block_dim": fast_bd,
        "slow_block_dim": 64,
        "num_args": len(adj.args),
        "fast_writes_user_arrays": False,
        "wg_filter_compact": False,
        "stride_arg_idx": stride_arg_idx,
        "force_inline_funcs": force_inline_funcs,
    }
    return f"{fast_fn_src}\n{replay_src}\n{kernel_a}\n\n{kernel_b}\n", meta


def _build_pattern2_fast_func(fn, lines_cache: dict, pure_cache: dict) -> tuple[str, str, list[int]] | None:
    """Build `G_fast(...) -> bool` for Pattern 2.

    Matches a `@wp.func` whose body has:
      1. Pure prefix (no side effects, no impure callees)
      2. A top-level `if (fast_cond) { ... return; }` fast branch (any nested
         `if (sub_cond) { <impure> }` inside it is converted to `if (sub_cond) return true;`
         so `G_fast` is 100% pure!)
      3. A cold tail after `if (fast_cond) { ... }` calling a heavy `@wp.func` (>= 500 lines).

    Returns `(fast_name, fast_src, used_input_arg_indices)` where `used_input_arg_indices`
    lists the indices into `fn.adj.args` (non-function-annotation) that are actually
    referenced by `G_fast`.
    """
    fadj = getattr(fn, "adj", None)
    if (
        fadj is None
        or not fadj.blocks
        or fadj.uses_grad_call
        or fadj.deterministic.enabled
        or fadj.return_var is None
        or len(fadj.return_var) < 2
    ):
        return None

    f_lines = fadj.blocks[0].body_forward
    impure_tokens = tuple(f"{sub.native_func}(" for sub in fadj.called_user_functions if not _is_func_pure(sub, pure_cache))
    heavy_tokens = tuple(
        f"{sub.native_func}(" for sub in fadj.called_user_functions if _transitive_lines(sub, lines_cache) >= 500
    )

    # 1. Scan pure prefix up to top-level `if (fast_cond) { ... return; }` followed by a heavy tail.
    #    Tiny pure early-return guards (e.g. `if (!enabled) { return zero; }`) before the main
    #    fast branch are permitted in the prefix and rewritten to `return false;`.
    depth = 0
    fast_start = fast_end = None
    fast_cond = None
    fallback_fast: tuple[int, int, str] | None = None
    i = 0
    while i < len(f_lines):
        s = f_lines[i].strip()
        if not s or s.startswith(("//", "#line")):
            i += 1
            continue
        if depth == 0:
            m_if = _IF_VAR_RE.fullmatch(s)
            if m_if:
                end_i = _find_matching_brace(f_lines, i)
                if end_i is None:
                    return None
                # Check if this if-block ends with `return;` and is followed by a heavy tail.
                last_inner = end_i - 1
                while last_inner > i and (not f_lines[last_inner].strip() or f_lines[last_inner].strip().startswith(("//", "#line"))):
                    last_inner -= 1
                tail_code_lines = sum(
                    1
                    for ln in f_lines[end_i + 1 :]
                    if ln.strip() and not ln.strip().startswith(("//", "#line"))
                )
                tail_text = "\n".join(f_lines[end_i + 1 :])
                tail_is_heavy = (
                    (bool(heavy_tokens) and any(tok in tail_text for tok in heavy_tokens))
                    or tail_code_lines >= 500
                )
                if last_inner > i and f_lines[last_inner].strip() == "return;" and tail_is_heavy:
                    inner_code_lines = sum(
                        1
                        for ln in f_lines[i + 1 : end_i]
                        if ln.strip() and not ln.strip().startswith(("//", "#line"))
                    )
                    if inner_code_lines >= 40:
                        fast_start, fast_end, fast_cond = i, end_i, m_if[1]
                        break
                    if fallback_fast is None:
                        fallback_fast = (i, end_i, m_if[1])
                    # Verify this small early-return guard is pure, then continue scanning prefix.
                    guard_text = "\n".join(f_lines[i + 1 : end_i])
                    if (
                        any(tok in guard_text for tok in _FORBIDDEN_SIDE_EFFECT)
                        or "goto " in guard_text
                        or any(tok in guard_text for tok in impure_tokens)
                    ):
                        break
                    i = end_i + 1
                    continue
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or "goto " in s or s == "return;":
            break
        if any(tok in s for tok in impure_tokens):
            break
        depth += s.count("{") - s.count("}")
        if depth < 0:
            return None
        i += 1

    if fast_start is None and fallback_fast is not None:
        fast_start, fast_end, fast_cond = fallback_fast
    if fast_start is None or fast_end is None or fast_cond is None:
        return None

    # 2. Rewrite body of `if (fast_cond) { ... }`:
    #    - Any nested `if (sub_cond) { <impure> }` -> `if (sub_cond) return true;`
    #      and immediately following `dst = wp::where(sub_cond, cold_v, fast_v);` -> `dst = fast_v;`.
    #    - Final `return;` -> `return false;`.
    inner_lines = f_lines[fast_start + 1 : fast_end]
    rewritten_inner: list[str] = []
    j = 0
    inner_depth = 0
    while j < len(inner_lines):
        s = inner_lines[j].strip()
        if not s or s.startswith(("//", "#line")):
            j += 1
            continue
        if inner_depth == 0:
            m_sub = _IF_VAR_RE.fullmatch(s)
            if m_sub:
                sub_end = _find_matching_brace(inner_lines, j)
                if sub_end is None:
                    return None
                sub_text = "\n".join(inner_lines[j + 1 : sub_end])
                sub_impure = any(tok in sub_text for tok in _FORBIDDEN_SIDE_EFFECT) or any(
                    tok in sub_text for tok in impure_tokens
                )
                if sub_impure:
                    # Reject if followed by an `else`.
                    nxt = _next_code_idx(inner_lines, sub_end + 1)
                    if nxt is not None and inner_lines[nxt].strip().startswith("else"):
                        return None
                    sub_cond = m_sub[1]
                    rewritten_inner.append(f"        if ({sub_cond}) return true;")
                    j = sub_end + 1
                    while j < len(inner_lines):
                        ws = inner_lines[j].strip()
                        if not ws or ws.startswith(("//", "#line")):
                            j += 1
                            continue
                        mw = _WHERE_RE.fullmatch(ws)
                        if mw and mw[2] == sub_cond:
                            rewritten_inner.append(f"        {mw[1]} = {mw[4]};")
                            j += 1
                            continue
                        break
                    continue
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or "goto " in s or any(tok in s for tok in impure_tokens):
            return None
        if s == "return;":
            rewritten_inner.append("        return false;")
        else:
            rewritten_inner.append("    " + inner_lines[j])
        inner_depth += s.count("{") - s.count("}")
        if inner_depth < 0:
            return None
        j += 1

    var_decls = _emit_func_var_decls(fadj, indent="    ")
    if var_decls is None:
        return None

    prefix_lines = [
        ("    " + ln.replace("return;", "return false;") if ln.strip() == "return;" else "    " + ln)
        for ln in f_lines[:fast_start]
        if not ln.lstrip().startswith("#line")
    ]
    body_text = "\n".join(prefix_lines + rewritten_inner)

    # Filter formal input args to only those actually referenced by G_fast.
    input_args = [a for a in fadj.args if not warp._src.types.is_warp_function_annotation(a.type)]
    if any(is_tile(a.type) or is_tile_stack(a.type) for a in input_args):
        return None

    used_indices: list[int] = []
    formal_args: list[str] = []
    for idx, arg in enumerate(input_args):
        pname = arg.emit()
        if re.search(rf"\b{re.escape(pname)}\b", body_text):
            used_indices.append(idx)
            formal_args.append(f"    {arg.ctype()} {pname}")

    for ri, rvar in enumerate(fadj.return_var):
        formal_args.append(f"    {rvar.ctype()} & ret_{ri}")

    fast_name = f"{fn.native_func}_wp_cold_fast"
    func_lines = [
        f"static __device__ __forceinline__ bool {fast_name}(",
        ",\n".join(formal_args) + ")",
        "{",
        *var_decls,
        *prefix_lines,
        f"    if ({fast_cond}) {{",
        *rewritten_inner,
        "    }",
        "    return true;",
        "}",
    ]
    return fast_name, "\n".join(func_lines) + "\n", used_indices


def _project_pattern2_loop_internal(
    adj,
    options: dict,
    forward_name: str,
    forward_args: str,
    forward_body: str,
    wgc_body: str | None,
    lines_cache: dict,
    pure_cache: dict,
) -> tuple[str, dict] | None:
    """Pattern 2: Loop-internal cold-branch split (e.g., `ccd_hfield_kernel`)."""
    if wgc_body is None:
        return None

    orig_body = adj.blocks[0].body_forward
    callee_by_name = {fn.native_func: fn for fn in adj.called_user_functions}

    # Find tid_var in original body.
    tid_var = None
    for ln in orig_body:
        mt = _TID_RE.fullmatch(ln.strip())
        if mt:
            tid_var = mt[1]
            break
    if tid_var is None:
        return None

    # Locate a heavy `@wp.func` call `G(...)` inside a loop nest in orig_body.
    target_fn = None
    target_call_idx = None
    loop_stack: list[tuple[str, int]] = []
    target_outer_loop_id = None
    target_outer_start = None
    for i, ln in enumerate(orig_body):
        s = ln.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        ms = _START_FOR_RE.fullmatch(s)
        if ms:
            loop_stack.append((ms[1], i))
            continue
        me = _END_FOR_RE.fullmatch(s)
        if me:
            if loop_stack and loop_stack[-1][0] == me[1]:
                loop_stack.pop()
            continue
        if loop_stack:
            mc = _VOID_CALL_RE.fullmatch(s)
            if mc and mc[1] in callee_by_name:
                cand = callee_by_name[mc[1]]
                if _transitive_lines(cand, lines_cache) >= 1000:
                    if target_fn is not None:
                        return None  # multiple heavy calls inside loops -> skip
                    target_fn = cand
                    target_call_idx = i
                    target_outer_loop_id, target_outer_start = loop_stack[0]

    if target_fn is None or target_call_idx is None or target_outer_loop_id is None or target_outer_start is None:
        return None

    # Locate matching `end_for_<outer_id>:;` in orig_body.
    outer_end_label = f"end_for_{target_outer_loop_id}:;"
    target_outer_end = None
    for i in range(target_call_idx + 1, len(orig_body)):
        if orig_body[i].strip() == outer_end_label:
            target_outer_end = i
            break
    if target_outer_end is None:
        return None

    # Verify NO global writes or impure calls (other than target_fn) inside the outer loop.
    impure_other_tokens = tuple(
        f"{name}("
        for name, fn in callee_by_name.items()
        if fn is not target_fn and not _is_func_pure(fn, pure_cache)
    )
    for i in range(target_outer_start, target_outer_end + 1):
        if i == target_call_idx:
            continue
        s = orig_body[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or any(tok in s for tok in impure_other_tokens):
            return None

    # Build G_fast(...) -> bool.
    built = _build_pattern2_fast_func(target_fn, lines_cache, pure_cache)
    if built is None:
        return None
    fast_fn_name, fast_fn_src, used_in_indices = built
    num_in_args = len([a for a in target_fn.adj.args if not warp._src.types.is_warp_function_annotation(a.type)])
    num_ret_args = len(target_fn.adj.return_var)

    # Transform wgc_body for Kernel A.
    wgc_lines = wgc_body.splitlines()
    call_pat = f"{target_fn.native_func}("
    wgc_call_indices = [i for i, ln in enumerate(wgc_lines) if call_pat in ln]
    if len(wgc_call_indices) != 1:
        return None
    wgc_call_idx = wgc_call_indices[0]
    mc_wgc = _VOID_CALL_RE.fullmatch(wgc_lines[wgc_call_idx].strip())
    if not mc_wgc or mc_wgc[1] != target_fn.native_func:
        return None
    call_args = _split_call_args(mc_wgc[2])
    if len(call_args) != num_in_args + num_ret_args:
        return None

    dropped_args = {call_args[i] for i in range(num_in_args) if i not in used_in_indices}
    kept_args = [call_args[i] for i in used_in_indices] + call_args[num_in_args:]

    # Find `end_for_<outer_id>:;`, `if (wp_wfc_lane < wp_wfc_take) {`, and `wp_wfc_heavy_done:;` in wgc_lines.
    wgc_outer_end = None
    wgc_take_if = None
    wgc_heavy_done = None
    for i, ln in enumerate(wgc_lines):
        s = ln.strip()
        if s == outer_end_label and i > wgc_call_idx:
            wgc_outer_end = i
        elif s == "if (wp_wfc_lane < wp_wfc_take) {":
            wgc_take_if = i
        elif s == "wp_wfc_heavy_done:;":
            wgc_heavy_done = i
    if wgc_outer_end is None or wgc_take_if is None or wgc_heavy_done is None:
        return None
    if not (wgc_take_if < wgc_call_idx < wgc_outer_end < wgc_heavy_done):
        return None

    # Replace the call with `if (G_fast(...)) { wp_hit_cold = true; goto wp_cold_break; }`.
    call_pad = wgc_lines[wgc_call_idx][: len(wgc_lines[wgc_call_idx]) - len(wgc_lines[wgc_call_idx].lstrip())]
    wgc_lines[wgc_call_idx] = (
        f"{call_pad}if ({fast_fn_name}({', '.join(kept_args)})) {{ wp_hit_cold = true; goto wp_cold_break; }}"
    )

    # Check for inner-loop early-continue cold-exit:
    # If after `G_fast(...)`, the inner loop has a pure guard `if (skip_cond) { ... goto start_for_<inner>; }`
    # followed by accumulator updates, and the post-outer-loop region exits immediately to `wp_wfc_heavy_done`
    # when the loop never fell through past that `if (skip_cond)` (all post-loop writes guarded by
    # zero-initialized counters only incremented in the post-continue body), then ANY fall-through past
    # `if (skip_cond)` can immediately break to `wp_cold_break` with `wp_hit_cold = true`, dead-code
    # eliminating all per-thread accumulator fixedarrays and post-loop global writes from Kernel A!
    fast_writes_user_arrays = True
    inner_loop_id = None
    inner_end_idx = None
    for i in range(wgc_call_idx + 1, wgc_outer_end + 1):
        me = _END_FOR_RE.fullmatch(wgc_lines[i].strip())
        if me:
            inner_loop_id = me[1]
            inner_end_idx = i
            break
    if inner_loop_id is not None and inner_end_idx is not None:
        cont_goto = f"goto start_for_{inner_loop_id};"
        skip_end_idx = None
        depth = 0
        pure_ok = True
        for i in range(wgc_call_idx + 1, inner_end_idx):
            s = wgc_lines[i].strip()
            if not s or s.startswith(("//", "#line")):
                continue
            if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or "assign_inplace(" in s:
                pure_ok = False
                break
            if depth == 0:
                m_if = _IF_VAR_RE.fullmatch(s)
                if m_if:
                    eb = _find_matching_brace(wgc_lines, i)
                    if eb is not None and eb < inner_end_idx:
                        blk_txt = "\n".join(wgc_lines[i + 1 : eb])
                        if cont_goto in blk_txt:
                            skip_end_idx = eb
                            break
            depth += s.count("{") - s.count("}")
            if depth < 0:
                pure_ok = False
                break
        if pure_ok and skip_end_idx is not None:
            # Find variables assigned in post-continue body [skip_end_idx+1 .. inner_end_idx).
            post_cont_text = "\n".join(wgc_lines[skip_end_idx + 1 : inner_end_idx])
            post_cont_assigned = set(re.findall(r"wp::assign\((var_\d+),", post_cont_text))
            # Check for `if (cmp) { goto wp_wfc_heavy_done; }` after wgc_outer_end where `cmp` tests `v == 0`
            # for a variable `v` in `post_cont_assigned` that is zero-initialized before the outer loop.
            zero_consts = {v.emit() for v in adj.variables if v.constant == 0}
            wgc_outer_start = None
            outer_start_lbl = f"start_for_{target_outer_loop_id}:;"
            for i in range(wgc_take_if + 1, wgc_call_idx):
                if wgc_lines[i].strip() == outer_start_lbl:
                    wgc_outer_start = i
                    break
            zero_inited: set[str] = set()
            if wgc_outer_start is not None:
                pre_loop_txt = "\n".join(wgc_lines[wgc_take_if:wgc_outer_start])
                for m_zi in re.finditer(r"\b(var_\d+)\s*=\s*(?:wp::int\()?(var_\d+)\)?;", pre_loop_txt):
                    if m_zi[2] in zero_consts:
                        zero_inited.add(m_zi[1])
            # Verify every statement in (wgc_outer_end .. exit_if_end] is safe when `post_cont_assigned & zero_inited` stays 0.
            count_vars = post_cont_assigned & zero_inited
            # Also find any secondary zero-initialized vars only mutated inside `if (c >= K)` where c in count_vars.
            cond_zero_vars = set(count_vars)
            loop_body_txt = "\n".join(wgc_lines[wgc_outer_start:skip_end_idx + 1]) if wgc_outer_start else ""
            for zv in zero_inited - count_vars:
                if f"wp::assign({zv}," in loop_body_txt and f"wp::assign({zv}," not in post_cont_text:
                    # Check if every assignment to zv in loop_body_txt is guarded by `c >= K` (c in count_vars, K > 0).
                    # Simple structural check: zv is only assigned inside an if whose cond var was `(c >= pos_const)`.
                    pos_consts = {v.emit() for v in adj.variables if isinstance(v.constant, int) and v.constant > 0}
                    if any(
                        re.search(rf"\({re.escape(cv)} >= ({'|'.join(re.escape(pc) for pc in pos_consts)})\)", loop_body_txt)
                        for cv in count_vars
                    ):
                        cond_zero_vars.add(zv)
            can_elide_post = False
            if count_vars:
                # Scan post-outer-loop up to `if (exit_cmp) { goto wp_wfc_heavy_done; }`.
                p = wgc_outer_end + 1
                cmp_var_to_zero: dict[str, str] = {}
                cmp_var_gt_zero: dict[str, str] = {}
                while p < wgc_heavy_done:
                    s = wgc_lines[p].strip()
                    if not s or s.startswith(("//", "#line")):
                        p += 1
                        continue
                    m_eq = re.fullmatch(r"^(var_\d+) = \((var_\d+) == (var_\d+)\);$", s)
                    if m_eq and m_eq[2] in count_vars and m_eq[3] in zero_consts:
                        cmp_var_to_zero[m_eq[1]] = m_eq[2]
                        p += 1
                        continue
                    m_gt = re.fullmatch(r"^(var_\d+) = \((var_\d+) > (var_\d+)\);$", s)
                    if m_gt and m_gt[2] in cond_zero_vars and m_gt[3] in zero_consts:
                        cmp_var_gt_zero[m_gt[1]] = m_gt[2]
                        p += 1
                        continue
                    m_if = _IF_VAR_RE.fullmatch(s)
                    if m_if:
                        eb = _find_matching_brace(wgc_lines, p)
                        if eb is None or eb >= wgc_heavy_done:
                            break
                        if m_if[1] in cmp_var_gt_zero:
                            p = eb + 1
                            continue
                        if m_if[1] in cmp_var_to_zero:
                            inner_idx = _next_code_idx(wgc_lines, p + 1, eb)
                            if inner_idx is not None and wgc_lines[inner_idx].strip() == "goto wp_wfc_heavy_done;":
                                can_elide_post = True
                                break
                    if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT):
                        break
                    p += 1
            if can_elide_post:
                wgc_take_end = _find_matching_brace(wgc_lines, wgc_take_if)
                if wgc_take_end is not None and wgc_outer_end < wgc_take_end < wgc_heavy_done:
                    # Replace post-continue inner-loop body with immediate cold exit!
                    for k in range(skip_end_idx + 1, inner_end_idx):
                        wgc_lines[k] = ""
                    wgc_lines[skip_end_idx + 1] = f"{call_pad}wp_hit_cold = true; goto wp_cold_break;"
                    # Replace entire post-outer-loop heavy tail (inside `if (wp_wfc_lane < wp_wfc_take)`) with `wp_cold_break:;`.
                    for k in range(wgc_outer_end + 1, wgc_take_end):
                        wgc_lines[k] = ""
                    end_pad = wgc_lines[wgc_outer_end][: len(wgc_lines[wgc_outer_end]) - len(wgc_lines[wgc_outer_end].lstrip())]
                    wgc_lines[wgc_outer_end + 1] = f"{end_pad}wp_cold_break:;"
                    fast_writes_user_arrays = False

    if fast_writes_user_arrays:
        # Insert `wp_cold_break:; if (wp_hit_cold) goto wp_wfc_heavy_done;` right after `end_for_<outer_id>:;`.
        end_pad = wgc_lines[wgc_outer_end][: len(wgc_lines[wgc_outer_end]) - len(wgc_lines[wgc_outer_end].lstrip())]
        wgc_lines.insert(wgc_outer_end + 1, f"{end_pad}wp_cold_break:;")
        wgc_lines.insert(wgc_outer_end + 2, f"{end_pad}if (wp_hit_cold) goto wp_wfc_heavy_done;")
        wgc_heavy_done += 2

    # Eliminate pre-loop `wp::view(..., alloc_var)` whose LHS is in `dropped_args` and otherwise unused,
    # and if `alloc_var` was an `atomic_add` + overflow guard with no remaining uses, eliminate it too!
    heavy_region = "\n".join(wgc_lines[wgc_take_if:wgc_heavy_done])
    dead_view_lines: set[int] = set()
    candidate_alloc_vars: set[str] = set()
    for i in range(wgc_take_if + 1, wgc_call_idx):
        mv = _VIEW_RE.fullmatch(wgc_lines[i].strip())
        if mv and mv[1] in dropped_args:
            # Verify mv[1] has no other reference in the heavy region (only this definition).
            uses = re.findall(rf"\b{re.escape(mv[1])}\b", heavy_region)
            if len(uses) == 1:
                dead_view_lines.add(i)
                candidate_alloc_vars.add(mv[3])

    dead_alloc_lines: set[int] = set()
    if dead_view_lines:
        # Remove dead view lines first (replace with empty string to keep indices stable).
        for idx in dead_view_lines:
            wgc_lines[idx] = ""
        heavy_region_after = "\n".join(wgc_lines[wgc_take_if:wgc_heavy_done])
        for alloc_var in candidate_alloc_vars:
            # Look for `alloc_var = wp::atomic_add(...);` followed by `cmp = (alloc_var >= lim); if (cmp) { ... goto wp_wfc_heavy_done; }`.
            alloc_def_idx = None
            for i in range(wgc_take_if + 1, wgc_call_idx):
                ma = _ATOMIC_ADD_RE.match(wgc_lines[i].strip())
                if ma and ma[1] == alloc_var:
                    alloc_def_idx = i
                    break
            if alloc_def_idx is None:
                continue
            cmp_idx = _next_code_idx(wgc_lines, alloc_def_idx + 1, wgc_call_idx)
            if cmp_idx is None:
                continue
            m_cmp = re.fullmatch(rf"^(var_\d+) = \({re.escape(alloc_var)} >= (var_\w+)\);$", wgc_lines[cmp_idx].strip())
            if not m_cmp:
                continue
            cmp_var = m_cmp[1]
            if_idx = _next_code_idx(wgc_lines, cmp_idx + 1, wgc_call_idx)
            if if_idx is None or wgc_lines[if_idx].strip() != f"if ({cmp_var}) {{":
                continue
            if_end = _find_matching_brace(wgc_lines, if_idx)
            if if_end is None or if_end >= wgc_call_idx:
                continue
            # Check that alloc_var and cmp_var have NO uses outside [alloc_def_idx .. if_end].
            outside_text = "\n".join(wgc_lines[wgc_take_if:alloc_def_idx] + wgc_lines[if_end + 1 : wgc_heavy_done])
            if not re.search(rf"\b{re.escape(alloc_var)}\b", outside_text) and not re.search(
                rf"\b{re.escape(cmp_var)}\b", outside_text
            ):
                for k in range(alloc_def_idx, if_end + 1):
                    dead_alloc_lines.add(k)
        for idx in dead_alloc_lines:
            wgc_lines[idx] = ""

    # Check if we can safely resume the outer 2-arg `wp::range(a, b)` loop in `_cold_slow`
    # at the exact outer iteration where `_cold_fast` first hit cold (skipping all earlier
    # outer iterations that produced zero contacts / zero side effects).
    outer_start_lbl = f"start_for_{target_outer_loop_id}:;"
    outer_goto_stmt = f"goto start_for_{target_outer_loop_id};"
    range2_re = re.compile(r"^(\s*)(var_\d+)\s*=\s*wp::range\((var_\d+),\s*(var_\d+)\);$")
    orig_fb_lines = forward_body.splitlines()
    resume_outer = False
    slow_range_idx = None
    fast_goto_idx = None
    if not fast_writes_user_arrays:
        # Find `goto start_for_<outer_id>;` right before `end_for_<outer_id>:;` in wgc_lines.
        for i in range(wgc_outer_end - 1, wgc_call_idx, -1):
            s = wgc_lines[i].strip()
            if not s or s.startswith(("//", "#line")):
                continue
            if s == outer_goto_stmt:
                fast_goto_idx = i
            break
        # Find `var_R = wp::range(var_A, var_B);` right before `start_for_<outer_id>:;` in orig_fb_lines.
        for i, ln in enumerate(orig_fb_lines):
            if ln.strip() == outer_start_lbl:
                for j in range(i - 1, -1, -1):
                    sj = orig_fb_lines[j].strip()
                    if not sj or sj.startswith(("//", "#line")):
                        continue
                    if range2_re.fullmatch(orig_fb_lines[j]):
                        slow_range_idx = j
                    break
                break
        if fast_goto_idx is not None and slow_range_idx is not None:
            resume_outer = True
            goto_pad = wgc_lines[fast_goto_idx][: len(wgc_lines[fast_goto_idx]) - len(wgc_lines[fast_goto_idx].lstrip())]
            wgc_lines[fast_goto_idx] = f"{goto_pad}++wp_r_skip;\n{wgc_lines[fast_goto_idx]}"

    # Declare `bool wp_hit_cold = false;` right before `if (wp_wfc_lane < wp_wfc_take) {`,
    # and insert wave-aggregated enqueue right after `wp_wfc_heavy_done:;`.
    take_pad = wgc_lines[wgc_take_if][: len(wgc_lines[wgc_take_if]) - len(wgc_lines[wgc_take_if].lstrip())]
    if resume_outer:
        enq_val = (
            f"static_cast<int>((static_cast<unsigned int>(dim.size) <= 0x01000000u) "
            f"? (static_cast<unsigned int>({tid_var}) | (static_cast<unsigned int>(wp_r_skip <= 255 ? wp_r_skip : 255) << 24)) "
            f": static_cast<unsigned int>({tid_var}))"
        )
        init_decls = [f"{take_pad}bool wp_hit_cold = false;", f"{take_pad}int wp_r_skip = 0;"]
    else:
        enq_val = tid_var
        init_decls = [f"{take_pad}bool wp_hit_cold = false;"]
    enq_lines = _wave_enqueue_snippet(take_pad, "wp_hit_cold", enq_val)

    new_wgc_lines = (
        wgc_lines[:wgc_take_if]
        + init_decls
        + wgc_lines[wgc_take_if : wgc_heavy_done + 1]
        + enq_lines
        + wgc_lines[wgc_heavy_done + 1 :]
    )
    fast_body = "\n".join(ln for ln in new_wgc_lines if ln != "") + "\n"

    extra_args = (
        f"{forward_args},\n"
        f"    wp::array_t<wp::int32> var__wp_cold_q,\n"
        f"    wp::array_t<wp::int32> var__wp_cold_meta"
    )
    fast_name = forward_name + "_cold_fast"
    slow_name = forward_name + "_cold_slow"

    kernel_a = "\n".join(
        [
            f'extern "C" __launch_bounds__(128) __global__ void {fast_name}(',
            f"    {extra_args})",
            "{",
            fast_body.rstrip("\n"),
            "}",
        ]
    )

    # Build Kernel B (`_cold_slow`) from original uncompacted `forward_body`:
    # replace `return;` with `goto wp_cs_next;` inside the drain loop.
    rewritten_slow_body: list[str] = []
    for idx_ln, ln in enumerate(orig_fb_lines):
        if ln.lstrip().startswith("#line"):
            continue
        if resume_outer and idx_ln == slow_range_idx:
            mr = range2_re.fullmatch(ln)
            rewritten_slow_body.append(f"    {mr[1]}{mr[2]} = wp::range({mr[3]} + wp_r_skip, {mr[4]});")
        elif ln.strip() == "return;":
            lpad = ln[: len(ln) - len(ln.lstrip())]
            rewritten_slow_body.append(f"    {lpad}goto wp_cs_next;")
        else:
            rewritten_slow_body.append(f"    {ln}")

    if resume_outer:
        unpack_lines = [
            "            const unsigned int wp_cs_raw = (wp_cs_ovf != 0) ? static_cast<unsigned int>(wp_cs_qi) : static_cast<unsigned int>(var__wp_cold_q.data[wp_cs_qi]);",
            "            const bool wp_cs_packed = (wp_cs_ovf == 0) && (static_cast<unsigned int>(dim.size) <= 0x01000000u);",
            "            const int wp_r_skip = wp_cs_packed ? static_cast<int>(wp_cs_raw >> 24) : 0;",
            "            const size_t _idx = static_cast<size_t>(wp_cs_packed ? (wp_cs_raw & 0x00ffffffu) : wp_cs_raw);",
        ]
    else:
        unpack_lines = [
            "            const size_t _idx = (wp_cs_ovf != 0) ? static_cast<size_t>(wp_cs_qi) : static_cast<size_t>(var__wp_cold_q.data[wp_cs_qi]);",
        ]

    kernel_b = "\n".join(
        [
            f'extern "C" __launch_bounds__(64) __global__ void {slow_name}(',
            f"    {extra_args})",
            "{",
            "    int wp_cs_nq = __hip_atomic_load(&var__wp_cold_meta.data[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq <= 0) return;",
            "    const int wp_cs_ovf = __hip_atomic_load(&var__wp_cold_meta.data[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq > var__wp_cold_q.shape[0]) wp_cs_nq = var__wp_cold_q.shape[0];",
            "    const unsigned int wp_cs_lane = threadIdx.x & 31u;",
            "    const int wp_cs_lim = (wp_cs_ovf != 0) ? static_cast<int>(dim.size) : wp_cs_nq;",
            "    while (true) {",
            "        int wp_cs_base = 0;",
            "        if (wp_cs_lane == 0u) {",
            "            wp_cs_base = __hip_atomic_fetch_add(&var__wp_cold_meta.data[3], 32, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);",
            "        }",
            "        wp_cs_base = __shfl(wp_cs_base, 0, 32);",
            "        if (wp_cs_base >= wp_cs_lim) break;",
            "        const int wp_cs_qi = wp_cs_base + static_cast<int>(wp_cs_lane);",
            "        if (wp_cs_qi < wp_cs_lim) {",
            *unpack_lines,
            *[f"        {ln}" for ln in rewritten_slow_body],
            "        wp_cs_next:;",
            "        }",
            "    }",
            *_last_block_reset_snippet("    "),
            "}",
        ]
    )

    force_inline_funcs = [target_fn.native_func]
    for sub in target_fn.adj.called_user_functions:
        if _transitive_lines(sub, lines_cache) >= 200 and f"{sub.native_func}(" in fast_fn_src:
            force_inline_funcs.append(sub.native_func)

    meta = {
        "pattern": 2,
        "fast_name": fast_name,
        "slow_name": slow_name,
        "fast_block_dim": 128,
        "slow_block_dim": 64,
        "num_args": len(adj.args),
        "fast_writes_user_arrays": fast_writes_user_arrays,
        "wg_filter_compact": True,
        "force_inline_funcs": force_inline_funcs,
    }
    return f"{fast_fn_src}\n{kernel_a}\n\n{kernel_b}\n", meta


def _project_pattern2_direct(
    adj,
    options: dict,
    forward_name: str,
    forward_args: str,
    forward_body: str,
    lines_cache: dict,
    pure_cache: dict,
) -> tuple[str, dict] | None:
    """Pattern 2 (direct 1D): 1D kernel with a loop calling a heavy `@wp.func`
    whose body has a pure fast early-return branch before a heavy cold tail
    (e.g. polymorphic joint/constraint evaluators).
    """
    orig_body = adj.blocks[0].body_forward
    callee_by_name = {fn.native_func: fn for fn in adj.called_user_functions}

    # Find tid_var in original body.
    tid_var = None
    for ln in orig_body:
        mt = _TID_RE.fullmatch(ln.strip())
        if mt:
            tid_var = mt[1]
            break
    if tid_var is None:
        return None

    # Locate a single heavy `@wp.func` call `G(...)` inside a loop nest in orig_body.
    target_fn = None
    target_call_idx = None
    loop_stack: list[tuple[str, int]] = []
    target_outer_loop_id = None
    target_outer_start = None
    for i, ln in enumerate(orig_body):
        s = ln.strip()
        if not s or s.startswith(("//", "#line")):
            continue
        ms = _START_FOR_RE.fullmatch(s)
        if ms:
            loop_stack.append((ms[1], i))
            continue
        me = _END_FOR_RE.fullmatch(s)
        if me:
            if loop_stack and loop_stack[-1][0] == me[1]:
                loop_stack.pop()
            continue
        if loop_stack:
            mc = _VOID_CALL_RE.fullmatch(s)
            if mc and mc[1] in callee_by_name:
                cand = callee_by_name[mc[1]]
                if _transitive_lines(cand, lines_cache) >= 1000:
                    if target_fn is not None:
                        return None
                    target_fn = cand
                    target_call_idx = i
                    target_outer_loop_id, target_outer_start = loop_stack[0]

    if target_fn is None or target_call_idx is None or target_outer_loop_id is None or target_outer_start is None:
        return None

    # Locate matching `end_for_<outer_id>:;` in orig_body.
    outer_end_label = f"end_for_{target_outer_loop_id}:;"
    target_outer_end = None
    for i in range(target_call_idx + 1, len(orig_body)):
        if orig_body[i].strip() == outer_end_label:
            target_outer_end = i
            break
    if target_outer_end is None:
        return None

    impure_other_tokens = tuple(
        f"{name}("
        for name, fn in callee_by_name.items()
        if fn is not target_fn and not _is_func_pure(fn, pure_cache)
    )

    # Verify NO global writes or impure calls inside the outer loop (other than target_fn).
    for i in range(target_outer_start, target_outer_end + 1):
        if i == target_call_idx:
            continue
        s = orig_body[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or any(tok in s for tok in impure_other_tokens):
            return None

    # Verify NO global writes or impure calls BEFORE the outer loop on any path that can reach
    # the outer loop (top-level `if (cond) { ... return; }` early-return blocks are safe because
    # threads taking them return immediately and never reach the loop).
    i = 0
    depth = 0
    while i < target_outer_start:
        s = orig_body[i].strip()
        if not s or s.startswith(("//", "#line")):
            i += 1
            continue
        if depth == 0:
            m_if = _IF_VAR_RE.fullmatch(s)
            if m_if:
                eb = _find_matching_brace(orig_body, i)
                if eb is not None and eb < target_outer_start:
                    last_in = eb - 1
                    while last_in > i and (
                        not orig_body[last_in].strip() or orig_body[last_in].strip().startswith(("//", "#line"))
                    ):
                        last_in -= 1
                    if last_in > i and orig_body[last_in].strip() == "return;":
                        i = eb + 1
                        continue
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or any(tok in s for tok in impure_other_tokens):
            return None
        depth += s.count("{") - s.count("}")
        if depth < 0:
            return None
        i += 1

    # Verify disjointness: no array written via `wp::array_store(arr, ...)` is also read in
    # `forward_body` or passed to any callee (so fast threads completing in Kernel A cannot
    # mutate inputs read by cold threads in Kernel B).
    written_arrays = set(_ARRAY_STORE_RE.findall(forward_body))
    if written_arrays:
        callee_tokens = tuple(f"{name}(" for name in callee_by_name)
        for wa in written_arrays:
            wa_re = re.compile(rf"\b{re.escape(wa)}\b")
            for ln in forward_body.splitlines():
                s = ln.strip()
                if not s or s.startswith(("//", "#line")):
                    continue
                if f"wp::array_store({wa}," in s:
                    continue
                if (
                    f"wp::address({wa}," in s
                    or f"wp::index({wa}," in s
                    or re.search(rf"wp::load\([^;]*,\s*{re.escape(wa)}\b", s)
                    or (any(tok in s for tok in callee_tokens) and wa_re.search(s))
                ):
                    return None

    # Build G_fast(...) -> bool.
    built = _build_pattern2_fast_func(target_fn, lines_cache, pure_cache)
    if built is None:
        return None
    fast_fn_name, fast_fn_src, used_in_indices = built
    num_in_args = len([a for a in target_fn.adj.args if not warp._src.types.is_warp_function_annotation(a.type)])
    num_ret_args = len(target_fn.adj.return_var)

    # Locate the single call to `target_fn.native_func(` in forward_body.
    fb_lines = forward_body.splitlines()
    call_pat = f"{target_fn.native_func}("
    fb_call_indices = [idx for idx, ln in enumerate(fb_lines) if call_pat in ln]
    if len(fb_call_indices) != 1:
        return None
    fb_call_idx = fb_call_indices[0]
    mc_fb = _VOID_CALL_RE.fullmatch(fb_lines[fb_call_idx].strip())
    if not mc_fb or mc_fb[1] != target_fn.native_func:
        return None
    call_args = _split_call_args(mc_fb[2])
    if len(call_args) != num_in_args + num_ret_args:
        return None
    kept_args = [call_args[idx] for idx in used_in_indices] + call_args[num_in_args:]

    # Build Kernel A (`_cold_fast`): rewrite target call to `if (G_fast(...)) { wp_hit_cold = true; goto wp_cf_done; }`
    # and all top-level `return;` / `continue;` (outside loops) to `goto wp_cf_done;`.
    fast_body_lines: list[str] = []
    fb_loop_depth = 0
    for idx_ln, ln in enumerate(fb_lines):
        if ln.lstrip().startswith("#line"):
            continue
        s_ln = ln.strip()
        if _START_FOR_RE.fullmatch(s_ln) or s_ln.startswith("start_while_"):
            fb_loop_depth += 1
        elif _END_FOR_RE.fullmatch(s_ln) or s_ln.startswith("end_while_"):
            fb_loop_depth = max(0, fb_loop_depth - 1)
        if idx_ln == fb_call_idx:
            pad = ln[: len(ln) - len(ln.lstrip())]
            fast_body_lines.append(
                f"{pad}if ({fast_fn_name}({', '.join(kept_args)})) {{ wp_hit_cold = true; goto wp_cf_done; }}"
            )
        elif s_ln == "return;" or (fb_loop_depth == 0 and s_ln == "continue;"):
            pad = ln[: len(ln) - len(ln.lstrip())]
            fast_body_lines.append(f"{pad}goto wp_cf_done;")
        else:
            fast_body_lines.append(ln)

    extra_args = (
        f"{forward_args},\n"
        f"    wp::array_t<wp::int32> var__wp_cold_q,\n"
        f"    wp::array_t<wp::int32> var__wp_cold_meta"
    )
    fast_name = forward_name + "_cold_fast"
    slow_name = forward_name + "_cold_slow"
    fast_bd = int(os.environ.get("WARP_HIP_COLD_SPLIT_FAST_BD", "128"))
    if fast_bd not in (32, 64, 128, 256):
        fast_bd = 128

    kernel_a = "\n".join(
        [
            f'extern "C" __launch_bounds__({fast_bd}) __global__ void {fast_name}(',
            f"    {extra_args})",
            "{",
            "    const size_t _idx = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * static_cast<size_t>(gridDim.x * blockDim.x) + static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);",
            "    if (_idx >= dim.size) return;",
            "    bool wp_hit_cold = false;",
            *fast_body_lines,
            "wp_cf_done:;",
            *_wave_enqueue_snippet("    ", "wp_hit_cold", "static_cast<wp::int32>(_idx)"),
            "}",
        ]
    )

    # Build Kernel B (`_cold_slow`) from original `forward_body`.
    rewritten_slow_body: list[str] = []
    sb_loop_depth = 0
    for ln in fb_lines:
        if ln.lstrip().startswith("#line"):
            continue
        s_ln = ln.strip()
        if _START_FOR_RE.fullmatch(s_ln) or s_ln.startswith("start_while_"):
            sb_loop_depth += 1
        elif _END_FOR_RE.fullmatch(s_ln) or s_ln.startswith("end_while_"):
            sb_loop_depth = max(0, sb_loop_depth - 1)
        if s_ln == "return;" or (sb_loop_depth == 0 and s_ln == "continue;"):
            pad = ln[: len(ln) - len(ln.lstrip())]
            rewritten_slow_body.append(f"    {pad}goto wp_cs_next;")
        else:
            rewritten_slow_body.append(f"    {ln}")

    kernel_b = "\n".join(
        [
            f'extern "C" __launch_bounds__(64) __global__ void {slow_name}(',
            f"    {extra_args})",
            "{",
            "    int wp_cs_nq = __hip_atomic_load(&var__wp_cold_meta.data[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq <= 0) return;",
            "    const int wp_cs_ovf = __hip_atomic_load(&var__wp_cold_meta.data[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq > var__wp_cold_q.shape[0]) wp_cs_nq = var__wp_cold_q.shape[0];",
            "    const size_t wp_cs_tid = static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);",
            "    const size_t wp_cs_stride = static_cast<size_t>(gridDim.x * blockDim.x);",
            "    const size_t wp_cs_lim = (wp_cs_ovf != 0) ? dim.size : static_cast<size_t>(wp_cs_nq);",
            "    for (size_t wp_cs_qi = wp_cs_tid; wp_cs_qi < wp_cs_lim; wp_cs_qi += wp_cs_stride) {",
            "        const size_t _idx = (wp_cs_ovf != 0) ? wp_cs_qi : static_cast<size_t>(var__wp_cold_q.data[wp_cs_qi]);",
            *rewritten_slow_body,
            "    wp_cs_next:;",
            "    }",
            *_last_block_reset_snippet("    "),
            "}",
        ]
    )

    force_inline_funcs: list[str] = []
    for sub in target_fn.adj.called_user_functions:
        if _transitive_lines(sub, lines_cache) >= 200 and f"{sub.native_func}(" in fast_fn_src:
            force_inline_funcs.append(sub.native_func)

    meta = {
        "pattern": 2,
        "fast_name": fast_name,
        "slow_name": slow_name,
        "fast_block_dim": fast_bd,
        "slow_block_dim": 64,
        "num_args": len(adj.args),
        "fast_writes_user_arrays": True,
        "wg_filter_compact": False,
        "force_inline_funcs": force_inline_funcs,
    }
    return f"{fast_fn_src}\n{kernel_a}\n\n{kernel_b}\n", meta


_ARRAY_STORE_RE = re.compile(r"wp::array_store\((var_\w+),")
_ARRAY_READ_RE = re.compile(r"wp::(?:address|load)\([^;]*\b(var_\w+)\b")


def _project_pattern3_early_return(
    adj,
    options: dict,
    forward_name: str,
    forward_args: str,
    forward_body: str,
    lines_cache: dict,
    pure_cache: dict,
) -> tuple[str, dict] | None:
    """Pattern 3: 1D/2D kernel with a lightweight idempotent prefix + early-return guard(s)
    before a heavy cold tail (e.g., `_sensor_tactile` zeroing taxels before `if (geom_count == 0) return;`
    and heavy SDF/octree contact loop).
    """
    body = adj.blocks[0].body_forward
    callee_by_name = {fn.native_func: fn for fn in adj.called_user_functions}
    heavy_tokens = tuple(
        f"{name}(" for name, fn in callee_by_name.items() if _transitive_lines(fn, lines_cache) >= 400
    )
    if not heavy_tokens:
        return None
    non_tiny_callee_tokens = tuple(
        f"{name}(" for name, fn in callee_by_name.items() if _transitive_lines(fn, lines_cache) >= 80 or not _is_func_pure(fn, pure_cache)
    )

    # Scan top-level statements (brace depth 0, loop depth 0) for early-return guards `if (cond) { return; }`
    # before any heavy call or disallowed side effect.
    brace_depth = 0
    loop_depth = 0
    early_ret_spans: list[tuple[int, int, str]] = []
    prefix_code_lines = 0
    prefix_forbidden = ("atomic_", "wp::store(", "__syncthreads", "wp::tile_", "printf")

    i = 0
    while i < len(body):
        s = body[i].strip()
        if not s or s.startswith(("//", "#line")):
            i += 1
            continue
        if any(tok in s for tok in prefix_forbidden) or any(tok in s for tok in non_tiny_callee_tokens):
            break
        if _START_FOR_RE.fullmatch(s):
            loop_depth += 1
            prefix_code_lines += 1
            i += 1
            continue
        if _END_FOR_RE.fullmatch(s):
            loop_depth = max(0, loop_depth - 1)
            prefix_code_lines += 1
            i += 1
            continue
        if brace_depth == 0 and loop_depth == 0:
            m_if = _IF_VAR_RE.fullmatch(s)
            if m_if:
                eb = _find_matching_brace(body, i)
                if eb is not None:
                    inner_idx = _next_code_idx(body, i + 1, eb)
                    if inner_idx is not None and body[inner_idx].strip() == "return;":
                        inner_after = _next_code_idx(body, inner_idx + 1, eb)
                        if inner_after is None:
                            early_ret_spans.append((i, eb, m_if[1]))
                            prefix_code_lines += 2
                            i = eb + 1
                            continue
        if s == "return;":
            break
        brace_depth += s.count("{") - s.count("}")
        if brace_depth < 0:
            return None
        prefix_code_lines += 1
        if prefix_code_lines > 140:
            break
        i += 1

    if not early_ret_spans:
        return None

    split_end = early_ret_spans[-1][1]  # inclusive end of last early-return guard
    tail_text = "\n".join(body[split_end + 1 :])
    if not any(tok in tail_text for tok in heavy_tokens):
        return None

    # Verify idempotency of prefix: any array written via `wp::array_store(arr, ...)` in prefix
    # must NOT be read anywhere in the prefix (so re-running the prefix in `_cold_slow` is bit-exact).
    prefix_lines_raw = body[: split_end + 1]
    prefix_text = "\n".join(ln for ln in prefix_lines_raw if not ln.lstrip().startswith(("//", "#line")))
    written_arrays = set(_ARRAY_STORE_RE.findall(prefix_text))
    if written_arrays:
        for wa in written_arrays:
            # Check if `wa` appears in any non-array_store line in prefix (e.g. wp::address / wp::load / wp::view).
            for ln in prefix_lines_raw:
                s = ln.strip()
                if not s or s.startswith(("//", "#line")):
                    continue
                if f"wp::array_store({wa}," in s:
                    continue
                if re.search(rf"\b{re.escape(wa)}\b", s):
                    return None

    var_decls = _emit_func_var_decls(adj, indent="    ")
    if var_decls is None:
        return None

    # Rewrite early-return guards in prefix: `if (cond) { return; }` -> `if (cond) goto wp_cf_done;`.
    span_by_start = {st: (en, cond) for st, en, cond in early_ret_spans}
    fast_prefix: list[str] = []
    idx_p = 0
    while idx_p <= split_end:
        if idx_p in span_by_start:
            en, cond = span_by_start[idx_p]
            fast_prefix.append(f"    if ({cond}) goto wp_cf_done;")
            idx_p = en + 1
            continue
        ln = body[idx_p]
        if not ln.lstrip().startswith("#line"):
            fast_prefix.append("    " + ln)
        idx_p += 1

    extra_args = (
        f"{forward_args},\n"
        f"    wp::array_t<wp::int32> var__wp_cold_q,\n"
        f"    wp::array_t<wp::int32> var__wp_cold_meta"
    )
    fast_name = forward_name + "_cold_fast"
    slow_name = forward_name + "_cold_slow"

    kernel_a = "\n".join(
        [
            f'extern "C" __launch_bounds__(256) __global__ void {fast_name}(',
            f"    {extra_args})",
            "{",
            "    const size_t _idx = static_cast<size_t>(blockIdx.z * gridDim.y + blockIdx.y) * static_cast<size_t>(gridDim.x * blockDim.x) + static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);",
            "    if (_idx >= dim.size) return;",
            *var_decls,
            "    bool wp_cold_need = false;",
            *fast_prefix,
            "    wp_cold_need = true;",
            "wp_cf_done:;",
            *_wave_enqueue_snippet("    ", "wp_cold_need", "static_cast<wp::int32>(_idx)"),
            "}",
        ]
    )

    # Build Kernel B (`_cold_slow`) from original `forward_body`:
    # replace `return;` with `goto wp_cs_next;` inside the drain loop.
    orig_fb_lines = forward_body.splitlines()
    rewritten_slow_body: list[str] = []
    for ln in orig_fb_lines:
        if ln.lstrip().startswith("#line"):
            continue
        if ln.strip() == "return;":
            lpad = ln[: len(ln) - len(ln.lstrip())]
            rewritten_slow_body.append(f"    {lpad}goto wp_cs_next;")
        else:
            rewritten_slow_body.append(f"    {ln}")

    kernel_b = "\n".join(
        [
            f'extern "C" __launch_bounds__(128) __global__ void {slow_name}(',
            f"    {extra_args})",
            "{",
            "    int wp_cs_nq = __hip_atomic_load(&var__wp_cold_meta.data[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq <= 0) return;",
            "    const int wp_cs_ovf = __hip_atomic_load(&var__wp_cold_meta.data[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
            "    if (wp_cs_nq > var__wp_cold_q.shape[0]) wp_cs_nq = var__wp_cold_q.shape[0];",
            "    const size_t wp_cs_tid = static_cast<size_t>(blockIdx.x * blockDim.x + threadIdx.x);",
            "    const size_t wp_cs_stride = static_cast<size_t>(gridDim.x * blockDim.x);",
            "    const size_t wp_cs_lim = (wp_cs_ovf != 0) ? dim.size : static_cast<size_t>(wp_cs_nq);",
            "    for (size_t wp_cs_qi = wp_cs_tid; wp_cs_qi < wp_cs_lim; wp_cs_qi += wp_cs_stride) {",
            "        const size_t _idx = (wp_cs_ovf != 0) ? wp_cs_qi : static_cast<size_t>(var__wp_cold_q.data[wp_cs_qi]);",
            *rewritten_slow_body,
            "    wp_cs_next:;",
            "    }",
            *_last_block_reset_snippet("    "),
            "}",
        ]
    )

    meta = {
        "pattern": 3,
        "fast_name": fast_name,
        "slow_name": slow_name,
        "fast_block_dim": 256,
        "slow_block_dim": 128,
        "num_args": len(adj.args),
        "fast_writes_user_arrays": bool(written_arrays),
        "wg_filter_compact": False,
        "force_inline_funcs": [],
    }
    return f"{kernel_a}\n\n{kernel_b}\n", meta


def project_cold_branch_split_direct(
    adj,
    options: dict,
    forward_name: str,
    forward_args: str,
    forward_body: str,
) -> tuple[str, dict] | None:
    """Emit Pattern 2 direct 1D cold-branch split siblings for grid-stride or non-grid-stride 1D kernels."""
    if os.environ.get("WARP_HIP_COLD_SPLIT", "1") != "1":
        return None
    allowed = os.environ.get("WARP_HIP_COLD_SPLIT_PATTERNS", "1,2")
    if "2" not in allowed:
        return None
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if (
        arch != "gfx1201"
        or (options.get("mode") or warp.config.mode or "release") != "release"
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
        or not adj.blocks
    ):
        return None
    return _project_pattern2_direct(adj, options, forward_name, forward_args, forward_body, {}, {})


def project_cold_branch_split(
    adj,
    options: dict,
    forward_name: str,
    forward_args: str,
    forward_body: str,
    wgc_body: str | None = None,
) -> tuple[str, dict] | None:
    """Detect and emit cold-branch split sibling kernels (`_cold_fast`, `_cold_slow`)."""
    if os.environ.get("WARP_HIP_COLD_SPLIT", "1") != "1":
        return None
    arch = str(options.get("output_arch", "")).partition(":")[0]
    has_struct_arg = any(is_struct(a.type) for a in adj.args)
    if (
        arch != "gfx1201"
        or (options.get("mode") or warp.config.mode or "release") != "release"
        or options.get("verify_fp")
        or warp.config.verify_fp
        or options.get("verify_autograd_array_access")
        or warp.config.verify_autograd_array_access
        or adj.deterministic.enabled
        or adj.emits_adjoint()
        or adj.uses_grad_call
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.kernel_dim not in (1, 2)
        or adj.get_total_required_shared() > 0
        or any(is_tile(v.type) or is_tile_stack(v.type) for v in adj.variables)
        or not adj.blocks
    ):
        return None

    lines_cache: dict = {}
    pure_cache: dict = {}
    allowed = os.environ.get("WARP_HIP_COLD_SPLIT_PATTERNS", "1,2")

    if wgc_body is not None:
        if adj.kernel_dim == 1 and "2" in allowed and not has_struct_arg:
            return _project_pattern2_loop_internal(
                adj, options, forward_name, forward_args, forward_body, wgc_body, lines_cache, pure_cache
            )
        return None
    if adj.kernel_dim == 1 and "1" in allowed and not has_struct_arg:
        res = _project_pattern1_grid_stride(
            adj, options, forward_name, forward_args, lines_cache, pure_cache
        )
        if res is not None:
            return res
    if adj.kernel_dim == 1 and "2" in allowed:
        res = _project_pattern2_direct(
            adj, options, forward_name, forward_args, forward_body, lines_cache, pure_cache
        )
        if res is not None:
            return res
    if "3" in allowed and not has_struct_arg:
        return _project_pattern3_early_return(
            adj, options, forward_name, forward_args, forward_body, lines_cache, pure_cache
        )
    return None


_CONST_DECL_RE = re.compile(r"^\s*const\s+.+?\b(var_\w+)\s*=\s*.+;\s*$")
_LOCAL_DECL_RE = re.compile(r"^\s*(.+?)\s+(var_\w+)\s*;\s*$")
_PARAM_NAME_RE = re.compile(r"\b(var_\w+|ret_\d+)\s*$")
_GOTO_RE = re.compile(r"\bgoto\s+(\w+)\s*;")
_LABEL_RE = re.compile(r"^\s*(\w+)\s*:\s*;?\s*$")


def _isolated_projection(lines, source, result):
    mentions = [line for line in lines if re.search(rf"\b(?:{source}|{result})\b", line)]
    if len(mentions) != 1:
        return False
    match = re.fullmatch(rf"{source} = wp::mul\((var_\w+), (var_\w+)\);", mentions[0])
    return bool(match and not {source, result}.intersection(match.groups()))


def _aggregate_tail_returns(tail_name, params, args, lines):
    """Replace complete tuples of simple output assignments with a single return."""
    outputs = []
    keep = []
    for i, (param, arg) in enumerate(zip(params, args, strict=True)):
        if not arg.startswith(("_tail_ret_", "&_tail_ret_")):
            keep.append(i)
            continue
        match = re.fullmatch(r"(wp::(?:vec_t|mat_t)<[0-9, ]+wp::float32>)\s*&\s*(ret_\d+)", param)
        if not match or match[2] != f"ret_{len(outputs)}":
            return None
        outputs.append(match.groups())
    if len(outputs) < 2 or not lines:
        return None

    result_type = tail_name + "_result"
    body = []
    pending = []
    for line in lines:
        code = line.partition("//")[0].strip()
        if not code:
            body.append(line)
            continue
        if code == "return;":
            if len(pending) != len(outputs):
                return None
            body.append(f"{line[:line.index('return')]}return {result_type}{{{', '.join(pending)}}};")
            pending.clear()
        elif re.search(r"\b(?:return|ret_\d+)\b", code):
            match = re.fullmatch(r"ret_(\d+) = (var_\d+);", code)
            if not match or int(match[1]) != len(pending):
                return None
            pending.append(match[2])
        elif pending:
            return None
        else:
            body.append(line)
    if pending or code != "return;":
        return None
    decl = "struct " + result_type + " {\n" + "".join(f"    {t} {n};\n" for t, n in outputs) + "};\n"
    assign = [f"    {n} = _tail_result.{n};" for _, n in outputs]
    return result_type, decl, [params[i] for i in keep], [args[i] for i in keep], body, assign


def maybe_outline_heavy_func_tail(
    c_func_name: str,
    return_type: str,
    forward_args: list[str],
    forward_body: str,
    min_exec_lines: int = 800,
    min_branch_lines: int = 80,
    min_tail_lines: int = 600,
    adj=None,
) -> tuple[str, str] | None:
    """Outline the cold tail after a heavy early-return branch of a large @wp.func.

    On gfx1201, polymorphic dispatch helpers (e.g., multi-type joint/shape
    evaluators with `if (kind == A) { ... return; } <huge tail for B, C, D>`)
    get fully inlined into the calling kernel, merging all branches' live
    ranges into 256 VGPRs + kilobytes of scratch spills. Outlining the tail
    after the first heavy early-return branch into a `static WP_NOINLINE`
    sibling keeps the early-return path completely inline (zero call overhead)
    while preventing LLVM from allocating registers/stack for the tail on the
    fast path.
    """
    if os.environ.get("WARP_HIP_OUTLINE_HEAVY_TAIL", "1") != "1":
        return None
    if "__syncthreads" in forward_body or "wp::tile_" in forward_body or "asm(" in forward_body:
        return None

    lines = forward_body.splitlines()
    sep_indices = [i for i, ln in enumerate(lines) if ln.strip() == "//---------"]
    if len(sep_indices) < 2:
        return None
    decl_start = sep_indices[0] + 1
    exec_start = sep_indices[1] + 1
    decl_lines = lines[decl_start : sep_indices[1]]
    exec_lines = lines[exec_start:]
    if len(exec_lines) < min_exec_lines:
        return None

    # Find the first top-level `if (var_X) { ... return; }` with >= min_branch_lines
    # and >= min_tail_lines remaining after it.
    split_idx = None
    depth = 0
    i = 0
    n_exec = len(exec_lines)
    while i < n_exec:
        s = exec_lines[i].strip()
        if depth == 0 and _IF_VAR_RE.match(s):
            close_idx = _find_matching_brace(exec_lines, i)
            if close_idx is None:
                return None
            # Check last non-blank/non-comment statement inside the if-block is a return.
            last_stmt = ""
            for j in range(close_idx - 1, i, -1):
                sj = exec_lines[j].strip()
                if sj and not sj.startswith(("//", "#line")):
                    last_stmt = sj
                    break
            branch_len = close_idx - i
            tail_len = n_exec - (close_idx + 1)
            if (
                (last_stmt == "return;" or last_stmt.startswith("return "))
                and branch_len >= min_branch_lines
                and tail_len >= min_tail_lines
            ):
                # Ensure next non-blank line is NOT `else`
                nxt_i = _next_code_idx(exec_lines, close_idx + 1, n_exec)
                if nxt_i is not None and not exec_lines[nxt_i].strip().startswith("else"):
                    branch_start = i
                    split_idx = close_idx + 1
                    break
            i = close_idx + 1
            continue
        depth += s.count("{") - s.count("}")
        i += 1

    if split_idx is None:
        return None

    prefix_lines = exec_lines[:split_idx]
    tail_lines = exec_lines[split_idx:]
    prefix_text = "\n".join(prefix_lines)
    tail_text = "\n".join(tail_lines)

    # Reject if any goto/label crosses the split boundary, or if kernel-only
    # implicit vars (_idx, dim) appear in the tail.
    prefix_labels = {m.group(1) for ln in prefix_lines if (m := _LABEL_RE.match(ln))}
    tail_labels = {m.group(1) for ln in tail_lines if (m := _LABEL_RE.match(ln))}
    prefix_gotos = set(_GOTO_RE.findall(prefix_text))
    tail_gotos = set(_GOTO_RE.findall(tail_text))
    if (prefix_gotos & tail_labels) or (tail_gotos & prefix_labels):
        return None
    if re.search(r"\b(_idx|dim)\b", tail_text):
        return None

    prefix_toks = set(re.findall(r"\b(var_\w+|ret_\d+)\b", prefix_text))
    tail_toks = set(re.findall(r"\b(var_\w+|ret_\d+)\b", tail_text))

    # Parse local declarations.
    const_decls: dict[str, str] = {}
    local_decls: dict[str, tuple[str, str]] = {}  # name -> (ctype, full_line)
    other_decls: list[str] = []
    for ln in decl_lines:
        s = ln.strip()
        if not s or s.startswith(("//", "#line")):
            other_decls.append(ln)
            continue
        mc = _CONST_DECL_RE.match(ln)
        if mc:
            const_decls[mc.group(1)] = ln
            continue
        ml = _LOCAL_DECL_RE.match(ln)
        if ml:
            ctype, vname = ml.group(1).strip(), ml.group(2)
            if "[" in vname or "[" in ctype:
                return None
            local_decls[vname] = (ctype, ln)
            continue
        # Unrecognized declaration (e.g. initialized non-const local); bail safely.
        return None

    # Identify live-across local variables.
    live_locals: list[tuple[str, str]] = []
    tail_only_decls: list[str] = []
    prefix_keep_decls: list[str] = []
    for ln in decl_lines:
        s = ln.strip()
        if not s or s.startswith(("//", "#line")):
            prefix_keep_decls.append(ln)
            continue
        mc = _CONST_DECL_RE.match(ln)
        if mc:
            vname = mc.group(1)
            if vname in prefix_toks:
                prefix_keep_decls.append(ln)
            if vname in tail_toks:
                tail_only_decls.append(ln)
            continue
        ml = _LOCAL_DECL_RE.match(ln)
        if ml:
            vname = ml.group(2)
            ctype = local_decls[vname][0]
            in_p = vname in prefix_toks
            in_t = vname in tail_toks
            if in_p and in_t:
                # Bail if address of live-across local is taken in prefix or tail.
                if re.search(rf"&\s*\(*\s*{re.escape(vname)}\b", prefix_text) or re.search(
                    rf"&\s*\(*\s*{re.escape(vname)}\b", tail_text
                ):
                    return None
                prefix_keep_decls.append(ln)
                live_locals.append((ctype, vname))
            elif in_p:
                prefix_keep_decls.append(ln)
            elif in_t:
                tail_only_decls.append(ln)

    # Build tail helper parameter list from original forward_args + live_locals.
    # 1. Strip `const T&` -> `T` for non-output params so calling the WP_NOINLINE
    #    tail does not force caller locals onto scratch.
    # 2. For 1D `wp::array_t<T>` params (verified via `adj.args`), pass compact
    #    `(T* data, wp::int32 stride0, wp::int32 shape0)` (16B instead of 56B)
    #    and reconstruct the local `wp::array_t<T>` inside the cold tail helper,
    #    dramatically shrinking the caller's AMDGPU ABI call-frame scratch size.
    # 3. For `ret_k` pointer outputs (`T* ret_k`), pass a tail-branch-local
    #    temporary `&_tail_ret_k` and copy out `*ret_k = _tail_ret_k` after the
    #    call so the caller's output variables never have their address taken
    #    on the hot early-return path (keeping them in VGPRs instead of scratch).
    arr1d_ctypes: dict[str, str] = {}
    if adj is not None:
        from warp._src.types import array as _wp_array  # noqa: PLC0415
        from warp._src.types import matches_array_class as _matches_arr  # noqa: PLC0415

        for a in getattr(adj, "args", ()):
            if _matches_arr(a.type, _wp_array) and getattr(a.type, "ndim", 0) == 1:
                arr1d_ctypes[f"var_{a.label}"] = a.ctype()

    tail_params: list[str] = []
    call_args: list[str] = []
    tail_reconstruct_lines: list[str] = []
    ret_pre_lines: list[str] = []
    ret_post_lines: list[str] = []

    for arg_decl in forward_args:
        ad = arg_decl.strip()
        if ad.startswith("wp::launch_bounds_t<") and ad.endswith(" dim"):
            continue
        mp = _PARAM_NAME_RE.search(ad)
        if not mp:
            return None
        pname = mp.group(1)
        if pname in tail_toks:
            if pname.startswith("ret_") and (ad.endswith(f"* {pname}") or ad.endswith(f"& {pname}")):
                is_ptr = ad.endswith(f"* {pname}")
                val_type = ad[: -len(f"* {pname}")].strip()
                tmp_ret = f"_tail_{pname}"
                tail_params.append(ad)
                call_args.append(f"&{tmp_ret}" if is_ptr else tmp_ret)
                ret_pre_lines.append(f"    {val_type} {tmp_ret};")
                ret_post_lines.append(f"    *{pname} = {tmp_ret};" if is_ptr else f"    {pname} = {tmp_ret};")
                continue
            if not pname.startswith("ret_") and ad.startswith("const ") and "& " in ad:
                ad = ad[len("const ") :].replace("& ", " ", 1)
            if pname in arr1d_ctypes and ad.startswith("wp::array_t<") and ad.endswith(f"> {pname}"):
                elem_t = ad[len("wp::array_t<") : -len(f"> {pname}")].strip()
                tail_params.append(f"{elem_t}* _d_{pname}")
                tail_params.append(f"wp::int32 _s_{pname}")
                tail_params.append(f"wp::int32 _n_{pname}")
                call_args.append(f"{pname}.data")
                call_args.append(f"{pname}.strides[0]")
                call_args.append(f"{pname}.shape[0]")
                tail_reconstruct_lines.append(f"    wp::array_t<{elem_t}> {pname};")
                tail_reconstruct_lines.append(f"    {pname}.data = _d_{pname};")
                tail_reconstruct_lines.append(f"    {pname}.grad = nullptr;")
                tail_reconstruct_lines.append(f"    {pname}.strides[0] = _s_{pname};")
                tail_reconstruct_lines.append(f"    {pname}.shape[0] = _n_{pname};")
                tail_reconstruct_lines.append(f"    {pname}.ndim = 1;")
                continue
            tail_params.append(ad)
            call_args.append(pname)

    # A transform already passed by value carries its rotation and translation.
    # Re-extract those values in the tail if both operands stay untouched on
    # the path to the final, always-returning prefix branch.
    rebuild = {}
    live = {name: tp for tp, name in live_locals}
    before = [line.partition("//")[0].strip() for line in prefix_lines[:branch_start]]
    depth = 0
    if any("goto " in ln or _LABEL_RE.match(ln) for ln in before):
        before = []
    for pos, line in enumerate(before):
        depth += line.count("{") - line.count("}")
        if depth:
            continue
        m = re.fullmatch(r"(var_\d+) = wp::transform_get_(rotation|translation)\((var_\d+)\);", line)
        if not m or live.get(m[3]) != "wp::transform_t<wp::float32>":
            continue
        target = "wp::quat_t<wp::float32>" if m[2] == "rotation" else "wp::vec_t<3, wp::float32>"
        if live.get(m[1]) != target:
            continue
        # A reference obtained earlier (e.g. wp::index) can still mutate
        # either value without mentioning its name after the extraction.
        # Only accept a single by-value definition and no earlier uses.
        if not _isolated_projection(before[:pos], m[3], m[1]):
            continue
        if any(re.search(rf"\b({m[1]}|{m[3]}|goto)\b|[{{}}]", ln) for ln in before[pos + 1 :]):
            continue
        rebuild[m[1]] = line

    for ctype, vname in live_locals:
        if vname in rebuild:
            tail_reconstruct_lines.append(f"    {ctype} {rebuild[vname]}")
            continue
        tail_params.append(f"{ctype} {vname}")
        call_args.append(vname)

    tail_name = f"{c_func_name}_hip_tail"
    aggregate = _aggregate_tail_returns(tail_name, tail_params, call_args, tail_lines) if return_type == "void" else None
    decl, helper_type = "", return_type
    if aggregate:
        helper_type, decl, tail_params, call_args, tail_lines, ret_post_lines = aggregate
    tail_params_str = ",\n    ".join(tail_params)
    tail_body_str = (
        "    //---------\n"
        "    // primal vars\n"
        + ("\n".join(tail_reconstruct_lines) + "\n" if tail_reconstruct_lines else "")
        + "\n".join(tail_only_decls)
        + "\n    //---------\n"
        + "\n".join(tail_lines)
        + "\n"
    )
    tail_helper = (
        f"\n{decl}static WP_NOINLINE CUDA_CALLABLE {helper_type} {tail_name}(\n"
        f"    {tail_params_str})\n"
        "{\n"
        f"{tail_body_str}"
        "}\n"
    )

    call_expr = f"{tail_name}({', '.join(call_args)})"
    if aggregate:
        tail_call_lines = [f"    const auto _tail_result = {call_expr};", *ret_post_lines, "    return;"]
    elif return_type == "void":
        tail_call_lines = ret_pre_lines + [f"    {call_expr};"] + ret_post_lines + ["    return;"]
    else:
        tail_call_lines = ret_pre_lines + [f"    {return_type} _tail_rv = {call_expr};"] + ret_post_lines + ["    return _tail_rv;"]

    rewritten_body = (
        "    //---------\n"
        + "\n".join(prefix_keep_decls)
        + "\n    //---------\n"
        + "\n".join(prefix_lines)
        + "\n"
        + "\n".join(tail_call_lines)
        + "\n"
    )
    return tail_helper, rewritten_body
