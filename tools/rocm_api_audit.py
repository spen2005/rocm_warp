# SPDX-License-Identifier: Apache-2.0
"""Compare independently imported Warp frontends and list downstream use as CSV."""

import argparse
import ast
import csv
import importlib
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path


def signature(obj):
    if isinstance(obj, (classmethod, staticmethod)):
        obj = obj.__func__
    if not callable(obj):
        return {"kind": "property" if isinstance(obj, property) else "attribute"}
    try:
        params = inspect.signature(obj).parameters.values()
    except (TypeError, ValueError):
        return {"kind": "callable"}
    # Function and sentinel reprs can include a process-specific memory address.
    return {
        "parameters": [
            (p.name, p.kind.name, None if p.default is p.empty else re.sub(r" at 0x[0-9a-fA-F]+", "", repr(p.default)))
            for p in params
        ]
    }


def inventory(root, used_names):
    sys.path.insert(0, str(root.resolve()))
    import warp
    from warp._src.context import builtin_functions

    if Path(warp.__file__).resolve().parent != root.resolve() / "warp":
        raise RuntimeError(f"Unexpected Warp import: {warp.__file__}")
    result = {}

    def inspect_exports(module, prefix):
        for name in dir(module):
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            qualified = prefix + name
            result[qualified] = signature(obj)
            if inspect.isclass(obj) and obj.__module__.startswith("warp"):
                for member in dir(obj):
                    if not member.startswith("_"):
                        result[f"{qualified}.{member}"] = signature(inspect.getattr_static(obj, member))

    inspect_exports(warp, "")
    # Public domain modules are explicitly imported in Warp. Inspect their exported
    # names too, including classes only reachable through these namespaces.
    package = root / "warp"
    for path in sorted(package.rglob("*.py")):
        parts = path.relative_to(package).with_suffix("").parts
        if parts[0] in {"_src", "bin", "examples", "native", "tests"}:
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts or any(part.startswith("_") for part in parts):
            continue
        name = ".".join(parts)
        module = importlib.import_module("warp." + name)
        result[name] = signature(module)
        inspect_exports(module, name + ".")
    for name in used_names:
        if "." not in name or name in result:
            continue
        obj = warp
        for i, part in enumerate(name.split(".")):
            try:
                obj = getattr(obj, part)
            except AttributeError:
                try:
                    obj = importlib.import_module("warp." + ".".join(name.split(".")[: i + 1]))
                except ModuleNotFoundError:
                    break
        else:
            result[name] = signature(obj)
    for name, fn in builtin_functions.items():
        overloads = [kernel_signature(f) for f in getattr(fn, "overloads", (fn,)) if not f.hidden]
        if overloads:
            result.setdefault(name, {})["overloads"] = sorted(overloads, key=json.dumps)
    return result


def kernel_signature(f):
    from warp._src.types import type_repr

    # Some builtins infer their result from the tile shape or overload arguments.
    # For these, record the dispatch function name without executing user code.
    result = type_repr(f.value_type) if f.value_type is not None else getattr(f.value_func, "__qualname__", None)
    return {
        "inputs": [(name, type_repr(t)) for name, t in f.input_types.items()],
        "result": result,
        "variadic": f.variadic,
        "defaults": [(name, re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value))) for name, value in f.defaults.items()],
    }


def downstream_use(root):
    uses = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "warp" or alias.name.startswith("warp."):
                        if alias.asname:
                            aliases[alias.asname] = alias.name.removeprefix("warp").strip(".")
                        else:
                            aliases["warp"] = ""
            elif isinstance(node, ast.ImportFrom) and (
                node.module == "warp" or (node.module or "").startswith("warp.")
            ):
                for alias in node.names:
                    prefix = node.module.removeprefix("warp").strip(".")
                    aliases[alias.asname or alias.name] = ".".join(filter(None, (prefix, alias.name)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and aliases.get(node.id):
                uses.setdefault(aliases[node.id], set()).add(str(path.relative_to(root)))
            if not isinstance(node, ast.Attribute):
                continue
            fields = []
            while isinstance(node, ast.Attribute):
                fields.append(node.attr)
                node = node.value
            if isinstance(node, ast.Name) and node.id in aliases:
                name = ".".join(filter(None, (aliases[node.id], *reversed(fields))))
                uses.setdefault(name, set()).add(str(path.relative_to(root)))
    return uses


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inventory", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--candidate", type=Path)
    cli.add_argument("--downstream", type=Path)
    args = cli.parse_args()
    if args.inventory:
        print(json.dumps(inventory(args.inventory, json.load(sys.stdin))))
        sys.exit()
    if not all((args.reference, args.candidate, args.downstream)):
        cli.error("--reference, --candidate and --downstream are required")
    uses = downstream_use(args.downstream)
    reference, candidate = [
        json.loads(
            subprocess.check_output(
                [sys.executable, __file__, "--inventory", str(root)], input=json.dumps(sorted(uses)).encode()
            )
        )
        for root in (args.reference, args.candidate)
    ]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["symbol", "reference", "candidate", "call_shape_and_kernel_signature", "downstream_files"])
    for name in sorted(reference.keys() | candidate.keys() | uses.keys()):
        signature = ""
        if name in reference and name in candidate:
            signature = "equal" if reference[name] == candidate[name] else "different"
        writer.writerow(
            [name, int(name in reference), int(name in candidate), signature, " ".join(sorted(uses.get(name, ())))]
        )
