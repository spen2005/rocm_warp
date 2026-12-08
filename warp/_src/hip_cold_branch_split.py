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


def _build_pattern1_fast_func(fn, lines_cache: dict, pure_cache: dict) -> tuple[str, str] | None:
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
    return fast_name, "\n".join(func_lines) + "\n"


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

    # Verify lim_var and stride_var are uniform (not tid-tainted) and no control flow before loop.
    tid_tainted = {tid_var}
    uniform_pre_lines: list[str] = []
    for i in range(tid_line + 1, rng_line):
        s = body[i].strip()
        if not s or s.startswith(("//", "#line")):
            continue
        if re.search(r"\b(?:return|if)\b", s) or any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT):
            return None
        ml = _LHS_RE.match(s)
        if ml:
            rhs = s[ml.end() :]
            if any(tok in tid_tainted for tok in _VAR_TOK_RE.findall(rhs)):
                tid_tainted.add(ml[1])
            else:
                uniform_pre_lines.append(body[i])
        else:
            uniform_pre_lines.append(body[i])
    if lim_var in tid_tainted or stride_var in tid_tainted:
        return None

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
    fast_fn_name, fast_fn_src = built

    # Compute reload_lines from filter_lines needed by heavy_lines.
    heavy_uses: set[str] = set()
    for line in heavy_lines:
        s = line.strip()
        if s and not s.startswith(("//", "#line")):
            heavy_uses.update(_VAR_TOK_RE.findall(s))
    heavy_uses.discard(idx_var)
    if any(tok in tid_tainted for tok in heavy_uses):
        return None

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
    if filter_clean and skip_var is not None:
        fast_loop = [
            f"    __shared__ wp::int32 wp_fc_q[{q_size}];",
            "    const unsigned int wp_fc_max = __popc(static_cast<unsigned int>(__ballot(true)));",
            "    unsigned int wp_fc_cnt = 0u;",
            f"    const wp::int32 wp_fc_grid_stride = static_cast<wp::int32>(gridDim.x * blockDim.x);",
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
            "        bool wp_cold_need = false;",
            "        if (wp_fc_lane2 < wp_fc_take) {",
            f"            {idx_var} = wp_fc_q[(threadIdx.x >> 5) * 64u + wp_fc_cnt + wp_fc_lane2];",
            *[f"            {ln.strip()}" for ln in reload_clean],
            *[f"            {ln.strip()}" for ln in heavy_prefix],
            f"            wp_cold_need = {fast_fn_name}({call_args_str});",
            "        }",
            *_wave_enqueue_snippet("        ", "wp_cold_need", idx_var),
            "    }",
        ]
    else:
        fast_loop = [
            "    const wp::int32 wp_fc_grid_stride = static_cast<wp::int32>(gridDim.x * blockDim.x);",
            f"    for ({idx_var} = {tid_var}; {stride_var} > 0 && {idx_var} < {lim_var}; {idx_var} += {fast_stride_expr}) {{",
            *[f"        {ln.strip()}" for ln in heavy_prefix],
            f"        const bool wp_cold_need = {fast_fn_name}({call_args_str});",
            *_wave_enqueue_snippet("        ", "wp_cold_need", idx_var),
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

    # Build Kernel B (`_cold_slow`) with static grid-stride (optimal for uniform per-item Pattern 1 work).
    heavy_all_clean = [ln for ln in heavy_lines if not ln.lstrip().startswith("#line")]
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
            "    const int wp_cs_tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);",
            "    const int wp_cs_stride = static_cast<int>(gridDim.x * blockDim.x);",
            "    if (wp_cs_ovf == 0) {",
            "        for (int wp_cs_qi = wp_cs_tid; wp_cs_qi < wp_cs_nq; wp_cs_qi += wp_cs_stride) {",
            f"            {idx_var} = var__wp_cold_q.data[wp_cs_qi];",
            *[f"            {ln.strip()}" for ln in reload_clean],
            *[f"            {ln.strip()}" for ln in heavy_all_clean],
            "        }",
            "    } else {",
            f"        for (int wp_cs_qi = wp_cs_tid; wp_cs_qi < {lim_var}; wp_cs_qi += wp_cs_stride) {{",
            f"            {idx_var} = wp_cs_qi;",
            *(
                [
                    *[f"            {ln.strip()}" for ln in filter_clean],
                    f"            if ({skip_var}) continue;",
                ]
                if (filter_clean and skip_var is not None)
                else []
            ),
            *[f"            {ln.strip()}" for ln in heavy_all_clean],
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
    return f"{fast_fn_src}\n{kernel_a}\n\n{kernel_b}\n", meta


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
    if not heavy_tokens:
        return None

    # 1. Scan pure prefix up to top-level `if (fast_cond) { ... return; }`.
    depth = 0
    fast_start = fast_end = None
    fast_cond = None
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
                tail_text = "\n".join(f_lines[end_i + 1 :])
                if (
                    last_inner > i
                    and f_lines[last_inner].strip() == "return;"
                    and any(tok in tail_text for tok in heavy_tokens)
                ):
                    fast_start, fast_end, fast_cond = i, end_i, m_if[1]
                    break
        if any(tok in s for tok in _FORBIDDEN_SIDE_EFFECT) or "goto " in s or s == "return;":
            return None
        if any(tok in s for tok in impure_tokens):
            return None
        depth += s.count("{") - s.count("}")
        if depth < 0:
            return None
        i += 1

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

    prefix_lines = ["    " + ln for ln in f_lines[:fast_start] if not ln.lstrip().startswith("#line")]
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
        or adj.kernel_dim not in (1, 2)
        or adj.get_total_required_shared() > 0
        or any(is_tile(v.type) or is_tile_stack(v.type) for v in adj.variables)
        or any(is_struct(a.type) for a in adj.args)
        or not adj.blocks
    ):
        return None

    lines_cache: dict = {}
    pure_cache: dict = {}
    allowed = os.environ.get("WARP_HIP_COLD_SPLIT_PATTERNS", "1,2")

    if wgc_body is not None:
        if adj.kernel_dim == 1 and "2" in allowed:
            return _project_pattern2_loop_internal(
                adj, options, forward_name, forward_args, forward_body, wgc_body, lines_cache, pure_cache
            )
        return None
    if adj.kernel_dim == 1 and "1" in allowed:
        res = _project_pattern1_grid_stride(
            adj, options, forward_name, forward_args, lines_cache, pure_cache
        )
        if res is not None:
            return res
    if "3" in allowed:
        return _project_pattern3_early_return(
            adj, options, forward_name, forward_args, forward_body, lines_cache, pure_cache
        )
    return None
