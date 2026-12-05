# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wave32-packed (block_dim=128) + wave-owned LDS row accumulator for 2D (nworld, 32) tiled kernels on gfx1201."""

from __future__ import annotations

import re

from warp._src.hip_linesearch_efc import (
    _callees_wave32_safe,
    _eligible_common,
    _lower_tiles_to_wave32,
    _strip_cpp_line_comments,
)
from warp._src.types import array, float32, matches_array_class

_TID2D_LOWERED_RE = re.compile(
    r"\b(?P<w>var_\d+)\s*=\s*static_cast<wp::int32>\(_idx\s*>>\s*5\)\s*;\s*"
    r"(?P<tid>var_\d+)\s*=\s*static_cast<wp::int32>\(_idx\s*&\s*31\)\s*;"
)

_WAVE_BARRIER_TOKEN = "__builtin_amdgcn_wave_barrier()"


def _const_int_map(code_only: str) -> dict[str, int]:
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"\bconst\s+wp::int32\s+(var_\d+)\s*=\s*(-?\d+)\s*;", code_only)}


def _const_zero_floats(code_only: str) -> set[str]:
    return set(re.findall(r"\bconst\s+wp::float32\s+(var_\d+)\s*=\s*0\.0f?\s*;", code_only))


def _same_bound(a: str, b: str, const_ints: dict[str, int]) -> bool:
    if a == b:
        return True
    return a in const_ints and b in const_ints and const_ints[a] == const_ints[b]


def project_tiled_wave_lds_row(adj, options, forward_body: str):
    """Emit a gfx1201 block_dim=128 (4 worlds/WG) sibling with wave-owned LDS row accumulation.

    Targets 2D (nworld, 32) block_dim=32 tile-reduce kernels that:
      1. Zero a 2D FP32 row target[worldid, 0..nv-1]
      2. Sync intra-wave and scatter into target[worldid, col] via row-owned FP32 atomics
      3. Sync intra-wave and read target[worldid, dofid] back in a matching 0..nv-1 loop.

    The sibling packs 4 worlds per 128-thread WG, lowers tile_reduce(wp.add) to wave32 shuffles,
    lowers _syncthreads to wave barriers, accumulates the scatter in __shared__ float wp_lds_row[4][64],
    and stores each element back to target[worldid, dofid] once in the post-sync loop.
    """
    if (
        adj.kernel_dim != 2
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or not options.get("hip_coalesce_local_fp32")
        or getattr(adj, "hip_tid_axis0_mutated", False)
        or not _callees_wave32_safe(adj)
    ):
        return None

    wave_body = _lower_tiles_to_wave32(forward_body)
    if wave_body is None:
        return None

    code_only = _strip_cpp_line_comments(wave_body)
    tid_matches = list(_TID2D_LOWERED_RE.finditer(code_only))
    if len(tid_matches) != 1:
        return None
    w_emit = tid_matches[0].group("w")
    tid_emit = tid_matches[0].group("tid")

    arg_index = {
        f"var_{arg.label}": i
        for i, arg in enumerate(adj.args)
        if matches_array_class(arg.type, array) and arg.type.ndim == 2 and arg.type.dtype == float32
    }
    if not arg_index:
        return None

    # Find row-owned FP32 atomic scatter sites (distinct_row view or direct 2D atomic_add).
    distinct_re = re.compile(
        r"^(?P<indent>[ \t]*)(?P<ret>var_\d+)\s*=\s*wp::hip_atomic_add_distinct_row\(\s*"
        r"(?P<view>var_\d+)\s*,\s*(?P<col>var_\d+)\s*,\s*(?P<val>var_\d+)\s*,\s*"
        r"(?P<target>var_[a-zA-Z0-9_]+)\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*_idx\s*,\s*dim\s*\)\s*;$",
        re.MULTILINE,
    )
    direct_re = re.compile(
        r"^(?P<indent>[ \t]*)(?P<ret>var_\d+)\s*=\s*wp::atomic_add\(\s*"
        r"(?P<target>var_[a-zA-Z0-9_]+)\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P<col>var_\d+)\s*,\s*(?P<val>var_\d+)\s*\)\s*;$",
        re.MULTILINE,
    )

    distinct_matches = [m for m in distinct_re.finditer(wave_body) if m.group("target") in arg_index]
    direct_matches = [m for m in direct_re.finditer(wave_body) if m.group("target") in arg_index]
    all_scatters = distinct_matches + direct_matches
    if not all_scatters:
        return None

    targets = {m.group("target") for m in all_scatters}
    if len(targets) != 1:
        return None
    target_emit = next(iter(targets))
    target_idx = arg_index[target_emit]

    const_ints = _const_int_map(code_only)
    zero_floats = _const_zero_floats(code_only)

    # 1. Match the zeroing loop: for dofid in range(tid, upper, 32): target[worldid, dofid] = 0.0
    zero_loop_re = re.compile(
        r"(?P<indent>[ \t]*)(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
        + re.escape(tid_emit)
        + r"\s*,\s*(?P<upper>var_\d+)\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<dof>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?:[ \t]*//[^\n]*\n)*"
        r"(?P<store_indent>[ \t]*)wp::array_store\(\s*"
        + re.escape(target_emit)
        + r"\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=dof)\s*,\s*(?P<zvar>var_\d+)\s*\);\s*\n"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;"
    )
    zero_matches = list(zero_loop_re.finditer(wave_body))
    if len(zero_matches) != 1:
        return None
    zm = zero_matches[0]
    if zm.group("zvar") not in zero_floats:
        return None
    zero_upper = zm.group("upper")

    # 2. Match the post-sync read loop containing target[worldid, dofid] load.
    read_loop_re = re.compile(
        r"(?P<bdim>var_\d+)\s*=\s*static_cast<wp::int32>\(32\);\s*\n"
        r"[ \t]*(?P<rng>var_\d+)\s*=\s*wp::range\(\s*"
        + re.escape(tid_emit)
        + r"\s*,\s*(?P<upper>var_\d+)\s*,\s*(?P=bdim)\s*\);\s*\n"
        r"[ \t]*start_for_(?P<lid>\d+):;\s*\n"
        r"[ \t]*if\s*\(\s*iter_cmp\(\s*(?P=rng)\s*\)\s*==\s*0\s*\)\s*goto\s+end_for_(?P=lid);\s*\n"
        r"[ \t]*(?P<dof>var_\d+)\s*=\s*wp::iter_next\(\s*(?P=rng)\s*\);\s*\n"
        r"(?P<body_mid>.*?)"
        r"(?P<load_indent>[ \t]*)(?P<addr>var_\d+)\s*=\s*wp::address\(\s*"
        + re.escape(target_emit)
        + r"\s*,\s*"
        + re.escape(w_emit)
        + r"\s*,\s*(?P=dof)\s*\);\s*\n"
        r"[ \t]*(?P<loaded>var_\d+)\s*=\s*wp::load\(\s*(?P=addr)\s*,\s*"
        + re.escape(target_emit)
        + r"\s*,\s*var_\d+\s*\);\s*\n"
        r"(?P<body_tail>.*?)"
        r"[ \t]*goto\s+start_for_(?P=lid);\s*\n"
        r"[ \t]*end_for_(?P=lid):;",
        re.DOTALL,
    )
    read_matches = list(read_loop_re.finditer(wave_body))
    if len(read_matches) != 1:
        return None
    rm = read_matches[0]
    if not _same_bound(zero_upper, rm.group("upper"), const_ints):
        return None

    # Verify ordering: zero loop -> wave barrier -> all scatters -> wave barrier -> read loop.
    first_scatter_pos = min(m.start() for m in all_scatters)
    last_scatter_end = max(m.end() for m in all_scatters)
    if not (zm.end() < first_scatter_pos and last_scatter_end < rm.start()):
        return None
    if _WAVE_BARRIER_TOKEN not in wave_body[zm.end() : first_scatter_pos]:
        return None
    if _WAVE_BARRIER_TOKEN not in wave_body[last_scatter_end : rm.start()]:
        return None

    # Verify addr_var in the read loop is used nowhere else (declaration + address + load = 3 occurrences).
    addr_var = rm.group("addr")
    if len(re.findall(rf"\b{re.escape(addr_var)}\b", code_only)) != 3:
        return None

    # Verify view_var(s) for distinct_row scatters are used nowhere else (declaration + view + scatter = 3 occurrences).
    view_replacements: list[tuple[str, str]] = []
    for m in distinct_matches:
        view_var = m.group("view")
        if len(re.findall(rf"\b{re.escape(view_var)}\b", code_only)) != 3:
            return None
        view_pat = re.compile(
            rf"^(?P<indent>[ \t]*){re.escape(view_var)}\s*=\s*wp::view\(\s*{re.escape(target_emit)}\s*,\s*{re.escape(w_emit)}\s*\)\s*;$",
            re.MULTILINE,
        )
        vm = list(view_pat.finditer(wave_body))
        if len(vm) != 1:
            return None
        view_replacements.append((vm[0].group(0), f"{vm[0].group('indent')}/* wp_lds_row view elided */"))

    # Apply rewrites.
    rewritten = wave_body

    # Rewrite 1: zero loop -> zero wp_lds_row[wp_wave][dof]
    old_zero_store = (
        f"{zm.group('store_indent')}wp::array_store({target_emit}, {w_emit}, {zm.group('dof')}, {zm.group('zvar')});"
    )
    new_zero_store = (
        f"{zm.group('store_indent')}if (static_cast<unsigned>({zm.group('dof')}) < 64u) "
        f"wp_lds_row[wp_wave][{zm.group('dof')}] = {zm.group('zvar')};"
    )
    if rewritten.count(old_zero_store) != 1:
        return None
    rewritten = rewritten.replace(old_zero_store, new_zero_store, 1)

    # Rewrite 2: elide view(s) and replace atomic scatter(s) with LDS atomicAdd.
    for old_view, new_view in view_replacements:
        rewritten = rewritten.replace(old_view, new_view, 1)

    for m in all_scatters:
        ind = m.group("indent")
        ret = m.group("ret")
        col = m.group("col")
        val = m.group("val")
        lds_add = (
            f"{ind}{ret} = (static_cast<unsigned>({col}) < static_cast<unsigned>({target_emit}.shape[1])) "
            f"? ::atomicAdd(&wp_lds_row[wp_wave][{col}], {val}) : 0.0f;"
        )
        rewritten = rewritten.replace(m.group(0), lds_add, 1)

    # Rewrite 3: read loop -> read wp_lds_row[wp_wave][dof] and store once to global target[worldid, dof].
    load_pair_re = re.compile(
        rf"^(?P<indent>[ \t]*){re.escape(addr_var)}\s*=\s*wp::address\(\s*{re.escape(target_emit)}\s*,\s*"
        rf"{re.escape(w_emit)}\s*,\s*{re.escape(rm.group('dof'))}\s*\);\s*\n"
        rf"[ \t]*{re.escape(rm.group('loaded'))}\s*=\s*wp::load\(\s*{re.escape(addr_var)}\s*,\s*"
        rf"{re.escape(target_emit)}\s*,\s*var_\d+\s*\);$",
        re.MULTILINE,
    )
    ind = rm.group("load_indent")
    dof = rm.group("dof")
    loaded = rm.group("loaded")
    lds_read_and_store = (
        f"{ind}{loaded} = (static_cast<unsigned>({dof}) < 64u) ? wp_lds_row[wp_wave][{dof}] : 0.0f;\n"
        f"{ind}wp::array_store({target_emit}, {w_emit}, {dof}, {loaded});"
    )
    rewritten, n_load = load_pair_re.subn(lambda _m: lds_read_and_store, rewritten, count=1)
    if n_load != 1:
        return None

    # Final safety check: every remaining reference to target_emit in code must be our bounds check or final store.
    final_code = _strip_cpp_line_comments(rewritten)
    allowed_refs = len(all_scatters) + 1  # shape[1] in each scatter + 1 array_store in post-sync loop
    actual_refs = len(re.findall(rf"\b{re.escape(target_emit)}\b", final_code))
    if actual_refs != allowed_refs:
        return None

    storage_str = "__shared__ float wp_lds_row[4][64];"
    reset_str = "const unsigned wp_wave = threadIdx.x >> 5;"
    return storage_str, reset_str, rewritten, target_idx
