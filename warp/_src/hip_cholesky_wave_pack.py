# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wave32-packed (block_dim=128, 4 worlds/WG) sibling emission for register-only fused Cholesky+solve on gfx1201."""

from __future__ import annotations

import re

from warp._src.hip_linesearch_efc import _callees_wave32_safe, _eligible_common, _strip_cpp_line_comments

_CHOL_DIRECT_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::hip_wave32_cholesky_solve_direct<"
    r"(?P<n>\d+),\s*(?P<upper>true|false),\s*(?P<bc>true|false)>\(\s*"
    r"(?P<arr>var_[a-zA-Z0-9_]+),\s*(?P<off0>var_\d+),\s*(?P<off1>var_\d+),\s*"
    r"(?P<rhs>var_\d+),\s*(?P=out)\s*\);$",
    re.MULTILINE,
)

_CHOL_INDEXED_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::hip_wave32_cholesky_solve_indexed<"
    r"(?P<n>\d+),\s*(?P<upper>true|false),\s*(?P<bc>true|false)>\(\s*"
    r"(?P<m>var_[a-zA-Z0-9_]+),\s*(?P<idx>var_[a-zA-Z0-9_]+),\s*(?P<idx_off>var_\d+),\s*"
    r"(?P<val_off>var_\d+),\s*(?P<rhs>var_\d+),\s*(?P=out)\s*\);$",
    re.MULTILINE,
)

_TILE_SH_1D_DECL_RE = re.compile(
    r"^(?P<indent>[ \t]*)wp::tile_shared_t<(?P<typ>wp::vec_t<\d+,\s*[^>]+>|[^,<]+),\s*"
    r"wp::tile_layout_strided_t<wp::tile_shape_t<(?P<len>\d+)>,\s*wp::tile_stride_t<1>>,\s*true>\s+"
    r"(?P<var>var_\d+)\s*=\s*wp::tile_alloc_empty<[^\n;]+>\(\s*\);$",
    re.MULTILINE,
)

_TILE_REG_1D_DECL_RE = re.compile(
    r"^(?P<indent>[ \t]*)wp::tile_register_t<(?P<typ>wp::vec_t<\d+,\s*[^>]+>|[^,<]+),\s*"
    r"wp::tile_layout_register_t<wp::tile_shape_t<(?P<len>\d+)>>>\s+"
    r"(?P<var>var_\d+)\s*=\s*wp::tile_register_t<[^\n;]+>\{\s*\};$",
    re.MULTILINE,
)

_TILE_LOAD_1D_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_load<wp::float32,\s*(?P<bc>true|false),\s*false,\s*(?P<len>\d+)>"
    r"\(\s*(?P<arr>var_[a-zA-Z0-9_]+),\s*(?P<off>var_\d+)\s*\);$",
    re.MULTILINE,
)

_TILE_STORE_1D_RE = re.compile(
    r"^(?P<indent>[ \t]*)wp::tile_store<wp::float32,\s*(?P<bc>true|false),\s*false>"
    r"\(\s*(?P<arr>var_[a-zA-Z0-9_]+),\s*(?P<off>var_\d+),\s*(?P<src>var_\d+)\s*\);$",
    re.MULTILINE,
)

_TILE_BMAP_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_binary_map\(\s*"
    r"(?P<fn>[a-zA-Z_][a-zA-Z0-9_:]*),\s*(?P<a>var_\d+),\s*(?P<b>var_\d+)\s*\);$",
    re.MULTILINE,
)

_TILE_UMAP_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_unary_map\(\s*"
    r"(?P<fn>[a-zA-Z_][a-zA-Z0-9_:]*),\s*(?P<a>var_\d+)\s*\);$",
    re.MULTILINE,
)

_TILE_REDUCE_ADD_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_reduce\(\s*wp::add,\s*(?P<src>var_\d+)\s*\);$",
    re.MULTILINE,
)

_TILE_EXTRACT_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<out>var_\d+)\s*=\s*wp::tile_extract\(\s*(?P<src>var_\d+),\s*(?P<idx>var_\d+)\s*\);$",
    re.MULTILINE,
)


def project_cholesky_wave32_packed(adj, options, forward_body: str) -> str | None:
    """Emit a gfx1201 block_dim=128 (4 worlds/WG, 0 B LDS) sibling for fused wave32 Cholesky+solve kernels."""
    if (
        adj.kernel_dim not in (1, 2)
        or options.get("block_dim") != 32
        or not _eligible_common(adj, options)
        or not _callees_wave32_safe(adj)
    ):
        return None

    code_only = _strip_cpp_line_comments(forward_body)
    direct_matches = list(_CHOL_DIRECT_RE.finditer(code_only))
    indexed_matches = list(_CHOL_INDEXED_RE.finditer(code_only))
    if len(direct_matches) + len(indexed_matches) != 1:
        return None

    chol_match = direct_matches[0] if direct_matches else indexed_matches[0]
    n = int(chol_match.group("n"))
    if not (2 <= n <= 48):
        return None

    zero_consts = set(re.findall(r"\bconst\s+wp::int32\s+(var_\d+)\s*=\s*0\s*;", code_only))

    vec_tiles: dict[str, str] = {}
    scalar_tiles: dict[str, str] = {}
    ok = True

    def _repl_sh_decl(m: re.Match[str]) -> str:
        nonlocal ok
        length = int(m.group("len"))
        typ = m.group("typ").strip()
        var = m.group("var")
        indent = m.group("indent")
        if length == n:
            vec_tiles[var] = typ
            return f"{indent}{typ} {var}_v0{{}}, {var}_v1{{}};"
        if length == 1:
            scalar_tiles[var] = typ
            return f"{indent}{typ} {var}{{}};"
        ok = False
        return m.group(0)

    def _repl_reg_decl(m: re.Match[str]) -> str:
        nonlocal ok
        length = int(m.group("len"))
        typ = m.group("typ").strip()
        var = m.group("var")
        indent = m.group("indent")
        if length == n:
            vec_tiles[var] = typ
            return f"{indent}{typ} {var}_v0{{}}, {var}_v1{{}};"
        ok = False
        return m.group(0)

    out = _TILE_SH_1D_DECL_RE.sub(_repl_sh_decl, forward_body)
    out = _TILE_REG_1D_DECL_RE.sub(_repl_reg_decl, out)
    if not ok or not vec_tiles:
        return None

    def _repl_load(m: re.Match[str]) -> str:
        nonlocal ok
        var = m.group("out")
        length = int(m.group("len"))
        if length != n or vec_tiles.get(var) != "wp::float32":
            ok = False
            return m.group(0)
        return (
            f"{m.group('indent')}wp::hip_wave32_load_1d<{n}, {m.group('bc')}>"
            f"({m.group('arr')}, {m.group('off')}, {var}_v0, {var}_v1);"
        )

    def _repl_direct(m: re.Match[str]) -> str:
        nonlocal ok
        rhs = m.group("rhs")
        dst = m.group("out")
        if vec_tiles.get(rhs) != "wp::float32" or vec_tiles.get(dst) != "wp::float32":
            ok = False
            return m.group(0)
        return (
            f"{m.group('indent')}wp::hip_wave32_cholesky_solve_direct_reg<{n}, {m.group('upper')}, {m.group('bc')}>"
            f"({m.group('arr')}, {m.group('off0')}, {m.group('off1')}, {rhs}_v0, {rhs}_v1, {dst}_v0, {dst}_v1);"
        )

    def _repl_indexed(m: re.Match[str]) -> str:
        nonlocal ok
        rhs = m.group("rhs")
        dst = m.group("out")
        if vec_tiles.get(rhs) != "wp::float32" or vec_tiles.get(dst) != "wp::float32":
            ok = False
            return m.group(0)
        return (
            f"{m.group('indent')}wp::hip_wave32_cholesky_solve_indexed_reg<{n}, {m.group('upper')}, {m.group('bc')}>"
            f"({m.group('m')}, {m.group('idx')}, {m.group('idx_off')}, {m.group('val_off')}, "
            f"{rhs}_v0, {rhs}_v1, {dst}_v0, {dst}_v1);"
        )

    def _repl_bmap(m: re.Match[str]) -> str:
        nonlocal ok
        dst = m.group("out")
        a = m.group("a")
        b = m.group("b")
        fn = m.group("fn")
        if dst not in vec_tiles:
            ok = False
            return m.group(0)
        a0, a1 = (f"{a}_v0", f"{a}_v1") if a in vec_tiles else (a, a)
        b0, b1 = (f"{b}_v0", f"{b}_v1") if b in vec_tiles else (b, b)
        if a not in vec_tiles and b not in vec_tiles:
            ok = False
            return m.group(0)
        indent = m.group("indent")
        return f"{indent}{dst}_v0 = {fn}({a0}, {b0}); {dst}_v1 = {fn}({a1}, {b1});"

    def _repl_umap(m: re.Match[str]) -> str:
        nonlocal ok
        dst = m.group("out")
        a = m.group("a")
        fn = m.group("fn")
        if dst not in vec_tiles or a not in vec_tiles:
            ok = False
            return m.group(0)
        indent = m.group("indent")
        return f"{indent}{dst}_v0 = {fn}({a}_v0); {dst}_v1 = {fn}({a}_v1);"

    def _repl_reduce(m: re.Match[str]) -> str:
        nonlocal ok
        dst = m.group("out")
        src = m.group("src")
        if dst not in scalar_tiles or src not in vec_tiles or scalar_tiles[dst] != vec_tiles[src]:
            ok = False
            return m.group(0)
        if scalar_tiles[dst] not in ("wp::float32", "wp::vec_t<2, wp::float32>"):
            ok = False
            return m.group(0)
        return f"{m.group('indent')}{dst} = wp::hip_wave32_reduce_add<{n}>({src}_v0, {src}_v1);"

    def _repl_extract(m: re.Match[str]) -> str:
        nonlocal ok
        src = m.group("src")
        idx = m.group("idx")
        if src not in scalar_tiles or idx not in zero_consts:
            ok = False
            return m.group(0)
        return f"{m.group('indent')}{m.group('out')} = {src};"

    def _repl_store(m: re.Match[str]) -> str:
        nonlocal ok
        src = m.group("src")
        if vec_tiles.get(src) != "wp::float32":
            ok = False
            return m.group(0)
        return (
            f"{m.group('indent')}wp::hip_wave32_store_1d<{n}, {m.group('bc')}>"
            f"({m.group('arr')}, {m.group('off')}, {src}_v0, {src}_v1);"
        )

    out = _TILE_LOAD_1D_RE.sub(_repl_load, out)
    out = _CHOL_DIRECT_RE.sub(_repl_direct, out)
    out = _CHOL_INDEXED_RE.sub(_repl_indexed, out)
    out = _TILE_BMAP_RE.sub(_repl_bmap, out)
    out = _TILE_UMAP_RE.sub(_repl_umap, out)
    out = _TILE_REDUCE_ADD_RE.sub(_repl_reduce, out)
    out = _TILE_EXTRACT_RE.sub(_repl_extract, out)
    out = _TILE_STORE_1D_RE.sub(_repl_store, out)

    if not ok:
        return None

    lowered_code_only = _strip_cpp_line_comments(out)
    # Reject if any unlowered tile, shared memory, or block-level primitive remains.
    if re.search(
        r"\b(?:wp::)?tile(?:_[a-zA-Z0-9_]+)?\b|\b(?:__)?syncthreads\b|_syncthreads|\bWP_TILE_SYNC\b"
        r"|\bthreadIdx\b|\bblockDim\b|\bbuiltin_block_dim\b",
        lowered_code_only,
    ):
        return None

    # Reject if any vector tile variable name is still referenced without _v0/_v1.
    for var in vec_tiles:
        if re.search(rf"\b{re.escape(var)}\b", lowered_code_only):
            return None

    return out
