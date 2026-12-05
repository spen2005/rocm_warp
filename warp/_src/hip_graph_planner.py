# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-metadata-driven native HIP graph planner for gfx1201.

Implements two graph-level optimization passes on captured HIP conditional graphs
using only compiler-emitted kernel role metadata and capture-time array provenance
(zero hardcoded kernel names or HSACO digests):

  Pass 1 (Cholesky sideband):
    Connects (chol_initial in parent_graph, h_incremental in body_graph,
    chol_loop in body_graph) with a graph-owned 64-bit per-world sideband
    buffer (uint32[nworld, 2]) so chol_loop skips clean panels.

  Pass 2 (Zero + Force Scatter fusion):
    Matches (zero_2d -> force_scatter_lds) pairs with identical output and
    early-return guard descriptors, turns zero_2d into a 0-work no-op, and
    swaps force_scatter_lds to its store-only wave-LDS sibling.
"""

from __future__ import annotations

import ctypes
import os
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from warp._src.types import ARRAY_FLAG_HIP_LOCAL_ALLOCATION, _launch_bounds_classes, array_t

_NODE_TYPE_KERNEL = 0
_NODE_TYPE_MEMSET = 2
_NODE_TYPE_EMPTY = 5
_NODE_TYPE_WAIT_EVENT = 6
_NODE_TYPE_EVENT_RECORD = 7
_NODE_TYPE_MEM_ALLOC = 10
_NODE_TYPE_MEM_FREE = 11

_RW_TAG_QFRC_DENSE = -101
_RW_TAG_H_INC_DENSE = -102
_RW_TAG_LS_ELLIPTIC = -103
_RW_TAG_UEFC_ELLIPTIC = -104
_RW_TAG_JTDAJ_DENSE = -105
_RW_TAG_JTDACJ_SPARSE_ELL = -106
_RW_TAG_MULJAC_DENSE = -107
_RW_TAG_MULJAC_SPARSE_COMPACT = -108
_RW_TAG_MULM_SPARSE_COMPACT = -109
_RW_TAG_H_SEED_COMPACT = -110
_RW_TAG_CHOL_BLOCKED_COMPACT = -111


class _HipMemsetParams(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("elementSize", ctypes.c_uint32),
        ("height", ctypes.c_size_t),
        ("pitch", ctypes.c_size_t),
        ("value", ctypes.c_uint32),
        ("width", ctypes.c_size_t),
    ]


_HIP_MEMSET_GET_PARAMS_FN: Any = False


def _get_hip_memset_node_info(node_ptr: int) -> tuple[int, int, int] | None:
    """Return (dst_ptr, nbytes, value) for a hipGraphNodeTypeMemset node, or None if unavailable."""
    global _HIP_MEMSET_GET_PARAMS_FN
    if _HIP_MEMSET_GET_PARAMS_FN is False:
        fn = None
        for lib_name in (None, "libamdhip64.so"):
            try:
                lib = ctypes.CDLL(lib_name) if lib_name is None else ctypes.CDLL(lib_name, mode=getattr(os, "RTLD_NOLOAD", 4))
                cand = getattr(lib, "hipGraphMemsetNodeGetParams", None)
                if cand is not None:
                    cand.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HipMemsetParams)]
                    cand.restype = ctypes.c_int
                    fn = cand
                    break
            except OSError:
                continue
        _HIP_MEMSET_GET_PARAMS_FN = fn
    if _HIP_MEMSET_GET_PARAMS_FN is None:
        return None
    mp = _HipMemsetParams()
    if int(_HIP_MEMSET_GET_PARAMS_FN(ctypes.c_void_p(node_ptr), ctypes.byref(mp))) != 0:
        return None
    dst = int(mp.dst) if mp.dst else 0
    if not dst:
        return None
    elem = max(int(mp.elementSize), 1)
    h = max(int(mp.height), 1)
    row_bytes = max(int(mp.pitch), int(mp.width) * elem)
    nbytes = row_bytes * h
    if nbytes <= 0:
        return None
    return (dst, nbytes, int(mp.value))


def _get_hip_memset_node_span(node_ptr: int) -> tuple[int, int] | None:
    """Return (dst_ptr, nbytes) for a hipGraphNodeTypeMemset node, or None if unavailable."""
    info = _get_hip_memset_node_info(node_ptr)
    if info is None:
        return None
    return (info[0], info[1])


def _desc_byte_span(desc: array_t, ndim: int, elem_bytes: int) -> tuple[int, int] | None:
    base = int(desc.data)
    if not base:
        return (0, 0)
    lo = base
    hi = base + max(1, elem_bytes)
    for ax in range(ndim):
        sh = int(desc.shape[ax])
        st = int(desc.strides[ax])
        if sh <= 0:
            return (base, 0)
        if st < 0:
            lo += (sh - 1) * st
        else:
            hi += (sh - 1) * st
    return (lo, hi - lo)

_API_SPECS = (
    ("wp_hip_graph_get_nodes", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int], ctypes.c_int),
    (
        "wp_hip_graph_get_edges",
        [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_int],
        ctypes.c_int,
    ),
    ("wp_hip_graph_node_get_type", [ctypes.c_void_p], ctypes.c_int),
    (
        "wp_hip_graph_kernel_node_get_info",
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ],
        ctypes.c_int,
    ),
    (
        "wp_hip_graph_kernel_node_set_info",
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_void_p,
        ],
        ctypes.c_int,
    ),
    ("wp_hip_graph_get_conditional_parent", [ctypes.c_void_p], ctypes.c_void_p),
    ("wp_hip_graph_get_conditional_node", [ctypes.c_void_p], ctypes.c_void_p),
    ("wp_hip_graph_alloc_sideband", [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_void_p),
    ("wp_hip_graph_alloc_host_params", [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_void_p),
    ("wp_hip_graph_bypass_and_destroy_node", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
    ("wp_hip_graph_rewire_concurrent", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
)


@dataclass(frozen=True)
class GraphRoleMeta:
    role: str
    sibling_func: int
    num_args: int
    kernel_dim: int
    info: dict[str, Any]


@dataclass
class _KernelNodeInfo:
    node: int
    func: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_bytes: int
    kernel_params: int
    meta: GraphRoleMeta | None


# Global registry: hipFunction_t (int) -> GraphRoleMeta
_ROLE_REGISTRY: dict[int, GraphRoleMeta] = {}

# Secondary registry for elliptic / dense-init roles (avoids colliding with pyramidal roles).
_ELLIPTIC_ROLE_REGISTRY: dict[int, GraphRoleMeta] = {}

# Global RW effect registry: hipFunction_t (int) -> (all_array_indices, write_array_indices)
_RW_REGISTRY: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}

# Capture-time array provenance: (device_ordinal, data_ptr) -> (alloc_ptr, alloc_capacity)
_CAPTURE_PROVENANCE: dict[tuple[int, int], tuple[int, int]] = {}

# Tracks whether core bindings have been initialized per core library object id.
_BOUND_CORES: dict[int, bool] = {}


def register_kernel_rw(
    func_ptr: int | None,
    all_arrays: tuple[int, ...] | list[int],
    write_arrays: tuple[int, ...] | list[int],
) -> None:
    """Register conservative array read/write parameter indices for a compiled kernel entry."""
    if not func_ptr:
        return
    addr = int(func_ptr.value) if hasattr(func_ptr, "value") else int(func_ptr)
    if not addr:
        return
    raw_writes = [int(i) for i in write_arrays]
    clean_writes: list[int] = []
    i = 0
    n = len(raw_writes)
    _ALL_RW_TAGS = (
        _RW_TAG_QFRC_DENSE,
        _RW_TAG_H_INC_DENSE,
        _RW_TAG_LS_ELLIPTIC,
        _RW_TAG_UEFC_ELLIPTIC,
        _RW_TAG_JTDAJ_DENSE,
        _RW_TAG_JTDACJ_SPARSE_ELL,
        _RW_TAG_MULJAC_DENSE,
        _RW_TAG_MULJAC_SPARSE_COMPACT,
        _RW_TAG_MULM_SPARSE_COMPACT,
        _RW_TAG_H_SEED_COMPACT,
        _RW_TAG_CHOL_BLOCKED_COMPACT,
    )
    while i < n:
        v = raw_writes[i]
        if v in _ALL_RW_TAGS and i + 1 < n:
            plen = raw_writes[i + 1]
            if plen >= 0 and i + 2 + plen <= n:
                p = raw_writes[i + 2 : i + 2 + plen]
                if v == _RW_TAG_QFRC_DENSE and plen == 8:
                    register_kernel_role(
                        addr,
                        "qfrc_dense",
                        0,
                        p[7],
                        2,
                        {
                            "role": "qfrc_dense",
                            "nefc_idx": p[0],
                            "njmax_idx": p[1],
                            "j_idx": p[2],
                            "force_idx": p[3],
                            "changed_idx": p[4],
                            "done_idx": p[5],
                            "qfrc_idx": p[6],
                            "num_args": p[7],
                            "kernel_dim": 2,
                        },
                    )
                elif v == _RW_TAG_H_INC_DENSE and plen == 10:
                    register_kernel_role(
                        addr,
                        "h_incremental_dense",
                        0,
                        p[9],
                        2,
                        {
                            "role": "h_incremental_dense",
                            "nv_idx": p[0],
                            "j_idx": p[1],
                            "d_idx": p[2],
                            "state_idx": p[3],
                            "qids_idx": p[4],
                            "qcnt_idx": p[5],
                            "tpw_idx": p[6],
                            "h_idx": p[7],
                            "active_value": p[8],
                            "num_args": p[9],
                            "kernel_dim": 2,
                        },
                    )
                elif v == _RW_TAG_LS_ELLIPTIC and plen == 42:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="linesearch_iter_elliptic",
                        sibling_func=0,
                        num_args=p[41],
                        kernel_dim=2,
                        info={
                            "role": "linesearch_iter_elliptic",
                            "nv_idx": p[0], "tol_idx": p[1], "ls_tol_idx": p[2], "impratio_idx": p[3],
                            "ne_idx": p[4], "nf_idx": p[5], "nefc_idx": p[6], "qfrc_smooth_idx": p[7],
                            "contact_friction_idx": p[8], "contact_dim_idx": p[9], "contact_efc_addr_idx": p[10],
                            "efc_type_idx": p[11], "efc_id_idx": p[12],
                            "rownnz_idx": p[13], "rowadr_idx": p[14], "colind_idx": p[15],
                            "j_idx": p[16], "d_idx": p[17], "floss_idx": p[18], "njmax_idx": p[19],
                            "nacon_idx": p[20], "scale_idx": p[21], "jaref_in_idx": p[22], "search_idx": p[23],
                            "sdot_idx": p[24], "mv_idx": p[25], "jv_in_idx": p[26], "quad_in_idx": p[27],
                            "done_idx": p[28], "qacc_idx": p[29], "ma_idx": p[30], "overflow_idx": p[31],
                            "jaref_out_idx": p[32], "jv_out_idx": p[33], "quad_out_idx": p[34],
                            "imp_idx": p[35], "alpha_idx": p[36], "ls_iterations": p[37],
                            "overflow_ls_bit": p[38], "ct_elliptic": p[39], "is_sparse": p[40],
                            "num_args": p[41],
                        },
                    )
                elif v == _RW_TAG_UEFC_ELLIPTIC and plen == 21:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="update_efc_elliptic",
                        sibling_func=0,
                        num_args=p[20],
                        kernel_dim=2,
                        info={
                            "role": "update_efc_elliptic",
                            "impratio_idx": p[0], "ne_idx": p[1], "nf_idx": p[2], "nefc_idx": p[3],
                            "njmax_idx": p[4], "nacon_idx": p[5], "efc_type_idx": p[6], "ct_elliptic": p[7],
                            "efc_id_idx": p[8], "contact_friction_idx": p[9], "contact_dim_idx": p[10],
                            "contact_efc_addr_idx": p[11], "jaref_idx": p[12], "d_idx": p[13], "floss_idx": p[14],
                            "done_idx": p[15], "force_idx": p[16], "state_idx": p[17],
                            "cone_rows": p[18], "st_cone": p[19], "num_args": p[20],
                        },
                    )
                elif v == _RW_TAG_JTDAJ_DENSE and plen == 15:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="jtdaj_dense_tiled",
                        sibling_func=0,
                        num_args=p[14],
                        kernel_dim=2,
                        info={
                            "role": "jtdaj_dense_tiled",
                            "nv_idx": p[0], "m_colind_idx": p[1], "m_hinit_i_idx": p[2], "nefc_idx": p[3],
                            "m_idx": p[4], "j_idx": p[5], "d_idx": p[6], "state_idx": p[7],
                            "done_idx": p[8], "h_idx": p[9], "nv_pad_const": p[10], "njmax_const": p[11],
                            "nC_const": p[12], "is_elliptic": p[13], "num_args": p[14],
                        },
                    )
                elif v == _RW_TAG_JTDACJ_SPARSE_ELL and plen == 21:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="jtdacj_sparse_elliptic",
                        sibling_func=0,
                        num_args=p[20],
                        kernel_dim=3,
                        info={
                            "role": "jtdacj_sparse_elliptic",
                            "impratio_idx": p[0], "contact_friction_idx": p[1], "contact_dim_idx": p[2],
                            "efc_id_idx": p[3], "adr_idx": p[4], "nrow_idx": p[5], "nblock_idx": p[6],
                            "rownnz_idx": p[7], "rowadr_idx": p[8], "colind_idx": p[9], "j_idx": p[10],
                            "d_idx": p[11], "state_idx": p[12], "jaref_idx": p[13], "done_idx": p[14],
                            "h_idx": p[15], "st_cone": p[16], "st_quad": p[17], "max_condim": p[18],
                            "dof_cdof_idx": p[19], "num_args": p[20],
                        },
                    )
                elif v == _RW_TAG_MULJAC_DENSE and plen == 9:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="mul_jac_vec_dense",
                        sibling_func=0,
                        num_args=p[8],
                        kernel_dim=3,
                        info={
                            "role": "mul_jac_vec_dense",
                            "nefc_idx": p[0], "njmax_idx": p[1], "j_idx": p[2], "aref_idx": p[3],
                            "vec_idx": p[4], "skip_idx": p[5], "out_idx": p[6], "nv_const": p[7],
                            "num_args": p[8],
                        },
                    )
                elif v == _RW_TAG_MULJAC_SPARSE_COMPACT and plen == 12:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="mul_jac_vec_sparse_compact",
                        sibling_func=0,
                        num_args=p[11],
                        kernel_dim=3,
                        info={
                            "role": "mul_jac_vec_sparse_compact",
                            "nefc_idx": p[0], "rownnz_idx": p[1], "rowadr_idx": p[2], "colind_idx": p[3],
                            "j_idx": p[4], "dof_cdof_idx": p[5], "njmax_idx": p[6], "vec_idx": p[7],
                            "skip_idx": p[8], "out_idx": p[9], "aref_idx": p[10], "num_args": p[11],
                        },
                    )
                elif v == _RW_TAG_MULM_SPARSE_COMPACT and plen == 9:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="mul_m_sparse_compact",
                        sibling_func=0,
                        num_args=p[8],
                        kernel_dim=2,
                        info={
                            "role": "mul_m_sparse_compact",
                            "rowadr_idx": p[0], "entry_idx": p[1], "m_idx": p[2], "dof_cdof_idx": p[3],
                            "cdof_dof_idx": p[4], "vec_idx": p[5], "skip_idx": p[6], "res_idx": p[7],
                            "num_args": p[8],
                        },
                    )
                elif v == _RW_TAG_H_SEED_COMPACT and plen == 11:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="h_seed_compact",
                        sibling_func=0,
                        num_args=p[10],
                        kernel_dim=3,
                        info={
                            "role": "h_seed_compact",
                            "nv_idx": p[0], "m_elemid_idx": p[1], "nf_idx": p[2], "m_idx": p[3],
                            "d_idx": p[4], "state_idx": p[5], "fricadr_idx": p[6], "cdof_dof_idx": p[7],
                            "done_idx": p[8], "h_idx": p[9], "num_args": p[10],
                        },
                    )
                elif v == _RW_TAG_CHOL_BLOCKED_COMPACT and plen == 9:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="cholesky_blocked_compact",
                        sibling_func=0,
                        num_args=p[8],
                        kernel_dim=1,
                        info={
                            "role": "cholesky_blocked_compact",
                            "ncdof_idx": p[0], "done_idx": p[1], "grad_idx": p[2], "h_idx": p[3],
                            "hfactor_idx": p[4], "search_idx": p[5], "sdot_idx": p[6], "ndec_idx": p[7],
                            "num_args": p[8],
                        },
                    )
                i += 2 + plen
                continue
        if v >= 0:
            clean_writes.append(v)
        i += 1
    _RW_REGISTRY[addr] = (tuple(int(x) for x in all_arrays), tuple(clean_writes))


def extract_kernel_rw_meta(adj, forward_body: str) -> dict[str, Any] | None:
    """Conservatively extract (all_arrays, write_arrays) parameter indices for a kernel."""
    from warp._src.types import array, is_array, is_struct, matches_array_class  # noqa: PLC0415

    if adj.uses_grad_call:
        return None
    all_arrays: list[int] = []
    label_to_idx: dict[str, int] = {}
    for i, arg in enumerate(adj.args):
        if is_struct(arg.type):
            return None
        if is_array(arg.type):
            if not matches_array_class(arg.type, array) or is_struct(arg.type.dtype):
                return None
            all_arrays.append(i)
            label_to_idx[f"var_{arg.label}"] = i
    if not all_arrays:
        return None
    # Conservative: if any called user function (transitively) accepts arrays/structs
    # or uses a native snippet, treat all array params as potentially written.
    # Pure scalar user functions (e.g. bit-unpacking helpers) cannot mutate arrays.
    if adj.called_user_functions:
        seen_funcs: set[Any] = set()
        pending_funcs = list(adj.called_user_functions)
        may_touch_array = False
        while pending_funcs:
            f = pending_funcs.pop()
            if f in seen_funcs:
                continue
            seen_funcs.add(f)
            f_adj = getattr(f, "adj", None)
            if (
                getattr(f, "native_snippet", None) is not None
                or f_adj is None
                or getattr(f_adj, "uses_grad_call", False)
            ):
                may_touch_array = True
                break
            if any(is_array(a.type) or is_struct(a.type) for a in f_adj.args):
                may_touch_array = True
                break
            pending_funcs.extend(getattr(f_adj, "called_user_functions", ()))
        if may_touch_array:
            writes_out = list(all_arrays)
            _append_elliptic_rw_tags(adj, writes_out)
            return {"all": all_arrays, "writes": writes_out}
    # Otherwise, find all array params touched by any store/atomic/view-mutate/pointer-passing op.
    write_set: set[int] = set()
    # Map local view/alias vars back to their root array param.
    var_to_root: dict[str, int] = dict(label_to_idx)
    import re  # noqa: PLC0415

    assign_view_re = re.compile(r"\b(var_\w+)\s*=\s*wp::(?:view|copy)\(\s*(var_\w+)")
    for line in forward_body.splitlines():
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        m = assign_view_re.search(s)
        if m and m.group(2) in var_to_root:
            var_to_root[m.group(1)] = var_to_root[m.group(2)]
        if any(
            tok in s
            for tok in (
                "wp::array_store(",
                "wp::store(",
                "atomic_",
                "hip_atomic_",
                "wp_lds_accum",
                "tile_store(",
            )
        ):
            for tok in re.findall(r"\bvar_\w+\b", s):
                if tok in var_to_root:
                    write_set.add(var_to_root[tok])
    writes_out = sorted(write_set)
    if adj.kernel_dim == 2 and not adj.called_user_functions:
        from warp._src.hip_persistent_solver import (  # noqa: PLC0415
            match_h_incremental_dense,
            match_qfrc_dense,
        )

        qd = match_qfrc_dense(adj)
        if qd is not None:
            writes_out.extend(
                [
                    _RW_TAG_QFRC_DENSE,
                    8,
                    int(qd["nefc_idx"]),
                    int(qd["njmax_idx"]),
                    int(qd["j_idx"]),
                    int(qd["force_idx"]),
                    int(qd["changed_idx"]),
                    int(qd["done_idx"]),
                    int(qd["qfrc_idx"]),
                    int(qd["num_args"]),
                ]
            )
        else:
            hd = match_h_incremental_dense(adj)
            if hd is not None:
                writes_out.extend(
                    [
                        _RW_TAG_H_INC_DENSE,
                        10,
                        int(hd["nv_idx"]),
                        int(hd["j_idx"]),
                        int(hd["d_idx"]),
                        int(hd["state_idx"]),
                        int(hd["qids_idx"]),
                        int(hd["qcnt_idx"]),
                        int(hd["tpw_idx"]),
                        int(hd["h_idx"]),
                        int(hd["active_value"]),
                        int(hd["num_args"]),
                    ]
                )
    else:
        _append_elliptic_rw_tags(adj, writes_out)
    return {"all": all_arrays, "writes": writes_out}


def _append_elliptic_rw_tags(adj, writes_out: list[int]) -> None:
    """Append negative-tag role payloads for elliptic Pass 14 & dense-init kernels."""
    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        match_cholesky_blocked_compact,
        match_h_seed_compact,
        match_jtdacj_sparse_elliptic,
        match_jtdaj_dense_tiled,
        match_linesearch_elliptic,
        match_mul_jac_vec_sparse_compact,
        match_mul_m_sparse_compact,
        match_update_efc_elliptic,
    )

    if adj.kernel_dim == 1:
        ch_c = match_cholesky_blocked_compact(adj)
        if ch_c is not None:
            writes_out.extend(
                [
                    _RW_TAG_CHOL_BLOCKED_COMPACT,
                    9,
                    ch_c["ncdof_idx"], ch_c["done_idx"], ch_c["grad_idx"], ch_c["h_idx"],
                    ch_c["hfactor_idx"], ch_c["search_idx"], ch_c["sdot_idx"], ch_c["ndec_idx"],
                    ch_c["num_args"],
                ]
            )
            return
    elif adj.kernel_dim == 2:
        mm_c = match_mul_m_sparse_compact(adj)
        if mm_c is not None:
            writes_out.extend(
                [
                    _RW_TAG_MULM_SPARSE_COMPACT,
                    9,
                    mm_c["rowadr_idx"], mm_c["entry_idx"], mm_c["m_idx"], mm_c["dof_cdof_idx"],
                    mm_c["cdof_dof_idx"], mm_c["vec_idx"], mm_c["skip_idx"], mm_c["res_idx"],
                    mm_c["num_args"],
                ]
            )
            return
        ls_e = match_linesearch_elliptic(adj)
        if ls_e is not None:
            writes_out.extend(
                [
                    _RW_TAG_LS_ELLIPTIC,
                    42,
                    ls_e["nv_idx"], ls_e["tol_idx"], ls_e["ls_tol_idx"], ls_e["impratio_idx"],
                    ls_e["ne_idx"], ls_e["nf_idx"], ls_e["nefc_idx"], ls_e["qfrc_smooth_idx"],
                    ls_e["contact_friction_idx"], ls_e["contact_dim_idx"], ls_e["contact_efc_addr_idx"],
                    ls_e["efc_type_idx"], ls_e["efc_id_idx"],
                    ls_e["rownnz_idx"], ls_e["rowadr_idx"], ls_e["colind_idx"],
                    ls_e["j_idx"], ls_e["d_idx"], ls_e["floss_idx"], ls_e["njmax_idx"],
                    ls_e["nacon_idx"], ls_e["scale_idx"], ls_e["jaref_in_idx"], ls_e["search_idx"],
                    ls_e["sdot_idx"], ls_e["mv_idx"], ls_e["jv_in_idx"], ls_e["quad_in_idx"],
                    ls_e["done_idx"], ls_e["qacc_idx"], ls_e["ma_idx"], ls_e["overflow_idx"],
                    ls_e["jaref_out_idx"], ls_e["jv_out_idx"], ls_e["quad_out_idx"],
                    ls_e["imp_idx"], ls_e["alpha_idx"], ls_e["ls_iterations"],
                    ls_e["overflow_ls_bit"], ls_e["ct_elliptic"], ls_e["is_sparse"],
                    ls_e["num_args"],
                ]
            )
            return
        ue_e = match_update_efc_elliptic(adj)
        if ue_e is not None:
            writes_out.extend(
                [
                    _RW_TAG_UEFC_ELLIPTIC,
                    21,
                    ue_e["impratio_idx"], ue_e["ne_idx"], ue_e["nf_idx"], ue_e["nefc_idx"],
                    ue_e["njmax_idx"], ue_e["nacon_idx"], ue_e["efc_type_idx"], ue_e["ct_elliptic"],
                    ue_e["efc_id_idx"], ue_e["contact_friction_idx"], ue_e["contact_dim_idx"],
                    ue_e["contact_efc_addr_idx"], ue_e["jaref_idx"], ue_e["d_idx"], ue_e["floss_idx"],
                    ue_e["done_idx"], ue_e["force_idx"], ue_e["state_idx"],
                    ue_e["cone_rows"], ue_e["st_cone"], ue_e["num_args"],
                ]
            )
            return
        jt_d = match_jtdaj_dense_tiled(adj)
        if jt_d is not None:
            writes_out.extend(
                [
                    _RW_TAG_JTDAJ_DENSE,
                    15,
                    jt_d["nv_idx"], jt_d["m_colind_idx"], jt_d["m_hinit_i_idx"], jt_d["nefc_idx"],
                    jt_d["m_idx"], jt_d["j_idx"], jt_d["d_idx"], jt_d["state_idx"],
                    jt_d["done_idx"], jt_d["h_idx"], jt_d["nv_pad_const"], jt_d["njmax_const"],
                    jt_d["nC_const"], jt_d["is_elliptic"], jt_d["num_args"],
                ]
            )
            return
    elif adj.kernel_dim == 3:
        from warp._src.hip_persistent_solver import match_mul_jac_vec_dense  # noqa: PLC0415

        mj_d = match_mul_jac_vec_dense(adj)
        if mj_d is not None:
            writes_out.extend(
                [
                    _RW_TAG_MULJAC_DENSE,
                    9,
                    mj_d["nefc_idx"], mj_d["njmax_idx"], mj_d["j_idx"], mj_d["aref_idx"],
                    mj_d["vec_idx"], mj_d["skip_idx"], mj_d["out_idx"], mj_d["nv_const"],
                    mj_d["num_args"],
                ]
            )
            return
        mj_sc = match_mul_jac_vec_sparse_compact(adj)
        if mj_sc is not None:
            writes_out.extend(
                [
                    _RW_TAG_MULJAC_SPARSE_COMPACT,
                    12,
                    mj_sc["nefc_idx"], mj_sc["rownnz_idx"], mj_sc["rowadr_idx"], mj_sc["colind_idx"],
                    mj_sc["j_idx"], mj_sc["dof_cdof_idx"], mj_sc["njmax_idx"], mj_sc["vec_idx"],
                    mj_sc["skip_idx"], mj_sc["out_idx"], mj_sc["aref_idx"], mj_sc["num_args"],
                ]
            )
            return
        hs_c = match_h_seed_compact(adj)
        if hs_c is not None:
            writes_out.extend(
                [
                    _RW_TAG_H_SEED_COMPACT,
                    11,
                    hs_c["nv_idx"], hs_c["m_elemid_idx"], hs_c["nf_idx"], hs_c["m_idx"],
                    hs_c["d_idx"], hs_c["state_idx"], hs_c["fricadr_idx"], hs_c["cdof_dof_idx"],
                    hs_c["done_idx"], hs_c["h_idx"], hs_c["num_args"],
                ]
            )
            return
        jt_s = match_jtdacj_sparse_elliptic(adj)
        if jt_s is not None:
            writes_out.extend(
                [
                    _RW_TAG_JTDACJ_SPARSE_ELL,
                    21,
                    jt_s["impratio_idx"], jt_s["contact_friction_idx"], jt_s["contact_dim_idx"],
                    jt_s["efc_id_idx"], jt_s["adr_idx"], jt_s["nrow_idx"], jt_s["nblock_idx"],
                    jt_s["rownnz_idx"], jt_s["rowadr_idx"], jt_s["colind_idx"], jt_s["j_idx"],
                    jt_s["d_idx"], jt_s["state_idx"], jt_s["jaref_idx"], jt_s["done_idx"],
                    jt_s["h_idx"], jt_s["st_cone"], jt_s["st_quad"], jt_s["max_condim"],
                    jt_s["dof_cdof_idx"], jt_s["num_args"],
                ]
            )


def register_kernel_role(
    func_ptr: int | None,
    role: str,
    sibling_func: int | None,
    num_args: int,
    kernel_dim: int,
    info: dict[str, Any],
) -> None:
    """Register compiler-emitted role metadata for a loaded HIP function pointer."""
    if not func_ptr:
        return
    _ROLE_REGISTRY[int(func_ptr)] = GraphRoleMeta(
        role=role,
        sibling_func=int(sibling_func) if sibling_func else 0,
        num_args=int(num_args),
        kernel_dim=int(kernel_dim),
        info=dict(info),
    )


def record_capture_provenance(device_ordinal: int, data_ptr: int, alloc_ptr: int, alloc_capacity: int) -> None:
    """Record authenticated local allocation provenance observed during HIP graph capture."""
    if data_ptr and alloc_ptr and alloc_capacity > 0 and data_ptr == alloc_ptr:
        _CAPTURE_PROVENANCE[(device_ordinal, int(data_ptr))] = (int(alloc_ptr), int(alloc_capacity))


def clear_capture_provenance(device_ordinal: int | None = None) -> None:
    """Clear recorded capture-time provenance entries (all or for a specific device)."""
    if device_ordinal is None:
        _CAPTURE_PROVENANCE.clear()
        return
    stale = [k for k in _CAPTURE_PROVENANCE if k[0] == device_ordinal]
    for k in stale:
        _CAPTURE_PROVENANCE.pop(k, None)


def _ensure_native_api(core) -> bool:
    core_id = id(core)
    cached = _BOUND_CORES.get(core_id)
    if cached is not None:
        return cached
    for name, argtypes, restype in _API_SPECS:
        fn = getattr(core, name, None)
        if fn is None:
            _BOUND_CORES[core_id] = False
            return False
        fn.argtypes = argtypes
        fn.restype = restype
    _BOUND_CORES[core_id] = True
    return True


def _get_graph_nodes(core, graph_ptr: int) -> list[int] | None:
    n = core.wp_hip_graph_get_nodes(ctypes.c_void_p(graph_ptr), None, 0)
    if n < 0:
        return None
    if n == 0:
        return []
    buf = (ctypes.c_void_p * n)()
    got = core.wp_hip_graph_get_nodes(ctypes.c_void_p(graph_ptr), buf, n)
    if got < 0:
        return None
    return [int(buf[i]) for i in range(min(got, n)) if buf[i]]


def _get_graph_edges(core, graph_ptr: int) -> list[tuple[int, int]] | None:
    n = core.wp_hip_graph_get_edges(ctypes.c_void_p(graph_ptr), None, None, 0)
    if n < 0:
        return None
    if n == 0:
        return []
    src = (ctypes.c_void_p * n)()
    dst = (ctypes.c_void_p * n)()
    got = core.wp_hip_graph_get_edges(ctypes.c_void_p(graph_ptr), src, dst, n)
    if got < 0:
        return None
    edges = []
    for i in range(min(got, n)):
        if src[i] and dst[i]:
            edges.append((int(src[i]), int(dst[i])))
    return edges


def _inspect_kernel_node(core, node_ptr: int) -> tuple[_KernelNodeInfo | None, int | None]:
    if core.wp_hip_graph_node_get_type(ctypes.c_void_p(node_ptr)) != _NODE_TYPE_KERNEL:
        return None, None
    func = ctypes.c_void_p(0)
    grid = (ctypes.c_uint32 * 3)(0, 0, 0)
    block = (ctypes.c_uint32 * 3)(0, 0, 0)
    shared = ctypes.c_uint32(0)
    params = ctypes.c_void_p(0)
    ret = core.wp_hip_graph_kernel_node_get_info(
        ctypes.c_void_p(node_ptr),
        ctypes.byref(func),
        grid,
        block,
        ctypes.byref(shared),
        ctypes.byref(params),
    )
    if ret < 0 or not func.value or block[0] == 0:
        return None, None
    func_int = int(func.value)
    info = _KernelNodeInfo(
        node=node_ptr,
        func=func_int,
        grid=(int(grid[0]), int(grid[1]), int(grid[2])),
        block=(int(block[0]), int(block[1]), int(block[2])),
        shared_bytes=int(shared.value),
        kernel_params=int(params.value) if params.value else 0,
        meta=_ROLE_REGISTRY.get(func_int),
    )
    return info, int(ret)


def _set_kernel_node_info(
    core,
    node_ptr: int,
    func_ptr: int,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    shared_bytes: int,
    kernel_params: int,
    ok_ret: int,
) -> bool:
    g = (ctypes.c_uint32 * 3)(grid[0], grid[1], grid[2])
    b = (ctypes.c_uint32 * 3)(block[0], block[1], block[2])
    ret = core.wp_hip_graph_kernel_node_set_info(
        ctypes.c_void_p(node_ptr),
        ctypes.c_void_p(func_ptr),
        g,
        b,
        ctypes.c_uint32(shared_bytes),
        ctypes.c_void_p(kernel_params),
    )
    return int(ret) == ok_ret


def _read_param_ptr(kernel_params_addr: int, param_slot: int) -> int:
    if not kernel_params_addr:
        return 0
    ptr_array = ctypes.cast(ctypes.c_void_p(kernel_params_addr), ctypes.POINTER(ctypes.c_void_p))
    val = ptr_array[param_slot]
    return int(val) if val else 0


def _read_array_desc(kernel_params_addr: int, arg_idx: int) -> array_t | None:
    addr = _read_param_ptr(kernel_params_addr, 1 + arg_idx)
    if not addr:
        return None
    return array_t.from_address(addr)


def _read_launch_bounds(kernel_params_addr: int, ndim: int):
    addr = _read_param_ptr(kernel_params_addr, 0)
    if not addr:
        return None
    cls = _launch_bounds_classes.get(ndim)
    if cls is None:
        return None
    return cls.from_address(addr)


def _array_sig(desc: array_t, ndim: int) -> tuple:
    return (
        int(desc.data),
        tuple(int(desc.shape[i]) for i in range(ndim)),
        tuple(int(desc.strides[i]) for i in range(ndim)),
    )


def _has_local_provenance(device_ordinal: int, desc: array_t, min_bytes: int) -> tuple[int, int] | None:
    prov = _CAPTURE_PROVENANCE.get((device_ordinal, int(desc.data)))
    if prov is not None:
        alloc_ptr, cap = prov
        if alloc_ptr == int(desc.data) and cap >= min_bytes:
            return prov
        return None
    if (int(desc.flags) & ARRAY_FLAG_HIP_LOCAL_ALLOCATION) != 0 and int(desc.data) != 0:
        return (int(desc.data), min_bytes)
    return None


def _ranges_overlap(a_start: int, a_size: int, b_start: int, b_size: int) -> bool:
    return a_start < b_start + b_size and b_start < a_start + a_size


def _build_adj(edges: list[tuple[int, int]]) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    fwd: dict[int, list[int]] = defaultdict(list)
    rev: dict[int, list[int]] = defaultdict(list)
    for u, v in edges:
        fwd[u].append(v)
        rev[v].append(u)
    return fwd, rev


def _reachable(start: int, target: int, fwd: dict[int, list[int]]) -> bool:
    if start == target:
        return True
    seen = {start}
    q = deque([start])
    while q:
        cur = q.popleft()
        for nxt in fwd.get(cur, ()):
            if nxt == target:
                return True
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return False


def _ancestors(node: int, rev: dict[int, list[int]]) -> set[int]:
    seen: set[int] = set()
    q = deque([node])
    while q:
        cur = q.popleft()
        for prev in rev.get(cur, ()):
            if prev not in seen:
                seen.add(prev)
                q.append(prev)
    return seen


def _patch_node_append_array(
    core,
    parent_graph: int,
    kinfo: _KernelNodeInfo,
    new_func: int,
    extra_desc: array_t,
    ok_ret: int,
    shared_bytes: int | None = None,
) -> bool:
    assert kinfo.meta is not None
    arg_sizes = kinfo.meta.info.get("arg_sizes")
    if arg_sizes is None or len(arg_sizes) != kinfo.meta.num_args:
        return False
    bounds_cls = _launch_bounds_classes.get(kinfo.meta.kernel_dim)
    if bounds_cls is None:
        return False
    all_sizes = [ctypes.sizeof(bounds_cls), *[int(s) for s in arg_sizes], ctypes.sizeof(array_t)]
    n_orig = 1 + kinfo.meta.num_args
    ptr_bytes = (n_orig + 1) * ctypes.sizeof(ctypes.c_void_p)
    offsets: list[int] = []
    cur = (ptr_bytes + 15) & ~15
    for sz in all_sizes:
        offsets.append(cur)
        cur = (cur + sz + 15) & ~15
    total_bytes = cur
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return False
    host_addr = int(host_buf)
    orig_ptrs = ctypes.cast(ctypes.c_void_p(kinfo.kernel_params), ctypes.POINTER(ctypes.c_void_p))
    new_ptrs = ctypes.cast(ctypes.c_void_p(host_addr), ctypes.POINTER(ctypes.c_void_p))
    # Deep-copy all original arg values because hipGraphKernelNodeSetParams frees
    # HIP's old internal kernarg storage before/during copying the new params.
    for i in range(n_orig):
        dst_addr = host_addr + offsets[i]
        ctypes.memmove(ctypes.c_void_p(dst_addr), ctypes.c_void_p(orig_ptrs[i]), all_sizes[i])
        new_ptrs[i] = ctypes.c_void_p(dst_addr)
    desc_addr = host_addr + offsets[n_orig]
    ctypes.memmove(ctypes.c_void_p(desc_addr), ctypes.byref(extra_desc), ctypes.sizeof(array_t))
    new_ptrs[n_orig] = ctypes.c_void_p(desc_addr)
    return _set_kernel_node_info(
        core,
        kinfo.node,
        new_func,
        kinfo.grid,
        kinfo.block,
        kinfo.shared_bytes if shared_bytes is None else shared_bytes,
        host_addr,
        ok_ret,
    )


def _patch_node_append_params(
    core,
    parent_graph: int,
    kinfo: _KernelNodeInfo,
    new_func: int,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    extra_items: list[tuple[Any, int]],
    ok_ret: int,
    param_overrides: dict[int, tuple[Any, int]] | None = None,
    shared_bytes: int | None = None,
) -> bool:
    assert kinfo.meta is not None
    arg_sizes = kinfo.meta.info.get("arg_sizes")
    if arg_sizes is None or len(arg_sizes) != kinfo.meta.num_args:
        return False
    bounds_cls = _launch_bounds_classes.get(kinfo.meta.kernel_dim)
    if bounds_cls is None:
        return False
    all_sizes = [ctypes.sizeof(bounds_cls), *[int(s) for s in arg_sizes], *[int(sz) for _, sz in extra_items]]
    n_orig = 1 + kinfo.meta.num_args
    n_total = n_orig + len(extra_items)
    ptr_bytes = n_total * ctypes.sizeof(ctypes.c_void_p)
    offsets: list[int] = []
    cur = (ptr_bytes + 15) & ~15
    for sz in all_sizes:
        offsets.append(cur)
        cur = (cur + sz + 15) & ~15
    total_bytes = cur
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return False
    host_addr = int(host_buf)
    orig_ptrs = ctypes.cast(ctypes.c_void_p(kinfo.kernel_params), ctypes.POINTER(ctypes.c_void_p))
    new_ptrs = ctypes.cast(ctypes.c_void_p(host_addr), ctypes.POINTER(ctypes.c_void_p))
    for i in range(n_orig):
        dst_addr = host_addr + offsets[i]
        if param_overrides and i in param_overrides:
            ov_obj, ov_sz = param_overrides[i]
            ctypes.memmove(ctypes.c_void_p(dst_addr), ctypes.byref(ov_obj), ov_sz)
        else:
            ctypes.memmove(ctypes.c_void_p(dst_addr), ctypes.c_void_p(orig_ptrs[i]), all_sizes[i])
        new_ptrs[i] = ctypes.c_void_p(dst_addr)
    for j, (obj, sz) in enumerate(extra_items):
        dst_addr = host_addr + offsets[n_orig + j]
        ctypes.memmove(ctypes.c_void_p(dst_addr), ctypes.byref(obj), sz)
        new_ptrs[n_orig + j] = ctypes.c_void_p(dst_addr)
    return _set_kernel_node_info(
        core,
        kinfo.node,
        new_func,
        grid,
        block,
        kinfo.shared_bytes if shared_bytes is None else shared_bytes,
        host_addr,
        ok_ret,
    )


def _patch_node_nop_2d(core, parent_graph: int, kinfo: _KernelNodeInfo, ok_ret: int) -> bool:
    assert kinfo.meta is not None
    n_orig = 1 + kinfo.meta.num_args
    bounds_cls = _launch_bounds_classes[2]
    ptr_bytes = n_orig * ctypes.sizeof(ctypes.c_void_p)
    bounds_offset = (ptr_bytes + 15) & ~15
    total_bytes = bounds_offset + ctypes.sizeof(bounds_cls)
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return False
    host_addr = int(host_buf)
    orig_ptrs = ctypes.cast(ctypes.c_void_p(kinfo.kernel_params), ctypes.POINTER(ctypes.c_void_p))
    new_ptrs = ctypes.cast(ctypes.c_void_p(host_addr), ctypes.POINTER(ctypes.c_void_p))
    for i in range(n_orig):
        new_ptrs[i] = orig_ptrs[i]
    zero_bounds = bounds_cls((0, 0))
    bounds_addr = host_addr + bounds_offset
    ctypes.memmove(ctypes.c_void_p(bounds_addr), ctypes.byref(zero_bounds), ctypes.sizeof(bounds_cls))
    new_ptrs[0] = ctypes.c_void_p(bounds_addr)
    return _set_kernel_node_info(
        core,
        kinfo.node,
        kinfo.func,
        (1, 1, 1),
        kinfo.block,
        kinfo.shared_bytes,
        host_addr,
        ok_ret,
    )


def _rollback_nodes(core, saved: list[_KernelNodeInfo], ok_ret: int) -> None:
    for kinfo in reversed(saved):
        _set_kernel_node_info(
            core,
            kinfo.node,
            kinfo.func,
            kinfo.grid,
            kinfo.block,
            kinfo.shared_bytes,
            kinfo.kernel_params,
            ok_ret,
        )


def _chol_fast_smem_bytes(kinfo: _KernelNodeInfo, expected_msize: int) -> int | None:
    """Return shrunk LDS bytes (3,456 B) when all blocked-Cholesky fast-path preconditions hold statically."""
    if kinfo.meta is None or kinfo.block != (32, 1, 1):
        return None
    info = kinfo.meta.info
    fast_smem = info.get("fast_smem_bytes")
    fast_msize = info.get("fast_matrix_size")
    b_idx = info.get("b_idx")
    r_idx = info.get("r_idx")
    if (
        not isinstance(fast_smem, int)
        or fast_smem <= 0
        or fast_smem > kinfo.shared_bytes
        or not isinstance(fast_msize, int)
        or fast_msize != expected_msize
        or fast_msize <= 0
        or fast_msize > 96
        or (fast_msize & 15) != 0
        or b_idx is None
        or r_idx is None
    ):
        return None
    a_desc = _read_array_desc(kinfo.kernel_params, info["a_idx"])
    u_desc = _read_array_desc(kinfo.kernel_params, info["u_idx"])
    b_desc = _read_array_desc(kinfo.kernel_params, b_idx)
    r_desc = _read_array_desc(kinfo.kernel_params, r_idx)
    if a_desc is None or u_desc is None or b_desc is None or r_desc is None:
        return None
    if int(a_desc.strides[2]) != 4 or (int(a_desc.strides[1]) & 3) != 0:
        return None
    if int(u_desc.strides[2]) != 4 or (int(u_desc.strides[1]) & 3) != 0:
        return None
    if (int(b_desc.strides[1]) & 3) != 0 or (int(r_desc.strides[1]) & 3) != 0:
        return None
    return fast_smem


def _plan_pass1_cholesky_sideband(
    core,
    device_ordinal: int,
    parent_graph: int,
    cond_node: int,
    body_kernels: dict[int, _KernelNodeInfo],
    body_fwd: dict[int, list[int]],
    ok_ret: int,
    sidebands_by_a_sig: dict[tuple, array_t] | None = None,
) -> int:
    """Pass 1: wire graph-owned 64-bit per-world Cholesky sideband across parent and body."""
    if not parent_graph or not cond_node:
        return 0

    chol_loops = [k for k in body_kernels.values() if k.meta is not None and k.meta.role == "chol_loop" and k.meta.sibling_func]
    h_incs = [k for k in body_kernels.values() if k.meta is not None and k.meta.role == "h_incremental" and k.meta.sibling_func]
    if not chol_loops or not h_incs:
        return 0

    parent_nodes = _get_graph_nodes(core, parent_graph)
    parent_edges = _get_graph_edges(core, parent_graph)
    if parent_nodes is None or parent_edges is None:
        return 0
    parent_fwd, parent_rev = _build_adj(parent_edges)
    cond_anc = _ancestors(cond_node, parent_rev)
    if not cond_anc:
        return 0

    parent_chol_inits: list[_KernelNodeInfo] = []
    for node_ptr in parent_nodes:
        if node_ptr not in cond_anc:
            continue
        kinfo, _ = _inspect_kernel_node(core, node_ptr)
        if kinfo is not None and kinfo.meta is not None and kinfo.meta.role == "chol_initial" and kinfo.meta.sibling_func:
            parent_chol_inits.append(kinfo)
    if not parent_chol_inits:
        return 0

    patched_groups = 0
    used_nodes: set[int] = set()

    for c_loop in chol_loops:
        if c_loop.node in used_nodes or c_loop.meta is None:
            continue
        a_desc = _read_array_desc(c_loop.kernel_params, c_loop.meta.info["a_idx"])
        u_desc = _read_array_desc(c_loop.kernel_params, c_loop.meta.info["u_idx"])
        if a_desc is None or u_desc is None:
            continue
        nworld = int(a_desc.shape[0])
        msize = int(a_desc.shape[1])
        if nworld <= 0 or msize <= 0 or msize > 96 or (msize & 15) != 0 or int(a_desc.shape[2]) != msize:
            continue
        if int(u_desc.shape[0]) != nworld or int(u_desc.shape[1]) != msize or int(u_desc.shape[2]) != msize:
            continue
        if int(a_desc.data) == int(u_desc.data):
            continue
        a_bytes = nworld * int(a_desc.strides[0])
        u_bytes = nworld * int(u_desc.strides[0])
        if a_bytes <= 0 or u_bytes <= 0:
            continue
        a_prov = _has_local_provenance(device_ordinal, a_desc, a_bytes)
        u_prov = _has_local_provenance(device_ordinal, u_desc, u_bytes)
        if a_prov is None or u_prov is None:
            continue
        if _ranges_overlap(a_prov[0], a_bytes, u_prov[0], u_bytes):
            continue

        a_sig = _array_sig(a_desc, 3)
        u_sig = _array_sig(u_desc, 3)

        # Find matching h_incremental producers in body_graph that reach c_loop.
        matching_producers: list[_KernelNodeInfo] = []
        for h_inc in h_incs:
            if h_inc.node in used_nodes or h_inc.meta is None:
                continue
            h_desc = _read_array_desc(h_inc.kernel_params, h_inc.meta.info["h_idx"])
            if h_desc is None or _array_sig(h_desc, 3) != a_sig:
                continue
            if not _reachable(h_inc.node, c_loop.node, body_fwd):
                continue
            matching_producers.append(h_inc)
        if not matching_producers:
            continue

        # Find nearest matching chol_initial in parent_graph dominating cond_node.
        matching_inits: list[_KernelNodeInfo] = []
        for c_init in parent_chol_inits:
            if c_init.node in used_nodes or c_init.meta is None:
                continue
            ia_desc = _read_array_desc(c_init.kernel_params, c_init.meta.info["a_idx"])
            iu_desc = _read_array_desc(c_init.kernel_params, c_init.meta.info["u_idx"])
            if ia_desc is None or iu_desc is None:
                continue
            if _array_sig(ia_desc, 3) == a_sig and _array_sig(iu_desc, 3) == u_sig:
                matching_inits.append(c_init)
        if not matching_inits:
            continue

        # Prefer the latest chol_initial in parent_graph (one that has no other matching init downstream).
        c_init = matching_inits[-1]
        for cand in matching_inits:
            if not any(
                other.node != cand.node and _reachable(cand.node, other.node, parent_fwd) for other in matching_inits
            ):
                c_init = cand
                break

        # Allocate graph-owned zeroed device sideband: uint32[nworld, 4].
        sb_bytes = nworld * 4 * 4
        sb_dev = core.wp_hip_graph_alloc_sideband(ctypes.c_void_p(parent_graph), ctypes.c_size_t(sb_bytes))
        if not sb_dev:
            continue
        record_capture_provenance(device_ordinal, int(sb_dev), int(sb_dev), sb_bytes)
        sb_desc = array_t(
            data=int(sb_dev),
            grad=0,
            ndim=2,
            shape=(nworld, 4),
            strides=(16, 4),
            flags=0,
        )

        # Patch c_init, all matching producers, and c_loop with full rollback on any failure.
        targets = [c_init, *matching_producers, c_loop]
        patched: list[_KernelNodeInfo] = []
        ok = True
        for kinfo in targets:
            assert kinfo.meta is not None
            smem_override = (
                6144
                if (kinfo is c_init or kinfo is c_loop)
                and _chol_fast_smem_bytes(kinfo, msize) is not None
                else None
            )
            if not _patch_node_append_array(
                core,
                parent_graph,
                kinfo,
                kinfo.meta.sibling_func,
                sb_desc,
                ok_ret,
                shared_bytes=smem_override,
            ):
                ok = False
                break
            patched.append(kinfo)

        if not ok:
            _rollback_nodes(core, patched, ok_ret)
            continue

        for kinfo in targets:
            used_nodes.add(kinfo.node)
        if sidebands_by_a_sig is not None:
            sidebands_by_a_sig[a_sig] = sb_desc
        patched_groups += 1

    return patched_groups


def _resolve_guards(kinfo: _KernelNodeInfo) -> set[tuple] | None:
    assert kinfo.meta is not None
    guards = kinfo.meta.info.get("guards", ())
    resolved: set[tuple] = set()
    for kind, param_idx in guards:
        desc = _read_array_desc(kinfo.kernel_params, int(param_idx))
        if desc is None or not int(desc.data):
            return None
        resolved.add((str(kind), int(desc.data), int(desc.shape[0]), int(desc.strides[0])))
    return resolved


def _plan_pass2_zero_force_fusion(
    core,
    device_ordinal: int,
    owner_graph: int,
    body_graph: int,
    body_kernels: dict[int, _KernelNodeInfo],
    body_fwd: dict[int, list[int]],
    ok_ret: int,
) -> int:
    """Pass 2: fuse (zero_2d -> force_scatter_lds) into nop + store-only wave-LDS."""
    if not owner_graph:
        return 0

    fused = 0
    used_nodes: set[int] = set()

    for z_info in body_kernels.values():
        if z_info.node in used_nodes or z_info.meta is None or z_info.meta.role != "zero_2d":
            continue
        succs = body_fwd.get(z_info.node, ())
        if len(succs) != 1:
            continue
        f_node = succs[0]
        f_info = body_kernels.get(f_node)
        if (
            f_info is None
            or f_info.node in used_nodes
            or f_info.meta is None
            or f_info.meta.role != "force_scatter_lds"
            or not f_info.meta.sibling_func
        ):
            continue

        z_out = _read_array_desc(z_info.kernel_params, z_info.meta.info["out_idx"])
        f_out = _read_array_desc(f_info.kernel_params, f_info.meta.info["out_idx"])
        if z_out is None or f_out is None:
            continue
        if _array_sig(z_out, 2) != _array_sig(f_out, 2):
            continue

        nrows = int(z_out.shape[0])
        ncols = int(z_out.shape[1])
        if nrows <= 0 or ncols <= 0 or ncols > 128 or int(z_out.strides[1]) != 4 or int(z_out.strides[0]) <= 0:
            continue
        out_bytes = nrows * int(z_out.strides[0])
        if _has_local_provenance(device_ordinal, z_out, out_bytes) is None:
            continue

        z_bounds = _read_launch_bounds(z_info.kernel_params, 2)
        f_bounds = _read_launch_bounds(f_info.kernel_params, 2)
        if z_bounds is None or f_bounds is None:
            continue
        if int(z_bounds.coord_mult) != 1 or int(z_bounds.shape[0]) != nrows or int(z_bounds.shape[1]) != ncols:
            continue
        if int(f_bounds.coord_mult) != 1 or int(f_bounds.shape[0]) != nrows or int(f_bounds.shape[1]) < 32:
            continue
        expected_block = int(f_info.meta.info["block_dim"])
        if f_info.block != (expected_block, 1, 1):
            continue

        z_guards = _resolve_guards(z_info)
        f_guards = _resolve_guards(f_info)
        if z_guards is None or f_guards is None or z_guards != f_guards:
            continue

        # Patch F -> _wave_lds_row_store_only first, then bypass & destroy Z
        # (so F inherits Z's predecessors directly and can run concurrently with
        # sibling branches like h_incremental_sparse with BARRIER=0!).
        if not _set_kernel_node_info(
            core,
            f_info.node,
            f_info.meta.sibling_func,
            f_info.grid,
            f_info.block,
            f_info.shared_bytes,
            f_info.kernel_params,
            ok_ret,
        ):
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(body_graph), ctypes.c_void_p(z_info.node)):
            if not _patch_node_nop_2d(core, owner_graph, z_info, ok_ret):
                _rollback_nodes(core, [f_info], ok_ret)
                continue

        used_nodes.add(z_info.node)
        used_nodes.add(f_info.node)
        fused += 1

    # Also fuse contiguous zero-memset -> unguarded force_scatter_lds into store-only wave-LDS.
    for m_node, succs in body_fwd.items():
        if m_node in used_nodes or m_node in body_kernels or len(succs) != 1:
            continue
        f_node = succs[0]
        f_info = body_kernels.get(f_node)
        if (
            f_info is None
            or f_info.node in used_nodes
            or f_info.meta is None
            or f_info.meta.role != "force_scatter_lds"
            or not f_info.meta.sibling_func
            or f_info.meta.info.get("guards")
        ):
            continue
        if core.wp_hip_graph_node_get_type(ctypes.c_void_p(m_node)) != _NODE_TYPE_MEMSET:
            continue
        m_info = _get_hip_memset_node_info(m_node)
        if m_info is None:
            continue
        m_dst, m_bytes, m_val = m_info
        if m_val != 0:
            continue

        f_out = _read_array_desc(f_info.kernel_params, f_info.meta.info["out_idx"])
        if f_out is None:
            continue
        nrows = int(f_out.shape[0])
        ncols = int(f_out.shape[1])
        if (
            nrows <= 0
            or ncols <= 0
            or ncols > 128
            or int(f_out.strides[1]) != 4
            or int(f_out.strides[0]) != 4 * ncols
        ):
            continue
        out_bytes = nrows * int(f_out.strides[0])
        if m_dst != int(f_out.data) or m_bytes != out_bytes:
            continue
        if _has_local_provenance(device_ordinal, f_out, out_bytes) is None:
            continue

        f_bounds = _read_launch_bounds(f_info.kernel_params, 2)
        if f_bounds is None:
            continue
        if int(f_bounds.coord_mult) != 1 or int(f_bounds.shape[0]) != nrows or int(f_bounds.shape[1]) < 32:
            continue
        expected_block = int(f_info.meta.info["block_dim"])
        if f_info.block != (expected_block, 1, 1):
            continue
        if f_info.grid[0] * f_info.grid[1] * f_info.grid[2] * expected_block < nrows * 32:
            continue

        if not _set_kernel_node_info(
            core,
            f_info.node,
            f_info.meta.sibling_func,
            f_info.grid,
            f_info.block,
            f_info.shared_bytes,
            f_info.kernel_params,
            ok_ret,
        ):
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(body_graph), ctypes.c_void_p(m_node)):
            _rollback_nodes(core, [f_info], ok_ret)
            continue

        used_nodes.add(m_node)
        used_nodes.add(f_info.node)
        fused += 1

    return fused


def _array_span_proven(device_ordinal: int, kernel_params: int, param_idx: int) -> tuple[int, int] | None:
    desc = _read_array_desc(kernel_params, param_idx)
    if desc is None:
        return None
    if not int(desc.data):
        return (0, 0)
    max_off = 8  # conservative element size upper bound if ndim==0
    if desc.ndim > 0:
        min_stride = min(int(desc.strides[ax]) for ax in range(desc.ndim))
        if min_stride < 0:
            return None
        elem_sz = max(1, min_stride)
        max_off = elem_sz
        for ax in range(desc.ndim):
            sh = int(desc.shape[ax])
            st = int(desc.strides[ax])
            if sh <= 0 or st < 0:
                return None
            max_off += (sh - 1) * st
    prov = _has_local_provenance(device_ordinal, desc, max_off)
    if prov is None:
        return None
    return (int(desc.data), max_off)


def _plan_pass3_seed_gram_fusion(
    core,
    device_ordinal: int,
    parent_graph: int,
    p_kernels: dict[int, _KernelNodeInfo],
    p_fwd: dict[int, list[int]],
    p_rev: dict[int, list[int]],
    sidebands_by_a_sig: dict[tuple, array_t],
    ok_ret: int,
) -> int:
    """Pass 3: fuse (h_seed -> h_gram) into wave32 seed+Gram sibling with 15-bit h_nz_mask."""
    if not parent_graph:
        return 0

    fused = 0
    used_nodes: set[int] = set()
    sz_arr = ctypes.sizeof(array_t)
    sz_i32 = ctypes.sizeof(ctypes.c_int32)

    for seed_info in p_kernels.values():
        if seed_info.node in used_nodes or seed_info.meta is None or seed_info.meta.role != "h_seed":
            continue
        succs = p_fwd.get(seed_info.node, ())
        if len(succs) != 1:
            continue
        gram_node = succs[0]
        gram_info = p_kernels.get(gram_node)
        if (
            gram_info is None
            or gram_info.node in used_nodes
            or gram_info.meta is None
            or gram_info.meta.role != "h_gram"
            or not gram_info.meta.sibling_func
        ):
            continue
        if len(p_rev.get(gram_node, ())) != 1:
            continue

        s_meta = seed_info.meta.info
        g_meta = gram_info.meta.info
        if s_meta.get("active_value") != g_meta.get("active_value"):
            continue

        gram_bounds = _read_launch_bounds(gram_info.kernel_params, 3)
        seed_bounds = _read_launch_bounds(seed_info.kernel_params, 3)
        if gram_bounds is None or seed_bounds is None:
            continue
        nworld = int(gram_bounds.shape[0])
        if (
            int(gram_bounds.coord_mult) != 1
            or nworld <= 0
            or int(gram_bounds.shape[1]) != 1
            or int(gram_bounds.shape[2]) != 32
        ):
            continue

        slots_addr = _read_param_ptr(gram_info.kernel_params, 1 + int(g_meta["slots_idx"]))
        if not slots_addr or ctypes.c_int32.from_address(slots_addr).value != 1:
            continue

        s_nv_addr = _read_param_ptr(seed_info.kernel_params, 1 + int(s_meta["nv_idx"]))
        s_m_elemid = _read_array_desc(seed_info.kernel_params, int(s_meta["m_elemid_idx"]))
        s_nf = _read_array_desc(seed_info.kernel_params, int(s_meta["nf_idx"]))
        s_m = _read_array_desc(seed_info.kernel_params, int(s_meta["m_idx"]))
        s_d = _read_array_desc(seed_info.kernel_params, int(s_meta["d_idx"]))
        s_state = _read_array_desc(seed_info.kernel_params, int(s_meta["state_idx"]))
        s_fric_id = _read_array_desc(seed_info.kernel_params, int(s_meta["fric_id_idx"]))
        s_done = _read_array_desc(seed_info.kernel_params, int(s_meta["done_idx"]))
        s_h = _read_array_desc(seed_info.kernel_params, int(s_meta["h_idx"]))
        g_d = _read_array_desc(gram_info.kernel_params, int(g_meta["d_idx"]))
        g_state = _read_array_desc(gram_info.kernel_params, int(g_meta["state_idx"]))
        g_done = _read_array_desc(gram_info.kernel_params, int(g_meta["done_idx"]))
        g_h = _read_array_desc(gram_info.kernel_params, int(g_meta["h_idx"]))
        if (
            not s_nv_addr
            or s_m_elemid is None
            or s_nf is None
            or s_m is None
            or s_d is None
            or s_state is None
            or s_fric_id is None
            or s_done is None
            or s_h is None
            or g_d is None
            or g_state is None
            or g_done is None
            or g_h is None
        ):
            continue

        if (
            _array_sig(s_d, 2) != _array_sig(g_d, 2)
            or _array_sig(s_state, 2) != _array_sig(g_state, 2)
            or _array_sig(s_done, 1) != _array_sig(g_done, 1)
            or _array_sig(s_h, 3) != _array_sig(g_h, 3)
        ):
            continue

        nrows = int(s_h.shape[1])
        if int(s_h.shape[0]) != nworld or nrows <= 0 or int(s_h.shape[2]) != nrows:
            continue
        if (
            int(seed_bounds.coord_mult) != 1
            or int(seed_bounds.shape[0]) != nworld
            or int(seed_bounds.shape[1]) != nrows
            or int(seed_bounds.shape[2]) != 8
        ):
            continue

        h_span = _array_span_proven(device_ordinal, gram_info.kernel_params, int(g_meta["h_idx"]))
        if h_span is None or h_span[1] <= 0:
            continue

        seed_read_indices = (
            int(s_meta["m_elemid_idx"]),
            int(s_meta["nf_idx"]),
            int(s_meta["m_idx"]),
            int(s_meta["d_idx"]),
            int(s_meta["state_idx"]),
            int(s_meta["fric_id_idx"]),
            int(s_meta["done_idx"]),
        )
        gram_read_indices = tuple(int(i) for i in g_meta.get("read_array_indices", ()))
        disjoint = True
        for idx in seed_read_indices:
            sp = _array_span_proven(device_ordinal, seed_info.kernel_params, idx)
            if sp is None or (sp[1] > 0 and _ranges_overlap(h_span[0], h_span[1], sp[0], sp[1])):
                disjoint = False
                break
        if not disjoint:
            continue
        for idx in gram_read_indices:
            sp = _array_span_proven(device_ordinal, gram_info.kernel_params, idx)
            if sp is None or (sp[1] > 0 and _ranges_overlap(h_span[0], h_span[1], sp[0], sp[1])):
                disjoint = False
                break
        if not disjoint:
            continue

        nv_val = ctypes.c_int32(ctypes.c_int32.from_address(s_nv_addr).value)
        sb_desc = sidebands_by_a_sig.get(_array_sig(s_h, 3))
        if sb_desc is None:
            sb_desc = array_t(data=0, grad=0, ndim=2, shape=(0, 0), strides=(0, 0), flags=0)

        extra_items = [
            (nv_val, sz_i32),
            (s_m_elemid, sz_arr),
            (s_nf, sz_arr),
            (s_m, sz_arr),
            (s_fric_id, sz_arr),
            (sb_desc, sz_arr),
        ]
        f_block = (128, 1, 1) if nworld >= 4 else (32, 1, 1)
        f_grid = ((nworld + 3) // 4, 1, 1) if nworld >= 4 else (nworld, 1, 1)
        # Cap occupancy at 4 WGs/CU (16 worlds/CU) when per-world Hessian >= 16 KB so H stays L2-resident.
        gram_smem = 16384 if (f_block == (128, 1, 1) and int(s_h.shape[1]) >= 64) else None
        if not _patch_node_append_params(
            core,
            parent_graph,
            gram_info,
            gram_info.meta.sibling_func,
            f_grid,
            f_block,
            extra_items,
            ok_ret,
            shared_bytes=gram_smem,
        ):
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(
            ctypes.c_void_p(parent_graph), ctypes.c_void_p(seed_info.node)
        ):
            _rollback_nodes(core, [gram_info], ok_ret)
            continue

        used_nodes.add(seed_info.node)
        used_nodes.add(gram_info.node)
        fused += 1

    return fused


def _plan_pass5_force_grad_fusion(
    core,
    device_ordinal: int,
    owner_graph: int,
    target_graph: int,
    ok_ret: int,
) -> int:
    """Pass 5: fuse (force_scatter_lds[store_only] -> zero_grad_dot -> grad_2d) into wave32 LDS grad sibling."""
    if not owner_graph or not target_graph:
        return 0

    nodes = _get_graph_nodes(core, target_graph)
    edges = _get_graph_edges(core, target_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    fused = 0
    used_nodes: set[int] = set()
    sz_arr = ctypes.sizeof(array_t)
    sz_i32 = ctypes.sizeof(ctypes.c_int32)

    for f_info in kernels.values():
        if f_info.node in used_nodes or f_info.meta is None or f_info.meta.role != "force_scatter_lds":
            continue
        # Only fuse when F has already been switched to store-only by Pass 2.
        if not f_info.meta.sibling_func or f_info.func != f_info.meta.sibling_func:
            continue
        f_meta = f_info.meta.info
        grad_fused_func = int(f_meta.get("grad_fused_func", 0))
        if not grad_fused_func:
            continue

        # Direct exclusive chain F -> Z -> G.
        f_succs = fwd.get(f_info.node, ())
        if len(f_succs) != 1:
            continue
        z_node = f_succs[0]
        z_info = kernels.get(z_node)
        if (
            z_info is None
            or z_node in used_nodes
            or z_info.meta is None
            or z_info.meta.role != "zero_grad_dot"
            or len(rev.get(z_node, ())) != 1
        ):
            continue
        z_succs = fwd.get(z_node, ())
        if len(z_succs) != 1:
            continue
        g_node = z_succs[0]
        g_info = kernels.get(g_node)
        if (
            g_info is None
            or g_node in used_nodes
            or g_info.meta is None
            or g_info.meta.role != "grad_2d"
            or len(rev.get(g_node, ())) != 1
        ):
            continue

        z_meta = z_info.meta.info
        g_meta = g_info.meta.info
        stable_fast = bool(z_meta["stable_fast"])
        if bool(g_meta["stable_fast"]) != stable_fast:
            continue

        f_done_idx = int(f_meta.get("done_idx", -1))
        f_eq0_idx = int(f_meta.get("eq0_idx", -1))
        if f_done_idx < 0:
            continue
        if stable_fast and (
            f_eq0_idx < 0
            or int(z_meta["changed_idx"]) < 0
            or int(g_meta["changed_idx"]) < 0
            or int(z_meta["alpha_idx"]) < 0
        ):
            continue

        f_out = _read_array_desc(f_info.kernel_params, int(f_meta["out_idx"]))
        f_done = _read_array_desc(f_info.kernel_params, f_done_idx)
        z_done = _read_array_desc(z_info.kernel_params, int(z_meta["done_idx"]))
        z_grad_dot_idx = int(z_meta["grad_dot_idx"])
        z_ndec_idx = int(z_meta["ndec_idx"])
        z_grad_dot = _read_array_desc(z_info.kernel_params, z_grad_dot_idx)
        z_ndec = _read_array_desc(z_info.kernel_params, z_ndec_idx)
        z_scale = _read_array_desc(z_info.kernel_params, int(z_meta["scale_idx"]))
        z_unchanged = _read_array_desc(z_info.kernel_params, int(z_meta["unchanged_idx"]))
        g_ma = _read_array_desc(g_info.kernel_params, int(g_meta["ma_idx"]))
        g_smooth = _read_array_desc(g_info.kernel_params, int(g_meta["smooth_idx"]))
        g_qfrc = _read_array_desc(g_info.kernel_params, int(g_meta["qfrc_idx"]))
        g_done = _read_array_desc(g_info.kernel_params, int(g_meta["done_idx"]))
        g_grad = _read_array_desc(g_info.kernel_params, int(g_meta["grad_idx"]))
        g_grad_dot = _read_array_desc(g_info.kernel_params, int(g_meta["grad_dot_idx"]))
        if (
            f_out is None
            or f_done is None
            or z_done is None
            or z_grad_dot is None
            or z_ndec is None
            or z_scale is None
            or z_unchanged is None
            or g_ma is None
            or g_smooth is None
            or g_qfrc is None
            or g_done is None
            or g_grad is None
            or g_grad_dot is None
        ):
            continue

        if _array_sig(f_done, 1) != _array_sig(z_done, 1) or _array_sig(f_done, 1) != _array_sig(g_done, 1):
            continue
        if _array_sig(f_out, 2) != _array_sig(g_qfrc, 2):
            continue
        if _array_sig(z_grad_dot, 1) != _array_sig(g_grad_dot, 1):
            if _array_sig(z_ndec, 1) == _array_sig(g_grad_dot, 1):
                z_grad_dot_idx, z_ndec_idx = z_ndec_idx, z_grad_dot_idx
                z_grad_dot, z_ndec = z_ndec, z_grad_dot
            else:
                continue

        if stable_fast:
            f_changed = _read_array_desc(f_info.kernel_params, f_eq0_idx)
            z_changed = _read_array_desc(z_info.kernel_params, int(z_meta["changed_idx"]))
            g_changed = _read_array_desc(g_info.kernel_params, int(g_meta["changed_idx"]))
            z_alpha = _read_array_desc(z_info.kernel_params, int(z_meta["alpha_idx"]))
            if f_changed is None or z_changed is None or g_changed is None or z_alpha is None:
                continue
            if (
                _array_sig(f_changed, 1) != _array_sig(z_changed, 1)
                or _array_sig(f_changed, 1) != _array_sig(g_changed, 1)
            ):
                continue
        else:
            z_alpha = array_t(data=0, grad=0, ndim=1, shape=(0,), strides=(0,), flags=0)

        nworld = int(f_out.shape[0])
        nv = int(f_out.shape[1])
        if nworld <= 0 or nv <= 0 or nv > 128 or int(f_out.strides[1]) != 4 or int(f_out.strides[0]) <= 0:
            continue
        if (
            int(g_ma.shape[0]) < nworld
            or int(g_ma.shape[1]) < nv
            or int(g_smooth.shape[0]) < nworld
            or int(g_smooth.shape[1]) < nv
            or int(g_grad.shape[0]) < nworld
            or int(g_grad.shape[1]) < nv
            or int(z_grad_dot.shape[0]) < nworld
            or int(z_ndec.shape[0]) < nworld
            or int(z_scale.shape[0]) < nworld
            or int(z_unchanged.shape[0]) < nworld
            or int(f_done.shape[0]) < nworld
        ):
            continue
        if stable_fast and int(z_alpha.shape[0]) < nworld:
            continue

        f_bounds = _read_launch_bounds(f_info.kernel_params, 2)
        z_bounds = _read_launch_bounds(z_info.kernel_params, 1)
        g_bounds = _read_launch_bounds(g_info.kernel_params, 2)
        if f_bounds is None or z_bounds is None or g_bounds is None:
            continue
        if int(f_bounds.coord_mult) != 1 or int(f_bounds.shape[0]) != nworld or int(f_bounds.shape[1]) != 32:
            continue
        if int(z_bounds.coord_mult) != 1 or int(z_bounds.shape[0]) != nworld:
            continue
        if int(g_bounds.coord_mult) != 1 or int(g_bounds.shape[0]) != nworld or int(g_bounds.shape[1]) != nv:
            continue
        expected_block = int(f_meta["block_dim"])
        if f_info.block != (expected_block, 1, 1):
            continue

        # Local provenance and disjointness verification for all written outputs and read inputs.
        write_spans = [
            _array_span_proven(device_ordinal, f_info.kernel_params, int(f_meta["out_idx"])),
            _array_span_proven(device_ordinal, g_info.kernel_params, int(g_meta["grad_idx"])),
            _array_span_proven(device_ordinal, z_info.kernel_params, z_grad_dot_idx),
            _array_span_proven(device_ordinal, z_info.kernel_params, z_ndec_idx),
            _array_span_proven(device_ordinal, z_info.kernel_params, int(z_meta["scale_idx"])),
            _array_span_proven(device_ordinal, z_info.kernel_params, int(z_meta["unchanged_idx"])),
        ]
        if any(sp is None or sp[1] <= 0 for sp in write_spans):
            continue

        read_spans = [
            _array_span_proven(device_ordinal, g_info.kernel_params, int(g_meta["ma_idx"])),
            _array_span_proven(device_ordinal, g_info.kernel_params, int(g_meta["smooth_idx"])),
            _array_span_proven(device_ordinal, f_info.kernel_params, f_done_idx),
        ]
        if stable_fast:
            read_spans.append(_array_span_proven(device_ordinal, z_info.kernel_params, int(z_meta["alpha_idx"])))
        if f_eq0_idx >= 0:
            read_spans.append(_array_span_proven(device_ordinal, f_info.kernel_params, f_eq0_idx))
        f_rw = _RW_REGISTRY.get(f_info.func)
        if f_rw is None:
            continue
        for idx in f_rw[0]:
            if idx != int(f_meta["out_idx"]):
                read_spans.append(_array_span_proven(device_ordinal, f_info.kernel_params, idx))
        if any(sp is None for sp in read_spans):
            continue

        disjoint = True
        for i in range(len(write_spans)):
            s1, n1 = write_spans[i]
            for j in range(i + 1, len(write_spans)):
                s2, n2 = write_spans[j]
                if _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
            for s2, n2 in read_spans:
                if n2 > 0 and _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
        if not disjoint:
            continue

        sf_val = ctypes.c_int32(1 if stable_fast else 0)
        extra_items = [
            (sf_val, sz_i32),
            (g_smooth, sz_arr),
            (g_ma, sz_arr),
            (z_alpha, sz_arr),
            (g_grad, sz_arr),
            (z_grad_dot, sz_arr),
            (z_ndec, sz_arr),
            (z_scale, sz_arr),
            (z_unchanged, sz_arr),
        ]
        if not _patch_node_append_params(
            core,
            owner_graph,
            f_info,
            grad_fused_func,
            f_info.grid,
            f_info.block,
            extra_items,
            ok_ret,
        ):
            continue

        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(target_graph), ctypes.c_void_p(z_info.node)):
            _rollback_nodes(core, [f_info], ok_ret)
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(target_graph), ctypes.c_void_p(g_info.node)):
            _patch_node_nop_2d(core, owner_graph, g_info, ok_ret)

        used_nodes.add(f_info.node)
        used_nodes.add(z_info.node)
        used_nodes.add(g_info.node)
        fused += 1

    return fused


def _plan_pass6_chol_done_fusion(
    core,
    device_ordinal: int,
    owner_graph: int,
    target_graph: int,
    ok_ret: int,
) -> int:
    """Pass 6: fuse (chol_loop[sideband] -> solve_done) into one kernel in body_graph."""
    if not owner_graph or not target_graph:
        return 0

    nodes = _get_graph_nodes(core, target_graph)
    edges = _get_graph_edges(core, target_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    fused = 0
    used_nodes: set[int] = set()
    sz_arr = ctypes.sizeof(array_t)
    sz_i32 = ctypes.sizeof(ctypes.c_int32)

    for c_info in kernels.values():
        if c_info.node in used_nodes or c_info.meta is None or c_info.meta.role != "chol_loop":
            continue
        # Only fuse when Pass 1 has already patched c_loop to its sideband sibling.
        if not c_info.meta.sibling_func or c_info.func != c_info.meta.sibling_func:
            continue
        done_fused_func = int(c_info.meta.info.get("done_fused_func", 0))
        if not done_fused_func:
            continue

        # Direct exclusive edge c_loop -> solve_done.
        c_succs = fwd.get(c_info.node, ())
        if len(c_succs) != 1:
            continue
        sd_node = c_succs[0]
        sd_info = kernels.get(sd_node)
        if (
            sd_info is None
            or sd_node in used_nodes
            or sd_info.meta is None
            or sd_info.meta.role != "solve_done"
            or len(rev.get(sd_node, ())) != 1
        ):
            continue

        c_bounds = _read_launch_bounds(c_info.kernel_params, 1)
        sd_bounds = _read_launch_bounds(sd_info.kernel_params, 1)
        if c_bounds is None or sd_bounds is None:
            continue
        nworld = int(c_bounds.shape[0])
        if (
            nworld <= 0
            or int(c_bounds.coord_mult) != 32
            or c_info.block != (32, 1, 1)
            or int(sd_bounds.coord_mult) != 1
            or int(sd_bounds.shape[0]) != nworld
        ):
            continue

        sd_meta = sd_info.meta.info
        tol_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["tol_idx"]))
        iters_addr = _read_param_ptr(sd_info.kernel_params, 1 + int(sd_meta["iters_idx"]))
        scale_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["scale_idx"]))
        grad_dot_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["grad_dot_idx"]))
        ndec_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["ndec_idx"]))
        imp_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["imp_idx"]))
        alpha_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["alpha_idx"]))
        done_in_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["done_in_idx"]))
        niter_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["niter_idx"]))
        overflow_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["overflow_idx"]))
        nsolving_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["nsolving_idx"]))
        done_out_desc = _read_array_desc(sd_info.kernel_params, int(sd_meta["done_out_idx"]))
        if (
            tol_desc is None
            or not iters_addr
            or scale_desc is None
            or grad_dot_desc is None
            or ndec_desc is None
            or imp_desc is None
            or alpha_desc is None
            or done_in_desc is None
            or niter_desc is None
            or overflow_desc is None
            or nsolving_desc is None
            or done_out_desc is None
        ):
            continue

        if int(tol_desc.shape[0]) < 1 or int(nsolving_desc.shape[0]) < 1:
            continue
        if any(
            int(d.shape[0]) < nworld
            for d in (
                scale_desc,
                grad_dot_desc,
                ndec_desc,
                imp_desc,
                alpha_desc,
                done_in_desc,
                niter_desc,
                overflow_desc,
                done_out_desc,
            )
        ):
            continue

        # Local provenance verification for all written outputs of solve_done.
        niter_sp = _array_span_proven(device_ordinal, sd_info.kernel_params, int(sd_meta["niter_idx"]))
        overflow_sp = _array_span_proven(device_ordinal, sd_info.kernel_params, int(sd_meta["overflow_idx"]))
        nsolving_sp = _array_span_proven(device_ordinal, sd_info.kernel_params, int(sd_meta["nsolving_idx"]))
        done_out_sp = _array_span_proven(device_ordinal, sd_info.kernel_params, int(sd_meta["done_out_idx"]))
        if any(sp is None or sp[1] <= 0 for sp in (niter_sp, overflow_sp, nsolving_sp, done_out_sp)):
            continue
        assert niter_sp is not None and overflow_sp is not None and nsolving_sp is not None and done_out_sp is not None
        if any(
            _ranges_overlap(nsolving_sp[0], nsolving_sp[1], other[0], other[1])
            for other in (niter_sp, overflow_sp, done_out_sp)
        ):
            continue

        # Verify contiguous 1D strides so raw pointers can be passed without array_t SGPR pressure.
        if (
            any(int(d.strides[0]) != 4 for d in (tol_desc, scale_desc, grad_dot_desc, ndec_desc, imp_desc, alpha_desc, niter_desc, overflow_desc, nsolving_desc))
            or int(done_in_desc.strides[0]) != 1
            or int(done_out_desc.strides[0]) != 1
        ):
            continue

        sz_ptr = ctypes.sizeof(ctypes.c_uint64)
        tol_n_val = ctypes.c_int32(int(tol_desc.shape[0]))
        iters_val = ctypes.c_int32(ctypes.c_int32.from_address(iters_addr).value)
        overflow_bit_val = ctypes.c_int32(int(sd_meta["overflow_bit"]))
        extra_items = [
            (ctypes.c_uint64(int(tol_desc.data)), sz_ptr),
            (tol_n_val, sz_i32),
            (iters_val, sz_i32),
            (ctypes.c_uint64(int(scale_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(grad_dot_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(ndec_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(imp_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(alpha_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(done_in_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(niter_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(overflow_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(nsolving_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(done_out_desc.data)), sz_ptr),
            (overflow_bit_val, sz_i32),
        ]
        if not _patch_node_append_params(
            core,
            owner_graph,
            c_info,
            done_fused_func,
            c_info.grid,
            c_info.block,
            extra_items,
            ok_ret,
        ):
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(target_graph), ctypes.c_void_p(sd_info.node)):
            _rollback_nodes(core, [c_info], ok_ret)
            continue

        used_nodes.add(c_info.node)
        used_nodes.add(sd_info.node)
        fused += 1

    return fused


def _plan_pass7_linesearch_efc_fusion(
    core,
    device_ordinal: int,
    owner_graph: int,
    target_graph: int,
    ok_ret: int,
) -> int:
    """Pass 7: fuse (linesearch_iter -> zero_change_counters -> update_efc_pyramidal) into one kernel."""
    if not owner_graph or not target_graph:
        return 0

    nodes = _get_graph_nodes(core, target_graph)
    edges = _get_graph_edges(core, target_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    fused = 0
    used_nodes: set[int] = set()
    sz_ptr = ctypes.sizeof(ctypes.c_uint64)
    sz_i32 = ctypes.sizeof(ctypes.c_int32)

    for l_info in kernels.values():
        if (
            l_info.node in used_nodes
            or l_info.meta is None
            or l_info.meta.role != "linesearch_iter"
            or not l_info.meta.sibling_func
        ):
            continue

        # Direct exclusive chain L -> Z -> U.
        l_succs = fwd.get(l_info.node, ())
        if len(l_succs) != 1:
            continue
        z_node = l_succs[0]
        z_info = kernels.get(z_node)
        if (
            z_info is None
            or z_node in used_nodes
            or z_info.meta is None
            or z_info.meta.role != "zero_change_counters"
            or len(rev.get(z_node, ())) != 1
        ):
            continue
        z_succs = fwd.get(z_node, ())
        if len(z_succs) != 1:
            continue
        u_node = z_succs[0]
        u_info = kernels.get(u_node)
        if (
            u_info is None
            or u_node in used_nodes
            or u_info.meta is None
            or u_info.meta.role != "update_efc_pyramidal"
            or len(rev.get(u_node, ())) != 1
        ):
            continue

        l_meta = l_info.meta.info
        z_meta = z_info.meta.info
        u_meta = u_info.meta.info

        # Launch bounds and block geometry checks.
        l_bounds = _read_launch_bounds(l_info.kernel_params, 2)
        z_bounds = _read_launch_bounds(z_info.kernel_params, 1)
        u_bounds = _read_launch_bounds(u_info.kernel_params, 2)
        if l_bounds is None or z_bounds is None or u_bounds is None:
            continue
        nworld = int(l_bounds.shape[0])
        if (
            nworld <= 0
            or int(l_bounds.coord_mult) != 1
            or int(l_bounds.shape[1]) != 32
            or l_info.block not in ((32, 1, 1), (128, 1, 1))
            or int(z_bounds.coord_mult) != 1
            or int(z_bounds.shape[0]) != nworld
            or int(u_bounds.coord_mult) != 1
            or int(u_bounds.shape[0]) != nworld
        ):
            continue

        u_stride_addr = _read_param_ptr(u_info.kernel_params, 1 + int(u_meta["efc_stride_idx"]))
        l_njmax_addr = _read_param_ptr(l_info.kernel_params, 1 + int(l_meta["njmax_idx"]))
        u_njmax_addr = _read_param_ptr(u_info.kernel_params, 1 + int(u_meta["njmax_idx"]))
        if not u_stride_addr or not l_njmax_addr or not u_njmax_addr:
            continue
        u_efc_stride = int(ctypes.c_int32.from_address(u_stride_addr).value)
        l_njmax = int(ctypes.c_int32.from_address(l_njmax_addr).value)
        u_njmax = int(ctypes.c_int32.from_address(u_njmax_addr).value)
        if u_efc_stride <= 0 or int(u_bounds.shape[1]) != u_efc_stride or l_njmax < 0 or l_njmax != u_njmax:
            continue

        # Read and verify all shared array descriptors.
        l_ne = _read_array_desc(l_info.kernel_params, int(l_meta["ne_idx"]))
        l_nf = _read_array_desc(l_info.kernel_params, int(l_meta["nf_idx"]))
        l_nefc = _read_array_desc(l_info.kernel_params, int(l_meta["nefc_idx"]))
        l_d = _read_array_desc(l_info.kernel_params, int(l_meta["d_idx"]))
        l_floss = _read_array_desc(l_info.kernel_params, int(l_meta["floss_idx"]))
        l_jaref = _read_array_desc(l_info.kernel_params, int(l_meta["jaref_idx"]))
        l_ls_exh = _read_array_desc(l_info.kernel_params, int(l_meta["ls_exh_idx"]))
        l_done = _read_array_desc(l_info.kernel_params, int(l_meta["done_idx"]))

        z_arr0 = _read_array_desc(z_info.kernel_params, int(z_meta["arr0_idx"]))
        z_arr1 = _read_array_desc(z_info.kernel_params, int(z_meta["arr1_idx"]))

        u_ne = _read_array_desc(u_info.kernel_params, int(u_meta["ne_idx"]))
        u_nf = _read_array_desc(u_info.kernel_params, int(u_meta["nf_idx"]))
        u_nefc = _read_array_desc(u_info.kernel_params, int(u_meta["nefc_idx"]))
        u_d = _read_array_desc(u_info.kernel_params, int(u_meta["d_idx"]))
        u_floss = _read_array_desc(u_info.kernel_params, int(u_meta["floss_idx"]))
        u_jaref = _read_array_desc(u_info.kernel_params, int(u_meta["jaref_idx"]))
        u_ls_exh = _read_array_desc(u_info.kernel_params, int(u_meta["ls_exh_idx"]))
        u_done = _read_array_desc(u_info.kernel_params, int(u_meta["done_idx"]))
        u_force = _read_array_desc(u_info.kernel_params, int(u_meta["force_idx"]))
        u_state = _read_array_desc(u_info.kernel_params, int(u_meta["state_idx"]))
        u_qids = _read_array_desc(u_info.kernel_params, int(u_meta["qids_idx"]))
        u_qcnt = _read_array_desc(u_info.kernel_params, int(u_meta["qcnt_idx"]))
        u_scnt = _read_array_desc(u_info.kernel_params, int(u_meta["scnt_idx"]))

        if any(
            d is None
            for d in (
                l_ne,
                l_nf,
                l_nefc,
                l_d,
                l_floss,
                l_jaref,
                l_ls_exh,
                l_done,
                z_arr0,
                z_arr1,
                u_ne,
                u_nf,
                u_nefc,
                u_d,
                u_floss,
                u_jaref,
                u_ls_exh,
                u_done,
                u_force,
                u_state,
                u_qids,
                u_qcnt,
                u_scnt,
            )
        ):
            continue

        if (
            _array_sig(l_ne, 1) != _array_sig(u_ne, 1)
            or _array_sig(l_nf, 1) != _array_sig(u_nf, 1)
            or _array_sig(l_nefc, 1) != _array_sig(u_nefc, 1)
            or _array_sig(l_d, 2) != _array_sig(u_d, 2)
            or _array_sig(l_floss, 2) != _array_sig(u_floss, 2)
            or _array_sig(l_jaref, 2) != _array_sig(u_jaref, 2)
            or _array_sig(l_ls_exh, 1) != _array_sig(u_ls_exh, 1)
            or _array_sig(l_done, 1) != _array_sig(u_done, 1)
        ):
            continue

        if {_array_sig(z_arr0, 1), _array_sig(z_arr1, 1)} != {_array_sig(u_qcnt, 1), _array_sig(u_scnt, 1)}:
            continue

        # Verify contiguous strides and shapes of appended raw-pointer output arrays.
        if any(
            int(d.shape[0]) < nworld
            or int(d.shape[1]) < l_njmax
            or int(d.strides[1]) != 4
            or int(d.strides[0]) <= 0
            or (int(d.strides[0]) & 3) != 0
            for d in (u_force, u_state, u_qids)
        ):
            continue
        if any(int(d.shape[0]) < nworld or int(d.strides[0]) != 4 for d in (u_qcnt, u_scnt)):
            continue

        # Local provenance and disjointness verification for all written outputs and read inputs.
        write_spans = [
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["force_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["state_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["qids_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["qcnt_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["scnt_idx"])),
        ]
        if any(sp is None or sp[1] <= 0 for sp in write_spans):
            continue

        read_spans = [
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["ne_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["nf_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["nefc_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["d_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["floss_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["jaref_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["ls_exh_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["done_idx"])),
        ]
        l_rw = _RW_REGISTRY.get(l_info.func)
        if l_rw is not None:
            for idx in l_rw[0]:
                read_spans.append(_array_span_proven(device_ordinal, l_info.kernel_params, idx))
        if any(sp is None for sp in read_spans):
            continue

        disjoint = True
        for i in range(len(write_spans)):
            s1, n1 = write_spans[i]
            for j in range(i + 1, len(write_spans)):
                s2, n2 = write_spans[j]
                if _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
            for s2, n2 in read_spans:
                if n2 > 0 and _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
        if not disjoint:
            continue

        extra_items = [
            (ctypes.c_uint64(int(u_force.data)), sz_ptr),
            (ctypes.c_int32(int(u_force.strides[0]) // 4), sz_i32),
            (ctypes.c_uint64(int(u_state.data)), sz_ptr),
            (ctypes.c_int32(int(u_state.strides[0]) // 4), sz_i32),
            (ctypes.c_uint64(int(u_qids.data)), sz_ptr),
            (ctypes.c_int32(int(u_qids.strides[0]) // 4), sz_i32),
            (ctypes.c_uint64(int(u_qcnt.data)), sz_ptr),
            (ctypes.c_uint64(int(u_scnt.data)), sz_ptr),
            (ctypes.c_int32(int(u_meta["STATE_SATISFIED"])), sz_i32),
            (ctypes.c_int32(int(u_meta["STATE_QUADRATIC"])), sz_i32),
            (ctypes.c_int32(int(u_meta["STATE_LINEARNEG"])), sz_i32),
            (ctypes.c_int32(int(u_meta["STATE_LINEARPOS"])), sz_i32),
        ]
        new_grid = l_info.grid
        new_block = l_info.block
        if (
            l_meta.get("wave_block_dim") == 128
            and l_info.block in ((32, 1, 1), (128, 1, 1))
            and l_info.grid[1] == 1
            and l_info.grid[2] == 1
            and int(l_bounds.size) == nworld * 32
        ):
            new_grid = ((nworld + 3) // 4, 1, 1)
            new_block = (128, 1, 1)
        elif l_info.block != (32, 1, 1):
            continue
        if not _patch_node_append_params(
            core,
            owner_graph,
            l_info,
            l_info.meta.sibling_func,
            new_grid,
            new_block,
            extra_items,
            ok_ret,
        ):
            continue

        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(target_graph), ctypes.c_void_p(z_info.node)):
            _rollback_nodes(core, [l_info], ok_ret)
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(target_graph), ctypes.c_void_p(u_info.node)):
            _patch_node_nop_2d(core, owner_graph, u_info, ok_ret)

        used_nodes.add(l_info.node)
        used_nodes.add(z_info.node)
        used_nodes.add(u_info.node)
        fused += 1

    return fused


def _plan_pass8_rne_fusion(
    core,
    device_ordinal: int,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 8: fuse (rne_cfrc -> rne_cfrc_subtree -> rne_cfrc_world) into 1 block-per-world LDS kernel."""
    if not parent_graph:
        return 0

    nodes = _get_graph_nodes(core, parent_graph)
    edges = _get_graph_edges(core, parent_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    fused = 0
    used_nodes: set[int] = set()
    sz_arr = ctypes.sizeof(array_t)

    for c_info in kernels.values():
        if (
            c_info.node in used_nodes
            or c_info.meta is None
            or c_info.meta.role != "rne_cfrc"
            or not c_info.meta.sibling_func
        ):
            continue

        # Direct exclusive chain: cfrc -> cfrc_subtree -> cfrc_world.
        c_succs = fwd.get(c_info.node, ())
        if len(c_succs) != 1:
            continue
        s_node = c_succs[0]
        s_info = kernels.get(s_node)
        if (
            s_info is None
            or s_node in used_nodes
            or s_info.meta is None
            or s_info.meta.role != "rne_cfrc_subtree"
            or len(rev.get(s_node, ())) != 1
        ):
            continue
        s_succs = fwd.get(s_node, ())
        if len(s_succs) != 1:
            continue
        w_node = s_succs[0]
        w_info = kernels.get(w_node)
        if (
            w_info is None
            or w_node in used_nodes
            or w_info.meta is None
            or w_info.meta.role != "rne_cfrc_world"
            or len(rev.get(w_node, ())) != 1
        ):
            continue

        c_meta = c_info.meta.info
        s_meta = s_info.meta.info
        w_meta = w_info.meta.info

        c_bounds = _read_launch_bounds(c_info.kernel_params, 2)
        s_bounds = _read_launch_bounds(s_info.kernel_params, 2)
        w_bounds = _read_launch_bounds(w_info.kernel_params, 1)
        if c_bounds is None or s_bounds is None or w_bounds is None:
            continue
        nworld = int(c_bounds.shape[0])
        nbody = int(c_bounds.shape[1])
        if (
            nworld <= 0
            or nbody <= 0
            or nbody > 64
            or int(c_bounds.coord_mult) != 1
            or int(s_bounds.coord_mult) != 1
            or int(w_bounds.coord_mult) != 1
            or int(s_bounds.shape[0]) != nworld
            or int(s_bounds.shape[1]) != nbody
            or int(w_bounds.shape[0]) != nworld
        ):
            continue

        w_nbody_addr = _read_param_ptr(w_info.kernel_params, 1 + int(w_meta["nbody_idx"]))
        if not w_nbody_addr:
            continue
        if int(ctypes.c_int32.from_address(w_nbody_addr).value) != nbody:
            continue

        c_out = _read_array_desc(c_info.kernel_params, int(c_meta["out_idx"]))
        s_sub = _read_array_desc(s_info.kernel_params, int(s_meta["subtreenum_idx"]))
        s_in = _read_array_desc(s_info.kernel_params, int(s_meta["in_idx"]))
        s_out = _read_array_desc(s_info.kernel_params, int(s_meta["out_idx"]))
        w_sub = _read_array_desc(w_info.kernel_params, int(w_meta["subtreenum_idx"]))
        w_in = _read_array_desc(w_info.kernel_params, int(w_meta["in_idx"]))
        w_out = _read_array_desc(w_info.kernel_params, int(w_meta["out_idx"]))
        if any(d is None for d in (c_out, s_sub, s_in, s_out, w_sub, w_in, w_out)):
            continue

        if _array_sig(c_out, 2) != _array_sig(s_in, 2):
            continue
        if _array_sig(s_sub, 1) != _array_sig(w_sub, 1):
            continue
        if _array_sig(s_out, 2) != _array_sig(w_in, 2) or _array_sig(s_out, 2) != _array_sig(w_out, 2):
            continue
        if int(s_sub.shape[0]) < nbody or int(s_out.shape[0]) < nworld or int(s_out.shape[1]) < nbody:
            continue

        c_out_sp = _desc_byte_span(c_out, 2, 24)
        s_out_sp = _desc_byte_span(s_out, 2, 24)
        s_sub_sp = _desc_byte_span(s_sub, 1, 4)
        if c_out_sp is None or s_out_sp is None or s_sub_sp is None:
            continue
        if c_out_sp[1] <= 0 or s_out_sp[1] <= 0 or s_sub_sp[1] <= 0:
            continue
        if (
            _has_local_provenance(device_ordinal, c_out, c_out_sp[1]) is None
            or _has_local_provenance(device_ordinal, s_out, s_out_sp[1]) is None
            or _has_local_provenance(device_ordinal, s_sub, s_sub_sp[1]) is None
        ):
            continue

        # Aliasing checks: c_out (elided temporary) and s_out must be disjoint from each other, s_sub, and cfrc inputs.
        if _ranges_overlap(c_out_sp[0], c_out_sp[1], s_out_sp[0], s_out_sp[1]):
            continue
        if _ranges_overlap(c_out_sp[0], c_out_sp[1], s_sub_sp[0], s_sub_sp[1]):
            continue
        if _ranges_overlap(s_out_sp[0], s_out_sp[1], s_sub_sp[0], s_sub_sp[1]):
            continue

        alias_bad = False
        for in_idx in c_meta["in_indices"]:
            in_desc = _read_array_desc(c_info.kernel_params, int(in_idx))
            if in_desc is None:
                alias_bad = True
                break
            in_sp = _desc_byte_span(in_desc, 2, 40)
            if in_sp is None:
                alias_bad = True
                break
            if in_sp[1] > 0 and (
                _ranges_overlap(c_out_sp[0], c_out_sp[1], in_sp[0], in_sp[1])
                or _ranges_overlap(s_out_sp[0], s_out_sp[1], in_sp[0], in_sp[1])
            ):
                alias_bad = True
                break
        if alias_bad:
            continue

        # Verify no other registered kernel node in parent_graph references c_out (the elided temporary).
        c_out_live = False
        for other_n, other_ki in kernels.items():
            if other_n in (c_info.node, s_node, w_node):
                continue
            rw = _RW_REGISTRY.get(other_ki.func)
            if rw is None:
                continue
            for idx in rw[0]:
                sp = _array_span_proven(device_ordinal, other_ki.kernel_params, idx)
                if sp is not None and sp[1] > 0 and _ranges_overlap(c_out_sp[0], c_out_sp[1], sp[0], sp[1]):
                    c_out_live = True
                    break
            if c_out_live:
                break
        if c_out_live:
            continue

        ok = _patch_node_append_params(
            core,
            parent_graph,
            c_info,
            c_info.meta.sibling_func,
            (nworld, 1, 1),
            (64, 1, 1),
            [(s_sub, sz_arr), (s_out, sz_arr)],
            ok_ret,
        )
        if not ok:
            continue

        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(s_node)):
            _rollback_nodes(core, [c_info], ok_ret)
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(w_node)):
            continue

        used_nodes.add(c_info.node)
        used_nodes.add(s_node)
        used_nodes.add(w_node)
        fused += 1

    return fused


def _plan_pass9_passive_fusion(
    core,
    device_ordinal: int,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 9: fuse (passive_grav -> [disjoint memset] -> passive_sum) into 1 kernel."""
    if not parent_graph:
        return 0

    nodes = _get_graph_nodes(core, parent_graph)
    edges = _get_graph_edges(core, parent_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    fused = 0
    used_nodes: set[int] = set()
    sz_arr = ctypes.sizeof(array_t)

    for g_info in kernels.values():
        if (
            g_info.node in used_nodes
            or g_info.meta is None
            or g_info.meta.role != "passive_grav"
            or not g_info.meta.sibling_func
        ):
            continue

        g_succs = fwd.get(g_info.node, ())
        if len(g_succs) != 1:
            continue
        mid = g_succs[0]
        memset_span: tuple[int, int] | None = None
        if mid in kernels:
            p_node = mid
            p_info = kernels[p_node]
            if (
                p_node in used_nodes
                or p_info.meta is None
                or p_info.meta.role != "passive_sum"
                or len(rev.get(p_node, ())) != 1
            ):
                continue
        elif core.wp_hip_graph_node_get_type(ctypes.c_void_p(mid)) == _NODE_TYPE_MEMSET:
            if len(rev.get(mid, ())) != 1 or len(fwd.get(mid, ())) != 1:
                continue
            p_node = fwd[mid][0]
            p_info = kernels.get(p_node)
            if (
                p_info is None
                or p_node in used_nodes
                or p_info.meta is None
                or p_info.meta.role != "passive_sum"
                or len(rev.get(p_node, ())) != 1
            ):
                continue
            memset_span = _get_hip_memset_node_span(mid)
            if memset_span is None:
                continue
        else:
            continue

        g_meta = g_info.meta.info
        p_meta = p_info.meta.info

        g_bounds = _read_launch_bounds(g_info.kernel_params, 2)
        p_bounds = _read_launch_bounds(p_info.kernel_params, 2)
        if g_bounds is None or p_bounds is None:
            continue
        nworld = int(g_bounds.shape[0])
        nv = int(g_bounds.shape[1])
        if (
            nworld <= 0
            or nv <= 0
            or int(g_bounds.coord_mult) != 1
            or int(p_bounds.coord_mult) != 1
            or int(p_bounds.shape[0]) != nworld
            or int(p_bounds.shape[1]) != nv
        ):
            continue

        g_out = _read_array_desc(g_info.kernel_params, int(g_meta["out_idx"]))
        p_act = _read_array_desc(p_info.kernel_params, int(p_meta["actgravcomp_idx"]))
        p_jnt = _read_array_desc(p_info.kernel_params, int(p_meta["dof_jntid_idx"]))
        p_spr = _read_array_desc(p_info.kernel_params, int(p_meta["spring_idx"]))
        p_dmp = _read_array_desc(p_info.kernel_params, int(p_meta["damper_idx"]))
        p_grav = _read_array_desc(p_info.kernel_params, int(p_meta["gravcomp_idx"]))
        p_out = _read_array_desc(p_info.kernel_params, int(p_meta["out_idx"]))
        if any(d is None for d in (g_out, p_act, p_jnt, p_spr, p_dmp, p_grav, p_out)):
            continue

        if _array_sig(g_out, 2) != _array_sig(p_grav, 2):
            continue
        if (
            int(p_jnt.shape[0]) < nv
            or int(p_spr.shape[0]) < nworld
            or int(p_spr.shape[1]) < nv
            or int(p_dmp.shape[0]) < nworld
            or int(p_dmp.shape[1]) < nv
            or int(p_out.shape[0]) < nworld
            or int(p_out.shape[1]) < nv
            or int(g_out.shape[0]) < nworld
            or int(g_out.shape[1]) < nv
        ):
            continue

        g_out_sp = _desc_byte_span(g_out, 2, 4)
        p_act_sp = _desc_byte_span(p_act, 1, 4)
        p_jnt_sp = _desc_byte_span(p_jnt, 1, 4)
        p_spr_sp = _desc_byte_span(p_spr, 2, 4)
        p_dmp_sp = _desc_byte_span(p_dmp, 2, 4)
        p_out_sp = _desc_byte_span(p_out, 2, 4)
        if any(sp is None or sp[1] <= 0 for sp in (g_out_sp, p_act_sp, p_jnt_sp, p_spr_sp, p_dmp_sp, p_out_sp)):
            continue
        if any(
            _has_local_provenance(device_ordinal, desc, sp[1]) is None
            for desc, sp in (
                (g_out, g_out_sp),
                (p_act, p_act_sp),
                (p_jnt, p_jnt_sp),
                (p_spr, p_spr_sp),
                (p_dmp, p_dmp_sp),
                (p_out, p_out_sp),
            )
        ):
            continue

        # Collect all array spans of _gravity_force for aliasing & memset disjointness verification.
        g_all_spans: list[tuple[int, int]] = []
        g_ok = True
        for idx in g_meta["all_array_indices"]:
            desc = _read_array_desc(g_info.kernel_params, int(idx))
            if desc is None:
                g_ok = False
                break
            sp = _desc_byte_span(desc, int(desc.ndim), 24)
            if sp is None:
                g_ok = False
                break
            if sp[1] > 0:
                g_all_spans.append(sp)
        if not g_ok:
            continue

        p_in_spans = (p_act_sp, p_jnt_sp, p_spr_sp, p_dmp_sp)
        # p_out must be disjoint from g_out, all p inputs, and all g arrays.
        if any(_ranges_overlap(p_out_sp[0], p_out_sp[1], sp[0], sp[1]) for sp in (*p_in_spans, *g_all_spans)):
            continue
        # g_out must be disjoint from p inputs.
        if any(_ranges_overlap(g_out_sp[0], g_out_sp[1], sp[0], sp[1]) for sp in p_in_spans):
            continue
        # If fusing across a memset node, the memset span must be disjoint from all g and p arrays.
        if memset_span is not None:
            m_start, m_size = memset_span
            if any(
                _ranges_overlap(m_start, m_size, sp[0], sp[1]) for sp in (*g_all_spans, *p_in_spans, p_out_sp)
            ):
                continue

        ok = _patch_node_append_params(
            core,
            parent_graph,
            g_info,
            g_info.meta.sibling_func,
            g_info.grid,
            g_info.block,
            [
                (p_act, sz_arr),
                (p_jnt, sz_arr),
                (p_spr, sz_arr),
                (p_dmp, sz_arr),
                (p_out, sz_arr),
            ],
            ok_ret,
        )
        if not ok:
            continue

        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(p_node)):
            _rollback_nodes(core, [g_info], ok_ret)
            continue

        used_nodes.add(g_info.node)
        used_nodes.add(p_node)
        fused += 1

    return fused


def _plan_pass11_muljac_efc(
    core,
    device_ordinal: int,
    parent_graph: int,
    body_kernels: dict[int, _KernelNodeInfo],
    ok_ret: int,
) -> int:
    """Pass 11b: fuse init update_efc_pyramidal_init in-place into mul_jac_vec_sparse in parent_graph.

    Preserves mul_jac_vec_sparse's exact block_dim=256 barrier-free launch geometry (0 LDS,
    0 __syncthreads()) and walks across up to 4 provably data-disjoint intervening nodes
    (such as support.mul_m_kernel).
    """
    if not parent_graph:
        return 0

    # Only fuse in pyramidal mode (proven by presence of pyramidal linesearch_iter in body_graph).
    pyramidal_proven = any(
        ki.meta is not None and ki.meta.role == "linesearch_iter" for ki in body_kernels.values()
    )
    if not pyramidal_proven:
        return 0

    nodes = _get_graph_nodes(core, parent_graph)
    edges = _get_graph_edges(core, parent_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    def _node_rw_spans(n: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]] | None:
        ki = kernels.get(n)
        if ki is not None:
            rw = _RW_REGISTRY.get(ki.func)
            if rw is None:
                return None
            all_idx, write_idx = rw
            write_set = set(write_idx)
            all_sp: list[tuple[int, int]] = []
            wr_sp: list[tuple[int, int]] = []
            for idx in all_idx:
                sp = _array_span_proven(device_ordinal, ki.kernel_params, idx)
                if sp is None:
                    return None
                if sp[1] > 0:
                    all_sp.append(sp)
                    if idx in write_set:
                        wr_sp.append(sp)
            return all_sp, wr_sp
        if core.wp_hip_graph_node_get_type(ctypes.c_void_p(n)) == _NODE_TYPE_MEMSET:
            sp = _get_hip_memset_node_span(n)
            if sp is None:
                return None
            return [sp], [sp]
        return None

    def _skip_is_provably_zero(start_node: int, skip_sp: tuple[int, int]) -> int:
        """Return the memset node ptr that provably zeroes skip_sp, or 0."""
        cur = start_node
        for _ in range(6):
            preds = rev.get(cur, ())
            if len(preds) != 1:
                return 0
            prev = preds[0]
            if len(fwd.get(prev, ())) != 1:
                return 0
            if core.wp_hip_graph_node_get_type(ctypes.c_void_p(prev)) == _NODE_TYPE_MEMSET:
                info = _get_hip_memset_node_info(prev)
                if info is None:
                    return 0
                dst, nbytes, val = info
                if val == 0 and dst <= skip_sp[0] and dst + nbytes >= skip_sp[0] + skip_sp[1]:
                    return prev
                if _ranges_overlap(dst, nbytes, skip_sp[0], skip_sp[1]):
                    return 0
            elif prev in kernels:
                rw_sp = _node_rw_spans(prev)
                if rw_sp is None:
                    return 0
                for s, nb in rw_sp[1]:
                    if _ranges_overlap(s, nb, skip_sp[0], skip_sp[1]):
                        return 0
            else:
                return 0
            cur = prev
        return 0

    fused = 0
    used_nodes: set[int] = set()
    sz_ptr = ctypes.sizeof(ctypes.c_uint64)
    sz_i32 = ctypes.sizeof(ctypes.c_int32)

    for m_info in kernels.values():
        if (
            m_info.node in used_nodes
            or m_info.meta is None
            or m_info.meta.role != "mul_jac_vec_sparse"
            or not m_info.meta.sibling_func
        ):
            continue

        # Walk strict single-stream chain across up to 4 intervening nodes to update_efc_pyramidal_init.
        cur = m_info.node
        intervening: list[int] = []
        u_info: _KernelNodeInfo | None = None
        for _ in range(5):
            succs = fwd.get(cur, ())
            if len(succs) != 1:
                break
            nxt = succs[0]
            if len(rev.get(nxt, ())) != 1:
                break
            ki = kernels.get(nxt)
            if (
                ki is not None
                and ki.node not in used_nodes
                and ki.meta is not None
                and ki.meta.role == "update_efc_pyramidal_init"
            ):
                u_info = ki
                break
            if len(intervening) >= 4 or nxt in used_nodes:
                break
            intervening.append(nxt)
            cur = nxt
        if u_info is None:
            continue

        m_meta = m_info.meta.info
        u_meta = u_info.meta.info

        m_bounds = _read_launch_bounds(m_info.kernel_params, 3)
        u_bounds = _read_launch_bounds(u_info.kernel_params, 2)
        if m_bounds is None or u_bounds is None:
            continue
        nworld = int(m_bounds.shape[0])
        if (
            nworld <= 0
            or int(m_bounds.coord_mult) != 1
            or int(m_bounds.shape[2]) != 1
            or int(u_bounds.coord_mult) != 1
            or int(u_bounds.shape[0]) != nworld
        ):
            continue

        m_stride_addr = _read_param_ptr(m_info.kernel_params, 1 + int(m_meta["efc_stride_idx"]))
        u_stride_addr = _read_param_ptr(u_info.kernel_params, 1 + int(u_meta["efc_stride_idx"]))
        m_njmax_addr = _read_param_ptr(m_info.kernel_params, 1 + int(m_meta["njmax_idx"]))
        u_njmax_addr = _read_param_ptr(u_info.kernel_params, 1 + int(u_meta["njmax_idx"]))
        if not m_stride_addr or not u_stride_addr or not m_njmax_addr or not u_njmax_addr:
            continue
        m_efc_stride = int(ctypes.c_int32.from_address(m_stride_addr).value)
        u_efc_stride = int(ctypes.c_int32.from_address(u_stride_addr).value)
        m_njmax = int(ctypes.c_int32.from_address(m_njmax_addr).value)
        u_njmax = int(ctypes.c_int32.from_address(u_njmax_addr).value)
        if (
            m_efc_stride <= 0
            or int(m_bounds.shape[1]) != m_efc_stride
            or u_efc_stride <= 0
            or int(u_bounds.shape[1]) != u_efc_stride
            or m_njmax <= 0
            or m_njmax != u_njmax
        ):
            continue

        m_nefc = _read_array_desc(m_info.kernel_params, int(m_meta["nefc_idx"]))
        m_skip = _read_array_desc(m_info.kernel_params, int(m_meta["skip_idx"]))
        m_out = _read_array_desc(m_info.kernel_params, int(m_meta["out_idx"]))

        u_done = _read_array_desc(u_info.kernel_params, int(u_meta["done_idx"]))
        u_ne = _read_array_desc(u_info.kernel_params, int(u_meta["ne_idx"]))
        u_nf = _read_array_desc(u_info.kernel_params, int(u_meta["nf_idx"]))
        u_nefc = _read_array_desc(u_info.kernel_params, int(u_meta["nefc_idx"]))
        u_d = _read_array_desc(u_info.kernel_params, int(u_meta["efc_D_idx"]))
        u_floss = _read_array_desc(u_info.kernel_params, int(u_meta["efc_frictionloss_idx"]))
        u_jaref = _read_array_desc(u_info.kernel_params, int(u_meta["jaref_idx"]))
        u_force = _read_array_desc(u_info.kernel_params, int(u_meta["efc_force_out_idx"]))
        u_state = _read_array_desc(u_info.kernel_params, int(u_meta["efc_state_out_idx"]))

        if any(
            d is None
            for d in (m_nefc, m_skip, m_out, u_done, u_ne, u_nf, u_nefc, u_d, u_floss, u_jaref, u_force, u_state)
        ):
            continue

        if _array_sig(m_nefc, 1) != _array_sig(u_nefc, 1) or _array_sig(m_out, 2) != _array_sig(u_jaref, 2):
            continue

        # Verify contiguous 1D/2D strides, shapes, and int32 row strides.
        if any(int(d.shape[0]) < nworld or int(d.strides[0]) != 4 for d in (u_ne, u_nf, m_nefc)):
            continue
        if any(int(d.shape[0]) < nworld or int(d.strides[0]) != 1 for d in (u_done, m_skip)):
            continue
        if any(
            int(d.shape[0]) < nworld
            or int(d.shape[1]) < m_njmax
            or int(d.strides[1]) != 4
            or int(d.strides[0]) <= 0
            or (int(d.strides[0]) & 3) != 0
            or (int(d.strides[0]) // 4) > 0x7FFFFFFF
            for d in (u_d, u_floss, u_force, u_state, m_out)
        ):
            continue

        # Local provenance for all u arrays and all m arrays.
        u_write_spans = [
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["efc_force_out_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["efc_state_out_idx"])),
        ]
        if any(sp is None or sp[1] <= 0 for sp in u_write_spans):
            continue

        u_read_spans = [
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["done_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["ne_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["nf_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["nefc_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["efc_D_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["efc_frictionloss_idx"])),
            _array_span_proven(device_ordinal, u_info.kernel_params, int(u_meta["jaref_idx"])),
        ]
        if any(sp is None or sp[1] <= 0 for sp in u_read_spans):
            continue

        m_all_indices = m_meta.get("all_array_indices")
        if not m_all_indices:
            continue
        m_all_spans = [_array_span_proven(device_ordinal, m_info.kernel_params, int(idx)) for idx in m_all_indices]
        if any(sp is None for sp in m_all_spans):
            continue
        m_skip_sp = _array_span_proven(device_ordinal, m_info.kernel_params, int(m_meta["skip_idx"]))
        if m_skip_sp is None or m_skip_sp[1] <= 0:
            continue

        # Verify m_skip cannot skip a world that u_done would not skip.
        skip_memset_node = 0
        if _array_sig(m_skip, 1) != _array_sig(u_done, 1):
            skip_memset_node = _skip_is_provably_zero(m_info.node, m_skip_sp)
            if not skip_memset_node:
                continue

        # Verify u outputs do not alias each other, u reads, or any m arrays.
        u_all_spans = u_read_spans + u_write_spans
        disjoint = True
        for i in range(len(u_write_spans)):
            s1, n1 = u_write_spans[i]
            for j in range(i + 1, len(u_write_spans)):
                s2, n2 = u_write_spans[j]
                if _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
            for s2, n2 in u_read_spans:
                if _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
            for s2, n2 in m_all_spans:
                if n2 > 0 and _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
        if not disjoint:
            continue

        # Verify every intervening node is provably data-disjoint from u_info.
        # Allow a matched pair of event_record nodes (e.g. an inner event_scope around mul_m)
        # while never crossing an unmatched outer stage boundary.
        ev_count = 0
        for iv in intervening:
            if core.wp_hip_graph_node_get_type(ctypes.c_void_p(iv)) == _NODE_TYPE_EVENT_RECORD:
                ev_count += 1
                continue
            iv_rw = _node_rw_spans(iv)
            if iv_rw is None:
                disjoint = False
                break
            iv_all, iv_wr = iv_rw
            for s1, n1 in iv_wr:
                for s2, n2 in u_all_spans:
                    if _ranges_overlap(s1, n1, s2, n2):
                        disjoint = False
                        break
                if not disjoint:
                    break
            if not disjoint:
                break
            for s1, n1 in iv_all:
                for s2, n2 in u_write_spans:
                    if _ranges_overlap(s1, n1, s2, n2):
                        disjoint = False
                        break
                if not disjoint:
                    break
            if not disjoint:
                break
        if ev_count % 2 != 0:
            disjoint = False
        if not disjoint:
            continue

        # Check if skip_memset_node is dead when we rewire m_skip -> u_done (provably all-zero from solve_init_efc).
        kill_skip_memset = 0
        param_overrides = None
        if skip_memset_node and rev.get(m_info.node, ()) == [skip_memset_node]:
            ms_info = _get_hip_memset_node_info(skip_memset_node)
            ms_preds = rev.get(skip_memset_node, ())
            done_zeroed = False
            if len(ms_preds) == 1 and ms_preds[0] in kernels:
                p_ki = kernels[ms_preds[0]]
                if p_ki.meta is not None and p_ki.meta.role == "solve_init_efc":
                    p_done = _read_array_desc(p_ki.kernel_params, int(p_ki.meta.info["done_idx"]))
                    if p_done is not None and _array_sig(p_done, 1) == _array_sig(u_done, 1):
                        done_zeroed = True
            if done_zeroed and ms_info is not None and ms_info[0] == m_skip_sp[0] and ms_info[1] == m_skip_sp[1]:
                other_uses = False
                for n in nodes:
                    if n in (m_info.node, skip_memset_node):
                        continue
                    nt = core.wp_hip_graph_node_get_type(ctypes.c_void_p(n))
                    if nt == _NODE_TYPE_EVENT_RECORD:
                        continue
                    if n in kernels:
                        ki = kernels[n]
                        rw = _RW_REGISTRY.get(ki.func)
                        if rw is not None:
                            for idx in rw[0]:
                                desc = _read_array_desc(ki.kernel_params, idx)
                                if desc is not None and not desc.data:
                                    continue
                                sp = _array_span_proven(device_ordinal, ki.kernel_params, idx)
                                if sp is None or (sp[1] > 0 and _ranges_overlap(sp[0], sp[1], m_skip_sp[0], m_skip_sp[1])):
                                    other_uses = True
                                    break
                        elif ki.grid == (1, 1, 1):
                            # Check 1-block fill/control kernels via their dst pointer arg[0].
                            p0 = _read_param_ptr(ki.kernel_params, 0)
                            if not p0:
                                other_uses = True
                            else:
                                dst0 = int(ctypes.c_uint64.from_address(p0).value)
                                if _ranges_overlap(dst0, 64, m_skip_sp[0], m_skip_sp[1]):
                                    other_uses = True
                        else:
                            other_uses = True
                        if other_uses:
                            break
                    elif nt == _NODE_TYPE_MEMSET:
                        sp = _get_hip_memset_node_span(n)
                        if sp is None or _ranges_overlap(sp[0], sp[1], m_skip_sp[0], m_skip_sp[1]):
                            other_uses = True
                            break
                if not other_uses:
                    for bki in body_kernels.values():
                        rw = _RW_REGISTRY.get(bki.func)
                        if rw is None:
                            other_uses = True
                            break
                        for idx in rw[0]:
                            desc = _read_array_desc(bki.kernel_params, idx)
                            if desc is not None and not desc.data:
                                continue
                            sp = _array_span_proven(device_ordinal, bki.kernel_params, idx)
                            if sp is None or (sp[1] > 0 and _ranges_overlap(sp[0], sp[1], m_skip_sp[0], m_skip_sp[1])):
                                other_uses = True
                                break
                        if other_uses:
                            break
                if not other_uses:
                    kill_skip_memset = skip_memset_node
                    param_overrides = {1 + int(m_meta["skip_idx"]): (u_done, ctypes.sizeof(array_t))}

        extra_items = [
            (ctypes.c_uint64(int(u_done.data)), sz_ptr),
            (ctypes.c_uint64(int(u_ne.data)), sz_ptr),
            (ctypes.c_uint64(int(u_nf.data)), sz_ptr),
            (ctypes.c_uint64(int(u_d.data)), sz_ptr),
            (ctypes.c_int32(int(u_d.strides[0]) // 4), sz_i32),
            (ctypes.c_uint64(int(u_floss.data)), sz_ptr),
            (ctypes.c_int32(int(u_floss.strides[0]) // 4), sz_i32),
            (ctypes.c_uint64(int(u_force.data)), sz_ptr),
            (ctypes.c_int32(int(u_force.strides[0]) // 4), sz_i32),
            (ctypes.c_uint64(int(u_state.data)), sz_ptr),
            (ctypes.c_int32(int(u_state.strides[0]) // 4), sz_i32),
            (ctypes.c_int32(int(u_meta["STATE_SATISFIED"])), sz_i32),
            (ctypes.c_int32(int(u_meta["STATE_QUADRATIC"])), sz_i32),
            (ctypes.c_int32(int(u_meta["STATE_LINEARNEG"])), sz_i32),
            (ctypes.c_int32(int(u_meta["STATE_LINEARPOS"])), sz_i32),
        ]
        # Keep exact m_info.grid and m_info.block (block_dim=256, 0 LDS, 0 __syncthreads()).
        ok = _patch_node_append_params(
            core,
            parent_graph,
            m_info,
            m_info.meta.sibling_func,
            m_info.grid,
            m_info.block,
            extra_items,
            ok_ret,
            param_overrides=param_overrides,
        )
        if not ok:
            continue

        if not core.wp_hip_graph_bypass_and_destroy_node(
            ctypes.c_void_p(parent_graph), ctypes.c_void_p(u_info.node)
        ):
            _rollback_nodes(core, [m_info], ok_ret)
            continue

        if kill_skip_memset:
            core.wp_hip_graph_bypass_and_destroy_node(
                ctypes.c_void_p(parent_graph), ctypes.c_void_p(kill_skip_memset)
            )
            fused += 2
        else:
            fused += 1

        used_nodes.add(m_info.node)
        used_nodes.add(u_info.node)

    return fused


def _plan_pass11c_solve_init_fusion(
    core,
    device_ordinal: int,
    parent_graph: int,
    cond_node: int,
    nsolving_ptr: int,
    ok_ret: int,
) -> int:
    """Pass 11c: fuse adjacent inertia_scale -> solve_init_efc (and optionally nsolving.fill_(nworld)) in parent_graph."""
    if not parent_graph or os.environ.get("WARP_HIP_SOLVE_INIT_FUSION", "1") == "0":
        return 0

    nodes = _get_graph_nodes(core, parent_graph)
    edges = _get_graph_edges(core, parent_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    def _node_touches_span(n: int, base: int, nbytes: int) -> bool:
        ki = kernels.get(n)
        if ki is not None:
            rw = _RW_REGISTRY.get(ki.func)
            if rw is None:
                return True
            for idx in rw[0]:
                sp = _array_span_proven(device_ordinal, ki.kernel_params, idx)
                if sp is None:
                    return True
                if sp[1] > 0 and _ranges_overlap(sp[0], sp[1], base, nbytes):
                    return True
            return False
        ntype = core.wp_hip_graph_node_get_type(ctypes.c_void_p(n))
        if ntype == _NODE_TYPE_MEMSET:
            sp = _get_hip_memset_node_span(n)
            if sp is None:
                return True
            return _ranges_overlap(sp[0], sp[1], base, nbytes)
        if ntype == _NODE_TYPE_EVENT_RECORD:
            return False
        return True

    fused = 0
    sz_ptr = ctypes.sizeof(ctypes.c_uint64)
    sz_i32 = ctypes.sizeof(ctypes.c_int32)
    bdim = int(os.environ.get("WARP_HIP_INERTIA_BLOCK_DIM", "64"))
    if bdim not in (32, 64, 128, 256):
        bdim = 64

    for i_info in kernels.values():
        if i_info.meta is None or i_info.meta.role != "inertia_scale" or not i_info.meta.sibling_func:
            continue
        succs = fwd.get(i_info.node, ())
        if len(succs) != 1:
            continue
        e_node = succs[0]
        if len(rev.get(e_node, ())) != 1:
            continue
        e_info = kernels.get(e_node)
        if e_info is None or e_info.meta is None or e_info.meta.role != "solve_init_efc":
            continue

        i_bounds = _read_launch_bounds(i_info.kernel_params, 1)
        e_bounds = _read_launch_bounds(e_info.kernel_params, 1)
        if i_bounds is None or e_bounds is None:
            continue
        nworld = int(i_bounds.shape[0])
        if (
            nworld <= 0
            or nworld > 0x7FFFFFFF
            or int(i_bounds.coord_mult) != 1
            or int(e_bounds.coord_mult) != 1
            or int(e_bounds.shape[0]) != nworld
        ):
            continue

        im = i_info.meta.info
        em = e_info.meta.info
        nv_addr = _read_param_ptr(i_info.kernel_params, 1 + int(im["nv_idx"]))
        if not nv_addr:
            continue
        nv = int(ctypes.c_int32.from_address(nv_addr).value)
        if nv <= 0:
            continue

        m_desc = _read_array_desc(i_info.kernel_params, int(im["m_idx"]))
        a1_desc = _read_array_desc(i_info.kernel_params, int(im["arr1_idx"]))
        a2_desc = _read_array_desc(i_info.kernel_params, int(im["arr2_idx"]))
        out_desc = _read_array_desc(i_info.kernel_params, int(im["out_idx"]))
        niter_desc = _read_array_desc(e_info.kernel_params, int(em["niter_idx"]))
        sdot_desc = _read_array_desc(e_info.kernel_params, int(em["sdot_idx"]))
        done_desc = _read_array_desc(e_info.kernel_params, int(em["done_idx"]))
        if any(d is None for d in (m_desc, a1_desc, a2_desc, out_desc, niter_desc, sdot_desc, done_desc)):
            continue

        if (
            int(m_desc.shape[0]) < nworld
            or int(m_desc.strides[1]) != 4
            or int(m_desc.strides[0]) <= 0
            or (int(m_desc.strides[0]) & 3) != 0
            or int(a1_desc.shape[0]) < nv
            or int(a1_desc.strides[0]) != 4
            or int(a2_desc.shape[0]) < nv
            or int(a2_desc.strides[0]) != 4
            or int(out_desc.shape[0]) < nworld
            or int(out_desc.strides[0]) != 4
            or int(niter_desc.shape[0]) < nworld
            or int(niter_desc.strides[0]) != 4
            or int(sdot_desc.shape[0]) < nworld
            or int(sdot_desc.strides[0]) != 4
            or int(done_desc.shape[0]) < nworld
            or int(done_desc.strides[0]) != 1
        ):
            continue

        # Local provenance & disjointness check.
        in_spans = [
            _array_span_proven(device_ordinal, i_info.kernel_params, int(im["m_idx"])),
            _array_span_proven(device_ordinal, i_info.kernel_params, int(im["arr1_idx"])),
            _array_span_proven(device_ordinal, i_info.kernel_params, int(im["arr2_idx"])),
        ]
        out_spans = [
            _array_span_proven(device_ordinal, i_info.kernel_params, int(im["out_idx"])),
            _array_span_proven(device_ordinal, e_info.kernel_params, int(em["niter_idx"])),
            _array_span_proven(device_ordinal, e_info.kernel_params, int(em["sdot_idx"])),
            _array_span_proven(device_ordinal, e_info.kernel_params, int(em["done_idx"])),
        ]
        if any(sp is None or sp[1] <= 0 for sp in (*in_spans, *out_spans)):
            continue
        disjoint = True
        for oi, (s1, n1) in enumerate(out_spans):
            for s2, n2 in in_spans:
                if _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            for oj in range(oi + 1, len(out_spans)):
                s2, n2 = out_spans[oj]
                if _ranges_overlap(s1, n1, s2, n2):
                    disjoint = False
                    break
            if not disjoint:
                break
        if not disjoint:
            continue

        # Optionally fold the 1-element nsolving.fill_(nworld) kernel immediately before cond_node.
        fold_nsolving_ptr = 0
        fold_fill_node = 0
        if cond_node and nsolving_ptr and os.environ.get("WARP_HIP_FOLD_NSOLVING_FILL", "1") != "0":
            c_preds = rev.get(cond_node, ())
            if len(c_preds) == 1:
                fn_node = c_preds[0]
                fn_ki = kernels.get(fn_node)
                if (
                    fn_ki is not None
                    and fn_ki.meta is None
                    and fn_ki.grid == (1, 1, 1)
                    and len(fwd.get(fn_node, ())) == 1
                    and len(rev.get(fn_node, ())) == 1
                ):
                    p0 = _read_param_ptr(fn_ki.kernel_params, 0)
                    p1 = _read_param_ptr(fn_ki.kernel_params, 1)
                    p2 = _read_param_ptr(fn_ki.kernel_params, 2)
                    if p0 and p1 and p2:
                        dst_val = int(ctypes.c_uint64.from_address(p0).value)
                        fill_val = int(ctypes.c_int32.from_address(p1).value)
                        cnt_val = int(ctypes.c_uint64.from_address(p2).value)
                        if dst_val == nsolving_ptr and fill_val == nworld and cnt_val == 1:
                            # Verify no node between e_node and fn_node touches [nsolving_ptr, nsolving_ptr + 4).
                            cur = fn_node
                            reached = False
                            safe = True
                            for _ in range(32):
                                ps = rev.get(cur, ())
                                if len(ps) != 1:
                                    safe = False
                                    break
                                cur = ps[0]
                                if cur == e_node:
                                    reached = True
                                    break
                                if _node_touches_span(cur, nsolving_ptr, 4):
                                    safe = False
                                    break
                            if reached and safe and not any(
                                _ranges_overlap(s, nb, nsolving_ptr, 4) for s, nb in (*in_spans, *out_spans)
                            ):
                                fold_nsolving_ptr = nsolving_ptr
                                fold_fill_node = fn_node

        # Optionally fuse preceding solve_init_dof -> inertia_scale -> solve_init_efc (+ nsolving.fill_).
        dof_info: _KernelNodeInfo | None = None
        dof_extra: list[tuple[Any, int]] = []
        dof_fn = int(im.get("dof_fused_func", 0))
        if dof_fn and nv <= 256 and os.environ.get("WARP_HIP_SOLVE_INIT_DOF_FUSION", "1") != "0":
            i_preds = rev.get(i_info.node, ())
            if len(i_preds) == 1 and len(fwd.get(i_preds[0], ())) == 1:
                cand = kernels.get(i_preds[0])
                if cand is not None and cand.meta is not None and cand.meta.role == "solve_init_dof":
                    d_bounds = _read_launch_bounds(cand.kernel_params, 2)
                    if (
                        d_bounds is not None
                        and int(d_bounds.coord_mult) == 1
                        and int(d_bounds.shape[0]) == nworld
                        and int(d_bounds.shape[1]) == nv
                    ):
                        dm = cand.meta.info
                        d_nefc = _read_array_desc(cand.kernel_params, int(dm["nefc_idx"]))
                        d_qwarm = _read_array_desc(cand.kernel_params, int(dm["qwarm_idx"]))
                        d_qsmooth = _read_array_desc(cand.kernel_params, int(dm["qsmooth_idx"]))
                        d_qacc = _read_array_desc(cand.kernel_params, int(dm["qacc_idx"]))
                        d_qfrc = _read_array_desc(cand.kernel_params, int(dm["qfrc_idx"]))
                        if all(d is not None for d in (d_nefc, d_qwarm, d_qsmooth, d_qacc, d_qfrc)):
                            if (
                                int(d_nefc.shape[0]) >= nworld
                                and int(d_nefc.strides[0]) == 4
                                and all(
                                    int(d.shape[0]) >= nworld
                                    and int(d.shape[1]) >= nv
                                    and int(d.strides[1]) == 4
                                    and int(d.strides[0]) > 0
                                    and (int(d.strides[0]) & 3) == 0
                                    and (int(d.strides[0]) // 4) <= 0x7FFFFFFF
                                    for d in (d_qwarm, d_qsmooth, d_qacc, d_qfrc)
                                )
                            ):
                                d_in_sp = [
                                    _array_span_proven(device_ordinal, cand.kernel_params, int(dm["nefc_idx"])),
                                    _array_span_proven(device_ordinal, cand.kernel_params, int(dm["qwarm_idx"])),
                                    _array_span_proven(device_ordinal, cand.kernel_params, int(dm["qsmooth_idx"])),
                                ]
                                d_out_sp = [
                                    _array_span_proven(device_ordinal, cand.kernel_params, int(dm["qacc_idx"])),
                                    _array_span_proven(device_ordinal, cand.kernel_params, int(dm["qfrc_idx"])),
                                ]
                                if all(sp is not None and sp[1] > 0 for sp in (*d_in_sp, *d_out_sp)):
                                    all_out = [*out_spans, *d_out_sp]
                                    all_in = [*in_spans, *d_in_sp]
                                    d_ok = True
                                    for oi, (s1, n1) in enumerate(all_out):
                                        for s2, n2 in all_in:
                                            if _ranges_overlap(s1, n1, s2, n2):
                                                d_ok = False
                                                break
                                        for oj in range(oi + 1, len(all_out)):
                                            s2, n2 = all_out[oj]
                                            if _ranges_overlap(s1, n1, s2, n2):
                                                d_ok = False
                                                break
                                        if fold_nsolving_ptr and _ranges_overlap(s1, n1, fold_nsolving_ptr, 4):
                                            d_ok = False
                                        if not d_ok:
                                            break
                                    if d_ok and fold_nsolving_ptr:
                                        if any(_ranges_overlap(s, nb, fold_nsolving_ptr, 4) for s, nb in d_in_sp):
                                            d_ok = False
                                    if d_ok:
                                        dof_info = cand
                                        dof_extra = [
                                            (ctypes.c_uint64(int(d_nefc.data)), sz_ptr),
                                            (ctypes.c_uint64(int(d_qwarm.data)), sz_ptr),
                                            (ctypes.c_int32(int(d_qwarm.strides[0]) // 4), sz_i32),
                                            (ctypes.c_uint64(int(d_qsmooth.data)), sz_ptr),
                                            (ctypes.c_int32(int(d_qsmooth.strides[0]) // 4), sz_i32),
                                            (ctypes.c_uint64(int(d_qacc.data)), sz_ptr),
                                            (ctypes.c_int32(int(d_qacc.strides[0]) // 4), sz_i32),
                                            (ctypes.c_uint64(int(d_qfrc.data)), sz_ptr),
                                            (ctypes.c_int32(int(d_qfrc.strides[0]) // 4), sz_i32),
                                        ]

        extra_items = [
            (ctypes.c_uint64(int(niter_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(sdot_desc.data)), sz_ptr),
            (ctypes.c_uint64(int(done_desc.data)), sz_ptr),
            (ctypes.c_uint64(fold_nsolving_ptr), sz_ptr),
            (ctypes.c_int32(nworld), sz_i32),
        ]
        if dof_info is not None:
            extra_items.extend(dof_extra)
            dof_bdim = ((nv + 31) // 32) * 32
            target_func = dof_fn
            new_grid = (nworld, 1, 1)
            new_block = (dof_bdim, 1, 1)
        else:
            target_func = i_info.meta.sibling_func
            new_grid = ((nworld + bdim - 1) // bdim, 1, 1)
            new_block = (bdim, 1, 1)
        if not _patch_node_append_params(
            core,
            parent_graph,
            i_info,
            target_func,
            new_grid,
            new_block,
            extra_items,
            ok_ret,
        ):
            continue

        if not core.wp_hip_graph_bypass_and_destroy_node(
            ctypes.c_void_p(parent_graph), ctypes.c_void_p(e_node)
        ):
            _rollback_nodes(core, [i_info], ok_ret)
            continue

        if dof_info is not None:
            core.wp_hip_graph_bypass_and_destroy_node(
                ctypes.c_void_p(parent_graph), ctypes.c_void_p(dof_info.node)
            )
        if fold_fill_node:
            core.wp_hip_graph_bypass_and_destroy_node(
                ctypes.c_void_p(parent_graph), ctypes.c_void_p(fold_fill_node)
            )
            fused += 3 if dof_info is not None else 2
        else:
            fused += 2 if dof_info is not None else 1
        break

    return fused


def _plan_pass12_cacc_fusion(
    core,
    device_ordinal: int,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 12: fuse direct exclusive (cacc_world -> cacc_branch) pair in parent_graph."""
    if not parent_graph:
        return 0

    nodes = _get_graph_nodes(core, parent_graph)
    edges = _get_graph_edges(core, parent_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    fused = 0
    used_nodes: set[int] = set()
    sz_ptr = ctypes.sizeof(ctypes.c_void_p)
    sz_i32 = ctypes.sizeof(ctypes.c_int32)

    for w_info in kernels.values():
        if w_info.node in used_nodes or w_info.meta is None or w_info.meta.role != "cacc_world":
            continue

        w_succs = fwd.get(w_info.node, ())
        if len(w_succs) != 1:
            continue
        b_node = w_succs[0]
        b_info = kernels.get(b_node)
        if (
            b_info is None
            or b_node in used_nodes
            or b_info.meta is None
            or b_info.meta.role != "cacc_branch"
            or not b_info.meta.sibling_func
            or len(rev.get(b_node, ())) != 1
        ):
            continue

        w_meta = w_info.meta.info
        b_meta = b_info.meta.info

        w_bounds = _read_launch_bounds(w_info.kernel_params, 1)
        b_bounds = _read_launch_bounds(b_info.kernel_params, 2)
        if w_bounds is None or b_bounds is None:
            continue
        nworld = int(w_bounds.shape[0])
        nbranch = int(b_bounds.shape[1])
        if (
            nworld <= 0
            or nbranch < 1
            or int(b_bounds.shape[0]) != nworld
            or int(w_bounds.coord_mult) != 1
            or int(b_bounds.coord_mult) != 1
        ):
            continue

        w_grav = _read_array_desc(w_info.kernel_params, int(w_meta["gravity_idx"]))
        w_out = _read_array_desc(w_info.kernel_params, int(w_meta["out_idx"]))
        b_out = _read_array_desc(b_info.kernel_params, int(b_meta["out_idx"]))
        if w_grav is None or w_out is None or b_out is None:
            continue

        if _array_sig(w_out, 2) != _array_sig(b_out, 2):
            continue
        if int(w_out.shape[0]) < nworld or int(w_out.shape[1]) < 1:
            continue

        grav_n = int(w_grav.shape[0])
        grav_ptr = int(w_grav.data)
        if grav_n < 1 or not grav_ptr:
            continue
        if grav_n > 1 and int(w_grav.strides[0]) != 12:
            continue

        w_grav_sp = _desc_byte_span(w_grav, 1, 12)
        w_out_sp = _desc_byte_span(w_out, 2, 24)
        if w_grav_sp is None or w_out_sp is None or w_grav_sp[1] <= 0 or w_out_sp[1] <= 0:
            continue
        if (
            _has_local_provenance(device_ordinal, w_grav, w_grav_sp[1]) is None
            or _has_local_provenance(device_ordinal, w_out, w_out_sp[1]) is None
        ):
            continue
        if _ranges_overlap(w_grav_sp[0], w_grav_sp[1], w_out_sp[0], w_out_sp[1]):
            continue

        ok = _patch_node_append_params(
            core,
            parent_graph,
            b_info,
            b_info.meta.sibling_func,
            b_info.grid,
            b_info.block,
            [(ctypes.c_void_p(grav_ptr), sz_ptr), (ctypes.c_int32(grav_n), sz_i32)],
            ok_ret,
        )
        if not ok:
            continue

        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(w_info.node)):
            _rollback_nodes(core, [b_info], ok_ret)
            continue

        used_nodes.add(w_info.node)
        used_nodes.add(b_node)
        fused += 1

    return fused


def _plan_pass4_disjoint_concurrency(
    core,
    device_ordinal: int,
    body_graph: int,
    allowed_nodes: set[int] | None = None,
) -> int:
    """Pass 4: rewire adjacent data-independent kernel nodes in body_graph to run concurrently."""
    nodes = _get_graph_nodes(core, body_graph)
    edges = _get_graph_edges(core, body_graph)
    if not nodes or edges is None:
        return 0
    fwd, rev = _build_adj(edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    # Compute proven (all_spans, write_spans) for each kernel node with RW metadata.
    spans: dict[int, tuple[list[tuple[int, int]], list[tuple[int, int]]]] = {}
    for n, ki in kernels.items():
        rw = _RW_REGISTRY.get(ki.func)
        if rw is None:
            continue
        all_idx, write_idx = rw
        write_set = set(write_idx)
        all_sp: list[tuple[int, int]] = []
        write_sp: list[tuple[int, int]] = []
        ok = True
        for idx in all_idx:
            sp = _array_span_proven(device_ordinal, ki.kernel_params, idx)
            if sp is None:
                ok = False
                break
            if sp[1] > 0:
                all_sp.append(sp)
                if idx in write_set:
                    write_sp.append(sp)
        if ok:
            spans[n] = (all_sp, write_sp)

    def _disjoint_pair(a: int, b: int) -> bool:
        if a not in spans or b not in spans:
            return False
        a_all, a_wr = spans[a]
        b_all, b_wr = spans[b]
        for s1, n1 in a_wr:
            for s2, n2 in b_all:
                if _ranges_overlap(s1, n1, s2, n2):
                    return False
        for s1, n1 in b_wr:
            for s2, n2 in a_all:
                if _ranges_overlap(s1, n1, s2, n2):
                    return False
        return True

    rewired = 0
    for b in list(kernels.keys()):
        if allowed_nodes is not None and b not in allowed_nodes:
            continue
        preds = rev.get(b, ())
        if len(preds) != 1:
            continue
        a = preds[0]
        if a not in kernels:
            continue
        if allowed_nodes is not None and a not in allowed_nodes:
            continue
        if not _disjoint_pair(a, b):
            continue
        if core.wp_hip_graph_rewire_concurrent(ctypes.c_void_p(body_graph), ctypes.c_void_p(a), ctypes.c_void_p(b)):
            rewired += 1
            # Update local adjacency (P -> b, a -> S, remove a -> b) so subsequent checks remain accurate.
            if b in fwd[a]:
                fwd[a].remove(b)
            for s in list(fwd.get(b, ())):
                if s not in fwd[a]:
                    fwd[a].append(s)
                if a not in rev[s]:
                    rev[s].append(a)
            rev[b] = list(rev.get(a, ()))
            for p in rev[b]:
                if b not in fwd[p]:
                    fwd[p].append(b)
    return rewired


def _read_scalar_i32(kernel_params_addr: int, arg_idx: int) -> int | None:
    addr = _read_param_ptr(kernel_params_addr, 1 + arg_idx)
    if not addr:
        return None
    return int(ctypes.c_int32.from_address(addr).value)


def _plan_pass14_dense_pyramidal(
    core,
    device,
    runtime,
    owner_graph: int,
    body_ptr: int,
    body_nodes: list[int],
    body_edges: list[tuple[int, int]],
    body_kernels: dict[int, _KernelNodeInfo],
    ok_ret: int,
    init_fuse: dict[str, Any] | None = None,
) -> int:
    """Pass 14 (dense pyramidal): fuse the 10-node dense pyramidal Newton solver loop body
    (with or without h_stream fork/join) into a single persistent wave32-per-world HIP kernel.
    """
    if len(body_kernels) != 10:
        return 0
    for n in body_nodes:
        if n not in body_kernels:
            nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(n)))
            if nt not in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_WAIT_EVENT):
                return 0

    by_role: dict[str, _KernelNodeInfo] = {}
    for ki in body_kernels.values():
        if ki.meta is None:
            return 0
        role = ki.meta.role
        if role in by_role:
            return 0
        by_role[role] = ki

    req_roles = {
        "mul_m_sparse",
        "linesearch_iter",
        "zero_change_counters",
        "update_efc_pyramidal",
        "h_incremental_dense",
        "qfrc_dense",
        "zero_grad_dot",
        "grad_2d",
        "unblocked_chol_solve",
        "solve_done",
    }
    if set(by_role.keys()) != req_roles:
        return 0

    k_mulm = by_role["mul_m_sparse"]
    k_ls = by_role["linesearch_iter"]
    k_zcc = by_role["zero_change_counters"]
    k_uefc = by_role["update_efc_pyramidal"]
    k_hinc = by_role["h_incremental_dense"]
    k_qfrc = by_role["qfrc_dense"]
    k_zgd = by_role["zero_grad_dot"]
    k_grad = by_role["grad_2d"]
    k_chol = by_role["unblocked_chol_solve"]
    k_done = by_role["solve_done"]

    # Collapse pass-through non-kernel nodes (event record/wait/empty) to build immediate kernel->kernel DAG.
    fwd, rev = _build_adj(body_edges)
    # Verify graph is a single-entry DAG starting at k_mulm (modulo leading event/empty nodes).
    kfwd: dict[int, set[int]] = {}
    krev: dict[int, set[int]] = {n: set() for n in body_kernels}
    for kn in body_kernels:
        succs: set[int] = set()
        q = deque(fwd.get(kn, ()))
        vis: set[int] = set()
        while q:
            cur = q.popleft()
            if cur in vis:
                continue
            vis.add(cur)
            if cur in body_kernels:
                succs.add(cur)
                krev[cur].add(kn)
            else:
                for nxt in fwd.get(cur, ()):
                    if nxt not in vis:
                        q.append(nxt)
        kfwd[kn] = succs

    # Check exact DAG structure (prefix, suffix, and 3 valid middle orderings).
    n_mulm, n_ls, n_zcc, n_uefc = k_mulm.node, k_ls.node, k_zcc.node, k_uefc.node
    n_hinc, n_qfrc, n_zgd, n_grad = k_hinc.node, k_qfrc.node, k_zgd.node, k_grad.node
    n_chol, n_done = k_chol.node, k_done.node

    if (
        krev[n_mulm]
        or kfwd[n_mulm] != {n_ls}
        or krev[n_ls] != {n_mulm}
        or kfwd[n_ls] != {n_zcc}
        or krev[n_zcc] != {n_ls}
        or kfwd[n_zcc] != {n_uefc}
        or krev[n_uefc] != {n_zcc}
        or kfwd[n_chol] != {n_done}
        or krev[n_done] != {n_chol}
        or kfwd[n_done]
    ):
        return 0

    fork_join_ok = (
        kfwd[n_uefc] == {n_hinc, n_qfrc}
        and krev[n_hinc] == {n_uefc}
        and kfwd[n_hinc] == {n_chol}
        and krev[n_qfrc] == {n_uefc}
        and kfwd[n_qfrc] == {n_zgd}
        and krev[n_zgd] == {n_qfrc}
        and kfwd[n_zgd] == {n_grad}
        and krev[n_grad] == {n_zgd}
        and kfwd[n_grad] == {n_chol}
        and krev[n_chol] == {n_hinc, n_grad}
    )
    seq_grad_first_ok = (
        kfwd[n_uefc] == {n_qfrc}
        and krev[n_qfrc] == {n_uefc}
        and kfwd[n_qfrc] == {n_zgd}
        and krev[n_zgd] == {n_qfrc}
        and kfwd[n_zgd] == {n_grad}
        and krev[n_grad] == {n_zgd}
        and kfwd[n_grad] == {n_hinc}
        and krev[n_hinc] == {n_grad}
        and kfwd[n_hinc] == {n_chol}
        and krev[n_chol] == {n_hinc}
    )
    seq_hinc_first_ok = (
        kfwd[n_uefc] == {n_hinc}
        and krev[n_hinc] == {n_uefc}
        and kfwd[n_hinc] == {n_qfrc}
        and krev[n_qfrc] == {n_hinc}
        and kfwd[n_qfrc] == {n_zgd}
        and krev[n_zgd] == {n_qfrc}
        and kfwd[n_zgd] == {n_grad}
        and krev[n_grad] == {n_zgd}
        and kfwd[n_grad] == {n_chol}
        and krev[n_chol] == {n_grad}
    )
    if not (fork_join_ok or seq_grad_first_ok or seq_hinc_first_ok):
        return 0

    assert (
        k_mulm.meta and k_ls.meta and k_zcc.meta and k_uefc.meta and k_hinc.meta
        and k_qfrc.meta and k_zgd.meta and k_grad.meta and k_chol.meta and k_done.meta
    )
    m_mulm = k_mulm.meta.info
    m_ls = k_ls.meta.info.get("persistent")
    m_zcc = k_zcc.meta.info
    m_uefc = k_uefc.meta.info
    m_hinc = k_hinc.meta.info
    m_qfrc = k_qfrc.meta.info
    m_zgd = k_zgd.meta.info
    m_grad = k_grad.meta.info
    m_chol = k_chol.meta.info
    m_done = k_done.meta.info

    if not isinstance(m_ls, dict):
        return 0
    if not (m_ls.get("fuse_jv") and not m_ls.get("is_sparse") and m_ls.get("incremental") and not m_ls.get("is_elliptic")):
        return 0
    if m_mulm.get("skip_idx") is None:
        return 0
    if not m_zgd.get("stable_fast") or not m_grad.get("stable_fast") or int(m_qfrc["changed_idx"]) < 0:
        return 0

    lb_mulm = _read_launch_bounds(k_mulm.kernel_params, 2)
    lb_ls = _read_launch_bounds(k_ls.kernel_params, 2)
    lb_zcc = _read_launch_bounds(k_zcc.kernel_params, 1)
    lb_uefc = _read_launch_bounds(k_uefc.kernel_params, 2)
    lb_hinc = _read_launch_bounds(k_hinc.kernel_params, 2)
    lb_qfrc = _read_launch_bounds(k_qfrc.kernel_params, 2)
    lb_zgd = _read_launch_bounds(k_zgd.kernel_params, 1)
    lb_grad = _read_launch_bounds(k_grad.kernel_params, 2)
    lb_chol = _read_launch_bounds(k_chol.kernel_params, 1)
    lb_done = _read_launch_bounds(k_done.kernel_params, 1)
    if any(lb is None for lb in (lb_mulm, lb_ls, lb_zcc, lb_uefc, lb_hinc, lb_qfrc, lb_zgd, lb_grad, lb_chol, lb_done)):
        return 0

    nworld = int(lb_mulm.shape[0])
    nv = int(lb_mulm.shape[1])
    if nworld < 64 or not (0 < nv <= 48):
        return 0
    if (
        int(lb_ls.shape[0]) != nworld
        or int(lb_zcc.shape[0]) != nworld
        or int(lb_uefc.shape[0]) != nworld
        or int(lb_hinc.shape[0]) != nworld
        or int(lb_qfrc.shape[0]) != nworld
        or int(lb_qfrc.shape[1]) != nv
        or int(lb_zgd.shape[0]) != nworld
        or int(lb_grad.shape[0]) != nworld
        or int(lb_grad.shape[1]) != nv
        or int(lb_chol.shape[0]) not in (nworld, nworld * 32)
        or int(lb_done.shape[0]) != nworld
    ):
        return 0

    nv_ls = _read_scalar_i32(k_ls.kernel_params, int(m_ls["nv_idx"]))
    nv_h = _read_scalar_i32(k_hinc.kernel_params, int(m_hinc["nv_idx"]))
    if nv_ls != nv or nv_h != nv:
        return 0

    tile_size = int(m_chol["tile_size"])
    if not (2 <= tile_size <= 48) or tile_size < nv:
        return 0

    opt_iters = _read_scalar_i32(k_done.kernel_params, int(m_done["iters_idx"]))
    if opt_iters is None or opt_iters <= 0:
        return 0
    njmax1 = _read_scalar_i32(k_ls.kernel_params, int(m_ls["njmax_idx"]))
    njmax_u = _read_scalar_i32(k_uefc.kernel_params, int(m_uefc["njmax_idx"]))
    njmax_q = _read_scalar_i32(k_qfrc.kernel_params, int(m_qfrc["njmax_idx"]))
    if njmax1 is None or njmax1 <= 0 or njmax1 != njmax_u or njmax1 != njmax_q:
        return 0
    if int(m_uefc["STATE_QUADRATIC"]) != int(m_hinc["active_value"]):
        return 0

    def _rd(kinfo: _KernelNodeInfo, idx: int) -> array_t | None:
        d = _read_array_desc(kinfo.kernel_params, idx)
        if d is None or not int(d.data):
            return None
        return d

    def _same(a: array_t | None, b: array_t | None, ndim: int) -> bool:
        return a is not None and b is not None and _array_sig(a, ndim) == _array_sig(b, ndim)

    d_rowadr_m = _rd(k_mulm, int(m_mulm["rowadr_idx"]))
    d_entry_m = _rd(k_mulm, int(m_mulm["entry_idx"]))
    d_M = _rd(k_mulm, int(m_mulm["m_idx"]))
    d_search0 = _rd(k_mulm, int(m_mulm["vec_idx"]))
    d_mv0 = _rd(k_mulm, int(m_mulm["res_idx"]))
    d_done0 = _rd(k_mulm, int(m_mulm["skip_idx"]))

    d_tol1 = _rd(k_ls, int(m_ls["tol_idx"]))
    d_ls_tol = _rd(k_ls, int(m_ls["ls_tol_idx"]))
    d_ne1 = _rd(k_ls, int(m_ls["ne_idx"]))
    d_nf1 = _rd(k_ls, int(m_ls["nf_idx"]))
    d_nefc1 = _rd(k_ls, int(m_ls["nefc_idx"]))
    d_qs1 = _rd(k_ls, int(m_ls["qfrc_smooth_idx"]))
    d_J1 = _rd(k_ls, int(m_ls["j_idx"]))
    d_D1 = _rd(k_ls, int(m_ls["d_idx"]))
    d_floss1 = _rd(k_ls, int(m_ls["floss_idx"]))
    d_scale1 = _rd(k_ls, int(m_ls["scale_idx"]))
    d_su1 = _rd(k_ls, int(m_ls["search_unchanged_idx"]))
    d_ja_in1 = _rd(k_ls, int(m_ls["jaref_in_idx"]))
    d_ja_out1 = _rd(k_ls, int(m_ls["jaref_out_idx"]))
    d_search1 = _rd(k_ls, int(m_ls["search_idx"]))
    d_sdot1 = _rd(k_ls, int(m_ls["sdot_idx"]))
    d_mv1 = _rd(k_ls, int(m_ls["mv_idx"]))
    d_jv_in1 = _rd(k_ls, int(m_ls["jv_in_idx"]))
    d_jv_out1 = _rd(k_ls, int(m_ls["jv_out_idx"]))
    d_done1 = _rd(k_ls, int(m_ls["done_idx"]))
    d_qacc = _rd(k_ls, int(m_ls["qacc_idx"]))
    d_Ma1 = _rd(k_ls, int(m_ls["ma_idx"]))
    d_ov1 = _rd(k_ls, int(m_ls["overflow_idx"]))
    d_imp1 = _rd(k_ls, int(m_ls["imp_idx"]))
    d_alpha1 = _rd(k_ls, int(m_ls["alpha_idx"]))
    d_exh1 = _rd(k_ls, int(m_ls["ls_exh_idx"]))

    d_zcc0 = _rd(k_zcc, int(m_zcc["arr0_idx"]))
    d_zcc1 = _rd(k_zcc, int(m_zcc["arr1_idx"]))

    d_ne_u = _rd(k_uefc, int(m_uefc["ne_idx"]))
    d_nf_u = _rd(k_uefc, int(m_uefc["nf_idx"]))
    d_nefc_u = _rd(k_uefc, int(m_uefc["nefc_idx"]))
    d_D_u = _rd(k_uefc, int(m_uefc["d_idx"]))
    d_floss_u = _rd(k_uefc, int(m_uefc["floss_idx"]))
    d_ja_u = _rd(k_uefc, int(m_uefc["jaref_idx"]))
    d_exh_u = _rd(k_uefc, int(m_uefc["ls_exh_idx"]))
    d_done_u = _rd(k_uefc, int(m_uefc["done_idx"]))
    d_force = _rd(k_uefc, int(m_uefc["force_idx"]))
    d_state_u = _rd(k_uefc, int(m_uefc["state_idx"]))
    d_qids_u = _rd(k_uefc, int(m_uefc["qids_idx"]))
    d_qcnt_u = _rd(k_uefc, int(m_uefc["qcnt_idx"]))
    d_scnt_u = _rd(k_uefc, int(m_uefc["scnt_idx"]))

    d_J_h = _rd(k_hinc, int(m_hinc["j_idx"]))
    d_D_h = _rd(k_hinc, int(m_hinc["d_idx"]))
    d_state_h = _rd(k_hinc, int(m_hinc["state_idx"]))
    d_qids_h = _rd(k_hinc, int(m_hinc["qids_idx"]))
    d_qcnt_h = _rd(k_hinc, int(m_hinc["qcnt_idx"]))
    d_H_h = _rd(k_hinc, int(m_hinc["h_idx"]))

    d_nefc_q = _rd(k_qfrc, int(m_qfrc["nefc_idx"]))
    d_J_q = _rd(k_qfrc, int(m_qfrc["j_idx"]))
    d_force_q = _rd(k_qfrc, int(m_qfrc["force_idx"]))
    d_scnt_q = _rd(k_qfrc, int(m_qfrc["changed_idx"]))
    d_done_q = _rd(k_qfrc, int(m_qfrc["done_idx"]))
    d_qfrc = _rd(k_qfrc, int(m_qfrc["qfrc_idx"]))

    d_scnt_z = _rd(k_zgd, int(m_zgd["changed_idx"]))
    d_alpha_z = _rd(k_zgd, int(m_zgd["alpha_idx"]))
    d_done_z = _rd(k_zgd, int(m_zgd["done_idx"]))
    d_gdot_z = _rd(k_zgd, int(m_zgd["grad_dot_idx"]))
    d_ndec_z = _rd(k_zgd, int(m_zgd["ndec_idx"]))
    d_gscale = _rd(k_zgd, int(m_zgd["scale_idx"]))
    d_su_z = _rd(k_zgd, int(m_zgd["unchanged_idx"]))

    d_qs_g = _rd(k_grad, int(m_grad["smooth_idx"]))
    d_qfrc_g = _rd(k_grad, int(m_grad["qfrc_idx"]))
    d_Ma_g = _rd(k_grad, int(m_grad["ma_idx"]))
    d_scnt_g = _rd(k_grad, int(m_grad["changed_idx"]))
    d_done_g = _rd(k_grad, int(m_grad["done_idx"]))
    d_grad_g = _rd(k_grad, int(m_grad["grad_idx"]))
    d_gdot_g = _rd(k_grad, int(m_grad["grad_dot_idx"]))

    d_grad4 = _rd(k_chol, int(m_chol["grad_idx"]))
    d_H4 = _rd(k_chol, int(m_chol["h_idx"]))
    d_done4 = _rd(k_chol, int(m_chol["done_idx"]))
    d_search4 = _rd(k_chol, int(m_chol["search_idx"]))
    d_sdot4 = _rd(k_chol, int(m_chol["sdot_idx"]))
    d_ndec4 = _rd(k_chol, int(m_chol["ndec_idx"]))
    d_scnt4 = _rd(k_chol, int(m_chol["scnt_idx"])) if m_chol.get("skip_noflip") else d_scnt_u

    d_tol5 = _rd(k_done, int(m_done["tol_idx"]))
    d_scale5 = _rd(k_done, int(m_done["scale_idx"]))
    d_gdot5 = _rd(k_done, int(m_done["grad_dot_idx"]))
    d_ndec5 = _rd(k_done, int(m_done["ndec_idx"]))
    d_imp5 = _rd(k_done, int(m_done["imp_idx"]))
    d_alpha5 = _rd(k_done, int(m_done["alpha_idx"]))
    d_done_in5 = _rd(k_done, int(m_done["done_in_idx"]))
    d_done_out5 = _rd(k_done, int(m_done["done_out_idx"]))
    d_niter = _rd(k_done, int(m_done["niter_idx"]))
    d_ov5 = _rd(k_done, int(m_done["overflow_idx"]))
    d_nsolving = _rd(k_done, int(m_done["nsolving_idx"]))

    zcc_matches = (
        (_same(d_zcc0, d_qcnt_u, 1) and _same(d_zcc1, d_scnt_u, 1))
        or (_same(d_zcc0, d_scnt_u, 1) and _same(d_zcc1, d_qcnt_u, 1))
    )
    if not (
        zcc_matches
        and (_same(d_done0, d_su1, 1) or _same(d_done0, d_done1, 1))
        and _same(d_done1, d_done_u, 1)
        and _same(d_done1, d_done_q, 1)
        and _same(d_done1, d_done_z, 1)
        and _same(d_done1, d_done_g, 1)
        and _same(d_done1, d_done4, 1)
        and _same(d_done1, d_done_in5, 1)
        and _same(d_done1, d_done_out5, 1)
        and _same(d_search0, d_search1, 2)
        and _same(d_search0, d_search4, 2)
        and _same(d_mv0, d_mv1, 2)
        and _same(d_ja_in1, d_ja_out1, 2)
        and _same(d_ja_in1, d_ja_u, 2)
        and _same(d_jv_in1, d_jv_out1, 2)
        and _same(d_qs1, d_qs_g, 2)
        and _same(d_Ma1, d_Ma_g, 2)
        and _same(d_ne1, d_ne_u, 1)
        and _same(d_nf1, d_nf_u, 1)
        and _same(d_nefc1, d_nefc_u, 1)
        and _same(d_nefc1, d_nefc_q, 1)
        and _same(d_J1, d_J_h, 3)
        and _same(d_J1, d_J_q, 3)
        and _same(d_D1, d_D_u, 2)
        and _same(d_D1, d_D_h, 2)
        and _same(d_floss1, d_floss_u, 2)
        and _same(d_exh1, d_exh_u, 1)
        and _same(d_alpha1, d_alpha_z, 1)
        and _same(d_alpha1, d_alpha5, 1)
        and _same(d_su1, d_su_z, 1)
        and _same(d_force, d_force_q, 2)
        and _same(d_qfrc, d_qfrc_g, 2)
        and _same(d_qids_u, d_qids_h, 2)
        and _same(d_qcnt_u, d_qcnt_h, 1)
        and _same(d_scnt_u, d_scnt_q, 1)
        and _same(d_scnt_u, d_scnt_z, 1)
        and _same(d_scnt_u, d_scnt_g, 1)
        and _same(d_scnt_u, d_scnt4, 1)
        and _same(d_state_u, d_state_h, 2)
        and _same(d_grad_g, d_grad4, 2)
        and _same(d_H_h, d_H4, 3)
        and _same(d_gdot_z, d_gdot_g, 1)
        and _same(d_gdot_z, d_gdot5, 1)
        and _same(d_ndec_z, d_ndec4, 1)
        and _same(d_ndec_z, d_ndec5, 1)
        and _same(d_sdot1, d_sdot4, 1)
        and _same(d_scale1, d_scale5, 1)
        and _same(d_tol1, d_tol5, 1)
        and _same(d_imp1, d_imp5, 1)
        and _same(d_ov1, d_ov5, 1)
    ):
        return 0
    if any(
        d is None
        for d in (
            d_rowadr_m, d_entry_m, d_M, d_ls_tol, d_qacc, d_qfrc, d_force, d_gscale, d_niter, d_nsolving
        )
    ):
        return 0

    for d in (d_done1, d_su1, d_exh1):
        if int(d.strides[0]) != 1:
            return 0
    for d in (
        d_rowadr_m, d_tol1, d_ls_tol, d_ne1, d_nf1, d_nefc1, d_scale1, d_sdot1,
        d_ov1, d_imp1, d_alpha1, d_qcnt_u, d_scnt_u, d_gdot_z, d_ndec_z, d_gscale, d_niter, d_nsolving,
    ):
        if int(d.strides[0]) != 4:
            return 0
    if int(d_entry_m.strides[0]) != 8:
        return 0
    for d in (
        d_M, d_qs1, d_D1, d_floss1, d_ja_in1, d_search0,
        d_mv0, d_jv_in1, d_qacc, d_Ma1, d_qfrc, d_force, d_state_u, d_qids_u, d_grad_g,
    ):
        if int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0:
            return 0
    if int(d_J1.shape[2]) < nv or int(d_J1.strides[2]) != 4 or (int(d_J1.strides[1]) & 3) != 0 or (int(d_J1.strides[0]) & 3) != 0:
        return 0
    if int(d_H_h.strides[2]) != 4 or (int(d_H_h.strides[1]) & 3) != 0 or (int(d_H_h.strides[0]) & 3) != 0:
        return 0
    if int(d_tol1.shape[0]) <= 0 or int(d_ls_tol.shape[0]) <= 0:
        return 0

    spans_check = [
        _desc_byte_span(d_H_h, 3, 4),
        _desc_byte_span(d_qfrc, 2, 4),
        _desc_byte_span(d_grad_g, 2, 4),
        _desc_byte_span(d_search0, 2, 4),
        _desc_byte_span(d_mv0, 2, 4),
        _desc_byte_span(d_ja_in1, 2, 4),
        _desc_byte_span(d_jv_in1, 2, 4),
        _desc_byte_span(d_Ma1, 2, 4),
        _desc_byte_span(d_qacc, 2, 4),
        _desc_byte_span(d_force, 2, 4),
        _desc_byte_span(d_state_u, 2, 4),
        _desc_byte_span(d_qids_u, 2, 4),
        _desc_byte_span(d_M, 2, 4),
        _desc_byte_span(d_J1, 3, 4),
        _desc_byte_span(d_D1, 2, 4),
        _desc_byte_span(d_qs1, 2, 4),
    ]
    if any(s is None for s in spans_check):
        return 0
    for i in range(len(spans_check)):
        s1, n1 = spans_check[i]  # type: ignore[misc]
        for j in range(i + 1, len(spans_check)):
            s2, n2 = spans_check[j]  # type: ignore[misc]
            if n1 > 0 and n2 > 0 and _ranges_overlap(s1, n1, s2, n2):
                return 0

    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        PersistentSolveArgs,
        get_or_compile_persistent_solver,
    )

    always_rc = njmax1 <= 128
    do_fuse_init = False
    if (
        isinstance(init_fuse, dict)
        and not init_fuse["is_ell"]
        and init_fuse["nworld"] == nworld
        and init_fuse["nv"] == nv
        and init_fuse["tile_size"] == tile_size
        and init_fuse["njmax"] == njmax1
        and init_fuse["upper"] == bool(m_chol["upper"])
        and _same(init_fuse["d_rowadr_m"], d_rowadr_m, 1)
        and _same(init_fuse["d_entry_m"], d_entry_m, 1)
        and _same(init_fuse["d_M"], d_M, 2)
        and _same(init_fuse["d_ne"], d_ne1, 1)
        and _same(init_fuse["d_nf"], d_nf1, 1)
        and _same(init_fuse["d_nefc"], d_nefc1, 1)
        and _same(init_fuse["d_qs"], d_qs1, 2)
        and _same(init_fuse["d_J"], d_J1, 3)
        and _same(init_fuse["d_D"], d_D1, 2)
        and _same(init_fuse["d_floss"], d_floss1, 2)
        and _same(init_fuse["d_qacc"], d_qacc, 2)
        and _same(init_fuse["d_done"], d_done1, 1)
        and _same(init_fuse["d_ja"], d_ja_in1, 2)
        and _same(init_fuse["d_Ma"], d_Ma1, 2)
        and _same(init_fuse["d_force"], d_force, 2)
        and _same(init_fuse["d_state"], d_state_u, 2)
        and _same(init_fuse["d_qfrc"], d_qfrc, 2)
        and _same(init_fuse["d_grad"], d_grad_g, 2)
        and _same(init_fuse["d_H"], d_H_h, 3)
        and _same(init_fuse["d_search"], d_search0, 2)
        and (not init_fuse.get("fill_nsolving_node") or init_fuse.get("fill_nsolving_dst") == int(d_nsolving.data))
    ):
        do_fuse_init = True

    half_wave = do_fuse_init and tile_size <= 16 and nv <= 16 and njmax1 <= 32
    if half_wave:
        rc_cap = 16 if njmax1 <= 16 else 32
    else:
        rc_cap = 32 if njmax1 <= 32 else (64 if njmax1 <= 64 else 128)

    fn_ptr = get_or_compile_persistent_solver(
        device,
        runtime,
        tile_size=tile_size,
        nv_const=nv,
        ls_iterations=int(m_ls["ls_iterations"]),
        upper=bool(m_chol["upper"]),
        skip_noflip=bool(m_chol["skip_noflip"]),
        st_sat=int(m_uefc["STATE_SATISFIED"]),
        st_quad=int(m_uefc["STATE_QUADRATIC"]),
        st_lneg=int(m_uefc["STATE_LINEARNEG"]),
        st_lpos=int(m_uefc["STATE_LINEARPOS"]),
        is_sparse=False,
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=do_fuse_init,
        subwave_size=16 if half_wave else 32,
    )
    if not fn_ptr:
        return 0

    args = PersistentSolveArgs(
        M_mulm_rowadr=int(d_rowadr_m.data),
        M_mulm_entry=int(d_entry_m.data),
        M_in=int(d_M.data),
        opt_tol=int(d_tol1.data),
        opt_ls_tol=int(d_ls_tol.data),
        ne_in=int(d_ne1.data),
        nf_in=int(d_nf1.data),
        nefc_in=int(d_nefc1.data),
        qfrc_smooth=int(d_qs1.data),
        efc_J_rownnz=0,
        efc_J_rowadr=0,
        efc_J_colind=0,
        efc_J=int(d_J1.data),
        efc_D=int(d_D1.data),
        efc_frictionloss=int(d_floss1.data),
        inertia_scale=int(d_scale1.data),
        search_unchanged=int(d_su1.data),
        Jaref=int(d_ja_in1.data),
        search=int(d_search0.data),
        search_dot=int(d_sdot1.data),
        mv=int(d_mv0.data),
        jv=int(d_jv_in1.data),
        done=int(d_done1.data),
        qacc=int(d_qacc.data),
        Ma=int(d_Ma1.data),
        overflow=int(d_ov1.data),
        improvement=int(d_imp1.data),
        alpha=int(d_alpha1.data),
        ls_exhausted=int(d_exh1.data),
        qfrc_constraint=int(d_qfrc.data),
        efc_force=int(d_force.data),
        efc_state=int(d_state_u.data),
        quad_changed_ids=int(d_qids_u.data),
        quad_changed_count=int(d_qcnt_u.data),
        state_changed_count=int(d_scnt_u.data),
        grad=int(d_grad_g.data),
        grad_dot=int(d_gdot_z.data),
        newton_decrement=int(d_ndec_z.data),
        grad_scale=int(d_gscale.data),
        H=int(d_H_h.data),
        solver_niter=int(d_niter.data),
        nsolving=int(d_nsolving.data),
        M_colind=int(init_fuse["d_m_colind"].data) if do_fuse_init else 0,
        M_hinit_i=int(init_fuse["d_m_hinit_i"].data) if do_fuse_init else 0,
        efc_aref=int(init_fuse["d_aref"].data) if do_fuse_init else 0,
        nworld=nworld,
        nv=nv,
        njmax=njmax1,
        opt_iterations=opt_iters,
        opt_tol_len=int(d_tol1.shape[0]),
        opt_ls_tol_len=int(d_ls_tol.shape[0]),
        overflow_ls_bit=int(m_ls["overflow_ls_bit"]),
        overflow_iter_bit=int(m_done["overflow_bit"]),
        h_shape1=int(d_H_h.shape[1]),
        h_shape2=int(d_H_h.shape[2]),
        j_flat_len=0,
        qids_cols=int(d_qids_u.shape[1]),
        s0_M=int(d_M.strides[0]) >> 2,
        s0_qfrc_smooth=int(d_qs1.strides[0]) >> 2,
        s0_rownnz=0,
        s0_rowadr=0,
        s0_colind=0,
        s0_J=int(d_J1.strides[0]) >> 2,
        s0_D=int(d_D1.strides[0]) >> 2,
        s0_floss=int(d_floss1.strides[0]) >> 2,
        s0_Jaref=int(d_ja_in1.strides[0]) >> 2,
        s0_search=int(d_search0.strides[0]) >> 2,
        s0_mv=int(d_mv0.strides[0]) >> 2,
        s0_jv=int(d_jv_in1.strides[0]) >> 2,
        s0_qacc=int(d_qacc.strides[0]) >> 2,
        s0_Ma=int(d_Ma1.strides[0]) >> 2,
        s0_qfrc_constraint=int(d_qfrc.strides[0]) >> 2,
        s0_efc_force=int(d_force.strides[0]) >> 2,
        s0_efc_state=int(d_state_u.strides[0]) >> 2,
        s0_qids=int(d_qids_u.strides[0]) >> 2,
        s0_grad=int(d_grad_g.strides[0]) >> 2,
        s0_H=int(d_H_h.strides[0]) >> 2,
        s1_H=int(d_H_h.strides[1]) >> 2,
        s1_J=int(d_J1.strides[1]) >> 2,
        nC=int(init_fuse["nC"]) if do_fuse_init else 0,
        s0_aref=(int(init_fuse["d_aref"].strides[0]) >> 2) if do_fuse_init else 0,
    )

    total_bytes = 16 + ctypes.sizeof(PersistentSolveArgs)
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(owner_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return 0
    arg_addr = int(host_buf) + 16
    ctypes.memmove(arg_addr, ctypes.byref(args), ctypes.sizeof(PersistentSolveArgs))
    ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

    worlds_per_wg = 8 if half_wave else 4
    grid_arr = (ctypes.c_uint32 * 3)((nworld + worlds_per_wg - 1) // worlds_per_wg, 1, 1)
    block_arr = (ctypes.c_uint32 * 3)(128, 1, 1)
    target_node = init_fuse["chain_nodes"][0] if do_fuse_init else n_mulm
    ret = int(
        core.wp_hip_graph_kernel_node_set_info(
            ctypes.c_void_p(target_node),
            ctypes.c_void_p(fn_ptr),
            grid_arr,
            block_arr,
            ctypes.c_uint32(0),
            ctypes.c_void_p(host_buf),
        )
    )
    if ret != ok_ret:
        return 0

    if do_fuse_init:
        for node_ptr in init_fuse["chain_nodes"][1:]:
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(owner_graph), ctypes.c_void_p(node_ptr))
        if init_fuse.get("fill_nsolving_node"):
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(owner_graph), ctypes.c_void_p(init_fuse["fill_nsolving_node"]))
        return 2

    for node_ptr in (n_ls, n_zcc, n_uefc, n_hinc, n_qfrc, n_zgd, n_grad, n_chol, n_done):
        core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(body_ptr), ctypes.c_void_p(node_ptr))
    return 1


def _plan_pass14_elliptic(
    core,
    device,
    runtime,
    owner_graph: int,
    body_ptr: int,
    body_nodes: list[int],
    body_edges: list[tuple[int, int]],
    body_kernels: dict[int, _KernelNodeInfo],
    ok_ret: int,
    init_fuse: dict[str, Any] | None = None,
) -> int:
    """Pass 14 (elliptic): fuse 9-node dense elliptic or 11-node sparse elliptic Newton
    solver loop body into a single persistent wave32-per-world HIP kernel.
    """
    is_sparse = len(body_kernels) == 11
    if len(body_kernels) not in (9, 11):
        return 0
    for n in body_nodes:
        if n not in body_kernels:
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(n))) != _NODE_TYPE_EVENT_RECORD:
                return 0

    fwd, rev = _build_adj(body_edges)
    starts = [n for n in body_nodes if len(rev.get(n, ())) == 0]
    if len(starts) != 1:
        return 0
    chain: list[int] = []
    cur = starts[0]
    seen: set[int] = set()
    while True:
        if cur in seen:
            return 0
        seen.add(cur)
        if cur in body_kernels:
            chain.append(cur)
        nxts = fwd.get(cur, ())
        if not nxts:
            break
        if len(nxts) != 1:
            return 0
        nxt = nxts[0]
        if len(rev.get(nxt, ())) != 1:
            return 0
        cur = nxt
    if len(seen) != len(body_nodes) or len(chain) != len(body_kernels):
        return 0

    ks = [body_kernels[n] for n in chain]

    def _ell_meta(ki: _KernelNodeInfo, role: str) -> dict[str, Any] | None:
        em = _ELLIPTIC_ROLE_REGISTRY.get(ki.func)
        if em is not None and em.role == role:
            return em.info
        if ki.meta is not None and ki.meta.role == role:
            return ki.meta.info
        return None

    k_mulm = ks[0]
    k_ls = ks[1]
    k_uefc = ks[2]
    m_mulm = _ell_meta(k_mulm, "mul_m_sparse")
    m_ls = _ell_meta(k_ls, "linesearch_iter_elliptic")
    m_uefc = _ell_meta(k_uefc, "update_efc_elliptic")
    if m_mulm is None or m_ls is None or m_uefc is None:
        return 0
    if bool(m_ls["is_sparse"]) != is_sparse:
        return 0
    if m_mulm.get("skip_idx") is None:
        return 0

    if not is_sparse:
        # 9-node Dense Elliptic:
        # 0:mul_m, 1:ls_ell, 2:uefc_ell, 3:qfrc_dense, 4:zero_grad_dot, 5:grad_2d, 6:jtdaj_dense, 7:chol, 8:solve_done
        k_qfrc, k_zgd, k_grad, k_h, k_chol, k_done = ks[3], ks[4], ks[5], ks[6], ks[7], ks[8]
        m_qfrc = _ell_meta(k_qfrc, "qfrc_dense")
        m_zgd = _ell_meta(k_zgd, "zero_grad_dot")
        m_grad = _ell_meta(k_grad, "grad_2d")
        m_h = _ell_meta(k_h, "jtdaj_dense_tiled")
        m_chol = _ell_meta(k_chol, "unblocked_chol_solve")
        m_done = _ell_meta(k_done, "solve_done")
        if any(x is None for x in (m_qfrc, m_zgd, m_grad, m_h, m_chol, m_done)):
            return 0
        if not m_h["is_elliptic"] or m_zgd.get("stable_fast") or m_grad.get("stable_fast"):
            return 0
        k_zero = k_fscat = k_hseed = None
        m_zero = m_fscat = m_hseed = None
    else:
        # 11-node Sparse Elliptic:
        # 0:mul_m, 1:ls_ell, 2:uefc_ell, 3:zero_2d, 4:force_scatter_lds, 5:zero_grad_dot, 6:grad_2d,
        # 7:h_seed, 8:jtdacj_sparse_elliptic, 9:chol, 10:solve_done
        k_zero, k_fscat, k_zgd, k_grad = ks[3], ks[4], ks[5], ks[6]
        k_hseed, k_h, k_chol, k_done = ks[7], ks[8], ks[9], ks[10]
        m_zero = _ell_meta(k_zero, "zero_2d")
        m_fscat = _ell_meta(k_fscat, "force_scatter_lds")
        m_zgd = _ell_meta(k_zgd, "zero_grad_dot")
        m_grad = _ell_meta(k_grad, "grad_2d")
        m_hseed = _ell_meta(k_hseed, "h_seed")
        m_h = _ell_meta(k_h, "jtdacj_sparse_elliptic")
        m_chol = _ell_meta(k_chol, "unblocked_chol_solve")
        m_done = _ell_meta(k_done, "solve_done")
        if any(x is None for x in (m_zero, m_fscat, m_zgd, m_grad, m_hseed, m_h, m_chol, m_done)):
            return 0
        if m_zgd.get("stable_fast") or m_grad.get("stable_fast"):
            return 0
        k_qfrc = None
        m_qfrc = None

    assert m_mulm and m_ls and m_uefc and m_zgd and m_grad and m_h and m_chol and m_done

    lb_mulm = _read_launch_bounds(k_mulm.kernel_params, 2)
    lb_ls = _read_launch_bounds(k_ls.kernel_params, 2)
    lb_uefc = _read_launch_bounds(k_uefc.kernel_params, 2)
    lb_zgd = _read_launch_bounds(k_zgd.kernel_params, 1)
    lb_grad = _read_launch_bounds(k_grad.kernel_params, 2)
    lb_chol = _read_launch_bounds(k_chol.kernel_params, 1)
    lb_done = _read_launch_bounds(k_done.kernel_params, 1)
    if any(lb is None for lb in (lb_mulm, lb_ls, lb_uefc, lb_zgd, lb_grad, lb_chol, lb_done)):
        return 0

    nworld = int(lb_mulm.shape[0])
    nv = int(lb_mulm.shape[1])
    if nworld < 64 or not (0 < nv <= 48):
        return 0
    if (
        int(lb_ls.shape[0]) != nworld
        or int(lb_uefc.shape[0]) != nworld
        or int(lb_zgd.shape[0]) != nworld
        or int(lb_grad.shape[0]) != nworld
        or int(lb_grad.shape[1]) != nv
        or int(lb_chol.shape[0]) not in (nworld, nworld * 32)
        or int(lb_done.shape[0]) != nworld
    ):
        return 0

    nv_ls = _read_scalar_i32(k_ls.kernel_params, int(m_ls["nv_idx"]))
    if nv_ls != nv:
        return 0

    tile_size = int(m_chol["tile_size"])
    if not (2 <= tile_size <= 48) or tile_size < nv:
        return 0

    opt_iters = _read_scalar_i32(k_done.kernel_params, int(m_done["iters_idx"]))
    if opt_iters is None or opt_iters <= 0:
        return 0
    njmax1 = _read_scalar_i32(k_ls.kernel_params, int(m_ls["njmax_idx"]))
    njmax_u = _read_scalar_i32(k_uefc.kernel_params, int(m_uefc["njmax_idx"]))
    if njmax1 is None or njmax1 <= 0 or njmax1 != njmax_u:
        return 0
    if int(m_ls["ct_elliptic"]) != int(m_uefc["ct_elliptic"]):
        return 0

    def _rd(kinfo: _KernelNodeInfo, idx: int) -> array_t | None:
        d = _read_array_desc(kinfo.kernel_params, idx)
        if d is None or not int(d.data):
            return None
        return d

    def _same(a: array_t | None, b: array_t | None, ndim: int) -> bool:
        return a is not None and b is not None and _array_sig(a, ndim) == _array_sig(b, ndim)

    # Read common descriptors
    d_rowadr_m = _rd(k_mulm, int(m_mulm["rowadr_idx"]))
    d_entry_m = _rd(k_mulm, int(m_mulm["entry_idx"]))
    d_M = _rd(k_mulm, int(m_mulm["m_idx"]))
    d_search0 = _rd(k_mulm, int(m_mulm["vec_idx"]))
    d_mv0 = _rd(k_mulm, int(m_mulm["res_idx"]))
    d_done0 = _rd(k_mulm, int(m_mulm["skip_idx"]))

    d_tol1 = _rd(k_ls, int(m_ls["tol_idx"]))
    d_ls_tol = _rd(k_ls, int(m_ls["ls_tol_idx"]))
    d_impratio = _rd(k_ls, int(m_ls["impratio_idx"]))
    d_ne1 = _rd(k_ls, int(m_ls["ne_idx"]))
    d_nf1 = _rd(k_ls, int(m_ls["nf_idx"]))
    d_nefc1 = _rd(k_ls, int(m_ls["nefc_idx"]))
    d_qs1 = _rd(k_ls, int(m_ls["qfrc_smooth_idx"]))
    d_cfric1 = _rd(k_ls, int(m_ls["contact_friction_idx"]))
    d_cdim1 = _rd(k_ls, int(m_ls["contact_dim_idx"]))
    d_cea1 = _rd(k_ls, int(m_ls["contact_efc_addr_idx"]))
    d_etype1 = _rd(k_ls, int(m_ls["efc_type_idx"]))
    d_eid1 = _rd(k_ls, int(m_ls["efc_id_idx"]))
    d_J1 = _rd(k_ls, int(m_ls["j_idx"]))
    d_D1 = _rd(k_ls, int(m_ls["d_idx"]))
    d_floss1 = _rd(k_ls, int(m_ls["floss_idx"]))
    d_nacon1 = _rd(k_ls, int(m_ls["nacon_idx"]))
    d_scale1 = _rd(k_ls, int(m_ls["scale_idx"]))
    d_ja_in1 = _rd(k_ls, int(m_ls["jaref_in_idx"]))
    d_ja_out1 = _rd(k_ls, int(m_ls["jaref_out_idx"]))
    d_search1 = _rd(k_ls, int(m_ls["search_idx"]))
    d_sdot1 = _rd(k_ls, int(m_ls["sdot_idx"]))
    d_mv1 = _rd(k_ls, int(m_ls["mv_idx"]))
    d_jv_in1 = _rd(k_ls, int(m_ls["jv_in_idx"]))
    d_jv_out1 = _rd(k_ls, int(m_ls["jv_out_idx"]))
    d_quad_in1 = _rd(k_ls, int(m_ls["quad_in_idx"]))
    d_quad_out1 = _rd(k_ls, int(m_ls["quad_out_idx"]))
    d_done1 = _rd(k_ls, int(m_ls["done_idx"]))
    d_qacc = _rd(k_ls, int(m_ls["qacc_idx"]))
    d_Ma1 = _rd(k_ls, int(m_ls["ma_idx"]))
    d_ov1 = _rd(k_ls, int(m_ls["overflow_idx"]))
    d_imp1 = _rd(k_ls, int(m_ls["imp_idx"]))
    d_alpha1 = _rd(k_ls, int(m_ls["alpha_idx"]))

    d_impratio_u = _rd(k_uefc, int(m_uefc["impratio_idx"]))
    d_ne_u = _rd(k_uefc, int(m_uefc["ne_idx"]))
    d_nf_u = _rd(k_uefc, int(m_uefc["nf_idx"]))
    d_nefc_u = _rd(k_uefc, int(m_uefc["nefc_idx"]))
    d_nacon_u = _rd(k_uefc, int(m_uefc["nacon_idx"]))
    d_etype_u = _rd(k_uefc, int(m_uefc["efc_type_idx"]))
    d_eid_u = _rd(k_uefc, int(m_uefc["efc_id_idx"]))
    d_cfric_u = _rd(k_uefc, int(m_uefc["contact_friction_idx"]))
    d_cdim_u = _rd(k_uefc, int(m_uefc["contact_dim_idx"]))
    d_cea_u = _rd(k_uefc, int(m_uefc["contact_efc_addr_idx"]))
    d_ja_u = _rd(k_uefc, int(m_uefc["jaref_idx"]))
    d_D_u = _rd(k_uefc, int(m_uefc["d_idx"]))
    d_floss_u = _rd(k_uefc, int(m_uefc["floss_idx"]))
    d_done_u = _rd(k_uefc, int(m_uefc["done_idx"]))
    d_force = _rd(k_uefc, int(m_uefc["force_idx"]))
    d_state = _rd(k_uefc, int(m_uefc["state_idx"]))

    d_done_z = _rd(k_zgd, int(m_zgd["done_idx"]))
    d_gdot_z = _rd(k_zgd, int(m_zgd["grad_dot_idx"]))
    d_ndec_z = _rd(k_zgd, int(m_zgd["ndec_idx"]))
    d_gscale = _rd(k_zgd, int(m_zgd["scale_idx"]))
    d_su_z = _rd(k_zgd, int(m_zgd["unchanged_idx"]))

    d_qs_g = _rd(k_grad, int(m_grad["smooth_idx"]))
    d_qfrc_g = _rd(k_grad, int(m_grad["qfrc_idx"]))
    d_Ma_g = _rd(k_grad, int(m_grad["ma_idx"]))
    d_done_g = _rd(k_grad, int(m_grad["done_idx"]))
    d_grad_g = _rd(k_grad, int(m_grad["grad_idx"]))
    d_gdot_g = _rd(k_grad, int(m_grad["grad_dot_idx"]))

    d_grad4 = _rd(k_chol, int(m_chol["grad_idx"]))
    d_H4 = _rd(k_chol, int(m_chol["h_idx"]))
    d_done4 = _rd(k_chol, int(m_chol["done_idx"]))
    d_search4 = _rd(k_chol, int(m_chol["search_idx"]))
    d_sdot4 = _rd(k_chol, int(m_chol["sdot_idx"]))
    d_ndec4 = _rd(k_chol, int(m_chol["ndec_idx"]))

    d_tol5 = _rd(k_done, int(m_done["tol_idx"]))
    d_scale5 = _rd(k_done, int(m_done["scale_idx"]))
    d_gdot5 = _rd(k_done, int(m_done["grad_dot_idx"]))
    d_ndec5 = _rd(k_done, int(m_done["ndec_idx"]))
    d_imp5 = _rd(k_done, int(m_done["imp_idx"]))
    d_alpha5 = _rd(k_done, int(m_done["alpha_idx"]))
    d_done_in5 = _rd(k_done, int(m_done["done_in_idx"]))
    d_done_out5 = _rd(k_done, int(m_done["done_out_idx"]))
    d_niter = _rd(k_done, int(m_done["niter_idx"]))
    d_ov5 = _rd(k_done, int(m_done["overflow_idx"]))
    d_nsolving = _rd(k_done, int(m_done["nsolving_idx"]))

    # Common cross-stage identity checks
    if not (
        _same(d_done0, d_done1, 1)
        and _same(d_done1, d_done_u, 1)
        and _same(d_done1, d_done_z, 1)
        and _same(d_done1, d_done_g, 1)
        and _same(d_done1, d_done4, 1)
        and _same(d_done1, d_done_in5, 1)
        and _same(d_done1, d_done_out5, 1)
        and _same(d_search0, d_search1, 2)
        and _same(d_search0, d_search4, 2)
        and _same(d_mv0, d_mv1, 2)
        and _same(d_ja_in1, d_ja_out1, 2)
        and _same(d_ja_in1, d_ja_u, 2)
        and _same(d_jv_in1, d_jv_out1, 2)
        and _same(d_quad_in1, d_quad_out1, 2)
        and _same(d_qs1, d_qs_g, 2)
        and _same(d_Ma1, d_Ma_g, 2)
        and _same(d_impratio, d_impratio_u, 1)
        and _same(d_ne1, d_ne_u, 1)
        and _same(d_nf1, d_nf_u, 1)
        and _same(d_nefc1, d_nefc_u, 1)
        and _same(d_nacon1, d_nacon_u, 1)
        and _same(d_etype1, d_etype_u, 2)
        and _same(d_eid1, d_eid_u, 2)
        and _same(d_cfric1, d_cfric_u, 1)
        and _same(d_cdim1, d_cdim_u, 1)
        and _same(d_cea1, d_cea_u, 2)
        and _same(d_D1, d_D_u, 2)
        and _same(d_floss1, d_floss_u, 2)
        and _same(d_alpha1, d_alpha5, 1)
        and _same(d_grad_g, d_grad4, 2)
        and _same(d_gdot_z, d_gdot_g, 1)
        and _same(d_gdot_z, d_gdot5, 1)
        and _same(d_ndec_z, d_ndec4, 1)
        and _same(d_ndec_z, d_ndec5, 1)
        and _same(d_sdot1, d_sdot4, 1)
        and _same(d_scale1, d_scale5, 1)
        and _same(d_tol1, d_tol5, 1)
        and _same(d_imp1, d_imp5, 1)
        and _same(d_ov1, d_ov5, 1)
    ):
        return 0
    if any(
        d is None
        for d in (
            d_rowadr_m, d_entry_m, d_M, d_ls_tol, d_qacc, d_qfrc_g, d_force, d_state,
            d_gscale, d_su_z, d_H4, d_niter, d_nsolving,
        )
    ):
        return 0

    # Branch-specific descriptor verification
    d_m_colind = d_m_hinit_i = None
    d_m_elemid = d_fricadr = None
    d_rownnz1 = d_rowadr1 = d_colind1 = None
    d_jtdaj_adr = d_jtdaj_nrow = d_jtdaj_nblock = None
    nC_val = 0
    max_condim = 6
    st_cone = int(m_uefc["st_cone"])
    st_quad = 1

    if not is_sparse:
        assert k_qfrc is not None and m_qfrc is not None
        nv_h = _read_scalar_i32(k_h.kernel_params, int(m_h["nv_idx"]))
        njmax_q = _read_scalar_i32(k_qfrc.kernel_params, int(m_qfrc["njmax_idx"]))
        if nv_h != nv or njmax_q != njmax1 or int(m_h["nv_pad_const"]) != tile_size:
            return 0
        d_nefc_q = _rd(k_qfrc, int(m_qfrc["nefc_idx"]))
        d_J_q = _rd(k_qfrc, int(m_qfrc["j_idx"]))
        d_force_q = _rd(k_qfrc, int(m_qfrc["force_idx"]))
        d_done_q = _rd(k_qfrc, int(m_qfrc["done_idx"]))
        d_qfrc_q = _rd(k_qfrc, int(m_qfrc["qfrc_idx"]))

        d_m_colind = _rd(k_h, int(m_h["m_colind_idx"]))
        d_m_hinit_i = _rd(k_h, int(m_h["m_hinit_i_idx"]))
        d_nefc_h = _rd(k_h, int(m_h["nefc_idx"]))
        d_M_h = _rd(k_h, int(m_h["m_idx"]))
        d_J_h = _rd(k_h, int(m_h["j_idx"]))
        d_D_h = _rd(k_h, int(m_h["d_idx"]))
        d_state_h = _rd(k_h, int(m_h["state_idx"]))
        d_done_h = _rd(k_h, int(m_h["done_idx"]))
        d_H_h = _rd(k_h, int(m_h["h_idx"]))

        if not (
            _same(d_nefc1, d_nefc_q, 1)
            and _same(d_J1, d_J_q, 3)
            and _same(d_force, d_force_q, 2)
            and _same(d_done1, d_done_q, 1)
            and _same(d_qfrc_g, d_qfrc_q, 2)
            and _same(d_nefc1, d_nefc_h, 1)
            and _same(d_M, d_M_h, 2)
            and _same(d_J1, d_J_h, 3)
            and _same(d_D1, d_D_h, 2)
            and _same(d_state, d_state_h, 2)
            and _same(d_done1, d_done_h, 1)
            and _same(d_H4, d_H_h, 3)
        ):
            return 0
        if d_m_colind is None or d_m_hinit_i is None:
            return 0
        if int(d_m_colind.strides[0]) != 4 or int(d_m_hinit_i.strides[0]) != 4:
            return 0
        if int(d_J1.shape[2]) < nv or int(d_J1.strides[2]) != 4 or (int(d_J1.strides[1]) & 3) != 0 or (int(d_J1.strides[0]) & 3) != 0:
            return 0
        nC_val = int(m_h["nC_const"])
    else:
        assert k_zero is not None and m_zero is not None and k_fscat is not None and m_fscat is not None
        assert k_hseed is not None and m_hseed is not None
        d_rownnz1 = _rd(k_ls, int(m_ls["rownnz_idx"]))
        d_rowadr1 = _rd(k_ls, int(m_ls["rowadr_idx"]))
        d_colind1 = _rd(k_ls, int(m_ls["colind_idx"]))
        d_qfrc_z = _rd(k_zero, int(m_zero["out_idx"]))
        d_qfrc_f = _rd(k_fscat, int(m_fscat["out_idx"]))
        d_done_f = _rd(k_fscat, int(m_fscat["done_idx"])) if int(m_fscat["done_idx"]) >= 0 else None

        nv_hs = _read_scalar_i32(k_hseed.kernel_params, int(m_hseed["nv_idx"]))
        if nv_hs != nv:
            return 0
        d_m_elemid = _rd(k_hseed, int(m_hseed["m_elemid_idx"]))
        d_nf_hs = _rd(k_hseed, int(m_hseed["nf_idx"]))
        d_M_hs = _rd(k_hseed, int(m_hseed["m_idx"]))
        d_D_hs = _rd(k_hseed, int(m_hseed["d_idx"]))
        d_state_hs = _rd(k_hseed, int(m_hseed["state_idx"]))
        d_fricadr = _rd(k_hseed, int(m_hseed["fric_id_idx"]))
        d_done_hs = _rd(k_hseed, int(m_hseed["done_idx"]))
        d_H_hs = _rd(k_hseed, int(m_hseed["h_idx"]))

        d_impratio_h = _rd(k_h, int(m_h["impratio_idx"]))
        d_cfric_h = _rd(k_h, int(m_h["contact_friction_idx"]))
        d_cdim_h = _rd(k_h, int(m_h["contact_dim_idx"]))
        d_eid_h = _rd(k_h, int(m_h["efc_id_idx"]))
        d_jtdaj_adr = _rd(k_h, int(m_h["adr_idx"]))
        d_jtdaj_nrow = _rd(k_h, int(m_h["nrow_idx"]))
        d_jtdaj_nblock = _rd(k_h, int(m_h["nblock_idx"]))
        d_rownnz_h = _rd(k_h, int(m_h["rownnz_idx"]))
        d_rowadr_h = _rd(k_h, int(m_h["rowadr_idx"]))
        d_colind_h = _rd(k_h, int(m_h["colind_idx"]))
        d_J_h = _rd(k_h, int(m_h["j_idx"]))
        d_D_h = _rd(k_h, int(m_h["d_idx"]))
        d_state_h = _rd(k_h, int(m_h["state_idx"]))
        d_ja_h = _rd(k_h, int(m_h["jaref_idx"]))
        d_done_h = _rd(k_h, int(m_h["done_idx"]))
        d_H_h = _rd(k_h, int(m_h["h_idx"]))

        if not (
            _same(d_qfrc_g, d_qfrc_z, 2)
            and _same(d_qfrc_g, d_qfrc_f, 2)
            and _same(d_done1, d_done_f, 1)
            and _same(d_nf1, d_nf_hs, 1)
            and _same(d_M, d_M_hs, 2)
            and _same(d_D1, d_D_hs, 2)
            and _same(d_state, d_state_hs, 2)
            and _same(d_done1, d_done_hs, 1)
            and _same(d_H4, d_H_hs, 3)
            and _same(d_impratio, d_impratio_h, 1)
            and _same(d_cfric1, d_cfric_h, 1)
            and _same(d_cdim1, d_cdim_h, 1)
            and _same(d_eid1, d_eid_h, 2)
            and _same(d_rownnz1, d_rownnz_h, 2)
            and _same(d_rowadr1, d_rowadr_h, 2)
            and _same(d_colind1, d_colind_h, 3)
            and _same(d_J1, d_J_h, 3)
            and _same(d_D1, d_D_h, 2)
            and _same(d_state, d_state_h, 2)
            and _same(d_ja_in1, d_ja_h, 2)
            and _same(d_done1, d_done_h, 1)
            and _same(d_H4, d_H_h, 3)
        ):
            return 0
        if any(d is None for d in (d_m_elemid, d_fricadr, d_jtdaj_adr, d_jtdaj_nrow, d_jtdaj_nblock)):
            return 0
        for d in (d_m_elemid, d_fricadr, d_rownnz1, d_rowadr1, d_jtdaj_adr, d_jtdaj_nrow):
            if int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0:
                return 0
        if int(d_jtdaj_nblock.strides[0]) != 4:
            return 0
        for d in (d_colind1, d_J1):
            if int(d.shape[1]) < 1 or int(d.strides[2]) != 4 or (int(d.strides[0]) & 3) != 0:
                return 0
        st_cone = int(m_h["st_cone"])
        st_quad = int(m_h["st_quad"])
        max_condim = int(m_h["max_condim"])

    # Verify strides of common arrays
    for d in (d_done1, d_su_z):
        if int(d.strides[0]) != 1:
            return 0
    for d in (
        d_rowadr_m, d_tol1, d_ls_tol, d_impratio, d_ne1, d_nf1, d_nefc1, d_cdim1, d_nacon1,
        d_scale1, d_sdot1, d_ov1, d_imp1, d_alpha1, d_gdot_z, d_ndec_z, d_gscale, d_niter, d_nsolving,
    ):
        if int(d.strides[0]) != 4:
            return 0
    if int(d_entry_m.strides[0]) != 8 or int(d_cfric1.strides[0]) != 20:
        return 0
    for d in (
        d_M, d_qs1, d_cea1, d_etype1, d_eid1, d_D1, d_floss1, d_ja_in1, d_search0,
        d_mv0, d_jv_in1, d_qacc, d_Ma1, d_qfrc_g, d_force, d_state, d_grad_g,
    ):
        if int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0:
            return 0
    if int(d_quad_in1.strides[1]) != 12 or (int(d_quad_in1.strides[0]) & 3) != 0:
        return 0
    if int(d_H4.strides[2]) != 4 or (int(d_H4.strides[1]) & 3) != 0 or (int(d_H4.strides[0]) & 3) != 0:
        return 0
    if int(d_tol1.shape[0]) <= 0 or int(d_ls_tol.shape[0]) <= 0 or int(d_impratio.shape[0]) <= 0:
        return 0

    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        PersistentEllipticSolveArgs,
        get_or_compile_persistent_elliptic_solver,
    )

    always_rc = njmax1 <= 128
    rc_cap = 64 if njmax1 <= 64 else 128
    do_fuse_init = False
    if (
        isinstance(init_fuse, dict)
        and not is_sparse
        and init_fuse["is_ell"]
        and init_fuse["nworld"] == nworld
        and init_fuse["nv"] == nv
        and init_fuse["tile_size"] == tile_size
        and init_fuse["njmax"] == njmax1
        and init_fuse["upper"] == bool(m_chol["upper"])
        and init_fuse["nC"] == int(m_h["nC_const"])
        and _same(init_fuse["d_rowadr_m"], d_rowadr_m, 1)
        and _same(init_fuse["d_entry_m"], d_entry_m, 1)
        and _same(init_fuse["d_M"], d_M, 2)
        and _same(init_fuse["d_m_colind"], d_m_colind, 1)
        and _same(init_fuse["d_m_hinit_i"], d_m_hinit_i, 1)
        and _same(init_fuse["d_ne"], d_ne1, 1)
        and _same(init_fuse["d_nf"], d_nf1, 1)
        and _same(init_fuse["d_nefc"], d_nefc1, 1)
        and _same(init_fuse["d_qs"], d_qs1, 2)
        and _same(init_fuse["d_J"], d_J1, 3)
        and _same(init_fuse["d_D"], d_D1, 2)
        and _same(init_fuse["d_floss"], d_floss1, 2)
        and _same(init_fuse["d_qacc"], d_qacc, 2)
        and _same(init_fuse["d_done"], d_done1, 1)
        and _same(init_fuse["d_ja"], d_ja_in1, 2)
        and _same(init_fuse["d_Ma"], d_Ma1, 2)
        and _same(init_fuse["d_force"], d_force, 2)
        and _same(init_fuse["d_state"], d_state, 2)
        and _same(init_fuse["d_qfrc"], d_qfrc_g, 2)
        and _same(init_fuse["d_grad"], d_grad_g, 2)
        and _same(init_fuse["d_H"], d_H4, 3)
        and _same(init_fuse["d_search"], d_search0, 2)
        and (not init_fuse.get("fill_nsolving_node") or init_fuse.get("fill_nsolving_dst") == int(d_nsolving.data))
    ):
        do_fuse_init = True

    fn_ptr = get_or_compile_persistent_elliptic_solver(
        device,
        runtime,
        tile_size=tile_size,
        nv_const=nv,
        ls_iterations=int(m_ls["ls_iterations"]),
        upper=bool(m_chol["upper"]),
        is_sparse=is_sparse,
        ct_elliptic=int(m_ls["ct_elliptic"]),
        st_sat=0,
        st_quad=st_quad,
        st_lneg=2,
        st_lpos=3,
        st_cone=st_cone,
        max_condim=max_condim,
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=do_fuse_init,
    )
    if not fn_ptr:
        return 0

    args = PersistentEllipticSolveArgs(
        M_mulm_rowadr=int(d_rowadr_m.data),
        M_mulm_entry=int(d_entry_m.data),
        M_in=int(d_M.data),
        M_colind=int(d_m_colind.data) if d_m_colind is not None else 0,
        M_hinit_i=int(d_m_hinit_i.data) if d_m_hinit_i is not None else 0,
        M_elemid=int(d_m_elemid.data) if d_m_elemid is not None else 0,
        dof_frictionadr=int(d_fricadr.data) if d_fricadr is not None else 0,
        opt_tol=int(d_tol1.data),
        opt_ls_tol=int(d_ls_tol.data),
        opt_impratio_invsqrt=int(d_impratio.data),
        ne_in=int(d_ne1.data),
        nf_in=int(d_nf1.data),
        nefc_in=int(d_nefc1.data),
        qfrc_smooth=int(d_qs1.data),
        contact_friction=int(d_cfric1.data),
        contact_dim=int(d_cdim1.data),
        contact_efc_addr=int(d_cea1.data),
        efc_type=int(d_etype1.data),
        efc_id=int(d_eid1.data),
        efc_jtdaj_adr=int(d_jtdaj_adr.data) if d_jtdaj_adr is not None else 0,
        efc_jtdaj_nrow=int(d_jtdaj_nrow.data) if d_jtdaj_nrow is not None else 0,
        efc_jtdaj_nblock=int(d_jtdaj_nblock.data) if d_jtdaj_nblock is not None else 0,
        efc_J_rownnz=int(d_rownnz1.data) if d_rownnz1 is not None else 0,
        efc_J_rowadr=int(d_rowadr1.data) if d_rowadr1 is not None else 0,
        efc_J_colind=int(d_colind1.data) if d_colind1 is not None else 0,
        efc_J=int(d_J1.data),
        efc_D=int(d_D1.data),
        efc_frictionloss=int(d_floss1.data),
        nacon_in=int(d_nacon1.data),
        inertia_scale=int(d_scale1.data),
        search_unchanged=int(d_su_z.data),
        Jaref=int(d_ja_in1.data),
        search=int(d_search0.data),
        search_dot=int(d_sdot1.data),
        mv=int(d_mv0.data),
        jv=int(d_jv_in1.data),
        quad=int(d_quad_in1.data),
        done=int(d_done1.data),
        qacc=int(d_qacc.data),
        Ma=int(d_Ma1.data),
        overflow=int(d_ov1.data),
        improvement=int(d_imp1.data),
        alpha=int(d_alpha1.data),
        qfrc_constraint=int(d_qfrc_g.data),
        efc_force=int(d_force.data),
        efc_state=int(d_state.data),
        grad=int(d_grad_g.data),
        grad_dot=int(d_gdot_z.data),
        newton_decrement=int(d_ndec_z.data),
        grad_scale=int(d_gscale.data),
        H=int(d_H4.data),
        solver_niter=int(d_niter.data),
        nsolving=int(d_nsolving.data),
        efc_aref=int(init_fuse["d_aref"].data) if do_fuse_init else 0,
        nworld=nworld,
        nv=nv,
        njmax=njmax1,
        nC=nC_val,
        opt_iterations=opt_iters,
        opt_tol_len=int(d_tol1.shape[0]),
        opt_ls_tol_len=int(d_ls_tol.shape[0]),
        opt_impratio_len=int(d_impratio.shape[0]),
        contact_dim_len=int(d_cdim1.shape[0]),
        overflow_ls_bit=int(m_ls["overflow_ls_bit"]),
        overflow_iter_bit=int(m_done["overflow_bit"]),
        h_shape1=int(d_H4.shape[1]),
        h_shape2=int(d_H4.shape[2]),
        s0_M=int(d_M.strides[0]) >> 2,
        s0_M_elemid=(int(d_m_elemid.strides[0]) >> 2) if d_m_elemid is not None else 0,
        s0_dof_frictionadr=(int(d_fricadr.strides[0]) >> 2) if d_fricadr is not None else 0,
        s0_qfrc_smooth=int(d_qs1.strides[0]) >> 2,
        s0_contact_efc_addr=int(d_cea1.strides[0]) >> 2,
        s0_efc_type=int(d_etype1.strides[0]) >> 2,
        s0_efc_id=int(d_eid1.strides[0]) >> 2,
        s0_jtdaj_adr=(int(d_jtdaj_adr.strides[0]) >> 2) if d_jtdaj_adr is not None else 0,
        s0_jtdaj_nrow=(int(d_jtdaj_nrow.strides[0]) >> 2) if d_jtdaj_nrow is not None else 0,
        s0_rownnz=(int(d_rownnz1.strides[0]) >> 2) if d_rownnz1 is not None else 0,
        s0_rowadr=(int(d_rowadr1.strides[0]) >> 2) if d_rowadr1 is not None else 0,
        s0_colind=(int(d_colind1.strides[0]) >> 2) if d_colind1 is not None else 0,
        s0_J=int(d_J1.strides[0]) >> 2,
        s1_J=(int(d_J1.strides[1]) >> 2) if not is_sparse else 0,
        s0_D=int(d_D1.strides[0]) >> 2,
        s0_floss=int(d_floss1.strides[0]) >> 2,
        s0_Jaref=int(d_ja_in1.strides[0]) >> 2,
        s0_search=int(d_search0.strides[0]) >> 2,
        s0_mv=int(d_mv0.strides[0]) >> 2,
        s0_jv=int(d_jv_in1.strides[0]) >> 2,
        s0_quad=int(d_quad_in1.strides[0]) >> 2,
        s0_qacc=int(d_qacc.strides[0]) >> 2,
        s0_Ma=int(d_Ma1.strides[0]) >> 2,
        s0_qfrc_constraint=int(d_qfrc_g.strides[0]) >> 2,
        s0_efc_force=int(d_force.strides[0]) >> 2,
        s0_efc_state=int(d_state.strides[0]) >> 2,
        s0_grad=int(d_grad_g.strides[0]) >> 2,
        s0_H=int(d_H4.strides[0]) >> 2,
        s1_H=int(d_H4.strides[1]) >> 2,
        s0_aref=(int(init_fuse["d_aref"].strides[0]) >> 2) if do_fuse_init else 0,
    )

    total_bytes = 16 + ctypes.sizeof(PersistentEllipticSolveArgs)
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(owner_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return 0
    arg_addr = int(host_buf) + 16
    ctypes.memmove(arg_addr, ctypes.byref(args), ctypes.sizeof(PersistentEllipticSolveArgs))
    ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

    grid_arr = (ctypes.c_uint32 * 3)((nworld + 3) // 4, 1, 1)
    block_arr = (ctypes.c_uint32 * 3)(128, 1, 1)
    target_node = init_fuse["chain_nodes"][0] if do_fuse_init else chain[0]
    ret = int(
        core.wp_hip_graph_kernel_node_set_info(
            ctypes.c_void_p(target_node),
            ctypes.c_void_p(fn_ptr),
            grid_arr,
            block_arr,
            ctypes.c_uint32(0),
            ctypes.c_void_p(host_buf),
        )
    )
    if ret != ok_ret:
        return 0

    if do_fuse_init:
        for node_ptr in init_fuse["chain_nodes"][1:]:
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(owner_graph), ctypes.c_void_p(node_ptr))
        if init_fuse.get("fill_nsolving_node"):
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(owner_graph), ctypes.c_void_p(init_fuse["fill_nsolving_node"]))
        return 2

    for node_ptr in chain[1:]:
        core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(body_ptr), ctypes.c_void_p(node_ptr))
    return 1


def _plan_pass14_elliptic_compact(
    core,
    device,
    runtime,
    owner_graph: int,
    body_ptr: int,
    body_nodes: list[int],
    body_edges: list[tuple[int, int]],
    body_kernels: dict[int, _KernelNodeInfo],
    ok_ret: int,
    parent_graph: int = 0,
    cond_node: int = 0,
) -> int:
    """Pass 14 (compact sparse elliptic, nv <= 64): fuse the 12-node compact sparse elliptic
    Newton solver loop body into a single persistent wave32-per-world (block_dim=64, 2 worlds/WG)
    HIP kernel with in-place LDS wave32 Cholesky over dynamic active DOFs (ncdof).
    """
    if len(body_kernels) != 12:
        return 0
    for n in body_nodes:
        if n not in body_kernels:
            nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(n)))
            if nt not in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_WAIT_EVENT):
                return 0

    def _ell_meta(ki: _KernelNodeInfo, role: str) -> dict[str, Any] | None:
        em = _ELLIPTIC_ROLE_REGISTRY.get(ki.func)
        if em is not None and em.role == role:
            return em.info
        if ki.meta is not None and ki.meta.role == role:
            return ki.meta.info
        return None

    fwd, rev = _build_adj(body_edges)

    def _next_k(n: int) -> list[int]:
        out: list[int] = []
        cur = n
        for _ in range(8):
            ss = fwd.get(cur, ())
            if not ss:
                return out
            if len(ss) == 1 and ss[0] not in body_kernels:
                cur = ss[0]
                continue
            return [s for s in ss if s in body_kernels]
        return out

    # Identify the 2 parallel start kernels (mul_jac_vec_sparse_compact & mul_m_sparse_compact)
    starts = [n for n in body_nodes if len(rev.get(n, ())) == 0 and n in body_kernels]
    if len(starts) != 2:
        return 0

    k_mjv = k_mulm = None
    m_mjv = m_mulm = None
    for sn in starts:
        ki = body_kernels[sn]
        mmj = _ell_meta(ki, "mul_jac_vec_sparse_compact")
        mmm = _ell_meta(ki, "mul_m_sparse_compact")
        if mmj is not None and k_mjv is None:
            k_mjv, m_mjv = ki, mmj
        elif mmm is not None and k_mulm is None:
            k_mulm, m_mulm = ki, mmm
    if k_mjv is None or k_mulm is None or m_mjv is None or m_mulm is None:
        return 0

    s_mjv = _next_k(k_mjv.node)
    s_mulm = _next_k(k_mulm.node)
    if len(s_mjv) != 1 or len(s_mulm) != 1 or s_mjv[0] != s_mulm[0]:
        return 0

    # Walk the remaining 10-kernel linear chain starting at k_ls
    tail: list[int] = []
    cur = s_mjv[0]
    seen = {k_mjv.node, k_mulm.node}
    while True:
        if cur in seen or cur not in body_kernels:
            return 0
        seen.add(cur)
        tail.append(cur)
        nxts = _next_k(cur)
        if not nxts:
            break
        if len(nxts) != 1:
            return 0
        cur = nxts[0]
    if len(tail) != 10:
        return 0

    k_ls, k_uefc, k_zero, k_fscat, k_zgd, k_grad, k_hseed, k_h, k_chol, k_done = (
        body_kernels[n] for n in tail
    )
    m_ls = _ell_meta(k_ls, "linesearch_iter_elliptic")
    m_uefc = _ell_meta(k_uefc, "update_efc_elliptic")
    m_zero = _ell_meta(k_zero, "zero_2d")
    m_fscat = _ell_meta(k_fscat, "force_scatter_lds")
    m_zgd = _ell_meta(k_zgd, "zero_grad_dot")
    m_grad = _ell_meta(k_grad, "grad_2d")
    m_hseed = _ell_meta(k_hseed, "h_seed_compact")
    m_h = _ell_meta(k_h, "jtdacj_sparse_elliptic")
    m_chol = _ell_meta(k_chol, "cholesky_blocked_compact")
    m_done = _ell_meta(k_done, "solve_done")
    if any(x is None for x in (m_ls, m_uefc, m_zero, m_fscat, m_zgd, m_grad, m_hseed, m_h, m_chol, m_done)):
        return 0
    assert m_ls and m_uefc and m_zero and m_fscat and m_zgd and m_grad and m_hseed and m_h and m_chol and m_done
    if int(m_ls["is_sparse"]) != 2 or int(m_h.get("dof_cdof_idx", -1)) < 0 or int(m_mjv.get("aref_idx", -1)) >= 0:
        return 0
    if m_zgd.get("stable_fast") or m_grad.get("stable_fast"):
        return 0

    lb_mulm = _read_launch_bounds(k_mulm.kernel_params, 2)
    lb_ls = _read_launch_bounds(k_ls.kernel_params, 2)
    lb_uefc = _read_launch_bounds(k_uefc.kernel_params, 2)
    lb_zgd = _read_launch_bounds(k_zgd.kernel_params, 1)
    lb_grad = _read_launch_bounds(k_grad.kernel_params, 2)
    lb_chol = _read_launch_bounds(k_chol.kernel_params, 1)
    lb_done = _read_launch_bounds(k_done.kernel_params, 1)
    if any(lb is None for lb in (lb_mulm, lb_ls, lb_uefc, lb_zgd, lb_grad, lb_chol, lb_done)):
        return 0

    nworld = int(lb_mulm.shape[0])
    nv = int(lb_mulm.shape[1])
    if nworld < 64 or not (0 < nv <= 64):
        return 0
    if (
        int(lb_ls.shape[0]) != nworld
        or int(lb_uefc.shape[0]) != nworld
        or int(lb_zgd.shape[0]) != nworld
        or int(lb_grad.shape[0]) != nworld
        or int(lb_grad.shape[1]) != nv
        or int(lb_chol.shape[0]) != nworld
        or int(lb_done.shape[0]) != nworld
    ):
        return 0

    nv_ls = _read_scalar_i32(k_ls.kernel_params, int(m_ls["nv_idx"]))
    nv_hs = _read_scalar_i32(k_hseed.kernel_params, int(m_hseed["nv_idx"]))
    if nv_ls != nv or nv_hs is None or nv_hs < nv:
        return 0

    opt_iters = _read_scalar_i32(k_done.kernel_params, int(m_done["iters_idx"]))
    njmax1 = _read_scalar_i32(k_ls.kernel_params, int(m_ls["njmax_idx"]))
    njmax_u = _read_scalar_i32(k_uefc.kernel_params, int(m_uefc["njmax_idx"]))
    njmax_mjv = _read_scalar_i32(k_mjv.kernel_params, int(m_mjv["njmax_idx"]))
    if (
        opt_iters is None or opt_iters <= 0
        or njmax1 is None or njmax1 <= 0
        or njmax1 != njmax_u or njmax1 != njmax_mjv
        or int(m_ls["ct_elliptic"]) != int(m_uefc["ct_elliptic"])
    ):
        return 0

    def _rd(kinfo: _KernelNodeInfo, idx: int) -> array_t | None:
        d = _read_array_desc(kinfo.kernel_params, idx)
        if d is None or not int(d.data):
            return None
        return d

    def _same(a: array_t | None, b: array_t | None, ndim: int) -> bool:
        return a is not None and b is not None and _array_sig(a, ndim) == _array_sig(b, ndim)

    # Read descriptors from all 12 stages
    d_nefc_mjv = _rd(k_mjv, int(m_mjv["nefc_idx"]))
    d_rownnz = _rd(k_mjv, int(m_mjv["rownnz_idx"]))
    d_rowadr = _rd(k_mjv, int(m_mjv["rowadr_idx"]))
    d_colind = _rd(k_mjv, int(m_mjv["colind_idx"]))
    d_J = _rd(k_mjv, int(m_mjv["j_idx"]))
    d_dof_cdof_mjv = _rd(k_mjv, int(m_mjv["dof_cdof_idx"]))
    d_search_mjv = _rd(k_mjv, int(m_mjv["vec_idx"]))
    d_done_mjv = _rd(k_mjv, int(m_mjv["skip_idx"]))
    d_jv_mjv = _rd(k_mjv, int(m_mjv["out_idx"]))

    d_rowadr_m = _rd(k_mulm, int(m_mulm["rowadr_idx"]))
    d_entry_m = _rd(k_mulm, int(m_mulm["entry_idx"]))
    d_M = _rd(k_mulm, int(m_mulm["m_idx"]))
    d_dof_cdof_m = _rd(k_mulm, int(m_mulm["dof_cdof_idx"]))
    d_cdof_dof_m = _rd(k_mulm, int(m_mulm["cdof_dof_idx"]))
    d_search0 = _rd(k_mulm, int(m_mulm["vec_idx"]))
    d_done0 = _rd(k_mulm, int(m_mulm["skip_idx"]))
    d_mv0 = _rd(k_mulm, int(m_mulm["res_idx"]))

    d_tol1 = _rd(k_ls, int(m_ls["tol_idx"]))
    d_ls_tol = _rd(k_ls, int(m_ls["ls_tol_idx"]))
    d_impratio = _rd(k_ls, int(m_ls["impratio_idx"]))
    d_ne1 = _rd(k_ls, int(m_ls["ne_idx"]))
    d_nf1 = _rd(k_ls, int(m_ls["nf_idx"]))
    d_nefc1 = _rd(k_ls, int(m_ls["nefc_idx"]))
    d_qs1 = _rd(k_ls, int(m_ls["qfrc_smooth_idx"]))
    d_cfric1 = _rd(k_ls, int(m_ls["contact_friction_idx"]))
    d_cdim1 = _rd(k_ls, int(m_ls["contact_dim_idx"]))
    d_cea1 = _rd(k_ls, int(m_ls["contact_efc_addr_idx"]))
    d_etype1 = _rd(k_ls, int(m_ls["efc_type_idx"]))
    d_eid1 = _rd(k_ls, int(m_ls["efc_id_idx"]))
    d_D1 = _rd(k_ls, int(m_ls["d_idx"]))
    d_floss1 = _rd(k_ls, int(m_ls["floss_idx"]))
    d_nacon1 = _rd(k_ls, int(m_ls["nacon_idx"]))
    d_scale1 = _rd(k_ls, int(m_ls["scale_idx"]))
    d_ja_in1 = _rd(k_ls, int(m_ls["jaref_in_idx"]))
    d_ja_out1 = _rd(k_ls, int(m_ls["jaref_out_idx"]))
    d_search1 = _rd(k_ls, int(m_ls["search_idx"]))
    d_sdot1 = _rd(k_ls, int(m_ls["sdot_idx"]))
    d_mv1 = _rd(k_ls, int(m_ls["mv_idx"]))
    d_jv_in1 = _rd(k_ls, int(m_ls["jv_in_idx"]))
    d_quad_in1 = _rd(k_ls, int(m_ls["quad_in_idx"]))
    d_quad_out1 = _rd(k_ls, int(m_ls["quad_out_idx"]))
    d_done1 = _rd(k_ls, int(m_ls["done_idx"]))
    d_qacc = _rd(k_ls, int(m_ls["qacc_idx"]))
    d_Ma1 = _rd(k_ls, int(m_ls["ma_idx"]))
    d_ov1 = _rd(k_ls, int(m_ls["overflow_idx"]))
    d_imp1 = _rd(k_ls, int(m_ls["imp_idx"]))
    d_alpha1 = _rd(k_ls, int(m_ls["alpha_idx"]))

    d_force = _rd(k_uefc, int(m_uefc["force_idx"]))
    d_state = _rd(k_uefc, int(m_uefc["state_idx"]))
    d_done_u = _rd(k_uefc, int(m_uefc["done_idx"]))
    d_ja_u = _rd(k_uefc, int(m_uefc["jaref_idx"]))

    d_qfrc_z = _rd(k_zero, int(m_zero["out_idx"]))
    d_qfrc_f = _rd(k_fscat, int(m_fscat["out_idx"]))
    d_done_z = _rd(k_zgd, int(m_zgd["done_idx"]))
    d_gdot_z = _rd(k_zgd, int(m_zgd["grad_dot_idx"]))
    d_ndec_z = _rd(k_zgd, int(m_zgd["ndec_idx"]))
    d_gscale = _rd(k_zgd, int(m_zgd["scale_idx"]))
    d_su_z = _rd(k_zgd, int(m_zgd["unchanged_idx"]))

    d_qs_g = _rd(k_grad, int(m_grad["smooth_idx"]))
    d_qfrc_g = _rd(k_grad, int(m_grad["qfrc_idx"]))
    d_Ma_g = _rd(k_grad, int(m_grad["ma_idx"]))
    d_done_g = _rd(k_grad, int(m_grad["done_idx"]))
    d_grad_g = _rd(k_grad, int(m_grad["grad_idx"]))
    d_gdot_g = _rd(k_grad, int(m_grad["grad_dot_idx"]))

    d_m_elemid = _rd(k_hseed, int(m_hseed["m_elemid_idx"]))
    d_nf_hs = _rd(k_hseed, int(m_hseed["nf_idx"]))
    d_M_hs = _rd(k_hseed, int(m_hseed["m_idx"]))
    d_D_hs = _rd(k_hseed, int(m_hseed["d_idx"]))
    d_state_hs = _rd(k_hseed, int(m_hseed["state_idx"]))
    d_fricadr = _rd(k_hseed, int(m_hseed["fricadr_idx"]))
    d_cdof_dof_hs = _rd(k_hseed, int(m_hseed["cdof_dof_idx"]))
    d_done_hs = _rd(k_hseed, int(m_hseed["done_idx"]))
    d_H_hs = _rd(k_hseed, int(m_hseed["h_idx"]))

    d_jtdaj_adr = _rd(k_h, int(m_h["adr_idx"]))
    d_jtdaj_nrow = _rd(k_h, int(m_h["nrow_idx"]))
    d_jtdaj_nblock = _rd(k_h, int(m_h["nblock_idx"]))
    d_rownnz_h = _rd(k_h, int(m_h["rownnz_idx"]))
    d_rowadr_h = _rd(k_h, int(m_h["rowadr_idx"]))
    d_colind_h = _rd(k_h, int(m_h["colind_idx"]))
    d_J_h = _rd(k_h, int(m_h["j_idx"]))
    d_dof_cdof_h = _rd(k_h, int(m_h["dof_cdof_idx"]))
    d_done_h = _rd(k_h, int(m_h["done_idx"]))
    d_H_h = _rd(k_h, int(m_h["h_idx"]))

    d_ncdof = _rd(k_chol, int(m_chol["ncdof_idx"]))
    d_done4 = _rd(k_chol, int(m_chol["done_idx"]))
    d_grad4 = _rd(k_chol, int(m_chol["grad_idx"]))
    d_H4 = _rd(k_chol, int(m_chol["h_idx"]))
    d_search4 = _rd(k_chol, int(m_chol["search_idx"]))
    d_sdot4 = _rd(k_chol, int(m_chol["sdot_idx"]))
    d_ndec4 = _rd(k_chol, int(m_chol["ndec_idx"]))

    d_tol5 = _rd(k_done, int(m_done["tol_idx"]))
    d_scale5 = _rd(k_done, int(m_done["scale_idx"]))
    d_gdot5 = _rd(k_done, int(m_done["grad_dot_idx"]))
    d_ndec5 = _rd(k_done, int(m_done["ndec_idx"]))
    d_imp5 = _rd(k_done, int(m_done["imp_idx"]))
    d_alpha5 = _rd(k_done, int(m_done["alpha_idx"]))
    d_done_in5 = _rd(k_done, int(m_done["done_in_idx"]))
    d_done_out5 = _rd(k_done, int(m_done["done_out_idx"]))
    d_niter = _rd(k_done, int(m_done["niter_idx"]))
    d_ov5 = _rd(k_done, int(m_done["overflow_idx"]))
    d_nsolving = _rd(k_done, int(m_done["nsolving_idx"]))

    req_descs = (
        d_nefc_mjv, d_rownnz, d_rowadr, d_colind, d_J, d_dof_cdof_mjv, d_search_mjv, d_done_mjv, d_jv_mjv,
        d_rowadr_m, d_entry_m, d_M, d_dof_cdof_m, d_cdof_dof_m, d_search0, d_done0, d_mv0,
        d_tol1, d_ls_tol, d_impratio, d_ne1, d_nf1, d_nefc1, d_qs1, d_cfric1, d_cdim1, d_cea1,
        d_etype1, d_eid1, d_D1, d_floss1, d_nacon1, d_scale1, d_ja_in1, d_ja_out1, d_search1,
        d_sdot1, d_mv1, d_jv_in1, d_quad_in1, d_quad_out1, d_done1, d_qacc, d_Ma1, d_ov1, d_imp1, d_alpha1,
        d_force, d_state, d_done_u, d_ja_u, d_qfrc_z, d_qfrc_f, d_done_z, d_gdot_z, d_ndec_z, d_gscale, d_su_z,
        d_qs_g, d_qfrc_g, d_Ma_g, d_done_g, d_grad_g, d_gdot_g,
        d_m_elemid, d_nf_hs, d_M_hs, d_D_hs, d_state_hs, d_fricadr, d_cdof_dof_hs, d_done_hs, d_H_hs,
        d_jtdaj_adr, d_jtdaj_nrow, d_jtdaj_nblock, d_rownnz_h, d_rowadr_h, d_colind_h, d_J_h, d_dof_cdof_h, d_done_h, d_H_h,
        d_ncdof, d_done4, d_grad4, d_H4, d_search4, d_sdot4, d_ndec4,
        d_tol5, d_scale5, d_gdot5, d_ndec5, d_imp5, d_alpha5, d_done_in5, d_done_out5, d_niter, d_ov5, d_nsolving,
    )
    if any(d is None for d in req_descs):
        return 0
    assert d_H4 and d_grad4 and d_search4 and d_grad_g and d_search0

    tile_size = int(d_H4.shape[1])
    if not (2 <= tile_size <= 64) or tile_size < nv or int(d_H4.shape[2]) != tile_size:
        return 0

    if not (
        _same(d_done0, d_done_mjv, 1)
        and _same(d_done0, d_done1, 1)
        and _same(d_done0, d_done_u, 1)
        and _same(d_done0, d_done_z, 1)
        and _same(d_done0, d_done_g, 1)
        and _same(d_done0, d_done_hs, 1)
        and _same(d_done0, d_done_h, 1)
        and _same(d_done0, d_done4, 1)
        and _same(d_done0, d_done_in5, 1)
        and _same(d_done0, d_done_out5, 1)
        and _same(d_search0, d_search_mjv, 2)
        and _same(d_search0, d_search1, 2)
        and int(d_search4.data) == int(d_search0.data)
        and int(d_grad4.data) == int(d_grad_g.data)
        and _same(d_mv0, d_mv1, 2)
        and _same(d_jv_mjv, d_jv_in1, 2)
        and _same(d_ja_in1, d_ja_out1, 2)
        and _same(d_ja_in1, d_ja_u, 2)
        and _same(d_quad_in1, d_quad_out1, 2)
        and _same(d_qs1, d_qs_g, 2)
        and _same(d_Ma1, d_Ma_g, 2)
        and _same(d_qfrc_g, d_qfrc_z, 2)
        and _same(d_qfrc_g, d_qfrc_f, 2)
        and _same(d_gdot_z, d_gdot_g, 1)
        and _same(d_gdot_z, d_gdot5, 1)
        and _same(d_ndec_z, d_ndec4, 1)
        and _same(d_ndec_z, d_ndec5, 1)
        and _same(d_sdot1, d_sdot4, 1)
        and _same(d_tol1, d_tol5, 1)
        and _same(d_scale1, d_scale5, 1)
        and _same(d_imp1, d_imp5, 1)
        and _same(d_alpha1, d_alpha5, 1)
        and _same(d_ov1, d_ov5, 1)
        and _same(d_nefc1, d_nefc_mjv, 1)
        and _same(d_nf1, d_nf_hs, 1)
        and _same(d_M, d_M_hs, 2)
        and _same(d_D1, d_D_hs, 2)
        and _same(d_state, d_state_hs, 2)
        and _same(d_H4, d_H_hs, 3)
        and _same(d_H4, d_H_h, 3)
        and _same(d_rownnz, d_rownnz_h, 2)
        and _same(d_rowadr, d_rowadr_h, 2)
        and _same(d_colind, d_colind_h, 3)
        and _same(d_J, d_J_h, 3)
        and _same(d_dof_cdof_m, d_dof_cdof_mjv, 2)
        and _same(d_dof_cdof_m, d_dof_cdof_h, 2)
        and _same(d_cdof_dof_m, d_cdof_dof_hs, 2)
    ):
        return 0

    # Stride checks
    for d in (
        d_rowadr_m, d_tol1, d_ls_tol, d_impratio, d_ne1, d_nf1, d_nefc1, d_cdim1, d_nacon1,
        d_scale1, d_sdot1, d_ov1, d_imp1, d_alpha1, d_gdot_z, d_ndec_z, d_gscale, d_niter,
        d_nsolving, d_jtdaj_nblock, d_ncdof,
    ):
        if int(d.strides[0]) != 4:
            return 0
    if int(d_entry_m.strides[0]) != 8 or int(d_cfric1.strides[0]) != 20:
        return 0
    for d in (
        d_M, d_qs1, d_cea1, d_etype1, d_eid1, d_D1, d_floss1, d_ja_in1, d_search0,
        d_mv0, d_jv_in1, d_qacc, d_Ma1, d_qfrc_g, d_force, d_state, d_grad_g,
        d_m_elemid, d_fricadr, d_jtdaj_adr, d_jtdaj_nrow, d_rownnz, d_rowadr,
        d_dof_cdof_m, d_cdof_dof_m,
    ):
        if int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0:
            return 0
    if int(d_quad_in1.strides[1]) != 12 or (int(d_quad_in1.strides[0]) & 3) != 0:
        return 0
    if int(d_colind.strides[2]) != 4 or (int(d_colind.strides[0]) & 3) != 0:
        return 0
    if int(d_J.strides[2]) != 4 or (int(d_J.strides[0]) & 3) != 0:
        return 0
    if int(d_H4.strides[2]) != 4 or (int(d_H4.strides[1]) & 3) != 0 or (int(d_H4.strides[0]) & 3) != 0:
        return 0

    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        PersistentEllipticSolveArgs,
        get_or_compile_persistent_elliptic_solver,
    )

    # Check if we can ALSO fuse the 10-node compact init chain in parent_graph right before cond_node!
    do_fuse_init = False
    init_chain_nodes: list[int] = []
    fill_nsolving_node = 0
    d_aref0 = None
    if (
        parent_graph
        and cond_node
        and os.environ.get("WARP_HIP_FUSED_INIT_SOLVE", "1") != "0"
        and os.environ.get("WARP_HIP_SOLVE_INIT_FUSION", "1") != "0"
    ):
        p_nodes = _get_graph_nodes(core, parent_graph)
        p_edges = _get_graph_edges(core, parent_graph)
        if p_nodes and p_edges is not None:
            p_fwd, p_rev = _build_adj(p_edges)
            p_kernels: dict[int, _KernelNodeInfo] = {}
            for pn in p_nodes:
                pki, _ = _inspect_kernel_node(core, pn)
                if pki is not None:
                    p_kernels[pn] = pki
            # Walk backwards from cond_node to collect the 10 init kernels (and optional nsolving.fill_(nworld))
            rev_k: list[_KernelNodeInfo] = []
            cur_p = cond_node
            nsolving_ptr = int(d_nsolving.data)
            for _ in range(32):
                ps = p_rev.get(cur_p, ())
                if len(ps) != 1:
                    break
                prv = ps[0]
                if len(p_fwd.get(prv, ())) != 1:
                    break
                nt_p = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(prv)))
                if nt_p in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_MEM_FREE):
                    cur_p = prv
                    continue
                if prv in p_kernels:
                    ki_p = p_kernels[prv]
                    if not rev_k and ki_p.meta is None and ki_p.grid == (1, 1, 1) and fill_nsolving_node == 0:
                        p0 = _read_param_ptr(ki_p.kernel_params, 0)
                        p1 = _read_param_ptr(ki_p.kernel_params, 1)
                        p2 = _read_param_ptr(ki_p.kernel_params, 2)
                        if (
                            p0 and p1 and p2
                            and int(ctypes.c_uint64.from_address(p0).value) == nsolving_ptr
                            and int(ctypes.c_int32.from_address(p1).value) == nworld
                            and int(ctypes.c_uint64.from_address(p2).value) == 1
                        ):
                            fill_nsolving_node = prv
                            cur_p = prv
                            continue
                        break
                    rev_k.append(ki_p)
                    cur_p = prv
                    if len(rev_k) == 10:
                        break
                    continue
                break
            if len(rev_k) == 10:
                ik = list(reversed(rev_k))
                im0 = _ell_meta(ik[0], "mul_jac_vec_sparse_compact")
                im1 = _ell_meta(ik[1], "mul_m_sparse_compact")
                im2 = _ell_meta(ik[2], "update_efc_elliptic")
                im3 = _ell_meta(ik[3], "zero_2d")
                im4 = _ell_meta(ik[4], "force_scatter_lds")
                im5 = _ell_meta(ik[5], "zero_grad_dot")
                im6 = _ell_meta(ik[6], "grad_2d")
                im7 = _ell_meta(ik[7], "h_seed_compact")
                im8 = _ell_meta(ik[8], "jtdacj_sparse_elliptic")
                im9 = _ell_meta(ik[9], "cholesky_blocked_compact")
                if all(x is not None for x in (im0, im1, im2, im3, im4, im5, im6, im7, im8, im9)):
                    assert im0 and im1 and im2 and im3 and im4 and im5 and im6 and im7 and im8 and im9
                    if int(im0.get("aref_idx", -1)) >= 0:
                        # Verify skip of ik[0] is provably zeroed by preceding hipMemset(0)
                        ms_node = 0
                        cp2 = ik[0].node
                        for _ in range(4):
                            ps2 = p_rev.get(cp2, ())
                            if len(ps2) != 1:
                                break
                            pn2 = ps2[0]
                            nt2 = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(pn2)))
                            if nt2 == _NODE_TYPE_MEMSET:
                                ms_node = pn2
                                break
                            if nt2 in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY):
                                cp2 = pn2
                                continue
                            break
                        ms_info = _get_hip_memset_node_info(ms_node) if ms_node else None
                        d_skip0 = _rd(ik[0], int(im0["skip_idx"]))
                        d_ar0 = _rd(ik[0], int(im0["aref_idx"]))
                        if (
                            ms_info is not None
                            and d_skip0 is not None
                            and d_ar0 is not None
                            and ms_info[2] == 0
                            and ms_info[0] <= int(d_skip0.data)
                            and ms_info[0] + ms_info[1] >= int(d_skip0.data) + int(d_skip0.shape[0])
                            and int(d_ar0.strides[1]) == 4
                            and (int(d_ar0.strides[0]) & 3) == 0
                            and _same(_rd(ik[0], int(im0["vec_idx"])), d_qacc, 2)
                            and _same(_rd(ik[0], int(im0["out_idx"])), d_ja_in1, 2)
                            and _same(_rd(ik[0], int(im0["j_idx"])), d_J, 3)
                            and _same(_rd(ik[0], int(im0["dof_cdof_idx"])), d_dof_cdof_m, 2)
                            and _same(_rd(ik[1], int(im1["m_idx"])), d_M, 2)
                            and _same(_rd(ik[1], int(im1["vec_idx"])), d_qacc, 2)
                            and _same(_rd(ik[1], int(im1["res_idx"])), d_Ma1, 2)
                            and _same(_rd(ik[1], int(im1["skip_idx"])), d_done1, 1)
                            and _same(_rd(ik[2], int(im2["force_idx"])), d_force, 2)
                            and _same(_rd(ik[2], int(im2["state_idx"])), d_state, 2)
                            and _same(_rd(ik[3], int(im3["out_idx"])), d_qfrc_g, 2)
                            and _same(_rd(ik[4], int(im4["out_idx"])), d_qfrc_g, 2)
                            and _same(_rd(ik[6], int(im6["grad_idx"])), d_grad_g, 2)
                            and _same(_rd(ik[7], int(im7["h_idx"])), d_H4, 3)
                            and _same(_rd(ik[8], int(im8["h_idx"])), d_H4, 3)
                            and _same(_rd(ik[9], int(im9["h_idx"])), d_H4, 3)
                            and _same(_rd(ik[9], int(im9["ncdof_idx"])), d_ncdof, 1)
                            and _rd(ik[9], int(im9["search_idx"])) is not None
                            and int(_rd(ik[9], int(im9["search_idx"])).data) == int(d_search0.data)  # type: ignore[union-attr]
                        ):
                            do_fuse_init = True
                            init_chain_nodes = [x.node for x in ik]
                            d_aref0 = d_ar0

    always_rc = njmax1 <= 128
    rc_cap = 64 if njmax1 <= 64 else 128
    fn_ptr = get_or_compile_persistent_elliptic_solver(
        device,
        runtime,
        tile_size=tile_size,
        nv_const=nv,
        ls_iterations=int(m_ls["ls_iterations"]),
        upper=True,
        is_sparse=True,
        ct_elliptic=int(m_ls["ct_elliptic"]),
        st_sat=0,
        st_quad=int(m_h["st_quad"]),
        st_lneg=2,
        st_lpos=3,
        st_cone=int(m_uefc["st_cone"]),
        max_condim=int(m_h["max_condim"]),
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=do_fuse_init,
        is_compact=True,
    )
    if not fn_ptr:
        return 0

    args = PersistentEllipticSolveArgs(
        M_mulm_rowadr=int(d_rowadr_m.data),
        M_mulm_entry=int(d_entry_m.data),
        M_in=int(d_M.data),
        M_colind=0,
        M_hinit_i=0,
        M_elemid=int(d_m_elemid.data),
        dof_frictionadr=int(d_fricadr.data),
        opt_tol=int(d_tol1.data),
        opt_ls_tol=int(d_ls_tol.data),
        opt_impratio_invsqrt=int(d_impratio.data),
        ne_in=int(d_ne1.data),
        nf_in=int(d_nf1.data),
        nefc_in=int(d_nefc1.data),
        qfrc_smooth=int(d_qs1.data),
        contact_friction=int(d_cfric1.data),
        contact_dim=int(d_cdim1.data),
        contact_efc_addr=int(d_cea1.data),
        efc_type=int(d_etype1.data),
        efc_id=int(d_eid1.data),
        efc_jtdaj_adr=int(d_jtdaj_adr.data),
        efc_jtdaj_nrow=int(d_jtdaj_nrow.data),
        efc_jtdaj_nblock=int(d_jtdaj_nblock.data),
        efc_J_rownnz=int(d_rownnz.data),
        efc_J_rowadr=int(d_rowadr.data),
        efc_J_colind=int(d_colind.data),
        efc_J=int(d_J.data),
        efc_D=int(d_D1.data),
        efc_frictionloss=int(d_floss1.data),
        nacon_in=int(d_nacon1.data),
        inertia_scale=int(d_scale1.data),
        search_unchanged=int(d_su_z.data),
        Jaref=int(d_ja_in1.data),
        search=int(d_search0.data),
        search_dot=int(d_sdot1.data),
        mv=int(d_mv0.data),
        jv=int(d_jv_in1.data),
        quad=int(d_quad_in1.data),
        done=int(d_done1.data),
        qacc=int(d_qacc.data),
        Ma=int(d_Ma1.data),
        overflow=int(d_ov1.data),
        improvement=int(d_imp1.data),
        alpha=int(d_alpha1.data),
        qfrc_constraint=int(d_qfrc_g.data),
        efc_force=int(d_force.data),
        efc_state=int(d_state.data),
        grad=int(d_grad_g.data),
        grad_dot=int(d_gdot_z.data),
        newton_decrement=int(d_ndec_z.data),
        grad_scale=int(d_gscale.data),
        H=int(d_H4.data),
        solver_niter=int(d_niter.data),
        nsolving=int(d_nsolving.data),
        efc_aref=int(d_aref0.data) if (do_fuse_init and d_aref0 is not None) else 0,
        dof_cdof=int(d_dof_cdof_m.data),
        cdof_dof=int(d_cdof_dof_m.data),
        ncdof_in=int(d_ncdof.data),
        nworld=nworld,
        nv=nv,
        njmax=njmax1,
        nC=0,
        opt_iterations=opt_iters,
        opt_tol_len=int(d_tol1.shape[0]),
        opt_ls_tol_len=int(d_ls_tol.shape[0]),
        opt_impratio_len=int(d_impratio.shape[0]),
        contact_dim_len=int(d_cdim1.shape[0]),
        overflow_ls_bit=int(m_ls["overflow_ls_bit"]),
        overflow_iter_bit=int(m_done["overflow_bit"]),
        h_shape1=int(d_H4.shape[1]),
        h_shape2=int(d_H4.shape[2]),
        s0_M=int(d_M.strides[0]) >> 2,
        s0_M_elemid=int(d_m_elemid.strides[0]) >> 2,
        s0_dof_frictionadr=int(d_fricadr.strides[0]) >> 2,
        s0_qfrc_smooth=int(d_qs1.strides[0]) >> 2,
        s0_contact_efc_addr=int(d_cea1.strides[0]) >> 2,
        s0_efc_type=int(d_etype1.strides[0]) >> 2,
        s0_efc_id=int(d_eid1.strides[0]) >> 2,
        s0_jtdaj_adr=int(d_jtdaj_adr.strides[0]) >> 2,
        s0_jtdaj_nrow=int(d_jtdaj_nrow.strides[0]) >> 2,
        s0_rownnz=int(d_rownnz.strides[0]) >> 2,
        s0_rowadr=int(d_rowadr.strides[0]) >> 2,
        s0_colind=int(d_colind.strides[0]) >> 2,
        s0_J=int(d_J.strides[0]) >> 2,
        s1_J=0,
        s0_D=int(d_D1.strides[0]) >> 2,
        s0_floss=int(d_floss1.strides[0]) >> 2,
        s0_Jaref=int(d_ja_in1.strides[0]) >> 2,
        s0_search=int(d_search0.strides[0]) >> 2,
        s0_mv=int(d_mv0.strides[0]) >> 2,
        s0_jv=int(d_jv_in1.strides[0]) >> 2,
        s0_quad=int(d_quad_in1.strides[0]) >> 2,
        s0_qacc=int(d_qacc.strides[0]) >> 2,
        s0_Ma=int(d_Ma1.strides[0]) >> 2,
        s0_qfrc_constraint=int(d_qfrc_g.strides[0]) >> 2,
        s0_efc_force=int(d_force.strides[0]) >> 2,
        s0_efc_state=int(d_state.strides[0]) >> 2,
        s0_grad=int(d_grad_g.strides[0]) >> 2,
        s0_H=int(d_H4.strides[0]) >> 2,
        s1_H=int(d_H4.strides[1]) >> 2,
        s0_aref=(int(d_aref0.strides[0]) >> 2) if (do_fuse_init and d_aref0 is not None) else 0,
        s0_dof_cdof=int(d_dof_cdof_m.strides[0]) >> 2,
        s0_cdof_dof=int(d_cdof_dof_m.strides[0]) >> 2,
    )

    total_bytes = 16 + ctypes.sizeof(PersistentEllipticSolveArgs)
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(owner_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return 0
    arg_addr = int(host_buf) + 16
    ctypes.memmove(arg_addr, ctypes.byref(args), ctypes.sizeof(PersistentEllipticSolveArgs))
    ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

    grid_arr = (ctypes.c_uint32 * 3)((nworld + 1) // 2, 1, 1)
    block_arr = (ctypes.c_uint32 * 3)(64, 1, 1)
    target_node = init_chain_nodes[0] if do_fuse_init else k_ls.node
    ret = int(
        core.wp_hip_graph_kernel_node_set_info(
            ctypes.c_void_p(target_node),
            ctypes.c_void_p(fn_ptr),
            grid_arr,
            block_arr,
            ctypes.c_uint32(0),
            ctypes.c_void_p(host_buf),
        )
    )
    if ret != ok_ret:
        return 0

    if do_fuse_init:
        for node_ptr in init_chain_nodes[1:]:
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(node_ptr))
        if fill_nsolving_node:
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(fill_nsolving_node))
        return 2

    for node_ptr in (k_mjv.node, k_mulm.node, *tail[1:]):
        core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(body_ptr), ctypes.c_void_p(node_ptr))
    return 1


def _plan_pass14_persistent_wave32_solver(
    core,
    device,
    runtime,
    owner_graph: int,
    body_ptr: int,
    body_nodes: list[int],
    body_edges: list[tuple[int, int]],
    body_kernels: dict[int, _KernelNodeInfo],
    ok_ret: int,
    init_fuse: dict[str, Any] | None = None,
    parent_graph: int = 0,
    cond_node: int = 0,
) -> int:
    """Pass 14: fuse the 6-node sparse, 10-node dense pyramidal, or 9/11/12-node elliptic
    per-world Newton solver loop body into a single persistent wave32-per-world HIP kernel.
    """
    if os.environ.get("WARP_HIP_PERSISTENT_SOLVER", "1") == "0":
        return 0
    if len(body_kernels) == 12:
        return _plan_pass14_elliptic_compact(
            core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
            parent_graph=parent_graph, cond_node=cond_node,
        )
    if len(body_kernels) in (9, 11):
        return _plan_pass14_elliptic(
            core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
            init_fuse=init_fuse,
        )
    if len(body_kernels) == 10:
        return _plan_pass14_dense_pyramidal(
            core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
            init_fuse=init_fuse,
        )
    if len(body_kernels) != 6:
        return 0
    # Every non-kernel node in body_graph must be an event-record node (e.g. --event_trace=true).
    for n in body_nodes:
        if n not in body_kernels:
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(n))) != _NODE_TYPE_EVENT_RECORD:
                return 0

    fwd, rev = _build_adj(body_edges)
    starts = [n for n in body_nodes if len(rev.get(n, ())) == 0]
    if len(starts) != 1:
        return 0
    chain: list[int] = []
    cur = starts[0]
    seen: set[int] = set()
    while True:
        if cur in seen:
            return 0
        seen.add(cur)
        if cur in body_kernels:
            chain.append(cur)
        nxts = fwd.get(cur, ())
        if not nxts:
            break
        if len(nxts) != 1:
            return 0
        nxt = nxts[0]
        if len(rev.get(nxt, ())) != 1:
            return 0
        cur = nxt
    if len(seen) != len(body_nodes) or len(chain) != 6:
        return 0

    k0, k1, k2, k3, k4, k5 = (body_kernels[n] for n in chain)
    if any(k.meta is None for k in (k0, k1, k2, k3, k4, k5)):
        return 0
    assert k0.meta and k1.meta and k2.meta and k3.meta and k4.meta and k5.meta

    if (
        k0.meta.role != "mul_m_sparse"
        or k1.meta.role != "linesearch_iter"
        or k2.meta.role != "tiled_constraint_grad"
        or k3.meta.role != "h_incremental"
        or k4.meta.role != "unblocked_chol_solve"
        or k5.meta.role != "solve_done"
    ):
        return 0

    m0 = k0.meta.info
    m1 = k1.meta.info.get("persistent")
    m2 = k2.meta.info
    m3 = k3.meta.info.get("persistent")
    m4 = k4.meta.info
    m5 = k5.meta.info
    if not isinstance(m1, dict) or not isinstance(m3, dict):
        return 0
    if not (m1.get("fuse_jv") and m1.get("is_sparse") and m1.get("incremental") and not m1.get("is_elliptic")):
        return 0
    if m0.get("skip_idx") is None:
        return 0

    # Verify launch bounds & dimensions.
    lb0 = _read_launch_bounds(k0.kernel_params, 2)
    lb1 = _read_launch_bounds(k1.kernel_params, 2)
    lb2 = _read_launch_bounds(k2.kernel_params, 2)
    lb3 = _read_launch_bounds(k3.kernel_params, 3)
    lb4 = _read_launch_bounds(k4.kernel_params, 1)
    lb5 = _read_launch_bounds(k5.kernel_params, 1)
    if any(lb is None for lb in (lb0, lb1, lb2, lb3, lb4, lb5)):
        return 0
    nworld = int(lb0.shape[0])
    nv = int(lb0.shape[1])
    if nworld < 64 or not (0 < nv <= 48):
        return 0
    if (
        int(lb1.shape[0]) != nworld
        or int(lb2.shape[0]) != nworld
        or int(lb3.shape[0]) != nworld
        or int(lb4.shape[0]) not in (nworld, nworld * 32)
        or int(lb5.shape[0]) != nworld
    ):
        return 0

    nv_ls = _read_scalar_i32(k1.kernel_params, int(m1["nv_idx"]))
    nv_c = int(m2["nv_const"])
    if nv_ls != nv or nv_c != nv:
        return 0

    tile_size = int(m4["tile_size"])
    if not (2 <= tile_size <= 48) or tile_size < nv:
        return 0

    slots = _read_scalar_i32(k3.kernel_params, int(m3["slots_idx"]))
    if slots is None or slots <= 0:
        return 0
    opt_iters = _read_scalar_i32(k5.kernel_params, int(m5["iters_idx"]))
    if opt_iters is None or opt_iters <= 0:
        return 0
    njmax1 = _read_scalar_i32(k1.kernel_params, int(m1["njmax_idx"]))
    njmax2 = _read_scalar_i32(k2.kernel_params, int(m2["njmax_idx"]))
    if njmax1 is None or njmax1 <= 0 or njmax1 != njmax2:
        return 0
    if int(m2["st_quad"]) != int(m3["active_value"]):
        return 0

    # Helper to read and validate descriptors.
    def _rd(kinfo: _KernelNodeInfo, idx: int) -> array_t | None:
        d = _read_array_desc(kinfo.kernel_params, idx)
        if d is None or not int(d.data):
            return None
        return d

    def _same(a: array_t | None, b: array_t | None, ndim: int) -> bool:
        return a is not None and b is not None and _array_sig(a, ndim) == _array_sig(b, ndim)

    # Read all participating array descriptors.
    d_rowadr_m = _rd(k0, int(m0["rowadr_idx"]))
    d_entry_m = _rd(k0, int(m0["entry_idx"]))
    d_M = _rd(k0, int(m0["m_idx"]))
    d_search0 = _rd(k0, int(m0["vec_idx"]))
    d_mv0 = _rd(k0, int(m0["res_idx"]))
    d_done0 = _rd(k0, int(m0["skip_idx"]))

    d_tol1 = _rd(k1, int(m1["tol_idx"]))
    d_ls_tol = _rd(k1, int(m1["ls_tol_idx"]))
    d_ne1 = _rd(k1, int(m1["ne_idx"]))
    d_nf1 = _rd(k1, int(m1["nf_idx"]))
    d_nefc1 = _rd(k1, int(m1["nefc_idx"]))
    d_qs1 = _rd(k1, int(m1["qfrc_smooth_idx"]))
    d_rownnz1 = _rd(k1, int(m1["rownnz_idx"]))
    d_rowadr1 = _rd(k1, int(m1["rowadr_idx"]))
    d_colind1 = _rd(k1, int(m1["colind_idx"]))
    d_J1 = _rd(k1, int(m1["j_idx"]))
    d_D1 = _rd(k1, int(m1["d_idx"]))
    d_floss1 = _rd(k1, int(m1["floss_idx"]))
    d_scale1 = _rd(k1, int(m1["scale_idx"]))
    d_su1 = _rd(k1, int(m1["search_unchanged_idx"]))
    d_ja_in1 = _rd(k1, int(m1["jaref_in_idx"]))
    d_ja_out1 = _rd(k1, int(m1["jaref_out_idx"]))
    d_search1 = _rd(k1, int(m1["search_idx"]))
    d_sdot1 = _rd(k1, int(m1["sdot_idx"]))
    d_mv1 = _rd(k1, int(m1["mv_idx"]))
    d_jv_in1 = _rd(k1, int(m1["jv_in_idx"]))
    d_jv_out1 = _rd(k1, int(m1["jv_out_idx"]))
    d_done1 = _rd(k1, int(m1["done_idx"]))
    d_qacc = _rd(k1, int(m1["qacc_idx"]))
    d_Ma1 = _rd(k1, int(m1["ma_idx"]))
    d_ov1 = _rd(k1, int(m1["overflow_idx"]))
    d_imp1 = _rd(k1, int(m1["imp_idx"]))
    d_alpha1 = _rd(k1, int(m1["alpha_idx"]))
    d_exh1 = _rd(k1, int(m1["ls_exh_idx"]))

    d_ne2 = _rd(k2, int(m2["ne_idx"]))
    d_nf2 = _rd(k2, int(m2["nf_idx"]))
    d_nefc2 = _rd(k2, int(m2["nefc_idx"]))
    d_qs2 = _rd(k2, int(m2["qfrc_smooth_idx"]))
    d_rownnz2 = _rd(k2, int(m2["rownnz_idx"]))
    d_rowadr2 = _rd(k2, int(m2["rowadr_idx"]))
    d_colind2 = _rd(k2, int(m2["colind_idx"]))
    d_J2 = _rd(k2, int(m2["j_idx"]))
    d_D2 = _rd(k2, int(m2["d_idx"]))
    d_floss2 = _rd(k2, int(m2["floss_idx"]))
    d_Ma2 = _rd(k2, int(m2["ma_idx"]))
    d_ja2 = _rd(k2, int(m2["jaref_idx"]))
    d_exh2 = _rd(k2, int(m2["ls_exh_idx"]))
    d_alpha2 = _rd(k2, int(m2["alpha_idx"]))
    d_done2 = _rd(k2, int(m2["done_idx"]))
    d_qfrc = _rd(k2, int(m2["qfrc_constraint_idx"]))
    d_force = _rd(k2, int(m2["force_idx"]))
    d_state2 = _rd(k2, int(m2["state_idx"]))
    d_qids2 = _rd(k2, int(m2["qids_idx"]))
    d_qcnt2 = _rd(k2, int(m2["qcnt_idx"]))
    d_scnt2 = _rd(k2, int(m2["scnt_idx"]))
    d_grad2 = _rd(k2, int(m2["grad_idx"]))
    d_gdot2 = _rd(k2, int(m2["grad_dot_idx"]))
    d_ndec2 = _rd(k2, int(m2["ndec_idx"]))
    d_gscale = _rd(k2, int(m2["grad_scale_idx"]))
    d_su2 = _rd(k2, int(m2["search_unchanged_idx"]))

    d_rownnz3 = _rd(k3, int(m3["rownnz_idx"]))
    d_rowadr3 = _rd(k3, int(m3["rowadr_idx"]))
    d_colind3 = _rd(k3, int(m3["colind_idx"]))
    d_J3 = _rd(k3, int(m3["j_idx"]))
    d_D3 = _rd(k3, int(m3["d_idx"]))
    d_state3 = _rd(k3, int(m3["state_idx"]))
    d_qids3 = _rd(k3, int(m3["qids_idx"]))
    d_qcnt3 = _rd(k3, int(m3["qcnt_idx"]))
    d_H3 = _rd(k3, int(m3["h_idx"]))

    d_grad4 = _rd(k4, int(m4["grad_idx"]))
    d_H4 = _rd(k4, int(m4["h_idx"]))
    d_done4 = _rd(k4, int(m4["done_idx"]))
    d_search4 = _rd(k4, int(m4["search_idx"]))
    d_sdot4 = _rd(k4, int(m4["sdot_idx"]))
    d_ndec4 = _rd(k4, int(m4["ndec_idx"]))
    d_scnt4 = _rd(k4, int(m4["scnt_idx"])) if m4.get("skip_noflip") else d_scnt2

    d_tol5 = _rd(k5, int(m5["tol_idx"]))
    d_scale5 = _rd(k5, int(m5["scale_idx"]))
    d_gdot5 = _rd(k5, int(m5["grad_dot_idx"]))
    d_ndec5 = _rd(k5, int(m5["ndec_idx"]))
    d_imp5 = _rd(k5, int(m5["imp_idx"]))
    d_alpha5 = _rd(k5, int(m5["alpha_idx"]))
    d_done_in5 = _rd(k5, int(m5["done_in_idx"]))
    d_done_out5 = _rd(k5, int(m5["done_out_idx"]))
    d_niter = _rd(k5, int(m5["niter_idx"]))
    d_ov5 = _rd(k5, int(m5["overflow_idx"]))
    d_nsolving = _rd(k5, int(m5["nsolving_idx"]))

    # Verify cross-stage buffer identity.
    if not (
        (_same(d_done0, d_su1, 1) or _same(d_done0, d_done1, 1))
        and _same(d_done1, d_done2, 1)
        and _same(d_done1, d_done4, 1)
        and _same(d_done1, d_done_in5, 1)
        and _same(d_done1, d_done_out5, 1)
        and _same(d_search0, d_search1, 2)
        and _same(d_search0, d_search4, 2)
        and _same(d_mv0, d_mv1, 2)
        and _same(d_ja_in1, d_ja_out1, 2)
        and _same(d_ja_in1, d_ja2, 2)
        and _same(d_jv_in1, d_jv_out1, 2)
        and _same(d_qs1, d_qs2, 2)
        and _same(d_Ma1, d_Ma2, 2)
        and _same(d_ne1, d_ne2, 1)
        and _same(d_nf1, d_nf2, 1)
        and _same(d_nefc1, d_nefc2, 1)
        and _same(d_rownnz1, d_rownnz2, 2)
        and _same(d_rownnz1, d_rownnz3, 2)
        and _same(d_rowadr1, d_rowadr2, 2)
        and _same(d_rowadr1, d_rowadr3, 2)
        and _same(d_colind1, d_colind2, 3)
        and _same(d_colind1, d_colind3, 3)
        and _same(d_J1, d_J2, 3)
        and _same(d_J1, d_J3, 3)
        and _same(d_D1, d_D2, 2)
        and _same(d_D1, d_D3, 2)
        and _same(d_floss1, d_floss2, 2)
        and _same(d_exh1, d_exh2, 1)
        and _same(d_alpha1, d_alpha2, 1)
        and _same(d_alpha1, d_alpha5, 1)
        and _same(d_su1, d_su2, 1)
        and _same(d_qids2, d_qids3, 2)
        and _same(d_qcnt2, d_qcnt3, 1)
        and _same(d_scnt2, d_scnt4, 1)
        and _same(d_state2, d_state3, 2)
        and _same(d_grad2, d_grad4, 2)
        and _same(d_H3, d_H4, 3)
        and _same(d_gdot2, d_gdot5, 1)
        and _same(d_ndec2, d_ndec4, 1)
        and _same(d_ndec2, d_ndec5, 1)
        and _same(d_sdot1, d_sdot4, 1)
        and _same(d_scale1, d_scale5, 1)
        and _same(d_tol1, d_tol5, 1)
        and _same(d_imp1, d_imp5, 1)
        and _same(d_ov1, d_ov5, 1)
    ):
        return 0
    if any(
        d is None
        for d in (
            d_rowadr_m, d_entry_m, d_M, d_ls_tol, d_qacc, d_qfrc, d_force, d_gscale, d_niter, d_nsolving
        )
    ):
        return 0

    # Verify contiguous innermost strides & 4-byte alignment.
    for d in (d_done1, d_su1, d_exh1):
        if int(d.strides[0]) != 1:
            return 0
    for d in (
        d_rowadr_m, d_tol1, d_ls_tol, d_ne1, d_nf1, d_nefc1, d_scale1, d_sdot1,
        d_ov1, d_imp1, d_alpha1, d_qcnt2, d_scnt2, d_gdot2, d_ndec2, d_gscale, d_niter, d_nsolving,
    ):
        if int(d.strides[0]) != 4:
            return 0
    if int(d_entry_m.strides[0]) != 8:
        return 0
    for d in (
        d_M, d_qs1, d_rownnz1, d_rowadr1, d_D1, d_floss1, d_ja_in1, d_search0,
        d_mv0, d_jv_in1, d_qacc, d_Ma1, d_qfrc, d_force, d_state2, d_qids2, d_grad2,
    ):
        if int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0:
            return 0
    for d in (d_colind1, d_J1):
        if int(d.shape[1]) < 1 or int(d.strides[2]) != 4 or (int(d.strides[0]) & 3) != 0:
            return 0
    if int(d_H3.strides[2]) != 4 or (int(d_H3.strides[1]) & 3) != 0 or (int(d_H3.strides[0]) & 3) != 0:
        return 0
    if int(d_tol1.shape[0]) <= 0 or int(d_ls_tol.shape[0]) <= 0:
        return 0

    # Verify pairwise disjointness of key buffers so in-register caching cannot alias.
    spans_check = [
        _desc_byte_span(d_H3, 3, 4),
        _desc_byte_span(d_qfrc, 2, 4),
        _desc_byte_span(d_grad2, 2, 4),
        _desc_byte_span(d_search0, 2, 4),
        _desc_byte_span(d_mv0, 2, 4),
        _desc_byte_span(d_ja_in1, 2, 4),
        _desc_byte_span(d_jv_in1, 2, 4),
        _desc_byte_span(d_Ma1, 2, 4),
        _desc_byte_span(d_qacc, 2, 4),
        _desc_byte_span(d_force, 2, 4),
        _desc_byte_span(d_state2, 2, 4),
        _desc_byte_span(d_qids2, 2, 4),
        _desc_byte_span(d_M, 2, 4),
        _desc_byte_span(d_J1, 3, 4),
        _desc_byte_span(d_D1, 2, 4),
        _desc_byte_span(d_qs1, 2, 4),
    ]
    if any(s is None for s in spans_check):
        return 0
    for i in range(len(spans_check)):
        s1, n1 = spans_check[i]  # type: ignore[misc]
        for j in range(i + 1, len(spans_check)):
            s2, n2 = spans_check[j]  # type: ignore[misc]
            if n1 > 0 and n2 > 0 and _ranges_overlap(s1, n1, s2, n2):
                return 0

    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        PersistentSolveArgs,
        get_or_compile_persistent_solver,
    )

    fn_ptr = get_or_compile_persistent_solver(
        device,
        runtime,
        tile_size=tile_size,
        nv_const=nv,
        ls_iterations=int(m1["ls_iterations"]),
        upper=bool(m4["upper"]),
        skip_noflip=bool(m4["skip_noflip"]),
        st_sat=int(m2["st_sat"]),
        st_quad=int(m2["st_quad"]),
        st_lneg=int(m2["st_lneg"]),
        st_lpos=int(m2["st_lpos"]),
    )
    if not fn_ptr:
        return 0

    args = PersistentSolveArgs(
        M_mulm_rowadr=int(d_rowadr_m.data),
        M_mulm_entry=int(d_entry_m.data),
        M_in=int(d_M.data),
        opt_tol=int(d_tol1.data),
        opt_ls_tol=int(d_ls_tol.data),
        ne_in=int(d_ne1.data),
        nf_in=int(d_nf1.data),
        nefc_in=int(d_nefc1.data),
        qfrc_smooth=int(d_qs1.data),
        efc_J_rownnz=int(d_rownnz1.data),
        efc_J_rowadr=int(d_rowadr1.data),
        efc_J_colind=int(d_colind1.data),
        efc_J=int(d_J1.data),
        efc_D=int(d_D1.data),
        efc_frictionloss=int(d_floss1.data),
        inertia_scale=int(d_scale1.data),
        search_unchanged=int(d_su1.data),
        Jaref=int(d_ja_in1.data),
        search=int(d_search0.data),
        search_dot=int(d_sdot1.data),
        mv=int(d_mv0.data),
        jv=int(d_jv_in1.data),
        done=int(d_done1.data),
        qacc=int(d_qacc.data),
        Ma=int(d_Ma1.data),
        overflow=int(d_ov1.data),
        improvement=int(d_imp1.data),
        alpha=int(d_alpha1.data),
        ls_exhausted=int(d_exh1.data),
        qfrc_constraint=int(d_qfrc.data),
        efc_force=int(d_force.data),
        efc_state=int(d_state2.data),
        quad_changed_ids=int(d_qids2.data),
        quad_changed_count=int(d_qcnt2.data),
        state_changed_count=int(d_scnt2.data),
        grad=int(d_grad2.data),
        grad_dot=int(d_gdot2.data),
        newton_decrement=int(d_ndec2.data),
        grad_scale=int(d_gscale.data),
        H=int(d_H3.data),
        solver_niter=int(d_niter.data),
        nsolving=int(d_nsolving.data),
        nworld=nworld,
        nv=nv,
        njmax=njmax1,
        opt_iterations=opt_iters,
        opt_tol_len=int(d_tol1.shape[0]),
        opt_ls_tol_len=int(d_ls_tol.shape[0]),
        overflow_ls_bit=int(m1["overflow_ls_bit"]),
        overflow_iter_bit=int(m5["overflow_bit"]),
        h_shape1=int(d_H3.shape[1]),
        h_shape2=int(d_H3.shape[2]),
        j_flat_len=min(int(d_colind1.shape[2]), int(d_J1.shape[2])),
        qids_cols=int(d_qids2.shape[1]),
        s0_M=int(d_M.strides[0]) >> 2,
        s0_qfrc_smooth=int(d_qs1.strides[0]) >> 2,
        s0_rownnz=int(d_rownnz1.strides[0]) >> 2,
        s0_rowadr=int(d_rowadr1.strides[0]) >> 2,
        s0_colind=int(d_colind1.strides[0]) >> 2,
        s0_J=int(d_J1.strides[0]) >> 2,
        s0_D=int(d_D1.strides[0]) >> 2,
        s0_floss=int(d_floss1.strides[0]) >> 2,
        s0_Jaref=int(d_ja_in1.strides[0]) >> 2,
        s0_search=int(d_search0.strides[0]) >> 2,
        s0_mv=int(d_mv0.strides[0]) >> 2,
        s0_jv=int(d_jv_in1.strides[0]) >> 2,
        s0_qacc=int(d_qacc.strides[0]) >> 2,
        s0_Ma=int(d_Ma1.strides[0]) >> 2,
        s0_qfrc_constraint=int(d_qfrc.strides[0]) >> 2,
        s0_efc_force=int(d_force.strides[0]) >> 2,
        s0_efc_state=int(d_state2.strides[0]) >> 2,
        s0_qids=int(d_qids2.strides[0]) >> 2,
        s0_grad=int(d_grad2.strides[0]) >> 2,
        s0_H=int(d_H3.strides[0]) >> 2,
        s1_H=int(d_H3.strides[1]) >> 2,
        s1_J=0,
    )

    total_bytes = 16 + ctypes.sizeof(PersistentSolveArgs)
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(owner_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return 0
    arg_addr = int(host_buf) + 16
    ctypes.memmove(arg_addr, ctypes.byref(args), ctypes.sizeof(PersistentSolveArgs))
    ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

    grid_arr = (ctypes.c_uint32 * 3)((nworld + 3) // 4, 1, 1)
    block_arr = (ctypes.c_uint32 * 3)(128, 1, 1)
    ret = int(
        core.wp_hip_graph_kernel_node_set_info(
            ctypes.c_void_p(chain[0]),
            ctypes.c_void_p(fn_ptr),
            grid_arr,
            block_arr,
            ctypes.c_uint32(0),
            ctypes.c_void_p(host_buf),
        )
    )
    if ret != ok_ret:
        return 0

    for node_ptr in chain[1:]:
        core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(body_ptr), ctypes.c_void_p(node_ptr))
    return 1


def _plan_pass14b_dense_solve_init(
    core,
    device,
    runtime,
    parent_graph: int,
    body_kernels: dict[int, _KernelNodeInfo],
    ok_ret: int,
    match_only_cond_node: int = 0,
) -> Any:
    """Pass 14b/14c: fuse the 8-node dense pyramidal or dense elliptic solver-init chain in
    parent_graph (mul_jac_vec_dense -> mul_m_sparse -> update_efc -> qfrc_dense
    -> zero_grad_dot -> grad_2d -> jtdaj_dense_tiled -> unblocked_chol_solve)
    into a single wave32-per-world (block_dim=128, 4 worlds/WG) HIP kernel.
    """
    if not parent_graph or os.environ.get("WARP_HIP_SOLVE_INIT_FUSION", "1") == "0":
        return 0

    pyramidal_proven = any(
        ki.meta is not None and ki.meta.role == "linesearch_iter" for ki in body_kernels.values()
    )
    elliptic_proven = any(
        (_ELLIPTIC_ROLE_REGISTRY.get(ki.func) is not None and _ELLIPTIC_ROLE_REGISTRY[ki.func].role == "linesearch_iter_elliptic")
        for ki in body_kernels.values()
    )
    if not (pyramidal_proven or elliptic_proven):
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0
    fwd, rev = _build_adj(p_edges)
    kernels: dict[int, _KernelNodeInfo] = {}
    for n in p_nodes:
        ki, _ = _inspect_kernel_node(core, n)
        if ki is not None:
            kernels[n] = ki

    def _get_meta(ki: _KernelNodeInfo | None, role: str) -> dict[str, Any] | None:
        if ki is None:
            return None
        em = _ELLIPTIC_ROLE_REGISTRY.get(ki.func)
        if em is not None and em.role == role:
            return em.info
        if ki.meta is not None and ki.meta.role == role:
            return ki.meta.info
        return None

    def _rd(kinfo: _KernelNodeInfo, idx: int) -> array_t | None:
        d = _read_array_desc(kinfo.kernel_params, idx)
        if d is None or not int(d.data):
            return None
        return d

    def _same(a: array_t | None, b: array_t | None, ndim: int) -> bool:
        return a is not None and b is not None and _array_sig(a, ndim) == _array_sig(b, ndim)

    fused = 0
    for k_mj in kernels.values():
        m_mj = _get_meta(k_mj, "mul_jac_vec_dense")
        if m_mj is None:
            continue

        # Walk linear chain of 8 kernels, skipping matched pairs of EVENT_RECORD nodes (e.g. mul_m event_scope).
        chain_nodes = [k_mj.node]
        cur = k_mj.node
        ok_chain = True
        ev_count = 0
        steps = 0
        while len(chain_nodes) < 8 and steps < 24:
            steps += 1
            succs = fwd.get(cur, ())
            if len(succs) != 1:
                ok_chain = False
                break
            nxt = succs[0]
            if len(rev.get(nxt, ())) != 1:
                ok_chain = False
                break
            if nxt in kernels:
                chain_nodes.append(nxt)
                cur = nxt
            elif int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt))) == _NODE_TYPE_EVENT_RECORD:
                ev_count += 1
                cur = nxt
            elif int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt))) == _NODE_TYPE_MEM_FREE:
                cur = nxt
            else:
                ok_chain = False
                break
        if not ok_chain or len(chain_nodes) != 8 or (ev_count % 2) != 0:
            continue

        k0, k1, k2, k3, k4, k5, k6, k7 = (kernels[n] for n in chain_nodes)
        m_mulm = _get_meta(k1, "mul_m_sparse")
        m_qfrc = _get_meta(k3, "qfrc_dense")
        m_zgd = _get_meta(k4, "zero_grad_dot")
        m_grad = _get_meta(k5, "grad_2d")
        m_h = _get_meta(k6, "jtdaj_dense_tiled")
        m_chol = _get_meta(k7, "unblocked_chol_solve")
        if any(x is None for x in (m_mulm, m_qfrc, m_zgd, m_grad, m_h, m_chol)):
            continue
        assert m_mulm and m_qfrc and m_zgd and m_grad and m_h and m_chol

        is_ell = bool(m_h["is_elliptic"])
        if is_ell and not elliptic_proven:
            continue
        if not is_ell and not pyramidal_proven:
            continue
        m_uefc = _get_meta(k2, "update_efc_elliptic" if is_ell else "update_efc_pyramidal_init")
        if m_uefc is None:
            continue

        if (
            m_mulm.get("skip_idx") is None
            or int(m_qfrc["changed_idx"]) >= 0
            or m_zgd.get("stable_fast")
            or m_grad.get("stable_fast")
            or m_chol.get("skip_noflip")
        ):
            continue

        # Verify skip_in of k_mj is provably zeroed by a preceding hipMemset(0) (skipping any event_record).
        ms_node = 0
        cur_p = k0.node
        for _ in range(4):
            ps = rev.get(cur_p, ())
            if len(ps) != 1:
                break
            pn = ps[0]
            nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(pn)))
            if nt == _NODE_TYPE_MEMSET:
                ms_node = pn
                break
            if nt == _NODE_TYPE_EVENT_RECORD:
                cur_p = pn
                continue
            break
        if not ms_node:
            continue
        ms_info = _get_hip_memset_node_info(ms_node)
        d_skip_mj = _rd(k0, int(m_mj["skip_idx"]))
        if ms_info is None or d_skip_mj is None:
            continue
        ms_dst, ms_bytes, ms_val = ms_info
        if ms_val != 0 or ms_dst > int(d_skip_mj.data) or ms_dst + ms_bytes < int(d_skip_mj.data) + int(d_skip_mj.shape[0]):
            continue

        lb_mj = _read_launch_bounds(k0.kernel_params, 3)
        lb_mulm = _read_launch_bounds(k1.kernel_params, 2)
        lb_uefc = _read_launch_bounds(k2.kernel_params, 2)
        lb_qfrc = _read_launch_bounds(k3.kernel_params, 2)
        lb_zgd = _read_launch_bounds(k4.kernel_params, 1)
        lb_grad = _read_launch_bounds(k5.kernel_params, 2)
        lb_chol = _read_launch_bounds(k7.kernel_params, 1)
        if any(lb is None for lb in (lb_mj, lb_mulm, lb_uefc, lb_qfrc, lb_zgd, lb_grad, lb_chol)):
            continue
        nworld = int(lb_mulm.shape[0])
        nv = int(lb_mulm.shape[1])
        if nworld < 64 or not (0 < nv <= 48) or int(m_mj["nv_const"]) != nv:
            continue
        if (
            int(lb_mj.shape[0]) != nworld
            or int(lb_mj.shape[2]) != 1
            or int(lb_uefc.shape[0]) != nworld
            or int(lb_qfrc.shape[0]) != nworld
            or int(lb_qfrc.shape[1]) != nv
            or int(lb_zgd.shape[0]) != nworld
            or int(lb_grad.shape[0]) != nworld
            or int(lb_grad.shape[1]) != nv
            or int(lb_chol.shape[0]) not in (nworld, nworld * 32)
        ):
            continue
        tile_size = int(m_chol["tile_size"])
        if not (2 <= tile_size <= 48) or tile_size < nv or int(m_h["nv_pad_const"]) != tile_size:
            continue
        njmax_mj = _read_scalar_i32(k0.kernel_params, int(m_mj["njmax_idx"]))
        njmax_u = _read_scalar_i32(k2.kernel_params, int(m_uefc["njmax_idx"]))
        njmax_q = _read_scalar_i32(k3.kernel_params, int(m_qfrc["njmax_idx"]))
        nv_h = _read_scalar_i32(k6.kernel_params, int(m_h["nv_idx"]))
        if njmax_mj is None or njmax_mj <= 0 or njmax_mj != njmax_u or njmax_mj != njmax_q or nv_h != nv:
            continue

        # Read & cross-check common descriptors
        d_nefc0 = _rd(k0, int(m_mj["nefc_idx"]))
        d_J0 = _rd(k0, int(m_mj["j_idx"]))
        d_aref0 = _rd(k0, int(m_mj["aref_idx"]))
        d_qacc0 = _rd(k0, int(m_mj["vec_idx"]))
        d_ja0 = _rd(k0, int(m_mj["out_idx"]))

        d_rowadr_m = _rd(k1, int(m_mulm["rowadr_idx"]))
        d_entry_m = _rd(k1, int(m_mulm["entry_idx"]))
        d_M1 = _rd(k1, int(m_mulm["m_idx"]))
        d_qacc1 = _rd(k1, int(m_mulm["vec_idx"]))
        d_Ma1 = _rd(k1, int(m_mulm["res_idx"]))
        d_done1 = _rd(k1, int(m_mulm["skip_idx"]))

        d_ne2 = _rd(k2, int(m_uefc["ne_idx"]))
        d_nf2 = _rd(k2, int(m_uefc["nf_idx"]))
        d_nefc2 = _rd(k2, int(m_uefc["nefc_idx"]))
        d_D2 = _rd(k2, int(m_uefc["d_idx" if is_ell else "efc_D_idx"]))
        d_floss2 = _rd(k2, int(m_uefc["floss_idx" if is_ell else "efc_frictionloss_idx"]))
        d_ja2 = _rd(k2, int(m_uefc["jaref_idx"]))
        d_done2 = _rd(k2, int(m_uefc["done_idx"]))
        d_force2 = _rd(k2, int(m_uefc["force_idx" if is_ell else "efc_force_out_idx"]))
        d_state2 = _rd(k2, int(m_uefc["state_idx" if is_ell else "efc_state_out_idx"]))

        d_nefc3 = _rd(k3, int(m_qfrc["nefc_idx"]))
        d_J3 = _rd(k3, int(m_qfrc["j_idx"]))
        d_force3 = _rd(k3, int(m_qfrc["force_idx"]))
        d_done3 = _rd(k3, int(m_qfrc["done_idx"]))
        d_qfrc3 = _rd(k3, int(m_qfrc["qfrc_idx"]))

        d_done4 = _rd(k4, int(m_zgd["done_idx"]))
        d_gdot4 = _rd(k4, int(m_zgd["grad_dot_idx"]))
        d_ndec4 = _rd(k4, int(m_zgd["ndec_idx"]))
        d_gscale4 = _rd(k4, int(m_zgd["scale_idx"]))
        d_su4 = _rd(k4, int(m_zgd["unchanged_idx"]))

        d_qs5 = _rd(k5, int(m_grad["smooth_idx"]))
        d_qfrc5 = _rd(k5, int(m_grad["qfrc_idx"]))
        d_Ma5 = _rd(k5, int(m_grad["ma_idx"]))
        d_done5 = _rd(k5, int(m_grad["done_idx"]))
        d_grad5 = _rd(k5, int(m_grad["grad_idx"]))
        d_gdot5 = _rd(k5, int(m_grad["grad_dot_idx"]))

        d_m_colind = _rd(k6, int(m_h["m_colind_idx"]))
        d_m_hinit_i = _rd(k6, int(m_h["m_hinit_i_idx"]))
        d_nefc6 = _rd(k6, int(m_h["nefc_idx"]))
        d_M6 = _rd(k6, int(m_h["m_idx"]))
        d_J6 = _rd(k6, int(m_h["j_idx"]))
        d_D6 = _rd(k6, int(m_h["d_idx"]))
        d_state6 = _rd(k6, int(m_h["state_idx"]))
        d_done6 = _rd(k6, int(m_h["done_idx"]))
        d_H6 = _rd(k6, int(m_h["h_idx"]))

        d_grad7 = _rd(k7, int(m_chol["grad_idx"]))
        d_H7 = _rd(k7, int(m_chol["h_idx"]))
        d_done7 = _rd(k7, int(m_chol["done_idx"]))
        d_search7 = _rd(k7, int(m_chol["search_idx"]))
        d_sdot7 = _rd(k7, int(m_chol["sdot_idx"]))
        d_ndec7 = _rd(k7, int(m_chol["ndec_idx"]))

        if not (
            _same(d_nefc0, d_nefc2, 1)
            and _same(d_nefc0, d_nefc3, 1)
            and _same(d_nefc0, d_nefc6, 1)
            and _same(d_J0, d_J3, 3)
            and _same(d_J0, d_J6, 3)
            and _same(d_qacc0, d_qacc1, 2)
            and _same(d_ja0, d_ja2, 2)
            and _same(d_M1, d_M6, 2)
            and _same(d_Ma1, d_Ma5, 2)
            and _same(d_done1, d_done2, 1)
            and _same(d_done1, d_done3, 1)
            and _same(d_done1, d_done4, 1)
            and _same(d_done1, d_done5, 1)
            and _same(d_done1, d_done6, 1)
            and _same(d_done1, d_done7, 1)
            and _same(d_D2, d_D6, 2)
            and _same(d_force2, d_force3, 2)
            and _same(d_state2, d_state6, 2)
            and _same(d_qfrc3, d_qfrc5, 2)
            and _same(d_gdot4, d_gdot5, 1)
            and _same(d_ndec4, d_ndec7, 1)
            and _same(d_grad5, d_grad7, 2)
            and _same(d_H6, d_H7, 3)
        ):
            continue
        if any(
            d is None
            for d in (
                d_rowadr_m, d_entry_m, d_m_colind, d_m_hinit_i, d_aref0, d_ne2, d_nf2,
                d_floss2, d_gscale4, d_su4, d_qs5, d_search7, d_sdot7,
            )
        ):
            continue

        # Stride checks
        if int(d_done1.strides[0]) != 1 or int(d_su4.strides[0]) != 1:
            continue
        if any(
            int(d.strides[0]) != 4
            for d in (d_rowadr_m, d_m_colind, d_m_hinit_i, d_ne2, d_nf2, d_nefc0, d_gdot4, d_ndec4, d_gscale4, d_sdot7)
        ):
            continue
        if int(d_entry_m.strides[0]) != 8:
            continue
        if any(
            int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0
            for d in (d_M1, d_qs5, d_D2, d_aref0, d_floss2, d_qacc0, d_ja0, d_Ma1, d_force2, d_state2, d_qfrc3, d_grad5, d_search7)
        ):
            continue
        if int(d_J0.shape[2]) < nv or int(d_J0.strides[2]) != 4 or (int(d_J0.strides[1]) & 3) != 0 or (int(d_J0.strides[0]) & 3) != 0:
            continue
        if int(d_H6.strides[2]) != 4 or (int(d_H6.strides[1]) & 3) != 0 or (int(d_H6.strides[0]) & 3) != 0:
            continue

        if match_only_cond_node:
            cur_f = chain_nodes[7]
            reached_cond = False
            fill_ns_node = 0
            for _ in range(10):
                succs_f = fwd.get(cur_f, ())
                if len(succs_f) != 1:
                    break
                nxt_f = succs_f[0]
                if len(rev.get(nxt_f, ())) != 1:
                    break
                if nxt_f == match_only_cond_node:
                    reached_cond = True
                    break
                nt_f = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt_f)))
                if nt_f in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_MEM_FREE):
                    cur_f = nxt_f
                    continue
                if nxt_f in kernels and kernels[nxt_f].meta is None and kernels[nxt_f].grid == (1, 1, 1) and fill_ns_node == 0:
                    fn_ki = kernels[nxt_f]
                    p0 = _read_param_ptr(fn_ki.kernel_params, 0)
                    p1 = _read_param_ptr(fn_ki.kernel_params, 1)
                    p2 = _read_param_ptr(fn_ki.kernel_params, 2)
                    if (
                        p0 and p1 and p2
                        and int(ctypes.c_int32.from_address(p1).value) == nworld
                        and int(ctypes.c_uint64.from_address(p2).value) == 1
                    ):
                        fill_ns_node = nxt_f
                        cur_f = nxt_f
                        continue
                break
            if not reached_cond:
                continue
            return {
                "chain_nodes": chain_nodes,
                "fill_nsolving_node": fill_ns_node,
                "fill_nsolving_dst": int(ctypes.c_uint64.from_address(_read_param_ptr(kernels[fill_ns_node].kernel_params, 0)).value) if fill_ns_node else 0,
                "is_ell": is_ell,
                "nworld": nworld,
                "nv": nv,
                "tile_size": tile_size,
                "njmax": njmax_mj,
                "upper": bool(m_chol["upper"]),
                "nC": int(m_h["nC_const"]),
                "d_rowadr_m": d_rowadr_m,
                "d_entry_m": d_entry_m,
                "d_M": d_M1,
                "d_m_colind": d_m_colind,
                "d_m_hinit_i": d_m_hinit_i,
                "d_ne": d_ne2,
                "d_nf": d_nf2,
                "d_nefc": d_nefc0,
                "d_qs": d_qs5,
                "d_J": d_J0,
                "d_D": d_D2,
                "d_aref": d_aref0,
                "d_floss": d_floss2,
                "d_qacc": d_qacc0,
                "d_done": d_done1,
                "d_ja": d_ja0,
                "d_Ma": d_Ma1,
                "d_force": d_force2,
                "d_state": d_state2,
                "d_qfrc": d_qfrc3,
                "d_grad": d_grad5,
                "d_H": d_H6,
                "d_search": d_search7,
            }

        if is_ell:
            d_impratio = _rd(k2, int(m_uefc["impratio_idx"]))
            d_nacon = _rd(k2, int(m_uefc["nacon_idx"]))
            d_cfric = _rd(k2, int(m_uefc["contact_friction_idx"]))
            d_cdim = _rd(k2, int(m_uefc["contact_dim_idx"]))
            d_cea = _rd(k2, int(m_uefc["contact_efc_addr_idx"]))
            d_etype = _rd(k2, int(m_uefc["efc_type_idx"]))
            d_eid = _rd(k2, int(m_uefc["efc_id_idx"]))
            if any(d is None for d in (d_impratio, d_nacon, d_cfric, d_cdim, d_cea, d_etype, d_eid)):
                continue
            assert d_impratio and d_nacon and d_cfric and d_cdim and d_cea and d_etype and d_eid
            if (
                int(d_impratio.strides[0]) != 4
                or int(d_impratio.shape[0]) <= 0
                or int(d_nacon.strides[0]) != 4
                or int(d_cdim.strides[0]) != 4
                or int(d_cfric.strides[0]) != 20
                or any(int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0 for d in (d_cea, d_etype, d_eid))
            ):
                continue

            from warp._src.hip_persistent_solver import (  # noqa: PLC0415
                DenseEllipticSolveInitArgs,
                get_or_compile_dense_elliptic_solve_init,
            )

            fn_ptr = get_or_compile_dense_elliptic_solve_init(
                device,
                runtime,
                tile_size=tile_size,
                nv_const=nv,
                upper=bool(m_chol["upper"]),
                ct_elliptic=int(m_uefc["ct_elliptic"]),
                st_sat=0,
                st_quad=1,
                st_lneg=2,
                st_lpos=3,
                st_cone=int(m_uefc["st_cone"]),
            )
            if not fn_ptr:
                continue

            args_obj: Any = DenseEllipticSolveInitArgs(
                M_mulm_rowadr=int(d_rowadr_m.data),
                M_mulm_entry=int(d_entry_m.data),
                M_in=int(d_M1.data),
                M_colind=int(d_m_colind.data),
                M_hinit_i=int(d_m_hinit_i.data),
                opt_impratio_invsqrt=int(d_impratio.data),
                ne_in=int(d_ne2.data),
                nf_in=int(d_nf2.data),
                nefc_in=int(d_nefc0.data),
                nacon_in=int(d_nacon.data),
                qfrc_smooth=int(d_qs5.data),
                contact_friction=int(d_cfric.data),
                contact_dim=int(d_cdim.data),
                contact_efc_addr=int(d_cea.data),
                efc_type=int(d_etype.data),
                efc_id=int(d_eid.data),
                efc_J=int(d_J0.data),
                efc_D=int(d_D2.data),
                efc_aref=int(d_aref0.data),
                efc_frictionloss=int(d_floss2.data),
                qacc=int(d_qacc0.data),
                done=int(d_done1.data),
                Jaref=int(d_ja0.data),
                Ma=int(d_Ma1.data),
                efc_force=int(d_force2.data),
                efc_state=int(d_state2.data),
                qfrc_constraint=int(d_qfrc3.data),
                grad=int(d_grad5.data),
                grad_dot=int(d_gdot4.data),
                newton_decrement=int(d_ndec4.data),
                grad_scale=int(d_gscale4.data),
                search_unchanged=int(d_su4.data),
                H=int(d_H6.data),
                search=int(d_search7.data),
                search_dot=int(d_sdot7.data),
                nworld=nworld,
                nv=nv,
                njmax=njmax_mj,
                nC=int(m_h["nC_const"]),
                opt_impratio_len=int(d_impratio.shape[0]),
                contact_dim_len=int(d_cdim.shape[0]),
                s0_M=int(d_M1.strides[0]) >> 2,
                s0_qfrc_smooth=int(d_qs5.strides[0]) >> 2,
                s0_contact_efc_addr=int(d_cea.strides[0]) >> 2,
                s0_efc_type=int(d_etype.strides[0]) >> 2,
                s0_efc_id=int(d_eid.strides[0]) >> 2,
                s0_J=int(d_J0.strides[0]) >> 2,
                s1_J=int(d_J0.strides[1]) >> 2,
                s0_D=int(d_D2.strides[0]) >> 2,
                s0_aref=int(d_aref0.strides[0]) >> 2,
                s0_floss=int(d_floss2.strides[0]) >> 2,
                s0_qacc=int(d_qacc0.strides[0]) >> 2,
                s0_Jaref=int(d_ja0.strides[0]) >> 2,
                s0_Ma=int(d_Ma1.strides[0]) >> 2,
                s0_efc_force=int(d_force2.strides[0]) >> 2,
                s0_efc_state=int(d_state2.strides[0]) >> 2,
                s0_qfrc_constraint=int(d_qfrc3.strides[0]) >> 2,
                s0_grad=int(d_grad5.strides[0]) >> 2,
                s0_H=int(d_H6.strides[0]) >> 2,
                s1_H=int(d_H6.strides[1]) >> 2,
                s0_search=int(d_search7.strides[0]) >> 2,
            )
            args_size = ctypes.sizeof(DenseEllipticSolveInitArgs)
        else:
            from warp._src.hip_persistent_solver import (  # noqa: PLC0415
                DenseSolveInitArgs,
                get_or_compile_dense_solve_init,
            )

            fn_ptr = get_or_compile_dense_solve_init(
                device,
                runtime,
                tile_size=tile_size,
                nv_const=nv,
                upper=bool(m_chol["upper"]),
                st_sat=int(m_uefc["STATE_SATISFIED"]),
                st_quad=int(m_uefc["STATE_QUADRATIC"]),
                st_lneg=int(m_uefc["STATE_LINEARNEG"]),
                st_lpos=int(m_uefc["STATE_LINEARPOS"]),
            )
            if not fn_ptr:
                continue

            args_obj = DenseSolveInitArgs(
                M_mulm_rowadr=int(d_rowadr_m.data),
                M_mulm_entry=int(d_entry_m.data),
                M_in=int(d_M1.data),
                M_colind=int(d_m_colind.data),
                M_hinit_i=int(d_m_hinit_i.data),
                ne_in=int(d_ne2.data),
                nf_in=int(d_nf2.data),
                nefc_in=int(d_nefc0.data),
                qfrc_smooth=int(d_qs5.data),
                efc_J=int(d_J0.data),
                efc_D=int(d_D2.data),
                efc_aref=int(d_aref0.data),
                efc_frictionloss=int(d_floss2.data),
                qacc=int(d_qacc0.data),
                done=int(d_done1.data),
                Jaref=int(d_ja0.data),
                Ma=int(d_Ma1.data),
                efc_force=int(d_force2.data),
                efc_state=int(d_state2.data),
                qfrc_constraint=int(d_qfrc3.data),
                grad=int(d_grad5.data),
                grad_dot=int(d_gdot4.data),
                newton_decrement=int(d_ndec4.data),
                grad_scale=int(d_gscale4.data),
                search_unchanged=int(d_su4.data),
                H=int(d_H6.data),
                search=int(d_search7.data),
                search_dot=int(d_sdot7.data),
                nworld=nworld,
                nv=nv,
                njmax=njmax_mj,
                nC=int(m_h["nC_const"]),
                s0_M=int(d_M1.strides[0]) >> 2,
                s0_qfrc_smooth=int(d_qs5.strides[0]) >> 2,
                s0_J=int(d_J0.strides[0]) >> 2,
                s1_J=int(d_J0.strides[1]) >> 2,
                s0_D=int(d_D2.strides[0]) >> 2,
                s0_aref=int(d_aref0.strides[0]) >> 2,
                s0_floss=int(d_floss2.strides[0]) >> 2,
                s0_qacc=int(d_qacc0.strides[0]) >> 2,
                s0_Jaref=int(d_ja0.strides[0]) >> 2,
                s0_Ma=int(d_Ma1.strides[0]) >> 2,
                s0_efc_force=int(d_force2.strides[0]) >> 2,
                s0_efc_state=int(d_state2.strides[0]) >> 2,
                s0_qfrc_constraint=int(d_qfrc3.strides[0]) >> 2,
                s0_grad=int(d_grad5.strides[0]) >> 2,
                s0_H=int(d_H6.strides[0]) >> 2,
                s1_H=int(d_H6.strides[1]) >> 2,
                s0_search=int(d_search7.strides[0]) >> 2,
            )
            args_size = ctypes.sizeof(DenseSolveInitArgs)

        total_bytes = 16 + args_size
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(total_bytes))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

        grid_arr = (ctypes.c_uint32 * 3)((nworld + 3) // 4, 1, 1)
        block_arr = (ctypes.c_uint32 * 3)(128, 1, 1)
        ret = int(
            core.wp_hip_graph_kernel_node_set_info(
                ctypes.c_void_p(chain_nodes[0]),
                ctypes.c_void_p(fn_ptr),
                grid_arr,
                block_arr,
                ctypes.c_uint32(0),
                ctypes.c_void_p(host_buf),
            )
        )
        if ret != ok_ret:
            continue

        for node_ptr in chain_nodes[1:]:
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(node_ptr))
        fused += 1
        break

    return None if match_only_cond_node else fused


def plan_conditional_body(body_graph, device, runtime) -> dict[str, int]:
    """Run gfx1201 HIP graph planner Passes 1 & 2 on a conditional body graph.

    Called from context.py right before wp_cuda_graph_check_conditional_body().
    Safe no-op when disabled via WARP_HIP_GRAPH_PLANNER=0, on non-gfx1201 devices,
    or if native graph inspection exports are absent from warp.so.
    """
    summary = {
        "pass14_persistent_solver": 0,
        "pass1_cholesky": 0,
        "pass6_chol_done": 0,
        "pass2_zero_force": 0,
        "pass5_force_grad": 0,
        "pass7_linesearch_efc": 0,
        "pass3_seed_gram": 0,
        "parent_force_grad": 0,
        "pass8_rne": 0,
        "pass9_passive": 0,
        "pass11_muljac_efc": 0,
        "pass12_cacc": 0,
    }
    if os.environ.get("WARP_HIP_GRAPH_PLANNER", "1") == "0":
        return summary
    if not device.is_hip or device.arch_str.partition(":")[0] != "gfx1201":
        return summary
    body_ptr = int(body_graph.value) if hasattr(body_graph, "value") else int(body_graph or 0)
    if not body_ptr:
        return summary

    core = runtime.core
    if not _ensure_native_api(core):
        return summary

    body_nodes = _get_graph_nodes(core, body_ptr)
    body_edges = _get_graph_edges(core, body_ptr)
    if not body_nodes or body_edges is None:
        return summary

    body_kernels: dict[int, _KernelNodeInfo] = {}
    ok_ret: int | None = None
    for node_ptr in body_nodes:
        kinfo, ret = _inspect_kernel_node(core, node_ptr)
        if kinfo is not None:
            body_kernels[node_ptr] = kinfo
            if ok_ret is None and ret is not None:
                ok_ret = ret
    if not body_kernels or ok_ret is None:
        return summary

    parent_ptr = core.wp_hip_graph_get_conditional_parent(ctypes.c_void_p(body_ptr))
    cond_ptr = core.wp_hip_graph_get_conditional_node(ctypes.c_void_p(body_ptr))
    parent_graph = int(parent_ptr) if parent_ptr else 0
    cond_node = int(cond_ptr) if cond_ptr else 0
    owner_graph = parent_graph if parent_graph else body_ptr

    nsolving_ptr = 0
    for ki in body_kernels.values():
        if ki.meta is not None and ki.meta.role == "solve_done":
            nd = _read_array_desc(ki.kernel_params, int(ki.meta.info["nsolving_idx"]))
            if nd is not None and nd.data:
                nsolving_ptr = int(nd.data)
                break

    if parent_graph:
        summary["pass11_muljac_efc"] = _plan_pass11_muljac_efc(
            core, device.ordinal, parent_graph, body_kernels, ok_ret
        )
        summary["pass11c_solve_init"] = _plan_pass11c_solve_init_fusion(
            core, device.ordinal, parent_graph, cond_node, nsolving_ptr, ok_ret
        )

    init_fuse: dict[str, Any] | None = None
    if (
        parent_graph
        and cond_node
        and os.environ.get("WARP_HIP_FUSED_INIT_SOLVE", "1") != "0"
        and os.environ.get("WARP_HIP_SOLVE_INIT_FUSION", "1") != "0"
        and os.environ.get("WARP_HIP_PERSISTENT_SOLVER", "1") != "0"
    ):
        init_fuse = _plan_pass14b_dense_solve_init(
            core, device, runtime, parent_graph, body_kernels, ok_ret, match_only_cond_node=cond_node
        )

    body_fwd, _ = _build_adj(body_edges)

    sidebands_by_a_sig: dict[tuple, array_t] = {}
    p14_res = _plan_pass14_persistent_wave32_solver(
        core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
        init_fuse=init_fuse,
        parent_graph=parent_graph,
        cond_node=cond_node,
    )
    if p14_res == 2:
        summary["pass14_persistent_solver"] = 1
        summary["pass14b_dense_solve_init"] = 1
        summary["pass14_fused_init_solve"] = 1
    else:
        summary["pass14_persistent_solver"] = p14_res
        if parent_graph:
            summary["pass14b_dense_solve_init"] = _plan_pass14b_dense_solve_init(
                core, device, runtime, parent_graph, body_kernels, ok_ret
            )
    if summary["pass14_persistent_solver"] == 0:
        summary["pass1_cholesky"] = _plan_pass1_cholesky_sideband(
            core, device.ordinal, parent_graph, cond_node, body_kernels, body_fwd, ok_ret, sidebands_by_a_sig
        )
        summary["pass6_chol_done"] = _plan_pass6_chol_done_fusion(
            core, device.ordinal, owner_graph, body_ptr, ok_ret
        )
        summary["pass2_zero_force"] = _plan_pass2_zero_force_fusion(
            core, device.ordinal, owner_graph, body_ptr, body_kernels, body_fwd, ok_ret
        )
        summary["pass5_force_grad"] = _plan_pass5_force_grad_fusion(
            core, device.ordinal, owner_graph, body_ptr, ok_ret
        )
        summary["pass7_linesearch_efc"] = _plan_pass7_linesearch_efc_fusion(
            core, device.ordinal, owner_graph, body_ptr, ok_ret
        )
        summary["pass4_concurrent"] = _plan_pass4_disjoint_concurrency(core, device.ordinal, body_ptr)
    if parent_graph:
        p_nodes = _get_graph_nodes(core, parent_graph)
        p_edges = _get_graph_edges(core, parent_graph)
        if p_nodes and p_edges is not None:
            p_kernels: dict[int, _KernelNodeInfo] = {}
            for pn in p_nodes:
                pki, _ = _inspect_kernel_node(core, pn)
                if pki is not None:
                    p_kernels[pn] = pki
            p_fwd, p_rev = _build_adj(p_edges)
            summary["pass3_seed_gram"] = _plan_pass3_seed_gram_fusion(
                core, device.ordinal, parent_graph, p_kernels, p_fwd, p_rev, sidebands_by_a_sig, ok_ret
            )
            if summary["pass3_seed_gram"] > 0:
                p_nodes = _get_graph_nodes(core, parent_graph)
                p_edges = _get_graph_edges(core, parent_graph)
                if p_nodes and p_edges is not None:
                    p_kernels = {}
                    for pn in p_nodes:
                        pki, _ = _inspect_kernel_node(core, pn)
                        if pki is not None:
                            p_kernels[pn] = pki
                    p_fwd, _ = _build_adj(p_edges)
            summary["parent_zero_force"] = _plan_pass2_zero_force_fusion(
                core, device.ordinal, parent_graph, parent_graph, p_kernels, p_fwd, ok_ret
            )
            summary["parent_force_grad"] = _plan_pass5_force_grad_fusion(
                core, device.ordinal, parent_graph, parent_graph, ok_ret
            )
            summary["pass8_rne"] = _plan_pass8_rne_fusion(core, device.ordinal, parent_graph, ok_ret)
            summary["pass9_passive"] = _plan_pass9_passive_fusion(core, device.ordinal, parent_graph, ok_ret)
            summary["pass12_cacc"] = _plan_pass12_cacc_fusion(core, device.ordinal, parent_graph, ok_ret)
    return summary
