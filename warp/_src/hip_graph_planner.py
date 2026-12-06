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
_NODE_TYPE_MEMCPY = 1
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
_RW_TAG_MULJAC_SPARSE_NONCOMPACT = -112
_RW_TAG_DEAD_GUARD = -113
_RW_TAG_ROW_LDS_ATOMIC = -114
_RW_TAG_CSR_COPY = -115
_RW_TAG_CSR_SPMV = -116
_RW_TAG_CONTACT_JAC_DENSE = -117
_RW_TAG_CONTACT_UPDATE = -118
_RW_TAG_ZERO_EFC_COUNTS = -119
_RW_TAG_EQ_JOINT_DENSE = -120
_RW_TAG_FRIC_DOF_DENSE = -121
_RW_TAG_LIM_SH_DENSE = -122
_RW_TAG_KIN2_BODY = -123
_RW_TAG_KIN2_GEOM = -124
_RW_TAG_KIN2_SITE = -125
_RW_TAG_TRANSMISSION = -129
_RW_TAG_KIN_BRANCH = -130
_RW_TAG_COMVEL_ROOT = -131
_RW_TAG_COMVEL_BRANCH = -132
_RW_TAG_QDERIV_VEL = -133
_RW_TAG_QDERIV_SPARSE = -134
_RW_TAG_QDERIV_PASSIVE = -135
_RW_TAG_SUBTREE_COM = -136
_RW_TAG_SUBTREE_COM_WORLD = -137
_RW_TAG_CINERT = -138
_RW_TAG_CDOF = -139
_RW_TAG_CAM_L2G = -140
_RW_TAG_LIGHT_L2G = -141
_RW_TAG_CHOL_SOLVE_BLOCK = -142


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


_HIP_MEMCPY_FN: Any = False
_HIP_EXCHANGE_CAPTURE_MODE_FN: Any = False
_HIP_OOB_STREAM: Any = False
_HIP_MEMCPY_ASYNC_FN: Any = None
_HIP_STREAM_SYNC_FN: Any = None


class _HipRelaxedCaptureMode:
    """Temporarily set hipStreamCaptureModeRelaxed (2) so out-of-band D2H + module load work safely during capture."""

    def __init__(self):
        self._old_mode = ctypes.c_int(2)
        self._exchanged = False

    def __enter__(self):
        global _HIP_EXCHANGE_CAPTURE_MODE_FN
        if _HIP_EXCHANGE_CAPTURE_MODE_FN is False:
            fn = None
            for lib_name in (None, "libamdhip64.so"):
                try:
                    lib = (
                        ctypes.CDLL(lib_name)
                        if lib_name is None
                        else ctypes.CDLL(lib_name, mode=getattr(os, "RTLD_NOLOAD", 4))
                    )
                    cand = getattr(lib, "hipThreadExchangeStreamCaptureMode", None)
                    if cand is not None:
                        cand.argtypes = [ctypes.POINTER(ctypes.c_int)]
                        cand.restype = ctypes.c_int
                        fn = cand
                        break
                except OSError:
                    continue
            _HIP_EXCHANGE_CAPTURE_MODE_FN = fn
        if _HIP_EXCHANGE_CAPTURE_MODE_FN is not None:
            mode = ctypes.c_int(2)  # hipStreamCaptureModeRelaxed
            if int(_HIP_EXCHANGE_CAPTURE_MODE_FN(ctypes.byref(mode))) == 0:
                self._old_mode = mode
                self._exchanged = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._exchanged and _HIP_EXCHANGE_CAPTURE_MODE_FN is not None:
            mode = ctypes.c_int(self._old_mode.value)
            _HIP_EXCHANGE_CAPTURE_MODE_FN(ctypes.byref(mode))
        return False


def _ensure_hip_oob_stream():
    global _HIP_OOB_STREAM, _HIP_MEMCPY_ASYNC_FN, _HIP_STREAM_SYNC_FN
    if _HIP_OOB_STREAM is not False:
        return _HIP_OOB_STREAM
    _HIP_OOB_STREAM = None
    for lib_name in (None, "libamdhip64.so"):
        try:
            lib = (
                ctypes.CDLL(lib_name)
                if lib_name is None
                else ctypes.CDLL(lib_name, mode=getattr(os, "RTLD_NOLOAD", 4))
            )
            cr = getattr(lib, "hipStreamCreateWithFlags", None)
            mc = getattr(lib, "hipMemcpyAsync", None)
            sy = getattr(lib, "hipStreamSynchronize", None)
            if cr is not None and mc is not None and sy is not None:
                cr.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
                cr.restype = ctypes.c_int
                mc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
                mc.restype = ctypes.c_int
                sy.argtypes = [ctypes.c_void_p]
                sy.restype = ctypes.c_int
                s = ctypes.c_void_p()
                # hipStreamNonBlocking == 1
                if int(cr(ctypes.byref(s), ctypes.c_uint(1))) == 0 and s.value:
                    _HIP_OOB_STREAM = int(s.value)
                    _HIP_MEMCPY_ASYNC_FN = mc
                    _HIP_STREAM_SYNC_FN = sy
                break
        except OSError:
            continue
    return _HIP_OOB_STREAM


def _hip_memcpy_d2h(dev_ptr: int, nbytes: int) -> bytes | None:
    """Copy a small device buffer to host bytes via out-of-band non-blocking stream (safe during stream capture)."""
    if not dev_ptr or nbytes <= 0 or nbytes > 65536:
        return None
    buf = (ctypes.c_ubyte * nbytes)()
    with _HipRelaxedCaptureMode():
        s = _ensure_hip_oob_stream()
        if s and _HIP_MEMCPY_ASYNC_FN is not None and _HIP_STREAM_SYNC_FN is not None:
            # hipMemcpyDeviceToHost == 2
            if int(_HIP_MEMCPY_ASYNC_FN(ctypes.byref(buf), ctypes.c_void_p(dev_ptr), ctypes.c_size_t(nbytes), 2, ctypes.c_void_p(s))) != 0:
                return None
            if int(_HIP_STREAM_SYNC_FN(ctypes.c_void_p(s))) != 0:
                return None
            return bytes(buf)
        global _HIP_MEMCPY_FN
        if _HIP_MEMCPY_FN is False:
            fn = None
            for lib_name in (None, "libamdhip64.so"):
                try:
                    lib = (
                        ctypes.CDLL(lib_name)
                        if lib_name is None
                        else ctypes.CDLL(lib_name, mode=getattr(os, "RTLD_NOLOAD", 4))
                    )
                    cand = getattr(lib, "hipMemcpy", None)
                    if cand is not None:
                        cand.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                        cand.restype = ctypes.c_int
                        fn = cand
                        break
                except OSError:
                    continue
            _HIP_MEMCPY_FN = fn
        if _HIP_MEMCPY_FN is None:
            return None
        if int(_HIP_MEMCPY_FN(ctypes.byref(buf), ctypes.c_void_p(dev_ptr), ctypes.c_size_t(nbytes), 2)) != 0:
            return None
        return bytes(buf)


def _hip_memcpy_h2d(dev_ptr: int, data: bytes) -> bool:
    """Copy a small host buffer to device memory via out-of-band non-blocking stream."""
    if not dev_ptr or not data:
        return False
    buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    with _HipRelaxedCaptureMode():
        s = _ensure_hip_oob_stream()
        if s and _HIP_MEMCPY_ASYNC_FN is not None and _HIP_STREAM_SYNC_FN is not None:
            # hipMemcpyHostToDevice == 1
            if int(_HIP_MEMCPY_ASYNC_FN(ctypes.c_void_p(dev_ptr), ctypes.byref(buf), ctypes.c_size_t(len(data)), 1, ctypes.c_void_p(s))) != 0:
                return False
            return int(_HIP_STREAM_SYNC_FN(ctypes.c_void_p(s))) == 0
        if _HIP_MEMCPY_FN is False or _HIP_MEMCPY_FN is None:
            return False
        return int(_HIP_MEMCPY_FN(ctypes.c_void_p(dev_ptr), ctypes.byref(buf), ctypes.c_size_t(len(data)), 1)) == 0


def _get_hip_memset_node_span(node_ptr: int) -> tuple[int, int] | None:
    """Return (dst_ptr, nbytes) for a hipGraphNodeTypeMemset node, or None if unavailable."""
    info = _get_hip_memset_node_info(node_ptr)
    if info is None:
        return None
    return (info[0], info[1])


class _HipPos(ctypes.Structure):
    _fields_ = [("x", ctypes.c_size_t), ("y", ctypes.c_size_t), ("z", ctypes.c_size_t)]


class _HipPitchedPtr(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p),
        ("pitch", ctypes.c_size_t),
        ("xsize", ctypes.c_size_t),
        ("ysize", ctypes.c_size_t),
    ]


class _HipExtent(ctypes.Structure):
    _fields_ = [("width", ctypes.c_size_t), ("height", ctypes.c_size_t), ("depth", ctypes.c_size_t)]


class _HipMemcpy3DParms(ctypes.Structure):
    _fields_ = [
        ("srcArray", ctypes.c_void_p),
        ("srcPos", _HipPos),
        ("srcPtr", _HipPitchedPtr),
        ("dstArray", ctypes.c_void_p),
        ("dstPos", _HipPos),
        ("dstPtr", _HipPitchedPtr),
        ("extent", _HipExtent),
        ("kind", ctypes.c_int),
    ]


_HIP_GRAPH_MEMCPY_GET_PARAMS_FN: Any = False


def _get_hip_memcpy_node_spans(node_ptr: int) -> tuple[int, int, int] | None:
    """Return (src_ptr, dst_ptr, nbytes) for a linear hipGraphNodeTypeMemcpy node, or None."""
    global _HIP_GRAPH_MEMCPY_GET_PARAMS_FN
    if _HIP_GRAPH_MEMCPY_GET_PARAMS_FN is False:
        fn = None
        for lib_name in (None, "libamdhip64.so"):
            try:
                lib = (
                    ctypes.CDLL(lib_name)
                    if lib_name is None
                    else ctypes.CDLL(lib_name, mode=getattr(os, "RTLD_NOLOAD", 4))
                )
                cand = getattr(lib, "hipGraphMemcpyNodeGetParams", None)
                if cand is not None:
                    cand.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HipMemcpy3DParms)]
                    cand.restype = ctypes.c_int
                    fn = cand
                    break
            except OSError:
                continue
        _HIP_GRAPH_MEMCPY_GET_PARAMS_FN = fn
    if _HIP_GRAPH_MEMCPY_GET_PARAMS_FN is None or not node_ptr:
        return None
    mp = _HipMemcpy3DParms()
    if int(_HIP_GRAPH_MEMCPY_GET_PARAMS_FN(ctypes.c_void_p(node_ptr), ctypes.byref(mp))) != 0:
        return None
    if mp.srcArray or mp.dstArray:
        return None
    src = int(mp.srcPtr.ptr or 0)
    dst = int(mp.dstPtr.ptr or 0)
    w = int(mp.extent.width)
    h = max(int(mp.extent.height), 1)
    d = max(int(mp.extent.depth), 1)
    pitch = max(int(mp.dstPtr.pitch), int(mp.srcPtr.pitch), w)
    nbytes = w if (h == 1 and d == 1) else pitch * h * d
    if nbytes <= 0:
        return None
    return (src, dst, nbytes)


def _is_builtin_1block_helper(ki: _KernelNodeInfo) -> tuple[bool, tuple[int, int] | None]:
    """Recognize warp.so's built-in 1-block fill / conditional-set helper kernels."""
    if ki.meta is not None or ki.grid != (1, 1, 1):
        return False, None
    if ki.block == (32, 1, 1):
        # Built-in HIP conditional-handle eval/set kernel (writes only internal conditional handle).
        return True, None
    if ki.block == (256, 1, 1) and ki.kernel_params:
        # Built-in array fill kernel: (dst_ptr, fill_val, count) — conservatively span count * 16 bytes.
        p0 = _read_param_ptr(ki.kernel_params, 0)
        p2 = _read_param_ptr(ki.kernel_params, 2)
        if p0 and p2:
            dst_val = int(ctypes.c_uint64.from_address(p0).value)
            cnt_val = int(ctypes.c_uint64.from_address(p2).value)
            if dst_val and 0 < cnt_val <= (1 << 30):
                return True, (dst_val, cnt_val * 16)
    return False, None


# Maps device_ordinal -> (synth_func_ptrs, pre_planner_read_spans) for Pass 15b soundness.
_PLANNER_SYNTH_SAFE_STATE: dict[int, tuple[set[int], list[tuple[int, int]]]] = {}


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

# Global dead-guard registry: hipFunction_t (int) -> {"kind": 1|2, "in_idx": int, "out_idx": int, "preds": tuple[(idx, op, val), ...]}
_DEAD_GUARD_REGISTRY: dict[int, dict[str, Any]] = {}

# Global 2D row-LDS-atomic registry: hipFunction_t (int) -> {"tag": str, "num_args": int, "has_non_target_writes": bool, "target_indices": tuple[int, ...], "arg_sizes": tuple[int, ...]}
_ROW_LDS_ATOMIC_REGISTRY: dict[int, dict[str, Any]] = {}
_ROW_LDS_TAG_FUNCS: dict[str, list[int]] = defaultdict(list)
_FUSED_2LDS_CACHE: dict[tuple, tuple[int, int]] = {}

# Global CSR row-copy & CSR SpMV registries for Pass 17 producer-consumer fusion
_CSR_COPY_REGISTRY: dict[int, dict[str, Any]] = {}
_CSR_SPMV_REGISTRY: dict[int, dict[str, Any]] = {}
_FUSED_CSRCOPY_SPMV_CACHE: dict[tuple, tuple[int, int]] = {}

# Global dense contact jac + contact update registries for Pass 18 fusion
_CONTACT_JAC_DENSE_REGISTRY: dict[int, dict[str, Any]] = {}
_CONTACT_UPDATE_REGISTRY: dict[int, dict[str, Any]] = {}
_FUSED_CJAC_CUPDATE_CACHE: dict[tuple, tuple[int, int]] = {}

# Global dense non-contact constraint registries for Pass 19 fusion
_ZERO_EFC_COUNTS_REGISTRY: dict[int, dict[str, Any]] = {}
_EQ_JOINT_DENSE_REGISTRY: dict[int, dict[str, Any]] = {}
_FRIC_DOF_DENSE_REGISTRY: dict[int, dict[str, Any]] = {}
_LIM_SH_DENSE_REGISTRY: dict[int, dict[str, Any]] = {}
_FUSED_NONCONTACT_EFC_CACHE: dict[tuple, tuple[int, int]] = {}

# Global kinematics2 local-to-global registries for Pass 20 fusion
_KIN2_BODY_REGISTRY: dict[int, int] = {}
_KIN2_GEOM_REGISTRY: dict[int, int] = {}
_KIN2_SITE_REGISTRY: dict[int, int] = {}
_FUSED_KIN2_CACHE: dict[tuple, tuple[int, int]] = {}

# Global transmission registry for Pass 21 all-tendon coalesced rewrite
_TRANSMISSION_REGISTRY: dict[int, dict[str, Any]] = {}
_FUSED_TENDON_TRN_CACHE: dict[tuple, tuple[int, int]] = {}
_TENDON_TRN_TABLES_CACHE: dict[tuple, Any] = {}

# Global shared-tree branch registries for Pass 22 1-thread/world topological collapse
_KIN_BRANCH_REGISTRY: dict[int, dict[str, Any]] = {}
_COMVEL_ROOT_REGISTRY: dict[int, int] = {}
_COMVEL_BRANCH_REGISTRY: dict[int, dict[str, Any]] = {}
_TOPO_COLLAPSE_CACHE: dict[tuple, tuple[int, int]] = {}

# Global deriv_smooth_vel registries for Pass 23 fusion
_QDERIV_VEL_REGISTRY: dict[int, dict[str, Any]] = {}
# Graph nodes whose preceding zero-memset was absorbed by Pass 2 (patched to a
# store-only sibling that fully overwrites its output rows).
_STORE_ONLY_ZEROED_NODES: set[int] = set()
_QDERIV_SPARSE_REGISTRY: dict[int, int] = {}
_QDERIV_PASSIVE_REGISTRY: dict[int, dict[str, Any]] = {}
_FUSED_DERIV_SMOOTH_CACHE: dict[tuple, tuple[int, int]] = {}

# Global com_pos + camlight registries for Pass 24 fusion
_SUBTREE_COM_REGISTRY: dict[int, int] = {}
_SUBTREE_COM_WORLD_REGISTRY: dict[int, int] = {}
_CINERT_REGISTRY: dict[int, int] = {}
_CDOF_REGISTRY: dict[int, dict[str, Any]] = {}
_CAM_L2G_REGISTRY: dict[int, dict[str, Any]] = {}
_LIGHT_L2G_REGISTRY: dict[int, dict[str, Any]] = {}
_FUSED_COMPOS_CAMLIGHT_CACHE: dict[tuple, tuple[int, int]] = {}

# Global small-N Cholesky+solve block registry for Pass 25 subwave-16 packing
_CHOL_SOLVE_BLOCK_REGISTRY: dict[int, dict[str, Any]] = {}
_SUBWAVE16_CHOL_CACHE: dict[tuple, tuple[int, int]] = {}

# Capture-time dead-buffer candidates from bypassed dead kernels: device_ordinal -> (list[(ptr, nbytes)], list[body_ptr])
_DEAD_BUFFER_CANDIDATES: dict[int, tuple[list[tuple[int, int]], list[int]]] = {}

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
        _RW_TAG_MULJAC_SPARSE_NONCOMPACT,
        _RW_TAG_DEAD_GUARD,
        _RW_TAG_ROW_LDS_ATOMIC,
        _RW_TAG_CSR_COPY,
        _RW_TAG_CSR_SPMV,
        _RW_TAG_CONTACT_JAC_DENSE,
        _RW_TAG_CONTACT_UPDATE,
        _RW_TAG_ZERO_EFC_COUNTS,
        _RW_TAG_EQ_JOINT_DENSE,
        _RW_TAG_FRIC_DOF_DENSE,
        _RW_TAG_LIM_SH_DENSE,
        _RW_TAG_KIN2_BODY,
        _RW_TAG_KIN2_GEOM,
        _RW_TAG_KIN2_SITE,
        _RW_TAG_TRANSMISSION,
        _RW_TAG_KIN_BRANCH,
        _RW_TAG_COMVEL_ROOT,
        _RW_TAG_COMVEL_BRANCH,
        _RW_TAG_QDERIV_VEL,
        _RW_TAG_QDERIV_SPARSE,
        _RW_TAG_QDERIV_PASSIVE,
        _RW_TAG_SUBTREE_COM,
        _RW_TAG_SUBTREE_COM_WORLD,
        _RW_TAG_CINERT,
        _RW_TAG_CDOF,
        _RW_TAG_CAM_L2G,
        _RW_TAG_LIGHT_L2G,
        _RW_TAG_CHOL_SOLVE_BLOCK,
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
                elif v == _RW_TAG_MULJAC_SPARSE_NONCOMPACT and plen == 11:
                    _ELLIPTIC_ROLE_REGISTRY[addr] = GraphRoleMeta(
                        role="mul_jac_vec_sparse_noncompact",
                        sibling_func=0,
                        num_args=p[10],
                        kernel_dim=3,
                        info={
                            "role": "mul_jac_vec_sparse_noncompact",
                            "nefc_idx": p[0], "rownnz_idx": p[1], "rowadr_idx": p[2], "colind_idx": p[3],
                            "j_idx": p[4], "njmax_idx": p[5], "vec_idx": p[6], "skip_idx": p[7],
                            "out_idx": p[8], "aref_idx": p[9], "num_args": p[10],
                        },
                    )
                elif v == _RW_TAG_DEAD_GUARD and plen >= 4:
                    kind = int(p[0])
                    in_idx = int(p[1])
                    out_idx = int(p[2])
                    n_preds = int(p[3])
                    if n_preds > 0 and plen == 4 + 3 * n_preds:
                        preds = tuple(
                            (int(p[4 + 3 * k]), int(p[5 + 3 * k]), int(p[6 + 3 * k]))
                            for k in range(n_preds)
                        )
                        _DEAD_GUARD_REGISTRY[addr] = {
                            "kind": kind,
                            "in_idx": in_idx,
                            "out_idx": out_idx,
                            "preds": preds,
                        }
                elif v == _RW_TAG_ROW_LDS_ATOMIC and plen >= 7:
                    tag_int = (
                        (int(p[0]) & 0xFFFF)
                        | ((int(p[1]) & 0xFFFF) << 16)
                        | ((int(p[2]) & 0xFFFF) << 32)
                        | ((int(p[3]) & 0xFFFF) << 48)
                    )
                    tag_hex = f"{tag_int:016x}"
                    num_args = int(p[4])
                    has_ntw = bool(p[5])
                    n_targets = int(p[6])
                    if n_targets in (1, 2) and plen == 7 + n_targets + num_args:
                        t_indices = tuple(int(p[7 + k]) for k in range(n_targets))
                        a_sizes = tuple(int(p[7 + n_targets + k]) for k in range(num_args))
                        _ROW_LDS_ATOMIC_REGISTRY[addr] = {
                            "tag": tag_hex,
                            "num_args": num_args,
                            "has_non_target_writes": has_ntw,
                            "target_indices": t_indices,
                            "arg_sizes": a_sizes,
                        }
                        if addr not in _ROW_LDS_TAG_FUNCS[tag_hex]:
                            _ROW_LDS_TAG_FUNCS[tag_hex].append(addr)
                elif v == _RW_TAG_CSR_COPY and plen >= 7:
                    tag_int = (
                        (int(p[0]) & 0xFFFF)
                        | ((int(p[1]) & 0xFFFF) << 16)
                        | ((int(p[2]) & 0xFFFF) << 32)
                        | ((int(p[3]) & 0xFFFF) << 48)
                    )
                    tag_hex = f"{tag_int:016x}"
                    num_args = int(p[4])
                    col_out_idx = int(p[5])
                    val_out_idx = int(p[6])
                    if plen == 7 + num_args:
                        a_sizes = tuple(int(p[7 + k]) for k in range(num_args))
                        _CSR_COPY_REGISTRY[addr] = {
                            "tag": tag_hex,
                            "num_args": num_args,
                            "col_out_idx": col_out_idx,
                            "val_out_idx": val_out_idx,
                            "arg_sizes": a_sizes,
                        }
                elif v == _RW_TAG_CSR_SPMV and plen in (7, 8):
                    _CSR_SPMV_REGISTRY[addr] = {
                        "rownnz_idx": int(p[0]),
                        "rowadr_idx": int(p[1]),
                        "col_idx": int(p[2]),
                        "val_idx": int(p[3]),
                        "vec_idx": int(p[4]),
                        "out_idx": int(p[5]),
                        "num_args": int(p[6]),
                        "topo_is_2d": bool(p[7]) if plen >= 8 else True,
                    }
                elif v == _RW_TAG_CONTACT_JAC_DENSE and plen == 4:
                    _CONTACT_JAC_DENSE_REGISTRY[addr] = {
                        "nv_pad": int(p[0]),
                        "is_elliptic": bool(p[1]),
                        "nmaxcondim": int(p[2]),
                        "num_args": int(p[3]),
                    }
                elif v == _RW_TAG_CONTACT_UPDATE and plen == 6:
                    _CONTACT_UPDATE_REGISTRY[addr] = {
                        "is_elliptic": bool(p[0]),
                        "ct_frictionless": int(p[1]),
                        "ct_pyramidal": int(p[2]),
                        "ct_elliptic": int(p[3]),
                        "refsafe_bit": int(p[4]),
                        "num_args": int(p[5]),
                    }
                elif v == _RW_TAG_ZERO_EFC_COUNTS and plen == 1:
                    _ZERO_EFC_COUNTS_REGISTRY[addr] = {"num_args": int(p[0])}
                elif v == _RW_TAG_EQ_JOINT_DENSE and plen == 3:
                    _EQ_JOINT_DENSE_REGISTRY[addr] = {
                        "ct_equality": int(p[0]),
                        "refsafe_bit": int(p[1]),
                        "num_args": int(p[2]),
                    }
                elif v == _RW_TAG_FRIC_DOF_DENSE and plen == 3:
                    _FRIC_DOF_DENSE_REGISTRY[addr] = {
                        "ct_fric_dof": int(p[0]),
                        "refsafe_bit": int(p[1]),
                        "num_args": int(p[2]),
                    }
                elif v == _RW_TAG_LIM_SH_DENSE and plen == 3:
                    _LIM_SH_DENSE_REGISTRY[addr] = {
                        "ct_lim_jnt": int(p[0]),
                        "refsafe_bit": int(p[1]),
                        "num_args": int(p[2]),
                    }
                elif v == _RW_TAG_KIN2_BODY and plen == 1:
                    _KIN2_BODY_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_KIN2_GEOM and plen == 1:
                    _KIN2_GEOM_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_KIN2_SITE and plen == 1:
                    _KIN2_SITE_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_TRANSMISSION and plen == 2:
                    _TRANSMISSION_REGISTRY[addr] = {
                        "trn_tendon": int(p[0]),
                        "num_args": int(p[1]),
                    }
                elif v == _RW_TAG_KIN_BRANCH and plen == 5:
                    _KIN_BRANCH_REGISTRY[addr] = {
                        "jt_free": int(p[0]),
                        "jt_ball": int(p[1]),
                        "jt_slide": int(p[2]),
                        "jt_hinge": int(p[3]),
                        "num_args": int(p[4]),
                    }
                elif v == _RW_TAG_COMVEL_ROOT and plen == 1:
                    _COMVEL_ROOT_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_COMVEL_BRANCH and plen == 4:
                    _COMVEL_BRANCH_REGISTRY[addr] = {
                        "jt_free": int(p[0]),
                        "jt_ball": int(p[1]),
                        "enable_sleep": bool(p[2]),
                        "num_args": int(p[3]),
                    }
                elif v == _RW_TAG_QDERIV_VEL and plen == 11:
                    _QDERIV_VEL_REGISTRY[addr] = {
                        "gt_affine": int(p[0]),
                        "gt_muscle": int(p[1]),
                        "gt_dcmotor": int(p[2]),
                        "bt_affine": int(p[3]),
                        "bt_dcmotor": int(p[4]),
                        "dt_none": int(p[5]),
                        "tt_joint": int(p[6]),
                        "tt_jointinparent": int(p[7]),
                        "tt_tendon": int(p[8]),
                        "clampctrl_bit": int(p[9]),
                        "num_args": int(p[10]),
                    }
                elif v == _RW_TAG_QDERIV_SPARSE and plen == 1:
                    _QDERIV_SPARSE_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_QDERIV_PASSIVE and plen == 3:
                    _QDERIV_PASSIVE_REGISTRY[addr] = {
                        "damper_bit": int(p[0]),
                        "enable_sleep": bool(p[1]),
                        "num_args": int(p[2]),
                    }
                elif v == _RW_TAG_SUBTREE_COM and plen == 1:
                    _SUBTREE_COM_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_SUBTREE_COM_WORLD and plen == 1:
                    _SUBTREE_COM_WORLD_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_CINERT and plen == 1:
                    _CINERT_REGISTRY[addr] = int(p[0])
                elif v == _RW_TAG_CDOF and plen == 5:
                    _CDOF_REGISTRY[addr] = {
                        "jt_free": int(p[0]),
                        "jt_ball": int(p[1]),
                        "jt_slide": int(p[2]),
                        "jt_hinge": int(p[3]),
                        "num_args": int(p[4]),
                    }
                elif v == _RW_TAG_CAM_L2G and plen == 5:
                    _CAM_L2G_REGISTRY[addr] = {
                        "cl_track": int(p[0]),
                        "cl_trackcom": int(p[1]),
                        "cl_targetbody": int(p[2]),
                        "cl_targetbodycom": int(p[3]),
                        "num_args": int(p[4]),
                    }
                elif v == _RW_TAG_LIGHT_L2G and plen == 5:
                    _LIGHT_L2G_REGISTRY[addr] = {
                        "cl_track": int(p[0]),
                        "cl_trackcom": int(p[1]),
                        "cl_targetbody": int(p[2]),
                        "cl_targetbodycom": int(p[3]),
                        "num_args": int(p[4]),
                    }
                elif v == _RW_TAG_CHOL_SOLVE_BLOCK and plen == 3:
                    _CHOL_SOLVE_BLOCK_REGISTRY[addr] = {
                        "n": int(p[0]),
                        "upper": bool(p[1]),
                        "num_args": int(p[2]),
                    }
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
    # Conservative: if any called user function (transitively) may mutate arrays/structs
    # or uses a native snippet, treat all array params as potentially written.
    # Pure scalar or provably read-only array user functions cannot mutate arrays.
    _WRITE_TOKS = ("wp::array_store(", "wp::store(", "atomic_", "hip_atomic_", "tile_store(")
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
            if any(is_struct(a.type) for a in f_adj.args):
                may_touch_array = True
                break
            if any(is_array(a.type) for a in f_adj.args):
                f_blocks = getattr(f_adj, "blocks", None)
                if not f_blocks:
                    may_touch_array = True
                    break
                f_body = "\n".join(getattr(f_blocks[0], "body_forward", ()))
                if any(tok in f_body for tok in _WRITE_TOKS):
                    may_touch_array = True
                    break
            pending_funcs.extend(getattr(f_adj, "called_user_functions", ()))
        if may_touch_array:
            writes_out = list(all_arrays)
            _append_elliptic_rw_tags(adj, writes_out)
            _append_dead_guard_tag(adj, forward_body, label_to_idx, writes_out)
            _append_row_lds_atomic_tag(adj, writes_out)
            _append_csr_copy_spmv_tags(adj, writes_out)
            _append_contact_jac_update_tags(adj, forward_body, writes_out)
            _append_dense_noncontact_efc_tags(adj, forward_body, writes_out)
            _append_kinematics2_tags(adj, forward_body, writes_out)
            _append_transmission_tags(adj, forward_body, writes_out)
            _append_shared_tree_tags(adj, forward_body, writes_out)
            _append_deriv_smooth_vel_tags(adj, forward_body, writes_out)
            _append_compos_camlight_tags(adj, forward_body, writes_out)
            _append_chol_solve_block_tag(adj, forward_body, writes_out)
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
    _append_dead_guard_tag(adj, forward_body, label_to_idx, writes_out)
    _append_row_lds_atomic_tag(adj, writes_out)
    _append_csr_copy_spmv_tags(adj, writes_out)
    _append_contact_jac_update_tags(adj, forward_body, writes_out)
    _append_dense_noncontact_efc_tags(adj, forward_body, writes_out)
    _append_kinematics2_tags(adj, forward_body, writes_out)
    _append_transmission_tags(adj, forward_body, writes_out)
    _append_shared_tree_tags(adj, forward_body, writes_out)
    _append_deriv_smooth_vel_tags(adj, forward_body, writes_out)
    _append_compos_camlight_tags(adj, forward_body, writes_out)
    _append_chol_solve_block_tag(adj, forward_body, writes_out)
    return {"all": all_arrays, "writes": writes_out}


def _analyze_readonly_func_zero_outputs(func_obj, depth: int = 0) -> list[frozenset[tuple[int, int, int]] | None] | None:
    """Analyze a read-only @wp.func to determine which outputs are provably zero when given array params are all-zero."""
    if depth > 3:
        return None
    f_adj = getattr(func_obj, "adj", None)
    if (
        f_adj is None
        or getattr(func_obj, "native_snippet", None) is not None
        or getattr(f_adj, "uses_grad_call", False)
        or not getattr(f_adj, "blocks", None)
    ):
        return None
    from warp._src.types import is_array  # noqa: PLC0415
    import re  # noqa: PLC0415

    label_to_idx: dict[str, int] = {}
    for i, a in enumerate(f_adj.args):
        if is_array(a.type):
            label_to_idx[f"var_{a.label}"] = i
    if not label_to_idx:
        return None

    body_lines = list(getattr(f_adj.blocks[0], "body_forward", ()))
    full_text = "\n".join(body_lines)
    if any(tok in full_text for tok in ("wp::array_store(", "wp::store(", "atomic_", "hip_atomic_", "tile_store(")):
        return None

    # Map callee name prefix -> func object
    callee_map: dict[str, Any] = {}
    for cf in getattr(f_adj, "called_user_functions", ()):
        callee_map[cf.key] = cf

    zero_if: dict[str, frozenset[tuple[int, int, int]]] = {}
    # Constants that are identically zero (from Adjoint variables)
    for v in getattr(f_adj, "variables", ()):
        c = getattr(v, "constant", None)
        if c is not None and isinstance(c, (int, float, bool)) and c == 0:
            zero_if[v.emit()] = frozenset()

    load_re = re.compile(r"^(var_\d+)\s*=\s*wp::load\(\s*var_\d+\s*,\s*(var_\w+)\b")
    copy_re = re.compile(
        r"^(var_\d+|ret_\d+)\s*=\s*(?:wp::(?:copy|neg|extract|float|float32|vec_t<[^>]+>)\(\s*(var_\d+)(?:\s*,\s*[^)]+)?\)|(var_\d+))\s*;$"
    )
    vec_zero_re = re.compile(r"^(var_\d+)\s*=\s*wp::vec_t<[^>]+>\(\s*(0(?:\.0+)?f?(?:\s*,\s*0(?:\.0+)?f?)*)?\s*\)\s*;$")
    add_re = re.compile(r"^(var_\d+)\s*=\s*wp::(?:add|sub)\(\s*(var_\d+)\s*,\s*(var_\d+)\s*\)\s*;$")
    mul_re = re.compile(r"^(var_\d+)\s*=\s*wp::mul\(\s*(var_\d+)\s*,\s*(var_\d+)\s*\)\s*;$")
    where_re = re.compile(r"^(var_\d+)\s*=\s*wp::where\(\s*var_\d+\s*,\s*(var_\d+)\s*,\s*(var_\d+)\s*\)\s*;$")
    call_re = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)_\d+\(([^;]+)\)\s*;$")
    ret_single_re = re.compile(r"^return\s+(var_\d+)\s*;$")

    assigned_vars: set[str] = set()

    def _merge_assign(dst: str, cond: frozenset[tuple[int, int, int]] | None, in_branch: bool) -> None:
        was_assigned = dst in assigned_vars
        assigned_vars.add(dst)
        if cond is None:
            zero_if.pop(dst, None)
        elif in_branch and was_assigned:
            if dst in zero_if:
                zero_if[dst] = zero_if[dst] | cond
            else:
                zero_if.pop(dst, None)
        else:
            zero_if[dst] = cond

    ret_outs: dict[int, frozenset[tuple[int, int, int]] | None] = {}
    brace_depth = 0
    for ln in body_lines:
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        in_branch = brace_depth > 0
        if s.endswith("{"):
            brace_depth += 1
            continue
        if s.startswith("}"):
            brace_depth = max(0, brace_depth - 1)
            continue

        m = load_re.match(s)
        if m:
            arr_idx = label_to_idx.get(m.group(2))
            _merge_assign(m.group(1), frozenset({(arr_idx, 0, 0)}) if arr_idx is not None else None, in_branch)
            continue
        m = vec_zero_re.match(s)
        if m:
            _merge_assign(m.group(1), frozenset(), in_branch)
            continue
        m = copy_re.match(s)
        if m:
            dst = m.group(1)
            src = m.group(2) or m.group(3)
            cond = zero_if.get(src)
            if dst.startswith("ret_"):
                ridx = int(dst[4:])
                if cond is None:
                    ret_outs[ridx] = None
                elif ridx not in ret_outs:
                    ret_outs[ridx] = cond
                elif ret_outs[ridx] is not None:
                    ret_outs[ridx] = ret_outs[ridx] | cond
            else:
                _merge_assign(dst, cond, in_branch)
            continue
        m = ret_single_re.match(s)
        if m:
            cond = zero_if.get(m.group(1))
            if cond is None:
                ret_outs[0] = None
            elif 0 not in ret_outs:
                ret_outs[0] = cond
            elif ret_outs[0] is not None:
                ret_outs[0] = ret_outs[0] | cond
            continue
        m = add_re.match(s)
        if m:
            ca, cb = zero_if.get(m.group(2)), zero_if.get(m.group(3))
            _merge_assign(m.group(1), (ca | cb) if (ca is not None and cb is not None) else None, in_branch)
            continue
        m = mul_re.match(s)
        if m:
            ca, cb = zero_if.get(m.group(2)), zero_if.get(m.group(3))
            if ca is not None:
                _merge_assign(m.group(1), ca, in_branch)
            elif cb is not None:
                _merge_assign(m.group(1), cb, in_branch)
            else:
                _merge_assign(m.group(1), None, in_branch)
            continue
        m = where_re.match(s)
        if m:
            ca, cb = zero_if.get(m.group(2)), zero_if.get(m.group(3))
            _merge_assign(m.group(1), (ca | cb) if (ca is not None and cb is not None) else None, in_branch)
            continue
        m = call_re.match(s)
        if m and m.group(1) in callee_map:
            cf = callee_map[m.group(1)]
            cf_adj = getattr(cf, "adj", None)
            sub_res = _analyze_readonly_func_zero_outputs(cf, depth + 1)
            if sub_res is not None and cf_adj is not None:
                cargs = [a.strip() for a in m.group(2).split(",")]
                n_in = len(cf_adj.args)
                for oi, sub_cond in enumerate(sub_res):
                    if n_in + oi >= len(cargs):
                        break
                    out_var = cargs[n_in + oi]
                    if sub_cond is None:
                        _merge_assign(out_var, None, in_branch)
                        continue
                    mapped: set[tuple[int, int, int]] = set()
                    ok_map = True
                    for p_idx, p_op, p_val in sub_cond:
                        if p_idx >= len(cargs):
                            ok_map = False
                            break
                        caller_arr = label_to_idx.get(cargs[p_idx])
                        if caller_arr is None:
                            ok_map = False
                            break
                        mapped.add((caller_arr, p_op, p_val))
                    _merge_assign(out_var, frozenset(mapped) if ok_map else None, in_branch)
                continue
        # Any other assignment invalidates its lhs variable
        am = re.match(r"^(var_\d+)\s*=", s)
        if am:
            zero_if.pop(am.group(1), None)

    if not ret_outs:
        return None
    n_ret = max(ret_outs.keys()) + 1
    return [ret_outs.get(i) for i in range(n_ret)]


def _append_dead_guard_tag(adj, forward_body: str, label_to_idx: dict[str, int], writes_out: list[int]) -> None:
    """Detect kernels provably no-op when read-only constant arrays satisfy all-zero / none-equal predicates.

    Pattern 1 (kind=1): Early return (`if (cond) { continue; / return; }`) before any memory write,
      where `cond` is provably True under a conjunction of array predicates.
    Pattern 2 (kind=2): Single top-level `wp::array_store(out, idx..., val)` with no other writes,
      where `val` flows from `wp::load(address(in, idx...))` through `wp::where(cond, _, prev)` chains
      whose `cond`s are all provably False under array predicates (no-op when `in` aliases `out`).
    """
    import re  # noqa: PLC0415

    fwd_marker = "// forward"
    fwd_pos = forward_body.find(fwd_marker)
    if fwd_pos < 0:
        return
    decl_part = forward_body[:fwd_pos]
    exec_part = forward_body[fwd_pos + len(fwd_marker) :]

    # Parse scalar constants from decl_part
    int_consts: dict[str, int] = {}
    zero_consts: set[str] = set()
    for ln in decl_part.splitlines():
        s = ln.strip()
        m = re.match(r"^const\s+wp::int32\s+(var_\d+)\s*=\s*(-?\d+)\s*;$", s)
        if m:
            val = int(m.group(2))
            int_consts[m.group(1)] = val
            if val == 0:
                zero_consts.add(m.group(1))
            continue
        m = re.match(r"^const\s+(?:wp::float32|wp::float64|bool)\s+(var_\d+)\s*=\s*(0(?:\.0+)?f?|false)\s*;$", s)
        if m:
            zero_consts.add(m.group(1))

    callee_map: dict[str, Any] = {}
    for cf in getattr(adj, "called_user_functions", ()):
        callee_map[cf.key] = cf

    from warp._src.types import int32 as wp_int32  # noqa: PLC0415

    int32_array_indices: set[int] = set()
    for i, a in enumerate(adj.args):
        if i in label_to_idx.values() and getattr(a.type, "dtype", None) == wp_int32:
            int32_array_indices.add(i)

    # Abstract maps:
    # zero_if[v] = frozenset of (param_idx, op, val) under which v is provably 0 / False
    # true_if[v] = frozenset of (param_idx, op, val) under which v is provably True
    zero_if: dict[str, frozenset[tuple[int, int, int]]] = {}
    true_if: dict[str, frozenset[tuple[int, int, int]]] = {}
    # Track direct array load provenance: var -> (arr_idx, tuple_of_index_vars)
    addr_origin: dict[str, tuple[int, tuple[str, ...]]] = {}
    load_origin: dict[str, tuple[int, tuple[str, ...]]] = {}
    # Track where-chain provenance: var -> (prev_var, cond_zero_if)
    where_prev: dict[str, tuple[str, frozenset[tuple[int, int, int]]]] = {}
    copy_prev: dict[str, str] = {}

    addr_re = re.compile(r"^(var_\d+)\s*=\s*wp::address\(\s*(var_\w+)\s*,\s*([^)]+)\)\s*;$")
    load_re = re.compile(r"^(var_\d+)\s*=\s*wp::load\(\s*(var_\d+)\s*,\s*(var_\w+)\b")
    copy_re = re.compile(r"^(var_\d+)\s*=\s*(?:wp::(?:copy|extract)\(\s*(var_\d+)(?:\s*,\s*[^)]+)?\)|(var_\w+))\s*;$")
    unot_re = re.compile(r"^(var_\d+)\s*=\s*wp::unot\(\s*(var_\d+)\s*\)\s*;$")
    ne_zero_re = re.compile(r"^(var_\d+)\s*=\s*\(\s*(var_\d+)\s*!=\s*(var_\d+)\s*\)\s*;$")
    eq_const_re = re.compile(r"^(var_\d+)\s*=\s*\(\s*(var_\d+)\s*==\s*(var_\d+)\s*\)\s*;$")
    and_re = re.compile(r"^(var_\d+)\s*=\s*(var_\d+)\s*&&\s*(var_\d+)\s*;$")
    or_re = re.compile(r"^(var_\d+)\s*=\s*(var_\d+)\s*\|\|\s*(var_\d+)\s*;$")
    where_re = re.compile(r"^(var_\d+)\s*=\s*wp::where\(\s*(var_\d+)\s*,\s*var_\d+\s*,\s*(var_\d+)\s*\)\s*;$")
    call_re = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)_\d+\(([^;]+)\)\s*;$")
    if_re = re.compile(r"^if\s*\(\s*(!)?\s*(var_\d+)\s*\)\s*\{$")
    store_re = re.compile(r"^wp::array_store\(\s*(var_\w+)\s*,\s*([^)]+)\)\s*;$")

    lines = [ln.strip() for ln in exec_part.splitlines()]
    n_lines = len(lines)
    write_seen = False
    stores: list[tuple[int, tuple[str, ...], str]] = []
    other_writes = False
    brace_depth = 0
    # Track short-circuit if (var_X) { ... var_X = var_X && var_Y; } or if (!var_X) { ... var_X = var_X || var_Y; }
    sc_stack: list[str | None] = []

    def _emit_tag(kind: int, in_idx: int, out_idx: int, preds: frozenset[tuple[int, int, int]]) -> None:
        if not preds or len(preds) > 8:
            return
        sp = sorted(preds)
        payload = [kind, in_idx, out_idx, len(sp)]
        for pi, po, pv in sp:
            payload.extend([pi, po, pv])
        writes_out.extend([_RW_TAG_DEAD_GUARD, len(payload), *payload])

    i = 0
    while i < n_lines:
        s = lines[i]
        i += 1
        if not s or s.startswith("//"):
            continue

        # Check early return pattern: if (var_X) { continue; / return; } at top level before any write
        m_if = if_re.match(s)
        if m_if:
            neg, cvar = m_if.group(1), m_if.group(2)
            if brace_depth == 0 and not write_seen and neg is None:
                # Look ahead for single-statement `{ continue; }` or `{ return; }`
                j = i
                while j < n_lines and (not lines[j] or lines[j].startswith("//")):
                    j += 1
                if j < n_lines and lines[j] in ("continue;", "return;"):
                    k = j + 1
                    while k < n_lines and (not lines[k] or lines[k].startswith("//")):
                        k += 1
                    if k < n_lines and lines[k] == "}":
                        if cvar in true_if and true_if[cvar]:
                            _emit_tag(1, -1, -1, true_if[cvar])
                            return
                        i = k + 1
                        continue
            brace_depth += 1
            sc_stack.append(cvar)
            continue

        if s.endswith("{"):
            brace_depth += 1
            sc_stack.append(None)
            continue
        if s == "}":
            brace_depth = max(0, brace_depth - 1)
            if sc_stack:
                sc_stack.pop()
            continue

        # Check writes
        if any(tok in s for tok in ("wp::store(", "atomic_", "hip_atomic_", "tile_store(")):
            write_seen = True
            other_writes = True
            continue
        m_st = store_re.match(s)
        if m_st:
            write_seen = True
            out_arr = label_to_idx.get(m_st.group(1))
            parts = [p.strip() for p in m_st.group(2).split(",")]
            if brace_depth == 0 and out_arr is not None and len(parts) >= 2:
                stores.append((out_arr, tuple(parts[:-1]), parts[-1]))
            else:
                other_writes = True
            continue

        # Symbolic propagation
        m = addr_re.match(s)
        if m:
            arr_idx = label_to_idx.get(m.group(2))
            if arr_idx is not None:
                idx_vars = tuple(p.strip() for p in m.group(3).split(","))
                addr_origin[m.group(1)] = (arr_idx, idx_vars)
            continue

        m = load_re.match(s)
        if m:
            dst, ptr_v, arr_name = m.group(1), m.group(2), m.group(3)
            arr_idx = label_to_idx.get(arr_name)
            if arr_idx is not None:
                zero_if[dst] = frozenset({(arr_idx, 0, 0)})
                if ptr_v in addr_origin and addr_origin[ptr_v][0] == arr_idx:
                    load_origin[dst] = addr_origin[ptr_v]
            continue

        m = unot_re.match(s)
        if m:
            dst, src = m.group(1), m.group(2)
            if src in zero_if:
                true_if[dst] = zero_if[src]
            continue

        m = ne_zero_re.match(s)
        if m:
            dst, lhs, rhs = m.group(1), m.group(2), m.group(3)
            if rhs in zero_consts and lhs in zero_if:
                zero_if[dst] = zero_if[lhs]
            elif lhs in zero_consts and rhs in zero_if:
                zero_if[dst] = zero_if[rhs]
            continue

        m = eq_const_re.match(s)
        if m:
            dst, lhs, rhs = m.group(1), m.group(2), m.group(3)
            if rhs in int_consts and lhs in load_origin and load_origin[lhs][0] in int32_array_indices:
                zero_if[dst] = frozenset({(load_origin[lhs][0], 1, int_consts[rhs])})
            elif lhs in int_consts and rhs in load_origin and load_origin[rhs][0] in int32_array_indices:
                zero_if[dst] = frozenset({(load_origin[rhs][0], 1, int_consts[lhs])})
            continue

        m = and_re.match(s)
        if m:
            dst, a, b = m.group(1), m.group(2), m.group(3)
            # For true_if: (a && b) is True if BOTH a and b are True
            if a in true_if and b in true_if:
                true_if[dst] = true_if[a] | true_if[b]
            else:
                true_if.pop(dst, None)
            # For zero_if: (a && b) is False if EITHER a is False OR b is False
            if a in zero_if:
                zero_if[dst] = zero_if[a]
            elif b in zero_if:
                zero_if[dst] = zero_if[b]
            else:
                zero_if.pop(dst, None)
            continue

        m = or_re.match(s)
        if m:
            dst, a, b = m.group(1), m.group(2), m.group(3)
            # (a || b) is False if BOTH a and b are False
            if a in zero_if and b in zero_if:
                zero_if[dst] = zero_if[a] | zero_if[b]
            else:
                zero_if.pop(dst, None)
            continue

        m = where_re.match(s)
        if m:
            dst, cond_v, prev_v = m.group(1), m.group(2), m.group(3)
            if cond_v in zero_if and zero_if[cond_v]:
                where_prev[dst] = (prev_v, zero_if[cond_v])
            continue

        m = copy_re.match(s)
        if m:
            dst = m.group(1)
            src = m.group(2) or m.group(3)
            if src in zero_if:
                zero_if[dst] = zero_if[src]
            else:
                zero_if.pop(dst, None)
            if src in true_if:
                true_if[dst] = true_if[src]
            else:
                true_if.pop(dst, None)
            if src in load_origin:
                load_origin[dst] = load_origin[src]
            copy_prev[dst] = src
            continue

        m = call_re.match(s)
        if m and m.group(1) in callee_map:
            cf = callee_map[m.group(1)]
            cf_adj = getattr(cf, "adj", None)
            sub_res = _analyze_readonly_func_zero_outputs(cf, 0)
            if sub_res is not None and cf_adj is not None:
                cargs = [a.strip() for a in m.group(2).split(",")]
                n_in = len(cf_adj.args)
                for oi, sub_cond in enumerate(sub_res):
                    if n_in + oi >= len(cargs):
                        break
                    out_var = cargs[n_in + oi]
                    if sub_cond is None:
                        continue
                    mapped: set[tuple[int, int, int]] = set()
                    ok_map = True
                    for p_idx, p_op, p_val in sub_cond:
                        if p_idx >= len(cargs):
                            ok_map = False
                            break
                        caller_arr = label_to_idx.get(cargs[p_idx])
                        if caller_arr is None:
                            ok_map = False
                            break
                        mapped.add((caller_arr, p_op, p_val))
                    if ok_map and mapped:
                        zero_if[out_var] = frozenset(mapped)
            else:
                # Unknown callee may write
                write_seen = True
                other_writes = True
            continue

    # Pattern 2: single top-level array_store with no other writes, identity via dead where-chain
    if not other_writes and len(stores) == 1:
        out_arr, st_idxs, cur_v = stores[0]
        preds: set[tuple[int, int, int]] = set()
        seen_v: set[str] = set()
        while cur_v not in seen_v:
            seen_v.add(cur_v)
            if cur_v in where_prev:
                pv, cpreds = where_prev[cur_v]
                preds.update(cpreds)
                cur_v = pv
            elif cur_v in load_origin:
                in_arr, ld_idxs = load_origin[cur_v]
                if ld_idxs == st_idxs and preds:
                    _emit_tag(2, in_arr, out_arr, frozenset(preds))
                break
            elif cur_v in copy_prev:
                cur_v = copy_prev[cur_v]
            else:
                break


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
        from warp._src.hip_persistent_solver import (  # noqa: PLC0415
            match_mul_jac_vec_dense,
            match_mul_jac_vec_sparse_noncompact,
        )

        mj_sn = match_mul_jac_vec_sparse_noncompact(adj)
        if mj_sn is not None:
            writes_out.extend(
                [
                    _RW_TAG_MULJAC_SPARSE_NONCOMPACT,
                    11,
                    mj_sn["nefc_idx"], mj_sn["rownnz_idx"], mj_sn["rowadr_idx"], mj_sn["colind_idx"],
                    mj_sn["j_idx"], mj_sn["njmax_idx"], mj_sn["vec_idx"], mj_sn["skip_idx"],
                    mj_sn["out_idx"], mj_sn["aref_idx"], mj_sn["num_args"],
                ]
            )
            return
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


# Tracks the most recent parent (root) hipGraph_t seen during capture per device ordinal,
# so root-graph tail passes can also optimize nodes captured after the last conditional node.
_LAST_PARENT_GRAPH: dict[int, tuple[int, Any]] = {}


def _array_byte_span(desc: array_t, elem_size_hint: int = 0) -> tuple[int, int] | None:
    """Return (data_ptr, byte_len) for a contiguous or positive-stride array_t descriptor."""
    ptr = int(desc.data)
    if not ptr or desc.ndim <= 0:
        return None
    pos_strides = [int(desc.strides[ax]) for ax in range(desc.ndim) if int(desc.shape[ax]) > 1]
    if any(st <= 0 for st in pos_strides):
        return None
    if pos_strides:
        min_stride = min(pos_strides)
    else:
        nz = [int(desc.strides[ax]) for ax in range(desc.ndim) if int(desc.strides[ax]) > 0]
        min_stride = min(nz) if nz else elem_size_hint
    if min_stride <= 0:
        return None
    elem_sz = max(elem_size_hint, min_stride)
    nbytes = elem_sz
    for ax in range(desc.ndim):
        sh = int(desc.shape[ax])
        st = int(desc.strides[ax])
        if sh <= 0 or st < 0:
            return None
        nbytes += (sh - 1) * st
    return (ptr, nbytes)


def _plan_pass15_dead_kernel_pruning(
    core,
    device_ordinal: int,
    parent_graph: int,
    body_ptr: int,
    p_kernels: dict[int, _KernelNodeInfo],
    ok_ret: int,
) -> int:
    """Pass 15: bypass & destroy parent_graph kernels provably no-op under read-only constant device arrays."""
    if not _DEAD_GUARD_REGISTRY:
        return 0
    cand_nodes = [ki for ki in p_kernels.values() if ki.func in _DEAD_GUARD_REGISTRY]
    if not cand_nodes:
        return 0

    # Collect all written spans across parent_graph and body_ptr (kernels with RW meta + memsets).
    # Track unknown/opaque nodes (unregistered kernels, memcpy, child graphs) conservatively.
    written_spans: list[tuple[int, int, int]] = []  # (node_id, ptr, nbytes)
    has_opaque_writer = False
    for g_ptr in (parent_graph, body_ptr):
        if not g_ptr:
            continue
        g_nodes = _get_graph_nodes(core, g_ptr) or ()
        for n in g_nodes:
            ki, _ = _inspect_kernel_node(core, n)
            if ki is not None:
                rw = _RW_REGISTRY.get(ki.func)
                if rw is not None:
                    for idx in rw[1]:
                        sp = _array_span_proven(device_ordinal, ki.kernel_params, idx)
                        if sp is not None and sp[1] > 0:
                            written_spans.append((n, sp[0], sp[1]))
                else:
                    is_helper, h_span = _is_builtin_1block_helper(ki)
                    if is_helper:
                        if h_span is not None:
                            written_spans.append((n, h_span[0], h_span[1]))
                    else:
                        has_opaque_writer = True
            else:
                ntype = core.wp_hip_graph_node_get_type(ctypes.c_void_p(n))
                if ntype == _NODE_TYPE_MEMSET:
                    msp = _get_hip_memset_node_span(n)
                    if msp is not None:
                        written_spans.append((n, msp[0], msp[1]))
                elif ntype == _NODE_TYPE_MEMCPY:
                    csp = _get_hip_memcpy_node_spans(n)
                    if csp is None:
                        has_opaque_writer = True
                    elif csp[1]:
                        written_spans.append((n, csp[1], csp[2]))
                elif ntype in (3, 4):  # HOST, GRAPH
                    has_opaque_writer = True

    if has_opaque_writer:
        return 0

    def _is_written(ptr: int, nbytes: int, exclude_node: int) -> bool:
        for nid, ws, wn in written_spans:
            if nid != exclude_node and _ranges_overlap(ptr, nbytes, ws, wn):
                return True
        return False

    d2h_cache: dict[tuple[int, int], bytes | None] = {}
    pruned = 0
    dead_bufs, body_list = _DEAD_BUFFER_CANDIDATES.setdefault(device_ordinal, ([], []))
    if body_ptr and body_ptr not in body_list:
        body_list.append(body_ptr)

    for ki in cand_nodes:
        meta = _DEAD_GUARD_REGISTRY[ki.func]
        kind = meta["kind"]
        if kind == 2:
            in_desc = _read_array_desc(ki.kernel_params, meta["in_idx"])
            out_desc = _read_array_desc(ki.kernel_params, meta["out_idx"])
            if in_desc is None or out_desc is None or in_desc.ndim != out_desc.ndim:
                continue
            if _array_sig(in_desc, in_desc.ndim) != _array_sig(out_desc, out_desc.ndim):
                continue

        all_ok = True
        for p_idx, p_op, p_val in meta["preds"]:
            desc = _read_array_desc(ki.kernel_params, p_idx)
            if desc is None:
                all_ok = False
                break
            sp = _array_byte_span(desc, elem_size_hint=4 if p_op == 1 else 0)
            if sp is None or sp[1] <= 0 or sp[1] > 65536:
                all_ok = False
                break
            ptr, nbytes = sp
            if _is_written(ptr, nbytes, ki.node):
                all_ok = False
                break
            raw = d2h_cache.get(sp)
            if sp not in d2h_cache:
                raw = _hip_memcpy_d2h(ptr, nbytes)
                d2h_cache[sp] = raw
            if raw is None:
                all_ok = False
                break
            if p_op == 0:
                if any(raw):
                    all_ok = False
                    break
            elif p_op == 1:
                if nbytes % 4 != 0:
                    all_ok = False
                    break
                import struct  # noqa: PLC0415

                vals = struct.unpack(f"<{nbytes // 4}i", raw)
                if p_val in vals:
                    all_ok = False
                    break
            else:
                all_ok = False
                break

        if not all_ok:
            continue

        # Record read-only input spans of this bypassed kernel as candidate dead temporary buffers.
        rw = _RW_REGISTRY.get(ki.func)
        if rw is not None:
            for idx in rw[0]:
                sp = _array_span_proven(device_ordinal, ki.kernel_params, idx)
                if sp is not None and sp[1] > 0 and sp not in dead_bufs:
                    dead_bufs.append(sp)

        if core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(ki.node)):
            pruned += 1

    return pruned


def _plan_pass15b_dead_buffer_pruning(
    core,
    device_ordinal: int,
    root_graph: int,
) -> int:
    """Pass 15b: prune capture-local temporary buffers whose readers were all eliminated by Pass 15."""
    entry = _DEAD_BUFFER_CANDIDATES.pop(device_ordinal, None)
    if entry is None:
        return 0
    cand_bufs, body_ptrs = entry
    if not cand_bufs:
        return 0

    # Inspect all remaining nodes in root_graph and conditional bodies.
    all_graphs = [root_graph] + [b for b in body_ptrs if b and b != root_graph]
    root_kernels: dict[int, _KernelNodeInfo] = {}
    root_memsets: list[tuple[int, int, int]] = []  # (node, ptr, nbytes)
    all_kernels: list[tuple[int, _KernelNodeInfo]] = []  # (graph_ptr, ki)

    has_opaque_node = False
    memcpy_spans: list[tuple[int, int, int]] = []  # (src, dst, nbytes)
    for g_ptr in all_graphs:
        g_nodes = _get_graph_nodes(core, g_ptr) or ()
        for n in g_nodes:
            ki, _ = _inspect_kernel_node(core, n)
            if ki is not None:
                all_kernels.append((g_ptr, ki))
                if g_ptr == root_graph:
                    root_kernels[n] = ki
            else:
                ntype = core.wp_hip_graph_node_get_type(ctypes.c_void_p(n))
                if g_ptr == root_graph and ntype == _NODE_TYPE_MEMSET:
                    msp = _get_hip_memset_node_span(n)
                    if msp is not None:
                        root_memsets.append((n, msp[0], msp[1]))
                elif ntype == _NODE_TYPE_MEMCPY:
                    csp = _get_hip_memcpy_node_spans(n)
                    if csp is None:
                        has_opaque_node = True
                    else:
                        memcpy_spans.append(csp)
                elif ntype in (3, 4):  # HOST, GRAPH
                    has_opaque_node = True

    if has_opaque_node:
        return 0

    synth_funcs, pre_read_spans = _PLANNER_SYNTH_SAFE_STATE.pop(device_ordinal, (set(), []))

    # Collect all live Python wp.array pointer ranges once so we never prune a user-reachable buffer.
    import gc  # noqa: PLC0415
    from warp._src.types import array as wp_array_cls  # noqa: PLC0415

    live_ranges: list[tuple[int, int]] = []
    for obj in gc.get_objects():
        if isinstance(obj, wp_array_cls):
            try:
                p = int(obj.ptr)
                cap = int(obj.capacity)
                if p and cap > 0:
                    live_ranges.append((p, cap))
            except Exception:
                continue

    pruned = 0
    destroyed_nodes: set[int] = set()
    for buf_ptr, buf_bytes in cand_bufs:
        # Must not be referenced by any live Python wp.array!
        if any(_ranges_overlap(buf_ptr, buf_bytes, lp, lc) for lp, lc in live_ranges):
            continue

        # Must not be read or written by any MEMCPY node.
        if any(
            (ms and _ranges_overlap(buf_ptr, buf_bytes, ms, mb))
            or (md and _ranges_overlap(buf_ptr, buf_bytes, md, mb))
            for ms, md, mb in memcpy_spans
        ):
            continue

        # Must have 0 remaining readers across root_graph + all conditional bodies,
        # and every writer must be in root_graph and write ONLY this buffer.
        sole_writer_nodes: list[int] = []
        is_dead = True
        for g_ptr, ki in all_kernels:
            rw = _RW_REGISTRY.get(ki.func)
            if rw is None:
                is_helper, h_span = _is_builtin_1block_helper(ki)
                if is_helper:
                    if h_span is not None and _ranges_overlap(buf_ptr, buf_bytes, h_span[0], h_span[1]):
                        is_dead = False
                        break
                    continue
                if ki.func in synth_funcs:
                    if any(_ranges_overlap(buf_ptr, buf_bytes, rp, rb) for rp, rb in pre_read_spans):
                        is_dead = False
                        break
                    continue
                is_dead = False
                break
            all_idx, wr_idx = rw
            wr_set = set(wr_idx)
            touches_read = False
            touches_write = False
            other_write = False
            for idx in all_idx:
                sp = _array_span_proven(device_ordinal, ki.kernel_params, idx)
                if sp is None or sp[1] <= 0:
                    continue
                overlaps = _ranges_overlap(sp[0], sp[1], buf_ptr, buf_bytes)
                if overlaps:
                    if idx in wr_set:
                        touches_write = True
                    else:
                        touches_read = True
                elif idx in wr_set:
                    other_write = True
            if touches_read:
                is_dead = False
                break
            if touches_write:
                if g_ptr != root_graph or other_write:
                    is_dead = False
                    break
                sole_writer_nodes.append(ki.node)

        if not is_dead:
            continue

        # Bypass sole-writer kernels and memsets targeting this dead capture-local buffer.
        for wn in sole_writer_nodes:
            if wn not in destroyed_nodes and core.wp_hip_graph_bypass_and_destroy_node(
                ctypes.c_void_p(root_graph), ctypes.c_void_p(wn)
            ):
                destroyed_nodes.add(wn)
                pruned += 1
        for mn, mp, mb in root_memsets:
            if (
                mn not in destroyed_nodes
                and _ranges_overlap(mp, mb, buf_ptr, buf_bytes)
                and mp == buf_ptr
                and mb == buf_bytes
            ):
                if core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(root_graph), ctypes.c_void_p(mn)):
                    destroyed_nodes.add(mn)
                    pruned += 1

    return pruned


def _plan_root_graph_before_end(device_ordinal: int) -> None:
    """Run safe root-graph planner passes on the full captured graph right before capture_end."""
    entry = _LAST_PARENT_GRAPH.pop(device_ordinal, None)
    if entry is None or os.environ.get("WARP_HIP_GRAPH_PLANNER", "1") == "0":
        _DEAD_BUFFER_CANDIDATES.pop(device_ordinal, None)
        return
    if len(entry) == 4:
        root_graph, core, device, runtime = entry
    else:
        root_graph, core = entry
        device = runtime = None
    if not root_graph or core is None:
        _DEAD_BUFFER_CANDIDATES.pop(device_ordinal, None)
        return
    try:
        if not _ensure_native_api(core):
            _DEAD_BUFFER_CANDIDATES.pop(device_ordinal, None)
            return
        _plan_pass15b_dead_buffer_pruning(core, device_ordinal, root_graph)
        r_nodes = _get_graph_nodes(core, root_graph)
        r_edges = _get_graph_edges(core, root_graph)
        if not r_nodes or r_edges is None:
            return
        r_kernels: dict[int, _KernelNodeInfo] = {}
        ok_ret: int | None = None
        for rn in r_nodes:
            ki, kr = _inspect_kernel_node(core, rn)
            if ki is not None:
                r_kernels[rn] = ki
                if ok_ret is None:
                    ok_ret = kr
        if not r_kernels or ok_ret is None:
            return
        r_fwd, _ = _build_adj(r_edges)
        _plan_pass2_zero_force_fusion(core, device_ordinal, root_graph, root_graph, r_kernels, r_fwd, ok_ret)
        if device is not None and runtime is not None:
            with _HipRelaxedCaptureMode():
                _plan_pass23_deriv_smooth_vel_fusion(core, device, runtime, root_graph, ok_ret)
                _plan_pass25_subwave16_cholesky(core, device, runtime, root_graph, ok_ret)
    except Exception:
        _DEAD_BUFFER_CANDIDATES.pop(device_ordinal, None)
        return


def clear_capture_provenance(device_ordinal: int | None = None) -> None:
    """Clear recorded capture-time provenance entries (all or for a specific device)."""
    if device_ordinal is None:
        _LAST_PARENT_GRAPH.clear()
        _DEAD_BUFFER_CANDIDATES.clear()
        _CAPTURE_PROVENANCE.clear()
        return
    _plan_root_graph_before_end(device_ordinal)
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
        if nrows <= 0 or ncols <= 0 or ncols > 256 or int(z_out.strides[1]) != 4 or int(z_out.strides[0]) <= 0:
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

        _STORE_ONLY_ZEROED_NODES.add(f_info.node)
        used_nodes.add(z_info.node)
        used_nodes.add(f_info.node)
        fused += 1

    # Also fuse contiguous zero-memset -> [optional 1 provably disjoint kernel] ->
    # unguarded force_scatter_lds into store-only wave-LDS.
    body_rev: dict[int, list[int]] = defaultdict(list)
    for u, vs in body_fwd.items():
        for v in vs:
            body_rev[v].append(u)

    def _is_unguarded_force_scatter(node_id: int) -> _KernelNodeInfo | None:
        fi = body_kernels.get(node_id)
        if (
            fi is None
            or fi.node in used_nodes
            or fi.meta is None
            or fi.meta.role != "force_scatter_lds"
            or not fi.meta.sibling_func
            or fi.meta.info.get("guards")
        ):
            return None
        return fi

    for m_node, succs in body_fwd.items():
        if m_node in used_nodes or m_node in body_kernels or len(succs) != 1:
            continue
        first_succ = succs[0]
        skip_info: _KernelNodeInfo | None = None
        f_info = _is_unguarded_force_scatter(first_succ)
        if f_info is None:
            k_info = body_kernels.get(first_succ)
            if k_info is None or k_info.node in used_nodes:
                continue
            k_succs = body_fwd.get(first_succ, ())
            if len(k_succs) != 1:
                continue
            cand_f = k_succs[0]
            if len(body_rev.get(cand_f, ())) != 1:
                continue
            f_info = _is_unguarded_force_scatter(cand_f)
            if f_info is None:
                continue
            skip_info = k_info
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
            or ncols > 256
            or int(f_out.strides[1]) != 4
            or int(f_out.strides[0]) != 4 * ncols
        ):
            continue
        out_bytes = nrows * int(f_out.strides[0])
        if m_dst != int(f_out.data) or m_bytes != out_bytes:
            continue
        if _has_local_provenance(device_ordinal, f_out, out_bytes) is None:
            continue

        if skip_info is not None:
            k_rw = _RW_REGISTRY.get(skip_info.func)
            if k_rw is None:
                continue
            disjoint = True
            for idx in k_rw[0]:
                sp = _array_span_proven(device_ordinal, skip_info.kernel_params, idx)
                if sp is None:
                    disjoint = False
                    break
                if sp[1] > 0 and _ranges_overlap(sp[0], sp[1], m_dst, m_bytes):
                    disjoint = False
                    break
            if not disjoint:
                continue

        f_bounds = _read_launch_bounds(f_info.kernel_params, 2)
        if f_bounds is None:
            continue
        general_cols = bool(f_info.meta.info.get("general_cols", False))
        min_shape1 = 1 if general_cols else 32
        if int(f_bounds.coord_mult) != 1 or int(f_bounds.shape[0]) != nrows or int(f_bounds.shape[1]) < min_shape1:
            continue
        expected_block = int(f_info.meta.info["block_dim"])
        if f_info.block != (expected_block, 1, 1):
            continue
        new_grid = ((nrows * 32 + expected_block - 1) // expected_block, 1, 1)
        new_kparams = f_info.kernel_params
        if int(f_bounds.size) < nrows * 32:
            arg_sizes = f_info.meta.info.get("arg_sizes")
            if not general_cols or not arg_sizes or len(arg_sizes) != f_info.meta.num_args:
                continue
            n_orig = 1 + f_info.meta.num_args
            bounds_cls = _launch_bounds_classes[2]
            ptr_bytes = n_orig * ctypes.sizeof(ctypes.c_void_p)
            offset = (ptr_bytes + 15) & ~15
            arg_offsets = [offset]
            offset = (offset + ctypes.sizeof(bounds_cls) + 15) & ~15
            for sz in arg_sizes:
                arg_offsets.append(offset)
                offset = (offset + int(sz) + 15) & ~15
            host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(owner_graph), ctypes.c_size_t(offset))
            if not host_buf:
                continue
            host_addr = int(host_buf)
            orig_ptrs = ctypes.cast(ctypes.c_void_p(f_info.kernel_params), ctypes.POINTER(ctypes.c_void_p))
            new_ptrs = ctypes.cast(ctypes.c_void_p(host_addr), ctypes.POINTER(ctypes.c_void_p))
            new_bounds = bounds_cls((nrows, int(f_bounds.shape[1])))
            new_bounds.size = nrows * 32
            b_addr = host_addr + arg_offsets[0]
            ctypes.memmove(ctypes.c_void_p(b_addr), ctypes.byref(new_bounds), ctypes.sizeof(bounds_cls))
            new_ptrs[0] = ctypes.c_void_p(b_addr)
            for i, sz in enumerate(arg_sizes, start=1):
                dst_a = host_addr + arg_offsets[i]
                ctypes.memmove(ctypes.c_void_p(dst_a), ctypes.c_void_p(orig_ptrs[i]), int(sz))
                new_ptrs[i] = ctypes.c_void_p(dst_a)
            new_kparams = host_addr

        if not _set_kernel_node_info(
            core,
            f_info.node,
            f_info.meta.sibling_func,
            new_grid,
            f_info.block,
            f_info.shared_bytes,
            new_kparams,
            ok_ret,
        ):
            continue
        if not core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(body_graph), ctypes.c_void_p(m_node)):
            _rollback_nodes(core, [f_info], ok_ret)
            continue

        _STORE_ONLY_ZEROED_NODES.add(f_info.node)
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
        if nworld <= 0 or nv <= 0 or nv > 256 or int(f_out.strides[1]) != 4 or int(f_out.strides[0]) <= 0:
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

        if c_meta.get("packed_small") and nbody <= 16:
            rne_grid = ((nworld + 7) // 8, 1, 1)
            rne_blk = (128, 1, 1)
        elif c_meta.get("packed_small") and nbody <= 32:
            rne_grid = ((nworld + 3) // 4, 1, 1)
            rne_blk = (128, 1, 1)
        else:
            rne_grid = (nworld, 1, 1)
            rne_blk = (64, 1, 1)
        ok = _patch_node_append_params(
            core,
            parent_graph,
            c_info,
            c_info.meta.sibling_func,
            rne_grid,
            rne_blk,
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
    body_rw_spans: list[tuple[int, int]] | None = None,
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
                    if body_rw_spans is not None:
                        for sp in body_rw_spans:
                            if sp[1] < 0 or (sp[1] > 0 and _ranges_overlap(sp[0], sp[1], m_skip_sp[0], m_skip_sp[1])):
                                other_uses = True
                                break
                    else:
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
        preds = list(rev.get(b, ()))
        if not (1 <= len(preds) <= 4):
            continue
        if any(p not in kernels for p in preds):
            continue
        if allowed_nodes is not None and any(p not in allowed_nodes for p in preds):
            continue
        if any(not _disjoint_pair(p, b) for p in preds):
            continue
        if len(preds) > 1:
            # Ensure preds form an antichain (no pred can reach another pred).
            is_antichain = True
            for i_p, p1 in enumerate(preds):
                for j_p, p2 in enumerate(preds):
                    if i_p != j_p and _reachable(p1, p2, fwd):
                        is_antichain = False
                        break
                if not is_antichain:
                    break
            if not is_antichain:
                continue
        new_preds: list[int] = []
        any_rewired = False
        remaining_preds: list[int] = []
        for a in preds:
            if core.wp_hip_graph_rewire_concurrent(ctypes.c_void_p(body_graph), ctypes.c_void_p(a), ctypes.c_void_p(b)):
                rewired += 1
                any_rewired = True
                if b in fwd[a]:
                    fwd[a].remove(b)
                for s in list(fwd.get(b, ())):
                    if s not in fwd[a]:
                        fwd[a].append(s)
                    if a not in rev[s]:
                        rev[s].append(a)
                for gp in rev.get(a, ()):
                    if gp not in new_preds:
                        new_preds.append(gp)
            else:
                remaining_preds.append(a)
        if any_rewired:
            rev[b] = remaining_preds + [gp for gp in new_preds if gp not in remaining_preds]
            for gp in new_preds:
                if b not in fwd[gp]:
                    fwd[gp].append(b)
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
    parent_graph: int = 0,
    cond_node: int = 0,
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
        elliptic_rc_cap,
        elliptic_worlds_per_wg,
        get_or_compile_persistent_elliptic_solver,
    )

    rc_cap = elliptic_rc_cap(njmax1)
    always_rc = njmax1 <= rc_cap
    worlds_per_wg = elliptic_worlds_per_wg(tile_size, False, rc_cap)
    do_fuse_init = False
    sp_init_chain_nodes: list[int] = []
    sp_fill_nsolving_node = 0
    sp_d_aref0 = None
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
    elif (
        is_sparse
        and parent_graph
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
            rev_k: list[_KernelNodeInfo] = []
            cur_p = cond_node
            nsolving_ptr_ell = int(d_nsolving.data)
            for _ in range(32):
                ps = p_rev.get(cur_p, ())
                if len(ps) != 1:
                    break
                prv = ps[0]
                if len(p_fwd.get(prv, ())) != 1:
                    break
                nt_p = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(prv)))
                if nt_p in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_MEM_FREE, _NODE_TYPE_WAIT_EVENT):
                    cur_p = prv
                    continue
                if prv in p_kernels:
                    ki_p = p_kernels[prv]
                    if not rev_k and ki_p.meta is None and ki_p.grid == (1, 1, 1) and sp_fill_nsolving_node == 0:
                        p0 = _read_param_ptr(ki_p.kernel_params, 0)
                        p1 = _read_param_ptr(ki_p.kernel_params, 1)
                        p2 = _read_param_ptr(ki_p.kernel_params, 2)
                        if (
                            p0 and p1 and p2
                            and int(ctypes.c_uint64.from_address(p0).value) == nsolving_ptr_ell
                            and int(ctypes.c_int32.from_address(p1).value) == nworld
                            and int(ctypes.c_uint64.from_address(p2).value) == 1
                        ):
                            sp_fill_nsolving_node = prv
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
                im0 = _ell_meta(ik[0], "mul_jac_vec_sparse_noncompact")
                im1 = _ell_meta(ik[1], "mul_m_sparse")
                im2 = _ell_meta(ik[2], "update_efc_elliptic")
                im3 = _ell_meta(ik[3], "zero_2d")
                im4 = _ell_meta(ik[4], "force_scatter_lds")
                im5 = _ell_meta(ik[5], "zero_grad_dot")
                im6 = _ell_meta(ik[6], "grad_2d")
                im7 = _ell_meta(ik[7], "h_seed")
                im8 = _ell_meta(ik[8], "jtdacj_sparse_elliptic")
                im9 = _ell_meta(ik[9], "unblocked_chol_solve")
                if all(x is not None for x in (im0, im1, im2, im3, im4, im5, im6, im7, im8, im9)):
                    assert im0 and im1 and im2 and im3 and im4 and im5 and im6 and im7 and im8 and im9
                    if int(im0.get("aref_idx", -1)) >= 0 and int(im9["tile_size"]) == tile_size:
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
                            and _same(_rd(ik[0], int(im0["j_idx"])), d_J1, 3)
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
                            and _same(_rd(ik[9], int(im9["grad_idx"])), d_grad_g, 2)
                            and _same(_rd(ik[9], int(im9["search_idx"])), d_search0, 2)
                        ):
                            do_fuse_init = True
                            sp_init_chain_nodes = [x.node for x in ik]
                            sp_d_aref0 = d_ar0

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
        efc_aref=(int(sp_d_aref0.data) if sp_d_aref0 is not None else int(init_fuse["d_aref"].data)) if do_fuse_init else 0,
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
        s0_aref=((int(sp_d_aref0.strides[0]) >> 2) if sp_d_aref0 is not None else (int(init_fuse["d_aref"].strides[0]) >> 2)) if do_fuse_init else 0,
    )

    total_bytes = 16 + ctypes.sizeof(PersistentEllipticSolveArgs)
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(owner_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return 0
    arg_addr = int(host_buf) + 16
    ctypes.memmove(arg_addr, ctypes.byref(args), ctypes.sizeof(PersistentEllipticSolveArgs))
    ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

    grid_arr = (ctypes.c_uint32 * 3)((nworld + worlds_per_wg - 1) // worlds_per_wg, 1, 1)
    block_arr = (ctypes.c_uint32 * 3)(worlds_per_wg * 32, 1, 1)
    target_node = (sp_init_chain_nodes[0] if sp_init_chain_nodes else init_fuse["chain_nodes"][0]) if do_fuse_init else chain[0]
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
        if sp_init_chain_nodes:
            for node_ptr in sp_init_chain_nodes[1:]:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(node_ptr))
            if sp_fill_nsolving_node:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(sp_fill_nsolving_node))
        else:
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

    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        elliptic_rc_cap,
        elliptic_worlds_per_wg,
    )

    rc_cap = elliptic_rc_cap(njmax1)
    always_rc = njmax1 <= rc_cap
    worlds_per_wg = elliptic_worlds_per_wg(tile_size, True, rc_cap)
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

    grid_arr = (ctypes.c_uint32 * 3)((nworld + worlds_per_wg - 1) // worlds_per_wg, 1, 1)
    block_arr = (ctypes.c_uint32 * 3)(worlds_per_wg * 32, 1, 1)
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


def _plan_pass14_sparse_pyramidal_multiwave(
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
    """Pass 14 (high-DOF sparse pyramidal, 48 < nv <= 96): fuse the 12-node sparse pyramidal
    Newton solver loop body (and optionally the preceding 10-node sparse pyramidal init chain
    + nsolving.fill_(nworld) in parent_graph) into a single persistent multi-wave (block_dim=128,
    1 world/WG) HIP kernel with in-place LDS H/L Cholesky & incremental rank updates.
    """
    if len(body_kernels) != 12:
        return 0
    for n in body_nodes:
        if n not in body_kernels:
            nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(n)))
            if nt not in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_WAIT_EVENT):
                return 0

    def _role_meta(ki: _KernelNodeInfo, role: str) -> dict[str, Any] | None:
        em = _ELLIPTIC_ROLE_REGISTRY.get(ki.func)
        if em is not None and em.role == role:
            return em.info
        if ki.meta is not None and ki.meta.role == role:
            return ki.meta.info
        return None

    # Map each of the 12 body kernels by role (every role is unique in the 12-kernel DAG).
    role_names = (
        "mul_jac_vec_sparse_noncompact",
        "mul_m_sparse",
        "linesearch_iter",
        "zero_change_counters",
        "update_efc_pyramidal",
        "h_incremental",
        "zero_2d",
        "force_scatter_lds",
        "zero_grad_dot",
        "grad_2d",
        "chol_loop",
        "solve_done",
    )
    by_role: dict[str, tuple[_KernelNodeInfo, dict[str, Any]]] = {}
    for ki in body_kernels.values():
        matched = None
        for rname in role_names:
            rm = _role_meta(ki, rname)
            if rm is not None:
                matched = (rname, rm)
                break
        if matched is None or matched[0] in by_role:
            return 0
        by_role[matched[0]] = (ki, matched[1])
    if len(by_role) != 12:
        return 0

    k_mjv, m_mjv = by_role["mul_jac_vec_sparse_noncompact"]
    k_mulm, m_mulm = by_role["mul_m_sparse"]
    k_ls, m_ls_outer = by_role["linesearch_iter"]
    k_zcc, m_zcc = by_role["zero_change_counters"]
    k_uefc, m_uefc = by_role["update_efc_pyramidal"]
    k_hinc, m_hinc_outer = by_role["h_incremental"]
    k_zero, m_zero = by_role["zero_2d"]
    k_fscat, m_fscat = by_role["force_scatter_lds"]
    k_zgd, m_zgd = by_role["zero_grad_dot"]
    k_grad, m_grad = by_role["grad_2d"]
    k_chol, m_chol = by_role["chol_loop"]
    k_done, m_done = by_role["solve_done"]

    m_ls = m_ls_outer.get("persistent")
    m_hinc = m_hinc_outer.get("persistent")
    if not isinstance(m_ls, dict) or not isinstance(m_hinc, dict):
        return 0
    if m_ls.get("fuse_jv") or not m_ls.get("incremental") or m_ls.get("is_elliptic"):
        return 0
    if int(m_mjv.get("aref_idx", -1)) >= 0:
        return 0
    if not m_zgd.get("stable_fast") or not m_grad.get("stable_fast"):
        return 0

    # Collapse non-kernel nodes to verify exact kernel->kernel DAG topology.
    fwd, _rev = _build_adj(body_edges)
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

    n_mjv, n_mulm, n_ls, n_zcc = k_mjv.node, k_mulm.node, k_ls.node, k_zcc.node
    n_uefc, n_hinc, n_zero, n_fscat = k_uefc.node, k_hinc.node, k_zero.node, k_fscat.node
    n_zgd, n_grad, n_chol, n_done = k_zgd.node, k_grad.node, k_chol.node, k_done.node

    # Allow mjv/mulm in parallel or sequential before ls; h_incremental parallel with zero->fscat->zgd->grad.
    prefix_par = (
        not krev[n_mjv]
        and not krev[n_mulm]
        and krev[n_ls] == {n_mjv, n_mulm}
        and kfwd[n_mulm] == {n_ls}
        and kfwd[n_mjv].issubset({n_ls, n_hinc})
        and n_ls in kfwd[n_mjv]
    )
    if not prefix_par:
        return 0
    if (
        kfwd[n_ls] != {n_zcc}
        or krev[n_zcc] != {n_ls}
        or kfwd[n_zcc] != {n_uefc}
        or krev[n_uefc] != {n_zcc}
        or kfwd[n_uefc] != {n_hinc, n_zero}
        or not krev[n_hinc].issubset({n_uefc, n_mjv})
        or n_uefc not in krev[n_hinc]
        or kfwd[n_hinc] != {n_chol}
        or krev[n_zero] != {n_uefc}
        or kfwd[n_zero] != {n_fscat}
        or krev[n_fscat] != {n_zero}
        or kfwd[n_fscat] != {n_zgd}
        or krev[n_zgd] != {n_fscat}
        or kfwd[n_zgd] != {n_grad}
        or krev[n_grad] != {n_zgd}
        or kfwd[n_grad] != {n_chol}
        or krev[n_chol] != {n_hinc, n_grad}
        or kfwd[n_chol] != {n_done}
        or krev[n_done] != {n_chol}
        or kfwd[n_done]
    ):
        return 0

    lb_mulm = _read_launch_bounds(k_mulm.kernel_params, 2)
    lb_ls = _read_launch_bounds(k_ls.kernel_params, 2)
    lb_uefc = _read_launch_bounds(k_uefc.kernel_params, 2)
    lb_hinc = _read_launch_bounds(k_hinc.kernel_params, 3)
    lb_zgd = _read_launch_bounds(k_zgd.kernel_params, 1)
    lb_grad = _read_launch_bounds(k_grad.kernel_params, 2)
    lb_chol = _read_launch_bounds(k_chol.kernel_params, 1)
    lb_done = _read_launch_bounds(k_done.kernel_params, 1)
    if any(lb is None for lb in (lb_mulm, lb_ls, lb_uefc, lb_hinc, lb_zgd, lb_grad, lb_chol, lb_done)):
        return 0

    nworld = int(lb_mulm.shape[0])
    nv = int(lb_mulm.shape[1])
    if nworld < 64 or not (48 < nv <= 96):
        return 0
    if (
        int(lb_ls.shape[0]) != nworld
        or int(lb_uefc.shape[0]) != nworld
        or int(lb_hinc.shape[0]) != nworld
        or int(lb_zgd.shape[0]) != nworld
        or int(lb_grad.shape[0]) != nworld
        or int(lb_grad.shape[1]) != nv
        or int(lb_chol.shape[0]) != nworld
        or int(lb_done.shape[0]) != nworld
    ):
        return 0

    nv_ls = _read_scalar_i32(k_ls.kernel_params, int(m_ls["nv_idx"]))
    opt_iters = _read_scalar_i32(k_done.kernel_params, int(m_done["iters_idx"]))
    njmax1 = _read_scalar_i32(k_ls.kernel_params, int(m_ls["njmax_idx"]))
    njmax_u = _read_scalar_i32(k_uefc.kernel_params, int(m_uefc["njmax_idx"]))
    njmax_mjv = _read_scalar_i32(k_mjv.kernel_params, int(m_mjv["njmax_idx"]))
    if (
        nv_ls != nv
        or opt_iters is None or opt_iters <= 0
        or njmax1 is None or njmax1 <= 0
        or njmax1 != njmax_u or njmax1 != njmax_mjv
    ):
        return 0

    def _rd(kinfo: _KernelNodeInfo, idx: int) -> array_t | None:
        d = _read_array_desc(kinfo.kernel_params, idx)
        if d is None or not int(d.data):
            return None
        return d

    def _same(a: array_t | None, b: array_t | None, ndim: int) -> bool:
        return a is not None and b is not None and _array_sig(a, ndim) == _array_sig(b, ndim)

    # Read descriptors across the 12 body stages
    d_nefc_mjv = _rd(k_mjv, int(m_mjv["nefc_idx"]))
    d_rownnz = _rd(k_mjv, int(m_mjv["rownnz_idx"]))
    d_rowadr = _rd(k_mjv, int(m_mjv["rowadr_idx"]))
    d_colind = _rd(k_mjv, int(m_mjv["colind_idx"]))
    d_J = _rd(k_mjv, int(m_mjv["j_idx"]))
    d_search_mjv = _rd(k_mjv, int(m_mjv["vec_idx"]))
    d_jv_mjv = _rd(k_mjv, int(m_mjv["out_idx"]))

    d_rowadr_m = _rd(k_mulm, int(m_mulm["rowadr_idx"]))
    d_entry_m = _rd(k_mulm, int(m_mulm["entry_idx"]))
    d_M = _rd(k_mulm, int(m_mulm["m_idx"]))
    d_search0 = _rd(k_mulm, int(m_mulm["vec_idx"]))
    d_mv0 = _rd(k_mulm, int(m_mulm["res_idx"]))

    d_tol1 = _rd(k_ls, int(m_ls["tol_idx"]))
    d_ls_tol = _rd(k_ls, int(m_ls["ls_tol_idx"]))
    d_ne1 = _rd(k_ls, int(m_ls["ne_idx"]))
    d_nf1 = _rd(k_ls, int(m_ls["nf_idx"]))
    d_nefc1 = _rd(k_ls, int(m_ls["nefc_idx"]))
    d_qs1 = _rd(k_ls, int(m_ls["qfrc_smooth_idx"]))
    d_D1 = _rd(k_ls, int(m_ls["d_idx"]))
    d_floss1 = _rd(k_ls, int(m_ls["floss_idx"]))
    d_scale1 = _rd(k_ls, int(m_ls["scale_idx"]))
    d_ja_in1 = _rd(k_ls, int(m_ls["jaref_in_idx"]))
    d_ja_out1 = _rd(k_ls, int(m_ls["jaref_out_idx"]))
    d_search1 = _rd(k_ls, int(m_ls["search_idx"]))
    d_sdot1 = _rd(k_ls, int(m_ls["sdot_idx"]))
    d_mv1 = _rd(k_ls, int(m_ls["mv_idx"]))
    d_jv_in1 = _rd(k_ls, int(m_ls["jv_in_idx"]))
    d_done1 = _rd(k_ls, int(m_ls["done_idx"]))
    d_qacc = _rd(k_ls, int(m_ls["qacc_idx"]))
    d_Ma1 = _rd(k_ls, int(m_ls["ma_idx"]))
    d_ov1 = _rd(k_ls, int(m_ls["overflow_idx"]))
    d_imp1 = _rd(k_ls, int(m_ls["imp_idx"]))
    d_alpha1 = _rd(k_ls, int(m_ls["alpha_idx"]))
    d_lsexh1 = _rd(k_ls, int(m_ls["ls_exh_idx"]))

    d_qcnt_zcc = _rd(k_zcc, int(m_zcc["arr0_idx"]))
    d_scnt_zcc = _rd(k_zcc, int(m_zcc["arr1_idx"]))

    d_force = _rd(k_uefc, int(m_uefc["force_idx"]))
    d_state = _rd(k_uefc, int(m_uefc["state_idx"]))
    d_qids = _rd(k_uefc, int(m_uefc["qids_idx"]))
    d_qcnt = _rd(k_uefc, int(m_uefc["qcnt_idx"]))
    d_scnt = _rd(k_uefc, int(m_uefc["scnt_idx"]))

    d_H3 = _rd(k_hinc, int(m_hinc["h_idx"]))
    d_qfrc_z = _rd(k_zero, int(m_zero["out_idx"]))
    d_qfrc_f = _rd(k_fscat, int(m_fscat["out_idx"]))

    d_gdot_z = _rd(k_zgd, int(m_zgd["grad_dot_idx"]))
    d_ndec_z = _rd(k_zgd, int(m_zgd["ndec_idx"]))
    d_gscale = _rd(k_zgd, int(m_zgd["scale_idx"]))
    d_su_z = _rd(k_zgd, int(m_zgd["unchanged_idx"]))

    d_grad_g = _rd(k_grad, int(m_grad["grad_idx"]))
    d_qfrc_g = _rd(k_grad, int(m_grad["qfrc_idx"]))

    d_H4 = _rd(k_chol, int(m_chol["a_idx"]))
    d_Hfactor = _rd(k_chol, int(m_chol["u_idx"]))
    d_grad_c = _rd(k_chol, int(m_chol["b_idx"]))
    d_search_c = _rd(k_chol, int(m_chol["r_idx"]))

    d_niter = _rd(k_done, int(m_done["niter_idx"]))
    d_nsolving = _rd(k_done, int(m_done["nsolving_idx"]))

    req = (
        d_nefc_mjv, d_rownnz, d_rowadr, d_colind, d_J, d_search_mjv, d_jv_mjv,
        d_rowadr_m, d_entry_m, d_M, d_search0, d_mv0,
        d_tol1, d_ls_tol, d_ne1, d_nf1, d_nefc1, d_qs1, d_D1, d_floss1, d_scale1,
        d_ja_in1, d_ja_out1, d_search1, d_sdot1, d_mv1, d_jv_in1, d_done1,
        d_qacc, d_Ma1, d_ov1, d_imp1, d_alpha1, d_lsexh1,
        d_qcnt_zcc, d_scnt_zcc, d_force, d_state, d_qids, d_qcnt, d_scnt,
        d_H3, d_qfrc_z, d_qfrc_f, d_gdot_z, d_ndec_z, d_gscale, d_su_z,
        d_grad_g, d_qfrc_g, d_H4, d_Hfactor, d_grad_c, d_search_c, d_niter, d_nsolving,
    )
    if any(x is None for x in req):
        return 0

    # Cross-check buffer identity across stages
    if not (
        _same(d_nefc_mjv, d_nefc1, 1)
        and _same(d_search_mjv, d_search0, 2)
        and _same(d_search0, d_search1, 2)
        and _same(d_mv0, d_mv1, 2)
        and _same(d_jv_mjv, d_jv_in1, 2)
        and _same(d_ja_in1, d_ja_out1, 2)
        and _same(d_qcnt, d_qcnt_zcc, 1)
        and _same(d_scnt, d_scnt_zcc, 1)
        and _same(d_qfrc_z, d_qfrc_f, 2)
        and _same(d_qfrc_z, d_qfrc_g, 2)
        and _same(_rd(k_uefc, int(m_uefc["jaref_idx"])), d_ja_in1, 2)
        and _same(_rd(k_uefc, int(m_uefc["d_idx"])), d_D1, 2)
        and _same(_rd(k_uefc, int(m_uefc["floss_idx"])), d_floss1, 2)
        and _same(_rd(k_uefc, int(m_uefc["done_idx"])), d_done1, 1)
        and _same(_rd(k_uefc, int(m_uefc["ls_exh_idx"])), d_lsexh1, 1)
        and _same(_rd(k_hinc, int(m_hinc["rownnz_idx"])), d_rownnz, 2)
        and _same(_rd(k_hinc, int(m_hinc["rowadr_idx"])), d_rowadr, 2)
        and _same(_rd(k_hinc, int(m_hinc["colind_idx"])), d_colind, 3)
        and _same(_rd(k_hinc, int(m_hinc["j_idx"])), d_J, 3)
        and _same(_rd(k_hinc, int(m_hinc["d_idx"])), d_D1, 2)
        and _same(_rd(k_hinc, int(m_hinc["state_idx"])), d_state, 2)
        and _same(_rd(k_hinc, int(m_hinc["qids_idx"])), d_qids, 2)
        and _same(_rd(k_hinc, int(m_hinc["qcnt_idx"])), d_qcnt, 1)
        and _same(d_H3, d_H4, 3)
        and int(d_grad_c.data) == int(d_grad_g.data)
        and int(d_search_c.data) == int(d_search0.data)
        and _same(_rd(k_grad, int(m_grad["smooth_idx"])), d_qs1, 2)
        and _same(_rd(k_grad, int(m_grad["ma_idx"])), d_Ma1, 2)
        and _same(_rd(k_grad, int(m_grad["done_idx"])), d_done1, 1)
        and _same(_rd(k_grad, int(m_grad["grad_dot_idx"])), d_gdot_z, 1)
        and _same(_rd(k_zgd, int(m_zgd["done_idx"])), d_done1, 1)
        and _same(_rd(k_zgd, int(m_zgd["alpha_idx"])), d_alpha1, 1)
        and _same(_rd(k_done, int(m_done["tol_idx"])), d_tol1, 1)
        and _same(_rd(k_done, int(m_done["scale_idx"])), d_scale1, 1)
        and _same(_rd(k_done, int(m_done["grad_dot_idx"])), d_gdot_z, 1)
        and _same(_rd(k_done, int(m_done["ndec_idx"])), d_ndec_z, 1)
        and _same(_rd(k_done, int(m_done["imp_idx"])), d_imp1, 1)
        and _same(_rd(k_done, int(m_done["alpha_idx"])), d_alpha1, 1)
        and _same(_rd(k_done, int(m_done["done_in_idx"])), d_done1, 1)
        and _same(_rd(k_done, int(m_done["done_out_idx"])), d_done1, 1)
        and _same(_rd(k_done, int(m_done["overflow_idx"])), d_ov1, 1)
    ):
        return 0

    # Contiguous innermost-stride checks
    if int(d_rowadr_m.strides[0]) != 4 or int(d_entry_m.strides[0]) != 8:
        return 0
    for d2 in (
        d_M, d_qs1, d_D1, d_floss1, d_ja_in1, d_search0, d_mv0, d_jv_in1,
        d_qacc, d_Ma1, d_qfrc_g, d_force, d_state, d_qids, d_grad_g, d_rownnz, d_rowadr,
    ):
        if int(d2.strides[1]) != 4 or (int(d2.strides[0]) & 3) != 0:
            return 0
    for d3 in (d_J, d_colind):
        if int(d3.strides[2]) != 4 or (int(d3.strides[0]) & 3) != 0:
            return 0
    if int(d_H4.strides[2]) != 4 or (int(d_H4.strides[1]) & 3) != 0 or (int(d_H4.strides[0]) & 3) != 0:
        return 0
    if int(d_Hfactor.strides[2]) != 4 or (int(d_Hfactor.strides[1]) & 3) != 0 or (int(d_Hfactor.strides[0]) & 3) != 0:
        return 0
    if int(d_H4.shape[1]) <= 0 or int(d_H4.shape[1]) > 96 or (int(d_H4.shape[1]) & 15) != 0 or int(d_H4.shape[1]) != int(d_H4.shape[2]):
        return 0
    if int(d_tol1.shape[0]) <= 0 or int(d_ls_tol.shape[0]) <= 0:
        return 0

    # Check if we can ALSO fuse the 10-node sparse pyramidal init chain in parent_graph right before cond_node!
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
                if nt_p in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_MEM_FREE, _NODE_TYPE_WAIT_EVENT):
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
                im0 = _role_meta(ik[0], "mul_jac_vec_sparse_noncompact")
                im1 = _role_meta(ik[1], "mul_m_sparse")
                im2 = _role_meta(ik[2], "update_efc_pyramidal_init")
                im3 = _role_meta(ik[3], "zero_2d")
                im4 = _role_meta(ik[4], "force_scatter_lds")
                im5 = _role_meta(ik[5], "zero_grad_dot")
                im6 = _role_meta(ik[6], "grad_2d")
                im7 = _role_meta(ik[7], "h_seed")
                im8 = _role_meta(ik[8], "h_gram")
                im9 = _role_meta(ik[9], "chol_initial")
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
                            and _same(_rd(ik[1], int(im1["m_idx"])), d_M, 2)
                            and _same(_rd(ik[1], int(im1["vec_idx"])), d_qacc, 2)
                            and _same(_rd(ik[1], int(im1["res_idx"])), d_Ma1, 2)
                            and _same(_rd(ik[1], int(im1["skip_idx"])), d_done1, 1)
                            and _same(_rd(ik[2], int(im2["efc_force_out_idx"])), d_force, 2)
                            and _same(_rd(ik[2], int(im2["efc_state_out_idx"])), d_state, 2)
                            and _same(_rd(ik[3], int(im3["out_idx"])), d_qfrc_g, 2)
                            and _same(_rd(ik[4], int(im4["out_idx"])), d_qfrc_g, 2)
                            and _same(_rd(ik[6], int(im6["grad_idx"])), d_grad_g, 2)
                            and _same(_rd(ik[7], int(im7["h_idx"])), d_H4, 3)
                            and _same(_rd(ik[8], int(im8["h_idx"])), d_H4, 3)
                            and _same(_rd(ik[9], int(im9["a_idx"])), d_H4, 3)
                            and _rd(ik[9], int(im9["r_idx"])) is not None
                            and int(_rd(ik[9], int(im9["r_idx"])).data) == int(d_search0.data)  # type: ignore[union-attr]
                        ):
                            do_fuse_init = True
                            init_chain_nodes = [x.node for x in ik]
                            d_aref0 = d_ar0

    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        PersistentSolveArgs,
        get_or_compile_persistent_sparse_pyramidal_mw,
    )

    if njmax1 <= 64:
        rc_cap = 64
    elif njmax1 > 128:
        rc_cap = 192
    else:
        rc_cap = 128
    always_rc = njmax1 <= rc_cap

    fn_ptr = get_or_compile_persistent_sparse_pyramidal_mw(
        device,
        runtime,
        nv_const=nv,
        ls_iterations=int(m_ls["ls_iterations"]),
        st_sat=int(m_uefc["STATE_SATISFIED"]),
        st_quad=int(m_uefc["STATE_QUADRATIC"]),
        st_lneg=int(m_uefc["STATE_LINEARNEG"]),
        st_lpos=int(m_uefc["STATE_LINEARPOS"]),
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=do_fuse_init,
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
        efc_J_rownnz=int(d_rownnz.data),
        efc_J_rowadr=int(d_rowadr.data),
        efc_J_colind=int(d_colind.data),
        efc_J=int(d_J.data),
        efc_D=int(d_D1.data),
        efc_frictionloss=int(d_floss1.data),
        inertia_scale=int(d_scale1.data),
        search_unchanged=int(d_su_z.data),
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
        ls_exhausted=int(d_lsexh1.data),
        qfrc_constraint=int(d_qfrc_g.data),
        efc_force=int(d_force.data),
        efc_state=int(d_state.data),
        quad_changed_ids=int(d_qids.data),
        quad_changed_count=int(d_qcnt.data),
        state_changed_count=int(d_scnt.data),
        grad=int(d_grad_g.data),
        grad_dot=int(d_gdot_z.data),
        newton_decrement=int(d_ndec_z.data),
        grad_scale=int(d_gscale.data),
        H=int(d_H4.data),
        solver_niter=int(d_niter.data),
        nsolving=int(d_nsolving.data),
        M_colind=int(d_Hfactor.data),
        M_hinit_i=0,
        efc_aref=int(d_aref0.data) if (do_fuse_init and d_aref0 is not None) else 0,
        nworld=nworld,
        nv=nv,
        njmax=njmax1,
        opt_iterations=opt_iters,
        opt_tol_len=int(d_tol1.shape[0]),
        opt_ls_tol_len=int(d_ls_tol.shape[0]),
        overflow_ls_bit=int(m_ls["overflow_ls_bit"]),
        overflow_iter_bit=int(m_done["overflow_bit"]),
        h_shape1=int(d_H4.shape[1]),
        h_shape2=int(d_H4.shape[2]),
        j_flat_len=int(d_J.shape[2]),
        qids_cols=int(d_qids.shape[1]),
        s0_M=int(d_M.strides[0]) >> 2,
        s0_qfrc_smooth=int(d_qs1.strides[0]) >> 2,
        s0_rownnz=int(d_rownnz.strides[0]) >> 2,
        s0_rowadr=int(d_rowadr.strides[0]) >> 2,
        s0_colind=int(d_colind.strides[0]) >> 2,
        s0_J=int(d_J.strides[0]) >> 2,
        s0_D=int(d_D1.strides[0]) >> 2,
        s0_floss=int(d_floss1.strides[0]) >> 2,
        s0_Jaref=int(d_ja_in1.strides[0]) >> 2,
        s0_search=int(d_search0.strides[0]) >> 2,
        s0_mv=int(d_mv0.strides[0]) >> 2,
        s0_jv=int(d_jv_in1.strides[0]) >> 2,
        s0_qacc=int(d_qacc.strides[0]) >> 2,
        s0_Ma=int(d_Ma1.strides[0]) >> 2,
        s0_qfrc_constraint=int(d_qfrc_g.strides[0]) >> 2,
        s0_efc_force=int(d_force.strides[0]) >> 2,
        s0_efc_state=int(d_state.strides[0]) >> 2,
        s0_qids=int(d_qids.strides[0]) >> 2,
        s0_grad=int(d_grad_g.strides[0]) >> 2,
        s0_H=int(d_H4.strides[0]) >> 2,
        s1_H=int(d_H4.strides[1]) >> 2,
        s1_J=int(d_Hfactor.strides[1]) >> 2,
        nC=int(d_Hfactor.strides[0]) >> 2,
        s0_aref=(int(d_aref0.strides[0]) >> 2) if (do_fuse_init and d_aref0 is not None) else 0,
    )

    total_bytes = 16 + ctypes.sizeof(PersistentSolveArgs)
    host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(owner_graph), ctypes.c_size_t(total_bytes))
    if not host_buf:
        return 0
    arg_addr = int(host_buf) + 16
    ctypes.memmove(arg_addr, ctypes.byref(args), ctypes.sizeof(PersistentSolveArgs))
    ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

    grid_arr = (ctypes.c_uint32 * 3)(nworld, 1, 1)
    block_arr = (ctypes.c_uint32 * 3)(32, 1, 1)
    dyn_smem = 3456
    target_node = init_chain_nodes[0] if do_fuse_init else k_ls.node
    ret = int(
        core.wp_hip_graph_kernel_node_set_info(
            ctypes.c_void_p(target_node),
            ctypes.c_void_p(fn_ptr),
            grid_arr,
            block_arr,
            ctypes.c_uint32(dyn_smem),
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

    for node_ptr in body_kernels:
        if node_ptr != k_ls.node:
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
    or 12-node high-DOF sparse pyramidal per-world Newton solver loop body into a single
    persistent HIP kernel.
    """
    if os.environ.get("WARP_HIP_PERSISTENT_SOLVER", "1") == "0":
        return 0
    if len(body_kernels) == 12:
        res_ec = _plan_pass14_elliptic_compact(
            core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
            parent_graph=parent_graph, cond_node=cond_node,
        )
        if res_ec:
            return res_ec
        return _plan_pass14_sparse_pyramidal_multiwave(
            core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
            parent_graph=parent_graph, cond_node=cond_node,
        )
    if len(body_kernels) in (9, 11):
        return _plan_pass14_elliptic(
            core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
            init_fuse=init_fuse,
            parent_graph=parent_graph,
            cond_node=cond_node,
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

    def _role_meta_sp(ki: _KernelNodeInfo, role: str) -> dict[str, Any] | None:
        em = _ELLIPTIC_ROLE_REGISTRY.get(ki.func)
        if em is not None and em.role == role:
            return em.info
        if ki.meta is not None and ki.meta.role == role:
            return ki.meta.info
        return None

    # Check if we can ALSO fuse the 10-kernel sparse pyramidal init chain (+ optional nsolving.fill_(nworld))
    # right before cond_node in parent_graph!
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
            rev_k: list[_KernelNodeInfo] = []
            cur_p = cond_node
            nsolving_ptr_sp = int(d_nsolving.data)
            for _ in range(32):
                ps = p_rev.get(cur_p, ())
                if len(ps) != 1:
                    break
                prv = ps[0]
                if len(p_fwd.get(prv, ())) != 1:
                    break
                nt_p = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(prv)))
                if nt_p in (_NODE_TYPE_EVENT_RECORD, _NODE_TYPE_EMPTY, _NODE_TYPE_MEM_FREE, _NODE_TYPE_WAIT_EVENT):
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
                            and int(ctypes.c_uint64.from_address(p0).value) == nsolving_ptr_sp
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
                im0 = _role_meta_sp(ik[0], "mul_jac_vec_sparse_noncompact")
                im1 = _role_meta_sp(ik[1], "mul_m_sparse")
                im2 = _role_meta_sp(ik[2], "update_efc_pyramidal_init")
                im3 = _role_meta_sp(ik[3], "zero_2d")
                im4 = _role_meta_sp(ik[4], "force_scatter_lds")
                im5 = _role_meta_sp(ik[5], "zero_grad_dot")
                im6 = _role_meta_sp(ik[6], "grad_2d")
                im7 = _role_meta_sp(ik[7], "h_seed")
                im8 = _role_meta_sp(ik[8], "h_gram")
                im9 = _role_meta_sp(ik[9], "unblocked_chol_solve")
                if all(x is not None for x in (im0, im1, im2, im3, im4, im5, im6, im7, im8, im9)):
                    assert im0 and im1 and im2 and im3 and im4 and im5 and im6 and im7 and im8 and im9
                    if int(im0.get("aref_idx", -1)) >= 0 and int(im9["tile_size"]) == tile_size:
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
                            and _same(_rd(ik[0], int(im0["j_idx"])), d_J1, 3)
                            and _same(_rd(ik[1], int(im1["m_idx"])), d_M, 2)
                            and _same(_rd(ik[1], int(im1["vec_idx"])), d_qacc, 2)
                            and _same(_rd(ik[1], int(im1["res_idx"])), d_Ma1, 2)
                            and _same(_rd(ik[1], int(im1["skip_idx"])), d_done1, 1)
                            and _same(_rd(ik[2], int(im2["efc_force_out_idx"])), d_force, 2)
                            and _same(_rd(ik[2], int(im2["efc_state_out_idx"])), d_state2, 2)
                            and _same(_rd(ik[3], int(im3["out_idx"])), d_qfrc, 2)
                            and _same(_rd(ik[4], int(im4["out_idx"])), d_qfrc, 2)
                            and _same(_rd(ik[6], int(im6["grad_idx"])), d_grad2, 2)
                            and _same(_rd(ik[7], int(im7["h_idx"])), d_H3, 3)
                            and _same(_rd(ik[8], int(im8["h_idx"])), d_H3, 3)
                            and _same(_rd(ik[9], int(im9["h_idx"])), d_H3, 3)
                            and _same(_rd(ik[9], int(im9["grad_idx"])), d_grad2, 2)
                            and _same(_rd(ik[9], int(im9["search_idx"])), d_search0, 2)
                        ):
                            do_fuse_init = True
                            init_chain_nodes = [x.node for x in ik]
                            d_aref0 = d_ar0

    from warp._src.hip_persistent_solver import (  # noqa: PLC0415
        PersistentSolveArgs,
        get_or_compile_persistent_solver,
    )

    rc_cap = 64 if njmax1 <= 64 else 128
    always_rc = njmax1 <= rc_cap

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
        is_sparse=True,
        rc_cap=rc_cap,
        always_rc=always_rc,
        fuse_init=do_fuse_init,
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
        efc_aref=int(d_aref0.data) if (do_fuse_init and d_aref0 is not None) else 0,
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
        s0_aref=(int(d_aref0.strides[0]) >> 2) if (do_fuse_init and d_aref0 is not None) else 0,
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
    target_node = init_chain_nodes[0] if do_fuse_init else chain[0]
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


def _append_row_lds_atomic_tag(adj, writes_out: list[int]) -> None:
    """Persist 2D row-LDS-atomic metadata and encode _RW_TAG_ROW_LDS_ATOMIC into writes_out."""
    meta = getattr(adj, "hip_row_lds_atomic_meta", None)
    if not meta:
        return
    tag_hex = str(meta["tag"])
    try:
        import json  # noqa: PLC0415
        import warp  # noqa: PLC0415

        cache_dir = getattr(warp.config, "kernel_cache_dir", None)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            meta_path = os.path.join(cache_dir, f"hip_row_lds_meta_{tag_hex}.json")
            if not os.path.exists(meta_path):
                tmp_path = f"{meta_path}.tmp.{os.getpid()}"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "tag": tag_hex,
                            "target_indices": list(meta["target_indices"]),
                            "target_names": list(meta["target_names"]),
                            "num_args": int(meta["num_args"]),
                            "arg_sizes": list(meta["arg_sizes"]),
                            "arg_decls": list(meta["arg_decls"]),
                            "decl_part": meta["decl_part"],
                            "lds_exec": meta["lds_exec"],
                            "has_non_target_writes": bool(meta["has_non_target_writes"]),
                        },
                        f,
                    )
                os.replace(tmp_path, meta_path)
    except Exception:
        return
    tag_int = int(tag_hex, 16)
    t_indices = [int(x) for x in meta["target_indices"]]
    a_sizes = [int(x) for x in meta["arg_sizes"]]
    payload = [
        (tag_int >> 0) & 0xFFFF,
        (tag_int >> 16) & 0xFFFF,
        (tag_int >> 32) & 0xFFFF,
        (tag_int >> 48) & 0xFFFF,
        int(meta["num_args"]),
        1 if meta["has_non_target_writes"] else 0,
        len(t_indices),
        *t_indices,
        *a_sizes,
    ]
    writes_out.extend([_RW_TAG_ROW_LDS_ATOMIC, len(payload), *payload])


def _find_cu_text_by_marker(cache_dir: str, marker: str) -> str | None:
    """Locate a cached .cu file containing `marker` under `cache_dir`."""
    for root, _dirs, files in os.walk(cache_dir):
        for fn in files:
            if not fn.endswith(".cu"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                if marker in txt:
                    return txt
            except OSError:
                continue
    return None


def _split_cu_header_and_helpers(cu_text: str) -> tuple[str, str] | None:
    """Split a generated Warp .cu file into (common_header, device_helpers_before_first_extern_c)."""
    hdr_marker = "#define builtin_block_dim() wp::block_dim()"
    hdr_pos = cu_text.find(hdr_marker)
    if hdr_pos < 0:
        return None
    hdr_end = hdr_pos + len(hdr_marker)
    ext_pos = cu_text.find('extern "C"', hdr_end)
    if ext_pos < 0:
        return None
    # Strip trailing `#if defined(__gfx1201__)` right before `extern "C"` if present
    helpers = cu_text[hdr_end:ext_pos]
    lines = helpers.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip().startswith("#if"):
        lines.pop()
    return cu_text[:hdr_end], "\n".join(lines)


def _get_or_compile_fused_2lds(
    device,
    runtime,
    tag1: str,
    tag2: str,
    p2_to_p1_map: tuple[int, ...],
    store_only: bool,
) -> int | None:
    """Synthesize, compile, and cache a general fused 2-producer row-LDS-atomic HIP kernel."""
    key = (device.ordinal, tag1, tag2, p2_to_p1_map, store_only)
    cached = _FUSED_2LDS_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import json  # noqa: PLC0415
    import re  # noqa: PLC0415
    import warp  # noqa: PLC0415

    cache_dir = getattr(warp.config, "kernel_cache_dir", None)
    if not cache_dir:
        return None

    m1_path = os.path.join(cache_dir, f"hip_row_lds_meta_{tag1}.json")
    m2_path = os.path.join(cache_dir, f"hip_row_lds_meta_{tag2}.json")
    if not (os.path.exists(m1_path) and os.path.exists(m2_path)):
        return None
    try:
        with open(m1_path, "r", encoding="utf-8") as f:
            m1 = json.load(f)
        with open(m2_path, "r", encoding="utf-8") as f:
            m2 = json.load(f)
    except OSError:
        return None

    map_sig = "".join(str(x) for x in p2_to_p1_map)
    so_sig = "so" if store_only else "rmw"
    kernel_name = f"hip_fused_2lds_{tag1}_{tag2}_{map_sig}_{so_sig}"
    out_dir = os.path.join(cache_dir, f"hip_fused_2lds_{tag1}_{tag2}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        cu1 = _find_cu_text_by_marker(cache_dir, f"// hip_row_lds_tag:{tag1}")
        cu2 = _find_cu_text_by_marker(cache_dir, f"// hip_row_lds_tag:{tag2}")
        if cu1 is None or cu2 is None:
            return None
        sp1 = _split_cu_header_and_helpers(cu1)
        sp2 = _split_cu_header_and_helpers(cu2)
        if sp1 is None or sp2 is None:
            return None
        common_hdr, helpers1 = sp1
        _, helpers2 = sp2

        def _parse_arg_decl(decl: str) -> tuple[str, str]:
            parts = decl.rsplit(" ", 1)
            return parts[0].strip(), parts[1].strip()

        p1_sig_args = []
        p1_binds = []
        t1_set = set(m1["target_indices"])
        for i, decl in enumerate(m1["arg_decls"]):
            atype, aname = _parse_arg_decl(decl)
            p1_sig_args.append(f"    {atype} _p1_a{i}")
            if i not in t1_set:
                p1_binds.append(f"                auto& {aname} = _p1_a{i};")

        p2_sig_args = []
        p2_binds = []
        t2_set = set(m2["target_indices"])
        for j, decl in enumerate(m2["arg_decls"]):
            atype, aname = _parse_arg_decl(decl)
            p2_sig_args.append(f"    {atype} _p2_a{j}")
            if j not in t2_set:
                p2_binds.append(f"                auto& {aname} = _p2_a{j};")

        n_targets = len(m1["target_indices"])
        nvar_decls = []
        ptr_decls = []
        p1_tbinds = []
        p2_tbinds = []
        flush_lines = []
        offset_expr = "0u"
        for k in range(n_targets):
            t1_idx = int(m1["target_indices"][k])
            t1_name = m1["target_names"][k]
            nvar = f"_lds_n{k}"
            nvar_decls.append(f"    const unsigned int {nvar} = static_cast<unsigned int>(_p1_a{t1_idx}.shape[1]);")
            ptr_decls.append(f"    float* __restrict__ _lds_t{k} = _lds_base + ({offset_expr});")
            p1_tbinds.append(f"                float* __restrict__ _lds_{t1_name} = _lds_t{k};")
            if store_only:
                flush_lines.append(
                    f"            {{\n"
                    f"                float* __restrict__ _dst = _p1_a{t1_idx}.data + static_cast<size_t>(_lds_row) * (static_cast<size_t>(_p1_a{t1_idx}.strides[0]) >> 2);\n"
                    f"                for (unsigned int _fi = _lds_tid; _fi < {nvar}; _fi += _lds_sub_dim) {{\n"
                    f"                    _dst[_fi] = _lds_t{k}[_fi];\n"
                    f"                }}\n"
                    f"            }}"
                )
            else:
                flush_lines.append(
                    f"            {{\n"
                    f"                float* __restrict__ _dst = _p1_a{t1_idx}.data + static_cast<size_t>(_lds_row) * (static_cast<size_t>(_p1_a{t1_idx}.strides[0]) >> 2);\n"
                    f"                for (unsigned int _fi = _lds_tid; _fi < {nvar}; _fi += _lds_sub_dim) {{\n"
                    f"                    const float _v = _lds_t{k}[_fi];\n"
                    f"                    if (_v != 0.0f) _dst[_fi] += _v;\n"
                    f"                }}\n"
                    f"            }}"
                )
            offset_expr = f"({offset_expr}) + {nvar}"

        for m_idx in range(n_targets):
            t2_name = m2["target_names"][m_idx]
            mapped_k = int(p2_to_p1_map[m_idx])
            p2_tbinds.append(f"                float* __restrict__ _lds_{t2_name} = _lds_t{mapped_k};")

        def _scope_labels(body: str, pfx: str) -> str:
            body = body.replace("_lds_col_done", f"_lds_col_done_{pfx}")
            body = re.sub(r"\b(_lds_(?:start|end)_(?:while|for)_\d+)\b", rf"_{pfx}\1", body)
            return body

        exec1 = _scope_labels(m1["lds_exec"], "p1")
        exec2 = _scope_labels(m2["lds_exec"], "p2")

        all_sig_args = [
            "    wp::launch_bounds_t<2> _p1_dim",
            "    wp::launch_bounds_t<2> _p2_dim",
            *p1_sig_args,
            *p2_sig_args,
        ]
        src = (
            common_hdr
            + "\nnamespace _p1 {\n"
            + helpers1
            + "\n}\nnamespace _p2 {\n"
            + helpers2
            + "\n}\n\n"
            + f'extern "C" __launch_bounds__(256) __global__ void {kernel_name}(\n'
            + ",\n".join(all_sig_args)
            + "\n)\n{\n"
            + "    const unsigned int _lds_s0 = static_cast<unsigned int>(_p1_dim.shape[0]);\n"
            + "    const unsigned int _lds_s1_1 = static_cast<unsigned int>(_p1_dim.shape[1]);\n"
            + "    const unsigned int _lds_s1_2 = static_cast<unsigned int>(_p2_dim.shape[1]);\n"
            + "\n".join(nvar_decls)
            + f"\n    const unsigned int _lds_tot = {offset_expr};\n"
            + "    __shared__ alignas(16) float _lds_mem[4096];\n"
            + "    const unsigned int _lds_rows_per_blk = (blockDim.x == 256u && _lds_s1_1 <= 128u && _lds_s1_2 <= 128u && _lds_tot <= 2048u) ? 2u : 1u;\n"
            + "    const unsigned int _lds_sub_dim = (_lds_rows_per_blk == 2u) ? 128u : blockDim.x;\n"
            + "    const unsigned int _lds_sub = (_lds_rows_per_blk == 2u) ? (threadIdx.x >> 7) : 0u;\n"
            + "    const unsigned int _lds_tid = (_lds_rows_per_blk == 2u) ? (threadIdx.x & 127u) : threadIdx.x;\n"
            + "    const unsigned int _lds_slice_stride = (_lds_rows_per_blk == 2u) ? 2048u : 0u;\n"
            + "    float* __restrict__ _lds_base = _lds_mem + _lds_sub * _lds_slice_stride;\n"
            + "\n".join(ptr_decls)
            + "\n    const unsigned int _lds_tot4 = (_lds_tot + 3u) >> 2;\n"
            + "    for (unsigned int _lds_base_row = blockIdx.x * _lds_rows_per_blk; _lds_base_row < _lds_s0; _lds_base_row += gridDim.x * _lds_rows_per_blk) {\n"
            + "        const unsigned int _lds_row = _lds_base_row + _lds_sub;\n"
            + "        const bool _lds_row_valid = (_lds_row < _lds_s0);\n"
            + "        float4* __restrict__ _lds_z4 = reinterpret_cast<float4*>(_lds_base);\n"
            + "        for (unsigned int _zi = _lds_tid; _zi < _lds_tot4; _zi += _lds_sub_dim) _lds_z4[_zi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            + "        __syncthreads();\n"
            + "        if (_lds_row_valid) {\n"
            + "            {\n"
            + "                using namespace _p1;\n"
            + "\n".join(p1_binds)
            + "\n"
            + "\n".join(p1_tbinds)
            + "\n"
            + m1["decl_part"]
            + "\n                for (unsigned int _lds_col = _lds_tid; _lds_col < _lds_s1_1; _lds_col += _lds_sub_dim) {\n"
            + exec1
            + "\n                _lds_col_done_p1:;\n"
            + "                }\n"
            + "            }\n"
            + "            {\n"
            + "                using namespace _p2;\n"
            + "\n".join(p2_binds)
            + "\n"
            + "\n".join(p2_tbinds)
            + "\n"
            + m2["decl_part"]
            + "\n                for (unsigned int _lds_col = _lds_tid; _lds_col < _lds_s1_2; _lds_col += _lds_sub_dim) {\n"
            + exec2
            + "\n                _lds_col_done_p2:;\n"
            + "                }\n"
            + "            }\n"
            + "        }\n"
            + "        __syncthreads();\n"
            + "        if (_lds_row_valid) {\n"
            + "\n".join(flush_lines)
            + "\n        }\n"
            + "        if (_lds_base_row + gridDim.x * _lds_rows_per_blk < _lds_s0) __syncthreads();\n"
            + "    }\n"
            + "}\n"
        )
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_2LDS_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass16_row_lds_atomic_fusion(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 16: Fuse [optional 1-2 zero memsets] -> 2D row-LDS-atomic producer 1 [-> producer 2]."""
    if not parent_graph or os.environ.get("WARP_HIP_ROW_LDS_FUSION", "1") == "0":
        return 0
    if not _ROW_LDS_ATOMIC_REGISTRY:
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    p_fwd, p_rev = _build_adj(p_edges)
    _TRANSPARENT = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD, _NODE_TYPE_MEM_ALLOC, _NODE_TYPE_MEM_FREE)

    def _node_type(n: int) -> int:
        return int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(n)))

    def _collect_preceding_zero_memsets(start_node: int, max_memsets: int = 2) -> list[tuple[int, int, int]]:
        """Walk backward along single-predecessor chain, collecting up to max_memsets MEMSET(0) nodes."""
        found: list[tuple[int, int, int]] = []
        cur = start_node
        visited: set[int] = {cur}
        while len(found) < max_memsets:
            preds = p_rev.get(cur, ())
            if len(preds) != 1:
                break
            prev = preds[0]
            if prev in visited or len(p_fwd.get(prev, ())) != 1:
                break
            visited.add(prev)
            nt = _node_type(prev)
            if nt in _TRANSPARENT:
                cur = prev
                continue
            if nt == _NODE_TYPE_MEMSET:
                mi = _get_hip_memset_node_info(prev)
                if mi is None or mi[2] != 0:
                    break
                found.append((prev, mi[0], mi[1]))
                cur = prev
                continue
            break
        return found

    def _next_kernel_node(start_node: int) -> _KernelNodeInfo | None:
        cur = start_node
        visited: set[int] = {cur}
        while True:
            succs = p_fwd.get(cur, ())
            if len(succs) != 1:
                return None
            nxt = succs[0]
            if nxt in visited or len(p_rev.get(nxt, ())) != 1:
                return None
            visited.add(nxt)
            if nxt in p_kernels:
                return p_kernels[nxt]
            if _node_type(nxt) in _TRANSPARENT:
                cur = nxt
                continue
            return None

    def _validate_targets(kinfo: _KernelNodeInfo, rmeta: dict[str, Any]):
        b = _read_launch_bounds(kinfo.kernel_params, 2)
        if b is None or int(b.coord_mult) != 1 or int(b.shape[0]) <= 0 or int(b.shape[1]) <= 0:
            return None
        nrows = int(b.shape[0])
        descs = []
        tot = 0
        for tidx in rmeta["target_indices"]:
            d = _read_array_desc(kinfo.kernel_params, tidx)
            if d is None:
                return None
            if (
                int(d.shape[0]) != nrows
                or int(d.shape[1]) <= 0
                or int(d.strides[1]) != 4
                or int(d.strides[0]) != 4 * int(d.shape[1])
            ):
                return None
            nbytes = nrows * int(d.strides[0])
            if _has_local_provenance(device.ordinal, d, nbytes) is None:
                return None
            descs.append((int(d.data), nrows, int(d.shape[1]), nbytes))
            tot += int(d.shape[1])
        if tot <= 0 or tot > 4096:
            return None
        return b, descs, tot

    fused = 0
    used_nodes: set[int] = set()

    for p1_node, p1_info in p_kernels.items():
        if p1_node in used_nodes:
            continue
        rm1 = _ROW_LDS_ATOMIC_REGISTRY.get(p1_info.func)
        if rm1 is None:
            continue
        v1 = _validate_targets(p1_info, rm1)
        if v1 is None:
            continue
        b1, descs1, tot1 = v1
        nrows = int(b1.shape[0])

        # Check preceding MEMSET(0) nodes matching target buffers 1-to-1
        m_cands = _collect_preceding_zero_memsets(p1_node, max_memsets=len(descs1))
        matched_memsets: list[int] = []
        if len(m_cands) == len(descs1):
            target_spans = {(d[0], d[3]) for d in descs1}
            memset_spans = {(m[1], m[2]) for m in m_cands}
            if target_spans == memset_spans and not any(m[0] in used_nodes for m in m_cands):
                matched_memsets = [m[0] for m in m_cands]

        # Attempt Step 2b: 2-producer fusion (P1 -> P2) only when explicitly enabled
        # (fusing two heavy kernels increases VGPR pressure / reduces occupancy).
        p2_info = _next_kernel_node(p1_node) if os.environ.get("WARP_HIP_ROW_LDS_FUSE_2P", "0") == "1" else None
        if (
            p2_info is not None
            and p2_info.node not in used_nodes
            and not rm1["has_non_target_writes"]
            and p2_info.func in _ROW_LDS_ATOMIC_REGISTRY
        ):
            rm2 = _ROW_LDS_ATOMIC_REGISTRY[p2_info.func]
            v2 = _validate_targets(p2_info, rm2)
            if v2 is not None and len(v2[1]) == len(descs1):
                b2, descs2, _ = v2
                if int(b2.shape[0]) == nrows:
                    # Map each P2 target to matching P1 target index
                    p1_by_span = {(d[0], d[1], d[2]): idx for idx, d in enumerate(descs1)}
                    p2_to_p1: list[int] = []
                    for d2 in descs2:
                        mk = p1_by_span.get((d2[0], d2[1], d2[2]))
                        if mk is None:
                            p2_to_p1 = []
                            break
                        p2_to_p1.append(mk)
                    if len(p2_to_p1) == len(descs1) and len(set(p2_to_p1)) == len(descs1):
                        store_only = bool(matched_memsets)
                        fn_ptr = _get_or_compile_fused_2lds(
                            device, runtime, rm1["tag"], rm2["tag"], tuple(p2_to_p1), store_only
                        )
                        if fn_ptr:
                            # Pack [dim1, dim2, p1_args..., p2_args...]
                            a1_sizes = rm1["arg_sizes"]
                            a2_sizes = rm2["arg_sizes"]
                            n_total = 2 + len(a1_sizes) + len(a2_sizes)
                            bounds_cls = _launch_bounds_classes[2]
                            bsz = ctypes.sizeof(bounds_cls)
                            off = (n_total * ctypes.sizeof(ctypes.c_void_p) + 15) & ~15
                            offsets = []
                            for sz in (bsz, bsz, *a1_sizes, *a2_sizes):
                                offsets.append(off)
                                off = (off + int(sz) + 15) & ~15
                            host_buf = core.wp_hip_graph_alloc_host_params(
                                ctypes.c_void_p(parent_graph), ctypes.c_size_t(off)
                            )
                            if host_buf:
                                host_addr = int(host_buf)
                                new_ptrs = ctypes.cast(ctypes.c_void_p(host_addr), ctypes.POINTER(ctypes.c_void_p))
                                p1_ptrs = ctypes.cast(
                                    ctypes.c_void_p(p1_info.kernel_params), ctypes.POINTER(ctypes.c_void_p)
                                )
                                p2_ptrs = ctypes.cast(
                                    ctypes.c_void_p(p2_info.kernel_params), ctypes.POINTER(ctypes.c_void_p)
                                )
                                # Copy dim1 and dim2
                                ctypes.memmove(ctypes.c_void_p(host_addr + offsets[0]), ctypes.c_void_p(p1_ptrs[0]), bsz)
                                new_ptrs[0] = ctypes.c_void_p(host_addr + offsets[0])
                                ctypes.memmove(ctypes.c_void_p(host_addr + offsets[1]), ctypes.c_void_p(p2_ptrs[0]), bsz)
                                new_ptrs[1] = ctypes.c_void_p(host_addr + offsets[1])
                                idx_out = 2
                                for i, sz in enumerate(a1_sizes, start=1):
                                    dst_a = host_addr + offsets[idx_out]
                                    ctypes.memmove(ctypes.c_void_p(dst_a), ctypes.c_void_p(p1_ptrs[i]), int(sz))
                                    new_ptrs[idx_out] = ctypes.c_void_p(dst_a)
                                    idx_out += 1
                                for j, sz in enumerate(a2_sizes, start=1):
                                    dst_a = host_addr + offsets[idx_out]
                                    ctypes.memmove(ctypes.c_void_p(dst_a), ctypes.c_void_p(p2_ptrs[j]), int(sz))
                                    new_ptrs[idx_out] = ctypes.c_void_p(dst_a)
                                    idx_out += 1

                                rows_per_blk = 2 if (int(b1.shape[1]) <= 128 and int(b2.shape[1]) <= 128 and tot1 <= 2048) else 1
                                new_grid = ((nrows + rows_per_blk - 1) // rows_per_blk, 1, 1)
                                if _set_kernel_node_info(
                                    core, p1_node, fn_ptr, new_grid, (256, 1, 1), 0, host_addr, ok_ret
                                ):
                                    core.wp_hip_graph_bypass_and_destroy_node(
                                        ctypes.c_void_p(parent_graph), ctypes.c_void_p(p2_info.node)
                                    )
                                    for mn in matched_memsets:
                                        core.wp_hip_graph_bypass_and_destroy_node(
                                            ctypes.c_void_p(parent_graph), ctypes.c_void_p(mn)
                                        )
                                        used_nodes.add(mn)
                                    used_nodes.add(p1_node)
                                    used_nodes.add(p2_info.node)
                                    fused += 1
                                    continue

        # Fallback Step 2a: 1-producer store-only (bypass zero memsets, set dim.coord_mult = 0 on _nogs)
        if matched_memsets:
            tag_funcs = _ROW_LDS_TAG_FUNCS.get(rm1["tag"], ())
            # Only set dim.coord_mult = 0 when p1_info.func is the _nogs sibling (not forward_kernel)
            if len(tag_funcs) >= 2 and p1_info.func == tag_funcs[1]:
                a1_sizes = rm1["arg_sizes"]
                n_orig = 1 + len(a1_sizes)
                bounds_cls = _launch_bounds_classes[2]
                bsz = ctypes.sizeof(bounds_cls)
                off = (n_orig * ctypes.sizeof(ctypes.c_void_p) + 15) & ~15
                offsets = [off]
                off = (off + bsz + 15) & ~15
                for sz in a1_sizes:
                    offsets.append(off)
                    off = (off + int(sz) + 15) & ~15
                host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(off))
                if host_buf:
                    host_addr = int(host_buf)
                    orig_ptrs = ctypes.cast(ctypes.c_void_p(p1_info.kernel_params), ctypes.POINTER(ctypes.c_void_p))
                    new_ptrs = ctypes.cast(ctypes.c_void_p(host_addr), ctypes.POINTER(ctypes.c_void_p))
                    new_b = bounds_cls((nrows, int(b1.shape[1])))
                    new_b.coord_mult = 0
                    ctypes.memmove(ctypes.c_void_p(host_addr + offsets[0]), ctypes.byref(new_b), bsz)
                    new_ptrs[0] = ctypes.c_void_p(host_addr + offsets[0])
                    for i, sz in enumerate(a1_sizes, start=1):
                        dst_a = host_addr + offsets[i]
                        ctypes.memmove(ctypes.c_void_p(dst_a), ctypes.c_void_p(orig_ptrs[i]), int(sz))
                        new_ptrs[i] = ctypes.c_void_p(dst_a)
                    if _set_kernel_node_info(
                        core,
                        p1_node,
                        p1_info.func,
                        p1_info.grid,
                        p1_info.block,
                        p1_info.shared_bytes,
                        host_addr,
                        ok_ret,
                    ):
                        for mn in matched_memsets:
                            core.wp_hip_graph_bypass_and_destroy_node(
                                ctypes.c_void_p(parent_graph), ctypes.c_void_p(mn)
                            )
                            used_nodes.add(mn)
                        used_nodes.add(p1_node)
                        fused += 1

    return fused


def _append_csr_copy_spmv_tags(adj, writes_out: list[int]) -> None:
    """Persist CSR row-copy metadata and encode _RW_TAG_CSR_COPY / _RW_TAG_CSR_SPMV into writes_out."""
    cm = getattr(adj, "hip_csr_row_copy_meta", None)
    if cm:
        tag_hex = str(cm["tag"])
        try:
            import json  # noqa: PLC0415
            import warp  # noqa: PLC0415

            cache_dir = getattr(warp.config, "kernel_cache_dir", None)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
                meta_path = os.path.join(cache_dir, f"hip_csr_copy_meta_{tag_hex}.json")
                if not os.path.exists(meta_path):
                    tmp_path = f"{meta_path}.tmp.{os.getpid()}"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "tag": tag_hex,
                                "col_in": cm["col_in"],
                                "col_out": cm["col_out"],
                                "val_in": cm["val_in"],
                                "val_out": cm["val_out"],
                                "w": cm["w"],
                                "a": cm["a"],
                                "nnz": cm["nnz"],
                                "r_in": cm["r_in"],
                                "r_out": cm["r_out"],
                                "scale": cm["scale"],
                                "col_out_idx": int(cm["col_out_idx"]),
                                "val_out_idx": int(cm["val_out_idx"]),
                                "num_args": int(cm["num_args"]),
                                "arg_sizes": list(cm["arg_sizes"]),
                                "arg_decls": list(cm["arg_decls"]),
                            },
                            f,
                        )
                    os.replace(tmp_path, meta_path)
        except Exception:
            cm = None
        if cm:
            tag_int = int(tag_hex, 16)
            a_sizes = [int(x) for x in cm["arg_sizes"]]
            payload = [
                (tag_int >> 0) & 0xFFFF,
                (tag_int >> 16) & 0xFFFF,
                (tag_int >> 32) & 0xFFFF,
                (tag_int >> 48) & 0xFFFF,
                int(cm["num_args"]),
                int(cm["col_out_idx"]),
                int(cm["val_out_idx"]),
                *a_sizes,
            ]
            writes_out.extend([_RW_TAG_CSR_COPY, len(payload), *payload])

    sm = getattr(adj, "hip_csr_spmv_meta", None)
    if sm:
        payload = [
            int(sm["rownnz_idx"]),
            int(sm["rowadr_idx"]),
            int(sm["col_idx"]),
            int(sm["val_idx"]),
            int(sm["vec_idx"]),
            int(sm["out_idx"]),
            int(sm["num_args"]),
            int(sm.get("topo_is_2d", 1)),
        ]
        writes_out.extend([_RW_TAG_CSR_SPMV, len(payload), *payload])


def _get_or_compile_fused_csrcopy_spmv(
    device,
    runtime,
    tag: str,
    p_rownnz_idx: int,
    p_rowadr_idx: int,
) -> int | None:
    """Synthesize, compile, and cache a fused CSR row-copy + SpMV HIP kernel from producer .cu."""
    key = (device.ordinal, tag, p_rownnz_idx, p_rowadr_idx)
    cached = _FUSED_CSRCOPY_SPMV_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import json  # noqa: PLC0415
    import warp  # noqa: PLC0415

    cache_dir = getattr(warp.config, "kernel_cache_dir", None)
    if not cache_dir:
        return None
    meta_path = os.path.join(cache_dir, f"hip_csr_copy_meta_{tag}.json")
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            cm = json.load(f)
    except OSError:
        return None

    kernel_name = f"hip_fused_csrcopy_spmv_{tag}_{p_rownnz_idx}_{p_rowadr_idx}"
    out_dir = os.path.join(cache_dir, f"hip_fused_csrcopy_spmv_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        cu_txt = _find_cu_text_by_marker(cache_dir, f"// hip_csr_copy_tag:{tag}")
        if cu_txt is None:
            return None
        tag_pos = cu_txt.find(f"// hip_csr_copy_tag:{tag}")
        # Find the enclosing `extern "C"` function containing tag_pos
        fn_start = cu_txt.rfind('extern "C"', 0, tag_pos)
        if fn_start < 0:
            return None
        # Find matching opening/closing braces of the kernel function
        brace_open = cu_txt.find("{", fn_start)
        if brace_open < 0 or brace_open > tag_pos:
            return None
        depth = 0
        brace_close = -1
        for idx_c in range(brace_open, len(cu_txt)):
            ch = cu_txt[idx_c]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    brace_close = idx_c
                    break
        if brace_close < 0:
            return None

        # Extract common header + device helpers (before first extern "C")
        sp = _split_cu_header_and_helpers(cu_txt)
        if sp is None:
            return None
        common_hdr, helpers = sp

        # Build fused kernel signature with 2 extra array_t<float32> args
        sig_args = [
            "    wp::launch_bounds_t<2> dim",
            *[f"    {d}" for d in cm["arg_decls"]],
            "    wp::array_t<wp::float32> _fused_vec_in",
            "    wp::array_t<wp::float32> _fused_out",
        ]
        kbody = cu_txt[brace_open + 1 : brace_close]

        b_mark = "// hip_csr_copy_begin\n"
        e_mark = "// hip_csr_copy_end"
        bp = kbody.find(b_mark)
        ep = kbody.find(e_mark, bp if bp >= 0 else 0)
        if bp < 0 or ep < 0:
            return None

        col_in = cm["col_in"]
        col_out = cm["col_out"]
        val_in = cm["val_in"]
        val_out = cm["val_out"]
        w = cm["w"]
        a = cm["a"]
        nnz = cm["nnz"]
        r_in = cm["r_in"]
        r_out = cm["r_out"]
        scale = cm["scale"]

        fused_loop = (
            f"if (static_cast<unsigned int>(__activemask()) == 0xffffffffu"
            f" && {col_in}.strides[0] == 4"
            f" && {col_out}.strides[1] == 4"
            f" && {val_in}.strides[1] == 4"
            f" && {val_out}.strides[1] == 4"
            f" && _fused_vec_in.strides[1] == 4"
            f" && _fused_out.strides[1] == 4) {{\n"
            f"    __shared__ int _csr_end_lds[256];\n"
            f"    __shared__ float _csr_vel_lds[256];\n"
            f"    const int _wl = __lane_id();\n"
            f"    const int _wbase = static_cast<int>(threadIdx.x & ~31u);\n"
            f"    int* __restrict__ _w_ends = _csr_end_lds + _wbase;\n"
            f"    float* __restrict__ _w_vels = _csr_vel_lds + _wbase;\n"
            f"    const wp::int32* __restrict__ _ci_base = {col_in}.data;\n"
            f"    const size_t _co_s0 = static_cast<size_t>({col_out}.strides[0]) >> 2;\n"
            f"    const size_t _vi_s0 = static_cast<size_t>({val_in}.strides[0]) >> 2;\n"
            f"    const size_t _vo_s0 = static_cast<size_t>({val_out}.strides[0]) >> 2;\n"
            f"    const size_t _ve_s0 = static_cast<size_t>(_fused_vec_in.strides[0]) >> 2;\n"
            f"    const size_t _fo_s0 = static_cast<size_t>(_fused_out.strides[0]) >> 2;\n"
            f"    const int _prev_w = __shfl_up({w}, 1, 32);\n"
            f"    const wp::float32 _prev_sc = __shfl_up({scale}, 1, 32);\n"
            f"    const int _prev_in = __shfl_up({r_in} + {nnz}, 1, 32);\n"
            f"    const int _prev_out = __shfl_up({r_out} + {nnz}, 1, 32);\n"
            f"    const bool _is_start = (_wl == 0) || ({w} != _prev_w) || ({scale} != _prev_sc) || ({r_in} != _prev_in) || ({r_out} != _prev_out) || ({nnz} < 0);\n"
            f"    unsigned int _starts = static_cast<unsigned int>(__ballot(_is_start));\n"
            f"    _w_vels[_wl] = 0.0f;\n"
            f"    while (_starts != 0u) {{\n"
            f"        const int _ws = __ffs(_starts) - 1;\n"
            f"        _starts &= _starts - 1u;\n"
            f"        const int _we = ((_starts != 0u) ? (__ffs(_starts) - 1) : 32) - 1;\n"
            f"        const int _wri = __shfl({r_in}, _ws);\n"
            f"        const int _wtot = __shfl({r_in} + {nnz}, _we) - _wri;\n"
            f"        if (_wtot > 0) {{\n"
            f"            const int _ww = __shfl({w}, _ws);\n"
            f"            const int _wro = __shfl({r_out}, _ws);\n"
            f"            const wp::float32 _wsc = __shfl({scale}, _ws);\n"
            f"            _w_ends[_wl] = (_wl >= _ws && _wl <= _we) ? ({r_in} + {nnz} - _wri) : 0x7fffffff;\n"
            f"            __builtin_amdgcn_wave_barrier();\n"
            f"            const wp::int32* __restrict__ _ci_row = _ci_base + _wri;\n"
            f"            wp::int32* __restrict__ _co_row = {col_out}.data + static_cast<size_t>(_ww) * _co_s0 + _wro;\n"
            f"            const wp::float32* __restrict__ _vi_row = {val_in}.data + static_cast<size_t>(_ww) * _vi_s0 + _wri;\n"
            f"            wp::float32* __restrict__ _vo_row = {val_out}.data + static_cast<size_t>(_ww) * _vo_s0 + _wro;\n"
            f"            const wp::float32* __restrict__ _ve_row = _fused_vec_in.data + static_cast<size_t>(_ww) * _ve_s0;\n"
            f"            for (int _wk = _wl; _wk < _wtot; _wk += 32) {{\n"
            f"                const wp::int32 _c = _ci_row[_wk];\n"
            f"                const wp::float32 _v = _vi_row[_wk] * _wsc;\n"
            f"                _co_row[_wk] = _c;\n"
            f"                _vo_row[_wk] = _v;\n"
            f"                const wp::float32 _p = _v * _ve_row[_c];\n"
            f"                int _lo = _ws;\n"
            f"                int _hi = _we;\n"
            f"                #pragma unroll\n"
            f"                for (int _bs = 0; _bs < 5; ++_bs) {{\n"
            f"                    const int _mid = (_lo + _hi) >> 1;\n"
            f"                    if (_w_ends[_mid] <= _wk) _lo = _mid + 1;\n"
            f"                    else _hi = _mid;\n"
            f"                }}\n"
            f"                __builtin_amdgcn_ds_faddf((float __attribute__((address_space(3)))*)(_w_vels + _lo), _p, 0, 0, false);\n"
            f"            }}\n"
            f"            __builtin_amdgcn_wave_barrier();\n"
            f"        }}\n"
            f"    }}\n"
            f"    _fused_out.data[static_cast<size_t>({w}) * _fo_s0 + static_cast<size_t>({a})] = _w_vels[_wl];\n"
            f"    _fused_vel_done = true;\n"
            f"}} else {{\n"
            f"    wp::float32 _my_vel = 0.0f;\n"
            f"    for (int _wk = 0; _wk < {nnz}; ++_wk) {{\n"
            f"        const wp::int32 _c = *wp::address({col_in}, {r_in} + _wk);\n"
            f"        const wp::float32 _v = (*wp::address({val_in}, {w}, {r_in} + _wk)) * ({scale});\n"
            f"        wp::array_store({col_out}, {w}, {r_out} + _wk, _c);\n"
            f"        wp::array_store({val_out}, {w}, {r_out} + _wk, _v);\n"
            f"        _my_vel += _v * (*wp::address(_fused_vec_in, {w}, _c));\n"
            f"    }}\n"
            f"    wp::array_store(_fused_out, {w}, {a}, _my_vel);\n"
            f"    _fused_vel_done = true;\n"
            f"}}"
        )

        kbody = kbody[:bp] + fused_loop + kbody[ep + len(e_mark) :]

        # Insert `_fused_vel_done = false;` right after bounds check, and fallback epilogue at end
        rn_param = cm["arg_decls"][p_rownnz_idx].rsplit(" ", 1)[1].strip()
        ra_param = cm["arg_decls"][p_rowadr_idx].rsplit(" ", 1)[1].strip()
        ret_guard = "if (_idx_u32 >= static_cast<unsigned int>(dim.size)) return;"
        rg_pos = kbody.find(ret_guard)
        if rg_pos < 0:
            return None
        rg_end = rg_pos + len(ret_guard)
        kbody_after = kbody[rg_end:]
        import re  # noqa: PLC0415

        kbody_after = re.sub(r"\breturn\s*;", "goto _fused_epilogue;", kbody_after)
        epilogue = (
            f"\n_fused_epilogue:;\n"
            f"    if (!_fused_vel_done) {{\n"
            f"        const wp::int32 _fn = *wp::address({rn_param}, {w}, {a});\n"
            f"        const wp::int32 _fr = *wp::address({ra_param}, {w}, {a});\n"
            f"        wp::float32 _fv = 0.0f;\n"
            f"        for (int _fi = 0; _fi < _fn; ++_fi) {{\n"
            f"            const wp::int32 _fc = *wp::address({col_out}, {w}, _fr + _fi);\n"
            f"            _fv += (*wp::address({val_out}, {w}, _fr + _fi)) * (*wp::address(_fused_vec_in, {w}, _fc));\n"
            f"        }}\n"
            f"        wp::array_store(_fused_out, {w}, {a}, _fv);\n"
            f"    }}\n"
        )
        kbody = kbody[:rg_end] + "\n    bool _fused_vel_done = false;\n" + kbody_after + epilogue

        src = (
            common_hdr
            + "\n"
            + helpers
            + "\n\n"
            + f'extern "C" __launch_bounds__(256) __global__ void {kernel_name}(\n'
            + ",\n".join(sig_args)
            + "\n)\n{"
            + kbody
            + "}\n"
        )
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_CSRCOPY_SPMV_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass17_csr_copy_spmv_fusion(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 17: Fuse 2D CSR row-copy producer with downstream pure 2D CSR SpMV consumer."""
    if not parent_graph or os.environ.get("WARP_HIP_CSRCOPY_SPMV_FUSION", "1") == "0":
        return 0
    if not _CSR_COPY_REGISTRY or not _CSR_SPMV_REGISTRY:
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    p_fwd, p_rev = _build_adj(p_edges)
    _TRANSPARENT = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD, _NODE_TYPE_MEM_ALLOC, _NODE_TYPE_MEM_FREE)

    fused = 0
    used_nodes: set[int] = set()

    for p_node, p_info in p_kernels.items():
        if p_node in used_nodes or p_info.func not in _CSR_COPY_REGISTRY:
            continue
        cm = _CSR_COPY_REGISTRY[p_info.func]
        p_bounds = _read_launch_bounds(p_info.kernel_params, 2)
        if p_bounds is None or int(p_bounds.coord_mult) != 1 or int(p_bounds.shape[0]) <= 0 or int(p_bounds.shape[1]) <= 0:
            continue
        p_col = _read_array_desc(p_info.kernel_params, cm["col_out_idx"])
        p_val = _read_array_desc(p_info.kernel_params, cm["val_out_idx"])
        if p_col is None or p_val is None:
            continue
        p_col_sig = _array_sig(p_col, 2)
        p_val_sig = _array_sig(p_val, 2)

        # Walk forward along linear chain from p_node (up to 32 hops) to find matching CSR SpMV consumer
        intervening: list[int] = []
        c_info: _KernelNodeInfo | None = None
        cur = p_node
        visited: set[int] = {cur}
        for _ in range(32):
            succs = p_fwd.get(cur, ())
            if len(succs) != 1:
                break
            nxt = succs[0]
            if nxt in visited or len(p_rev.get(nxt, ())) != 1:
                break
            visited.add(nxt)
            ki = p_kernels.get(nxt)
            if ki is not None and ki.func in _CSR_SPMV_REGISTRY and nxt not in used_nodes:
                sm = _CSR_SPMV_REGISTRY[ki.func]
                if sm.get("topo_is_2d", True):
                    c_col = _read_array_desc(ki.kernel_params, sm["col_idx"])
                    c_val = _read_array_desc(ki.kernel_params, sm["val_idx"])
                    if c_col is not None and c_val is not None and _array_sig(c_col, 2) == p_col_sig and _array_sig(c_val, 2) == p_val_sig:
                        c_info = ki
                        break
            intervening.append(nxt)
            cur = nxt

        if c_info is None:
            continue
        sm = _CSR_SPMV_REGISTRY[c_info.func]
        c_bounds = _read_launch_bounds(c_info.kernel_params, 2)
        if c_bounds is None or int(c_bounds.coord_mult) != 1:
            continue
        if int(c_bounds.shape[0]) != int(p_bounds.shape[0]) or int(c_bounds.shape[1]) != int(p_bounds.shape[1]):
            continue

        c_rn = _read_array_desc(c_info.kernel_params, sm["rownnz_idx"])
        c_ra = _read_array_desc(c_info.kernel_params, sm["rowadr_idx"])
        c_vec = _read_array_desc(c_info.kernel_params, sm["vec_idx"])
        c_out = _read_array_desc(c_info.kernel_params, sm["out_idx"])
        if any(d is None for d in (c_rn, c_ra, c_vec, c_out)):
            continue
        assert c_rn and c_ra and c_vec and c_out

        # Match c_rn and c_ra against P's array arguments
        c_rn_sig = _array_sig(c_rn, 2)
        c_ra_sig = _array_sig(c_ra, 2)
        p_rn_idx = p_ra_idx = -1
        for i, sz in enumerate(cm["arg_sizes"]):
            if sz != ctypes.sizeof(array_t):
                continue
            d = _read_array_desc(p_info.kernel_params, i)
            if d is None:
                continue
            sig = _array_sig(d, 2)
            if sig == c_rn_sig and p_rn_idx < 0:
                p_rn_idx = i
            elif sig == c_ra_sig and p_ra_idx < 0:
                p_ra_idx = i
        if p_rn_idx < 0 or p_ra_idx < 0:
            continue

        # Compute protected memory spans: vec, col, val, rn, ra must not be written between P and C;
        # out must not be read or written between P and C.
        sp_vec = _array_span_proven(device.ordinal, c_info.kernel_params, sm["vec_idx"])
        sp_out = _array_span_proven(device.ordinal, c_info.kernel_params, sm["out_idx"])
        sp_col = _array_span_proven(device.ordinal, c_info.kernel_params, sm["col_idx"])
        sp_val = _array_span_proven(device.ordinal, c_info.kernel_params, sm["val_idx"])
        sp_rn = _array_span_proven(device.ordinal, c_info.kernel_params, sm["rownnz_idx"])
        sp_ra = _array_span_proven(device.ordinal, c_info.kernel_params, sm["rowadr_idx"])
        if any(sp is None for sp in (sp_vec, sp_out, sp_col, sp_val, sp_rn, sp_ra)):
            continue
        assert sp_vec and sp_out and sp_col and sp_val and sp_rn and sp_ra
        no_write_spans = (sp_vec, sp_out, sp_col, sp_val, sp_rn, sp_ra)

        safe = True
        for mid in intervening:
            nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(mid)))
            if nt in _TRANSPARENT:
                continue
            if nt == _NODE_TYPE_MEMSET:
                mi = _get_hip_memset_node_info(mid)
                if mi is None:
                    safe = False
                    break
                if any(sp[1] > 0 and _ranges_overlap(mi[0], mi[1], sp[0], sp[1]) for sp in no_write_spans):
                    safe = False
                    break
                continue
            mki = p_kernels.get(mid)
            if mki is None:
                safe = False
                break
            mrw = _RW_REGISTRY.get(mki.func)
            if mrw is None:
                safe = False
                break
            # Check no writes to protected spans
            for widx in mrw[1]:
                wsp = _array_span_proven(device.ordinal, mki.kernel_params, widx)
                if wsp is None:
                    safe = False
                    break
                if wsp[1] > 0 and any(sp[1] > 0 and _ranges_overlap(wsp[0], wsp[1], sp[0], sp[1]) for sp in no_write_spans):
                    safe = False
                    break
            if not safe:
                break
            # Check no reads of out
            for ridx in mrw[0]:
                rsp = _array_span_proven(device.ordinal, mki.kernel_params, ridx)
                if rsp is None:
                    safe = False
                    break
                if rsp[1] > 0 and sp_out[1] > 0 and _ranges_overlap(rsp[0], rsp[1], sp_out[0], sp_out[1]):
                    safe = False
                    break
            if not safe:
                break

        if not safe:
            continue

        fn_ptr = _get_or_compile_fused_csrcopy_spmv(device, runtime, cm["tag"], p_rn_idx, p_ra_idx)
        if not fn_ptr:
            continue

        # Pack [dim, p_args..., vec_in, out]
        a_sizes = cm["arg_sizes"]
        bounds_cls = _launch_bounds_classes[2]
        bsz = ctypes.sizeof(bounds_cls)
        asz = ctypes.sizeof(array_t)
        all_sizes = (bsz, *a_sizes, asz, asz)
        n_total = len(all_sizes)
        off = (n_total * ctypes.sizeof(ctypes.c_void_p) + 15) & ~15
        offsets = []
        for sz in all_sizes:
            offsets.append(off)
            off = (off + int(sz) + 15) & ~15
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(off))
        if not host_buf:
            continue
        host_addr = int(host_buf)
        new_ptrs = ctypes.cast(ctypes.c_void_p(host_addr), ctypes.POINTER(ctypes.c_void_p))
        p_ptrs = ctypes.cast(ctypes.c_void_p(p_info.kernel_params), ctypes.POINTER(ctypes.c_void_p))
        c_ptrs = ctypes.cast(ctypes.c_void_p(c_info.kernel_params), ctypes.POINTER(ctypes.c_void_p))
        for i in range(1 + len(a_sizes)):
            dst_a = host_addr + offsets[i]
            ctypes.memmove(ctypes.c_void_p(dst_a), ctypes.c_void_p(p_ptrs[i]), int(all_sizes[i]))
            new_ptrs[i] = ctypes.c_void_p(dst_a)
        # Append vec_in and out from C
        dst_vec = host_addr + offsets[1 + len(a_sizes)]
        ctypes.memmove(ctypes.c_void_p(dst_vec), ctypes.c_void_p(c_ptrs[1 + sm["vec_idx"]]), asz)
        new_ptrs[1 + len(a_sizes)] = ctypes.c_void_p(dst_vec)
        dst_out = host_addr + offsets[2 + len(a_sizes)]
        ctypes.memmove(ctypes.c_void_p(dst_out), ctypes.c_void_p(c_ptrs[1 + sm["out_idx"]]), asz)
        new_ptrs[2 + len(a_sizes)] = ctypes.c_void_p(dst_out)

        if _set_kernel_node_info(
            core, p_node, fn_ptr, p_info.grid, p_info.block, 0, host_addr, ok_ret
        ):
            core.wp_hip_graph_bypass_and_destroy_node(
                ctypes.c_void_p(parent_graph), ctypes.c_void_p(c_info.node)
            )
            used_nodes.add(p_node)
            used_nodes.add(c_info.node)
            fused += 1

    return fused


def _append_contact_jac_update_tags(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match 1D tiled dense contact Jacobian and 2D contact update kernels for Pass 18."""
    from warp._src.types import array, float32, int32, matches_array_class  # noqa: PLC0415

    # 1. Dense contact Jacobian: 1D tiled kernel, 20 args, outputs efc_J (3D f32) at 18 and efc_Jqvel (2D f32) at 19
    if (
        adj.kernel_dim == 1
        and len(adj.args) == 20
        and "tile_load" in forward_body
        and "tile_reduce" in forward_body
        and "tile_store" in forward_body
        and matches_array_class(adj.args[18].type, array)
        and adj.args[18].type.ndim == 3
        and adj.args[18].type.dtype == float32
        and matches_array_class(adj.args[19].type, array)
        and adj.args[19].type.ndim == 2
        and adj.args[19].type.dtype == float32
        and adj.args[12].type == int32
        and matches_array_class(adj.args[0].type, array)
        and adj.args[0].type.ndim == 1
        and adj.args[0].type.dtype == int32
        and matches_array_class(adj.args[2].type, array)
        and adj.args[2].type.ndim == 2
        and adj.args[2].type.dtype == int32
        and matches_array_class(adj.args[7].type, array)
        and adj.args[7].type.ndim == 2
        and adj.args[7].type.dtype == float32
        and matches_array_class(adj.args[17].type, array)
        and adj.args[17].type.ndim == 2
        and adj.args[17].type.dtype == float32
    ):
        # Extract closure values (TILE_SIZE, IS_ELLIPTIC, nmaxcondim) structurally from AST/closure
        closure_vals: dict[str, Any] = {}
        fun = getattr(adj, "func", None)
        if fun is not None and getattr(fun, "__closure__", None) and getattr(fun, "__code__", None):
            for cname, cell in zip(fun.__code__.co_freevars, fun.__closure__):
                try:
                    closure_vals[cname] = cell.cell_contents
                except ValueError:
                    pass
        if (
            isinstance(closure_vals.get("TILE_SIZE"), int)
            and isinstance(closure_vals.get("IS_ELLIPTIC"), bool)
            and isinstance(closure_vals.get("nmaxcondim"), int)
            and 1 <= closure_vals["TILE_SIZE"] <= 32
        ):
            writes_out.extend(
                [
                    _RW_TAG_CONTACT_JAC_DENSE,
                    4,
                    int(closure_vals["TILE_SIZE"]),
                    1 if closure_vals["IS_ELLIPTIC"] else 0,
                    int(closure_vals["nmaxcondim"]),
                    20,
                ]
            )
            return

    # 2. Contact update: 2D kernel, 30 args, scalars at 1, 11, 21; 8 outputs at 22..29
    if (
        adj.kernel_dim == 2
        and len(adj.args) == 30
        and adj.args[1].type == int32
        and adj.args[11].type == int32
        and adj.args[21].type == int32
        and matches_array_class(adj.args[10].type, array)
        and adj.args[10].type.ndim == 2
        and adj.args[10].type.dtype == float32
        and matches_array_class(adj.args[22].type, array)
        and adj.args[22].type.ndim == 2
        and adj.args[22].type.dtype == int32
        and matches_array_class(adj.args[23].type, array)
        and adj.args[23].type.ndim == 2
        and adj.args[23].type.dtype == int32
        and all(
            matches_array_class(adj.args[k].type, array)
            and adj.args[k].type.ndim == 2
            and adj.args[k].type.dtype == float32
            for k in range(24, 30)
        )
    ):
        closure_vals = {}
        fun = getattr(adj, "func", None)
        if fun is not None and getattr(fun, "__closure__", None) and getattr(fun, "__code__", None):
            for cname, cell in zip(fun.__code__.co_freevars, fun.__closure__):
                try:
                    closure_vals[cname] = cell.cell_contents
                except ValueError:
                    pass
        if (
            isinstance(closure_vals.get("IS_ELLIPTIC"), bool)
            and closure_vals.get("flg_adhesion") is False
            and closure_vals.get("is_discrete") is False
        ):
            globs = getattr(fun, "__globals__", {})
            ct_cls = globs.get("ConstraintType")
            db_cls = globs.get("DisableBit")
            if ct_cls is not None and db_cls is not None:
                try:
                    ct_f = int(ct_cls.CONTACT_FRICTIONLESS)
                    ct_p = int(ct_cls.CONTACT_PYRAMIDAL)
                    ct_e = int(ct_cls.CONTACT_ELLIPTIC)
                    rs_b = int(db_cls.REFSAFE)
                    writes_out.extend(
                        [
                            _RW_TAG_CONTACT_UPDATE,
                            6,
                            1 if closure_vals["IS_ELLIPTIC"] else 0,
                            ct_f,
                            ct_p,
                            ct_e,
                            rs_b,
                            30,
                        ]
                    )
                except Exception:
                    pass


class _ContactJacUpdateArgs(ctypes.Structure):
    _fields_ = [
        ("body_rootid", ctypes.c_uint64),
        ("geom_bodyid", ctypes.c_uint64),
        ("body_isdofancestor", ctypes.c_uint64),
        ("ne_in", ctypes.c_uint64),
        ("nf_in", ctypes.c_uint64),
        ("nl_in", ctypes.c_uint64),
        ("nefc_in", ctypes.c_uint64),
        ("qvel_in", ctypes.c_uint64),
        ("subtree_com_in", ctypes.c_uint64),
        ("cdof_in", ctypes.c_uint64),
        ("contact_efc_address_in", ctypes.c_uint64),
        ("condim_in", ctypes.c_uint64),
        ("geom_in", ctypes.c_uint64),
        ("pos_in", ctypes.c_uint64),
        ("frame_in", ctypes.c_uint64),
        ("friction_in", ctypes.c_uint64),
        ("efc_J_out", ctypes.c_uint64),
        ("efc_Jqvel_out", ctypes.c_uint64),
        # Contact update inputs & outputs
        ("opt_timestep", ctypes.c_uint64),
        ("opt_impratio_invsqrt", ctypes.c_uint64),
        ("body_invweight0", ctypes.c_uint64),
        ("dist_in", ctypes.c_uint64),
        ("includemargin_in", ctypes.c_uint64),
        ("solref_in", ctypes.c_uint64),
        ("solreffriction_in", ctypes.c_uint64),
        ("solimp_in", ctypes.c_uint64),
        ("efc_type_out", ctypes.c_uint64),
        ("efc_id_out", ctypes.c_uint64),
        ("efc_pos_out", ctypes.c_uint64),
        ("efc_margin_out", ctypes.c_uint64),
        ("efc_D_out", ctypes.c_uint64),
        ("efc_vel_out", ctypes.c_uint64),
        ("efc_aref_out", ctypes.c_uint64),
        ("efc_frictionloss_out", ctypes.c_uint64),
        # Dimensions & strides (in 4-byte elements)
        ("nworld", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("njmax", ctypes.c_int32),
        ("opt_disableflags", ctypes.c_int32),
        ("ts_len", ctypes.c_int32),
        ("impr_len", ctypes.c_int32),
        ("invw_len", ctypes.c_int32),
        ("s0_anc", ctypes.c_int32),
        ("s0_qvel", ctypes.c_int32),
        ("s0_subcom", ctypes.c_int32),
        ("s0_cdof", ctypes.c_int32),
        ("s0_cea", ctypes.c_int32),
        ("s0_frame", ctypes.c_int32),
        ("s0_J", ctypes.c_int32),
        ("s1_J", ctypes.c_int32),
        ("s0_Jqvel", ctypes.c_int32),
        ("s0_invw", ctypes.c_int32),
        ("s0_etype", ctypes.c_int32),
        ("s0_eid", ctypes.c_int32),
        ("s0_epos", ctypes.c_int32),
        ("s0_emargin", ctypes.c_int32),
        ("s0_eD", ctypes.c_int32),
        ("s0_evel", ctypes.c_int32),
        ("s0_earef", ctypes.c_int32),
        ("s0_efloss", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


def _get_or_compile_fused_cjac_cupdate(
    device,
    runtime,
    is_elliptic: bool,
    nmaxcondim: int,
    ct_frictionless: int,
    ct_pyramidal: int,
    ct_elliptic: int,
    refsafe_bit: int,
) -> int | None:
    """Compile and cache a zero-LDS 1-wave32/world fused contact Jacobian + contact update kernel."""
    key = (device.ordinal, is_elliptic, nmaxcondim, ct_frictionless, ct_pyramidal, ct_elliptic, refsafe_bit)
    cached = _FUSED_CJAC_CUPDATE_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp  # noqa: PLC0415

    cache_dir = getattr(warp.config, "kernel_cache_dir", None)
    if not cache_dir:
        return None
    kernel_name = f"hip_fused_cjac_cupdate_{int(is_elliptic)}_{nmaxcondim}"
    src = f"""
#include <hip/hip_runtime.h>
#include <stdint.h>

struct ContactJacUpdateArgs {{
    uint64_t body_rootid;
    uint64_t geom_bodyid;
    uint64_t body_isdofancestor;
    uint64_t ne_in;
    uint64_t nf_in;
    uint64_t nl_in;
    uint64_t nefc_in;
    uint64_t qvel_in;
    uint64_t subtree_com_in;
    uint64_t cdof_in;
    uint64_t contact_efc_address_in;
    uint64_t condim_in;
    uint64_t geom_in;
    uint64_t pos_in;
    uint64_t frame_in;
    uint64_t friction_in;
    uint64_t efc_J_out;
    uint64_t efc_Jqvel_out;
    uint64_t opt_timestep;
    uint64_t opt_impratio_invsqrt;
    uint64_t body_invweight0;
    uint64_t dist_in;
    uint64_t includemargin_in;
    uint64_t solref_in;
    uint64_t solreffriction_in;
    uint64_t solimp_in;
    uint64_t efc_type_out;
    uint64_t efc_id_out;
    uint64_t efc_pos_out;
    uint64_t efc_margin_out;
    uint64_t efc_D_out;
    uint64_t efc_vel_out;
    uint64_t efc_aref_out;
    uint64_t efc_frictionloss_out;
    int32_t nworld;
    int32_t nv;
    int32_t njmax;
    int32_t opt_disableflags;
    int32_t ts_len;
    int32_t impr_len;
    int32_t invw_len;
    int32_t s0_anc;
    int32_t s0_qvel;
    int32_t s0_subcom;
    int32_t s0_cdof;
    int32_t s0_cea;
    int32_t s0_frame;
    int32_t s0_J;
    int32_t s1_J;
    int32_t s0_Jqvel;
    int32_t s0_invw;
    int32_t s0_etype;
    int32_t s0_eid;
    int32_t s0_epos;
    int32_t s0_emargin;
    int32_t s0_eD;
    int32_t s0_evel;
    int32_t s0_earef;
    int32_t s0_efloss;
    int32_t pad0;
}};

static inline __device__ void _kbimp(
    int32_t disableflags, float timestep, float sr0, float sr1,
    float dmin, float dmax, float width_raw, float mid, float power,
    float pos_imp, float& out_k, float& out_b, float& out_imp)
{{
    constexpr float MJ_MINVAL = 1.0e-15f;
    constexpr float MJ_MINIMP = 0.0001f;
    constexpr float MJ_MAXIMP = 0.9999f;
    float timeconst = sr0;
    float dampratio = sr1;
    if (!(disableflags & {refsafe_bit})) {{
        timeconst = fmaxf(timeconst, 2.0f * timestep);
    }}
    dmin = fminf(fmaxf(dmin, MJ_MINIMP), MJ_MAXIMP);
    dmax = fminf(fmaxf(dmax, MJ_MINIMP), MJ_MAXIMP);
    float width = fmaxf(MJ_MINVAL, width_raw);
    mid = fminf(fmaxf(mid, MJ_MINIMP), MJ_MAXIMP);
    power = fmaxf(1.0f, power);
    float dmax_sq = dmax * dmax;
    out_k = (sr0 <= 0.0f) ? (-sr0 / fmaxf(MJ_MINVAL, dmax_sq))
                          : (1.0f / fmaxf(MJ_MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio));
    out_b = (sr1 <= 0.0f) ? (-sr1 / fmaxf(MJ_MINVAL, dmax))
                          : (2.0f / fmaxf(MJ_MINVAL, dmax * timeconst));
    float imp_x = fabsf(pos_imp) / width;
    float imp;
    if (dmin == dmax || width_raw <= MJ_MINVAL) {{
        imp = 0.5f * (dmin + dmax);
    }} else if (imp_x <= 0.0f) {{
        imp = dmin;
    }} else if (imp_x >= 1.0f) {{
        imp = dmax;
    }} else if (power == 1.0f) {{
        imp = dmin + imp_x * (dmax - dmin);
    }} else if (imp_x <= mid) {{
        float imp_y = (1.0f / powf(mid, power - 1.0f)) * powf(imp_x, power);
        imp = fminf(fmaxf(dmin + imp_y * (dmax - dmin), dmin), dmax);
    }} else {{
        float imp_y = 1.0f - (1.0f / powf(1.0f - mid, power - 1.0f)) * powf(1.0f - imp_x, power);
        imp = fminf(fmaxf(dmin + imp_y * (dmax - dmin), dmin), dmax);
    }}
    out_imp = imp;
}}

extern "C" __launch_bounds__(128) __global__ void {kernel_name}(ContactJacUpdateArgs a)
{{
    const int w = static_cast<int>(blockIdx.x * 4u + (threadIdx.x >> 5));
    if (w >= a.nworld) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);

    const int* __restrict__ ne_in = reinterpret_cast<const int*>(a.ne_in);
    const int* __restrict__ nf_in = reinterpret_cast<const int*>(a.nf_in);
    const int* __restrict__ nl_in = reinterpret_cast<const int*>(a.nl_in);
    const int* __restrict__ nefc_in = reinterpret_cast<const int*>(a.nefc_in);

    const int efcid_start = ne_in[w] + nf_in[w] + nl_in[w];
    const int nefc_w = nefc_in[w];
    const int efcid_end = (nefc_w < a.njmax) ? nefc_w : a.njmax;
    if (efcid_start >= efcid_end) return;

    const int nv = a.nv;
    const bool valid_dof = (lane < nv);

    const float* __restrict__ cdof_w = reinterpret_cast<const float*>(a.cdof_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_cdof);
    const float* __restrict__ qvel_w = reinterpret_cast<const float*>(a.qvel_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qvel);
    float c_ax = 0.0f, c_ay = 0.0f, c_az = 0.0f;
    float c_lx = 0.0f, c_ly = 0.0f, c_lz = 0.0f;
    float qvel_l = 0.0f;
    if (valid_dof) {{
        const int off6 = lane * 6;
        c_ax = cdof_w[off6 + 0]; c_ay = cdof_w[off6 + 1]; c_az = cdof_w[off6 + 2];
        c_lx = cdof_w[off6 + 3]; c_ly = cdof_w[off6 + 4]; c_lz = cdof_w[off6 + 5];
        qvel_l = qvel_w[lane];
    }}

    const int* __restrict__ body_rootid = reinterpret_cast<const int*>(a.body_rootid);
    const int* __restrict__ geom_bodyid = reinterpret_cast<const int*>(a.geom_bodyid);
    const int* __restrict__ body_anc = reinterpret_cast<const int*>(a.body_isdofancestor);
    const float* __restrict__ subcom_w = reinterpret_cast<const float*>(a.subtree_com_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_subcom);
    const int* __restrict__ cea = reinterpret_cast<const int*>(a.contact_efc_address_in);
    int* __restrict__ efc_id_w = reinterpret_cast<int*>(a.efc_id_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eid);
    const int* __restrict__ condim_in = reinterpret_cast<const int*>(a.condim_in);
    const int* __restrict__ geom_in = reinterpret_cast<const int*>(a.geom_in);
    const float* __restrict__ pos_in = reinterpret_cast<const float*>(a.pos_in);
    const float* __restrict__ frame_in = reinterpret_cast<const float*>(a.frame_in);
    const float* __restrict__ friction_in = reinterpret_cast<const float*>(a.friction_in);
    float* __restrict__ efc_J_w = reinterpret_cast<float*>(a.efc_J_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_J);
    float* __restrict__ efc_Jqvel_w = reinterpret_cast<float*>(a.efc_Jqvel_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_Jqvel);

    int prev_conid = -1;
    int condim = 0;
    int first_efcid = 0;
    float jpd_x = 0.0f, jpd_y = 0.0f, jpd_z = 0.0f;
    float jrd_x = 0.0f, jrd_y = 0.0f, jrd_z = 0.0f;
    float Ji_0p = 0.0f, Ji_0r = 0.0f, Ji_1p = 0.0f, Ji_1r = 0.0f, Ji_2p = 0.0f, Ji_2r = 0.0f;

    for (int efcid = efcid_start; efcid < efcid_end; ++efcid) {{
        const int conid = efc_id_w[efcid];
        if (conid != prev_conid) {{
            prev_conid = conid;
            condim = condim_in[conid];
            first_efcid = cea[static_cast<size_t>(conid) * static_cast<size_t>(a.s0_cea)];
            const int g0 = geom_in[conid * 2 + 0];
            const int g1 = geom_in[conid * 2 + 1];
            const int body1 = geom_bodyid[g0];
            const int body2 = geom_bodyid[g1];
            const float px = pos_in[conid * 3 + 0];
            const float py = pos_in[conid * 3 + 1];
            const float pz = pos_in[conid * 3 + 2];
            const int r1 = body_rootid[body1];
            const int r2 = body_rootid[body2];
            const float o1x = px - subcom_w[r1 * 3 + 0];
            const float o1y = py - subcom_w[r1 * 3 + 1];
            const float o1z = pz - subcom_w[r1 * 3 + 2];
            const float o2x = px - subcom_w[r2 * 3 + 0];
            const float o2y = py - subcom_w[r2 * 3 + 1];
            const float o2z = pz - subcom_w[r2 * 3 + 2];
            if (valid_dof) {{
                const int a1 = body_anc[static_cast<size_t>(body1) * static_cast<size_t>(a.s0_anc) + lane];
                const int a2 = body_anc[static_cast<size_t>(body2) * static_cast<size_t>(a.s0_anc) + lane];
                const float jp1x = a1 ? (c_lx + (c_ay * o1z - c_az * o1y)) : 0.0f;
                const float jp1y = a1 ? (c_ly + (c_az * o1x - c_ax * o1z)) : 0.0f;
                const float jp1z = a1 ? (c_lz + (c_ax * o1y - c_ay * o1x)) : 0.0f;
                const float jp2x = a2 ? (c_lx + (c_ay * o2z - c_az * o2y)) : 0.0f;
                const float jp2y = a2 ? (c_ly + (c_az * o2x - c_ax * o2z)) : 0.0f;
                const float jp2z = a2 ? (c_lz + (c_ax * o2y - c_ay * o2x)) : 0.0f;
                jpd_x = jp2x - jp1x; jpd_y = jp2y - jp1y; jpd_z = jp2z - jp1z;
                const float jr_diff = static_cast<float>((a2 != 0) - (a1 != 0));
                jrd_x = c_ax * jr_diff; jrd_y = c_ay * jr_diff; jrd_z = c_az * jr_diff;
            }}
            if constexpr ({0 if is_elliptic else 1}) {{
                const float* fr = frame_in + static_cast<size_t>(conid) * static_cast<size_t>(a.s0_frame);
                Ji_0p = jpd_x * fr[0] + jpd_y * fr[1] + jpd_z * fr[2];
                if (condim > 1) {{
                    Ji_0r = jrd_x * fr[0] + jrd_y * fr[1] + jrd_z * fr[2];
                    Ji_1p = jpd_x * fr[3] + jpd_y * fr[4] + jpd_z * fr[5];
                    Ji_1r = jrd_x * fr[3] + jrd_y * fr[4] + jrd_z * fr[5];
                    Ji_2p = jpd_x * fr[6] + jpd_y * fr[7] + jpd_z * fr[8];
                    Ji_2r = jrd_x * fr[6] + jrd_y * fr[7] + jrd_z * fr[8];
                }}
            }}
        }}

        float J_l = 0.0f;
        if (valid_dof) {{
            const int dimid = efcid - first_efcid;
            if constexpr ({1 if is_elliptic else 0}) {{
                const int fidx = ({1 if nmaxcondim <= 3 else 0} || dimid < 3) ? dimid : (dimid - 3);
                const float* fr = frame_in + static_cast<size_t>(conid) * static_cast<size_t>(a.s0_frame) + fidx * 3;
                if ({1 if nmaxcondim <= 3 else 0} || dimid < 3) {{
                    J_l = jpd_x * fr[0] + jpd_y * fr[1] + jpd_z * fr[2];
                }} else {{
                    J_l = jrd_x * fr[0] + jrd_y * fr[1] + jrd_z * fr[2];
                }}
            }} else {{
                J_l = Ji_0p;
                if ({1 if nmaxcondim > 1 else 0} && condim > 1) {{
                    const int dimid2 = dimid / 2 + 1;
                    const float frii = friction_in[conid * 5 + (dimid2 - 1)];
                    const float frii_sign = frii * (1.0f - 2.0f * static_cast<float>(dimid & 1));
                    if (dimid2 == 1) J_l += Ji_1p * frii_sign;
                    else if (dimid2 == 2) J_l += Ji_2p * frii_sign;
                    else if ({1 if nmaxcondim > 3 else 0} && dimid2 == 3) J_l += Ji_0r * frii_sign;
                    else if ({1 if nmaxcondim > 4 else 0} && dimid2 == 4) J_l += Ji_1r * frii_sign;
                    else if ({1 if nmaxcondim > 4 else 0}) J_l += Ji_2r * frii_sign;
                }}
            }}
            efc_J_w[static_cast<size_t>(efcid) * static_cast<size_t>(a.s1_J) + lane] = J_l;
        }}
        float jq = valid_dof ? (J_l * qvel_l) : 0.0f;
        jq += __shfl_xor(jq, 16);
        jq += __shfl_xor(jq, 8);
        jq += __shfl_xor(jq, 4);
        jq += __shfl_xor(jq, 2);
        jq += __shfl_xor(jq, 1);
        if (lane == 0) efc_Jqvel_w[efcid] = jq;
    }}

    __builtin_amdgcn_wave_barrier();

    // Phase 2: 32-lane parallel contact update with L1-hot efc_Jqvel and efc_id
    const float timestep = reinterpret_cast<const float*>(a.opt_timestep)[(a.ts_len > 1) ? (w % a.ts_len) : 0];
    const float impratio_invsqrt = reinterpret_cast<const float*>(a.opt_impratio_invsqrt)[(a.impr_len > 1) ? (w % a.impr_len) : 0];
    const int invw_row = (a.invw_len > 1) ? (w % a.invw_len) : 0;
    const float* __restrict__ invw_w = reinterpret_cast<const float*>(a.body_invweight0) + static_cast<size_t>(invw_row) * static_cast<size_t>(a.s0_invw);
    const float* __restrict__ dist_in = reinterpret_cast<const float*>(a.dist_in);
    const float* __restrict__ incl_in = reinterpret_cast<const float*>(a.includemargin_in);
    const float* __restrict__ solref_in = reinterpret_cast<const float*>(a.solref_in);
    const float* __restrict__ solreffri_in = reinterpret_cast<const float*>(a.solreffriction_in);
    const float* __restrict__ solimp_in = reinterpret_cast<const float*>(a.solimp_in);

    int* __restrict__ efc_type_w = reinterpret_cast<int*>(a.efc_type_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_etype);
    float* __restrict__ efc_pos_w = reinterpret_cast<float*>(a.efc_pos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_epos);
    float* __restrict__ efc_margin_w = reinterpret_cast<float*>(a.efc_margin_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_emargin);
    float* __restrict__ efc_D_w = reinterpret_cast<float*>(a.efc_D_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eD);
    float* __restrict__ efc_vel_w = reinterpret_cast<float*>(a.efc_vel_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_evel);
    float* __restrict__ efc_aref_w = reinterpret_cast<float*>(a.efc_aref_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_earef);
    float* __restrict__ efc_floss_w = reinterpret_cast<float*>(a.efc_frictionloss_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_efloss);

    for (int efcid = efcid_start + lane; efcid < efcid_end; efcid += 32) {{
        const int conid = efc_id_w[efcid];
        const int dimid = efcid - cea[static_cast<size_t>(conid) * static_cast<size_t>(a.s0_cea)];
        const int cdim = condim_in[conid];
        const float incl = incl_in[conid];
        const float pos = dist_in[conid] - incl;
        const int g0 = geom_in[conid * 2 + 0];
        const int g1 = geom_in[conid * 2 + 1];
        const float Jqvel = efc_Jqvel_w[efcid];
        const int b1 = geom_bodyid[g0];
        const int b2 = geom_bodyid[g1];
        float invweight = invw_w[b1 * 2] + invw_w[b2 * 2];
        float invweight_scale = 1.0f;
        const float sr0 = solref_in[conid * 2 + 0];
        const float sr1 = solref_in[conid * 2 + 1];
        float ref0 = sr0, ref1 = sr1;
        float pos_aref = pos;

        if constexpr ({1 if is_elliptic else 0}) {{
            if (dimid > 0) {{
                const float sf0 = solreffri_in[conid * 2 + 0];
                const float sf1 = solreffri_in[conid * 2 + 1];
                if (sf0 != 0.0f || sf1 != 0.0f) {{ ref0 = sf0; ref1 = sf1; }}
                invweight_scale = impratio_invsqrt * impratio_invsqrt;
                if (dimid > 1) {{
                    const float fri0 = friction_in[conid * 5 + 0];
                    const float frii = friction_in[conid * 5 + (dimid - 1)];
                    invweight_scale *= (fri0 * fri0) / (frii * frii);
                }}
                pos_aref = 0.0f;
            }}
        }} else {{
            if (cdim > 1) {{
                const float fri0 = friction_in[conid * 5 + 0];
                invweight = invweight + fri0 * fri0 * invweight;
                invweight = invweight * 2.0f * fri0 * fri0 * impratio_invsqrt * impratio_invsqrt;
            }}
        }}

        const int etype = (cdim == 1) ? {ct_frictionless} : ({ct_elliptic if is_elliptic else ct_pyramidal});
        const float si0 = solimp_in[conid * 5 + 0];
        const float si1 = solimp_in[conid * 5 + 1];
        const float si2 = solimp_in[conid * 5 + 2];
        const float si3 = solimp_in[conid * 5 + 3];
        const float si4 = solimp_in[conid * 5 + 4];
        float k, b, imp;
        _kbimp(a.opt_disableflags, timestep, sr0, sr1, si0, si1, si2, si3, si4, pos, k, b, imp);
        float D_val = 1.0f / fmaxf(invweight * (1.0f - imp) / imp, 1.0e-15f);
        float aref_val = -k * imp * pos_aref - b * Jqvel;

        if constexpr ({1 if is_elliptic else 0}) {{
            if (dimid > 0) {{
                D_val /= invweight_scale;
                float bf = b;
                if (ref0 != sr0 || ref1 != sr1) {{
                    float kf, impf;
                    _kbimp(a.opt_disableflags, timestep, ref0, ref1, si0, si1, si2, si3, si4, pos, kf, bf, impf);
                }}
                aref_val = -bf * Jqvel;
            }}
        }}

        efc_D_w[efcid] = D_val;
        efc_aref_w[efcid] = aref_val;
        efc_vel_w[efcid] = Jqvel;
        efc_pos_w[efcid] = pos_aref + incl;
        efc_margin_w[efcid] = incl;
        efc_floss_w[efcid] = 0.0f;
        efc_type_w[efcid] = etype;
        efc_id_w[efcid] = conid;
    }}
}}
"""
    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_fused_cjac_cupdate_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_CJAC_CUPDATE_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass18_contact_jac_update_fusion(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 18: Fuse dense 1D tiled contact Jacobian + 2D contact update into 1 wave32/world kernel."""
    if not parent_graph or os.environ.get("WARP_HIP_CJAC_CUPDATE_FUSION", "1") == "0":
        return 0
    if not _CONTACT_JAC_DENSE_REGISTRY or not _CONTACT_UPDATE_REGISTRY:
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    p_fwd, p_rev = _build_adj(p_edges)
    _TRANSPARENT = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD)

    fused = 0
    used_nodes: set[int] = set()

    for j_node, j_info in p_kernels.items():
        if j_node in used_nodes or j_info.func not in _CONTACT_JAC_DENSE_REGISTRY:
            continue
        jm = _CONTACT_JAC_DENSE_REGISTRY[j_info.func]

        # Find immediately following contact_update node (skipping empty/event nodes)
        cur = j_node
        u_info: _KernelNodeInfo | None = None
        visited: set[int] = {cur}
        for _ in range(8):
            succs = p_fwd.get(cur, ())
            if len(succs) != 1:
                break
            nxt = succs[0]
            if nxt in visited or len(p_rev.get(nxt, ())) != 1:
                break
            visited.add(nxt)
            if nxt in p_kernels:
                if p_kernels[nxt].func in _CONTACT_UPDATE_REGISTRY and nxt not in used_nodes:
                    u_info = p_kernels[nxt]
                break
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt))) in _TRANSPARENT:
                cur = nxt
                continue
            break

        if u_info is None:
            continue
        um = _CONTACT_UPDATE_REGISTRY[u_info.func]
        if jm["is_elliptic"] != um["is_elliptic"]:
            continue

        j_bounds = _read_launch_bounds(j_info.kernel_params, 1)
        u_bounds = _read_launch_bounds(u_info.kernel_params, 2)
        if j_bounds is None or u_bounds is None:
            continue
        nworld = int(j_bounds.shape[0])
        if nworld <= 0 or int(u_bounds.shape[0]) != nworld:
            continue

        # Read descriptors from J
        def _rd(ki, idx):
            return _read_array_desc(ki.kernel_params, idx)

        j_rootid = _rd(j_info, 0)
        j_gbody = _rd(j_info, 1)
        j_anc = _rd(j_info, 2)
        j_ne = _rd(j_info, 3)
        j_nf = _rd(j_info, 4)
        j_nl = _rd(j_info, 5)
        j_nefc = _rd(j_info, 6)
        j_qvel = _rd(j_info, 7)
        j_subcom = _rd(j_info, 8)
        j_cdof = _rd(j_info, 9)
        j_cea = _rd(j_info, 10)
        j_eid = _rd(j_info, 11)
        j_njmax = _read_scalar_i32(j_info.kernel_params, 12)
        j_condim = _rd(j_info, 13)
        j_geom = _rd(j_info, 14)
        j_pos = _rd(j_info, 15)
        j_frame = _rd(j_info, 16)
        j_fric = _rd(j_info, 17)
        j_J = _rd(j_info, 18)
        j_Jqvel = _rd(j_info, 19)

        # Read descriptors from U
        u_ts = _rd(u_info, 0)
        u_dflags = _read_scalar_i32(u_info.kernel_params, 1)
        u_impr = _rd(u_info, 2)
        u_invw = _rd(u_info, 3)
        u_gbody = _rd(u_info, 4)
        u_ne = _rd(u_info, 5)
        u_nf = _rd(u_info, 6)
        u_nl = _rd(u_info, 7)
        u_nefc = _rd(u_info, 8)
        u_cea = _rd(u_info, 9)
        u_Jqvel = _rd(u_info, 10)
        u_njmax = _read_scalar_i32(u_info.kernel_params, 11)
        u_dist = _rd(u_info, 12)
        u_condim = _rd(u_info, 13)
        u_incl = _rd(u_info, 14)
        u_geom = _rd(u_info, 15)
        u_fric = _rd(u_info, 16)
        u_solref = _rd(u_info, 17)
        u_solreffri = _rd(u_info, 18)
        u_solimp = _rd(u_info, 19)
        u_etype = _rd(u_info, 22)
        u_eid = _rd(u_info, 23)
        u_epos = _rd(u_info, 24)
        u_emargin = _rd(u_info, 25)
        u_eD = _rd(u_info, 26)
        u_evel = _rd(u_info, 27)
        u_earef = _rd(u_info, 28)
        u_efloss = _rd(u_info, 29)

        all_descs = (
            j_rootid, j_gbody, j_anc, j_ne, j_nf, j_nl, j_nefc, j_qvel, j_subcom, j_cdof,
            j_cea, j_eid, j_condim, j_geom, j_pos, j_frame, j_fric, j_J, j_Jqvel,
            u_ts, u_impr, u_invw, u_gbody, u_ne, u_nf, u_nl, u_nefc, u_cea, u_Jqvel,
            u_dist, u_condim, u_incl, u_geom, u_fric, u_solref, u_solreffri, u_solimp,
            u_etype, u_eid, u_epos, u_emargin, u_eD, u_evel, u_earef, u_efloss,
        )
        if any(d is None for d in all_descs) or j_njmax is None or u_njmax is None or u_dflags is None:
            continue
        if j_njmax != u_njmax or j_njmax <= 0:
            continue
        # Verify J and U operate on the exact same shared buffers
        if (
            int(j_gbody.data) != int(u_gbody.data)
            or int(j_ne.data) != int(u_ne.data)
            or int(j_nf.data) != int(u_nf.data)
            or int(j_nl.data) != int(u_nl.data)
            or int(j_nefc.data) != int(u_nefc.data)
            or int(j_cea.data) != int(u_cea.data)
            or int(j_eid.data) != int(u_eid.data)
            or int(j_Jqvel.data) != int(u_Jqvel.data)
            or int(j_condim.data) != int(u_condim.data)
            or int(j_geom.data) != int(u_geom.data)
            or int(j_fric.data) != int(u_fric.data)
        ):
            continue

        nv = min(int(j_qvel.shape[1]), int(j_cdof.shape[1]), int(j_J.shape[2]))
        if nv <= 0 or nv > 32:
            continue
        # Validate contiguous inner strides
        if (
            int(j_J.strides[2]) != 4
            or (int(j_J.strides[0]) & 3) != 0
            or (int(j_J.strides[1]) & 3) != 0
            or int(j_qvel.strides[1]) != 4
            or int(j_anc.strides[1]) != 4
            or int(j_cdof.strides[1]) != 24
            or int(j_subcom.strides[1]) != 12
            or int(j_frame.strides[1]) != 12
            or int(j_pos.strides[0]) != 12
            or int(j_geom.strides[0]) != 8
            or int(u_fric.strides[0]) != 20
            or int(u_solref.strides[0]) != 8
            or int(u_solreffri.strides[0]) != 8
            or int(u_solimp.strides[0]) != 20
            or int(u_invw.strides[1]) != 8
            or int(j_cea.strides[1]) != 4
            or any(int(d.strides[0]) != 4 for d in (j_rootid, j_gbody, j_ne, j_nf, j_nl, j_nefc, j_condim, u_ts, u_impr, u_dist, u_incl))
            or any(int(d.strides[1]) != 4 or (int(d.strides[0]) & 3) != 0 for d in (j_Jqvel, u_etype, u_eid, u_epos, u_emargin, u_eD, u_evel, u_earef, u_efloss))
        ):
            continue

        fn_ptr = _get_or_compile_fused_cjac_cupdate(
            device,
            runtime,
            bool(jm["is_elliptic"]),
            int(jm["nmaxcondim"]),
            int(um["ct_frictionless"]),
            int(um["ct_pyramidal"]),
            int(um["ct_elliptic"]),
            int(um["refsafe_bit"]),
        )
        if not fn_ptr:
            continue

        args_obj = _ContactJacUpdateArgs(
            body_rootid=int(j_rootid.data),
            geom_bodyid=int(j_gbody.data),
            body_isdofancestor=int(j_anc.data),
            ne_in=int(j_ne.data),
            nf_in=int(j_nf.data),
            nl_in=int(j_nl.data),
            nefc_in=int(j_nefc.data),
            qvel_in=int(j_qvel.data),
            subtree_com_in=int(j_subcom.data),
            cdof_in=int(j_cdof.data),
            contact_efc_address_in=int(j_cea.data),
            condim_in=int(j_condim.data),
            geom_in=int(j_geom.data),
            pos_in=int(j_pos.data),
            frame_in=int(j_frame.data),
            friction_in=int(j_fric.data),
            efc_J_out=int(j_J.data),
            efc_Jqvel_out=int(j_Jqvel.data),
            opt_timestep=int(u_ts.data),
            opt_impratio_invsqrt=int(u_impr.data),
            body_invweight0=int(u_invw.data),
            dist_in=int(u_dist.data),
            includemargin_in=int(u_incl.data),
            solref_in=int(u_solref.data),
            solreffriction_in=int(u_solreffri.data),
            solimp_in=int(u_solimp.data),
            efc_type_out=int(u_etype.data),
            efc_id_out=int(u_eid.data),
            efc_pos_out=int(u_epos.data),
            efc_margin_out=int(u_emargin.data),
            efc_D_out=int(u_eD.data),
            efc_vel_out=int(u_evel.data),
            efc_aref_out=int(u_earef.data),
            efc_frictionloss_out=int(u_efloss.data),
            nworld=nworld,
            nv=nv,
            njmax=int(j_njmax),
            opt_disableflags=int(u_dflags),
            ts_len=int(u_ts.shape[0]),
            impr_len=int(u_impr.shape[0]),
            invw_len=int(u_invw.shape[0]),
            s0_anc=int(j_anc.strides[0]) >> 2,
            s0_qvel=int(j_qvel.strides[0]) >> 2,
            s0_subcom=int(j_subcom.strides[0]) >> 2,
            s0_cdof=int(j_cdof.strides[0]) >> 2,
            s0_cea=int(j_cea.strides[0]) >> 2,
            s0_frame=int(j_frame.strides[0]) >> 2,
            s0_J=int(j_J.strides[0]) >> 2,
            s1_J=int(j_J.strides[1]) >> 2,
            s0_Jqvel=int(j_Jqvel.strides[0]) >> 2,
            s0_invw=int(u_invw.strides[0]) >> 2,
            s0_etype=int(u_etype.strides[0]) >> 2,
            s0_eid=int(u_eid.strides[0]) >> 2,
            s0_epos=int(u_epos.strides[0]) >> 2,
            s0_emargin=int(u_emargin.strides[0]) >> 2,
            s0_eD=int(u_eD.strides[0]) >> 2,
            s0_evel=int(u_evel.strides[0]) >> 2,
            s0_earef=int(u_earef.strides[0]) >> 2,
            s0_efloss=int(u_efloss.strides[0]) >> 2,
            pad0=0,
        )
        args_size = ctypes.sizeof(_ContactJacUpdateArgs)
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

        new_grid = ((nworld + 3) // 4, 1, 1)
        if _set_kernel_node_info(core, j_node, fn_ptr, new_grid, (128, 1, 1), 0, int(host_buf), ok_ret):
            core.wp_hip_graph_bypass_and_destroy_node(
                ctypes.c_void_p(parent_graph), ctypes.c_void_p(u_info.node)
            )
            used_nodes.add(j_node)
            used_nodes.add(u_info.node)
            fused += 1

    return fused


def _append_dense_noncontact_efc_tags(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match _zero_constraint_counts and dense _equality_joint / _friction_dof / _limit_slide_hinge for Pass 19."""
    from warp._src.types import array, bool as wp_bool, float32, int32, matches_array_class  # noqa: PLC0415

    # 1. Zero constraint counts: 1D kernel, 6 1D int32 array args, writes 0 to all 6 at tid
    if (
        adj.kernel_dim == 1
        and len(adj.args) == 6
        and all(
            matches_array_class(a.type, array) and a.type.ndim == 1 and a.type.dtype == int32
            for a in adj.args
        )
        and "atomic" not in forward_body
        and forward_body.count("= 0;") >= 6
    ):
        writes_out.extend([_RW_TAG_ZERO_EFC_COUNTS, 1, 6])
        return

    if adj.kernel_dim != 2:
        return

    closure_vals: dict[str, Any] = {}
    fun = getattr(adj, "func", None)
    if fun is not None and getattr(fun, "__closure__", None) and getattr(fun, "__code__", None):
        for cname, cell in zip(fun.__code__.co_freevars, fun.__closure__):
            try:
                closure_vals[cname] = cell.cell_contents
            except ValueError:
                pass
    if closure_vals.get("is_sparse") is not False or closure_vals.get("is_discrete") is not False:
        return
    globs = getattr(fun, "__globals__", {}) if fun is not None else {}
    ct_cls = globs.get("ConstraintType")
    db_cls = globs.get("DisableBit")
    if ct_cls is None or db_cls is None:
        return
    try:
        refsafe_bit = int(db_cls.REFSAFE.value)
    except Exception:
        return

    # 2. Dense _equality_joint: 36 args
    if (
        len(adj.args) == 36
        and adj.args[0].type == int32
        and adj.args[2].type == int32
        and adj.args[16].type == int32
        and adj.args[17].type == int32
        and matches_array_class(adj.args[15].type, array)
        and adj.args[15].type.ndim == 2
        and adj.args[15].type.dtype == wp_bool
        and matches_array_class(adj.args[28].type, array)
        and adj.args[28].type.ndim == 3
        and adj.args[28].type.dtype == float32
    ):
        try:
            ct_eq = int(ct_cls.EQUALITY.value)
        except Exception:
            return
        writes_out.extend([_RW_TAG_EQ_JOINT_DENSE, 3, ct_eq, refsafe_bit, 36])
        return

    # 3. Dense _friction_dof: 26 args
    if (
        len(adj.args) == 26
        and adj.args[0].type == int32
        and adj.args[2].type == int32
        and adj.args[8].type == int32
        and adj.args[9].type == int32
        and matches_array_class(adj.args[5].type, array)
        and adj.args[5].type.ndim == 2
        and adj.args[5].type.dtype == float32
        and matches_array_class(adj.args[17].type, array)
        and adj.args[17].type.ndim == 3
        and adj.args[17].type.dtype == float32
        and matches_array_class(adj.args[24].type, array)
        and adj.args[24].type.ndim == 2
        and adj.args[24].type.dtype == int32
    ):
        try:
            ct_fric = int(ct_cls.FRICTION_DOF.value)
        except Exception:
            return
        writes_out.extend([_RW_TAG_FRIC_DOF_DENSE, 3, ct_fric, refsafe_bit, 26])
        return

    # 4. Dense _limit_slide_hinge: 33 args
    if (
        len(adj.args) == 33
        and adj.args[0].type == int32
        and adj.args[2].type == int32
        and adj.args[13].type == int32
        and adj.args[14].type == int32
        and matches_array_class(adj.args[10].type, array)
        and adj.args[10].type.ndim == 1
        and adj.args[10].type.dtype == int32
        and matches_array_class(adj.args[25].type, array)
        and adj.args[25].type.ndim == 3
        and adj.args[25].type.dtype == float32
    ):
        try:
            ct_lim = int(ct_cls.LIMIT_JOINT.value)
        except Exception:
            return
        writes_out.extend([_RW_TAG_LIM_SH_DENSE, 3, ct_lim, refsafe_bit, 33])
        return


class _DenseNonContactEfcArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("njmax", ctypes.c_int32),
        ("opt_disableflags", ctypes.c_int32),
        ("neq_jnt", ctypes.c_int32),
        ("nlim_sh", ctypes.c_int32),
        ("ts_len", ctypes.c_int32),
        ("invw_len", ctypes.c_int32),
        # Common arrays
        ("opt_timestep", ctypes.c_uint64),
        ("dof_invweight0", ctypes.c_uint64),
        ("qpos_in", ctypes.c_uint64),
        ("qvel_in", ctypes.c_uint64),
        ("jnt_qposadr", ctypes.c_uint64),
        ("jnt_dofadr", ctypes.c_uint64),
        # Zero/count outputs
        ("ne_out", ctypes.c_uint64),
        ("nf_out", ctypes.c_uint64),
        ("nl_out", ctypes.c_uint64),
        ("nefc_out", ctypes.c_uint64),
        ("jtdaj_nblock_out", ctypes.c_uint64),
        ("efc_nnz_out", ctypes.c_uint64),
        # EFC outputs
        ("efc_type_out", ctypes.c_uint64),
        ("efc_id_out", ctypes.c_uint64),
        ("efc_J_out", ctypes.c_uint64),
        ("efc_pos_out", ctypes.c_uint64),
        ("efc_margin_out", ctypes.c_uint64),
        ("efc_D_out", ctypes.c_uint64),
        ("efc_vel_out", ctypes.c_uint64),
        ("efc_aref_out", ctypes.c_uint64),
        ("efc_floss_out", ctypes.c_uint64),
        # Equality joint inputs
        ("qpos0", ctypes.c_uint64),
        ("eq_obj1id", ctypes.c_uint64),
        ("eq_obj2id", ctypes.c_uint64),
        ("eq_solref", ctypes.c_uint64),
        ("eq_solimp", ctypes.c_uint64),
        ("eq_data", ctypes.c_uint64),
        ("eq_jnt_adr", ctypes.c_uint64),
        ("eq_active_in", ctypes.c_uint64),
        # Friction dof inputs/outputs
        ("dof_solref", ctypes.c_uint64),
        ("dof_solimp", ctypes.c_uint64),
        ("dof_frictionloss", ctypes.c_uint64),
        ("dof_frictionadr_out", ctypes.c_uint64),
        # Limit slide/hinge inputs
        ("jnt_solref", ctypes.c_uint64),
        ("jnt_solimp", ctypes.c_uint64),
        ("jnt_range", ctypes.c_uint64),
        ("jnt_margin", ctypes.c_uint64),
        ("jnt_lim_sh_adr", ctypes.c_uint64),
        # Strides & lengths
        ("s0_invw", ctypes.c_int32),
        ("s0_qpos", ctypes.c_int32),
        ("s0_qvel", ctypes.c_int32),
        ("s0_etype", ctypes.c_int32),
        ("s0_eid", ctypes.c_int32),
        ("s0_J", ctypes.c_int32),
        ("s1_J", ctypes.c_int32),
        ("s0_epos", ctypes.c_int32),
        ("s0_emargin", ctypes.c_int32),
        ("s0_eD", ctypes.c_int32),
        ("s0_evel", ctypes.c_int32),
        ("s0_earef", ctypes.c_int32),
        ("s0_efloss", ctypes.c_int32),
        ("qpos0_len", ctypes.c_int32),
        ("s0_qpos0", ctypes.c_int32),
        ("eq_sr_len", ctypes.c_int32),
        ("s0_eq_sr", ctypes.c_int32),
        ("eq_si_len", ctypes.c_int32),
        ("s0_eq_si", ctypes.c_int32),
        ("eq_data_len", ctypes.c_int32),
        ("s0_eq_data", ctypes.c_int32),
        ("s0_eq_act", ctypes.c_int32),
        ("dof_sr_len", ctypes.c_int32),
        ("s0_dof_sr", ctypes.c_int32),
        ("dof_si_len", ctypes.c_int32),
        ("s0_dof_si", ctypes.c_int32),
        ("dof_fl_len", ctypes.c_int32),
        ("s0_dof_fl", ctypes.c_int32),
        ("s0_dof_fadr", ctypes.c_int32),
        ("jnt_sr_len", ctypes.c_int32),
        ("s0_jnt_sr", ctypes.c_int32),
        ("jnt_si_len", ctypes.c_int32),
        ("s0_jnt_si", ctypes.c_int32),
        ("jnt_rng_len", ctypes.c_int32),
        ("s0_jnt_rng", ctypes.c_int32),
        ("jnt_mrg_len", ctypes.c_int32),
        ("s0_jnt_mrg", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


def _compile_fused_dense_noncontact_efc(
    device,
    runtime,
    has_eq: bool,
    has_fric: bool,
    has_lim: bool,
    ct_eq: int,
    ct_fric: int,
    ct_lim: int,
    refsafe_bit: int,
    one_thread_per_world: bool = False,
) -> int | None:
    """Compile and cache fused wave32/world (or 1-thread/world for small nv) dense non-contact constraint kernel."""
    key = (device.ordinal, has_eq, has_fric, has_lim, ct_eq, ct_fric, ct_lim, refsafe_bit, one_thread_per_world)
    cached = _FUSED_NONCONTACT_EFC_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    cache_dir = wp.config.kernel_cache_dir
    if not cache_dir:
        return None

    kernel_name = f"hip_fused_nc_efc_{int(has_eq)}_{int(has_fric)}_{int(has_lim)}_{'1t' if one_thread_per_world else 'w32'}"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct DenseNonContactEfcArgs {{
    int nworld, nv, njmax, opt_disableflags, neq_jnt, nlim_sh, ts_len, invw_len;
    uint64_t opt_timestep, dof_invweight0, qpos_in, qvel_in, jnt_qposadr, jnt_dofadr;
    uint64_t ne_out, nf_out, nl_out, nefc_out, jtdaj_nblock_out, efc_nnz_out;
    uint64_t efc_type_out, efc_id_out, efc_J_out, efc_pos_out, efc_margin_out, efc_D_out, efc_vel_out, efc_aref_out, efc_floss_out;
    uint64_t qpos0, eq_obj1id, eq_obj2id, eq_solref, eq_solimp, eq_data, eq_jnt_adr, eq_active_in;
    uint64_t dof_solref, dof_solimp, dof_frictionloss, dof_frictionadr_out;
    uint64_t jnt_solref, jnt_solimp, jnt_range, jnt_margin, jnt_lim_sh_adr;
    int s0_invw, s0_qpos, s0_qvel, s0_etype, s0_eid, s0_J, s1_J, s0_epos, s0_emargin, s0_eD, s0_evel, s0_earef, s0_efloss;
    int qpos0_len, s0_qpos0, eq_sr_len, s0_eq_sr, eq_si_len, s0_eq_si, eq_data_len, s0_eq_data, s0_eq_act;
    int dof_sr_len, s0_dof_sr, dof_si_len, s0_dof_si, dof_fl_len, s0_dof_fl, s0_dof_fadr;
    int jnt_sr_len, s0_jnt_sr, jnt_si_len, s0_jnt_si, jnt_rng_len, s0_jnt_rng, jnt_mrg_len, s0_jnt_mrg;
    int pad0;
}};

__device__ __forceinline__ void _kbimp_nc(
    int disableflags, float timestep, float sr0, float sr1,
    float si0, float si1, float si2, float si3, float si4, float pos_imp,
    float& out_k, float& out_b, float& out_imp
) {{
    constexpr float MJ_MINVAL = 1.0e-15f;
    constexpr float MJ_MAXIMP = 0.9999f;
    float timeconst = sr0;
    float dampratio = sr1;
    float dmin = fminf(fmaxf(si0, MJ_MINVAL), MJ_MAXIMP);
    float dmax = fminf(fmaxf(si1, MJ_MINVAL), MJ_MAXIMP);
    float width_raw = si2;
    float width = fmaxf(MJ_MINVAL, width_raw);
    float mid = fminf(fmaxf(si3, MJ_MINVAL), MJ_MAXIMP);
    float power = fmaxf(1.0f, si4);
    if (!(disableflags & {refsafe_bit})) {{
        if (timeconst > 0.0f && timeconst < 2.0f * timestep) {{
            timeconst = 2.0f * timestep;
        }}
    }}
    float dmax_sq = dmax * dmax;
    out_k = (sr0 <= 0.0f) ? (-sr0 / fmaxf(MJ_MINVAL, dmax_sq))
                          : (1.0f / fmaxf(MJ_MINVAL, dmax_sq * timeconst * timeconst * dampratio * dampratio));
    out_b = (sr1 <= 0.0f) ? (-sr1 / fmaxf(MJ_MINVAL, dmax))
                          : (2.0f / fmaxf(MJ_MINVAL, dmax * timeconst));
    float imp_x = fabsf(pos_imp) / width;
    float imp;
    if (dmin == dmax || width_raw <= MJ_MINVAL) {{
        imp = 0.5f * (dmin + dmax);
    }} else if (imp_x <= 0.0f) {{
        imp = dmin;
    }} else if (imp_x >= 1.0f) {{
        imp = dmax;
    }} else if (power == 1.0f) {{
        imp = dmin + imp_x * (dmax - dmin);
    }} else if (imp_x <= mid) {{
        float imp_y = (1.0f / powf(mid, power - 1.0f)) * powf(imp_x, power);
        imp = fminf(fmaxf(dmin + imp_y * (dmax - dmin), dmin), dmax);
    }} else {{
        float imp_y = 1.0f - (1.0f / powf(1.0f - mid, power - 1.0f)) * powf(1.0f - imp_x, power);
        imp = fminf(fmaxf(dmin + imp_y * (dmax - dmin), dmin), dmax);
    }}
    out_imp = imp;
}}

extern "C" __launch_bounds__(128) __global__ void {kernel_name}(DenseNonContactEfcArgs a)
{{
    const int w = static_cast<int>(blockIdx.x * 4u + (threadIdx.x >> 5));
    if (w >= a.nworld) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int nv = a.nv;
    const int njmax = a.njmax;

    const float timestep = reinterpret_cast<const float*>(a.opt_timestep)[(a.ts_len > 1) ? (w % a.ts_len) : 0];
    const int invw_row = (a.invw_len > 1) ? (w % a.invw_len) : 0;
    const float* __restrict__ invw_w = reinterpret_cast<const float*>(a.dof_invweight0) + static_cast<size_t>(invw_row) * static_cast<size_t>(a.s0_invw);
    const float* __restrict__ qvel_w = reinterpret_cast<const float*>(a.qvel_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qvel);

    int* __restrict__ efc_type_w = reinterpret_cast<int*>(a.efc_type_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_etype);
    int* __restrict__ efc_id_w = reinterpret_cast<int*>(a.efc_id_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eid);
    float* __restrict__ efc_J_w = reinterpret_cast<float*>(a.efc_J_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_J);
    float* __restrict__ efc_pos_w = reinterpret_cast<float*>(a.efc_pos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_epos);
    float* __restrict__ efc_margin_w = reinterpret_cast<float*>(a.efc_margin_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_emargin);
    float* __restrict__ efc_D_w = reinterpret_cast<float*>(a.efc_D_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eD);
    float* __restrict__ efc_vel_w = reinterpret_cast<float*>(a.efc_vel_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_evel);
    float* __restrict__ efc_aref_w = reinterpret_cast<float*>(a.efc_aref_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_earef);
    float* __restrict__ efc_floss_w = reinterpret_cast<float*>(a.efc_floss_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_efloss);

    int ne = 0, nf = 0, nl = 0, nefc = 0;

    // 1. Dense _equality_joint
    if constexpr ({1 if has_eq else 0}) {{
        const float* __restrict__ qpos_w = reinterpret_cast<const float*>(a.qpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qpos);
        const int qpos0_row = (a.qpos0_len > 1) ? (w % a.qpos0_len) : 0;
        const float* __restrict__ qpos0_w = reinterpret_cast<const float*>(a.qpos0) + static_cast<size_t>(qpos0_row) * static_cast<size_t>(a.s0_qpos0);
        const int* __restrict__ jnt_qposadr = reinterpret_cast<const int*>(a.jnt_qposadr);
        const int* __restrict__ jnt_dofadr = reinterpret_cast<const int*>(a.jnt_dofadr);
        const int* __restrict__ eq_obj1id = reinterpret_cast<const int*>(a.eq_obj1id);
        const int* __restrict__ eq_obj2id = reinterpret_cast<const int*>(a.eq_obj2id);
        const int* __restrict__ eq_jnt_adr = reinterpret_cast<const int*>(a.eq_jnt_adr);
        const uint8_t* __restrict__ eq_act_w = reinterpret_cast<const uint8_t*>(a.eq_active_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eq_act);
        const int eq_sr_row = (a.eq_sr_len > 1) ? (w % a.eq_sr_len) : 0;
        const float* __restrict__ eq_sr_w = reinterpret_cast<const float*>(a.eq_solref) + static_cast<size_t>(eq_sr_row) * static_cast<size_t>(a.s0_eq_sr);
        const int eq_si_row = (a.eq_si_len > 1) ? (w % a.eq_si_len) : 0;
        const float* __restrict__ eq_si_w = reinterpret_cast<const float*>(a.eq_solimp) + static_cast<size_t>(eq_si_row) * static_cast<size_t>(a.s0_eq_si);
        const int eq_d_row = (a.eq_data_len > 1) ? (w % a.eq_data_len) : 0;
        const float* __restrict__ eq_data_w = reinterpret_cast<const float*>(a.eq_data) + static_cast<size_t>(eq_d_row) * static_cast<size_t>(a.s0_eq_data);

        for (int ej = 0; ej < a.neq_jnt; ++ej) {{
            const int eqid = eq_jnt_adr[ej];
            if (eq_act_w[eqid] == 0) continue;
            const int efcid = nefc;
            ++ne;
            ++nefc;
            if (efcid >= njmax) continue;

            const int jntid_1 = eq_obj1id[eqid];
            const int jntid_2 = eq_obj2id[eqid];
            const int dofadr1 = jnt_dofadr[jntid_1];
            const int qposadr1 = jnt_qposadr[jntid_1];
            const float* __restrict__ d12 = eq_data_w + eqid * 12;

            int dofadr2 = -1;
            float deriv_2 = 0.0f;
            float pos, Jqvel, invweight;
            if (jntid_2 > -1) {{
                const int qposadr2 = jnt_qposadr[jntid_2];
                dofadr2 = jnt_dofadr[jntid_2];
                const float dif = qpos_w[qposadr2] - qpos0_w[qposadr2];
                const float rhs = d12[0] + dif * (d12[1] + dif * (d12[2] + dif * (d12[3] + dif * d12[4])));
                deriv_2 = d12[1] + dif * (2.0f * d12[2] + dif * (3.0f * d12[3] + dif * 4.0f * d12[4]));
                pos = qpos_w[qposadr1] - qpos0_w[qposadr1] - rhs;
                Jqvel = qvel_w[dofadr1] - qvel_w[dofadr2] * deriv_2;
                invweight = invw_w[dofadr1] + invw_w[dofadr2];
            }} else {{
                pos = qpos_w[qposadr1] - qpos0_w[qposadr1] - d12[0];
                Jqvel = qvel_w[dofadr1];
                invweight = invw_w[dofadr1];
            }}

            float* __restrict__ row_J = efc_J_w + static_cast<size_t>(efcid) * static_cast<size_t>(a.s1_J);
            for (int c = lane; c < nv; c += 32) {{
                float jv = (c == dofadr1) ? 1.0f : 0.0f;
                if (jntid_2 > -1 && c == dofadr2) jv = -deriv_2;
                row_J[c] = jv;
            }}
            if (lane == 0) {{
                float kk, bb, imp;
                _kbimp_nc(
                    a.opt_disableflags, timestep,
                    eq_sr_w[eqid * 2 + 0], eq_sr_w[eqid * 2 + 1],
                    eq_si_w[eqid * 5 + 0], eq_si_w[eqid * 5 + 1], eq_si_w[eqid * 5 + 2], eq_si_w[eqid * 5 + 3], eq_si_w[eqid * 5 + 4],
                    pos, kk, bb, imp
                );
                efc_D_w[efcid] = 1.0f / fmaxf(invweight * (1.0f - imp) / imp, 1.0e-15f);
                efc_aref_w[efcid] = -kk * imp * pos - bb * Jqvel;
                efc_vel_w[efcid] = Jqvel;
                efc_pos_w[efcid] = pos;
                efc_margin_w[efcid] = 0.0f;
                efc_floss_w[efcid] = 0.0f;
                efc_type_w[efcid] = {ct_eq};
                efc_id_w[efcid] = eqid;
            }}
        }}
    }}

    // 2. Dense _friction_dof
    if constexpr ({1 if has_fric else 0}) {{
        const int dof_sr_row = (a.dof_sr_len > 1) ? (w % a.dof_sr_len) : 0;
        const float* __restrict__ dof_sr_w = reinterpret_cast<const float*>(a.dof_solref) + static_cast<size_t>(dof_sr_row) * static_cast<size_t>(a.s0_dof_sr);
        const int dof_si_row = (a.dof_si_len > 1) ? (w % a.dof_si_len) : 0;
        const float* __restrict__ dof_si_w = reinterpret_cast<const float*>(a.dof_solimp) + static_cast<size_t>(dof_si_row) * static_cast<size_t>(a.s0_dof_si);
        const int dof_fl_row = (a.dof_fl_len > 1) ? (w % a.dof_fl_len) : 0;
        const float* __restrict__ dof_fl_w = reinterpret_cast<const float*>(a.dof_frictionloss) + static_cast<size_t>(dof_fl_row) * static_cast<size_t>(a.s0_dof_fl);
        int* __restrict__ dof_fadr_w = reinterpret_cast<int*>(a.dof_frictionadr_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_dof_fadr);

        for (int base = 0; base < nv; base += 32) {{
            const int dofid = base + lane;
            const bool valid = (dofid < nv);
            const float floss = valid ? dof_fl_w[dofid] : 0.0f;
            const bool active = valid && (floss > 0.0f);
            const uint32_t mask = static_cast<uint32_t>(__ballot(active));
            const int rank = __popc(mask & ((1u << lane) - 1u));
            const int cnt = __popc(mask);
            const int my_efcid = nefc + rank;

            if (valid) {{
                dof_fadr_w[dofid] = (active && my_efcid < njmax) ? my_efcid : -1;
            }}
            if (active && my_efcid < njmax) {{
                const float Jqvel = qvel_w[dofid];
                const float invw = invw_w[dofid];
                float kk, bb, imp;
                _kbimp_nc(
                    a.opt_disableflags, timestep,
                    dof_sr_w[dofid * 2 + 0], dof_sr_w[dofid * 2 + 1],
                    dof_si_w[dofid * 5 + 0], dof_si_w[dofid * 5 + 1], dof_si_w[dofid * 5 + 2], dof_si_w[dofid * 5 + 3], dof_si_w[dofid * 5 + 4],
                    0.0f, kk, bb, imp
                );
                efc_D_w[my_efcid] = 1.0f / fmaxf(invw * (1.0f - imp) / imp, 1.0e-15f);
                efc_aref_w[my_efcid] = -bb * Jqvel;
                efc_vel_w[my_efcid] = Jqvel;
                efc_pos_w[my_efcid] = 0.0f;
                efc_margin_w[my_efcid] = 0.0f;
                efc_floss_w[my_efcid] = floss;
                efc_type_w[my_efcid] = {ct_fric};
                efc_id_w[my_efcid] = dofid;
            }}

            uint32_t rem = mask;
            int cur_efc = nefc;
            while (rem) {{
                const int bit = __ffs(rem) - 1;
                rem &= rem - 1u;
                if (cur_efc < njmax) {{
                    const int row_dof = base + bit;
                    float* __restrict__ row_J = efc_J_w + static_cast<size_t>(cur_efc) * static_cast<size_t>(a.s1_J);
                    for (int c = lane; c < nv; c += 32) {{
                        row_J[c] = (c == row_dof) ? 1.0f : 0.0f;
                    }}
                }}
                ++cur_efc;
            }}
            nf += cnt;
            nefc += cnt;
        }}
    }}

    // 3. Dense _limit_slide_hinge
    if constexpr ({1 if has_lim else 0}) {{
        const float* __restrict__ qpos_w = reinterpret_cast<const float*>(a.qpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qpos);
        const int* __restrict__ jnt_qposadr = reinterpret_cast<const int*>(a.jnt_qposadr);
        const int* __restrict__ jnt_dofadr = reinterpret_cast<const int*>(a.jnt_dofadr);
        const int* __restrict__ lim_adr = reinterpret_cast<const int*>(a.jnt_lim_sh_adr);
        const int jnt_sr_row = (a.jnt_sr_len > 1) ? (w % a.jnt_sr_len) : 0;
        const float* __restrict__ jnt_sr_w = reinterpret_cast<const float*>(a.jnt_solref) + static_cast<size_t>(jnt_sr_row) * static_cast<size_t>(a.s0_jnt_sr);
        const int jnt_si_row = (a.jnt_si_len > 1) ? (w % a.jnt_si_len) : 0;
        const float* __restrict__ jnt_si_w = reinterpret_cast<const float*>(a.jnt_solimp) + static_cast<size_t>(jnt_si_row) * static_cast<size_t>(a.s0_jnt_si);
        const int jnt_rng_row = (a.jnt_rng_len > 1) ? (w % a.jnt_rng_len) : 0;
        const float* __restrict__ jnt_rng_w = reinterpret_cast<const float*>(a.jnt_range) + static_cast<size_t>(jnt_rng_row) * static_cast<size_t>(a.s0_jnt_rng);
        const int jnt_mrg_row = (a.jnt_mrg_len > 1) ? (w % a.jnt_mrg_len) : 0;
        const float* __restrict__ jnt_mrg_w = reinterpret_cast<const float*>(a.jnt_margin) + static_cast<size_t>(jnt_mrg_row) * static_cast<size_t>(a.s0_jnt_mrg);

        for (int base = 0; base < a.nlim_sh; base += 32) {{
            const int idx = base + lane;
            const bool valid = (idx < a.nlim_sh);
            int jntid = 0, dofadr = 0, nrow = 0, lower_i = 0;
            float dist_min = 0.0f, dist_max = 0.0f, jntmargin = 0.0f;
            if (valid) {{
                jntid = lim_adr[idx];
                const float r0 = jnt_rng_w[jntid * 2 + 0];
                const float r1 = jnt_rng_w[jntid * 2 + 1];
                const float qp = qpos_w[jnt_qposadr[jntid]];
                jntmargin = jnt_mrg_w[jntid];
                dist_min = qp - r0;
                dist_max = r1 - qp;
                const bool lower = (dist_min < jntmargin);
                const bool upper = (dist_max < jntmargin);
                lower_i = lower ? 1 : 0;
                nrow = lower_i + (upper ? 1 : 0);
                if (nrow > 0) dofadr = jnt_dofadr[jntid];
            }}
            uint32_t rem = static_cast<uint32_t>(__ballot(nrow > 0));
            while (rem) {{
                const int bit = __ffs(rem) - 1;
                rem &= rem - 1u;
                const int l_nrow = __builtin_amdgcn_readlane(nrow, bit);
                const int l_jntid = __builtin_amdgcn_readlane(jntid, bit);
                const int l_dofadr = __builtin_amdgcn_readlane(dofadr, bit);
                const int l_lower = __builtin_amdgcn_readlane(lower_i, bit);
                const float l_dmin = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, dist_min), bit));
                const float l_dmax = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, dist_max), bit));
                const float l_margin = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, jntmargin), bit));
                const int efcadr = nefc;
                nl += l_nrow;
                nefc += l_nrow;
                if (efcadr < njmax) {{
                    const int act_nrow = (l_nrow < njmax - efcadr) ? l_nrow : (njmax - efcadr);
                    for (int k = 0; k < act_nrow; ++k) {{
                        const int efcid = efcadr + k;
                        const float Jval = (l_lower && k == 0) ? 1.0f : -1.0f;
                        float* __restrict__ row_J = efc_J_w + static_cast<size_t>(efcid) * static_cast<size_t>(a.s1_J);
                        for (int c = lane; c < nv; c += 32) {{
                            row_J[c] = (c == l_dofadr) ? Jval : 0.0f;
                        }}
                        if (lane == 0) {{
                            const float pos = ((l_lower && k == 0) ? l_dmin : l_dmax) - l_margin;
                            const float Jqvel = Jval * qvel_w[l_dofadr];
                            const float invw = invw_w[l_dofadr];
                            float kk, bb, imp;
                            _kbimp_nc(
                                a.opt_disableflags, timestep,
                                jnt_sr_w[l_jntid * 2 + 0], jnt_sr_w[l_jntid * 2 + 1],
                                jnt_si_w[l_jntid * 5 + 0], jnt_si_w[l_jntid * 5 + 1], jnt_si_w[l_jntid * 5 + 2], jnt_si_w[l_jntid * 5 + 3], jnt_si_w[l_jntid * 5 + 4],
                                pos, kk, bb, imp
                            );
                            efc_D_w[efcid] = 1.0f / fmaxf(invw * (1.0f - imp) / imp, 1.0e-15f);
                            efc_aref_w[efcid] = -kk * imp * pos - bb * Jqvel;
                            efc_vel_w[efcid] = Jqvel;
                            efc_pos_w[efcid] = pos + l_margin;
                            efc_margin_w[efcid] = l_margin;
                            efc_floss_w[efcid] = 0.0f;
                            efc_type_w[efcid] = {ct_lim};
                            efc_id_w[efcid] = l_jntid;
                        }}
                    }}
                }}
            }}
        }}
    }}

    if (lane == 0) {{
        reinterpret_cast<int*>(a.ne_out)[w] = ne;
        reinterpret_cast<int*>(a.nf_out)[w] = nf;
        reinterpret_cast<int*>(a.nl_out)[w] = nl;
        reinterpret_cast<int*>(a.nefc_out)[w] = nefc;
        reinterpret_cast<int*>(a.jtdaj_nblock_out)[w] = 0;
        reinterpret_cast<int*>(a.efc_nnz_out)[w] = 0;
    }}
}}
"""
    if one_thread_per_world:
        body_src = f"""
extern "C" __launch_bounds__(256) __global__ void {kernel_name}(DenseNonContactEfcArgs a)
{{
    const int w = static_cast<int>(blockIdx.x * 256u + threadIdx.x);
    if (w >= a.nworld) return;
    const int nv = a.nv;
    const int njmax = a.njmax;

    const float timestep = reinterpret_cast<const float*>(a.opt_timestep)[(a.ts_len > 1) ? (w % a.ts_len) : 0];
    const int invw_row = (a.invw_len > 1) ? (w % a.invw_len) : 0;
    const float* __restrict__ invw_w = reinterpret_cast<const float*>(a.dof_invweight0) + static_cast<size_t>(invw_row) * static_cast<size_t>(a.s0_invw);
    const float* __restrict__ qvel_w = reinterpret_cast<const float*>(a.qvel_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qvel);

    int* __restrict__ efc_type_w = reinterpret_cast<int*>(a.efc_type_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_etype);
    int* __restrict__ efc_id_w = reinterpret_cast<int*>(a.efc_id_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eid);
    float* __restrict__ efc_J_w = reinterpret_cast<float*>(a.efc_J_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_J);
    float* __restrict__ efc_pos_w = reinterpret_cast<float*>(a.efc_pos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_epos);
    float* __restrict__ efc_margin_w = reinterpret_cast<float*>(a.efc_margin_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_emargin);
    float* __restrict__ efc_D_w = reinterpret_cast<float*>(a.efc_D_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eD);
    float* __restrict__ efc_vel_w = reinterpret_cast<float*>(a.efc_vel_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_evel);
    float* __restrict__ efc_aref_w = reinterpret_cast<float*>(a.efc_aref_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_earef);
    float* __restrict__ efc_floss_w = reinterpret_cast<float*>(a.efc_floss_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_efloss);

    int ne = 0, nf = 0, nl = 0, nefc = 0;

    // 1. Dense _equality_joint
    if constexpr ({1 if has_eq else 0}) {{
        const float* __restrict__ qpos_w = reinterpret_cast<const float*>(a.qpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qpos);
        const int qpos0_row = (a.qpos0_len > 1) ? (w % a.qpos0_len) : 0;
        const float* __restrict__ qpos0_w = reinterpret_cast<const float*>(a.qpos0) + static_cast<size_t>(qpos0_row) * static_cast<size_t>(a.s0_qpos0);
        const int* __restrict__ jnt_qposadr = reinterpret_cast<const int*>(a.jnt_qposadr);
        const int* __restrict__ jnt_dofadr = reinterpret_cast<const int*>(a.jnt_dofadr);
        const int* __restrict__ eq_obj1id = reinterpret_cast<const int*>(a.eq_obj1id);
        const int* __restrict__ eq_obj2id = reinterpret_cast<const int*>(a.eq_obj2id);
        const int* __restrict__ eq_jnt_adr = reinterpret_cast<const int*>(a.eq_jnt_adr);
        const uint8_t* __restrict__ eq_act_w = reinterpret_cast<const uint8_t*>(a.eq_active_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_eq_act);
        const int eq_sr_row = (a.eq_sr_len > 1) ? (w % a.eq_sr_len) : 0;
        const float* __restrict__ eq_sr_w = reinterpret_cast<const float*>(a.eq_solref) + static_cast<size_t>(eq_sr_row) * static_cast<size_t>(a.s0_eq_sr);
        const int eq_si_row = (a.eq_si_len > 1) ? (w % a.eq_si_len) : 0;
        const float* __restrict__ eq_si_w = reinterpret_cast<const float*>(a.eq_solimp) + static_cast<size_t>(eq_si_row) * static_cast<size_t>(a.s0_eq_si);
        const int eq_d_row = (a.eq_data_len > 1) ? (w % a.eq_data_len) : 0;
        const float* __restrict__ eq_data_w = reinterpret_cast<const float*>(a.eq_data) + static_cast<size_t>(eq_d_row) * static_cast<size_t>(a.s0_eq_data);

        for (int ej = 0; ej < a.neq_jnt; ++ej) {{
            const int eqid = eq_jnt_adr[ej];
            if (eq_act_w[eqid] == 0) continue;
            const int efcid = nefc;
            ++ne;
            ++nefc;
            if (efcid >= njmax) continue;

            const int jntid_1 = eq_obj1id[eqid];
            const int jntid_2 = eq_obj2id[eqid];
            const int dofadr1 = jnt_dofadr[jntid_1];
            const int qposadr1 = jnt_qposadr[jntid_1];
            const float* __restrict__ d12 = eq_data_w + eqid * 12;

            int dofadr2 = -1;
            float deriv_2 = 0.0f;
            float pos, Jqvel, invweight;
            if (jntid_2 > -1) {{
                const int qposadr2 = jnt_qposadr[jntid_2];
                dofadr2 = jnt_dofadr[jntid_2];
                const float dif = qpos_w[qposadr2] - qpos0_w[qposadr2];
                const float rhs = d12[0] + dif * (d12[1] + dif * (d12[2] + dif * (d12[3] + dif * d12[4])));
                deriv_2 = d12[1] + dif * (2.0f * d12[2] + dif * (3.0f * d12[3] + dif * 4.0f * d12[4]));
                pos = qpos_w[qposadr1] - qpos0_w[qposadr1] - rhs;
                Jqvel = qvel_w[dofadr1] - qvel_w[dofadr2] * deriv_2;
                invweight = invw_w[dofadr1] + invw_w[dofadr2];
            }} else {{
                pos = qpos_w[qposadr1] - qpos0_w[qposadr1] - d12[0];
                Jqvel = qvel_w[dofadr1];
                invweight = invw_w[dofadr1];
            }}

            float* __restrict__ row_J = efc_J_w + static_cast<size_t>(efcid) * static_cast<size_t>(a.s1_J);
            for (int c = 0; c < nv; ++c) {{
                row_J[c] = 0.0f;
            }}
            row_J[dofadr1] = 1.0f;
            if (jntid_2 > -1) row_J[dofadr2] = -deriv_2;

            float kk, bb, imp;
            _kbimp_nc(
                a.opt_disableflags, timestep,
                eq_sr_w[eqid * 2 + 0], eq_sr_w[eqid * 2 + 1],
                eq_si_w[eqid * 5 + 0], eq_si_w[eqid * 5 + 1], eq_si_w[eqid * 5 + 2], eq_si_w[eqid * 5 + 3], eq_si_w[eqid * 5 + 4],
                pos, kk, bb, imp
            );
            efc_D_w[efcid] = 1.0f / fmaxf(invweight * (1.0f - imp) / imp, 1.0e-15f);
            efc_aref_w[efcid] = -kk * imp * pos - bb * Jqvel;
            efc_vel_w[efcid] = Jqvel;
            efc_pos_w[efcid] = pos;
            efc_margin_w[efcid] = 0.0f;
            efc_floss_w[efcid] = 0.0f;
            efc_type_w[efcid] = {ct_eq};
            efc_id_w[efcid] = eqid;
        }}
    }}

    // 2. Dense _friction_dof
    if constexpr ({1 if has_fric else 0}) {{
        const int dof_sr_row = (a.dof_sr_len > 1) ? (w % a.dof_sr_len) : 0;
        const float* __restrict__ dof_sr_w = reinterpret_cast<const float*>(a.dof_solref) + static_cast<size_t>(dof_sr_row) * static_cast<size_t>(a.s0_dof_sr);
        const int dof_si_row = (a.dof_si_len > 1) ? (w % a.dof_si_len) : 0;
        const float* __restrict__ dof_si_w = reinterpret_cast<const float*>(a.dof_solimp) + static_cast<size_t>(dof_si_row) * static_cast<size_t>(a.s0_dof_si);
        const int dof_fl_row = (a.dof_fl_len > 1) ? (w % a.dof_fl_len) : 0;
        const float* __restrict__ dof_fl_w = reinterpret_cast<const float*>(a.dof_frictionloss) + static_cast<size_t>(dof_fl_row) * static_cast<size_t>(a.s0_dof_fl);
        int* __restrict__ dof_fadr_w = reinterpret_cast<int*>(a.dof_frictionadr_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_dof_fadr);

        for (int dofid = 0; dofid < nv; ++dofid) {{
            const float floss = dof_fl_w[dofid];
            if (floss <= 0.0f) {{
                dof_fadr_w[dofid] = -1;
                continue;
            }}
            const int efcid = nefc;
            ++nf;
            ++nefc;
            if (efcid >= njmax) {{
                dof_fadr_w[dofid] = -1;
                continue;
            }}
            dof_fadr_w[dofid] = efcid;
            const float Jqvel = qvel_w[dofid];
            const float invw = invw_w[dofid];
            float kk, bb, imp;
            _kbimp_nc(
                a.opt_disableflags, timestep,
                dof_sr_w[dofid * 2 + 0], dof_sr_w[dofid * 2 + 1],
                dof_si_w[dofid * 5 + 0], dof_si_w[dofid * 5 + 1], dof_si_w[dofid * 5 + 2], dof_si_w[dofid * 5 + 3], dof_si_w[dofid * 5 + 4],
                0.0f, kk, bb, imp
            );
            efc_D_w[efcid] = 1.0f / fmaxf(invw * (1.0f - imp) / imp, 1.0e-15f);
            efc_aref_w[efcid] = -bb * Jqvel;
            efc_vel_w[efcid] = Jqvel;
            efc_pos_w[efcid] = 0.0f;
            efc_margin_w[efcid] = 0.0f;
            efc_floss_w[efcid] = floss;
            efc_type_w[efcid] = {ct_fric};
            efc_id_w[efcid] = dofid;
            float* __restrict__ row_J = efc_J_w + static_cast<size_t>(efcid) * static_cast<size_t>(a.s1_J);
            for (int c = 0; c < nv; ++c) {{
                row_J[c] = 0.0f;
            }}
            row_J[dofid] = 1.0f;
        }}
    }}

    // 3. Dense _limit_slide_hinge
    if constexpr ({1 if has_lim else 0}) {{
        const float* __restrict__ qpos_w = reinterpret_cast<const float*>(a.qpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qpos);
        const int* __restrict__ jnt_qposadr = reinterpret_cast<const int*>(a.jnt_qposadr);
        const int* __restrict__ jnt_dofadr = reinterpret_cast<const int*>(a.jnt_dofadr);
        const int* __restrict__ lim_adr = reinterpret_cast<const int*>(a.jnt_lim_sh_adr);
        const int jnt_sr_row = (a.jnt_sr_len > 1) ? (w % a.jnt_sr_len) : 0;
        const float* __restrict__ jnt_sr_w = reinterpret_cast<const float*>(a.jnt_solref) + static_cast<size_t>(jnt_sr_row) * static_cast<size_t>(a.s0_jnt_sr);
        const int jnt_si_row = (a.jnt_si_len > 1) ? (w % a.jnt_si_len) : 0;
        const float* __restrict__ jnt_si_w = reinterpret_cast<const float*>(a.jnt_solimp) + static_cast<size_t>(jnt_si_row) * static_cast<size_t>(a.s0_jnt_si);
        const int jnt_rng_row = (a.jnt_rng_len > 1) ? (w % a.jnt_rng_len) : 0;
        const float* __restrict__ jnt_rng_w = reinterpret_cast<const float*>(a.jnt_range) + static_cast<size_t>(jnt_rng_row) * static_cast<size_t>(a.s0_jnt_rng);
        const int jnt_mrg_row = (a.jnt_mrg_len > 1) ? (w % a.jnt_mrg_len) : 0;
        const float* __restrict__ jnt_mrg_w = reinterpret_cast<const float*>(a.jnt_margin) + static_cast<size_t>(jnt_mrg_row) * static_cast<size_t>(a.s0_jnt_mrg);

        for (int idx = 0; idx < a.nlim_sh; ++idx) {{
            const int jntid = lim_adr[idx];
            const float r0 = jnt_rng_w[jntid * 2 + 0];
            const float r1 = jnt_rng_w[jntid * 2 + 1];
            const float qp = qpos_w[jnt_qposadr[jntid]];
            const float jntmargin = jnt_mrg_w[jntid];
            const float dist_min = qp - r0;
            const float dist_max = r1 - qp;
            const bool lower = (dist_min < jntmargin);
            const bool upper = (dist_max < jntmargin);
            const int nrow = (lower ? 1 : 0) + (upper ? 1 : 0);
            if (nrow == 0) continue;

            const int dofadr = jnt_dofadr[jntid];
            const int efcadr = nefc;
            nl += nrow;
            nefc += nrow;
            if (efcadr >= njmax) continue;

            const int act_nrow = (nrow < njmax - efcadr) ? nrow : (njmax - efcadr);
            for (int k = 0; k < act_nrow; ++k) {{
                const int efcid = efcadr + k;
                const float Jval = (lower && k == 0) ? 1.0f : -1.0f;
                float* __restrict__ row_J = efc_J_w + static_cast<size_t>(efcid) * static_cast<size_t>(a.s1_J);
                for (int c = 0; c < nv; ++c) {{
                    row_J[c] = 0.0f;
                }}
                row_J[dofadr] = Jval;

                const float pos = ((lower && k == 0) ? dist_min : dist_max) - jntmargin;
                const float Jqvel = Jval * qvel_w[dofadr];
                const float invw = invw_w[dofadr];
                float kk, bb, imp;
                _kbimp_nc(
                    a.opt_disableflags, timestep,
                    jnt_sr_w[jntid * 2 + 0], jnt_sr_w[jntid * 2 + 1],
                    jnt_si_w[jntid * 5 + 0], jnt_si_w[jntid * 5 + 1], jnt_si_w[jntid * 5 + 2], jnt_si_w[jntid * 5 + 3], jnt_si_w[jntid * 5 + 4],
                    pos, kk, bb, imp
                );
                efc_D_w[efcid] = 1.0f / fmaxf(invw * (1.0f - imp) / imp, 1.0e-15f);
                efc_aref_w[efcid] = -kk * imp * pos - bb * Jqvel;
                efc_vel_w[efcid] = Jqvel;
                efc_pos_w[efcid] = pos + jntmargin;
                efc_margin_w[efcid] = jntmargin;
                efc_floss_w[efcid] = 0.0f;
                efc_type_w[efcid] = {ct_lim};
                efc_id_w[efcid] = jntid;
            }}
        }}
    }}

    reinterpret_cast<int*>(a.ne_out)[w] = ne;
    reinterpret_cast<int*>(a.nf_out)[w] = nf;
    reinterpret_cast<int*>(a.nl_out)[w] = nl;
    reinterpret_cast<int*>(a.nefc_out)[w] = nefc;
    reinterpret_cast<int*>(a.jtdaj_nblock_out)[w] = 0;
    reinterpret_cast<int*>(a.efc_nnz_out)[w] = 0;
}}
"""
        src = src[:src.index('extern "C"')] + body_src
    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_fused_nc_efc_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_NONCONTACT_EFC_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass19_dense_noncontact_efc_fusion(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 19: Fuse _zero_constraint_counts + dense {_equality_joint, _friction_dof, _limit_slide_hinge}."""
    if not parent_graph or os.environ.get("WARP_HIP_DENSE_NC_EFC_FUSION", "1") == "0":
        return 0
    if not _ZERO_EFC_COUNTS_REGISTRY:
        return 0
    if not (_EQ_JOINT_DENSE_REGISTRY or _FRIC_DOF_DENSE_REGISTRY or _LIM_SH_DENSE_REGISTRY):
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    p_fwd, p_rev = _build_adj(p_edges)
    _TRANSPARENT = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD)

    def _next_kernel(node: int) -> _KernelNodeInfo | None:
        cur = node
        visited = {cur}
        for _ in range(8):
            succs = p_fwd.get(cur, ())
            if len(succs) != 1:
                return None
            nxt = succs[0]
            if nxt in visited or len(p_rev.get(nxt, ())) != 1:
                return None
            visited.add(nxt)
            if nxt in p_kernels:
                return p_kernels[nxt]
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt))) in _TRANSPARENT:
                cur = nxt
                continue
            return None
        return None

    fused = 0
    used_nodes: set[int] = set()

    for z_node, z_info in p_kernels.items():
        if z_node in used_nodes or z_info.func not in _ZERO_EFC_COUNTS_REGISTRY:
            continue
        z_bounds = _read_launch_bounds(z_info.kernel_params, 1)
        if z_bounds is None:
            continue
        nworld = int(z_bounds.shape[0])
        if nworld <= 0:
            continue

        # Walk forward collecting consecutive dense {eq_joint, fric_dof, lim_sh} in order
        eq_info: _KernelNodeInfo | None = None
        fric_info: _KernelNodeInfo | None = None
        lim_info: _KernelNodeInfo | None = None
        chain_nodes: list[int] = []
        cur_node = z_node
        stage = 0  # 0: expect eq/fric/lim, 1: after eq, 2: after fric, 3: after lim
        while stage < 3:
            nxt = _next_kernel(cur_node)
            if nxt is None or nxt.node in used_nodes:
                break
            if stage < 1 and nxt.func in _EQ_JOINT_DENSE_REGISTRY:
                eq_info = nxt
                chain_nodes.append(nxt.node)
                cur_node = nxt.node
                stage = 1
            elif stage < 2 and nxt.func in _FRIC_DOF_DENSE_REGISTRY:
                fric_info = nxt
                chain_nodes.append(nxt.node)
                cur_node = nxt.node
                stage = 2
            elif stage < 3 and nxt.func in _LIM_SH_DENSE_REGISTRY:
                lim_info = nxt
                chain_nodes.append(nxt.node)
                cur_node = nxt.node
                stage = 3
            else:
                break

        if not chain_nodes:
            continue

        def _rd(ki, idx):
            return _read_array_desc(ki.kernel_params, idx)

        # Read zero_constraint_counts descriptors
        z_ne = _rd(z_info, 0)
        z_nf = _rd(z_info, 1)
        z_nl = _rd(z_info, 2)
        z_nefc = _rd(z_info, 3)
        z_nb = _rd(z_info, 4)
        z_nnz = _rd(z_info, 5)
        if any(d is None or not d.data for d in (z_ne, z_nf, z_nl, z_nefc, z_nb, z_nnz)):
            continue

        # Validate common scalars/arrays across matched stages
        nv = None
        njmax = None
        dflags = None
        refsafe_bit = None
        ts_d = invw_d = qpos_d = qvel_d = jqpos_d = jdof_d = None
        etype_d = eid_d = eJ_d = epos_d = emrg_d = eD_d = evel_d = earef_d = efl_d = None

        ok = True
        neq_jnt = 0
        nlim_sh = 0
        ct_eq = ct_fric = ct_lim = 0

        def _check_common(c_nv, c_njmax, c_dflags, c_rs, c_ts, c_invw, c_qvel, c_nefc, c_et, c_ei, c_eJ, c_ep, c_em, c_eD, c_ev, c_ea, c_ef):
            nonlocal nv, njmax, dflags, refsafe_bit, ts_d, invw_d, qvel_d, etype_d, eid_d, eJ_d, epos_d, emrg_d, eD_d, evel_d, earef_d, efl_d
            if any(x is None for x in (c_nv, c_njmax, c_dflags)) or any(x is None or not x.data for x in (c_ts, c_invw, c_qvel, c_nefc, c_et, c_ei, c_eJ, c_ep, c_em, c_eD, c_ev, c_ea, c_ef)):
                return False
            if c_nv <= 0 or c_nv > 64 or c_njmax <= 0:
                return False
            if c_nefc.data != z_nefc.data:
                return False
            if nv is None:
                nv, njmax, dflags, refsafe_bit = c_nv, c_njmax, c_dflags, c_rs
                ts_d, invw_d, qvel_d = c_ts, c_invw, c_qvel
                etype_d, eid_d, eJ_d, epos_d, emrg_d, eD_d, evel_d, earef_d, efl_d = c_et, c_ei, c_eJ, c_ep, c_em, c_eD, c_ev, c_ea, c_ef
            else:
                if (c_nv, c_njmax, c_dflags, c_rs) != (nv, njmax, dflags, refsafe_bit):
                    return False
                if (c_ts.data, c_invw.data, c_qvel.data, c_et.data, c_ei.data, c_eJ.data, c_ep.data, c_em.data, c_eD.data, c_ev.data, c_ea.data, c_ef.data) != (
                    ts_d.data, invw_d.data, qvel_d.data, etype_d.data, eid_d.data, eJ_d.data, epos_d.data, emrg_d.data, eD_d.data, evel_d.data, earef_d.data, efl_d.data
                ):
                    return False
            return True

        # Stage-specific descriptors
        qpos0_d = eq_o1 = eq_o2 = eq_sr = eq_si = eq_da = eq_adr = eq_act = None
        dof_sr = dof_si = dof_fl = dof_fadr = None
        jnt_sr = jnt_si = jnt_rng = jnt_mrg = lim_adr = None

        if eq_info is not None:
            em = _EQ_JOINT_DENSE_REGISTRY[eq_info.func]
            eb = _read_launch_bounds(eq_info.kernel_params, 2)
            if eb is None or int(eb.shape[0]) != nworld or int(eb.shape[1]) <= 0:
                ok = False
            else:
                neq_jnt = int(eb.shape[1])
                ct_eq = em["ct_equality"]
                c_ne = _rd(eq_info, 18)
                qpos0_d, jqpos_d, jdof_d = _rd(eq_info, 3), _rd(eq_info, 4), _rd(eq_info, 5)
                eq_o1, eq_o2, eq_sr, eq_si, eq_da, eq_adr = _rd(eq_info, 7), _rd(eq_info, 8), _rd(eq_info, 9), _rd(eq_info, 10), _rd(eq_info, 11), _rd(eq_info, 12)
                qpos_d, eq_act = _rd(eq_info, 13), _rd(eq_info, 15)
                if (
                    c_ne is None
                    or c_ne.data != z_ne.data
                    or any(d is None or not d.data for d in (qpos0_d, jqpos_d, jdof_d, eq_o1, eq_o2, eq_sr, eq_si, eq_da, eq_adr, qpos_d, eq_act))
                    or not _check_common(
                        _read_scalar_i32(eq_info.kernel_params, 0),
                        _read_scalar_i32(eq_info.kernel_params, 16),
                        _read_scalar_i32(eq_info.kernel_params, 2),
                        em["refsafe_bit"],
                        _rd(eq_info, 1), _rd(eq_info, 6), _rd(eq_info, 14), _rd(eq_info, 19),
                        _rd(eq_info, 20), _rd(eq_info, 21), _rd(eq_info, 28), _rd(eq_info, 29),
                        _rd(eq_info, 30), _rd(eq_info, 31), _rd(eq_info, 32), _rd(eq_info, 33), _rd(eq_info, 34),
                    )
                ):
                    ok = False

        if ok and fric_info is not None:
            fm = _FRIC_DOF_DENSE_REGISTRY[fric_info.func]
            fb = _read_launch_bounds(fric_info.kernel_params, 2)
            c_nv_f = _read_scalar_i32(fric_info.kernel_params, 0)
            if fb is None or int(fb.shape[0]) != nworld or c_nv_f is None or int(fb.shape[1]) != c_nv_f:
                ok = False
            else:
                ct_fric = fm["ct_fric_dof"]
                c_nf = _rd(fric_info, 10)
                dof_sr, dof_si, dof_fl, dof_fadr = _rd(fric_info, 3), _rd(fric_info, 4), _rd(fric_info, 5), _rd(fric_info, 24)
                if (
                    c_nf is None
                    or c_nf.data != z_nf.data
                    or any(d is None or not d.data for d in (dof_sr, dof_si, dof_fl, dof_fadr))
                    or not _check_common(
                        c_nv_f,
                        _read_scalar_i32(fric_info.kernel_params, 8),
                        _read_scalar_i32(fric_info.kernel_params, 2),
                        fm["refsafe_bit"],
                        _rd(fric_info, 1), _rd(fric_info, 6), _rd(fric_info, 7), _rd(fric_info, 11),
                        _rd(fric_info, 12), _rd(fric_info, 13), _rd(fric_info, 17), _rd(fric_info, 18),
                        _rd(fric_info, 19), _rd(fric_info, 20), _rd(fric_info, 21), _rd(fric_info, 22), _rd(fric_info, 23),
                    )
                ):
                    ok = False

        if ok and lim_info is not None:
            lm = _LIM_SH_DENSE_REGISTRY[lim_info.func]
            lb = _read_launch_bounds(lim_info.kernel_params, 2)
            if lb is None or int(lb.shape[0]) != nworld or int(lb.shape[1]) <= 0:
                ok = False
            else:
                nlim_sh = int(lb.shape[1])
                ct_lim = lm["ct_lim_jnt"]
                c_nl = _rd(lim_info, 15)
                l_jqpos, l_jdof = _rd(lim_info, 3), _rd(lim_info, 4)
                jnt_sr, jnt_si, jnt_rng, jnt_mrg, lim_adr = _rd(lim_info, 5), _rd(lim_info, 6), _rd(lim_info, 7), _rd(lim_info, 8), _rd(lim_info, 10)
                l_qpos = _rd(lim_info, 11)
                if (
                    c_nl is None
                    or c_nl.data != z_nl.data
                    or any(d is None or not d.data for d in (l_jqpos, l_jdof, jnt_sr, jnt_si, jnt_rng, jnt_mrg, lim_adr, l_qpos))
                    or (qpos_d is not None and l_qpos.data != qpos_d.data)
                    or (jqpos_d is not None and l_jqpos.data != jqpos_d.data)
                    or (jdof_d is not None and l_jdof.data != jdof_d.data)
                    or not _check_common(
                        _read_scalar_i32(lim_info.kernel_params, 0),
                        _read_scalar_i32(lim_info.kernel_params, 13),
                        _read_scalar_i32(lim_info.kernel_params, 2),
                        lm["refsafe_bit"],
                        _rd(lim_info, 1), _rd(lim_info, 9), _rd(lim_info, 12), _rd(lim_info, 16),
                        _rd(lim_info, 17), _rd(lim_info, 18), _rd(lim_info, 25), _rd(lim_info, 26),
                        _rd(lim_info, 27), _rd(lim_info, 28), _rd(lim_info, 29), _rd(lim_info, 30), _rd(lim_info, 31),
                    )
                ):
                    ok = False
                else:
                    qpos_d = l_qpos
                    jqpos_d = l_jqpos
                    jdof_d = l_jdof

        if not ok or nv is None or eJ_d is None:
            continue

        # Check contiguous innermost dimension for all arrays
        if eJ_d.strides[2] != 4:
            continue

        one_thread = int(nv) <= 16 and int(nlim_sh) <= 16 and int(neq_jnt) <= 16 and nworld >= 4096
        fn_ptr = _compile_fused_dense_noncontact_efc(
            device, runtime,
            eq_info is not None, fric_info is not None, lim_info is not None,
            ct_eq, ct_fric, ct_lim, int(refsafe_bit),
            one_thread_per_world=one_thread,
        )
        if not fn_ptr:
            continue

        args_obj = _DenseNonContactEfcArgs(
            nworld=nworld,
            nv=int(nv),
            njmax=int(njmax),
            opt_disableflags=int(dflags),
            neq_jnt=neq_jnt,
            nlim_sh=nlim_sh,
            ts_len=int(ts_d.shape[0]),
            invw_len=int(invw_d.shape[0]),
            opt_timestep=int(ts_d.data),
            dof_invweight0=int(invw_d.data),
            qpos_in=int(qpos_d.data) if qpos_d is not None else 0,
            qvel_in=int(qvel_d.data),
            jnt_qposadr=int(jqpos_d.data) if jqpos_d is not None else 0,
            jnt_dofadr=int(jdof_d.data) if jdof_d is not None else 0,
            ne_out=int(z_ne.data),
            nf_out=int(z_nf.data),
            nl_out=int(z_nl.data),
            nefc_out=int(z_nefc.data),
            jtdaj_nblock_out=int(z_nb.data),
            efc_nnz_out=int(z_nnz.data),
            efc_type_out=int(etype_d.data),
            efc_id_out=int(eid_d.data),
            efc_J_out=int(eJ_d.data),
            efc_pos_out=int(epos_d.data),
            efc_margin_out=int(emrg_d.data),
            efc_D_out=int(eD_d.data),
            efc_vel_out=int(evel_d.data),
            efc_aref_out=int(earef_d.data),
            efc_floss_out=int(efl_d.data),
            qpos0=int(qpos0_d.data) if qpos0_d is not None else 0,
            eq_obj1id=int(eq_o1.data) if eq_o1 is not None else 0,
            eq_obj2id=int(eq_o2.data) if eq_o2 is not None else 0,
            eq_solref=int(eq_sr.data) if eq_sr is not None else 0,
            eq_solimp=int(eq_si.data) if eq_si is not None else 0,
            eq_data=int(eq_da.data) if eq_da is not None else 0,
            eq_jnt_adr=int(eq_adr.data) if eq_adr is not None else 0,
            eq_active_in=int(eq_act.data) if eq_act is not None else 0,
            dof_solref=int(dof_sr.data) if dof_sr is not None else 0,
            dof_solimp=int(dof_si.data) if dof_si is not None else 0,
            dof_frictionloss=int(dof_fl.data) if dof_fl is not None else 0,
            dof_frictionadr_out=int(dof_fadr.data) if dof_fadr is not None else 0,
            jnt_solref=int(jnt_sr.data) if jnt_sr is not None else 0,
            jnt_solimp=int(jnt_si.data) if jnt_si is not None else 0,
            jnt_range=int(jnt_rng.data) if jnt_rng is not None else 0,
            jnt_margin=int(jnt_mrg.data) if jnt_mrg is not None else 0,
            jnt_lim_sh_adr=int(lim_adr.data) if lim_adr is not None else 0,
            s0_invw=int(invw_d.strides[0]) // 4,
            s0_qpos=(int(qpos_d.strides[0]) // 4) if qpos_d is not None else 0,
            s0_qvel=int(qvel_d.strides[0]) // 4,
            s0_etype=int(etype_d.strides[0]) // 4,
            s0_eid=int(eid_d.strides[0]) // 4,
            s0_J=int(eJ_d.strides[0]) // 4,
            s1_J=int(eJ_d.strides[1]) // 4,
            s0_epos=int(epos_d.strides[0]) // 4,
            s0_emargin=int(emrg_d.strides[0]) // 4,
            s0_eD=int(eD_d.strides[0]) // 4,
            s0_evel=int(evel_d.strides[0]) // 4,
            s0_earef=int(earef_d.strides[0]) // 4,
            s0_efloss=int(efl_d.strides[0]) // 4,
            qpos0_len=int(qpos0_d.shape[0]) if qpos0_d is not None else 0,
            s0_qpos0=(int(qpos0_d.strides[0]) // 4) if qpos0_d is not None else 0,
            eq_sr_len=int(eq_sr.shape[0]) if eq_sr is not None else 0,
            s0_eq_sr=(int(eq_sr.strides[0]) // 4) if eq_sr is not None else 0,
            eq_si_len=int(eq_si.shape[0]) if eq_si is not None else 0,
            s0_eq_si=(int(eq_si.strides[0]) // 4) if eq_si is not None else 0,
            eq_data_len=int(eq_da.shape[0]) if eq_da is not None else 0,
            s0_eq_data=(int(eq_da.strides[0]) // 4) if eq_da is not None else 0,
            s0_eq_act=int(eq_act.strides[0]) if eq_act is not None else 0,
            dof_sr_len=int(dof_sr.shape[0]) if dof_sr is not None else 0,
            s0_dof_sr=(int(dof_sr.strides[0]) // 4) if dof_sr is not None else 0,
            dof_si_len=int(dof_si.shape[0]) if dof_si is not None else 0,
            s0_dof_si=(int(dof_si.strides[0]) // 4) if dof_si is not None else 0,
            dof_fl_len=int(dof_fl.shape[0]) if dof_fl is not None else 0,
            s0_dof_fl=(int(dof_fl.strides[0]) // 4) if dof_fl is not None else 0,
            s0_dof_fadr=(int(dof_fadr.strides[0]) // 4) if dof_fadr is not None else 0,
            jnt_sr_len=int(jnt_sr.shape[0]) if jnt_sr is not None else 0,
            s0_jnt_sr=(int(jnt_sr.strides[0]) // 4) if jnt_sr is not None else 0,
            jnt_si_len=int(jnt_si.shape[0]) if jnt_si is not None else 0,
            s0_jnt_si=(int(jnt_si.strides[0]) // 4) if jnt_si is not None else 0,
            jnt_rng_len=int(jnt_rng.shape[0]) if jnt_rng is not None else 0,
            s0_jnt_rng=(int(jnt_rng.strides[0]) // 4) if jnt_rng is not None else 0,
            jnt_mrg_len=int(jnt_mrg.shape[0]) if jnt_mrg is not None else 0,
            s0_jnt_mrg=(int(jnt_mrg.strides[0]) // 4) if jnt_mrg is not None else 0,
            pad0=0,
        )

        args_size = ctypes.sizeof(_DenseNonContactEfcArgs)
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

        if one_thread:
            new_grid = ((nworld + 255) // 256, 1, 1)
            new_blk = (256, 1, 1)
        else:
            new_grid = ((nworld + 3) // 4, 1, 1)
            new_blk = (128, 1, 1)
        if _set_kernel_node_info(core, z_node, fn_ptr, new_grid, new_blk, 0, int(host_buf), ok_ret):
            for cn in chain_nodes:
                core.wp_hip_graph_bypass_and_destroy_node(
                    ctypes.c_void_p(parent_graph), ctypes.c_void_p(cn)
                )
                used_nodes.add(cn)
            used_nodes.add(z_node)
            fused += 1

    return fused


def _append_kinematics2_tags(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match _compute_body_inertial_frames, _geom_local_to_global, _site_local_to_global for Pass 20."""
    from warp._src.types import array, float32, int32, matches_array_class, type_is_quaternion, type_is_vector, type_length, type_scalar_type  # noqa: PLC0415

    if adj.kernel_dim != 2:
        return

    def _is_2d_vec3(t) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_vector(t.dtype)
            and type_length(t.dtype) == 3
            and type_scalar_type(t.dtype) == float32
        )

    def _is_2d_quat(t) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_quaternion(t.dtype)
            and type_scalar_type(t.dtype) == float32
        )

    def _is_1d_i32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 1 and t.dtype == int32)

    if "rot_vec_quat" not in forward_body or "mul_quat" not in forward_body:
        return

    # 1. _compute_body_inertial_frames: 6 args = (vec3, quat, vec3, quat, vec3, quat)
    if (
        len(adj.args) == 6
        and _is_2d_vec3(adj.args[0].type)
        and _is_2d_quat(adj.args[1].type)
        and _is_2d_vec3(adj.args[2].type)
        and _is_2d_quat(adj.args[3].type)
        and _is_2d_vec3(adj.args[4].type)
        and _is_2d_quat(adj.args[5].type)
    ):
        writes_out.extend([_RW_TAG_KIN2_BODY, 1, 6])
        return

    # 2. _geom_local_to_global: 10 args = (4x 1D i32, vec3, quat, vec3, quat, vec3, quat)
    if (
        len(adj.args) == 10
        and all(_is_1d_i32(adj.args[k].type) for k in range(4))
        and _is_2d_vec3(adj.args[4].type)
        and _is_2d_quat(adj.args[5].type)
        and _is_2d_vec3(adj.args[6].type)
        and _is_2d_quat(adj.args[7].type)
        and _is_2d_vec3(adj.args[8].type)
        and _is_2d_quat(adj.args[9].type)
    ):
        writes_out.extend([_RW_TAG_KIN2_GEOM, 1, 10])
        return

    # 3. _site_local_to_global: 7 args = (1x 1D i32, vec3, quat, vec3, quat, vec3, quat)
    if (
        len(adj.args) == 7
        and _is_1d_i32(adj.args[0].type)
        and _is_2d_vec3(adj.args[1].type)
        and _is_2d_quat(adj.args[2].type)
        and _is_2d_vec3(adj.args[3].type)
        and _is_2d_quat(adj.args[4].type)
        and _is_2d_vec3(adj.args[5].type)
        and _is_2d_quat(adj.args[6].type)
    ):
        writes_out.extend([_RW_TAG_KIN2_SITE, 1, 7])
        return


class _Kinematics2Args(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("nbody", ctypes.c_int32),
        ("ngeom", ctypes.c_int32),
        ("nsite", ctypes.c_int32),
        # Shared body pose inputs
        ("xpos_in", ctypes.c_uint64),
        ("xquat_in", ctypes.c_uint64),
        # Body inertial frames
        ("body_ipos", ctypes.c_uint64),
        ("body_iquat", ctypes.c_uint64),
        ("xipos_out", ctypes.c_uint64),
        ("xiquat_out", ctypes.c_uint64),
        # Geom local-to-global
        ("body_rootid", ctypes.c_uint64),
        ("body_weldid", ctypes.c_uint64),
        ("body_mocapid", ctypes.c_uint64),
        ("geom_bodyid", ctypes.c_uint64),
        ("geom_pos", ctypes.c_uint64),
        ("geom_quat", ctypes.c_uint64),
        ("geom_xpos_out", ctypes.c_uint64),
        ("geom_xquat_out", ctypes.c_uint64),
        # Site local-to-global
        ("site_bodyid", ctypes.c_uint64),
        ("site_pos", ctypes.c_uint64),
        ("site_quat", ctypes.c_uint64),
        ("site_xpos_out", ctypes.c_uint64),
        ("site_xquat_out", ctypes.c_uint64),
        # Strides (in float elements) & lengths
        ("s0_xpos", ctypes.c_int32),
        ("s0_xquat", ctypes.c_int32),
        ("bipos_len", ctypes.c_int32),
        ("s0_bipos", ctypes.c_int32),
        ("biquat_len", ctypes.c_int32),
        ("s0_biquat", ctypes.c_int32),
        ("s0_xipos", ctypes.c_int32),
        ("s0_xiquat", ctypes.c_int32),
        ("gpos_len", ctypes.c_int32),
        ("s0_gpos", ctypes.c_int32),
        ("gquat_len", ctypes.c_int32),
        ("s0_gquat", ctypes.c_int32),
        ("s0_gxpos", ctypes.c_int32),
        ("s0_gxquat", ctypes.c_int32),
        ("spos_len", ctypes.c_int32),
        ("s0_spos", ctypes.c_int32),
        ("squat_len", ctypes.c_int32),
        ("s0_squat", ctypes.c_int32),
        ("s0_sxpos", ctypes.c_int32),
        ("s0_sxquat", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


def _compile_fused_kinematics2(device, runtime, has_site: bool, wave32_packed: bool = False) -> int | None:
    """Compile and cache fused block-per-world (or 4-worlds/block wave32-packed) LDS kinematics2 kernel."""
    key = (device.ordinal, has_site, wave32_packed)
    cached = _FUSED_KIN2_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    cache_dir = wp.config.kernel_cache_dir
    if not cache_dir:
        return None

    kernel_name = f"hip_fused_kinematics2_{int(has_site)}_{'w32' if wave32_packed else 'b64'}"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct Kinematics2Args {{
    int nworld, nbody, ngeom, nsite;
    uint64_t xpos_in, xquat_in;
    uint64_t body_ipos, body_iquat, xipos_out, xiquat_out;
    uint64_t body_rootid, body_weldid, body_mocapid, geom_bodyid, geom_pos, geom_quat, geom_xpos_out, geom_xquat_out;
    uint64_t site_bodyid, site_pos, site_quat, site_xpos_out, site_xquat_out;
    int s0_xpos, s0_xquat;
    int bipos_len, s0_bipos, biquat_len, s0_biquat, s0_xipos, s0_xiquat;
    int gpos_len, s0_gpos, gquat_len, s0_gquat, s0_gxpos, s0_gxquat;
    int spos_len, s0_spos, squat_len, s0_squat, s0_sxpos, s0_sxquat;
    int pad0;
}};

__device__ __forceinline__ void _xform_local_to_global(
    float px, float py, float pz,
    float q0, float q1, float q2, float q3,
    float lx, float ly, float lz,
    float lq0, float lq1, float lq2, float lq3,
    float& ox, float& oy, float& oz,
    float4& oq
) {{
    const float dot_uv = q1 * lx + q2 * ly + q3 * lz;
    const float dot_uu = q1 * q1 + q2 * q2 + q3 * q3;
    const float s2_uu = q0 * q0 - dot_uu;
    const float cx = q2 * lz - q3 * ly;
    const float cy = q3 * lx - q1 * lz;
    const float cz = q1 * ly - q2 * lx;
    ox = px + 2.0f * (dot_uv * q1 + q0 * cx) + s2_uu * lx;
    oy = py + 2.0f * (dot_uv * q2 + q0 * cy) + s2_uu * ly;
    oz = pz + 2.0f * (dot_uv * q3 + q0 * cz) + s2_uu * lz;
    oq = make_float4(
        q0 * lq0 - q1 * lq1 - q2 * lq2 - q3 * lq3,
        q0 * lq1 + q1 * lq0 + q2 * lq3 - q3 * lq2,
        q0 * lq2 - q1 * lq3 + q2 * lq0 + q3 * lq1,
        q0 * lq3 + q1 * lq2 - q2 * lq1 + q3 * lq0
    );
}}

extern "C" __launch_bounds__(64) __global__ void {kernel_name}(Kinematics2Args a)
{{
    const int w = static_cast<int>(blockIdx.x);
    if (w >= a.nworld) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nbody = a.nbody;

    extern __shared__ float smem[];
    float* __restrict__ s_xpos = smem;
    float4* __restrict__ s_xquat = reinterpret_cast<float4*>(smem + ((nbody * 3 + 3) & ~3));
    uint8_t* __restrict__ s_static = reinterpret_cast<uint8_t*>(s_xquat + nbody);

    const float* __restrict__ xpos_w = reinterpret_cast<const float*>(a.xpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xpos);
    const float* __restrict__ xquat_w = reinterpret_cast<const float*>(a.xquat_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xquat);
    const int bipos_row = (a.bipos_len > 1) ? (w % a.bipos_len) : 0;
    const float* __restrict__ bipos_w = reinterpret_cast<const float*>(a.body_ipos) + static_cast<size_t>(bipos_row) * static_cast<size_t>(a.s0_bipos);
    const int biquat_row = (a.biquat_len > 1) ? (w % a.biquat_len) : 0;
    const float* __restrict__ biquat_w = reinterpret_cast<const float*>(a.body_iquat) + static_cast<size_t>(biquat_row) * static_cast<size_t>(a.s0_biquat);
    float* __restrict__ xipos_w = reinterpret_cast<float*>(a.xipos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xipos);
    float* __restrict__ xiquat_w = reinterpret_cast<float*>(a.xiquat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xiquat);

    const int* __restrict__ body_rootid = reinterpret_cast<const int*>(a.body_rootid);
    const int* __restrict__ body_weldid = reinterpret_cast<const int*>(a.body_weldid);
    const int* __restrict__ body_mocapid = reinterpret_cast<const int*>(a.body_mocapid);

    // Phase 1: Load xpos/xquat into LDS + compute body inertial frames + static-body flag
    for (int b = tid; b < nbody; b += 64) {{
        const float px = xpos_w[b * 3 + 0];
        const float py = xpos_w[b * 3 + 1];
        const float pz = xpos_w[b * 3 + 2];
        const float4 xq = reinterpret_cast<const float4*>(xquat_w)[b];
        s_xpos[b * 3 + 0] = px;
        s_xpos[b * 3 + 1] = py;
        s_xpos[b * 3 + 2] = pz;
        s_xquat[b] = xq;
        s_static[b] = (body_weldid[b] == 0 && body_mocapid[body_rootid[b]] == -1) ? 1u : 0u;

        const float lx = bipos_w[b * 3 + 0];
        const float ly = bipos_w[b * 3 + 1];
        const float lz = bipos_w[b * 3 + 2];
        const float4 lq = reinterpret_cast<const float4*>(biquat_w)[b];
        float ox, oy, oz;
        float4 oq;
        _xform_local_to_global(px, py, pz, xq.x, xq.y, xq.z, xq.w, lx, ly, lz, lq.x, lq.y, lq.z, lq.w, ox, oy, oz, oq);
        xipos_w[b * 3 + 0] = ox;
        xipos_w[b * 3 + 1] = oy;
        xipos_w[b * 3 + 2] = oz;
        reinterpret_cast<float4*>(xiquat_w)[b] = oq;
    }}
    __syncthreads();

    // Phase 2+3: Unified geom + site local-to-global (zero tail waste, reading xpos/xquat/static from LDS)
    const int ngeom = a.ngeom;
    const int nsite = {("a.nsite" if has_site else "0")};
    const int total = ngeom + nsite;
    const int* __restrict__ geom_bodyid = reinterpret_cast<const int*>(a.geom_bodyid);
    const int gpos_row = (a.gpos_len > 1) ? (w % a.gpos_len) : 0;
    const float* __restrict__ gpos_w = reinterpret_cast<const float*>(a.geom_pos) + static_cast<size_t>(gpos_row) * static_cast<size_t>(a.s0_gpos);
    const int gquat_row = (a.gquat_len > 1) ? (w % a.gquat_len) : 0;
    const float* __restrict__ gquat_w = reinterpret_cast<const float*>(a.geom_quat) + static_cast<size_t>(gquat_row) * static_cast<size_t>(a.s0_gquat);
    float* __restrict__ gxpos_w = reinterpret_cast<float*>(a.geom_xpos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_gxpos);
    float* __restrict__ gxquat_w = reinterpret_cast<float*>(a.geom_xquat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_gxquat);

    const int* __restrict__ site_bodyid = reinterpret_cast<const int*>(a.site_bodyid);
    const int spos_row = (a.spos_len > 1) ? (w % a.spos_len) : 0;
    const float* __restrict__ spos_w = reinterpret_cast<const float*>(a.site_pos) + static_cast<size_t>(spos_row) * static_cast<size_t>(a.s0_spos);
    const int squat_row = (a.squat_len > 1) ? (w % a.squat_len) : 0;
    const float* __restrict__ squat_w = reinterpret_cast<const float*>(a.site_quat) + static_cast<size_t>(squat_row) * static_cast<size_t>(a.s0_squat);
    float* __restrict__ sxpos_w = reinterpret_cast<float*>(a.site_xpos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_sxpos);
    float* __restrict__ sxquat_w = reinterpret_cast<float*>(a.site_xquat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_sxquat);

    for (int idx = tid; idx < total; idx += 64) {{
        if (!{1 if has_site else 0} || idx < ngeom) {{
            const int g = idx;
            const int b = geom_bodyid[g];
            if (s_static[b]) continue;
            const float px = s_xpos[b * 3 + 0];
            const float py = s_xpos[b * 3 + 1];
            const float pz = s_xpos[b * 3 + 2];
            const float4 xq = s_xquat[b];
            const float lx = gpos_w[g * 3 + 0];
            const float ly = gpos_w[g * 3 + 1];
            const float lz = gpos_w[g * 3 + 2];
            const float4 lq = reinterpret_cast<const float4*>(gquat_w)[g];
            float ox, oy, oz;
            float4 oq;
            _xform_local_to_global(px, py, pz, xq.x, xq.y, xq.z, xq.w, lx, ly, lz, lq.x, lq.y, lq.z, lq.w, ox, oy, oz, oq);
            gxpos_w[g * 3 + 0] = ox;
            gxpos_w[g * 3 + 1] = oy;
            gxpos_w[g * 3 + 2] = oz;
            reinterpret_cast<float4*>(gxquat_w)[g] = oq;
        }} else {{
            const int s = idx - ngeom;
            const int b = site_bodyid[s];
            const float px = s_xpos[b * 3 + 0];
            const float py = s_xpos[b * 3 + 1];
            const float pz = s_xpos[b * 3 + 2];
            const float4 xq = s_xquat[b];
            const float lx = spos_w[s * 3 + 0];
            const float ly = spos_w[s * 3 + 1];
            const float lz = spos_w[s * 3 + 2];
            const float4 lq = reinterpret_cast<const float4*>(squat_w)[s];
            float ox, oy, oz;
            float4 oq;
            _xform_local_to_global(px, py, pz, xq.x, xq.y, xq.z, xq.w, lx, ly, lz, lq.x, lq.y, lq.z, lq.w, ox, oy, oz, oq);
            sxpos_w[s * 3 + 0] = ox;
            sxpos_w[s * 3 + 1] = oy;
            sxpos_w[s * 3 + 2] = oz;
            reinterpret_cast<float4*>(sxquat_w)[s] = oq;
        }}
    }}
}}
"""
    if wave32_packed:
        w32_body = f"""
extern "C" __launch_bounds__(128) __global__ void {kernel_name}(Kinematics2Args a)
{{
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int tid = static_cast<int>(threadIdx.x & 31u);
    const int w = static_cast<int>(blockIdx.x * 4u + wave);
    const bool valid_w = (w < a.nworld);
    const int nbody = a.nbody;

    extern __shared__ float smem[];
    const int pos_floats = (nbody * 3 + 3) & ~3;
    const int per_wave_floats = (pos_floats + nbody * 4 + ((nbody + 3) >> 2) + 3) & ~3;
    float* __restrict__ w_smem = smem + wave * per_wave_floats;
    float* __restrict__ s_xpos = w_smem;
    float4* __restrict__ s_xquat = reinterpret_cast<float4*>(w_smem + pos_floats);
    uint8_t* __restrict__ s_static = reinterpret_cast<uint8_t*>(s_xquat + nbody);

    if (valid_w && tid < nbody) {{
        const float* __restrict__ xpos_w = reinterpret_cast<const float*>(a.xpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xpos);
        const float* __restrict__ xquat_w = reinterpret_cast<const float*>(a.xquat_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xquat);
        const int bipos_row = (a.bipos_len > 1) ? (w % a.bipos_len) : 0;
        const float* __restrict__ bipos_w = reinterpret_cast<const float*>(a.body_ipos) + static_cast<size_t>(bipos_row) * static_cast<size_t>(a.s0_bipos);
        const int biquat_row = (a.biquat_len > 1) ? (w % a.biquat_len) : 0;
        const float* __restrict__ biquat_w = reinterpret_cast<const float*>(a.body_iquat) + static_cast<size_t>(biquat_row) * static_cast<size_t>(a.s0_biquat);
        float* __restrict__ xipos_w = reinterpret_cast<float*>(a.xipos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xipos);
        float* __restrict__ xiquat_w = reinterpret_cast<float*>(a.xiquat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xiquat);

        const int* __restrict__ body_rootid = reinterpret_cast<const int*>(a.body_rootid);
        const int* __restrict__ body_weldid = reinterpret_cast<const int*>(a.body_weldid);
        const int* __restrict__ body_mocapid = reinterpret_cast<const int*>(a.body_mocapid);

        const int b = tid;
        const float px = xpos_w[b * 3 + 0];
        const float py = xpos_w[b * 3 + 1];
        const float pz = xpos_w[b * 3 + 2];
        const float4 xq = reinterpret_cast<const float4*>(xquat_w)[b];
        s_xpos[b * 3 + 0] = px;
        s_xpos[b * 3 + 1] = py;
        s_xpos[b * 3 + 2] = pz;
        s_xquat[b] = xq;
        s_static[b] = (body_weldid[b] == 0 && body_mocapid[body_rootid[b]] == -1) ? 1u : 0u;

        const float lx = bipos_w[b * 3 + 0];
        const float ly = bipos_w[b * 3 + 1];
        const float lz = bipos_w[b * 3 + 2];
        const float4 lq = reinterpret_cast<const float4*>(biquat_w)[b];
        float ox, oy, oz;
        float4 oq;
        _xform_local_to_global(px, py, pz, xq.x, xq.y, xq.z, xq.w, lx, ly, lz, lq.x, lq.y, lq.z, lq.w, ox, oy, oz, oq);
        xipos_w[b * 3 + 0] = ox;
        xipos_w[b * 3 + 1] = oy;
        xipos_w[b * 3 + 2] = oz;
        reinterpret_cast<float4*>(xiquat_w)[b] = oq;
    }}
    __syncthreads();

    const int ngeom = a.ngeom;
    const int nsite = {("a.nsite" if has_site else "0")};
    const int total = ngeom + nsite;
    if (valid_w && tid < total) {{
        if (!{1 if has_site else 0} || tid < ngeom) {{
            const int g = tid;
            const int b = reinterpret_cast<const int*>(a.geom_bodyid)[g];
            if (!s_static[b]) {{
                const int gpos_row = (a.gpos_len > 1) ? (w % a.gpos_len) : 0;
                const float* __restrict__ gpos_w = reinterpret_cast<const float*>(a.geom_pos) + static_cast<size_t>(gpos_row) * static_cast<size_t>(a.s0_gpos);
                const int gquat_row = (a.gquat_len > 1) ? (w % a.gquat_len) : 0;
                const float* __restrict__ gquat_w = reinterpret_cast<const float*>(a.geom_quat) + static_cast<size_t>(gquat_row) * static_cast<size_t>(a.s0_gquat);
                float* __restrict__ gxpos_w = reinterpret_cast<float*>(a.geom_xpos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_gxpos);
                float* __restrict__ gxquat_w = reinterpret_cast<float*>(a.geom_xquat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_gxquat);

                const float px = s_xpos[b * 3 + 0];
                const float py = s_xpos[b * 3 + 1];
                const float pz = s_xpos[b * 3 + 2];
                const float4 xq = s_xquat[b];
                const float lx = gpos_w[g * 3 + 0];
                const float ly = gpos_w[g * 3 + 1];
                const float lz = gpos_w[g * 3 + 2];
                const float4 lq = reinterpret_cast<const float4*>(gquat_w)[g];
                float ox, oy, oz;
                float4 oq;
                _xform_local_to_global(px, py, pz, xq.x, xq.y, xq.z, xq.w, lx, ly, lz, lq.x, lq.y, lq.z, lq.w, ox, oy, oz, oq);
                gxpos_w[g * 3 + 0] = ox;
                gxpos_w[g * 3 + 1] = oy;
                gxpos_w[g * 3 + 2] = oz;
                reinterpret_cast<float4*>(gxquat_w)[g] = oq;
            }}
        }} else {{
            const int s = tid - ngeom;
            const int b = reinterpret_cast<const int*>(a.site_bodyid)[s];
            const int spos_row = (a.spos_len > 1) ? (w % a.spos_len) : 0;
            const float* __restrict__ spos_w = reinterpret_cast<const float*>(a.site_pos) + static_cast<size_t>(spos_row) * static_cast<size_t>(a.s0_spos);
            const int squat_row = (a.squat_len > 1) ? (w % a.squat_len) : 0;
            const float* __restrict__ squat_w = reinterpret_cast<const float*>(a.site_quat) + static_cast<size_t>(squat_row) * static_cast<size_t>(a.s0_squat);
            float* __restrict__ sxpos_w = reinterpret_cast<float*>(a.site_xpos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_sxpos);
            float* __restrict__ sxquat_w = reinterpret_cast<float*>(a.site_xquat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_sxquat);

            const float px = s_xpos[b * 3 + 0];
            const float py = s_xpos[b * 3 + 1];
            const float pz = s_xpos[b * 3 + 2];
            const float4 xq = s_xquat[b];
            const float lx = spos_w[s * 3 + 0];
            const float ly = spos_w[s * 3 + 1];
            const float lz = spos_w[s * 3 + 2];
            const float4 lq = reinterpret_cast<const float4*>(squat_w)[s];
            float ox, oy, oz;
            float4 oq;
            _xform_local_to_global(px, py, pz, xq.x, xq.y, xq.z, xq.w, lx, ly, lz, lq.x, lq.y, lq.z, lq.w, ox, oy, oz, oq);
            sxpos_w[s * 3 + 0] = ox;
            sxpos_w[s * 3 + 1] = oy;
            sxpos_w[s * 3 + 2] = oz;
            reinterpret_cast<float4*>(sxquat_w)[s] = oq;
        }}
    }}
}}
"""
        src = src[:src.index('extern "C"')] + w32_body
    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_fused_kin2_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_KIN2_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass20_kinematics2_fusion(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 20: Fuse (_compute_body_inertial_frames -> _geom_local_to_global [-> _site_local_to_global])."""
    if not parent_graph or os.environ.get("WARP_HIP_KINEMATICS2_FUSION", "1") == "0":
        return 0
    if not _KIN2_BODY_REGISTRY or not _KIN2_GEOM_REGISTRY:
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    p_fwd, p_rev = _build_adj(p_edges)
    _TRANSPARENT = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD)

    def _next_kernel(node: int) -> _KernelNodeInfo | None:
        cur = node
        visited = {cur}
        for _ in range(8):
            succs = p_fwd.get(cur, ())
            if len(succs) != 1:
                return None
            nxt = succs[0]
            if nxt in visited or len(p_rev.get(nxt, ())) != 1:
                return None
            visited.add(nxt)
            if nxt in p_kernels:
                return p_kernels[nxt]
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt))) in _TRANSPARENT:
                cur = nxt
                continue
            return None
        return None

    fused = 0
    used_nodes: set[int] = set()

    for b_node, b_info in p_kernels.items():
        if b_node in used_nodes or b_info.func not in _KIN2_BODY_REGISTRY:
            continue
        g_info = _next_kernel(b_node)
        if g_info is None or g_info.node in used_nodes or g_info.func not in _KIN2_GEOM_REGISTRY:
            continue
        s_info = _next_kernel(g_info.node)
        if s_info is not None and (s_info.node in used_nodes or s_info.func not in _KIN2_SITE_REGISTRY):
            s_info = None

        b_bounds = _read_launch_bounds(b_info.kernel_params, 2)
        g_bounds = _read_launch_bounds(g_info.kernel_params, 2)
        if b_bounds is None or g_bounds is None:
            continue
        nworld = int(b_bounds.shape[0])
        nbody = int(b_bounds.shape[1])
        ngeom = int(g_bounds.shape[1])
        if nworld <= 0 or nbody <= 0 or nbody > 512 or int(g_bounds.shape[0]) != nworld or ngeom <= 0:
            continue

        nsite = 0
        if s_info is not None:
            s_bounds = _read_launch_bounds(s_info.kernel_params, 2)
            if s_bounds is None or int(s_bounds.shape[0]) != nworld or int(s_bounds.shape[1]) <= 0:
                s_info = None
            else:
                nsite = int(s_bounds.shape[1])

        if ngeom + nsite > 384:
            continue

        def _rd(ki, idx):
            return _read_array_desc(ki.kernel_params, idx)

        b_ipos, b_iquat, b_xpos, b_xquat, b_xipos, b_xiquat = (_rd(b_info, i) for i in range(6))
        g_root, g_weld, g_mocap, g_bid, g_pos, g_quat, g_xpos, g_xquat, g_gxpos, g_gxquat = (_rd(g_info, i) for i in range(10))
        if any(d is None or not d.data for d in (b_ipos, b_iquat, b_xpos, b_xquat, b_xipos, b_xiquat, g_root, g_weld, g_mocap, g_bid, g_pos, g_quat, g_xpos, g_xquat, g_gxpos, g_gxquat)):
            continue
        if g_xpos.data != b_xpos.data or g_xquat.data != b_xquat.data:
            continue
        # Verify contiguous vec3 (12B) and quat (16B) innermost strides
        if any(d.strides[1] != 12 for d in (b_ipos, b_xpos, b_xipos, g_pos, g_gxpos)):
            continue
        if any(d.strides[1] != 16 for d in (b_iquat, b_xquat, b_xiquat, g_quat, g_gxquat)):
            continue
        if any(d.strides[0] != 4 for d in (g_root, g_weld, g_mocap, g_bid)):
            continue

        s_bid = s_pos = s_quat = s_sxpos = s_sxquat = None
        if s_info is not None:
            s_bid, s_pos, s_quat, s_xpos, s_xquat, s_sxpos, s_sxquat = (_rd(s_info, i) for i in range(7))
            if (
                any(d is None or not d.data for d in (s_bid, s_pos, s_quat, s_xpos, s_xquat, s_sxpos, s_sxquat))
                or s_xpos.data != b_xpos.data
                or s_xquat.data != b_xquat.data
                or s_bid.strides[0] != 4
                or any(d.strides[1] != 12 for d in (s_pos, s_sxpos))
                or any(d.strides[1] != 16 for d in (s_quat, s_sxquat))
            ):
                s_info = None
                nsite = 0

        wave32_packed = (nbody <= 32 and (ngeom + nsite) <= 32 and nworld >= 256)
        fn_ptr = _compile_fused_kinematics2(device, runtime, s_info is not None, wave32_packed=wave32_packed)
        if not fn_ptr:
            continue

        args_obj = _Kinematics2Args(
            nworld=nworld,
            nbody=nbody,
            ngeom=ngeom,
            nsite=nsite,
            xpos_in=int(b_xpos.data),
            xquat_in=int(b_xquat.data),
            body_ipos=int(b_ipos.data),
            body_iquat=int(b_iquat.data),
            xipos_out=int(b_xipos.data),
            xiquat_out=int(b_xiquat.data),
            body_rootid=int(g_root.data),
            body_weldid=int(g_weld.data),
            body_mocapid=int(g_mocap.data),
            geom_bodyid=int(g_bid.data),
            geom_pos=int(g_pos.data),
            geom_quat=int(g_quat.data),
            geom_xpos_out=int(g_gxpos.data),
            geom_xquat_out=int(g_gxquat.data),
            site_bodyid=int(s_bid.data) if s_info is not None else 0,
            site_pos=int(s_pos.data) if s_info is not None else 0,
            site_quat=int(s_quat.data) if s_info is not None else 0,
            site_xpos_out=int(s_sxpos.data) if s_info is not None else 0,
            site_xquat_out=int(s_sxquat.data) if s_info is not None else 0,
            s0_xpos=int(b_xpos.strides[0]) // 4,
            s0_xquat=int(b_xquat.strides[0]) // 4,
            bipos_len=int(b_ipos.shape[0]),
            s0_bipos=int(b_ipos.strides[0]) // 4,
            biquat_len=int(b_iquat.shape[0]),
            s0_biquat=int(b_iquat.strides[0]) // 4,
            s0_xipos=int(b_xipos.strides[0]) // 4,
            s0_xiquat=int(b_xiquat.strides[0]) // 4,
            gpos_len=int(g_pos.shape[0]),
            s0_gpos=int(g_pos.strides[0]) // 4,
            gquat_len=int(g_quat.shape[0]),
            s0_gquat=int(g_quat.strides[0]) // 4,
            s0_gxpos=int(g_gxpos.strides[0]) // 4,
            s0_gxquat=int(g_gxquat.strides[0]) // 4,
            spos_len=int(s_pos.shape[0]) if s_info is not None else 0,
            s0_spos=(int(s_pos.strides[0]) // 4) if s_info is not None else 0,
            squat_len=int(s_quat.shape[0]) if s_info is not None else 0,
            s0_squat=(int(s_quat.strides[0]) // 4) if s_info is not None else 0,
            s0_sxpos=(int(s_sxpos.strides[0]) // 4) if s_info is not None else 0,
            s0_sxquat=(int(s_sxquat.strides[0]) // 4) if s_info is not None else 0,
            pad0=0,
        )

        args_size = ctypes.sizeof(_Kinematics2Args)
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

        pos_floats = (nbody * 3 + 3) & ~3
        per_wave_floats = (pos_floats + nbody * 4 + ((nbody + 3) >> 2) + 3) & ~3
        per_world_smem = per_wave_floats * 4
        if wave32_packed:
            kin2_grid = ((nworld + 3) // 4, 1, 1)
            kin2_blk = (128, 1, 1)
            smem_bytes = per_world_smem * 4
        else:
            kin2_grid = (nworld, 1, 1)
            kin2_blk = (64, 1, 1)
            smem_bytes = per_world_smem
        if _set_kernel_node_info(core, b_node, fn_ptr, kin2_grid, kin2_blk, smem_bytes, int(host_buf), ok_ret):
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(g_info.node))
            used_nodes.add(g_info.node)
            if s_info is not None:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(s_info.node))
                used_nodes.add(s_info.node)
            used_nodes.add(b_node)
            fused += 1

    return fused


def _append_transmission_tags(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match _transmission kernel (33 args, 2D) for Pass 21 all-tendon rewrite."""
    from warp._src.types import array, float32, int32, matches_array_class, type_is_vector, type_length, type_scalar_type  # noqa: PLC0415

    if adj.kernel_dim != 2 or len(adj.args) != 33:
        return
    if adj.args[0].type != int32:
        return
    if not all(matches_array_class(adj.args[k].type, array) and adj.args[k].type.ndim == 1 and adj.args[k].type.dtype == int32 for k in (12, 13, 14, 15, 27)):
        return
    if not (
        matches_array_class(adj.args[16].type, array)
        and adj.args[16].type.ndim == 1
        and type_is_vector(adj.args[16].type.dtype)
        and type_length(adj.args[16].type.dtype) == 2
        and type_scalar_type(adj.args[16].type.dtype) == int32
    ):
        return
    if not (
        matches_array_class(adj.args[18].type, array)
        and adj.args[18].type.ndim == 2
        and type_is_vector(adj.args[18].type.dtype)
        and type_length(adj.args[18].type.dtype) == 6
        and type_scalar_type(adj.args[18].type.dtype) == float32
    ):
        return
    if not all(
        matches_array_class(adj.args[k].type, array) and adj.args[k].type.ndim == 2 and adj.args[k].type.dtype == float32
        for k in (25, 26, 28, 32)
    ):
        return
    if not all(
        matches_array_class(adj.args[k].type, array) and adj.args[k].type.ndim == 2 and adj.args[k].type.dtype == int32
        for k in (29, 30, 31)
    ):
        return
    fun = getattr(adj, "func", None)
    globs = getattr(fun, "__globals__", {}) if fun is not None else {}
    tt_cls = globs.get("TrnType")
    if tt_cls is None:
        return
    try:
        trn_tendon = int(tt_cls.TENDON.value)
    except Exception:
        return
    writes_out.extend([_RW_TAG_TRANSMISSION, 2, trn_tendon, 33])


class _AllTendonTrnArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("nu", ctypes.c_int32),
        ("total_nnz", ctypes.c_int32),
        ("gear_len", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("s0_vec", ctypes.c_int32),
        ("s0_out", ctypes.c_int32),
        ("ntendon", ctypes.c_int32),
        ("tbl_ptr", ctypes.c_uint64),
        ("actuator_gear", ctypes.c_uint64),
        ("ten_J_in", ctypes.c_uint64),
        ("ten_length_in", ctypes.c_uint64),
        ("moment_nnz_out", ctypes.c_uint64),
        ("actuator_length_out", ctypes.c_uint64),
        ("moment_rownnz_out", ctypes.c_uint64),
        ("moment_rowadr_out", ctypes.c_uint64),
        ("moment_colind_out", ctypes.c_uint64),
        ("actuator_moment_out", ctypes.c_uint64),
        ("spmv_vec_in", ctypes.c_uint64),
        ("spmv_out", ctypes.c_uint64),
        ("ten_vel_out", ctypes.c_uint64),
        ("ten_rnnz_ptr", ctypes.c_uint64),
        ("ten_radr_ptr", ctypes.c_uint64),
        ("ten_col_ptr", ctypes.c_uint64),
        ("s0_gear", ctypes.c_int32),
        ("s0_tenJ", ctypes.c_int32),
        ("s0_tenlen", ctypes.c_int32),
        ("s0_actlen", ctypes.c_int32),
        ("s0_mrnnz", ctypes.c_int32),
        ("s0_mradr", ctypes.c_int32),
        ("s0_mcol", ctypes.c_int32),
        ("s0_amom", ctypes.c_int32),
        ("s0_tenvel", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
    ]


def _compile_all_tendon_transmission(
    device,
    runtime,
    src_is_identity: bool,
    has_spmv: bool,
    has_ten_spmv: bool = False,
    single_pass_ten: bool = False,
) -> int | None:
    """Compile and cache coalesced zero-atomic all-tendon transmission [+ fused CSR SpMV(s)] kernel."""
    key = (device.ordinal, src_is_identity, has_spmv, has_ten_spmv, single_pass_ten)
    cached = _FUSED_TENDON_TRN_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    cache_dir = wp.config.kernel_cache_dir
    if not cache_dir:
        return None

    has_any_spmv = has_spmv or has_ten_spmv
    kernel_name = f"hip_all_tendon_trn_{int(src_is_identity)}_{int(has_spmv)}_{int(has_ten_spmv)}_{int(single_pass_ten)}"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct AllTendonTrnArgs {{
    int nworld, nu, total_nnz, gear_len, nv, s0_vec, s0_out, ntendon;
    uint64_t tbl_ptr, actuator_gear, ten_J_in, ten_length_in, moment_nnz_out;
    uint64_t actuator_length_out, moment_rownnz_out, moment_rowadr_out, moment_colind_out, actuator_moment_out;
    uint64_t spmv_vec_in, spmv_out, ten_vel_out, ten_rnnz_ptr, ten_radr_ptr, ten_col_ptr;
    int s0_gear, s0_tenJ, s0_tenlen, s0_actlen, s0_mrnnz, s0_mradr, s0_mcol, s0_amom, s0_tenvel, pad0;
}};

extern "C" __launch_bounds__(256) __global__ void {kernel_name}(AllTendonTrnArgs a)
{{
    const int w = static_cast<int>(blockIdx.x);
    if (w >= a.nworld) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nu = a.nu;
    const int total_nnz = a.total_nnz;

    extern __shared__ float smem[];
    float* __restrict__ s_gear = smem;
    float* __restrict__ s_qvel = smem + nu;
    float* __restrict__ s_tvel = s_qvel + a.nv;

    const int* __restrict__ tbl = reinterpret_cast<const int*>(a.tbl_ptr);
    const int* __restrict__ tbl_tenid = tbl;
    const int* __restrict__ tbl_rownnz = tbl_tenid + nu;
    const int* __restrict__ tbl_rowadr = tbl_rownnz + nu;
    const int* __restrict__ tbl_colind = tbl_rowadr + nu;
    const int* __restrict__ tbl_actid = tbl_colind + total_nnz;
    const int* __restrict__ tbl_srcidx = tbl_actid + total_nnz;

    const int gear_row = (a.gear_len > 1) ? (w % a.gear_len) : 0;
    const float* __restrict__ gear_w = reinterpret_cast<const float*>(a.actuator_gear) + static_cast<size_t>(gear_row) * static_cast<size_t>(a.s0_gear);
    const float* __restrict__ ten_len_w = reinterpret_cast<const float*>(a.ten_length_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_tenlen);
    const float* __restrict__ ten_J_w = reinterpret_cast<const float*>(a.ten_J_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_tenJ);

    float* __restrict__ act_len_w = reinterpret_cast<float*>(a.actuator_length_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_actlen);
    int* __restrict__ mrnnz_w = reinterpret_cast<int*>(a.moment_rownnz_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mrnnz);
    int* __restrict__ mradr_w = reinterpret_cast<int*>(a.moment_rowadr_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mradr);
    int* __restrict__ mcol_w = reinterpret_cast<int*>(a.moment_colind_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mcol);
    float* __restrict__ amom_w = reinterpret_cast<float*>(a.actuator_moment_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_amom);

    for (int act = tid; act < nu; act += 256) {{
        const float g0 = gear_w[act * 6];
        s_gear[act] = g0;
        act_len_w[act] = ten_len_w[tbl_tenid[act]] * g0;
        mrnnz_w[act] = tbl_rownnz[act];
        mradr_w[act] = tbl_rowadr[act];
    }}
    if constexpr ({1 if has_any_spmv else 0}) {{
        const float* __restrict__ vec_w = reinterpret_cast<const float*>(a.spmv_vec_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_vec);
        for (int d = tid; d < a.nv; d += 256) {{
            s_qvel[d] = vec_w[d];
        }}
    }}
    if (tid == 0) {{
        reinterpret_cast<int*>(a.moment_nnz_out)[w] = total_nnz;
    }}
    __syncthreads();

    if constexpr ({1 if single_pass_ten else 0}) {{
        const int ntendon = a.ntendon;
        const int* __restrict__ tbl_ten_to_act = tbl_rowadr + nu;
        const int* __restrict__ trnnz = reinterpret_cast<const int*>(a.ten_rnnz_ptr);
        const int* __restrict__ tradr = reinterpret_cast<const int*>(a.ten_radr_ptr);
        const int* __restrict__ tcol = reinterpret_cast<const int*>(a.ten_col_ptr);
        float* __restrict__ tvel_w = reinterpret_cast<float*>(a.ten_vel_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_tenvel);
        float* __restrict__ out_w = reinterpret_cast<float*>(a.spmv_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_out);
        const int lane4 = tid & 3;
        const int grp = tid >> 2;
        for (int t = grp; t < ntendon; t += 64) {{
            const int radr = tradr[t];
            const int rnnz = trnnz[t];
            const int act = tbl_ten_to_act[t];
            const int dradr = (act >= 0) ? tbl_rowadr[act] : 0;
            const float g0 = (act >= 0) ? s_gear[act] : 0.0f;
            float acc = 0.0f;
            for (int k = lane4; k < rnnz; k += 4) {{
                const int idx = radr + k;
                const int col = tcol[idx];
                const float jv = ten_J_w[idx];
                acc += jv * s_qvel[col];
                if (act >= 0) {{
                    mcol_w[dradr + k] = col;
                    amom_w[dradr + k] = jv * g0;
                }}
            }}
            acc += __shfl_down(acc, 2, 4);
            acc += __shfl_down(acc, 1, 4);
            if (lane4 == 0) {{
                tvel_w[t] = acc;
                if constexpr ({1 if has_spmv else 0}) {{
                    if (act >= 0) {{
                        out_w[act] = acc * g0;
                    }}
                }}
            }}
        }}
    }} else {{
        for (int p = tid; p < total_nnz; p += 256) {{
            mcol_w[p] = tbl_colind[p];
            const int src = {("p" if src_is_identity else "tbl_srcidx[p]")};
            amom_w[p] = ten_J_w[src] * s_gear[tbl_actid[p]];
        }}

        if constexpr ({1 if has_ten_spmv else 0}) {{
            const int ntendon = a.ntendon;
            const int* __restrict__ trnnz = reinterpret_cast<const int*>(a.ten_rnnz_ptr);
            const int* __restrict__ tradr = reinterpret_cast<const int*>(a.ten_radr_ptr);
            const int* __restrict__ tcol = reinterpret_cast<const int*>(a.ten_col_ptr);
            float* __restrict__ tvel_w = reinterpret_cast<float*>(a.ten_vel_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_tenvel);
            const int lane4 = tid & 3;
            const int grp = tid >> 2;
            for (int t = grp; t < ntendon; t += 64) {{
                const int radr = tradr[t];
                const int rnnz = trnnz[t];
                float acc = 0.0f;
                for (int k = lane4; k < rnnz; k += 4) {{
                    const int idx = radr + k;
                    acc += ten_J_w[idx] * s_qvel[tcol[idx]];
                }}
                acc += __shfl_down(acc, 2, 4);
                acc += __shfl_down(acc, 1, 4);
                if (lane4 == 0) {{
                    tvel_w[t] = acc;
                    if constexpr ({1 if has_spmv else 0}) {{
                        s_tvel[t] = acc;
                    }}
                }}
            }}
            if constexpr ({1 if has_spmv else 0}) {{
                __syncthreads();
                float* __restrict__ out_w = reinterpret_cast<float*>(a.spmv_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_out);
                for (int act = tid; act < nu; act += 256) {{
                    out_w[act] = s_tvel[tbl_tenid[act]] * s_gear[act];
                }}
            }}
        }} else if constexpr ({1 if has_spmv else 0}) {{
            __syncthreads();
            float* __restrict__ out_w = reinterpret_cast<float*>(a.spmv_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_out);
            for (int act = tid; act < nu; act += 256) {{
                const int radr = tbl_rowadr[act];
                const int rnnz = tbl_rownnz[act];
                float acc = 0.0f;
                for (int k = 0; k < rnnz; ++k) {{
                    acc += amom_w[radr + k] * s_qvel[tbl_colind[radr + k]];
                }}
                out_w[act] = acc;
            }}
        }}
    }}
}}
"""
    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_all_tendon_trn_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_TENDON_TRN_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass21_all_tendon_transmission(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 21: Rewrite all-tendon _transmission into a coalesced, zero-atomic block-per-world kernel."""
    if not parent_graph or os.environ.get("WARP_HIP_ALL_TENDON_TRN", "1") == "0":
        return 0
    if not _TRANSMISSION_REGISTRY:
        return 0

    import struct  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    # Collect definite write pointers in parent_graph (skip conservative all==writes)
    written_ptrs: set[int] = set()
    for pki in p_kernels.values():
        rw = _RW_REGISTRY.get(pki.func)
        if rw is None or len(rw[1]) >= len(rw[0]):
            continue
        for widx in rw[1]:
            wd = _read_array_desc(pki.kernel_params, widx)
            if wd is not None and wd.data:
                written_ptrs.add(int(wd.data))

    p_fwd, p_rev = _build_adj(p_edges)
    rewritten = 0

    for t_node, t_info in p_kernels.items():
        if t_info.func not in _TRANSMISSION_REGISTRY:
            continue
        tm = _TRANSMISSION_REGISTRY[t_info.func]
        trn_tendon = tm["trn_tendon"]

        t_bounds = _read_launch_bounds(t_info.kernel_params, 2)
        if t_bounds is None:
            continue
        nworld = int(t_bounds.shape[0])
        nu = int(t_bounds.shape[1])
        if nworld <= 0 or nu <= 0 or nu > 2048:
            continue

        def _rd(idx):
            return _read_array_desc(t_info.kernel_params, idx)

        ten_rnnz = _rd(12)
        ten_radr = _rd(13)
        ten_col = _rd(14)
        act_trntype = _rd(15)
        act_trnid = _rd(16)
        act_gear = _rd(18)
        ten_J = _rd(25)
        ten_len = _rd(26)
        mom_nnz = _rd(27)
        act_len = _rd(28)
        mom_rnnz = _rd(29)
        mom_radr = _rd(30)
        mom_col = _rd(31)
        act_mom = _rd(32)
        if any(
            d is None or not d.data
            for d in (ten_rnnz, ten_radr, ten_col, act_trntype, act_trnid, act_gear, ten_J, ten_len, mom_nnz, act_len, mom_rnnz, mom_radr, mom_col, act_mom)
        ):
            continue
        # Verify topology arrays are not written anywhere in parent_graph
        if any(int(d.data) in written_ptrs for d in (ten_rnnz, ten_radr, ten_col, act_trntype, act_trnid)):
            continue
        # Verify contiguous innermost strides
        if (
            act_gear.strides[1] != 24
            or ten_J.strides[1] != 4
            or ten_len.strides[1] != 4
            or act_len.strides[1] != 4
            or mom_rnnz.strides[1] != 4
            or mom_radr.strides[1] != 4
            or mom_col.strides[1] != 4
            or act_mom.strides[1] != 4
        ):
            continue

        # Read actuator_trntype to check if ALL actuators are TrnType.TENDON
        raw_tt = _hip_memcpy_d2h(int(act_trntype.data), nu * 4)
        if raw_tt is None or len(raw_tt) != nu * 4:
            continue
        trntypes = struct.unpack(f"<{nu}i", raw_tt)
        if not all(tt == trn_tendon for tt in trntypes):
            continue

        ntendon = int(ten_rnnz.shape[0])
        nten_col = int(ten_col.shape[0])
        if ntendon <= 0 or nten_col <= 0 or ntendon * 4 > 65536 or nten_col * 4 > 65536 or nu * 8 > 65536:
            continue

        raw_trnid = _hip_memcpy_d2h(int(act_trnid.data), nu * 8)
        raw_rnnz = _hip_memcpy_d2h(int(ten_rnnz.data), ntendon * 4)
        raw_radr = _hip_memcpy_d2h(int(ten_radr.data), ntendon * 4)
        raw_col = _hip_memcpy_d2h(int(ten_col.data), nten_col * 4)
        if any(r is None for r in (raw_trnid, raw_rnnz, raw_radr, raw_col)):
            continue

        trnids_flat = struct.unpack(f"<{nu * 2}i", raw_trnid)
        ten_rnnz_arr = struct.unpack(f"<{ntendon}i", raw_rnnz)
        ten_radr_arr = struct.unpack(f"<{ntendon}i", raw_radr)
        ten_col_arr = struct.unpack(f"<{nten_col}i", raw_col)

        tbl_tenid = [trnids_flat[2 * a] for a in range(nu)]
        if any(tid < 0 or tid >= ntendon for tid in tbl_tenid):
            continue
        tbl_rownnz = [ten_rnnz_arr[tid] for tid in tbl_tenid]
        tbl_rowadr: list[int] = []
        acc = 0
        for nnz in tbl_rownnz:
            tbl_rowadr.append(acc)
            acc += nnz
        total_nnz = acc
        if total_nnz <= 0 or total_nnz > int(mom_col.shape[1]) or total_nnz > int(act_mom.shape[1]):
            continue

        tbl_colind: list[int] = []
        tbl_actid: list[int] = []
        tbl_srcidx: list[int] = []
        valid_tbl = True
        for a in range(nu):
            tid = tbl_tenid[a]
            radr = ten_radr_arr[tid]
            rnnz = tbl_rownnz[a]
            if radr < 0 or radr + rnnz > nten_col:
                valid_tbl = False
                break
            for k in range(rnnz):
                tbl_colind.append(ten_col_arr[radr + k])
                tbl_actid.append(a)
                tbl_srcidx.append(radr + k)
        if not valid_tbl:
            continue

        # Check for downstream matching CSR SpMV consumers along linear chain:
        # 1) 2D-topology consumer on actuator_moment (e.g. _actuator_velocity)
        # 2) 1D-topology consumer on ten_J (e.g. _tendon_velocity)
        c_info: _KernelNodeInfo | None = None
        c_vec_d = c_out_d = None
        c_out_sp = None
        ten_info: _KernelNodeInfo | None = None
        ten_out_d = None
        nv_spmv = 0
        if _CSR_SPMV_REGISTRY:
            _TR_SPMV = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD, _NODE_TYPE_MEM_ALLOC, _NODE_TYPE_MEM_FREE)
            p_col_sig = _array_sig(mom_col, 2)
            p_val_sig = _array_sig(act_mom, 2)
            p_rn_sig = _array_sig(mom_rnnz, 2)
            p_ra_sig = _array_sig(mom_radr, 2)
            t_col_sig = _array_sig(ten_col, 1)
            t_val_sig = _array_sig(ten_J, 2)
            t_rn_sig = _array_sig(ten_rnnz, 1)
            t_ra_sig = _array_sig(ten_radr, 1)
            intervening: list[int] = []
            intervening_act: list[int] = []
            intervening_ten: list[int] = []
            cur = t_node
            visited_s: set[int] = {cur}
            cand_c: _KernelNodeInfo | None = None
            cand_ten: _KernelNodeInfo | None = None
            for _ in range(32):
                succs = p_fwd.get(cur, ())
                if len(succs) != 1:
                    break
                nxt = succs[0]
                if nxt in visited_s or len(p_rev.get(nxt, ())) != 1:
                    break
                visited_s.add(nxt)
                ki = p_kernels.get(nxt)
                if ki is not None and ki.func in _CSR_SPMV_REGISTRY:
                    sm = _CSR_SPMV_REGISTRY[ki.func]
                    cc = _read_array_desc(ki.kernel_params, sm["col_idx"])
                    cv = _read_array_desc(ki.kernel_params, sm["val_idx"])
                    crn = _read_array_desc(ki.kernel_params, sm["rownnz_idx"])
                    cra = _read_array_desc(ki.kernel_params, sm["rowadr_idx"])
                    if sm.get("topo_is_2d", True):
                        if (
                            cand_c is None
                            and cc is not None and cv is not None and crn is not None and cra is not None
                            and _array_sig(cc, 2) == p_col_sig and _array_sig(cv, 2) == p_val_sig
                            and _array_sig(crn, 2) == p_rn_sig and _array_sig(cra, 2) == p_ra_sig
                        ):
                            cand_c = ki
                            intervening_act = list(intervening)
                    else:
                        if (
                            cand_ten is None
                            and cc is not None and cv is not None and crn is not None and cra is not None
                            and _array_sig(cc, 1) == t_col_sig and _array_sig(cv, 2) == t_val_sig
                            and _array_sig(crn, 1) == t_rn_sig and _array_sig(cra, 1) == t_ra_sig
                        ):
                            cand_ten = ki
                            intervening_ten = list(intervening)
                    if cand_c is not None and cand_ten is not None:
                        break
                intervening.append(nxt)
                cur = nxt

            def _is_chain_safe(mid_nodes: list[int], out_span, no_write_spans, skip_node: int = 0) -> bool:
                for mid in mid_nodes:
                    if mid == skip_node:
                        continue
                    nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(mid)))
                    if nt in _TR_SPMV:
                        continue
                    if nt == _NODE_TYPE_MEMSET:
                        msp = _get_hip_memset_node_span(mid)
                        if msp is None or any(_ranges_overlap(msp[0], msp[1], s[0], s[1]) for s in no_write_spans):
                            return False
                        continue
                    mki = p_kernels.get(mid)
                    if mki is None:
                        return False
                    mrw = _RW_REGISTRY.get(mki.func)
                    if mrw is None:
                        return False
                    for aidx in mrw[0]:
                        sp = _array_span_proven(device.ordinal, mki.kernel_params, aidx)
                        if sp is None or _ranges_overlap(sp[0], sp[1], out_span[0], out_span[1]):
                            return False
                    for widx in mrw[1]:
                        sp = _array_span_proven(device.ordinal, mki.kernel_params, widx)
                        if sp is None or any(_ranges_overlap(sp[0], sp[1], s[0], s[1]) for s in no_write_spans):
                            return False
                return True

            if cand_c is not None:
                sm = _CSR_SPMV_REGISTRY[cand_c.func]
                cb = _read_launch_bounds(cand_c.kernel_params, 2)
                cv_d = _read_array_desc(cand_c.kernel_params, sm["vec_idx"])
                co_d = _read_array_desc(cand_c.kernel_params, sm["out_idx"])
                if (
                    cb is not None
                    and int(cb.shape[0]) == nworld
                    and int(cb.shape[1]) == nu
                    and cv_d is not None and cv_d.data and cv_d.strides[1] == 4
                    and co_d is not None and co_d.data and co_d.strides[1] == 4
                    and int(cv_d.shape[1]) <= 1024
                ):
                    sp_vec = _array_span_proven(device.ordinal, cand_c.kernel_params, sm["vec_idx"])
                    sp_out = _array_span_proven(device.ordinal, cand_c.kernel_params, sm["out_idx"])
                    sp_col = _array_span_proven(device.ordinal, cand_c.kernel_params, sm["col_idx"])
                    sp_val = _array_span_proven(device.ordinal, cand_c.kernel_params, sm["val_idx"])
                    sp_rn = _array_span_proven(device.ordinal, cand_c.kernel_params, sm["rownnz_idx"])
                    sp_ra = _array_span_proven(device.ordinal, cand_c.kernel_params, sm["rowadr_idx"])
                    if all(sp is not None for sp in (sp_vec, sp_out, sp_col, sp_val, sp_rn, sp_ra)):
                        no_write_spans = (sp_vec, sp_out, sp_col, sp_val, sp_rn, sp_ra)
                        if _is_chain_safe(intervening_act, sp_out, no_write_spans):
                            c_info = cand_c
                            c_vec_d = cv_d
                            c_out_d = co_d
                            c_out_sp = sp_out
                            nv_spmv = int(cv_d.shape[1])

            if cand_ten is not None and ntendon <= 2048 and ten_rnnz.strides[0] == 4 and ten_radr.strides[0] == 4 and ten_col.strides[0] == 4:
                sm_t = _CSR_SPMV_REGISTRY[cand_ten.func]
                tb = _read_launch_bounds(cand_ten.kernel_params, 2)
                tv_d = _read_array_desc(cand_ten.kernel_params, sm_t["vec_idx"])
                to_d = _read_array_desc(cand_ten.kernel_params, sm_t["out_idx"])
                ten_bounds_ok = all(
                    0 <= ten_radr_arr[t] and ten_rnnz_arr[t] >= 0 and ten_radr_arr[t] + ten_rnnz_arr[t] <= min(nten_col, int(ten_J.shape[1]))
                    for t in range(ntendon)
                )
                if (
                    ten_bounds_ok
                    and tb is not None
                    and int(tb.shape[0]) == nworld
                    and int(tb.shape[1]) == ntendon
                    and tv_d is not None and tv_d.data and tv_d.strides[1] == 4
                    and to_d is not None and to_d.data and to_d.strides[1] == 4
                    and int(tv_d.shape[1]) <= 1024
                    and (c_vec_d is None or _array_sig(tv_d, 2) == _array_sig(c_vec_d, 2))
                ):
                    sp_tvec = _array_span_proven(device.ordinal, cand_ten.kernel_params, sm_t["vec_idx"])
                    sp_tout = _array_span_proven(device.ordinal, cand_ten.kernel_params, sm_t["out_idx"])
                    sp_tcol = _array_span_proven(device.ordinal, cand_ten.kernel_params, sm_t["col_idx"])
                    sp_tval = _array_span_proven(device.ordinal, cand_ten.kernel_params, sm_t["val_idx"])
                    sp_trn = _array_span_proven(device.ordinal, cand_ten.kernel_params, sm_t["rownnz_idx"])
                    sp_tra = _array_span_proven(device.ordinal, cand_ten.kernel_params, sm_t["rowadr_idx"])
                    t_out_spans = tuple(
                        _array_span_proven(device.ordinal, t_info.kernel_params, idx)
                        for idx in (27, 28, 29, 30, 31, 32)
                    )
                    if (
                        all(sp is not None for sp in (sp_tvec, sp_tout, sp_tcol, sp_tval, sp_trn, sp_tra))
                        and all(sp is not None for sp in t_out_spans)
                        and not any(_ranges_overlap(sp_tout[0], sp_tout[1], os_[0], os_[1]) for os_ in t_out_spans)
                        and (c_out_sp is None or not _ranges_overlap(sp_tout[0], sp_tout[1], c_out_sp[0], c_out_sp[1]))
                    ):
                        ten_no_write = (sp_tvec, sp_tout, sp_tcol, sp_tval, sp_trn, sp_tra)
                        if _is_chain_safe(intervening_ten, sp_tout, ten_no_write, skip_node=c_info.node if c_info is not None else 0):
                            ten_info = cand_ten
                            ten_out_d = to_d
                            if c_vec_d is None:
                                c_vec_d = tv_d
                                nv_spmv = int(tv_d.shape[1])

        src_is_identity = all(tbl_srcidx[p] == p for p in range(total_nnz))
        single_pass_ten = (ten_info is not None) and (len(set(tbl_tenid)) == nu)
        fn_ptr = _compile_all_tendon_transmission(
            device, runtime, src_is_identity, c_info is not None, ten_info is not None, single_pass_ten
        )
        if not fn_ptr:
            continue

        if single_pass_ten:
            tbl_ten_to_act = [-1] * ntendon
            for a_idx, tid in enumerate(tbl_tenid):
                tbl_ten_to_act[tid] = a_idx
            flat_tbl = np.array(tbl_tenid + tbl_rownnz + tbl_rowadr + tbl_ten_to_act, dtype=np.int32)
        else:
            flat_tbl = np.array(tbl_tenid + tbl_rownnz + tbl_rowadr + tbl_colind + tbl_actid + tbl_srcidx, dtype=np.int32)
        tbl_bytes = flat_tbl.tobytes()
        dev_tbl_ptr = core.wp_hip_graph_alloc_sideband(ctypes.c_void_p(parent_graph), ctypes.c_size_t(len(tbl_bytes)))
        if not dev_tbl_ptr or not _hip_memcpy_h2d(int(dev_tbl_ptr), tbl_bytes):
            continue

        args_obj = _AllTendonTrnArgs(
            nworld=nworld,
            nu=nu,
            total_nnz=total_nnz,
            gear_len=int(act_gear.shape[0]),
            nv=nv_spmv,
            s0_vec=(int(c_vec_d.strides[0]) // 4) if c_vec_d is not None else 0,
            s0_out=(int(c_out_d.strides[0]) // 4) if c_out_d is not None else 0,
            ntendon=ntendon if ten_info is not None else 0,
            tbl_ptr=int(dev_tbl_ptr),
            actuator_gear=int(act_gear.data),
            ten_J_in=int(ten_J.data),
            ten_length_in=int(ten_len.data),
            moment_nnz_out=int(mom_nnz.data),
            actuator_length_out=int(act_len.data),
            moment_rownnz_out=int(mom_rnnz.data),
            moment_rowadr_out=int(mom_radr.data),
            moment_colind_out=int(mom_col.data),
            actuator_moment_out=int(act_mom.data),
            spmv_vec_in=int(c_vec_d.data) if c_vec_d is not None else 0,
            spmv_out=int(c_out_d.data) if c_out_d is not None else 0,
            ten_vel_out=int(ten_out_d.data) if ten_out_d is not None else 0,
            ten_rnnz_ptr=int(ten_rnnz.data) if ten_info is not None else 0,
            ten_radr_ptr=int(ten_radr.data) if ten_info is not None else 0,
            ten_col_ptr=int(ten_col.data) if ten_info is not None else 0,
            s0_gear=int(act_gear.strides[0]) // 4,
            s0_tenJ=int(ten_J.strides[0]) // 4,
            s0_tenlen=int(ten_len.strides[0]) // 4,
            s0_actlen=int(act_len.strides[0]) // 4,
            s0_mrnnz=int(mom_rnnz.strides[0]) // 4,
            s0_mradr=int(mom_radr.strides[0]) // 4,
            s0_mcol=int(mom_col.strides[0]) // 4,
            s0_amom=int(act_mom.strides[0]) // 4,
            s0_tenvel=(int(ten_out_d.strides[0]) // 4) if ten_out_d is not None else 0,
            pad0=0,
        )

        args_size = ctypes.sizeof(_AllTendonTrnArgs)
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

        smem_bytes = (nu + nv_spmv + (ntendon if (c_info is not None and ten_info is not None and not single_pass_ten) else 0)) * 4
        if _set_kernel_node_info(core, t_node, fn_ptr, (nworld, 1, 1), (256, 1, 1), smem_bytes, int(host_buf), ok_ret):
            if c_info is not None:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(c_info.node))
            if ten_info is not None:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(ten_info.node))
            # Also bypass preceding memset of moment_nnz if directly connected
            for prev in p_rev.get(t_node, ()):
                if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(prev))) == _NODE_TYPE_MEMSET:
                    span = _get_hip_memset_node_span(prev)
                    if span is not None and span[0] == int(mom_nnz.data) and len(p_fwd.get(prev, ())) == 1:
                        core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(prev))
                        break
            rewritten += 1

    return rewritten


def _append_shared_tree_tags(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match _kinematics_branch, _comvel_root, and _comvel_branch for Pass 22 topological collapse."""
    from warp._src.types import (  # noqa: PLC0415
        array,
        float32,
        int32,
        matches_array_class,
        type_is_quaternion,
        type_is_vector,
        type_length,
        type_scalar_type,
    )

    if adj.kernel_dim != 2:
        return

    def _is_1d_i32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 1 and t.dtype == int32)

    def _is_2d_i32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 2 and t.dtype == int32)

    def _is_2d_f32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 2 and t.dtype == float32)

    def _is_2d_vec(t, n: int) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_vector(t.dtype)
            and type_length(t.dtype) == n
            and type_scalar_type(t.dtype) == float32
        )

    def _is_2d_quat(t) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_quaternion(t.dtype)
            and type_scalar_type(t.dtype) == float32
        )

    # 1. _comvel_root: 1 arg = (2D vec6), writes 0.0 to [w, 0][e]
    if len(adj.args) == 1 and _is_2d_vec(adj.args[0].type, 6) and "0.0" in forward_body:
        writes_out.extend([_RW_TAG_COMVEL_ROOT, 1, 1])
        return

    fun = getattr(adj, "func", None)
    globs = getattr(fun, "__globals__", {}) if fun is not None else {}
    jt_cls = globs.get("JointType")
    if jt_cls is None:
        return
    try:
        jt_free = int(jt_cls.FREE.value)
        jt_ball = int(jt_cls.BALL.value)
        jt_slide = int(jt_cls.SLIDE.value)
        jt_hinge = int(jt_cls.HINGE.value)
    except Exception:
        return

    # 2. _kinematics_branch: 20 args
    if (
        len(adj.args) == 20
        and _is_2d_f32(adj.args[0].type)
        and all(_is_1d_i32(adj.args[k].type) for k in (1, 2, 3, 4, 7, 8, 11, 12))
        and _is_2d_vec(adj.args[5].type, 3)
        and _is_2d_quat(adj.args[6].type)
        and _is_2d_vec(adj.args[9].type, 3)
        and _is_2d_vec(adj.args[10].type, 3)
        and _is_2d_f32(adj.args[13].type)
        and _is_2d_vec(adj.args[14].type, 3)
        and _is_2d_quat(adj.args[15].type)
        and _is_2d_vec(adj.args[16].type, 3)
        and _is_2d_quat(adj.args[17].type)
        and _is_2d_vec(adj.args[18].type, 3)
        and _is_2d_vec(adj.args[19].type, 3)
        and "rot_vec_quat" in forward_body
        and "mul_quat" in forward_body
        and "axis_angle_to_quat" in forward_body
    ):
        writes_out.extend([_RW_TAG_KIN_BRANCH, 5, jt_free, jt_ball, jt_slide, jt_hinge, 20])
        return

    # 3. _comvel_branch: 12 args
    if (
        len(adj.args) == 12
        and all(_is_1d_i32(adj.args[k].type) for k in range(7))
        and _is_2d_f32(adj.args[7].type)
        and _is_2d_vec(adj.args[8].type, 6)
        and _is_2d_i32(adj.args[9].type)
        and _is_2d_vec(adj.args[10].type, 6)
        and _is_2d_vec(adj.args[11].type, 6)
        and "motion_cross" in forward_body
    ):
        awake_var = f"var_{adj.args[9].label}"
        has_sleep = 1 if awake_var in forward_body else 0
        writes_out.extend([_RW_TAG_COMVEL_BRANCH, 4, jt_free, jt_ball, has_sleep, 12])
        return


class _KinBranchTopoArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("ntopo", ctypes.c_int32),
        ("nbody", ctypes.c_int32),
        ("njnt", ctypes.c_int32),
        ("jt_free", ctypes.c_int32),
        ("jt_ball", ctypes.c_int32),
        ("jt_slide", ctypes.c_int32),
        ("jt_hinge", ctypes.c_int32),
        ("qpos0_len", ctypes.c_int32),
        ("bpos_len", ctypes.c_int32),
        ("bquat_len", ctypes.c_int32),
        ("jpos_len", ctypes.c_int32),
        ("jaxis_len", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("topo_bodies", ctypes.c_uint64),
        ("qpos0", ctypes.c_uint64),
        ("body_parentid", ctypes.c_uint64),
        ("body_mocapid", ctypes.c_uint64),
        ("body_jntnum", ctypes.c_uint64),
        ("body_jntadr", ctypes.c_uint64),
        ("body_pos", ctypes.c_uint64),
        ("body_quat", ctypes.c_uint64),
        ("jnt_type", ctypes.c_uint64),
        ("jnt_qposadr", ctypes.c_uint64),
        ("jnt_pos", ctypes.c_uint64),
        ("jnt_axis", ctypes.c_uint64),
        ("qpos_in", ctypes.c_uint64),
        ("mocap_pos_in", ctypes.c_uint64),
        ("mocap_quat_in", ctypes.c_uint64),
        ("xpos_out", ctypes.c_uint64),
        ("xquat_out", ctypes.c_uint64),
        ("xanchor_out", ctypes.c_uint64),
        ("xaxis_out", ctypes.c_uint64),
        ("s0_qpos0", ctypes.c_int32),
        ("s0_bpos", ctypes.c_int32),
        ("s0_bquat", ctypes.c_int32),
        ("s0_jpos", ctypes.c_int32),
        ("s0_jaxis", ctypes.c_int32),
        ("s0_qpos", ctypes.c_int32),
        ("s0_mpos", ctypes.c_int32),
        ("s0_mquat", ctypes.c_int32),
        ("s0_xpos", ctypes.c_int32),
        ("s0_xquat", ctypes.c_int32),
        ("s0_xanc", ctypes.c_int32),
        ("s0_xax", ctypes.c_int32),
    ]


class _ComvelTopoArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("ntopo", ctypes.c_int32),
        ("nbody", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("jt_free", ctypes.c_int32),
        ("jt_ball", ctypes.c_int32),
        ("has_root", ctypes.c_int32),
        ("has_sleep", ctypes.c_int32),
        ("s0_qvel", ctypes.c_int32),
        ("s0_cdof", ctypes.c_int32),
        ("s0_cvel", ctypes.c_int32),
        ("s0_cdofdot", ctypes.c_int32),
        ("s0_awake", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("topo_bodies", ctypes.c_uint64),
        ("topo_parents", ctypes.c_uint64),
        ("body_jntnum", ctypes.c_uint64),
        ("body_jntadr", ctypes.c_uint64),
        ("body_dofadr", ctypes.c_uint64),
        ("body_treeid", ctypes.c_uint64),
        ("jnt_type", ctypes.c_uint64),
        ("qvel_in", ctypes.c_uint64),
        ("cdof_in", ctypes.c_uint64),
        ("tree_awake_in", ctypes.c_uint64),
        ("cvel_out", ctypes.c_uint64),
        ("cdof_dot_out", ctypes.c_uint64),
    ]


class _CaccTopoArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("ntopo", ctypes.c_int32),
        ("nbody", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("flg_acc", ctypes.c_int32),
        ("has_world", ctypes.c_int32),
        ("grav_len", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("topo_bodies", ctypes.c_uint64),
        ("body_parentid", ctypes.c_uint64),
        ("body_dofnum", ctypes.c_uint64),
        ("body_dofadr", ctypes.c_uint64),
        ("qvel_in", ctypes.c_uint64),
        ("qacc_in", ctypes.c_uint64),
        ("cdof_in", ctypes.c_uint64),
        ("cdof_dot_in", ctypes.c_uint64),
        ("gravity_in", ctypes.c_uint64),
        ("cacc_out", ctypes.c_uint64),
        ("s0_qvel", ctypes.c_int32),
        ("s0_qacc", ctypes.c_int32),
        ("s0_cdof", ctypes.c_int32),
        ("s0_cdofdot", ctypes.c_int32),
        ("s0_cacc", ctypes.c_int32),
        ("pad1", ctypes.c_int32),
    ]


def _compile_topo_kernel(device, runtime, cache_key: tuple, kernel_name: str, src: str) -> int | None:
    cached = _TOPO_COLLAPSE_CACHE.get(cache_key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    cache_dir = wp.config.kernel_cache_dir
    if not cache_dir:
        return None

    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_topo_collapse_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _TOPO_COLLAPSE_CACHE[cache_key] = (mod_int, fn_int)
    return fn_int


def _compile_kin_branch_topo(device, runtime) -> int | None:
    kernel_name = "hip_kin_branch_topo_coal"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct KinBranchTopoArgs {{
    int nworld, ntopo, nbody, njnt, jt_free, jt_ball, jt_slide, jt_hinge;
    int qpos0_len, bpos_len, bquat_len, jpos_len, jaxis_len, pad0;
    uint64_t topo_bodies, qpos0, body_parentid, body_mocapid, body_jntnum, body_jntadr;
    uint64_t body_pos, body_quat, jnt_type, jnt_qposadr, jnt_pos, jnt_axis;
    uint64_t qpos_in, mocap_pos_in, mocap_quat_in;
    uint64_t xpos_out, xquat_out, xanchor_out, xaxis_out;
    int s0_qpos0, s0_bpos, s0_bquat, s0_jpos, s0_jaxis;
    int s0_qpos, s0_mpos, s0_mquat, s0_xpos, s0_xquat, s0_xanc, s0_xax;
}};

__device__ __forceinline__ void _rot_vec_quat(
    float vx, float vy, float vz, float4 q,
    float& ox, float& oy, float& oz
) {{
    const float dot_uv = q.y * vx + q.z * vy + q.w * vz;
    const float dot_uu = q.y * q.y + q.z * q.z + q.w * q.w;
    const float s2_uu = q.x * q.x - dot_uu;
    const float cx = q.z * vz - q.w * vy;
    const float cy = q.w * vx - q.y * vz;
    const float cz = q.y * vy - q.z * vx;
    ox = 2.0f * (dot_uv * q.y + q.x * cx) + s2_uu * vx;
    oy = 2.0f * (dot_uv * q.z + q.x * cy) + s2_uu * vy;
    oz = 2.0f * (dot_uv * q.w + q.x * cz) + s2_uu * vz;
}}

__device__ __forceinline__ float4 _mul_quat(float4 a, float4 b) {{
    return make_float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}}

__device__ __forceinline__ float4 _norm_quat(float4 q) {{
    const float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    return make_float4(q.x * inv, q.y * inv, q.z * inv, q.w * inv);
}}

// 16 worlds per wave32, 2 waves = 32 worlds per 64-thread block, 100% coalesced LDS-staged stores
extern "C" __launch_bounds__(64) __global__ void {kernel_name}(KinBranchTopoArgs a)
{{
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int w_base = static_cast<int>((blockIdx.x * 2u + wave) * 16u);
    const int nw = (w_base < a.nworld) ? (((a.nworld - w_base) < 16) ? (a.nworld - w_base) : 16) : 0;

    const int nbody = a.nbody;
    const int njnt = a.njnt;
    const int xpos_n = nbody * 3;
    const int xquat_n = nbody * 4;
    const int xanc_n = njnt * 3;
    const int xax_n = njnt * 3;
    const int per_wave_floats = 16 * (xpos_n + xquat_n + xanc_n + xax_n);

    extern __shared__ float smem[];
    float* __restrict__ s_xpos = smem + wave * per_wave_floats;
    float* __restrict__ s_xquat = s_xpos + 16 * xpos_n;
    float* __restrict__ s_xanc = s_xquat + 16 * xquat_n;
    float* __restrict__ s_xax = s_xanc + 16 * xanc_n;

    if (lane < nw) {{
        const int w = w_base + lane;
        const int* __restrict__ topo = reinterpret_cast<const int*>(a.topo_bodies);
        const int* __restrict__ body_parentid = reinterpret_cast<const int*>(a.body_parentid);
        const int* __restrict__ body_mocapid = reinterpret_cast<const int*>(a.body_mocapid);
        const int* __restrict__ body_jntnum = reinterpret_cast<const int*>(a.body_jntnum);
        const int* __restrict__ body_jntadr = reinterpret_cast<const int*>(a.body_jntadr);
        const int* __restrict__ jnt_type = reinterpret_cast<const int*>(a.jnt_type);
        const int* __restrict__ jnt_qposadr = reinterpret_cast<const int*>(a.jnt_qposadr);

        const float* __restrict__ qpos0_w = reinterpret_cast<const float*>(a.qpos0) + static_cast<size_t>((a.qpos0_len > 1) ? (w % a.qpos0_len) : 0) * static_cast<size_t>(a.s0_qpos0);
        const float* __restrict__ bpos_w = reinterpret_cast<const float*>(a.body_pos) + static_cast<size_t>((a.bpos_len > 1) ? (w % a.bpos_len) : 0) * static_cast<size_t>(a.s0_bpos);
        const float4* __restrict__ bquat_w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.body_quat) + static_cast<size_t>((a.bquat_len > 1) ? (w % a.bquat_len) : 0) * static_cast<size_t>(a.s0_bquat));
        const float* __restrict__ jpos_w = reinterpret_cast<const float*>(a.jnt_pos) + static_cast<size_t>((a.jpos_len > 1) ? (w % a.jpos_len) : 0) * static_cast<size_t>(a.s0_jpos);
        const float* __restrict__ jaxis_w = reinterpret_cast<const float*>(a.jnt_axis) + static_cast<size_t>((a.jaxis_len > 1) ? (w % a.jaxis_len) : 0) * static_cast<size_t>(a.s0_jaxis);

        const float* __restrict__ qpos_w = reinterpret_cast<const float*>(a.qpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qpos);
        const float* __restrict__ mpos_w = reinterpret_cast<const float*>(a.mocap_pos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mpos);
        const float4* __restrict__ mquat_w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.mocap_quat_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mquat));

        const float* __restrict__ g_xpos_w = reinterpret_cast<const float*>(a.xpos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xpos);
        const float4* __restrict__ g_xquat_w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.xquat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xquat));

        float* __restrict__ l_xpos = s_xpos + lane * xpos_n;
        float* __restrict__ l_xquat = s_xquat + lane * xquat_n;
        float* __restrict__ l_xanc = s_xanc + lane * xanc_n;
        float* __restrict__ l_xax = s_xax + lane * xax_n;

        // Seed body 0 from global (written by _kinematics_root)
        l_xpos[0] = g_xpos_w[0]; l_xpos[1] = g_xpos_w[1]; l_xpos[2] = g_xpos_w[2];
        const float4 q0 = g_xquat_w[0];
        l_xquat[0] = q0.x; l_xquat[1] = q0.y; l_xquat[2] = q0.z; l_xquat[3] = q0.w;

        int prev_body = 0;
        float prev_px = l_xpos[0], prev_py = l_xpos[1], prev_pz = l_xpos[2];
        float4 prev_q = q0;

        for (int i = 0; i < a.ntopo; ++i) {{
            const int bodyid = topo[i];
            const int pid = body_parentid[bodyid];
            int jntadr = body_jntadr[bodyid];
            const int jntnum = body_jntnum[bodyid];

            if (jntnum == 1 && jnt_type[jntadr] == a.jt_free) {{
                const int qadr = jnt_qposadr[jntadr];
                const float px = qpos_w[qadr + 0];
                const float py = qpos_w[qadr + 1];
                const float pz = qpos_w[qadr + 2];
                const float4 xq = _norm_quat(make_float4(qpos_w[qadr + 3], qpos_w[qadr + 4], qpos_w[qadr + 5], qpos_w[qadr + 6]));
                l_xpos[bodyid * 3 + 0] = px; l_xpos[bodyid * 3 + 1] = py; l_xpos[bodyid * 3 + 2] = pz;
                l_xquat[bodyid * 4 + 0] = xq.x; l_xquat[bodyid * 4 + 1] = xq.y; l_xquat[bodyid * 4 + 2] = xq.z; l_xquat[bodyid * 4 + 3] = xq.w;
                l_xanc[jntadr * 3 + 0] = px; l_xanc[jntadr * 3 + 1] = py; l_xanc[jntadr * 3 + 2] = pz;
                l_xax[jntadr * 3 + 0] = jaxis_w[jntadr * 3 + 0];
                l_xax[jntadr * 3 + 1] = jaxis_w[jntadr * 3 + 1];
                l_xax[jntadr * 3 + 2] = jaxis_w[jntadr * 3 + 2];
                prev_body = bodyid;
                prev_px = px; prev_py = py; prev_pz = pz;
                prev_q = xq;
                continue;
            }}

            const int mocapid = body_mocapid[bodyid];
            float px, py, pz;
            float4 xq;
            if (mocapid >= 0) {{
                px = mpos_w[mocapid * 3 + 0];
                py = mpos_w[mocapid * 3 + 1];
                pz = mpos_w[mocapid * 3 + 2];
                xq = mquat_w[mocapid];
            }} else {{
                px = bpos_w[bodyid * 3 + 0];
                py = bpos_w[bodyid * 3 + 1];
                pz = bpos_w[bodyid * 3 + 2];
                xq = bquat_w[bodyid];
            }}

            if (pid >= 0) {{
                float ppx, ppy, ppz;
                float4 pq;
                if (pid == prev_body) {{
                    ppx = prev_px; ppy = prev_py; ppz = prev_pz;
                    pq = prev_q;
                }} else {{
                    ppx = l_xpos[pid * 3 + 0];
                    ppy = l_xpos[pid * 3 + 1];
                    ppz = l_xpos[pid * 3 + 2];
                    pq = make_float4(l_xquat[pid * 4 + 0], l_xquat[pid * 4 + 1], l_xquat[pid * 4 + 2], l_xquat[pid * 4 + 3]);
                }}
                float rx, ry, rz;
                _rot_vec_quat(px, py, pz, pq, rx, ry, rz);
                px = rx + ppx; py = ry + ppy; pz = rz + ppz;
                xq = _mul_quat(pq, xq);
            }}

            for (int j = 0; j < jntnum; ++j) {{
                const int qadr = jnt_qposadr[jntadr];
                const int jt = jnt_type[jntadr];
                const float jpx = jpos_w[jntadr * 3 + 0];
                const float jpy = jpos_w[jntadr * 3 + 1];
                const float jpz = jpos_w[jntadr * 3 + 2];
                const float jax = jaxis_w[jntadr * 3 + 0];
                const float jay = jaxis_w[jntadr * 3 + 1];
                const float jaz = jaxis_w[jntadr * 3 + 2];
                float rx, ry, rz;
                _rot_vec_quat(jpx, jpy, jpz, xq, rx, ry, rz);
                const float xanc_x = rx + px;
                const float xanc_y = ry + py;
                const float xanc_z = rz + pz;
                float xax_x, xax_y, xax_z;
                _rot_vec_quat(jax, jay, jaz, xq, xax_x, xax_y, xax_z);

                if (jt == a.jt_ball) {{
                    const float4 qloc = _norm_quat(make_float4(qpos_w[qadr + 0], qpos_w[qadr + 1], qpos_w[qadr + 2], qpos_w[qadr + 3]));
                    xq = _mul_quat(xq, qloc);
                    float ox, oy, oz;
                    _rot_vec_quat(jpx, jpy, jpz, xq, ox, oy, oz);
                    px = xanc_x - ox; py = xanc_y - oy; pz = xanc_z - oz;
                }} else if (jt == a.jt_slide) {{
                    const float d = qpos_w[qadr] - qpos0_w[qadr];
                    px += xax_x * d; py += xax_y * d; pz += xax_z * d;
                }} else if (jt == a.jt_hinge) {{
                    const float half = (qpos_w[qadr] - qpos0_w[qadr]) * 0.5f;
                    const float s = sinf(half);
                    const float c = cosf(half);
                    const float4 qloc = make_float4(c, jax * s, jay * s, jaz * s);
                    xq = _mul_quat(xq, qloc);
                    float ox, oy, oz;
                    _rot_vec_quat(jpx, jpy, jpz, xq, ox, oy, oz);
                    px = xanc_x - ox; py = xanc_y - oy; pz = xanc_z - oz;
                }}

                l_xanc[jntadr * 3 + 0] = xanc_x; l_xanc[jntadr * 3 + 1] = xanc_y; l_xanc[jntadr * 3 + 2] = xanc_z;
                l_xax[jntadr * 3 + 0] = xax_x; l_xax[jntadr * 3 + 1] = xax_y; l_xax[jntadr * 3 + 2] = xax_z;
                ++jntadr;
            }}

            xq = _norm_quat(xq);
            l_xpos[bodyid * 3 + 0] = px; l_xpos[bodyid * 3 + 1] = py; l_xpos[bodyid * 3 + 2] = pz;
            l_xquat[bodyid * 4 + 0] = xq.x; l_xquat[bodyid * 4 + 1] = xq.y; l_xquat[bodyid * 4 + 2] = xq.z; l_xquat[bodyid * 4 + 3] = xq.w;
            prev_body = bodyid;
            prev_px = px; prev_py = py; prev_pz = pz;
            prev_q = xq;
        }}
    }}
    __syncthreads();

    if (nw > 0) {{
        float* __restrict__ g_xpos = reinterpret_cast<float*>(a.xpos_out) + static_cast<size_t>(w_base) * static_cast<size_t>(xpos_n);
        float* __restrict__ g_xquat = reinterpret_cast<float*>(a.xquat_out) + static_cast<size_t>(w_base) * static_cast<size_t>(xquat_n);
        float* __restrict__ g_xanc = reinterpret_cast<float*>(a.xanchor_out) + static_cast<size_t>(w_base) * static_cast<size_t>(xanc_n);
        float* __restrict__ g_xax = reinterpret_cast<float*>(a.xaxis_out) + static_cast<size_t>(w_base) * static_cast<size_t>(xax_n);

        const int tot_xpos = nw * xpos_n;
        for (int idx = lane; idx < tot_xpos; idx += 32) g_xpos[idx] = s_xpos[idx];
        const int tot_xquat = nw * xquat_n;
        for (int idx = lane; idx < tot_xquat; idx += 32) g_xquat[idx] = s_xquat[idx];
        const int tot_xanc = nw * xanc_n;
        for (int idx = lane; idx < tot_xanc; idx += 32) g_xanc[idx] = s_xanc[idx];
        const int tot_xax = nw * xax_n;
        for (int idx = lane; idx < tot_xax; idx += 32) g_xax[idx] = s_xax[idx];
    }}
}}
"""
    return _compile_topo_kernel(device, runtime, (device.ordinal, "kin_branch_coal"), kernel_name, src)


def _compile_comvel_topo(device, runtime, has_root: bool, has_sleep: bool) -> int | None:
    kernel_name = f"hip_comvel_topo_coal_{int(has_root)}_{int(has_sleep)}"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct ComvelTopoArgs {{
    int nworld, ntopo, nbody, nv, jt_free, jt_ball, has_root, has_sleep;
    int s0_qvel, s0_cdof, s0_cvel, s0_cdofdot, s0_awake, pad0;
    uint64_t topo_bodies, topo_parents, body_jntnum, body_jntadr, body_dofadr, body_treeid, jnt_type;
    uint64_t qvel_in, cdof_in, tree_awake_in, cvel_out, cdof_dot_out;
}};

__device__ __forceinline__ void _motion_cross_store(
    float u0, float u1, float u2, float u3, float u4, float u5,
    float v0, float v1, float v2, float v3, float v4, float v5,
    float* __restrict__ dst
) {{
    dst[0] = u1 * v2 - u2 * v1;
    dst[1] = u2 * v0 - u0 * v2;
    dst[2] = u0 * v1 - u1 * v0;
    dst[3] = (u4 * v2 - u5 * v1) + (u1 * v5 - u2 * v4);
    dst[4] = (u5 * v0 - u3 * v2) + (u2 * v3 - u0 * v5);
    dst[5] = (u3 * v1 - u4 * v0) + (u0 * v4 - u1 * v3);
}}

// 16 worlds per wave32, 2 waves = 32 worlds per 64-thread block, 100% coalesced LDS load + in-place store
extern "C" __launch_bounds__(64) __global__ void {kernel_name}(ComvelTopoArgs a)
{{
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int w_base = static_cast<int>((blockIdx.x * 2u + wave) * 16u);
    const int nw = (w_base < a.nworld) ? (((a.nworld - w_base) < 16) ? (a.nworld - w_base) : 16) : 0;

    const int nbody = a.nbody;
    const int nv = a.nv;
    const int cdof_n = nv * 6;
    const int cvel_n = nbody * 6;
    const int per_wave_floats = 16 * (cdof_n + cvel_n + nv);

    extern __shared__ float smem[];
    float* __restrict__ s_cdof = smem + wave * per_wave_floats;
    float* __restrict__ s_cvel = s_cdof + 16 * cdof_n;
    float* __restrict__ s_qvel = s_cvel + 16 * cvel_n;

    if (nw > 0) {{
        const float* __restrict__ g_cdof = reinterpret_cast<const float*>(a.cdof_in) + static_cast<size_t>(w_base) * static_cast<size_t>(cdof_n);
        const float* __restrict__ g_qvel = reinterpret_cast<const float*>(a.qvel_in) + static_cast<size_t>(w_base) * static_cast<size_t>(nv);
        const int tot_cdof = nw * cdof_n;
        for (int idx = lane; idx < tot_cdof; idx += 32) s_cdof[idx] = g_cdof[idx];
        const int tot_qvel = nw * nv;
        for (int idx = lane; idx < tot_qvel; idx += 32) s_qvel[idx] = g_qvel[idx];
    }}
    __syncthreads();

    if (lane < nw) {{
        const int w = w_base + lane;
        const int* __restrict__ topo = reinterpret_cast<const int*>(a.topo_bodies);
        const int* __restrict__ parents = reinterpret_cast<const int*>(a.topo_parents);
        const int* __restrict__ body_jntnum = reinterpret_cast<const int*>(a.body_jntnum);
        const int* __restrict__ body_jntadr = reinterpret_cast<const int*>(a.body_jntadr);
        const int* __restrict__ body_dofadr = reinterpret_cast<const int*>(a.body_dofadr);
        const int* __restrict__ body_treeid = reinterpret_cast<const int*>(a.body_treeid);
        const int* __restrict__ jnt_type = reinterpret_cast<const int*>(a.jnt_type);
        const int* __restrict__ awake_w = {("reinterpret_cast<const int*>(a.tree_awake_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_awake)" if has_sleep else "nullptr")};

        const float* __restrict__ l_qvel = s_qvel + lane * nv;
        float* __restrict__ l_cdof = s_cdof + lane * cdof_n;
        float* __restrict__ l_cvel = s_cvel + lane * cvel_n;

        l_cvel[0] = 0.0f; l_cvel[1] = 0.0f; l_cvel[2] = 0.0f;
        l_cvel[3] = 0.0f; l_cvel[4] = 0.0f; l_cvel[5] = 0.0f;

        int prev_body = 0;
        float cv0 = 0.0f, cv1 = 0.0f, cv2 = 0.0f, cv3 = 0.0f, cv4 = 0.0f, cv5 = 0.0f;

        for (int i = 0; i < a.ntopo; ++i) {{
            const int bodyid = topo[i];
            if constexpr ({1 if has_sleep else 0}) {{
                const int tid = body_treeid[bodyid];
                if (tid >= 0 && awake_w[tid] == 0) {{
                    prev_body = -1;
                    continue;
                }}
            }}
            const int pid = parents[i];
            if (pid == 0) {{
                cv0 = cv1 = cv2 = cv3 = cv4 = cv5 = 0.0f;
            }} else if (pid != prev_body) {{
                const float* __restrict__ pc = l_cvel + pid * 6;
                cv0 = pc[0]; cv1 = pc[1]; cv2 = pc[2];
                cv3 = pc[3]; cv4 = pc[4]; cv5 = pc[5];
            }}

            int dofid = body_dofadr[bodyid];
            const int jntid = body_jntadr[bodyid];
            const int jntnum = body_jntnum[bodyid];

            for (int j = jntid; j < jntid + jntnum; ++j) {{
                const int jt = jnt_type[j];
                if (jt == a.jt_free) {{
                    for (int k = 0; k < 3; ++k) {{
                        const float qv = l_qvel[dofid + k];
                        float* __restrict__ cd = l_cdof + (dofid + k) * 6;
                        cv0 += cd[0] * qv; cv1 += cd[1] * qv; cv2 += cd[2] * qv;
                        cv3 += cd[3] * qv; cv4 += cd[4] * qv; cv5 += cd[5] * qv;
                        cd[0] = 0.0f; cd[1] = 0.0f; cd[2] = 0.0f;
                        cd[3] = 0.0f; cd[4] = 0.0f; cd[5] = 0.0f;
                    }}
                    float d3[6], d4[6], d5[6];
                    for (int m = 0; m < 6; ++m) {{
                        d3[m] = l_cdof[(dofid + 3) * 6 + m];
                        d4[m] = l_cdof[(dofid + 4) * 6 + m];
                        d5[m] = l_cdof[(dofid + 5) * 6 + m];
                    }}
                    _motion_cross_store(cv0, cv1, cv2, cv3, cv4, cv5, d3[0], d3[1], d3[2], d3[3], d3[4], d3[5], l_cdof + (dofid + 3) * 6);
                    _motion_cross_store(cv0, cv1, cv2, cv3, cv4, cv5, d4[0], d4[1], d4[2], d4[3], d4[4], d4[5], l_cdof + (dofid + 4) * 6);
                    _motion_cross_store(cv0, cv1, cv2, cv3, cv4, cv5, d5[0], d5[1], d5[2], d5[3], d5[4], d5[5], l_cdof + (dofid + 5) * 6);
                    const float q3 = l_qvel[dofid + 3], q4 = l_qvel[dofid + 4], q5 = l_qvel[dofid + 5];
                    cv0 += d3[0] * q3 + d4[0] * q4 + d5[0] * q5;
                    cv1 += d3[1] * q3 + d4[1] * q4 + d5[1] * q5;
                    cv2 += d3[2] * q3 + d4[2] * q4 + d5[2] * q5;
                    cv3 += d3[3] * q3 + d4[3] * q4 + d5[3] * q5;
                    cv4 += d3[4] * q3 + d4[4] * q4 + d5[4] * q5;
                    cv5 += d3[5] * q3 + d4[5] * q4 + d5[5] * q5;
                    dofid += 6;
                }} else if (jt == a.jt_ball) {{
                    float d0[6], d1[6], d2[6];
                    for (int m = 0; m < 6; ++m) {{
                        d0[m] = l_cdof[(dofid + 0) * 6 + m];
                        d1[m] = l_cdof[(dofid + 1) * 6 + m];
                        d2[m] = l_cdof[(dofid + 2) * 6 + m];
                    }}
                    _motion_cross_store(cv0, cv1, cv2, cv3, cv4, cv5, d0[0], d0[1], d0[2], d0[3], d0[4], d0[5], l_cdof + (dofid + 0) * 6);
                    _motion_cross_store(cv0, cv1, cv2, cv3, cv4, cv5, d1[0], d1[1], d1[2], d1[3], d1[4], d1[5], l_cdof + (dofid + 1) * 6);
                    _motion_cross_store(cv0, cv1, cv2, cv3, cv4, cv5, d2[0], d2[1], d2[2], d2[3], d2[4], d2[5], l_cdof + (dofid + 2) * 6);
                    const float q0 = l_qvel[dofid + 0], q1 = l_qvel[dofid + 1], q2 = l_qvel[dofid + 2];
                    cv0 += d0[0] * q0 + d1[0] * q1 + d2[0] * q2;
                    cv1 += d0[1] * q0 + d1[1] * q1 + d2[1] * q2;
                    cv2 += d0[2] * q0 + d1[2] * q1 + d2[2] * q2;
                    cv3 += d0[3] * q0 + d1[3] * q1 + d2[3] * q2;
                    cv4 += d0[4] * q0 + d1[4] * q1 + d2[4] * q2;
                    cv5 += d0[5] * q0 + d1[5] * q1 + d2[5] * q2;
                    dofid += 3;
                }} else {{
                    float* __restrict__ cd = l_cdof + dofid * 6;
                    const float c0 = cd[0], c1 = cd[1], c2 = cd[2], c3 = cd[3], c4 = cd[4], c5 = cd[5];
                    _motion_cross_store(cv0, cv1, cv2, cv3, cv4, cv5, c0, c1, c2, c3, c4, c5, cd);
                    const float qv = l_qvel[dofid];
                    cv0 += c0 * qv; cv1 += c1 * qv; cv2 += c2 * qv;
                    cv3 += c3 * qv; cv4 += c4 * qv; cv5 += c5 * qv;
                    dofid += 1;
                }}
            }}

            float* __restrict__ co = l_cvel + bodyid * 6;
            co[0] = cv0; co[1] = cv1; co[2] = cv2;
            co[3] = cv3; co[4] = cv4; co[5] = cv5;
            prev_body = bodyid;
        }}
    }}
    __syncthreads();

    if (nw > 0) {{
        float* __restrict__ g_cdofdot = reinterpret_cast<float*>(a.cdof_dot_out) + static_cast<size_t>(w_base) * static_cast<size_t>(cdof_n);
        float* __restrict__ g_cvel = reinterpret_cast<float*>(a.cvel_out) + static_cast<size_t>(w_base) * static_cast<size_t>(cvel_n);
        const int tot_cdof = nw * cdof_n;
        for (int idx = lane; idx < tot_cdof; idx += 32) g_cdofdot[idx] = s_cdof[idx];
        const int tot_cvel = nw * cvel_n;
        for (int idx = lane; idx < tot_cvel; idx += 32) g_cvel[idx] = s_cvel[idx];
    }}
}}
"""
    return _compile_topo_kernel(device, runtime, (device.ordinal, "comvel_coal", has_root, has_sleep), kernel_name, src)


def _compile_cacc_topo(device, runtime, flg_acc: bool, has_world: bool) -> int | None:
    kernel_name = f"hip_cacc_topo_coal_{int(flg_acc)}_{int(has_world)}"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct CaccTopoArgs {{
    int nworld, ntopo, nbody, nv, flg_acc, has_world, grav_len, pad0;
    uint64_t topo_bodies, body_parentid, body_dofnum, body_dofadr;
    uint64_t qvel_in, qacc_in, cdof_in, cdof_dot_in, gravity_in, cacc_out;
    int s0_qvel, s0_qacc, s0_cdof, s0_cdofdot, s0_cacc, pad1;
}};

// 16 worlds per wave32, 2 waves = 32 worlds per 64-thread block, 100% coalesced LDS load & store
extern "C" __launch_bounds__(64) __global__ void {kernel_name}(CaccTopoArgs a)
{{
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int w_base = static_cast<int>((blockIdx.x * 2u + wave) * 16u);
    const int nw = (w_base < a.nworld) ? (((a.nworld - w_base) < 16) ? (a.nworld - w_base) : 16) : 0;

    const int nbody = a.nbody;
    const int nv = a.nv;
    const int cdof_n = nv * 6;
    const int cacc_n = nbody * 6;
    const int per_wave_floats = 16 * (cdof_n + cacc_n + nv);

    extern __shared__ float smem[];
    float* __restrict__ s_cdofdot = smem + wave * per_wave_floats;
    float* __restrict__ s_cacc = s_cdofdot + 16 * cdof_n;
    float* __restrict__ s_qvel = s_cacc + 16 * cacc_n;

    if (nw > 0) {{
        const float* __restrict__ g_cdofdot = reinterpret_cast<const float*>(a.cdof_dot_in) + static_cast<size_t>(w_base) * static_cast<size_t>(cdof_n);
        const float* __restrict__ g_qvel = reinterpret_cast<const float*>(a.qvel_in) + static_cast<size_t>(w_base) * static_cast<size_t>(nv);
        const int tot_cdof = nw * cdof_n;
        for (int idx = lane; idx < tot_cdof; idx += 32) s_cdofdot[idx] = g_cdofdot[idx];
        const int tot_qvel = nw * nv;
        for (int idx = lane; idx < tot_qvel; idx += 32) s_qvel[idx] = g_qvel[idx];
    }}
    __syncthreads();

    if (lane < nw) {{
        const int w = w_base + lane;
        const int* __restrict__ topo = reinterpret_cast<const int*>(a.topo_bodies);
        const int* __restrict__ body_parentid = reinterpret_cast<const int*>(a.body_parentid);
        const int* __restrict__ body_dofnum = reinterpret_cast<const int*>(a.body_dofnum);
        const int* __restrict__ body_dofadr = reinterpret_cast<const int*>(a.body_dofadr);

        const float* __restrict__ l_qvel = s_qvel + lane * nv;
        const float* __restrict__ l_cdofdot = s_cdofdot + lane * cdof_n;
        float* __restrict__ l_cacc = s_cacc + lane * cacc_n;
        const float* __restrict__ qacc_w = {("reinterpret_cast<const float*>(a.qacc_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qacc)" if flg_acc else "nullptr")};
        const float* __restrict__ cdof_w = {("reinterpret_cast<const float*>(a.cdof_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_cdof)" if flg_acc else "nullptr")};

        int prev_body = 0;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f;
        if constexpr ({1 if has_world else 0}) {{
            const float* __restrict__ grav = reinterpret_cast<const float*>(a.gravity_in) + ((a.grav_len > 1) ? (w % a.grav_len) : 0) * 3;
            c3 = -grav[0]; c4 = -grav[1]; c5 = -grav[2];
        }}
        l_cacc[0] = c0; l_cacc[1] = c1; l_cacc[2] = c2;
        l_cacc[3] = c3; l_cacc[4] = c4; l_cacc[5] = c5;

        for (int i = 0; i < a.ntopo; ++i) {{
            const int bodyid = topo[i];
            const int pid = body_parentid[bodyid];
            if (pid != prev_body) {{
                const float* __restrict__ pc = l_cacc + pid * 6;
                c0 = pc[0]; c1 = pc[1]; c2 = pc[2];
                c3 = pc[3]; c4 = pc[4]; c5 = pc[5];
            }}
            const int dofnum = body_dofnum[bodyid];
            const int dofadr = body_dofadr[bodyid];
            for (int j = 0; j < dofnum; ++j) {{
                const int d = dofadr + j;
                const float qv = l_qvel[d];
                const float* __restrict__ cdd = l_cdofdot + d * 6;
                c0 += cdd[0] * qv; c1 += cdd[1] * qv; c2 += cdd[2] * qv;
                c3 += cdd[3] * qv; c4 += cdd[4] * qv; c5 += cdd[5] * qv;
                if constexpr ({1 if flg_acc else 0}) {{
                    const float qa = qacc_w[d];
                    const float* __restrict__ cd = cdof_w + d * 6;
                    c0 += cd[0] * qa; c1 += cd[1] * qa; c2 += cd[2] * qa;
                    c3 += cd[3] * qa; c4 += cd[4] * qa; c5 += cd[5] * qa;
                }}
            }}
            float* __restrict__ co = l_cacc + bodyid * 6;
            co[0] = c0; co[1] = c1; co[2] = c2;
            co[3] = c3; co[4] = c4; co[5] = c5;
            prev_body = bodyid;
        }}
    }}
    __syncthreads();

    if (nw > 0) {{
        float* __restrict__ g_cacc = reinterpret_cast<float*>(a.cacc_out) + static_cast<size_t>(w_base) * static_cast<size_t>(cacc_n);
        const int tot_cacc = nw * cacc_n;
        for (int idx = lane; idx < tot_cacc; idx += 32) g_cacc[idx] = s_cacc[idx];
    }}
}}
"""
    return _compile_topo_kernel(device, runtime, (device.ordinal, "cacc_coal", flg_acc, has_world), kernel_name, src)


def _plan_pass22_shared_tree_collapse(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 22: Collapse shared-trunk multi-branch kinematics/comvel/cacc into 1-thread/world topological passes."""
    if not parent_graph or os.environ.get("WARP_HIP_SHARED_TREE_COLLAPSE", "1") == "0":
        return 0

    import struct  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    written_ptrs: set[int] = set()
    for pki in p_kernels.values():
        rw = _RW_REGISTRY.get(pki.func)
        if rw is None or len(rw[1]) >= len(rw[0]):
            continue
        for widx in rw[1]:
            wd = _read_array_desc(pki.kernel_params, widx)
            if wd is not None and wd.data:
                written_ptrs.add(int(wd.data))

    p_fwd, p_rev = _build_adj(p_edges)
    _TR = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD)

    def _prev_kernel(node: int) -> _KernelNodeInfo | None:
        cur = node
        visited = {cur}
        for _ in range(8):
            preds = p_rev.get(cur, ())
            if len(preds) != 1:
                return None
            prv = preds[0]
            if prv in visited or len(p_fwd.get(prv, ())) != 1:
                return None
            visited.add(prv)
            if prv in p_kernels:
                return p_kernels[prv]
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(prv))) in _TR:
                cur = prv
                continue
            return None
        return None

    def _extract_shared_topo(bstart_d, branches_d, nbranch: int, nbody: int) -> tuple[list[int], list[int]] | None:
        if nbranch < 2 or nbranch > 64 or nbody <= 0 or nbody > 64:
            return None
        if int(bstart_d.data) in written_ptrs or int(branches_d.data) in written_ptrs:
            return None
        if bstart_d.strides[0] != 4 or branches_d.strides[0] != 4:
            return None
        if int(bstart_d.shape[0]) < nbranch + 1:
            return None
        raw_st = _hip_memcpy_d2h(int(bstart_d.data), (nbranch + 1) * 4)
        if raw_st is None or len(raw_st) != (nbranch + 1) * 4:
            return None
        starts = struct.unpack(f"<{nbranch + 1}i", raw_st)
        total_len = starts[nbranch]
        if total_len <= 0 or total_len > int(branches_d.shape[0]) or total_len > 2048:
            return None
        raw_br = _hip_memcpy_d2h(int(branches_d.data), total_len * 4)
        if raw_br is None or len(raw_br) != total_len * 4:
            return None
        branches = struct.unpack(f"<{total_len}i", raw_br)
        topo_bodies: list[int] = []
        topo_parents: list[int] = []
        parent_map: dict[int, int] = {}
        for b in range(nbranch):
            st, en = starts[b], starts[b + 1]
            if st < 0 or en < st or en > total_len:
                return None
            for k in range(st, en):
                bid = branches[k]
                if bid <= 0 or bid >= nbody:
                    return None
                par = 0 if k == st else branches[k - 1]
                if bid in parent_map:
                    if parent_map[bid] != par:
                        return None
                else:
                    parent_map[bid] = par
                    topo_bodies.append(bid)
                    topo_parents.append(par)
        if not topo_bodies or len(topo_bodies) > 64 or total_len <= len(topo_bodies):
            return None
        return topo_bodies, topo_parents

    collapsed = 0
    used_nodes: set[int] = set()

    for node, ki in p_kernels.items():
        if node in used_nodes:
            continue

        # 1. _kinematics_branch
        if ki.func in _KIN_BRANCH_REGISTRY:
            km = _KIN_BRANCH_REGISTRY[ki.func]
            kb = _read_launch_bounds(ki.kernel_params, 2)
            if kb is None:
                continue
            nworld, nbranch = int(kb.shape[0]), int(kb.shape[1])
            if nworld < 256 or nbranch < 2:
                continue
            ds = [_read_array_desc(ki.kernel_params, i) for i in range(20)]
            if any(d is None or (idx not in (14, 15) and not d.data) for idx, d in enumerate(ds)):
                continue
            (
                qpos0, bpar, bmoc, bjnum, bjadr, bpos, bquat, jtype, jqadr,
                jpos, jaxis, bbr, bbst, qpos, mpos, mquat, xpos, xquat, xanc, xax,
            ) = ds
            nbody = int(xpos.shape[1])
            njnt = int(xanc.shape[1])
            if nbody > 24 or njnt > 24 or njnt <= 0:
                continue
            topo = _extract_shared_topo(bbst, bbr, nbranch, nbody)
            if topo is None:
                continue
            topo_bodies, _ = topo
            if len(topo_bodies) != nbody - 1:
                continue
            if any(d.strides[0] != 4 for d in (bpar, bmoc, bjnum, bjadr, jtype, jqadr)):
                continue
            if any(d.strides[1] != 4 for d in (qpos0, qpos)):
                continue
            if any(d.strides[1] != 12 for d in (bpos, jpos, jaxis, xpos, xanc, xax)):
                continue
            if mpos.data and mpos.strides[1] != 12:
                continue
            if any(d.strides[1] != 16 or (int(d.strides[0]) % 16) != 0 for d in (bquat, xquat)):
                continue
            if mquat.data and (mquat.strides[1] != 16 or (int(mquat.strides[0]) % 16) != 0):
                continue
            if (
                int(xpos.strides[0]) != nbody * 12
                or int(xquat.strides[0]) != nbody * 16
                or int(xanc.strides[0]) != njnt * 12
                or int(xax.strides[0]) != njnt * 12
            ):
                continue
            fn_ptr = _compile_kin_branch_topo(device, runtime)
            if not fn_ptr:
                continue
            tbl_bytes = np.array(topo_bodies, dtype=np.int32).tobytes()
            dev_tbl = core.wp_hip_graph_alloc_sideband(ctypes.c_void_p(parent_graph), ctypes.c_size_t(len(tbl_bytes)))
            if not dev_tbl or not _hip_memcpy_h2d(int(dev_tbl), tbl_bytes):
                continue
            args_obj = _KinBranchTopoArgs(
                nworld=nworld, ntopo=len(topo_bodies), nbody=nbody, njnt=njnt,
                jt_free=km["jt_free"], jt_ball=km["jt_ball"], jt_slide=km["jt_slide"], jt_hinge=km["jt_hinge"],
                qpos0_len=int(qpos0.shape[0]), bpos_len=int(bpos.shape[0]), bquat_len=int(bquat.shape[0]),
                jpos_len=int(jpos.shape[0]), jaxis_len=int(jaxis.shape[0]), pad0=0,
                topo_bodies=int(dev_tbl), qpos0=int(qpos0.data), body_parentid=int(bpar.data),
                body_mocapid=int(bmoc.data), body_jntnum=int(bjnum.data), body_jntadr=int(bjadr.data),
                body_pos=int(bpos.data), body_quat=int(bquat.data), jnt_type=int(jtype.data),
                jnt_qposadr=int(jqadr.data), jnt_pos=int(jpos.data), jnt_axis=int(jaxis.data),
                qpos_in=int(qpos.data), mocap_pos_in=int(mpos.data), mocap_quat_in=int(mquat.data),
                xpos_out=int(xpos.data), xquat_out=int(xquat.data), xanchor_out=int(xanc.data), xaxis_out=int(xax.data),
                s0_qpos0=int(qpos0.strides[0]) // 4, s0_bpos=int(bpos.strides[0]) // 4,
                s0_bquat=int(bquat.strides[0]) // 4, s0_jpos=int(jpos.strides[0]) // 4,
                s0_jaxis=int(jaxis.strides[0]) // 4, s0_qpos=int(qpos.strides[0]) // 4,
                s0_mpos=int(mpos.strides[0]) // 4, s0_mquat=int(mquat.strides[0]) // 4,
                s0_xpos=int(xpos.strides[0]) // 4, s0_xquat=int(xquat.strides[0]) // 4,
                s0_xanc=int(xanc.strides[0]) // 4, s0_xax=int(xax.strides[0]) // 4,
            )
            args_size = ctypes.sizeof(_KinBranchTopoArgs)
            host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
            if not host_buf:
                continue
            arg_addr = int(host_buf) + 16
            ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
            ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr
            smem_bytes = 2 * 16 * (nbody * 7 + njnt * 6) * 4
            if _set_kernel_node_info(core, node, fn_ptr, ((nworld + 31) // 32, 1, 1), (64, 1, 1), smem_bytes, int(host_buf), ok_ret):
                used_nodes.add(node)
                collapsed += 1
            continue

        # 2. _comvel_branch (+ optional preceding _comvel_root)
        if ki.func in _COMVEL_BRANCH_REGISTRY:
            cm = _COMVEL_BRANCH_REGISTRY[ki.func]
            cb = _read_launch_bounds(ki.kernel_params, 2)
            if cb is None:
                continue
            nworld, nbranch = int(cb.shape[0]), int(cb.shape[1])
            if nworld < 256 or nbranch < 2:
                continue
            ds = [_read_array_desc(ki.kernel_params, i) for i in range(12)]
            if any(d is None or not d.data for d in ds[:9]) or any(d is None or not d.data for d in ds[10:12]):
                continue
            bjnum, bjadr, bdadr, btid, jtype, bbr, bbst, qvel, cdof, awake, cvel, cdofdot = ds
            has_sleep = bool(cm["enable_sleep"])
            if has_sleep and (awake is None or not awake.data or awake.strides[1] != 4):
                continue
            nbody = int(cvel.shape[1])
            nv = int(qvel.shape[1])
            if nbody > 24 or nv > 24 or nv <= 0 or has_sleep:
                continue
            topo = _extract_shared_topo(bbst, bbr, nbranch, nbody)
            if topo is None:
                continue
            topo_bodies, topo_parents = topo
            if len(topo_bodies) != nbody - 1:
                continue
            if any(d.strides[0] != 4 for d in (bjnum, bjadr, bdadr, btid, jtype)):
                continue
            if qvel.strides[1] != 4 or any(d.strides[1] != 24 for d in (cdof, cvel, cdofdot)):
                continue
            if (
                int(qvel.strides[0]) != nv * 4
                or int(cdof.strides[0]) != nv * 24
                or int(cdofdot.strides[0]) != nv * 24
                or int(cvel.strides[0]) != nbody * 24
            ):
                continue
            # Check for directly preceding _comvel_root on same cvel_out
            root_info = _prev_kernel(node)
            has_root = False
            if root_info is not None and root_info.node not in used_nodes and root_info.func in _COMVEL_ROOT_REGISTRY:
                rb = _read_launch_bounds(root_info.kernel_params, 2)
                rcvel = _read_array_desc(root_info.kernel_params, 0)
                if rb is not None and int(rb.shape[0]) == nworld and int(rb.shape[1]) == 6 and rcvel is not None and rcvel.data == cvel.data:
                    has_root = True
            fn_ptr = _compile_comvel_topo(device, runtime, has_root, has_sleep)
            if not fn_ptr:
                continue
            flat_tbl = np.array(topo_bodies + topo_parents, dtype=np.int32)
            tbl_bytes = flat_tbl.tobytes()
            dev_tbl = core.wp_hip_graph_alloc_sideband(ctypes.c_void_p(parent_graph), ctypes.c_size_t(len(tbl_bytes)))
            if not dev_tbl or not _hip_memcpy_h2d(int(dev_tbl), tbl_bytes):
                continue
            ntopo = len(topo_bodies)
            args_obj = _ComvelTopoArgs(
                nworld=nworld, ntopo=ntopo, nbody=nbody, nv=nv, jt_free=cm["jt_free"], jt_ball=cm["jt_ball"],
                has_root=1 if has_root else 0, has_sleep=1 if has_sleep else 0,
                s0_qvel=int(qvel.strides[0]) // 4, s0_cdof=int(cdof.strides[0]) // 4,
                s0_cvel=int(cvel.strides[0]) // 4, s0_cdofdot=int(cdofdot.strides[0]) // 4,
                s0_awake=(int(awake.strides[0]) // 4) if has_sleep else 0, pad0=0,
                topo_bodies=int(dev_tbl), topo_parents=int(dev_tbl) + ntopo * 4,
                body_jntnum=int(bjnum.data), body_jntadr=int(bjadr.data),
                body_dofadr=int(bdadr.data), body_treeid=int(btid.data), jnt_type=int(jtype.data),
                qvel_in=int(qvel.data), cdof_in=int(cdof.data),
                tree_awake_in=int(awake.data) if has_sleep else 0,
                cvel_out=int(cvel.data), cdof_dot_out=int(cdofdot.data),
            )
            args_size = ctypes.sizeof(_ComvelTopoArgs)
            host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
            if not host_buf:
                continue
            arg_addr = int(host_buf) + 16
            ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
            ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr
            smem_bytes = 2 * 16 * (nv * 6 + nbody * 6 + nv) * 4
            if _set_kernel_node_info(core, node, fn_ptr, ((nworld + 31) // 32, 1, 1), (64, 1, 1), smem_bytes, int(host_buf), ok_ret):
                if has_root:
                    core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(root_info.node))
                    used_nodes.add(root_info.node)
                used_nodes.add(node)
                collapsed += 1
            continue

        # 3. _cacc_branch (+ optional preceding _cacc_world)
        if ki.meta is not None and ki.meta.role == "cacc_branch":
            cb = _read_launch_bounds(ki.kernel_params, 2)
            if cb is None:
                continue
            nworld, nbranch = int(cb.shape[0]), int(cb.shape[1])
            if nworld < 256 or nbranch < 2:
                continue
            bpar = _read_array_desc(ki.kernel_params, 0)
            bdnum = _read_array_desc(ki.kernel_params, 1)
            bdadr = _read_array_desc(ki.kernel_params, 2)
            bbr = _read_array_desc(ki.kernel_params, 3)
            bbst = _read_array_desc(ki.kernel_params, 4)
            qvel = _read_array_desc(ki.kernel_params, 5)
            qacc = _read_array_desc(ki.kernel_params, 6)
            cdof = _read_array_desc(ki.kernel_params, 7)
            cdofdot = _read_array_desc(ki.kernel_params, 8)
            flg_addr = _read_param_ptr(ki.kernel_params, 1 + 9)
            cacc = _read_array_desc(ki.kernel_params, 10)
            if not flg_addr or any(d is None or not d.data for d in (bpar, bdnum, bdadr, bbr, bbst, qvel, qacc, cdof, cdofdot, cacc)):
                continue
            flg_acc = bool(ctypes.c_uint8.from_address(flg_addr).value)
            nbody = int(cacc.shape[1])
            nv = int(qvel.shape[1])
            if nbody > 24 or nv > 24 or nv <= 0:
                continue
            topo = _extract_shared_topo(bbst, bbr, nbranch, nbody)
            if topo is None:
                continue
            topo_bodies, _ = topo
            if len(topo_bodies) != nbody - 1:
                continue
            if any(d.strides[0] != 4 for d in (bpar, bdnum, bdadr)):
                continue
            if any(d.strides[1] != 4 for d in (qvel, qacc)) or any(d.strides[1] != 24 for d in (cdof, cdofdot, cacc)):
                continue
            if int(qvel.strides[0]) != nv * 4 or int(cdofdot.strides[0]) != nv * 24 or int(cacc.strides[0]) != nbody * 24:
                continue
            w_info = _prev_kernel(node)
            has_world = False
            w_grav = None
            if w_info is not None and w_info.node not in used_nodes and w_info.meta is not None and w_info.meta.role == "cacc_world":
                wb = _read_launch_bounds(w_info.kernel_params, 1)
                wg = _read_array_desc(w_info.kernel_params, int(w_info.meta.info["gravity_idx"]))
                wo = _read_array_desc(w_info.kernel_params, int(w_info.meta.info["out_idx"]))
                if (
                    wb is not None and int(wb.shape[0]) == nworld
                    and wg is not None and wg.data and int(wg.shape[0]) >= 1 and (int(wg.shape[0]) == 1 or wg.strides[0] == 12)
                    and wo is not None and wo.data == cacc.data
                ):
                    has_world = True
                    w_grav = wg
            fn_ptr = _compile_cacc_topo(device, runtime, flg_acc, has_world)
            if not fn_ptr:
                continue
            tbl_bytes = np.array(topo_bodies, dtype=np.int32).tobytes()
            dev_tbl = core.wp_hip_graph_alloc_sideband(ctypes.c_void_p(parent_graph), ctypes.c_size_t(len(tbl_bytes)))
            if not dev_tbl or not _hip_memcpy_h2d(int(dev_tbl), tbl_bytes):
                continue
            args_obj = _CaccTopoArgs(
                nworld=nworld, ntopo=len(topo_bodies), nbody=nbody, nv=nv,
                flg_acc=1 if flg_acc else 0, has_world=1 if has_world else 0,
                grav_len=int(w_grav.shape[0]) if has_world else 0, pad0=0,
                topo_bodies=int(dev_tbl), body_parentid=int(bpar.data),
                body_dofnum=int(bdnum.data), body_dofadr=int(bdadr.data),
                qvel_in=int(qvel.data), qacc_in=int(qacc.data),
                cdof_in=int(cdof.data), cdof_dot_in=int(cdofdot.data),
                gravity_in=int(w_grav.data) if has_world else 0, cacc_out=int(cacc.data),
                s0_qvel=int(qvel.strides[0]) // 4, s0_qacc=int(qacc.strides[0]) // 4,
                s0_cdof=int(cdof.strides[0]) // 4, s0_cdofdot=int(cdofdot.strides[0]) // 4,
                s0_cacc=int(cacc.strides[0]) // 4, pad1=0,
            )
            args_size = ctypes.sizeof(_CaccTopoArgs)
            host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
            if not host_buf:
                continue
            arg_addr = int(host_buf) + 16
            ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
            ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr
            smem_bytes = 2 * 16 * (nv * 6 + nbody * 6 + nv) * 4
            if _set_kernel_node_info(core, node, fn_ptr, ((nworld + 31) // 32, 1, 1), (64, 1, 1), smem_bytes, int(host_buf), ok_ret):
                if has_world:
                    core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(w_info.node))
                    used_nodes.add(w_info.node)
                used_nodes.add(node)
                collapsed += 1

    return collapsed


def _append_deriv_smooth_vel_tags(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match _qderiv_actuator_passive_vel, _qderiv_actuator_passive_actuation_sparse, and _qderiv_actuator_passive for Pass 23."""
    from warp._src.types import (  # noqa: PLC0415
        array,
        bool as wp_bool,
        float32,
        int32,
        matches_array_class,
        type_is_vector,
        type_length,
        type_scalar_type,
    )

    if adj.kernel_dim != 2:
        return

    def _is_1d_i32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 1 and t.dtype == int32)

    def _is_1d_bool(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 1 and t.dtype == wp_bool)

    def _is_1d_f32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 1 and t.dtype == float32)

    def _is_2d_i32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 2 and t.dtype == int32)

    def _is_2d_f32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 2 and t.dtype == float32)

    def _is_1d_vec2i(t) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 1
            and type_is_vector(t.dtype)
            and type_length(t.dtype) == 2
            and type_scalar_type(t.dtype) == int32
        )

    def _is_2d_vec(t, n: int) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_vector(t.dtype)
            and type_length(t.dtype) == n
            and type_scalar_type(t.dtype) == float32
        )

    # 1. _qderiv_actuator_passive_actuation_sparse: 7 args (4x 2D i32, 3x 2D f32) + atomic_add
    if (
        len(adj.args) == 7
        and all(_is_2d_i32(adj.args[k].type) for k in range(4))
        and all(_is_2d_f32(adj.args[k].type) for k in range(4, 7))
        and "atomic_add" in forward_body
    ):
        writes_out.extend([_RW_TAG_QDERIV_SPARSE, 1, 7])
        return

    fun = getattr(adj, "func", None)
    globs = getattr(fun, "__globals__", {}) if fun is not None else {}

    # 2. _qderiv_actuator_passive: 19 args
    if (
        len(adj.args) == 19
        and _is_1d_f32(adj.args[0].type)
        and adj.args[1].type == int32
        and all(_is_1d_i32(adj.args[k].type) for k in (2, 3, 4, 7, 12, 13))
        and _is_2d_f32(adj.args[5].type)
        and _is_2d_vec(adj.args[6].type, 2)
        and _is_1d_vec2i(adj.args[8].type)
        and _is_2d_f32(adj.args[9].type)
        and _is_2d_vec(adj.args[10].type, 2)
        and _is_2d_vec(adj.args[11].type, 6)
        and all(_is_2d_f32(adj.args[k].type) for k in (14, 15, 17, 18))
        and _is_2d_i32(adj.args[16].type)
    ):
        db_cls = globs.get("DisableBit")
        if db_cls is None:
            return
        try:
            damper_bit = int(db_cls.DAMPER.value)
        except Exception:
            return
        awake_var = f"var_{adj.args[16].label}"
        has_sleep = 1 if awake_var in forward_body else 0
        writes_out.extend([_RW_TAG_QDERIV_PASSIVE, 3, damper_bit, has_sleep, 19])
        return

    # 3. _qderiv_actuator_passive_vel: 37 args
    if (
        len(adj.args) == 37
        and _is_1d_f32(adj.args[0].type)
        and adj.args[1].type == int32
        and all(_is_1d_i32(adj.args[k].type) for k in (2, 7, 8, 9, 10, 11, 12, 13, 14, 15))
        and all(_is_1d_bool(adj.args[k].type) for k in (3, 5, 20, 22, 23, 25))
        and _is_1d_vec2i(adj.args[16].type)
        and all(_is_2d_vec(adj.args[k].type, 10) for k in (17, 18, 19))
        and all(_is_2d_vec(adj.args[k].type, 2) for k in (4, 6, 21, 24, 26, 28))
        and all(_is_2d_f32(adj.args[k].type) for k in (27, 29, 30, 31, 32, 33, 34, 35, 36))
    ):
        gt_cls = globs.get("GainType")
        bt_cls = globs.get("BiasType")
        dt_cls = globs.get("DynType")
        tt_cls = globs.get("TrnType")
        db_cls = globs.get("DisableBit")
        if any(c is None for c in (gt_cls, bt_cls, dt_cls, tt_cls, db_cls)):
            return
        try:
            payload = [
                int(gt_cls.AFFINE.value),
                int(gt_cls.MUSCLE.value),
                int(gt_cls.DCMOTOR.value),
                int(bt_cls.AFFINE.value),
                int(bt_cls.DCMOTOR.value),
                int(dt_cls.NONE.value),
                int(tt_cls.JOINT.value),
                int(tt_cls.JOINTINPARENT.value),
                int(tt_cls.TENDON.value),
                int(db_cls.CLAMPCTRL.value),
                37,
            ]
        except Exception:
            return
        writes_out.extend([_RW_TAG_QDERIV_VEL, len(payload), *payload])
        return


class _DerivSmoothVelArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("nu", ctypes.c_int32),
        ("nC", ctypes.c_int32),
        ("nv", ctypes.c_int32),
        ("opt_disableflags", ctypes.c_int32),
        ("gt_affine", ctypes.c_int32),
        ("bt_affine", ctypes.c_int32),
        ("tt_joint", ctypes.c_int32),
        ("tt_jointinparent", ctypes.c_int32),
        ("clampctrl_bit", ctypes.c_int32),
        ("damper_bit", ctypes.c_int32),
        ("ts_len", ctypes.c_int32),
        ("gainprm_len", ctypes.c_int32),
        ("biasprm_len", ctypes.c_int32),
        ("frcrange_len", ctypes.c_int32),
        ("ctrlrange_len", ctypes.c_int32),
        ("jntfrcrange_len", ctypes.c_int32),
        ("dof_damp_len", ctypes.c_int32),
        ("dof_dpoly_len", ctypes.c_int32),
        ("act_damp_len", ctypes.c_int32),
        ("act_dpoly_len", ctypes.c_int32),
        ("act_gear_len", ctypes.c_int32),
        ("s0_gainprm", ctypes.c_int32),
        ("s0_biasprm", ctypes.c_int32),
        ("s0_frcrange", ctypes.c_int32),
        ("s0_ctrlrange", ctypes.c_int32),
        ("s0_jntfrcrange", ctypes.c_int32),
        ("s0_ctrl", ctypes.c_int32),
        ("s0_actfrc", ctypes.c_int32),
        ("s0_qfrcact", ctypes.c_int32),
        ("s0_melem", ctypes.c_int32),
        ("s0_mrnnz", ctypes.c_int32),
        ("s0_mradr", ctypes.c_int32),
        ("s0_mcol", ctypes.c_int32),
        ("s0_amom", ctypes.c_int32),
        ("s0_dof_damp", ctypes.c_int32),
        ("s0_dof_dpoly", ctypes.c_int32),
        ("s0_act_damp", ctypes.c_int32),
        ("s0_act_dpoly", ctypes.c_int32),
        ("s0_act_gear", ctypes.c_int32),
        ("s0_qvel", ctypes.c_int32),
        ("s0_M", ctypes.c_int32),
        ("s0_qDeriv", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("opt_timestep", ctypes.c_uint64),
        ("jnt_dofadr", ctypes.c_uint64),
        ("jnt_actfrclimited", ctypes.c_uint64),
        ("jnt_actfrcrange", ctypes.c_uint64),
        ("actuator_trntype", ctypes.c_uint64),
        ("actuator_gaintype", ctypes.c_uint64),
        ("actuator_biastype", ctypes.c_uint64),
        ("actuator_ctrladr", ctypes.c_uint64),
        ("actuator_ctrlnum", ctypes.c_uint64),
        ("actuator_trnid", ctypes.c_uint64),
        ("actuator_gainprm", ctypes.c_uint64),
        ("actuator_biasprm", ctypes.c_uint64),
        ("actuator_forcelimited", ctypes.c_uint64),
        ("actuator_forcerange", ctypes.c_uint64),
        ("actuator_ctrllimited", ctypes.c_uint64),
        ("actuator_ctrlrange", ctypes.c_uint64),
        ("ctrl_in", ctypes.c_uint64),
        ("actuator_force_in", ctypes.c_uint64),
        ("qfrc_actuator_in", ctypes.c_uint64),
        ("M_elemid", ctypes.c_uint64),
        ("moment_rownnz", ctypes.c_uint64),
        ("moment_rowadr", ctypes.c_uint64),
        ("moment_colind", ctypes.c_uint64),
        ("actuator_moment", ctypes.c_uint64),
        ("jnt_actuatorid", ctypes.c_uint64),
        ("dof_jntid", ctypes.c_uint64),
        ("dof_damping", ctypes.c_uint64),
        ("dof_dampingpoly", ctypes.c_uint64),
        ("actuator_damping", ctypes.c_uint64),
        ("actuator_dampingpoly", ctypes.c_uint64),
        ("actuator_gear", ctypes.c_uint64),
        ("M_colind", ctypes.c_uint64),
        ("M_hinit_i", ctypes.c_uint64),
        ("qvel_in", ctypes.c_uint64),
        ("M_in", ctypes.c_uint64),
        ("qDeriv_out", ctypes.c_uint64),
    ]


def _compile_fused_deriv_smooth_vel(device, runtime, small_coal: bool) -> int | None:
    """Compile fused deriv_smooth_vel kernel (Mode A: 16-worlds/wave32 coalesced for nC<=64; Mode B: 1-block/world LDS)."""
    key = (device.ordinal, small_coal)
    cached = _FUSED_DERIV_SMOOTH_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    cache_dir = wp.config.kernel_cache_dir
    if not cache_dir:
        return None

    kernel_name = f"hip_fused_deriv_smooth_vel_{'coal16' if small_coal else 'blk128'}"
    header = """#include <hip/hip_runtime.h>
#include <stdint.h>

struct DerivSmoothVelArgs {
    int nworld, nu, nC, nv, opt_disableflags, gt_affine, bt_affine, tt_joint, tt_jointinparent, clampctrl_bit, damper_bit;
    int ts_len, gainprm_len, biasprm_len, frcrange_len, ctrlrange_len, jntfrcrange_len;
    int dof_damp_len, dof_dpoly_len, act_damp_len, act_dpoly_len, act_gear_len;
    int s0_gainprm, s0_biasprm, s0_frcrange, s0_ctrlrange, s0_jntfrcrange;
    int s0_ctrl, s0_actfrc, s0_qfrcact, s0_melem, s0_mrnnz, s0_mradr, s0_mcol, s0_amom;
    int s0_dof_damp, s0_dof_dpoly, s0_act_damp, s0_act_dpoly, s0_act_gear;
    int s0_qvel, s0_M, s0_qDeriv, pad0;
    uint64_t opt_timestep, jnt_dofadr, jnt_actfrclimited, jnt_actfrcrange;
    uint64_t actuator_trntype, actuator_gaintype, actuator_biastype, actuator_ctrladr, actuator_ctrlnum, actuator_trnid;
    uint64_t actuator_gainprm, actuator_biasprm, actuator_forcelimited, actuator_forcerange, actuator_ctrllimited, actuator_ctrlrange;
    uint64_t ctrl_in, actuator_force_in, qfrc_actuator_in;
    uint64_t M_elemid, moment_rownnz, moment_rowadr, moment_colind, actuator_moment;
    uint64_t jnt_actuatorid, dof_jntid, dof_damping, dof_dampingpoly, actuator_damping, actuator_dampingpoly, actuator_gear;
    uint64_t M_colind, M_hinit_i, qvel_in, M_in, qDeriv_out;
};

__device__ __forceinline__ float _compute_act_vel(const DerivSmoothVelArgs& a, int w, int actid) {
    const int gt = reinterpret_cast<const int*>(a.actuator_gaintype)[actid];
    const int bt = reinterpret_cast<const int*>(a.actuator_biastype)[actid];
    float gain = 0.0f;
    float bias = 0.0f;
    if (gt == a.gt_affine) {
        const int row = (a.gainprm_len > 1) ? (w % a.gainprm_len) : 0;
        const float* gp = reinterpret_cast<const float*>(a.actuator_gainprm) + static_cast<size_t>(row) * static_cast<size_t>(a.s0_gainprm);
        gain = gp[actid * 10 + 2];
    }
    if (bt == a.bt_affine) {
        const int row = (a.biasprm_len > 1) ? (w % a.biasprm_len) : 0;
        const float* bp = reinterpret_cast<const float*>(a.actuator_biasprm) + static_cast<size_t>(row) * static_cast<size_t>(a.s0_biasprm);
        bias = bp[actid * 10 + 2];
    }
    if (bias == 0.0f && gain == 0.0f) return 0.0f;
    if (reinterpret_cast<const uint8_t*>(a.actuator_forcelimited)[actid]) {
        const float force = reinterpret_cast<const float*>(a.actuator_force_in)[static_cast<size_t>(w) * static_cast<size_t>(a.s0_actfrc) + actid];
        const int row = (a.frcrange_len > 1) ? (w % a.frcrange_len) : 0;
        const float* fr = reinterpret_cast<const float*>(a.actuator_forcerange) + static_cast<size_t>(row) * static_cast<size_t>(a.s0_frcrange);
        if (force <= fr[actid * 2 + 0] || force >= fr[actid * 2 + 1]) return 0.0f;
    }
    const int tt = reinterpret_cast<const int*>(a.actuator_trntype)[actid];
    if (tt == a.tt_joint || tt == a.tt_jointinparent) {
        const int jntid = reinterpret_cast<const int*>(a.actuator_trnid)[actid * 2 + 0];
        if (reinterpret_cast<const uint8_t*>(a.jnt_actfrclimited)[jntid]) {
            const int dof = reinterpret_cast<const int*>(a.jnt_dofadr)[jntid];
            const float jf = reinterpret_cast<const float*>(a.qfrc_actuator_in)[static_cast<size_t>(w) * static_cast<size_t>(a.s0_qfrcact) + dof];
            const int row = (a.jntfrcrange_len > 1) ? (w % a.jntfrcrange_len) : 0;
            const float* jfr = reinterpret_cast<const float*>(a.jnt_actfrcrange) + static_cast<size_t>(row) * static_cast<size_t>(a.s0_jntfrcrange);
            if (jf <= jfr[jntid * 2 + 0] || jf >= jfr[jntid * 2 + 1]) return 0.0f;
        }
    }
    float vel = bias;
    if (gain != 0.0f && reinterpret_cast<const int*>(a.actuator_ctrlnum)[actid] > 0) {
        const int cadr = reinterpret_cast<const int*>(a.actuator_ctrladr)[actid];
        float u = reinterpret_cast<const float*>(a.ctrl_in)[static_cast<size_t>(w) * static_cast<size_t>(a.s0_ctrl) + cadr];
        if (reinterpret_cast<const uint8_t*>(a.actuator_ctrllimited)[cadr] && !(a.opt_disableflags & a.clampctrl_bit)) {
            const int row = (a.ctrlrange_len > 1) ? (w % a.ctrlrange_len) : 0;
            const float* cr = reinterpret_cast<const float*>(a.actuator_ctrlrange) + static_cast<size_t>(row) * static_cast<size_t>(a.s0_ctrlrange);
            const float lo = cr[cadr * 2 + 0];
            const float hi = cr[cadr * 2 + 1];
            u = fminf(fmaxf(u, lo), hi);
        }
        vel += gain * u;
    }
    return vel;
}

__device__ __forceinline__ float _compute_dof_damp_deriv(const DerivSmoothVelArgs& a, int w, int dofiid) {
    const int jntid = reinterpret_cast<const int*>(a.dof_jntid)[dofiid];
    const int actid = reinterpret_cast<const int*>(a.jnt_actuatorid)[jntid];
    float damping = 0.0f;
    float dp0 = 0.0f, dp1 = 0.0f;
    if (actid >= 0) {
        const int grow = (a.act_gear_len > 1) ? (w % a.act_gear_len) : 0;
        const float g = reinterpret_cast<const float*>(a.actuator_gear)[static_cast<size_t>(grow) * static_cast<size_t>(a.s0_act_gear) + actid * 6];
        const float g2 = g * g;
        const int drow = (a.act_damp_len > 1) ? (w % a.act_damp_len) : 0;
        damping = reinterpret_cast<const float*>(a.actuator_damping)[static_cast<size_t>(drow) * static_cast<size_t>(a.s0_act_damp) + actid] * g2;
        const int prow = (a.act_dpoly_len > 1) ? (w % a.act_dpoly_len) : 0;
        const float* ap = reinterpret_cast<const float*>(a.actuator_dampingpoly) + static_cast<size_t>(prow) * static_cast<size_t>(a.s0_act_dpoly);
        dp0 = ap[actid * 2 + 0] * g2;
        dp1 = ap[actid * 2 + 1] * g2;
    } else if (actid < -1) {
        const int* trntype = reinterpret_cast<const int*>(a.actuator_trntype);
        const int* trnid = reinterpret_cast<const int*>(a.actuator_trnid);
        const int grow = (a.act_gear_len > 1) ? (w % a.act_gear_len) : 0;
        const float* gears = reinterpret_cast<const float*>(a.actuator_gear) + static_cast<size_t>(grow) * static_cast<size_t>(a.s0_act_gear);
        const int drow = (a.act_damp_len > 1) ? (w % a.act_damp_len) : 0;
        const float* adamp = reinterpret_cast<const float*>(a.actuator_damping) + static_cast<size_t>(drow) * static_cast<size_t>(a.s0_act_damp);
        const int prow = (a.act_dpoly_len > 1) ? (w % a.act_dpoly_len) : 0;
        const float* ap = reinterpret_cast<const float*>(a.actuator_dampingpoly) + static_cast<size_t>(prow) * static_cast<size_t>(a.s0_act_dpoly);
        for (int k = 0; k < a.nu; ++k) {
            const int tt = trntype[k];
            if ((tt == a.tt_joint || tt == a.tt_jointinparent) && trnid[k * 2 + 0] == jntid) {
                const float g = gears[k * 6];
                const float g2 = g * g;
                damping += adamp[k] * g2;
                dp0 += ap[k * 2 + 0] * g2;
                dp1 += ap[k * 2 + 1] * g2;
            }
        }
    }
    const int ddrow = (a.dof_damp_len > 1) ? (w % a.dof_damp_len) : 0;
    damping += reinterpret_cast<const float*>(a.dof_damping)[static_cast<size_t>(ddrow) * static_cast<size_t>(a.s0_dof_damp) + dofiid];
    const int dprow = (a.dof_dpoly_len > 1) ? (w % a.dof_dpoly_len) : 0;
    const float* ddp = reinterpret_cast<const float*>(a.dof_dampingpoly) + static_cast<size_t>(dprow) * static_cast<size_t>(a.s0_dof_dpoly);
    dp0 += ddp[dofiid * 2 + 0];
    dp1 += ddp[dofiid * 2 + 1];
    const float v = fabsf(reinterpret_cast<const float*>(a.qvel_in)[static_cast<size_t>(w) * static_cast<size_t>(a.s0_qvel) + dofiid]);
    return damping + 2.0f * dp0 * v + 3.0f * dp1 * v * v;
}
"""
    if small_coal:
        body = f"""
// Mode A: 16 worlds per wave32, 4 waves = 64 worlds per 128-thread block, 100% coalesced M read & qDeriv write, 0 atomics
extern "C" __launch_bounds__(128) __global__ void {kernel_name}(DerivSmoothVelArgs a)
{{
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int w_base = static_cast<int>((blockIdx.x * 4u + wave) * 16u);
    const int nw = (w_base < a.nworld) ? (((a.nworld - w_base) < 16) ? (a.nworld - w_base) : 16) : 0;
    const int nC = a.nC;

    extern __shared__ float smem[];
    float* __restrict__ s_qd = smem + wave * 16 * nC;

    const int tot = nw * nC;
    for (int idx = lane; idx < tot; idx += 32) {{
        s_qd[idx] = 0.0f;
    }}
    __syncthreads();

    if (lane < nw) {{
        const int w = w_base + lane;
        float* __restrict__ l_qd = s_qd + lane * nC;
        const int* __restrict__ M_elemid = reinterpret_cast<const int*>(a.M_elemid);
        const int* __restrict__ mrnnz_w = reinterpret_cast<const int*>(a.moment_rownnz) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mrnnz);
        const int* __restrict__ mradr_w = reinterpret_cast<const int*>(a.moment_rowadr) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mradr);
        const int* __restrict__ mcol_w = reinterpret_cast<const int*>(a.moment_colind) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mcol);
        const float* __restrict__ amom_w = reinterpret_cast<const float*>(a.actuator_moment) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_amom);

        for (int act = 0; act < a.nu; ++act) {{
            const float vel = _compute_act_vel(a, w, act);
            if (vel == 0.0f) continue;
            const int rownnz = mrnnz_w[act];
            const int rowadr = mradr_w[act];
            for (int i = 0; i < rownnz; ++i) {{
                const float mi = amom_w[rowadr + i];
                if (mi == 0.0f) continue;
                const int dofi = mcol_w[rowadr + i];
                for (int j = 0; j <= i; ++j) {{
                    const float mj = amom_w[rowadr + j];
                    if (mj == 0.0f) continue;
                    const int dofj = mcol_w[rowadr + j];
                    const int elemid = M_elemid[static_cast<size_t>(dofi) * static_cast<size_t>(a.s0_melem) + dofj];
                    if (elemid >= 0) {{
                        l_qd[elemid] += mi * mj * vel;
                    }}
                }}
            }}
        }}

        if (!(a.opt_disableflags & a.damper_bit)) {{
            for (int d = 0; d < a.nv; ++d) {{
                const int madr = M_elemid[static_cast<size_t>(d) * static_cast<size_t>(a.s0_melem) + d];
                if (madr >= 0) {{
                    l_qd[madr] -= _compute_dof_damp_deriv(a, w, d);
                }}
            }}
        }}
    }}
    __syncthreads();

    if (nw > 0) {{
        const float* __restrict__ g_M = reinterpret_cast<const float*>(a.M_in) + static_cast<size_t>(w_base) * static_cast<size_t>(nC);
        float* __restrict__ g_out = reinterpret_cast<float*>(a.qDeriv_out) + static_cast<size_t>(w_base) * static_cast<size_t>(nC);
        const float* __restrict__ ts = reinterpret_cast<const float*>(a.opt_timestep);
        if (a.ts_len <= 1) {{
            const float dt = ts[0];
            for (int idx = lane; idx < tot; idx += 32) {{
                g_out[idx] = g_M[idx] - dt * s_qd[idx];
            }}
        }} else {{
            for (int idx = lane; idx < tot; idx += 32) {{
                const int wi = w_base + (idx / nC);
                g_out[idx] = g_M[idx] - ts[wi % a.ts_len] * s_qd[idx];
            }}
        }}
    }}
}}
"""
    else:
        body = f"""
// Mode B: 1 block (128 threads) per world, LDS atomic accumulation + coalesced M read & qDeriv write
extern "C" __launch_bounds__(128) __global__ void {kernel_name}(DerivSmoothVelArgs a)
{{
    const int w = static_cast<int>(blockIdx.x);
    if (w >= a.nworld) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int nC = a.nC;

    extern __shared__ float s_qd[];
    for (int m = tid; m < nC; m += 128) {{
        s_qd[m] = 0.0f;
    }}
    __syncthreads();

    const int* __restrict__ M_elemid = reinterpret_cast<const int*>(a.M_elemid);
    const int* __restrict__ mrnnz_w = reinterpret_cast<const int*>(a.moment_rownnz) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mrnnz);
    const int* __restrict__ mradr_w = reinterpret_cast<const int*>(a.moment_rowadr) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mradr);
    const int* __restrict__ mcol_w = reinterpret_cast<const int*>(a.moment_colind) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_mcol);
    const float* __restrict__ amom_w = reinterpret_cast<const float*>(a.actuator_moment) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_amom);

    for (int act = tid; act < a.nu; act += 128) {{
        const float vel = _compute_act_vel(a, w, act);
        if (vel == 0.0f) continue;
        const int rownnz = mrnnz_w[act];
        const int rowadr = mradr_w[act];
        for (int i = 0; i < rownnz; ++i) {{
            const float mi = amom_w[rowadr + i];
            if (mi == 0.0f) continue;
            const int dofi = mcol_w[rowadr + i];
            for (int j = 0; j <= i; ++j) {{
                const float mj = amom_w[rowadr + j];
                if (mj == 0.0f) continue;
                const int dofj = mcol_w[rowadr + j];
                const int elemid = M_elemid[static_cast<size_t>(dofi) * static_cast<size_t>(a.s0_melem) + dofj];
                if (elemid >= 0) {{
                    atomicAdd(&s_qd[elemid], mi * mj * vel);
                }}
            }}
        }}
    }}
    __syncthreads();

    const float dt = reinterpret_cast<const float*>(a.opt_timestep)[(a.ts_len > 1) ? (w % a.ts_len) : 0];
    const int* __restrict__ M_colind = reinterpret_cast<const int*>(a.M_colind);
    const int* __restrict__ M_hinit_i = reinterpret_cast<const int*>(a.M_hinit_i);
    const float* __restrict__ M_w = reinterpret_cast<const float*>(a.M_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_M);
    float* __restrict__ out_w = reinterpret_cast<float*>(a.qDeriv_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_qDeriv);
    const bool do_damp = !(a.opt_disableflags & a.damper_bit);

    for (int madr = tid; madr < nC; madr += 128) {{
        float qd = s_qd[madr];
        if (do_damp) {{
            const int dofiid = M_hinit_i[madr];
            if (dofiid == M_colind[madr]) {{
                qd -= _compute_dof_damp_deriv(a, w, dofiid);
            }}
        }}
        out_w[madr] = M_w[madr] - dt * qd;
    }}
}}
"""
    src = header + body
    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_deriv_smooth_vel_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_DERIV_SMOOTH_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass23_deriv_smooth_vel_fusion(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 23: Fuse memset(qDeriv) -> _qderiv_actuator_passive_vel -> _qderiv_actuator_passive_actuation_sparse -> _qderiv_actuator_passive."""
    if not parent_graph or os.environ.get("WARP_HIP_DERIV_SMOOTH_VEL_FUSION", "1") == "0":
        return 0
    if not (_QDERIV_VEL_REGISTRY and _QDERIV_SPARSE_REGISTRY and _QDERIV_PASSIVE_REGISTRY):
        return 0

    import struct  # noqa: PLC0415

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    p_fwd, p_rev = _build_adj(p_edges)
    _TR = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD, _NODE_TYPE_MEM_ALLOC, _NODE_TYPE_MEM_FREE)

    def _next_kernel(node: int) -> _KernelNodeInfo | None:
        cur = node
        visited = {cur}
        for _ in range(12):
            succs = p_fwd.get(cur, ())
            if len(succs) != 1:
                return None
            nxt = succs[0]
            if nxt in visited or len(p_rev.get(nxt, ())) != 1:
                return None
            visited.add(nxt)
            if nxt in p_kernels:
                return p_kernels[nxt]
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt))) in _TR:
                cur = nxt
                continue
            return None
        return None

    def _prev_memset(node: int) -> int | None:
        cur = node
        visited = {cur}
        for _ in range(12):
            preds = p_rev.get(cur, ())
            if len(preds) != 1:
                return None
            prv = preds[0]
            if prv in visited or len(p_fwd.get(prv, ())) != 1:
                return None
            visited.add(prv)
            nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(prv)))
            if nt == _NODE_TYPE_MEMSET:
                return prv
            if nt in _TR:
                cur = prv
                continue
            return None
        return None

    fused = 0
    used_nodes: set[int] = set()

    for v_node, v_info in p_kernels.items():
        if v_node in used_nodes or v_info.func not in _QDERIV_VEL_REGISTRY:
            continue
        s_info = _next_kernel(v_node)
        if s_info is None or s_info.node in used_nodes or s_info.func not in _QDERIV_SPARSE_REGISTRY:
            continue
        p_info = _next_kernel(s_info.node)
        if p_info is None or p_info.node in used_nodes or p_info.func not in _QDERIV_PASSIVE_REGISTRY:
            continue

        vm = _QDERIV_VEL_REGISTRY[v_info.func]
        pm = _QDERIV_PASSIVE_REGISTRY[p_info.func]
        if pm["enable_sleep"]:
            continue

        vb = _read_launch_bounds(v_info.kernel_params, 2)
        sb = _read_launch_bounds(s_info.kernel_params, 2)
        pb = _read_launch_bounds(p_info.kernel_params, 2)
        if vb is None or sb is None or pb is None:
            continue
        nworld = int(vb.shape[0])
        nu = int(vb.shape[1])
        nC = int(pb.shape[1])
        if nworld <= 0 or nu <= 0 or nu > 256 or nC <= 0 or nC > 1024:
            continue
        if int(sb.shape[0]) != nworld or int(sb.shape[1]) != nu or int(pb.shape[0]) != nworld:
            continue

        def _rd(ki, idx):
            return _read_array_desc(ki.kernel_params, idx)

        # Validate matching pointers across stages
        v_vel_out = _rd(v_info, 36)
        s_vel_in = _rd(s_info, 5)
        s_qd_out = _rd(s_info, 6)
        p_qd_in = _rd(p_info, 17)
        p_qd_out = _rd(p_info, 18)
        if any(d is None or not d.data for d in (v_vel_out, s_vel_in, s_qd_out, p_qd_in, p_qd_out)):
            continue
        if v_vel_out.data != s_vel_in.data or s_qd_out.data != p_qd_in.data or p_qd_in.data != p_qd_out.data:
            continue

        # Require a preceding zero-memset or built-in zero-fill kernel on qDeriv_out
        # (fused kernel initializes s_qd = 0.0f and overwrites qDeriv_out).
        ms_node = _prev_memset(v_node)
        if ms_node is not None and ms_node not in used_nodes:
            ms_info = _get_hip_memset_node_info(ms_node)
            if ms_info is None or ms_info[0] != int(p_qd_out.data) or ms_info[2] != 0:
                ms_node = None
        else:
            ms_node = None
            # Check for Warp's built-in memset/fill kernel: (dst_ptr, fill_val, count)
            cur_p = v_node
            for _ in range(8):
                preds = p_rev.get(cur_p, ())
                if len(preds) != 1:
                    break
                prv = preds[0]
                if len(p_fwd.get(prv, ())) != 1:
                    break
                nt = int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(prv)))
                if nt in _TR:
                    cur_p = prv
                    continue
                pki = p_kernels.get(prv)
                if pki is not None and pki.meta is None and pki.func not in _RW_REGISTRY and pki.block == (256, 1, 1) and pki.kernel_params:
                    p0 = _read_param_ptr(pki.kernel_params, 0)
                    p1 = _read_param_ptr(pki.kernel_params, 1)
                    if (
                        p0
                        and p1
                        and int(ctypes.c_uint64.from_address(p0).value) == int(p_qd_out.data)
                        and int(ctypes.c_int32.from_address(p1).value) == 0
                    ):
                        ms_node = prv
                break
        if ms_node is None and s_info.node in _STORE_ONLY_ZEROED_NODES:
            # Pass 2 already absorbed the qDeriv zero-memset into a store-only
            # actuation_sparse sibling, so qDeriv is zero-initialized semantically.
            pass
        elif ms_node is None:
            continue

        v_dflags = _read_scalar_i32(v_info.kernel_params, 1)
        p_dflags = _read_scalar_i32(p_info.kernel_params, 1)
        if v_dflags is None or p_dflags is None or v_dflags != p_dflags:
            continue

        # Read descriptors
        ts_d = _rd(v_info, 0)
        p_ts_d = _rd(p_info, 0)
        if ts_d is None or p_ts_d is None or not ts_d.data or ts_d.data != p_ts_d.data:
            continue

        jnt_dofadr = _rd(v_info, 2)
        jnt_actfrclim = _rd(v_info, 3)
        jnt_actfrcrng = _rd(v_info, 4)
        ten_actfrclim = _rd(v_info, 5)
        act_trntype = _rd(v_info, 7)
        act_dyntype = _rd(v_info, 8)
        act_gaintype = _rd(v_info, 9)
        act_biastype = _rd(v_info, 10)
        act_ctrladr = _rd(v_info, 11)
        act_ctrlnum = _rd(v_info, 12)
        act_trnid = _rd(v_info, 16)
        act_gainprm = _rd(v_info, 18)
        act_biasprm = _rd(v_info, 19)
        act_frclim = _rd(v_info, 23)
        act_frcrng = _rd(v_info, 24)
        act_ctrllim = _rd(v_info, 25)
        act_ctrlrng = _rd(v_info, 26)
        ctrl_in = _rd(v_info, 30)
        act_frc_in = _rd(v_info, 34)
        qfrc_act_in = _rd(v_info, 35)

        M_elemid = _rd(s_info, 0)
        mrnnz = _rd(s_info, 1)
        mradr = _rd(s_info, 2)
        mcol = _rd(s_info, 3)
        amom = _rd(s_info, 4)

        jnt_actid = _rd(p_info, 2)
        dof_jntid = _rd(p_info, 3)
        dof_damp = _rd(p_info, 5)
        dof_dpoly = _rd(p_info, 6)
        act_damp = _rd(p_info, 9)
        act_dpoly = _rd(p_info, 10)
        act_gear = _rd(p_info, 11)
        M_colind = _rd(p_info, 12)
        M_hinit_i = _rd(p_info, 13)
        qvel_in = _rd(p_info, 14)
        M_in = _rd(p_info, 15)

        req_ds = (
            jnt_dofadr, jnt_actfrclim, jnt_actfrcrng, act_trntype, act_dyntype, act_gaintype, act_biastype,
            act_ctrladr, act_ctrlnum, act_trnid, act_gainprm, act_biasprm, act_frclim, act_frcrng,
            act_ctrllim, act_ctrlrng, ctrl_in, act_frc_in, qfrc_act_in,
            M_elemid, mrnnz, mradr, mcol, amom,
            jnt_actid, dof_jntid, dof_damp, dof_dpoly, act_damp, act_dpoly, act_gear, M_colind, M_hinit_i, qvel_in, M_in,
        )
        if any(d is None or not d.data for d in req_ds):
            continue

        # Check contiguous innermost strides
        if (
            any(d.strides[0] != 4 for d in (jnt_dofadr, act_trntype, act_dyntype, act_gaintype, act_biastype, act_ctrladr, act_ctrlnum, jnt_actid, dof_jntid, M_colind, M_hinit_i))
            or act_trnid.strides[0] != 8
            or any(d.strides[0] != 1 for d in (jnt_actfrclim, act_frclim, act_ctrllim))
            or any(d.strides[1] != 40 for d in (act_gainprm, act_biasprm))
            or any(d.strides[1] != 8 for d in (jnt_actfrcrng, act_frcrng, act_ctrlrng, dof_dpoly, act_dpoly))
            or act_gear.strides[1] != 24
            or any(d.strides[1] != 4 for d in (ctrl_in, act_frc_in, qfrc_act_in, M_elemid, mrnnz, mradr, mcol, amom, dof_damp, act_damp, qvel_in, M_in, p_qd_out))
        ):
            continue

        # D2H inspect actuator types: require DynType.NONE, no MUSCLE/DCMOTOR, no tendon_actfrclimited
        raw_dt = _hip_memcpy_d2h(int(act_dyntype.data), nu * 4)
        raw_gt = _hip_memcpy_d2h(int(act_gaintype.data), nu * 4)
        raw_bt = _hip_memcpy_d2h(int(act_biastype.data), nu * 4)
        raw_tt = _hip_memcpy_d2h(int(act_trntype.data), nu * 4)
        if any(r is None for r in (raw_dt, raw_gt, raw_bt, raw_tt)):
            continue
        dts = struct.unpack(f"<{nu}i", raw_dt)
        gts = struct.unpack(f"<{nu}i", raw_gt)
        bts = struct.unpack(f"<{nu}i", raw_bt)
        tts = struct.unpack(f"<{nu}i", raw_tt)
        if any(x != vm["dt_none"] for x in dts):
            continue
        if any(x in (vm["gt_muscle"], vm["gt_dcmotor"]) for x in gts):
            continue
        if any(x == vm["bt_dcmotor"] for x in bts):
            continue
        if any(x == vm["tt_tendon"] for x in tts):
            if ten_actfrclim is not None and ten_actfrclim.data and int(ten_actfrclim.shape[0]) > 0:
                nt = int(ten_actfrclim.shape[0])
                raw_tl = _hip_memcpy_d2h(int(ten_actfrclim.data), nt)
                if raw_tl is None or any(b != 0 for b in raw_tl):
                    continue

        nv = int(qvel_in.shape[1])
        small_coal = (
            nC <= 64
            and nv <= 64
            and nworld >= 256
            and int(M_in.strides[0]) == nC * 4
            and int(p_qd_out.strides[0]) == nC * 4
        )
        fn_ptr = _compile_fused_deriv_smooth_vel(device, runtime, small_coal)
        if not fn_ptr:
            continue

        args_obj = _DerivSmoothVelArgs(
            nworld=nworld, nu=nu, nC=nC, nv=nv, opt_disableflags=int(v_dflags),
            gt_affine=vm["gt_affine"], bt_affine=vm["bt_affine"],
            tt_joint=vm["tt_joint"], tt_jointinparent=vm["tt_jointinparent"],
            clampctrl_bit=vm["clampctrl_bit"], damper_bit=pm["damper_bit"],
            ts_len=int(ts_d.shape[0]), gainprm_len=int(act_gainprm.shape[0]), biasprm_len=int(act_biasprm.shape[0]),
            frcrange_len=int(act_frcrng.shape[0]), ctrlrange_len=int(act_ctrlrng.shape[0]),
            jntfrcrange_len=int(jnt_actfrcrng.shape[0]),
            dof_damp_len=int(dof_damp.shape[0]), dof_dpoly_len=int(dof_dpoly.shape[0]),
            act_damp_len=int(act_damp.shape[0]), act_dpoly_len=int(act_dpoly.shape[0]),
            act_gear_len=int(act_gear.shape[0]),
            s0_gainprm=int(act_gainprm.strides[0]) // 4, s0_biasprm=int(act_biasprm.strides[0]) // 4,
            s0_frcrange=int(act_frcrng.strides[0]) // 4, s0_ctrlrange=int(act_ctrlrng.strides[0]) // 4,
            s0_jntfrcrange=int(jnt_actfrcrng.strides[0]) // 4,
            s0_ctrl=int(ctrl_in.strides[0]) // 4, s0_actfrc=int(act_frc_in.strides[0]) // 4,
            s0_qfrcact=int(qfrc_act_in.strides[0]) // 4, s0_melem=int(M_elemid.strides[0]) // 4,
            s0_mrnnz=int(mrnnz.strides[0]) // 4, s0_mradr=int(mradr.strides[0]) // 4,
            s0_mcol=int(mcol.strides[0]) // 4, s0_amom=int(amom.strides[0]) // 4,
            s0_dof_damp=int(dof_damp.strides[0]) // 4, s0_dof_dpoly=int(dof_dpoly.strides[0]) // 4,
            s0_act_damp=int(act_damp.strides[0]) // 4, s0_act_dpoly=int(act_dpoly.strides[0]) // 4,
            s0_act_gear=int(act_gear.strides[0]) // 4,
            s0_qvel=int(qvel_in.strides[0]) // 4, s0_M=int(M_in.strides[0]) // 4,
            s0_qDeriv=int(p_qd_out.strides[0]) // 4, pad0=0,
            opt_timestep=int(ts_d.data), jnt_dofadr=int(jnt_dofadr.data),
            jnt_actfrclimited=int(jnt_actfrclim.data), jnt_actfrcrange=int(jnt_actfrcrng.data),
            actuator_trntype=int(act_trntype.data), actuator_gaintype=int(act_gaintype.data),
            actuator_biastype=int(act_biastype.data), actuator_ctrladr=int(act_ctrladr.data),
            actuator_ctrlnum=int(act_ctrlnum.data), actuator_trnid=int(act_trnid.data),
            actuator_gainprm=int(act_gainprm.data), actuator_biasprm=int(act_biasprm.data),
            actuator_forcelimited=int(act_frclim.data), actuator_forcerange=int(act_frcrng.data),
            actuator_ctrllimited=int(act_ctrllim.data), actuator_ctrlrange=int(act_ctrlrng.data),
            ctrl_in=int(ctrl_in.data), actuator_force_in=int(act_frc_in.data),
            qfrc_actuator_in=int(qfrc_act_in.data), M_elemid=int(M_elemid.data),
            moment_rownnz=int(mrnnz.data), moment_rowadr=int(mradr.data),
            moment_colind=int(mcol.data), actuator_moment=int(amom.data),
            jnt_actuatorid=int(jnt_actid.data), dof_jntid=int(dof_jntid.data),
            dof_damping=int(dof_damp.data), dof_dampingpoly=int(dof_dpoly.data),
            actuator_damping=int(act_damp.data), actuator_dampingpoly=int(act_dpoly.data),
            actuator_gear=int(act_gear.data), M_colind=int(M_colind.data),
            M_hinit_i=int(M_hinit_i.data), qvel_in=int(qvel_in.data),
            M_in=int(M_in.data), qDeriv_out=int(p_qd_out.data),
        )

        args_size = ctypes.sizeof(_DerivSmoothVelArgs)
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

        if small_coal:
            grid = ((nworld + 63) // 64, 1, 1)
            blk = (128, 1, 1)
            smem_bytes = 4 * 16 * nC * 4
        else:
            grid = (nworld, 1, 1)
            blk = (128, 1, 1)
            smem_bytes = nC * 4

        if _set_kernel_node_info(core, p_info.node, fn_ptr, grid, blk, smem_bytes, int(host_buf), ok_ret):
            if ms_node is not None:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(ms_node))
                used_nodes.add(ms_node)
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(v_node))
            core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(s_info.node))
            used_nodes.update((v_node, s_info.node, p_info.node))
            fused += 1

    return fused


def _append_compos_camlight_tags(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match _subtree_com, _subtree_com_world, _cinert, _cdof, _cam_local_to_global, _light_local_to_global for Pass 24."""
    from warp._src.types import (  # noqa: PLC0415
        array,
        float32,
        int32,
        matches_array_class,
        type_is_matrix,
        type_is_quaternion,
        type_is_vector,
        type_length,
        type_scalar_type,
    )

    def _is_1d_i32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 1 and t.dtype == int32)

    def _is_2d_f32(t) -> bool:
        return bool(matches_array_class(t, array) and t.ndim == 2 and t.dtype == float32)

    def _is_2d_vec(t, n: int) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_vector(t.dtype)
            and type_length(t.dtype) == n
            and type_scalar_type(t.dtype) == float32
        )

    def _is_2d_quat(t) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_quaternion(t.dtype)
            and type_scalar_type(t.dtype) == float32
        )

    def _is_2d_mat33(t) -> bool:
        return bool(
            matches_array_class(t, array)
            and t.ndim == 2
            and type_is_matrix(t.dtype)
            and getattr(t.dtype, "_shape_", None) == (3, 3)
            and type_scalar_type(t.dtype) == float32
        )

    # 1. _subtree_com_world: 1D, 7 args = (i32, 2D f32, 2D f32, 1D i32, 2D vec3, 2D vec3, 2D vec3)
    if (
        adj.kernel_dim == 1
        and len(adj.args) == 7
        and adj.args[0].type == int32
        and _is_2d_f32(adj.args[1].type)
        and _is_2d_f32(adj.args[2].type)
        and _is_1d_i32(adj.args[3].type)
        and all(_is_2d_vec(adj.args[k].type, 3) for k in (4, 5, 6))
        and ("goto " in forward_body or "start_while" in forward_body)
    ):
        writes_out.extend([_RW_TAG_SUBTREE_COM_WORLD, 1, 7])
        return

    if adj.kernel_dim != 2:
        return

    # 2. _subtree_com: 2D, 5 args = (2D f32, 2D f32, 1D i32, 2D vec3, 2D vec3)
    if (
        len(adj.args) == 5
        and _is_2d_f32(adj.args[0].type)
        and _is_2d_f32(adj.args[1].type)
        and _is_1d_i32(adj.args[2].type)
        and _is_2d_vec(adj.args[3].type, 3)
        and _is_2d_vec(adj.args[4].type, 3)
        and getattr(adj, "has_source_loop", False)
    ):
        writes_out.extend([_RW_TAG_SUBTREE_COM, 1, 5])
        return

    # 3. _cinert: 2D, 7 args = (1D i32, 2D f32, 2D vec3, 2D vec3, 2D quat, 2D vec3, 2D vec10)
    if (
        len(adj.args) == 7
        and _is_1d_i32(adj.args[0].type)
        and _is_2d_f32(adj.args[1].type)
        and _is_2d_vec(adj.args[2].type, 3)
        and _is_2d_vec(adj.args[3].type, 3)
        and _is_2d_quat(adj.args[4].type)
        and _is_2d_vec(adj.args[5].type, 3)
        and _is_2d_vec(adj.args[6].type, 10)
        and "quat_to_mat" in forward_body
    ):
        writes_out.extend([_RW_TAG_CINERT, 1, 7])
        return

    fun = getattr(adj, "func", None)
    globs = getattr(fun, "__globals__", {}) if fun is not None else {}

    # 4. _cdof: 2D, 9 args = (4x 1D i32, 2D quat, 3x 2D vec3, 2D vec6)
    if (
        len(adj.args) == 9
        and all(_is_1d_i32(adj.args[k].type) for k in range(4))
        and _is_2d_quat(adj.args[4].type)
        and all(_is_2d_vec(adj.args[k].type, 3) for k in (5, 6, 7))
        and _is_2d_vec(adj.args[8].type, 6)
        and "quat_to_mat" in forward_body
    ):
        jt_cls = globs.get("JointType")
        if jt_cls is None:
            return
        try:
            writes_out.extend([
                _RW_TAG_CDOF, 5,
                int(jt_cls.FREE.value), int(jt_cls.BALL.value),
                int(jt_cls.SLIDE.value), int(jt_cls.HINGE.value), 9,
            ])
        except Exception:
            return
        return

    # 5 & 6. _cam_local_to_global / _light_local_to_global: 2D, 13 args
    if (
        len(adj.args) == 13
        and all(_is_1d_i32(adj.args[k].type) for k in range(3))
        and _is_2d_vec(adj.args[3].type, 3)
        and _is_2d_vec(adj.args[5].type, 3)
        and _is_2d_vec(adj.args[6].type, 3)
        and _is_2d_vec(adj.args[8].type, 3)
        and _is_2d_quat(adj.args[9].type)
        and _is_2d_vec(adj.args[10].type, 3)
        and _is_2d_vec(adj.args[11].type, 3)
    ):
        cl_cls = globs.get("CamLightType")
        if cl_cls is None:
            return
        try:
            cl_vals = [
                int(cl_cls.TRACK.value),
                int(cl_cls.TRACKCOM.value),
                int(cl_cls.TARGETBODY.value),
                int(cl_cls.TARGETBODYCOM.value),
                13,
            ]
        except Exception:
            return
        if _is_2d_quat(adj.args[4].type) and _is_2d_mat33(adj.args[7].type) and _is_2d_mat33(adj.args[12].type):
            writes_out.extend([_RW_TAG_CAM_L2G, 5, *cl_vals])
            return
        if _is_2d_vec(adj.args[4].type, 3) and _is_2d_vec(adj.args[7].type, 3) and _is_2d_vec(adj.args[12].type, 3):
            writes_out.extend([_RW_TAG_LIGHT_L2G, 5, *cl_vals])
            return


class _ComPosCamLightArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("nbody", ctypes.c_int32),
        ("njnt", ctypes.c_int32),
        ("ncam", ctypes.c_int32),
        ("nlight", ctypes.c_int32),
        ("jt_free", ctypes.c_int32),
        ("jt_ball", ctypes.c_int32),
        ("jt_slide", ctypes.c_int32),
        ("jt_hinge", ctypes.c_int32),
        ("cl_track", ctypes.c_int32),
        ("cl_trackcom", ctypes.c_int32),
        ("cl_targetbody", ctypes.c_int32),
        ("cl_targetbodycom", ctypes.c_int32),
        ("bmass_len", ctypes.c_int32),
        ("bsmass_len", ctypes.c_int32),
        ("binert_len", ctypes.c_int32),
        ("s0_bmass", ctypes.c_int32),
        ("s0_bsmass", ctypes.c_int32),
        ("s0_binert", ctypes.c_int32),
        ("s0_xipos", ctypes.c_int32),
        ("s0_xiquat", ctypes.c_int32),
        ("s0_scom", ctypes.c_int32),
        ("s0_cinert", ctypes.c_int32),
        ("s0_xquat", ctypes.c_int32),
        ("s0_xanc", ctypes.c_int32),
        ("s0_xax", ctypes.c_int32),
        ("s0_cdof", ctypes.c_int32),
        ("s0_xpos", ctypes.c_int32),
        ("cpos_len", ctypes.c_int32),
        ("cquat_len", ctypes.c_int32),
        ("cposcom0_len", ctypes.c_int32),
        ("cpos0_len", ctypes.c_int32),
        ("cmat0_len", ctypes.c_int32),
        ("s0_cpos", ctypes.c_int32),
        ("s0_cquat", ctypes.c_int32),
        ("s0_cposcom0", ctypes.c_int32),
        ("s0_cpos0", ctypes.c_int32),
        ("s0_cmat0", ctypes.c_int32),
        ("s0_cxpos", ctypes.c_int32),
        ("s0_cxmat", ctypes.c_int32),
        ("lpos_len", ctypes.c_int32),
        ("ldir_len", ctypes.c_int32),
        ("lposcom0_len", ctypes.c_int32),
        ("lpos0_len", ctypes.c_int32),
        ("ldir0_len", ctypes.c_int32),
        ("s0_lpos", ctypes.c_int32),
        ("s0_ldir", ctypes.c_int32),
        ("s0_lposcom0", ctypes.c_int32),
        ("s0_lpos0", ctypes.c_int32),
        ("s0_ldir0", ctypes.c_int32),
        ("s0_lxpos", ctypes.c_int32),
        ("s0_lxdir", ctypes.c_int32),
        ("body_mass", ctypes.c_uint64),
        ("body_subtreemass", ctypes.c_uint64),
        ("body_subtreenum", ctypes.c_uint64),
        ("body_rootid", ctypes.c_uint64),
        ("body_inertia", ctypes.c_uint64),
        ("xipos_in", ctypes.c_uint64),
        ("xiquat_in", ctypes.c_uint64),
        ("subtree_com_out", ctypes.c_uint64),
        ("cinert_out", ctypes.c_uint64),
        ("jnt_type", ctypes.c_uint64),
        ("jnt_dofadr", ctypes.c_uint64),
        ("jnt_bodyid", ctypes.c_uint64),
        ("xquat_in", ctypes.c_uint64),
        ("xanchor_in", ctypes.c_uint64),
        ("xaxis_in", ctypes.c_uint64),
        ("cdof_out", ctypes.c_uint64),
        ("xpos_in", ctypes.c_uint64),
        ("cam_mode", ctypes.c_uint64),
        ("cam_bodyid", ctypes.c_uint64),
        ("cam_targetbodyid", ctypes.c_uint64),
        ("cam_pos", ctypes.c_uint64),
        ("cam_quat", ctypes.c_uint64),
        ("cam_poscom0", ctypes.c_uint64),
        ("cam_pos0", ctypes.c_uint64),
        ("cam_mat0", ctypes.c_uint64),
        ("cam_xpos_out", ctypes.c_uint64),
        ("cam_xmat_out", ctypes.c_uint64),
        ("light_mode", ctypes.c_uint64),
        ("light_bodyid", ctypes.c_uint64),
        ("light_targetbodyid", ctypes.c_uint64),
        ("light_pos", ctypes.c_uint64),
        ("light_dir", ctypes.c_uint64),
        ("light_poscom0", ctypes.c_uint64),
        ("light_pos0", ctypes.c_uint64),
        ("light_dir0", ctypes.c_uint64),
        ("light_xpos_out", ctypes.c_uint64),
        ("light_xdir_out", ctypes.c_uint64),
    ]


def _compile_fused_compos_camlight(device, runtime, lanes_per_world: int, has_cam: bool, has_light: bool) -> int | None:
    """Compile fused com_pos [+ camlight] kernel with lanes_per_world in (16, 32, 64)."""
    key = (device.ordinal, lanes_per_world, has_cam, has_light)
    cached = _FUSED_COMPOS_CAMLIGHT_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    cache_dir = wp.config.kernel_cache_dir
    if not cache_dir:
        return None

    blk_size = 128 if lanes_per_world <= 32 else 64
    worlds_per_blk = blk_size // lanes_per_world
    lane_shift = 4 if lanes_per_world == 16 else (5 if lanes_per_world == 32 else 6)
    kernel_name = f"hip_fused_compos_cl_{lanes_per_world}_{int(has_cam)}_{int(has_light)}"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct ComPosCamLightArgs {{
    int nworld, nbody, njnt, ncam, nlight;
    int jt_free, jt_ball, jt_slide, jt_hinge;
    int cl_track, cl_trackcom, cl_targetbody, cl_targetbodycom;
    int bmass_len, bsmass_len, binert_len;
    int s0_bmass, s0_bsmass, s0_binert, s0_xipos, s0_xiquat, s0_scom, s0_cinert;
    int s0_xquat, s0_xanc, s0_xax, s0_cdof, s0_xpos;
    int cpos_len, cquat_len, cposcom0_len, cpos0_len, cmat0_len;
    int s0_cpos, s0_cquat, s0_cposcom0, s0_cpos0, s0_cmat0, s0_cxpos, s0_cxmat;
    int lpos_len, ldir_len, lposcom0_len, lpos0_len, ldir0_len;
    int s0_lpos, s0_ldir, s0_lposcom0, s0_lpos0, s0_ldir0, s0_lxpos, s0_lxdir;
    uint64_t body_mass, body_subtreemass, body_subtreenum, body_rootid, body_inertia;
    uint64_t xipos_in, xiquat_in, subtree_com_out, cinert_out;
    uint64_t jnt_type, jnt_dofadr, jnt_bodyid, xquat_in, xanchor_in, xaxis_in, cdof_out, xpos_in;
    uint64_t cam_mode, cam_bodyid, cam_targetbodyid, cam_pos, cam_quat, cam_poscom0, cam_pos0, cam_mat0, cam_xpos_out, cam_xmat_out;
    uint64_t light_mode, light_bodyid, light_targetbodyid, light_pos, light_dir, light_poscom0, light_pos0, light_dir0, light_xpos_out, light_xdir_out;
}};

__device__ __forceinline__ void _quat_to_mat33(float4 q, float m[9]) {{
    const float q00 = q.x * q.x, q01 = q.x * q.y, q02 = q.x * q.z, q03 = q.x * q.w;
    const float q11 = q.y * q.y, q12 = q.y * q.z, q13 = q.y * q.w;
    const float q22 = q.z * q.z, q23 = q.z * q.w, q33 = q.w * q.w;
    m[0] = q00 + q11 - q22 - q33; m[1] = 2.0f * (q12 - q03);    m[2] = 2.0f * (q13 + q02);
    m[3] = 2.0f * (q12 + q03);    m[4] = q00 - q11 + q22 - q33; m[5] = 2.0f * (q23 - q01);
    m[6] = 2.0f * (q13 - q02);    m[7] = 2.0f * (q23 + q01);    m[8] = q00 - q11 - q22 + q33;
}}

__device__ __forceinline__ void _rot_vec_q(float vx, float vy, float vz, float4 q, float& ox, float& oy, float& oz) {{
    const float dot_uv = q.y * vx + q.z * vy + q.w * vz;
    const float dot_uu = q.y * q.y + q.z * q.z + q.w * q.w;
    const float s2_uu = q.x * q.x - dot_uu;
    const float cx = q.z * vz - q.w * vy;
    const float cy = q.w * vx - q.y * vz;
    const float cz = q.y * vy - q.z * vx;
    ox = 2.0f * (dot_uv * q.y + q.x * cx) + s2_uu * vx;
    oy = 2.0f * (dot_uv * q.z + q.x * cy) + s2_uu * vy;
    oz = 2.0f * (dot_uv * q.w + q.x * cz) + s2_uu * vz;
}}

__device__ __forceinline__ float4 _mul_q(float4 a, float4 b) {{
    return make_float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}}

__device__ __forceinline__ void _norm3(float& x, float& y, float& z) {{
    const float l = sqrtf(x * x + y * y + z * z);
    if (l < 1.0e-15f) {{ x = 1.0f; y = 0.0f; z = 0.0f; }}
    else {{ const float inv = 1.0f / l; x *= inv; y *= inv; z *= inv; }}
}}

extern "C" __launch_bounds__({blk_size}) __global__ void {kernel_name}(ComPosCamLightArgs a)
{{
    const int sub = static_cast<int>(threadIdx.x >> {lane_shift});
    const int tid = static_cast<int>(threadIdx.x & {lanes_per_world - 1});
    const int w = static_cast<int>(blockIdx.x * {worlds_per_blk}u + sub);
    const bool valid_w = (w < a.nworld);
    const int nbody = a.nbody;

    extern __shared__ float smem[];
    const int per_world_floats = nbody * 6;
    float* __restrict__ s_xipos = smem + sub * per_world_floats;
    float* __restrict__ s_scom = s_xipos + nbody * 3;

    const float* __restrict__ bmass_w = valid_w ? (reinterpret_cast<const float*>(a.body_mass) + static_cast<size_t>((a.bmass_len > 1) ? (w % a.bmass_len) : 0) * static_cast<size_t>(a.s0_bmass)) : nullptr;
    const float* __restrict__ bsmass_w = valid_w ? (reinterpret_cast<const float*>(a.body_subtreemass) + static_cast<size_t>((a.bsmass_len > 1) ? (w % a.bsmass_len) : 0) * static_cast<size_t>(a.s0_bsmass)) : nullptr;
    const int* __restrict__ bsubnum = reinterpret_cast<const int*>(a.body_subtreenum);
    float* __restrict__ scom_out_w = valid_w ? (reinterpret_cast<float*>(a.subtree_com_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_scom)) : nullptr;

    // Phase 1: load xipos into LDS
    if (valid_w && tid < nbody) {{
        const float* __restrict__ xipos_w = reinterpret_cast<const float*>(a.xipos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xipos);
        s_xipos[tid * 3 + 0] = xipos_w[tid * 3 + 0];
        s_xipos[tid * 3 + 1] = xipos_w[tid * 3 + 1];
        s_xipos[tid * 3 + 2] = xipos_w[tid * 3 + 2];
    }}
    __syncthreads();

    // Phase 2: _subtree_com (bodyid > 0)
    if (valid_w && tid > 0 && tid < nbody) {{
        float cx = 0.0f, cy = 0.0f, cz = 0.0f;
        const int end = tid + bsubnum[tid];
        for (int j = tid; j < end; ++j) {{
            const float m = bmass_w[j];
            cx += s_xipos[j * 3 + 0] * m;
            cy += s_xipos[j * 3 + 1] * m;
            cz += s_xipos[j * 3 + 2] * m;
        }}
        const float sm = bsmass_w[tid];
        if (sm < 1.0e-15f) {{
            cx = s_xipos[tid * 3 + 0];
            cy = s_xipos[tid * 3 + 1];
            cz = s_xipos[tid * 3 + 2];
        }} else {{
            const float inv = 1.0f / sm;
            cx *= inv; cy *= inv; cz *= inv;
        }}
        s_scom[tid * 3 + 0] = cx;
        s_scom[tid * 3 + 1] = cy;
        s_scom[tid * 3 + 2] = cz;
        scom_out_w[tid * 3 + 0] = cx;
        scom_out_w[tid * 3 + 1] = cy;
        scom_out_w[tid * 3 + 2] = cz;
    }}
    __syncthreads();

    // Phase 3: _subtree_com_world (bodyid == 0)
    if (valid_w && tid == 0) {{
        const float m0 = bmass_w[0];
        float cx = s_xipos[0] * m0;
        float cy = s_xipos[1] * m0;
        float cz = s_xipos[2] * m0;
        int rootid = 1;
        while (rootid < nbody) {{
            const float sm = bsmass_w[rootid];
            cx += s_scom[rootid * 3 + 0] * sm;
            cy += s_scom[rootid * 3 + 1] * sm;
            cz += s_scom[rootid * 3 + 2] * sm;
            const int sn = bsubnum[rootid];
            if (sn <= 0) break;
            rootid += sn;
        }}
        const float sm0 = bsmass_w[0];
        if (sm0 < 1.0e-15f) {{
            cx = s_xipos[0]; cy = s_xipos[1]; cz = s_xipos[2];
        }} else {{
            const float inv = 1.0f / sm0;
            cx *= inv; cy *= inv; cz *= inv;
        }}
        s_scom[0] = cx; s_scom[1] = cy; s_scom[2] = cz;
        scom_out_w[0] = cx; scom_out_w[1] = cy; scom_out_w[2] = cz;
    }}
    __syncthreads();

    // Phase 4: _cinert + _cdof [+ _cam_local_to_global + _light_local_to_global] in parallel
    const int* __restrict__ body_rootid = reinterpret_cast<const int*>(a.body_rootid);

    if (valid_w && tid < nbody) {{
        const float4 xiq = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.xiquat_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xiquat))[tid];
        float R[9];
        _quat_to_mat33(xiq, R);
        const float* __restrict__ binert_w = reinterpret_cast<const float*>(a.body_inertia) + static_cast<size_t>((a.binert_len > 1) ? (w % a.binert_len) : 0) * static_cast<size_t>(a.s0_binert);
        const float ix = binert_w[tid * 3 + 0];
        const float iy = binert_w[tid * 3 + 1];
        const float iz = binert_w[tid * 3 + 2];
        const float mass = bmass_w[tid];
        const int rid = body_rootid[tid];
        const float dx = s_xipos[tid * 3 + 0] - s_scom[rid * 3 + 0];
        const float dy = s_xipos[tid * 3 + 1] - s_scom[rid * 3 + 1];
        const float dz = s_xipos[tid * 3 + 2] - s_scom[rid * 3 + 2];
        const float r00 = R[0] * ix, r01 = R[1] * iy, r02 = R[2] * iz;
        const float r10 = R[3] * ix, r11 = R[4] * iy, r12 = R[5] * iz;
        const float r20 = R[6] * ix, r21 = R[7] * iy, r22 = R[8] * iz;
        float* __restrict__ ci = reinterpret_cast<float*>(a.cinert_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_cinert) + tid * 10;
        ci[0] = (r00 * R[0] + r01 * R[1] + r02 * R[2]) + mass * (dy * dy + dz * dz);
        ci[1] = (r10 * R[3] + r11 * R[4] + r12 * R[5]) + mass * (dx * dx + dz * dz);
        ci[2] = (r20 * R[6] + r21 * R[7] + r22 * R[8]) + mass * (dx * dx + dy * dy);
        ci[3] = (r00 * R[3] + r01 * R[4] + r02 * R[5]) - mass * dx * dy;
        ci[4] = (r00 * R[6] + r01 * R[7] + r02 * R[8]) - mass * dx * dz;
        ci[5] = (r10 * R[6] + r11 * R[7] + r12 * R[8]) - mass * dy * dz;
        ci[6] = mass * dx;
        ci[7] = mass * dy;
        ci[8] = mass * dz;
        ci[9] = mass;
    }}

    if (valid_w && tid < a.njnt) {{
        const int bodyid = reinterpret_cast<const int*>(a.jnt_bodyid)[tid];
        const int dofid = reinterpret_cast<const int*>(a.jnt_dofadr)[tid];
        const int jt = reinterpret_cast<const int*>(a.jnt_type)[tid];
        const int rid = body_rootid[bodyid];
        const float* __restrict__ xanc_w = reinterpret_cast<const float*>(a.xanchor_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xanc);
        const float* __restrict__ xax_w = reinterpret_cast<const float*>(a.xaxis_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xax);
        const float ox = s_scom[rid * 3 + 0] - xanc_w[tid * 3 + 0];
        const float oy = s_scom[rid * 3 + 1] - xanc_w[tid * 3 + 1];
        const float oz = s_scom[rid * 3 + 2] - xanc_w[tid * 3 + 2];
        float* __restrict__ cdof_w = reinterpret_cast<float*>(a.cdof_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_cdof);

        if (jt == a.jt_hinge) {{
            const float ax = xax_w[tid * 3 + 0], ay = xax_w[tid * 3 + 1], az = xax_w[tid * 3 + 2];
            float* __restrict__ d = cdof_w + dofid * 6;
            d[0] = ax; d[1] = ay; d[2] = az;
            d[3] = ay * oz - az * oy;
            d[4] = az * ox - ax * oz;
            d[5] = ax * oy - ay * ox;
        }} else if (jt == a.jt_slide) {{
            const float ax = xax_w[tid * 3 + 0], ay = xax_w[tid * 3 + 1], az = xax_w[tid * 3 + 2];
            float* __restrict__ d = cdof_w + dofid * 6;
            d[0] = 0.0f; d[1] = 0.0f; d[2] = 0.0f;
            d[3] = ax; d[4] = ay; d[5] = az;
        }} else if (jt == a.jt_free || jt == a.jt_ball) {{
            const float4 xq = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.xquat_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xquat))[bodyid];
            float R[9];
            _quat_to_mat33(xq, R);
            int base = dofid;
            if (jt == a.jt_free) {{
                float* __restrict__ d0 = cdof_w + (dofid + 0) * 6;
                d0[0] = 0.0f; d0[1] = 0.0f; d0[2] = 0.0f; d0[3] = 1.0f; d0[4] = 0.0f; d0[5] = 0.0f;
                float* __restrict__ d1 = cdof_w + (dofid + 1) * 6;
                d1[0] = 0.0f; d1[1] = 0.0f; d1[2] = 0.0f; d1[3] = 0.0f; d1[4] = 1.0f; d1[5] = 0.0f;
                float* __restrict__ d2 = cdof_w + (dofid + 2) * 6;
                d2[0] = 0.0f; d2[1] = 0.0f; d2[2] = 0.0f; d2[3] = 0.0f; d2[4] = 0.0f; d2[5] = 1.0f;
                base = dofid + 3;
            }}
            // transpose(R) rows are columns of R
            for (int c = 0; c < 3; ++c) {{
                const float rx = R[0 * 3 + c], ry = R[1 * 3 + c], rz = R[2 * 3 + c];
                float* __restrict__ dc = cdof_w + (base + c) * 6;
                dc[0] = rx; dc[1] = ry; dc[2] = rz;
                dc[3] = ry * oz - rz * oy;
                dc[4] = rz * ox - rx * oz;
                dc[5] = rx * oy - ry * ox;
            }}
        }}
    }}

    if constexpr ({1 if has_cam else 0}) {{
        if (valid_w && tid < a.ncam) {{
            const int cmode = reinterpret_cast<const int*>(a.cam_mode)[tid];
            const int bid = reinterpret_cast<const int*>(a.cam_bodyid)[tid];
            const int tbid = reinterpret_cast<const int*>(a.cam_targetbodyid)[tid];
            const float* __restrict__ xpos_w = reinterpret_cast<const float*>(a.xpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xpos);
            const float4* __restrict__ xquat_w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.xquat_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xquat));
            const float* __restrict__ cpos_w = reinterpret_cast<const float*>(a.cam_pos) + static_cast<size_t>((a.cpos_len > 1) ? (w % a.cpos_len) : 0) * static_cast<size_t>(a.s0_cpos);
            const float4* __restrict__ cquat_w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.cam_quat) + static_cast<size_t>((a.cquat_len > 1) ? (w % a.cquat_len) : 0) * static_cast<size_t>(a.s0_cquat));
            float* __restrict__ cxpos_o = reinterpret_cast<float*>(a.cam_xpos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_cxpos) + tid * 3;
            float* __restrict__ cxmat_o = reinterpret_cast<float*>(a.cam_xmat_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_cxmat) + tid * 9;
            const bool is_tgt = (cmode == a.cl_targetbody || cmode == a.cl_targetbodycom);
            if ((is_tgt && tbid < 0) || (!is_tgt && cmode != a.cl_track && cmode != a.cl_trackcom)) {{
                const float4 xq = xquat_w[bid];
                float rx, ry, rz;
                _rot_vec_q(cpos_w[tid * 3 + 0], cpos_w[tid * 3 + 1], cpos_w[tid * 3 + 2], xq, rx, ry, rz);
                cxpos_o[0] = xpos_w[bid * 3 + 0] + rx;
                cxpos_o[1] = xpos_w[bid * 3 + 1] + ry;
                cxpos_o[2] = xpos_w[bid * 3 + 2] + rz;
                float m[9];
                _quat_to_mat33(_mul_q(xq, cquat_w[tid]), m);
                for (int k = 0; k < 9; ++k) cxmat_o[k] = m[k];
            }} else if (cmode == a.cl_track) {{
                const float* __restrict__ cm0 = reinterpret_cast<const float*>(a.cam_mat0) + static_cast<size_t>((a.cmat0_len > 1) ? (w % a.cmat0_len) : 0) * static_cast<size_t>(a.s0_cmat0) + tid * 9;
                const float* __restrict__ cp0 = reinterpret_cast<const float*>(a.cam_pos0) + static_cast<size_t>((a.cpos0_len > 1) ? (w % a.cpos0_len) : 0) * static_cast<size_t>(a.s0_cpos0) + tid * 3;
                for (int k = 0; k < 9; ++k) cxmat_o[k] = cm0[k];
                cxpos_o[0] = xpos_w[bid * 3 + 0] + cp0[0];
                cxpos_o[1] = xpos_w[bid * 3 + 1] + cp0[1];
                cxpos_o[2] = xpos_w[bid * 3 + 2] + cp0[2];
            }} else if (cmode == a.cl_trackcom) {{
                const float* __restrict__ cm0 = reinterpret_cast<const float*>(a.cam_mat0) + static_cast<size_t>((a.cmat0_len > 1) ? (w % a.cmat0_len) : 0) * static_cast<size_t>(a.s0_cmat0) + tid * 9;
                const float* __restrict__ cpc0 = reinterpret_cast<const float*>(a.cam_poscom0) + static_cast<size_t>((a.cposcom0_len > 1) ? (w % a.cposcom0_len) : 0) * static_cast<size_t>(a.s0_cposcom0) + tid * 3;
                for (int k = 0; k < 9; ++k) cxmat_o[k] = cm0[k];
                cxpos_o[0] = s_scom[bid * 3 + 0] + cpc0[0];
                cxpos_o[1] = s_scom[bid * 3 + 1] + cpc0[1];
                cxpos_o[2] = s_scom[bid * 3 + 2] + cpc0[2];
            }} else {{
                const float4 xq = xquat_w[bid];
                float rx, ry, rz;
                _rot_vec_q(cpos_w[tid * 3 + 0], cpos_w[tid * 3 + 1], cpos_w[tid * 3 + 2], xq, rx, ry, rz);
                const float cx = xpos_w[bid * 3 + 0] + rx;
                const float cy = xpos_w[bid * 3 + 1] + ry;
                const float cz = xpos_w[bid * 3 + 2] + rz;
                cxpos_o[0] = cx; cxpos_o[1] = cy; cxpos_o[2] = cz;
                const float* __restrict__ tp = (cmode == a.cl_targetbodycom) ? (s_scom + tbid * 3) : (xpos_w + tbid * 3);
                float z0 = cx - tp[0], z1 = cy - tp[1], z2 = cz - tp[2];
                _norm3(z0, z1, z2);
                float x0 = -z1, x1 = z0, x2 = 0.0f;
                _norm3(x0, x1, x2);
                float y0 = z1 * x2 - z2 * x1, y1 = z2 * x0 - z0 * x2, y2 = z0 * x1 - z1 * x0;
                _norm3(y0, y1, y2);
                cxmat_o[0] = x0; cxmat_o[1] = y0; cxmat_o[2] = z0;
                cxmat_o[3] = x1; cxmat_o[4] = y1; cxmat_o[5] = z1;
                cxmat_o[6] = x2; cxmat_o[7] = y2; cxmat_o[8] = z2;
            }}
        }}
    }}

    if constexpr ({1 if has_light else 0}) {{
        if (valid_w && tid < a.nlight) {{
            const int lmode = reinterpret_cast<const int*>(a.light_mode)[tid];
            const int bid = reinterpret_cast<const int*>(a.light_bodyid)[tid];
            const int tbid = reinterpret_cast<const int*>(a.light_targetbodyid)[tid];
            const float* __restrict__ xpos_w = reinterpret_cast<const float*>(a.xpos_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xpos);
            const float4* __restrict__ xquat_w = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.xquat_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_xquat));
            const float* __restrict__ lpos_w = reinterpret_cast<const float*>(a.light_pos) + static_cast<size_t>((a.lpos_len > 1) ? (w % a.lpos_len) : 0) * static_cast<size_t>(a.s0_lpos);
            const float* __restrict__ ldir_w = reinterpret_cast<const float*>(a.light_dir) + static_cast<size_t>((a.ldir_len > 1) ? (w % a.ldir_len) : 0) * static_cast<size_t>(a.s0_ldir);
            float* __restrict__ lxpos_o = reinterpret_cast<float*>(a.light_xpos_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_lxpos) + tid * 3;
            float* __restrict__ lxdir_o = reinterpret_cast<float*>(a.light_xdir_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_lxdir) + tid * 3;
            const bool is_tgt = (lmode == a.cl_targetbody || lmode == a.cl_targetbodycom);
            if (is_tgt && tbid < 0) {{
                const float4 xq = xquat_w[bid];
                float rx, ry, rz, dx, dy, dz;
                _rot_vec_q(lpos_w[tid * 3 + 0], lpos_w[tid * 3 + 1], lpos_w[tid * 3 + 2], xq, rx, ry, rz);
                _rot_vec_q(ldir_w[tid * 3 + 0], ldir_w[tid * 3 + 1], ldir_w[tid * 3 + 2], xq, dx, dy, dz);
                lxpos_o[0] = xpos_w[bid * 3 + 0] + rx;
                lxpos_o[1] = xpos_w[bid * 3 + 1] + ry;
                lxpos_o[2] = xpos_w[bid * 3 + 2] + rz;
                lxdir_o[0] = dx; lxdir_o[1] = dy; lxdir_o[2] = dz;
            }} else {{
                float dx, dy, dz;
                if (lmode == a.cl_track) {{
                    const float* __restrict__ ld0 = reinterpret_cast<const float*>(a.light_dir0) + static_cast<size_t>((a.ldir0_len > 1) ? (w % a.ldir0_len) : 0) * static_cast<size_t>(a.s0_ldir0) + tid * 3;
                    const float* __restrict__ lp0 = reinterpret_cast<const float*>(a.light_pos0) + static_cast<size_t>((a.lpos0_len > 1) ? (w % a.lpos0_len) : 0) * static_cast<size_t>(a.s0_lpos0) + tid * 3;
                    lxpos_o[0] = xpos_w[bid * 3 + 0] + lp0[0];
                    lxpos_o[1] = xpos_w[bid * 3 + 1] + lp0[1];
                    lxpos_o[2] = xpos_w[bid * 3 + 2] + lp0[2];
                    dx = ld0[0]; dy = ld0[1]; dz = ld0[2];
                }} else if (lmode == a.cl_trackcom) {{
                    const float* __restrict__ ld0 = reinterpret_cast<const float*>(a.light_dir0) + static_cast<size_t>((a.ldir0_len > 1) ? (w % a.ldir0_len) : 0) * static_cast<size_t>(a.s0_ldir0) + tid * 3;
                    const float* __restrict__ lpc0 = reinterpret_cast<const float*>(a.light_poscom0) + static_cast<size_t>((a.lposcom0_len > 1) ? (w % a.lposcom0_len) : 0) * static_cast<size_t>(a.s0_lposcom0) + tid * 3;
                    lxpos_o[0] = s_scom[bid * 3 + 0] + lpc0[0];
                    lxpos_o[1] = s_scom[bid * 3 + 1] + lpc0[1];
                    lxpos_o[2] = s_scom[bid * 3 + 2] + lpc0[2];
                    dx = ld0[0]; dy = ld0[1]; dz = ld0[2];
                }} else if (is_tgt) {{
                    const float4 xq = xquat_w[bid];
                    float rx, ry, rz;
                    _rot_vec_q(lpos_w[tid * 3 + 0], lpos_w[tid * 3 + 1], lpos_w[tid * 3 + 2], xq, rx, ry, rz);
                    const float lx = xpos_w[bid * 3 + 0] + rx;
                    const float ly = xpos_w[bid * 3 + 1] + ry;
                    const float lz = xpos_w[bid * 3 + 2] + rz;
                    lxpos_o[0] = lx; lxpos_o[1] = ly; lxpos_o[2] = lz;
                    const float* __restrict__ tp = (lmode == a.cl_targetbodycom) ? (s_scom + tbid * 3) : (xpos_w + tbid * 3);
                    dx = tp[0] - lx; dy = tp[1] - ly; dz = tp[2] - lz;
                }} else {{
                    const float4 xq = xquat_w[bid];
                    float rx, ry, rz;
                    _rot_vec_q(lpos_w[tid * 3 + 0], lpos_w[tid * 3 + 1], lpos_w[tid * 3 + 2], xq, rx, ry, rz);
                    _rot_vec_q(ldir_w[tid * 3 + 0], ldir_w[tid * 3 + 1], ldir_w[tid * 3 + 2], xq, dx, dy, dz);
                    lxpos_o[0] = xpos_w[bid * 3 + 0] + rx;
                    lxpos_o[1] = xpos_w[bid * 3 + 1] + ry;
                    lxpos_o[2] = xpos_w[bid * 3 + 2] + rz;
                }}
                _norm3(dx, dy, dz);
                lxdir_o[0] = dx; lxdir_o[1] = dy; lxdir_o[2] = dz;
            }}
        }}
    }}
}}
"""
    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_compos_cl_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _FUSED_COMPOS_CAMLIGHT_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass24_compos_camlight_fusion(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 24: Fuse (_subtree_com -> _subtree_com_world -> _cinert -> _cdof [-> _cam_local_to_global] [-> _light_local_to_global])."""
    if not parent_graph or os.environ.get("WARP_HIP_COMPOS_CAMLIGHT_FUSION", "1") == "0":
        return 0
    if not (_SUBTREE_COM_REGISTRY and _SUBTREE_COM_WORLD_REGISTRY and _CINERT_REGISTRY and _CDOF_REGISTRY):
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    p_edges = _get_graph_edges(core, parent_graph)
    if not p_nodes or p_edges is None:
        return 0

    p_kernels: dict[int, _KernelNodeInfo] = {}
    for pn in p_nodes:
        pki, _ = _inspect_kernel_node(core, pn)
        if pki is not None:
            p_kernels[pn] = pki

    p_fwd, p_rev = _build_adj(p_edges)
    _TR = (_NODE_TYPE_EMPTY, _NODE_TYPE_EVENT_RECORD)

    def _next_kernel(node: int) -> _KernelNodeInfo | None:
        cur = node
        visited = {cur}
        for _ in range(10):
            succs = p_fwd.get(cur, ())
            if len(succs) != 1:
                return None
            nxt = succs[0]
            if nxt in visited or len(p_rev.get(nxt, ())) != 1:
                return None
            visited.add(nxt)
            if nxt in p_kernels:
                return p_kernels[nxt]
            if int(core.wp_hip_graph_node_get_type(ctypes.c_void_p(nxt))) in _TR:
                cur = nxt
                continue
            return None
        return None

    fused = 0
    used_nodes: set[int] = set()

    for sc_node, sc_info in p_kernels.items():
        if sc_node in used_nodes or sc_info.func not in _SUBTREE_COM_REGISTRY:
            continue
        scw_info = _next_kernel(sc_node)
        if scw_info is None or scw_info.node in used_nodes or scw_info.func not in _SUBTREE_COM_WORLD_REGISTRY:
            continue
        ci_info = _next_kernel(scw_info.node)
        if ci_info is None or ci_info.node in used_nodes or ci_info.func not in _CINERT_REGISTRY:
            continue
        cd_info = _next_kernel(ci_info.node)
        if cd_info is None or cd_info.node in used_nodes or cd_info.func not in _CDOF_REGISTRY:
            continue

        scb = _read_launch_bounds(sc_info.kernel_params, 2)
        scwb = _read_launch_bounds(scw_info.kernel_params, 1)
        cib = _read_launch_bounds(ci_info.kernel_params, 2)
        cdb = _read_launch_bounds(cd_info.kernel_params, 2)
        if any(b is None for b in (scb, scwb, cib, cdb)):
            continue
        nworld = int(scb.shape[0])
        nbody = int(scb.shape[1])
        njnt = int(cdb.shape[1])
        if (
            nworld <= 0 or nbody <= 0 or nbody > 64 or njnt <= 0 or njnt > 64
            or int(scwb.shape[0]) != nworld or int(cib.shape[0]) != nworld or int(cib.shape[1]) != nbody
            or int(cdb.shape[0]) != nworld
        ):
            continue
        w_nbody = _read_scalar_i32(scw_info.kernel_params, 0)
        if w_nbody != nbody:
            continue

        def _rd(ki, idx):
            return _read_array_desc(ki.kernel_params, idx)

        bmass, bsmass, bsubnum, xipos, scom = (_rd(sc_info, i) for i in range(5))
        w_bmass, w_bsmass, w_bsubnum, w_xipos, w_scom_in, w_scom_out = (_rd(scw_info, i) for i in range(1, 7))
        c_broot, c_bmass, binert, c_xipos, xiquat, c_scom, cinert = (_rd(ci_info, i) for i in range(7))
        d_broot, jtype, jdofadr, jbodyid, xquat, xanc, xax, d_scom, cdof = (_rd(cd_info, i) for i in range(9))

        req = (bmass, bsmass, bsubnum, xipos, scom, w_bmass, w_bsmass, w_bsubnum, w_xipos, w_scom_in, w_scom_out,
               c_broot, c_bmass, binert, c_xipos, xiquat, c_scom, cinert,
               d_broot, jtype, jdofadr, jbodyid, xquat, xanc, xax, d_scom, cdof)
        if any(d is None or not d.data for d in req):
            continue
        if (
            w_bmass.data != bmass.data or w_bsmass.data != bsmass.data or w_bsubnum.data != bsubnum.data
            or w_xipos.data != xipos.data or w_scom_in.data != scom.data or w_scom_out.data != scom.data
            or c_bmass.data != bmass.data or c_xipos.data != xipos.data or c_scom.data != scom.data
            or d_broot.data != c_broot.data or d_scom.data != scom.data
        ):
            continue
        if (
            any(d.strides[0] != 4 for d in (bsubnum, c_broot, jtype, jdofadr, jbodyid))
            or any(d.strides[1] != 4 for d in (bmass, bsmass))
            or any(d.strides[1] != 12 for d in (xipos, scom, binert, xanc, xax))
            or any(d.strides[1] != 16 or (int(d.strides[0]) % 16) != 0 for d in (xiquat, xquat))
            or cinert.strides[1] != 40
            or cdof.strides[1] != 24
        ):
            continue

        # Optional downstream _cam_local_to_global and/or _light_local_to_global
        cam_info: _KernelNodeInfo | None = None
        light_info: _KernelNodeInfo | None = None
        ncam = 0
        nlight = 0
        cl_track = cl_trackcom = cl_targetbody = cl_targetbodycom = 0
        xpos_d = None
        cam_ds = None
        light_ds = None

        nxt1 = _next_kernel(cd_info.node)
        if nxt1 is not None and nxt1.node not in used_nodes and nxt1.func in _CAM_L2G_REGISTRY:
            cb = _read_launch_bounds(nxt1.kernel_params, 2)
            cds = [_rd(nxt1, i) for i in range(13)]
            if (
                cb is not None and int(cb.shape[0]) == nworld and 0 < int(cb.shape[1]) <= 64
                and all(d is not None and d.data for d in cds)
                and cds[9].data == xquat.data and cds[10].data == scom.data
                and all(cds[k].strides[0] == 4 for k in range(3))
                and all(cds[k].strides[1] == 12 for k in (3, 5, 6, 8, 11))
                and cds[4].strides[1] == 16 and (int(cds[4].strides[0]) % 16) == 0
                and cds[7].strides[1] == 36 and cds[12].strides[1] == 36
            ):
                cam_info = nxt1
                ncam = int(cb.shape[1])
                cam_ds = cds
                xpos_d = cds[8]
                cm_m = _CAM_L2G_REGISTRY[nxt1.func]
                cl_track, cl_trackcom, cl_targetbody, cl_targetbodycom = (
                    cm_m["cl_track"], cm_m["cl_trackcom"], cm_m["cl_targetbody"], cm_m["cl_targetbodycom"]
                )
                nxt1 = _next_kernel(cam_info.node)

        if nxt1 is not None and nxt1.node not in used_nodes and nxt1.func in _LIGHT_L2G_REGISTRY:
            lb = _read_launch_bounds(nxt1.kernel_params, 2)
            lds = [_rd(nxt1, i) for i in range(13)]
            if (
                lb is not None and int(lb.shape[0]) == nworld and 0 < int(lb.shape[1]) <= 64
                and all(d is not None and d.data for d in lds)
                and lds[9].data == xquat.data and lds[10].data == scom.data
                and (xpos_d is None or lds[8].data == xpos_d.data)
                and all(lds[k].strides[0] == 4 for k in range(3))
                and all(lds[k].strides[1] == 12 for k in (3, 4, 5, 6, 7, 8, 11, 12))
            ):
                light_info = nxt1
                nlight = int(lb.shape[1])
                light_ds = lds
                xpos_d = lds[8]
                lm_m = _LIGHT_L2G_REGISTRY[nxt1.func]
                cl_track, cl_trackcom, cl_targetbody, cl_targetbodycom = (
                    lm_m["cl_track"], lm_m["cl_trackcom"], lm_m["cl_targetbody"], lm_m["cl_targetbodycom"]
                )

        max_dim = max(nbody, njnt, ncam, nlight)
        if max_dim <= 16:
            lanes = 16
            wpb = 8
            blk = (128, 1, 1)
        elif max_dim <= 32:
            lanes = 32
            wpb = 4
            blk = (128, 1, 1)
        else:
            lanes = 64
            wpb = 1
            blk = (64, 1, 1)

        fn_ptr = _compile_fused_compos_camlight(device, runtime, lanes, cam_info is not None, light_info is not None)
        if not fn_ptr:
            continue

        cdm = _CDOF_REGISTRY[cd_info.func]
        args_obj = _ComPosCamLightArgs(
            nworld=nworld, nbody=nbody, njnt=njnt, ncam=ncam, nlight=nlight,
            jt_free=cdm["jt_free"], jt_ball=cdm["jt_ball"], jt_slide=cdm["jt_slide"], jt_hinge=cdm["jt_hinge"],
            cl_track=cl_track, cl_trackcom=cl_trackcom, cl_targetbody=cl_targetbody, cl_targetbodycom=cl_targetbodycom,
            bmass_len=int(bmass.shape[0]), bsmass_len=int(bsmass.shape[0]), binert_len=int(binert.shape[0]),
            s0_bmass=int(bmass.strides[0]) // 4, s0_bsmass=int(bsmass.strides[0]) // 4, s0_binert=int(binert.strides[0]) // 4,
            s0_xipos=int(xipos.strides[0]) // 4, s0_xiquat=int(xiquat.strides[0]) // 4,
            s0_scom=int(scom.strides[0]) // 4, s0_cinert=int(cinert.strides[0]) // 4,
            s0_xquat=int(xquat.strides[0]) // 4, s0_xanc=int(xanc.strides[0]) // 4,
            s0_xax=int(xax.strides[0]) // 4, s0_cdof=int(cdof.strides[0]) // 4,
            s0_xpos=(int(xpos_d.strides[0]) // 4) if xpos_d is not None else 0,
            cpos_len=int(cam_ds[3].shape[0]) if cam_ds else 0,
            cquat_len=int(cam_ds[4].shape[0]) if cam_ds else 0,
            cposcom0_len=int(cam_ds[5].shape[0]) if cam_ds else 0,
            cpos0_len=int(cam_ds[6].shape[0]) if cam_ds else 0,
            cmat0_len=int(cam_ds[7].shape[0]) if cam_ds else 0,
            s0_cpos=(int(cam_ds[3].strides[0]) // 4) if cam_ds else 0,
            s0_cquat=(int(cam_ds[4].strides[0]) // 4) if cam_ds else 0,
            s0_cposcom0=(int(cam_ds[5].strides[0]) // 4) if cam_ds else 0,
            s0_cpos0=(int(cam_ds[6].strides[0]) // 4) if cam_ds else 0,
            s0_cmat0=(int(cam_ds[7].strides[0]) // 4) if cam_ds else 0,
            s0_cxpos=(int(cam_ds[11].strides[0]) // 4) if cam_ds else 0,
            s0_cxmat=(int(cam_ds[12].strides[0]) // 4) if cam_ds else 0,
            lpos_len=int(light_ds[3].shape[0]) if light_ds else 0,
            ldir_len=int(light_ds[4].shape[0]) if light_ds else 0,
            lposcom0_len=int(light_ds[5].shape[0]) if light_ds else 0,
            lpos0_len=int(light_ds[6].shape[0]) if light_ds else 0,
            ldir0_len=int(light_ds[7].shape[0]) if light_ds else 0,
            s0_lpos=(int(light_ds[3].strides[0]) // 4) if light_ds else 0,
            s0_ldir=(int(light_ds[4].strides[0]) // 4) if light_ds else 0,
            s0_lposcom0=(int(light_ds[5].strides[0]) // 4) if light_ds else 0,
            s0_lpos0=(int(light_ds[6].strides[0]) // 4) if light_ds else 0,
            s0_ldir0=(int(light_ds[7].strides[0]) // 4) if light_ds else 0,
            s0_lxpos=(int(light_ds[11].strides[0]) // 4) if light_ds else 0,
            s0_lxdir=(int(light_ds[12].strides[0]) // 4) if light_ds else 0,
            body_mass=int(bmass.data), body_subtreemass=int(bsmass.data), body_subtreenum=int(bsubnum.data),
            body_rootid=int(c_broot.data), body_inertia=int(binert.data),
            xipos_in=int(xipos.data), xiquat_in=int(xiquat.data),
            subtree_com_out=int(scom.data), cinert_out=int(cinert.data),
            jnt_type=int(jtype.data), jnt_dofadr=int(jdofadr.data), jnt_bodyid=int(jbodyid.data),
            xquat_in=int(xquat.data), xanchor_in=int(xanc.data), xaxis_in=int(xax.data), cdof_out=int(cdof.data),
            xpos_in=int(xpos_d.data) if xpos_d is not None else 0,
            cam_mode=int(cam_ds[0].data) if cam_ds else 0,
            cam_bodyid=int(cam_ds[1].data) if cam_ds else 0,
            cam_targetbodyid=int(cam_ds[2].data) if cam_ds else 0,
            cam_pos=int(cam_ds[3].data) if cam_ds else 0,
            cam_quat=int(cam_ds[4].data) if cam_ds else 0,
            cam_poscom0=int(cam_ds[5].data) if cam_ds else 0,
            cam_pos0=int(cam_ds[6].data) if cam_ds else 0,
            cam_mat0=int(cam_ds[7].data) if cam_ds else 0,
            cam_xpos_out=int(cam_ds[11].data) if cam_ds else 0,
            cam_xmat_out=int(cam_ds[12].data) if cam_ds else 0,
            light_mode=int(light_ds[0].data) if light_ds else 0,
            light_bodyid=int(light_ds[1].data) if light_ds else 0,
            light_targetbodyid=int(light_ds[2].data) if light_ds else 0,
            light_pos=int(light_ds[3].data) if light_ds else 0,
            light_dir=int(light_ds[4].data) if light_ds else 0,
            light_poscom0=int(light_ds[5].data) if light_ds else 0,
            light_pos0=int(light_ds[6].data) if light_ds else 0,
            light_dir0=int(light_ds[7].data) if light_ds else 0,
            light_xpos_out=int(light_ds[11].data) if light_ds else 0,
            light_xdir_out=int(light_ds[12].data) if light_ds else 0,
        )

        args_size = ctypes.sizeof(_ComPosCamLightArgs)
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr

        smem_bytes = wpb * nbody * 6 * 4
        grid = ((nworld + wpb - 1) // wpb, 1, 1)
        if _set_kernel_node_info(core, sc_node, fn_ptr, grid, blk, smem_bytes, int(host_buf), ok_ret):
            for bn in (scw_info.node, ci_info.node, cd_info.node):
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(bn))
                used_nodes.add(bn)
            if cam_info is not None:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(cam_info.node))
                used_nodes.add(cam_info.node)
            if light_info is not None:
                core.wp_hip_graph_bypass_and_destroy_node(ctypes.c_void_p(parent_graph), ctypes.c_void_p(light_info.node))
                used_nodes.add(light_info.node)
            used_nodes.add(sc_node)
            fused += 1

    return fused


def _append_chol_solve_block_tag(adj, forward_body: str, writes_out: list[int]) -> None:
    """Structurally match _tile_cholesky_factorize_solve_block (store_factor=False, enable_sleep=False, N<=16) for Pass 25."""
    import re  # noqa: PLC0415
    from warp._src.types import array, float32, int32, matches_array_class  # noqa: PLC0415

    if adj.kernel_dim != 2 or len(adj.args) != 9:
        return
    if not all(matches_array_class(adj.args[k].type, array) and adj.args[k].type.ndim == 1 and adj.args[k].type.dtype == int32 for k in (0, 1, 4, 5)):
        return
    if not all(matches_array_class(adj.args[k].type, array) and adj.args[k].type.ndim == 2 and adj.args[k].type.dtype == float32 for k in (2, 6, 7, 8)):
        return
    if not (matches_array_class(adj.args[3].type, array) and adj.args[3].type.ndim == 2 and adj.args[3].type.dtype == int32):
        return
    # Require store_factor=False (L_out unused) and enable_sleep=False (tree_awake unused)
    if f"var_{adj.args[3].label}" in forward_body or f"var_{adj.args[8].label}" in forward_body:
        return
    m = re.search(r"hip_wave32_cholesky_solve_indexed<(\d+),\s*(true|false),", forward_body)
    if m is None:
        return
    n = int(m.group(1))
    upper = 1 if m.group(2) == "true" else 0
    if not (2 <= n <= 12):
        return
    writes_out.extend([_RW_TAG_CHOL_SOLVE_BLOCK, 3, n, upper, 9])


class _Subwave16CholArgs(ctypes.Structure):
    _fields_ = [
        ("nworld", ctypes.c_int32),
        ("nblk", ctypes.c_int32),
        ("m_cols", ctypes.c_int32),
        ("s0_M", ctypes.c_int32),
        ("s0_y", ctypes.c_int32),
        ("s0_x", ctypes.c_int32),
        ("M_in", ctypes.c_uint64),
        ("block_elemid", ctypes.c_uint64),
        ("block_dof", ctypes.c_uint64),
        ("y_in", ctypes.c_uint64),
        ("x_out", ctypes.c_uint64),
    ]


def _compile_subwave16_chol_solve(device, runtime, n: int, upper: bool) -> int | None:
    """Compile register-only Subwave-16 (2 worlds/wave32, 8 worlds/128-thread block) Cholesky+solve for N<=16."""
    key = (device.ordinal, n, upper)
    cached = _SUBWAVE16_CHOL_CACHE.get(key)
    if cached is not None:
        return cached[1]

    import hashlib  # noqa: PLC0415
    import warp as wp  # noqa: PLC0415

    cache_dir = wp.config.kernel_cache_dir
    if not cache_dir:
        return None

    kernel_name = f"hip_subwave16_chol_solve_n{n}_u{int(upper)}"
    src = f"""#include <hip/hip_runtime.h>
#include <stdint.h>

struct Subwave16CholArgs {{
    int nworld, nblk, m_cols, s0_M, s0_y, s0_x;
    uint64_t M_in, block_elemid, block_dof, y_in, x_out;
}};

// 2 worlds per wave32 = 8 worlds per 128-thread block, 0 B LDS, 100% register-only
extern "C" __launch_bounds__(128) __global__ void {kernel_name}(Subwave16CholArgs a)
{{
    constexpr int N = {n};
    constexpr bool UPPER = {"true" if upper else "false"};
    const int sub = static_cast<int>(threadIdx.x >> 4);
    const int r = static_cast<int>(threadIdx.x & 15u);
    const int idx = static_cast<int>(blockIdx.x * 8u + sub);
    const int total = a.nworld * a.nblk;
    if (idx >= total) return;

    const int w = (a.nblk == 1) ? idx : (idx / a.nblk);
    const int blk = (a.nblk == 1) ? 0 : (idx - w * a.nblk);
    const int start = reinterpret_cast<const int*>(a.block_dof)[blk];
    const int* __restrict__ elemid_blk = reinterpret_cast<const int*>(a.block_elemid) + blk * (N * N);
    const float* __restrict__ M_w = reinterpret_cast<const float*>(a.M_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_M);
    const float* __restrict__ y_w = reinterpret_cast<const float*>(a.y_in) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_y);
    float* __restrict__ x_w = reinterpret_cast<float*>(a.x_out) + static_cast<size_t>(w) * static_cast<size_t>(a.s0_x);

    float Lrow[N];
    #pragma unroll
    for (int c = 0; c < N; ++c) {{
        float val = 0.0f;
        if (r < N && c <= r) {{
            const int pos = UPPER ? (c * N + r) : (r * N + c);
            const int eid = elemid_blk[pos];
            if (eid >= 0 && eid < a.m_cols) {{
                val = M_w[eid];
            }}
        }}
        Lrow[c] = val;
    }}

    float x = (r < N) ? y_w[start + r] : 0.0f;

    // Cholesky factorization L * L^T = A (lower triangular L stored in Lrow[0..r] on lane r)
    #pragma unroll
    for (int k = 0; k < N; ++k) {{
        const float diag = __shfl(Lrow[k], k, 16);
        const float d = sqrtf(fmaxf(diag, 1.0e-30f));
        const float inv_d = 1.0f / d;
        if (r == k) {{
            Lrow[k] = d;
        }} else if (r > k && r < N) {{
            Lrow[k] *= inv_d;
        }}
        const float lrk = Lrow[k];
        #pragma unroll
        for (int c = k + 1; c < N; ++c) {{
            const float lck = __shfl(lrk, c, 16);
            if (r >= c && r < N) {{
                Lrow[c] -= lrk * lck;
            }}
        }}
    }}

    // Forward substitution: L * z = y
    #pragma unroll
    for (int k = 0; k < N; ++k) {{
        if (r == k) {{
            x /= Lrow[k];
        }}
        const float xk = __shfl(x, k, 16);
        if (r > k && r < N) {{
            x -= Lrow[k] * xk;
        }}
    }}

    // Backward substitution: L^T * sol = z
    #pragma unroll
    for (int k = N - 1; k >= 0; --k) {{
        float prod = (r > k && r < N) ? (Lrow[k] * x) : 0.0f;
        prod += __shfl_down(prod, 8, 16);
        prod += __shfl_down(prod, 4, 16);
        prod += __shfl_down(prod, 2, 16);
        prod += __shfl_down(prod, 1, 16);
        const float sum = __shfl(prod, 0, 16);
        if (r == k) {{
            x = (x - sum) / Lrow[k];
        }}
    }}

    if (r < N) {{
        x_w[start + r] = x;
    }}
}}
"""
    h = hashlib.sha256((device.arch_str + "\n" + src).encode("utf-8")).hexdigest()[:16]
    out_dir = os.path.join(cache_dir, f"hip_subwave16_chol_{h}")
    os.makedirs(out_dir, exist_ok=True)
    cu_path = os.path.join(out_dir, f"{kernel_name}.cu")
    hsaco_path = os.path.join(out_dir, f"{kernel_name}.hsaco")

    if not os.path.exists(hsaco_path):
        tmp_cu = f"{cu_path}.tmp.{os.getpid()}"
        with open(tmp_cu, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_cu, cu_path)
        tmp_hsaco = f"{hsaco_path}.tmp.{os.getpid()}"
        from warp._src import build as _wp_build  # noqa: PLC0415

        try:
            _wp_build.build_cuda(
                cu_path,
                device.arch_str,
                tmp_hsaco,
                pch_dir=None,
                config="release",
                optimization_level=3,
                verify_fp=False,
                fast_math=True,
                fuse_fp=True,
                use_precompiled_headers=False,
            )
            os.replace(tmp_hsaco, hsaco_path)
        except Exception:
            if os.path.exists(tmp_hsaco):
                try:
                    os.remove(tmp_hsaco)
                except OSError:
                    pass
            return None

    mod = runtime.core.wp_cuda_load_module(device.context, hsaco_path.encode("utf-8"))
    if not mod:
        return None
    fn = runtime.core.wp_cuda_get_kernel(device.context, mod, kernel_name.encode("utf-8"))
    if not fn:
        return None
    fn_int = int(fn.value) if hasattr(fn, "value") else int(fn)
    mod_int = int(mod.value) if hasattr(mod, "value") else int(mod)
    _SUBWAVE16_CHOL_CACHE[key] = (mod_int, fn_int)
    return fn_int


def _plan_pass25_subwave16_cholesky(
    core,
    device,
    runtime,
    parent_graph: int,
    ok_ret: int,
) -> int:
    """Pass 25: Rewrite small-N (<=16) _tile_cholesky_factorize_solve_block into 2-worlds/wave32 (8 worlds/block) register-only Cholesky."""
    if not parent_graph or os.environ.get("WARP_HIP_SUBWAVE16_CHOL", "1") == "0":
        return 0
    if not _CHOL_SOLVE_BLOCK_REGISTRY:
        return 0

    p_nodes = _get_graph_nodes(core, parent_graph)
    if not p_nodes:
        return 0

    rewritten = 0
    for pn in p_nodes:
        ki, _ = _inspect_kernel_node(core, pn)
        if ki is None or ki.func not in _CHOL_SOLVE_BLOCK_REGISTRY:
            continue
        cm = _CHOL_SOLVE_BLOCK_REGISTRY[ki.func]
        n = cm["n"]
        upper = cm["upper"]
        b = _read_launch_bounds(ki.kernel_params, 2)
        if b is None:
            continue
        nworld = int(b.shape[0])
        nblk = int(b.shape[1])
        if nblk != 1 or nworld < 16384:
            continue
        M_in = _read_array_desc(ki.kernel_params, 2)
        beid = _read_array_desc(ki.kernel_params, 4)
        bdof = _read_array_desc(ki.kernel_params, 5)
        y_in = _read_array_desc(ki.kernel_params, 6)
        x_out = _read_array_desc(ki.kernel_params, 7)
        if any(d is None or not d.data for d in (M_in, beid, bdof, y_in, x_out)):
            continue
        if (
            M_in.strides[1] != 4 or y_in.strides[1] != 4 or x_out.strides[1] != 4
            or beid.strides[0] != 4 or bdof.strides[0] != 4
        ):
            continue
        fn_ptr = _compile_subwave16_chol_solve(device, runtime, n, upper)
        if not fn_ptr:
            continue
        args_obj = _Subwave16CholArgs(
            nworld=nworld, nblk=nblk, m_cols=int(M_in.shape[1]),
            s0_M=int(M_in.strides[0]) // 4, s0_y=int(y_in.strides[0]) // 4, s0_x=int(x_out.strides[0]) // 4,
            M_in=int(M_in.data), block_elemid=int(beid.data), block_dof=int(bdof.data),
            y_in=int(y_in.data), x_out=int(x_out.data),
        )
        args_size = ctypes.sizeof(_Subwave16CholArgs)
        host_buf = core.wp_hip_graph_alloc_host_params(ctypes.c_void_p(parent_graph), ctypes.c_size_t(16 + args_size))
        if not host_buf:
            continue
        arg_addr = int(host_buf) + 16
        ctypes.memmove(arg_addr, ctypes.byref(args_obj), args_size)
        ctypes.c_uint64.from_address(int(host_buf)).value = arg_addr
        grid = ((nworld * nblk + 7) // 8, 1, 1)
        if _set_kernel_node_info(core, pn, fn_ptr, grid, (128, 1, 1), 0, int(host_buf), ok_ret):
            rewritten += 1

    return rewritten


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

    # Run Pass 15 BEFORE Passes 14/8/9/12/16-21 while all nodes in parent_graph + body_ptr
    # are still original registered Warp kernels, then snapshot post-Pass-15 read spans so
    # Pass 15b can soundly verify planner-synthesized fused kernels at capture_end.
    pre_unreg_funcs: set[int] = set()
    pre_read_spans: list[tuple[int, int]] = []
    if parent_graph:
        pre_p_nodes = _get_graph_nodes(core, parent_graph) or ()
        pre_p_kernels: dict[int, _KernelNodeInfo] = {}
        for pn in pre_p_nodes:
            pki, _ = _inspect_kernel_node(core, pn)
            if pki is not None:
                pre_p_kernels[pn] = pki
        summary["pass15_dead_kernels"] = _plan_pass15_dead_kernel_pruning(
            core, device.ordinal, parent_graph, body_ptr, pre_p_kernels, ok_ret
        )
        for g_ptr in (parent_graph, body_ptr):
            for n in _get_graph_nodes(core, g_ptr) or ():
                ki, _ = _inspect_kernel_node(core, n)
                if ki is None:
                    continue
                rw = _RW_REGISTRY.get(ki.func)
                if rw is None:
                    is_helper, _ = _is_builtin_1block_helper(ki)
                    if not is_helper:
                        pre_unreg_funcs.add(ki.func)
                else:
                    wr_set = set(rw[1])
                    for idx in rw[0]:
                        if idx in wr_set:
                            continue
                        sp = _array_span_proven(device.ordinal, ki.kernel_params, idx)
                        if sp is not None and sp[1] > 0:
                            pre_read_spans.append(sp)

    nsolving_ptr = 0
    for ki in body_kernels.values():
        if ki.meta is not None and ki.meta.role == "solve_done":
            nd = _read_array_desc(ki.kernel_params, int(ki.meta.info["nsolving_idx"]))
            if nd is not None and nd.data:
                nsolving_ptr = int(nd.data)
                break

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

    body_rw_spans_snap: list[tuple[int, int]] | None = None
    if parent_graph:
        body_rw_spans_snap = []
        for bki in body_kernels.values():
            rw = _RW_REGISTRY.get(bki.func)
            if rw is None:
                body_rw_spans_snap.append((0, -1))
                break
            for idx in rw[0]:
                desc = _read_array_desc(bki.kernel_params, idx)
                if desc is not None and not desc.data:
                    continue
                sp = _array_span_proven(device.ordinal, bki.kernel_params, idx)
                if sp is None:
                    body_rw_spans_snap.append((0, -1))
                    break
                if sp[1] > 0:
                    body_rw_spans_snap.append(sp)

    sidebands_by_a_sig: dict[tuple, array_t] = {}
    p14_res = _plan_pass14_persistent_wave32_solver(
        core, device, runtime, owner_graph, body_ptr, body_nodes, body_edges, body_kernels, ok_ret,
        init_fuse=init_fuse,
        parent_graph=parent_graph,
        cond_node=cond_node,
    )
    if parent_graph:
        if p14_res != 2:
            summary["pass11_muljac_efc"] = _plan_pass11_muljac_efc(
                core, device.ordinal, parent_graph, body_kernels, ok_ret, body_rw_spans=body_rw_spans_snap
            )
        summary["pass11c_solve_init"] = _plan_pass11c_solve_init_fusion(
            core, device.ordinal, parent_graph, cond_node, nsolving_ptr, ok_ret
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
        _LAST_PARENT_GRAPH[device.ordinal] = (parent_graph, core, device, runtime)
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
            summary["pass22_shared_tree"] = _plan_pass22_shared_tree_collapse(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass12_cacc"] = _plan_pass12_cacc_fusion(core, device.ordinal, parent_graph, ok_ret)
            summary["pass16_row_lds_atomic"] = _plan_pass16_row_lds_atomic_fusion(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass21_tendon_trn"] = _plan_pass21_all_tendon_transmission(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass17_csrcopy_spmv"] = _plan_pass17_csr_copy_spmv_fusion(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass18_cjac_cupdate"] = _plan_pass18_contact_jac_update_fusion(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass19_dense_noncontact_efc"] = _plan_pass19_dense_noncontact_efc_fusion(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass20_kinematics2"] = _plan_pass20_kinematics2_fusion(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass24_compos_camlight"] = _plan_pass24_compos_camlight_fusion(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass25_subwave16_chol"] = _plan_pass25_subwave16_cholesky(
                core, device, runtime, parent_graph, ok_ret
            )
            summary["pass23_deriv_smooth_vel"] = _plan_pass23_deriv_smooth_vel_fusion(
                core, device, runtime, parent_graph, ok_ret
            )
    if parent_graph and not pre_unreg_funcs:
        synth_funcs, existing_reads = _PLANNER_SYNTH_SAFE_STATE.setdefault(device.ordinal, (set(), []))
        existing_reads.extend(pre_read_spans)
        for g_ptr in (parent_graph, body_ptr):
            for n in _get_graph_nodes(core, g_ptr) or ():
                ki, _ = _inspect_kernel_node(core, n)
                if ki is not None and _RW_REGISTRY.get(ki.func) is None:
                    synth_funcs.add(ki.func)
    return summary
