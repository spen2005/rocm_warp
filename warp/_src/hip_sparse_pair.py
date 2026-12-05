# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Ordered paired groups in the strict FP32 sparse Gram scatter."""

import ast
import builtins
import copy
import ctypes

import warp as wp
from warp._src.codegen import _match_hip_gather_loop
from warp._src.types import array, array_t, is_array, is_struct, matches_array_class

_PATTERN = (
    ast.parse("""def pattern():
    world, slot, lane = api.tid()
    lanes = 32
    if done[world]:
        return
    count = nblock[world]
    for group in range(slot, count, slots):
        head = heads[world, group]
        members = sizes[world, group]
        base = addrs[world, head]
        support = widths[world, head]
        ntri = support * (support + 1) // 2
        cone = False
        for entry in range(lane, ntri, lanes):
            col = int((api.sqrt(float(8 * entry + 1)) - 1.0) * 0.5)
            row = entry - col * (col + 1) // 2
            dr = indices[world, 0, base + row]
            dc = indices[world, 0, base + col]
            val = float(0.0)
            if not cone:
                for member in range(members):
                    r = head + member
                    if states[world,r] == active_value:
                        off = addrs[world,r]
                        jr = data[world,0,off+row]
                        jc = data[world,0,off+col]
                        val += jr * weights[world,r] * jc
            if val != 0.0:
                api.atomic_add(output[world,api.min(dr,dc)],api.max(dr,dc),val)
""")
    .body[0]
    .body
)


class Fold(ast.NodeTransformer):
    def visit_If(self, node):
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            return [self.visit(v) for v in (node.body if node.test.value else node.orelse)]
        return self.generic_visit(node)


_MARKER = "/* wp_pair_sparse_candidate */"


def begin_pair(adj, node, iterator):
    options = adj.builder_options
    if (
        not adj.builder
        or not adj.builder._is_kernel(adj)
        or adj.builder.lto_enable_backward(adj)
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.uses_grad_call
        or options.get("mode", "release") != "release"
        or options.get("fast_math")
        or not options.get("fuse_fp", True)
        or options.get("optimization_level", 3) not in (3, None)
        or options.get("verify_fp")
        or options.get("lineinfo")
        or options.get("verify_autograd_array_access")
        or adj.deterministic.enabled
        or iterator.type is not wp._src.types.range_t
    ):
        return None
    # Fold only literal booleans already resolved by the ordinary Warp static pass.
    # Match the entire kernel, so no unrecognized write can modify the cached inputs.
    fn = adj.tree.body[0]
    if len(fn.body) != 5 or node is not fn.body[-1]:
        return None
    def _clone_ast(n):
        if isinstance(n, ast.AST):
            return type(n)(**{f: _clone_ast(getattr(n, f)) for f in n._fields if hasattr(n, f)})
        if isinstance(n, list):
            return [_clone_ast(x) for x in n]
        return n
    body = Fold().visit(ast.Module(body=_clone_ast(fn.body), type_ignores=[])).body
    names = {}
    if not _match_hip_gather_loop(_PATTERN, body, names):
        return None
    names.pop("active_value")  # The emitted typed SSA predicate is captured separately.
    if len(set(names.values())) != len(names):
        return None
    for role, obj in (("api", wp), ("int", int), ("float", float)):
        if adj.resolve_path([names[role]]) is not obj:
            return None
    if adj.resolve_path(["range"]) is not builtins.range:
        return None
    args = {arg.label: arg.type for arg in adj.args}
    for role, dtype, ndim in (
        ("done", wp.bool, 1),
        ("nblock", wp.int32, 1),
        ("heads", wp.int32, 2),
        ("sizes", wp.int32, 2),
        ("addrs", wp.int32, 2),
        ("widths", wp.int32, 2),
        ("indices", wp.int32, 3),
        ("states", wp.int32, 2),
        ("data", wp.float32, 3),
        ("weights", wp.float32, 2),
        ("output", wp.float32, 3),
    ):
        typ = args.get(names[role])
        if not matches_array_class(typ, array) or typ.dtype != dtype or typ.ndim != ndim:
            return None
    if args.get(names["slots"]) != wp.int32:
        return None
    return {"names": names, "iter": iterator.emit()}


def mark_pair(adj, node):
    site = adj.hip_sparse_pair
    if not isinstance(node.target, ast.Name) or node.target.id != site["names"]["entry"]:
        return
    roles = (
        "output",
        "done",
        "nblock",
        "heads",
        "sizes",
        "addrs",
        "widths",
        "indices",
        "states",
        "data",
        "weights",
        "world",
        "lane",
        "group",
        "count",
        "slots",
        "head",
        "members",
        "base",
        "support",
    )
    site["vars"] = {role: adj.symbols[site["names"][role]].emit() for role in roles}
    site["label"] = adj.loop_blocks[-1].label
    adj.add_forward(_MARKER, skip_replay=True)


def finish_pair(adj):
    site = adj.hip_sparse_pair
    body = adj.blocks[0].body_forward
    hit = [i for i, line in enumerate(body) if line.strip() == _MARKER]
    if not hit:
        return
    (index,) = hit
    # Interposing compiler facilities (e.g. a deterministic scatter) must retain their original operation.
    atomics = [line for line in body if "atomic_" in line and not line.strip().startswith("//")]
    if (
        "predicate" not in site
        or len(atomics) != 1
        or "wp::hip_atomic_add_row(" not in atomics[0]
        or adj.called_user_functions
        or adj.uses_grad_call
    ):
        del body[index]
        return
    v = site["vars"]
    gate = "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(WP_HIP_FUSE_ELEMENTWISE_OPS) && defined(NDEBUG) && defined(__OPTIMIZE__) && !defined(WP_VERIFY_FP) && !defined(__FAST_MATH__)"
    ordered_roles = (
        "output",
        "done",
        "nblock",
        "heads",
        "sizes",
        "addrs",
        "widths",
        "indices",
        "states",
        "data",
        "weights",
    )
    indices = {arg.label: i for i, arg in enumerate(adj.args)}
    site["indices"] = tuple(indices[site["names"][role]] for role in ordered_roles)
    args = [
        v[k]
        for k in (
            "world",
            "lane",
            "group",
            "count",
            "slots",
            "head",
            "members",
            "base",
            "support",
            "heads",
            "sizes",
            "addrs",
            "widths",
            "indices",
            "states",
            "data",
            "weights",
            "output",
        )
    ]
    args += [site["predicate"], "_idx", "dim"]
    site["fast"] = "\n".join(
        [
            gate,
            "if (wp::hip_sparse_pair(" + ", ".join(args) + ")) {",
            f"    (void)wp::iter_next({site['iter']});",
            f"    goto start_{site['label']};",
            "}",
            "#endif",
        ]
    )
    site["fast_fused"] = "\n".join(
        [
            gate,
            "if (const int _wp_run = wp_hip_sparse_run15(" + ", ".join(args + ["&_wp_h_nz"]) + ")) {",
            f"    for (int _wp_adv = 1; _wp_adv < _wp_run; ++_wp_adv) (void)wp::iter_next({site['iter']});",
            f"    goto start_{site['label']};",
            "}",
            "#endif",
        ]
    )
    out_label = site["names"]["output"]
    h_sites = [s for s in getattr(adj, "hip_chol_h_inc_sites", ()) if s[0] == out_label]
    if len(h_sites) == 1:
        site["atomic_site"] = h_sites[0]


_SEED_SPARSE_PATTERN = (
    ast.parse("""def pattern():
    world, i, lane = api.tid()
    if done[world]:
        return
    n = H.shape[1]
    sector = 8
    row_end = (i + 1) * n
    dof_i = i
    dof_next = i + 1
    padded_i = i >= nv
    padded_next = i + 1 >= nv
    first_sector = api.max((i * n + sector - 1) // sector, (i * n + i) // sector)
    last_sector = (row_end - 1) // sector
    for s in range(first_sector, last_sector + 1):
        e = s * sector + lane
        next_row = e >= row_end
        r = api.where(next_row, i + 1, i)
        c = e - r * n
        h = float(0.0)
        if c >= r:
            dof_r = api.where(next_row, dof_next, dof_i)
            padded_row = api.where(next_row, padded_next, padded_i)
            dof_c = c
            padded = c >= nv
            if padded_row:
                h = api.where(r == c, 1.0, 0.0)
            elif not padded:
                elemid = M_elemid[dof_c, dof_r]
                if elemid >= 0:
                    h = M[world, elemid]
                if r == c and nf[world] > 0:
                    efcid = fric_id[world, dof_r]
                    if efcid >= 0:
                        if state[world, efcid] == active_value:
                            h += D[world, efcid]
        H[world, r, c] = h
""")
    .body[0]
    .body
)


class _FoldStaticSeed(ast.NodeTransformer):
    def __init__(self, adj):
        self.adj = adj

    def _eval_wp_static(self, node):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "static"
            and len(node.args) == 1
            and not node.keywords
        ):
            try:
                val = self.adj.eval_static(node.args[0])
                if isinstance(val, (bool, int, float)):
                    return val
            except Exception:
                return None
        return None

    def visit_Call(self, node):
        val = self._eval_wp_static(node)
        if val is not None:
            return ast.Constant(value=val)
        return self.generic_visit(node)

    def visit_If(self, node):
        val = self._eval_wp_static(node.test)
        if isinstance(val, bool):
            return [self.visit(v) for v in (node.body if val else node.orelse)]
        if isinstance(node.test, ast.Constant) and type(node.test.value) is bool:
            return [self.visit(v) for v in (node.body if node.test.value else node.orelse)]
        return self.generic_visit(node)


def _arg_byte_sizes(adj) -> list[int] | None:
    sizes: list[int] = []
    for arg in adj.args:
        if is_struct(arg.type):
            return None
        if is_array(arg.type):
            if not matches_array_class(arg.type, array) or is_struct(arg.type.dtype):
                return None
            sizes.append(ctypes.sizeof(array_t))
        elif hasattr(arg.type, "_type_"):
            sizes.append(ctypes.sizeof(arg.type._type_))
        else:
            return None
    return sizes


def match_seed_sparse_h(adj, options):
    """Structurally match the 3D (W, nrows, 8) sparse Hessian seed kernel."""
    if (
        adj.kernel_dim != 3
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.uses_grad_call
        or adj.called_user_functions
        or options.get("mode", "release") != "release"
        or options.get("fast_math")
        or not options.get("fuse_fp", True)
        or options.get("optimization_level", 3) not in (3, None)
        or options.get("verify_fp")
        or options.get("lineinfo")
        or options.get("verify_autograd_array_access")
        or adj.deterministic.enabled
    ):
        return None
    fn = adj.tree.body[0]
    raw_body = list(fn.body)
    if (
        raw_body
        and isinstance(raw_body[0], ast.Expr)
        and isinstance(raw_body[0].value, ast.Constant)
        and isinstance(raw_body[0].value.value, str)
    ):
        raw_body = raw_body[1:]
    def _clone_ast(n):
        if isinstance(n, ast.AST):
            return type(n)(**{f: _clone_ast(getattr(n, f)) for f in n._fields if hasattr(n, f)})
        if isinstance(n, list):
            return [_clone_ast(x) for x in n]
        return n
    body = _FoldStaticSeed(adj).visit(ast.Module(body=_clone_ast(raw_body), type_ignores=[])).body
    names = {}
    if not _match_hip_gather_loop(_SEED_SPARSE_PATTERN, body, names):
        return None
    active_node = names.pop("active_value", None)
    if active_node is None:
        return None
    if isinstance(active_node, ast.Constant) and isinstance(active_node.value, int) and not isinstance(active_node.value, bool):
        active_val = int(active_node.value)
    else:
        parts: list[str] = []
        cur = active_node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            parts.reverse()
            try:
                resolved = adj.resolve_path(parts)
                if resolved is None:
                    resolved = adj.resolve_path([parts[0]])
                    for attr in parts[1:]:
                        if resolved is None:
                            break
                        resolved = getattr(resolved, attr, None)
            except Exception:
                return None
        else:
            return None
        if not isinstance(resolved, int) or isinstance(resolved, bool):
            return None
        active_val = int(resolved)
    if len(set(names.values())) != len(names):
        return None
    for role, obj in (("api", wp), ("float", float)):
        if adj.resolve_path([names[role]]) is not obj:
            return None
    if adj.resolve_path(["range"]) is not builtins.range:
        return None
    args = {arg.label: arg.type for arg in adj.args}
    for role, dtype, ndim in (
        ("M_elemid", wp.int32, 2),
        ("nf", wp.int32, 1),
        ("M", wp.float32, 2),
        ("D", wp.float32, 2),
        ("state", wp.int32, 2),
        ("fric_id", wp.int32, 2),
        ("done", wp.bool, 1),
        ("H", wp.float32, 3),
    ):
        typ = args.get(names[role])
        if not matches_array_class(typ, array) or typ.dtype != dtype or typ.ndim != ndim:
            return None
    if args.get(names["nv"]) != wp.int32:
        return None
    idx = {arg.label: i for i, arg in enumerate(adj.args)}
    return {
        "role": "h_seed",
        "num_args": len(adj.args),
        "kernel_dim": 3,
        "nv_idx": idx[names["nv"]],
        "m_elemid_idx": idx[names["M_elemid"]],
        "nf_idx": idx[names["nf"]],
        "m_idx": idx[names["M"]],
        "d_idx": idx[names["D"]],
        "state_idx": idx[names["state"]],
        "fric_id_idx": idx[names["fric_id"]],
        "done_idx": idx[names["done"]],
        "h_idx": idx[names["H"]],
        "active_value": int(active_val),
    }


SPARSE_RUN15_HELPER = """#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_COALESCE_LOCAL_FP32) && defined(WP_HIP_FUSE_ELEMENTWISE_OPS) && defined(NDEBUG) && defined(__OPTIMIZE__) && !defined(WP_VERIFY_FP) && !defined(__FAST_MATH__)
static __device__ int wp_hip_sparse_run15(
    int world,
    int lane,
    int group,
    int count,
    int slots,
    int head,
    int members,
    int base_address,
    int support,
    const wp::array_t<int>& heads,
    const wp::array_t<int>& sizes,
    const wp::array_t<int>& addresses,
    const wp::array_t<int>& widths,
    const wp::array_t<int>& indices,
    const wp::array_t<int>& states,
    const wp::array_t<float>& values,
    const wp::array_t<float>& weights,
    wp::array_t<float>& hessian,
    int quadratic,
    size_t linear,
    const wp::launch_bounds_t<3>& dim,
    unsigned int* h_nz_out
)
{
    if (world < 0 || world >= dim.shape[0] || world >= heads.shape[0] || world >= sizes.shape[0]
        || world >= addresses.shape[0] || world >= widths.shape[0] || world >= indices.shape[0]
        || world >= states.shape[0] || world >= values.shape[0] || world >= weights.shape[0]
        || group < 0 || group >= count || group >= heads.shape[1] || group >= sizes.shape[1]
        || head < 0 || head > states.shape[1] - 4 || head > weights.shape[1] - 4 || head > addresses.shape[1] - 4
        || base_address < 0 || base_address > indices.shape[2] - 15)
        return 0;
    if (!(members == 4 && support == 15 && slots == 1 && dim.coord_mult == 1 && dim.shape[1] == 1
          && dim.shape[2] == 32 && (blockDim.x % 32) == 0 && __builtin_amdgcn_wavefrontsize() == 32
          && size_t(world) == linear / 32 && lane == static_cast<int>(threadIdx.x % 32)
          && __activemask() == 0xffffffffu
          && heads.strides[1] == 4 && sizes.strides[1] == 4 && addresses.strides[1] == 4
          && widths.strides[1] == 4 && states.strides[1] == 4 && weights.strides[1] == 4
          && indices.strides[2] == 4 && values.strides[2] == 4
          && hessian.shape[0] == dim.shape[0] && hessian.shape[1] > 0 && hessian.shape[2] > 0 && hessian.strides[2] == 4
          && hessian.strides[1] >= 4ll * hessian.shape[2]
          && hessian.strides[0] >= 1ll * hessian.shape[1] * hessian.strides[1]))
        return 0;

    const int wu = __builtin_amdgcn_readfirstlane(world);
    const int* const idx_row = wp::hip_row_ptr(indices, wu);
    const float* const val_row = wp::hip_row_ptr(values, wu);
    const int val_n2 = values.shape[2];

    int first = 0;
    if (lane < 15) {
        first = idx_row[__builtin_amdgcn_readfirstlane(base_address) + lane];
    }
    const int pred = __shfl_up(first, 1, 32);
    if (!__all(lane >= 15 || (first >= 0 && first < hessian.shape[1] && first < hessian.shape[2] && (lane == 0 || pred > first))))
        return 0;

    auto load_group = [&](int g_head, wp::float32* jac, wp::float32* jsc, unsigned int& amask) -> bool {
        const int gh = __builtin_amdgcn_readfirstlane(g_head);
        int st4[4], adr4[4];
        float wt4[4];
        __builtin_memcpy(st4, wp::hip_row_ptr(states, wu) + gh, sizeof(st4));
        unsigned int msk = 0u;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (__builtin_amdgcn_readfirstlane(st4[m]) == quadratic)
                msk |= (1u << m);
        }
        amask = msk;
        if (msk == 0u)
            return true;
        __builtin_memcpy(wt4, wp::hip_row_ptr(weights, wu) + gh, sizeof(wt4));
        __builtin_memcpy(adr4, wp::hip_row_ptr(addresses, wu) + gh, sizeof(adr4));
        bool bounded = true;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            jac[m] = 0.0f;
            jsc[m] = 0.0f;
            if ((msk & (1u << m)) != 0u) {
                const int base = __builtin_amdgcn_readfirstlane(adr4[m]);
                if (base < 0 || base > val_n2 - 15)
                    return false;
                const float sc = wt4[m];
                bounded &= (__float_as_uint(sc) & 0x7fffffffu) <= 0x4f800000u;
                if (lane < 15) {
                    const float jv = val_row[base + lane];
                    jac[m] = jv;
                    jsc[m] = wp::mul(jv, sc);
                }
                bounded &= (__float_as_uint(jac[m]) & 0x7fffffffu) <= 0x4f800000u;
            }
        }
        return __all(bounded);
    };

    float jac[4], jsc[4];
    unsigned int amask = 0u;
    if (!load_group(head, jac, jsc, amask))
        return 0;

    static constexpr unsigned char kTriC[120] = {
        0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4,
        5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 7, 7,
        7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 8,
        9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11,
        11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
        12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
        14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
    };

    float* const h_plane = wp::hip_row_ptr(hessian, wu);
    const int h_s1 = hessian.strides[1] >> 2;
    float cur[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    bool loaded_cur = false;
    unsigned int dirty_mask = 0u;

    int consumed = 0;
    while (true) {
        if (amask != 0u) {
            if (!loaded_cur) {
                loaded_cur = true;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    const int idx = bi * 32 + lane;
                    const int e = wp::min(idx, 119);
                    const int c = static_cast<int>(kTriC[e]);
                    const int r = e - ((c * (c + 1)) >> 1);
                    const int dr = __shfl(first, r), dc = __shfl(first, c);
                    cur[bi] = (idx < 120) ? h_plane[dc * h_s1 + dr] : 0.0f;
                }
            }
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int idx = bi * 32 + lane;
                const int e = wp::min(idx, 119);
                const int c = static_cast<int>(kTriC[e]);
                const int r = e - ((c * (c + 1)) >> 1);
                float v = 0.0f;
                if (amask & 1u) v = wp::add(v, wp::mul(__shfl(jsc[0], r), __shfl(jac[0], c)));
                if (amask & 2u) v = wp::add(v, wp::mul(__shfl(jsc[1], r), __shfl(jac[1], c)));
                if (amask & 4u) v = wp::add(v, wp::mul(__shfl(jsc[2], r), __shfl(jac[2], c)));
                if (amask & 8u) v = wp::add(v, wp::mul(__shfl(jsc[3], r), __shfl(jac[3], c)));
                if (idx < 120 && v != 0.0f) {
                    cur[bi] = wp::add(cur[bi], v);
                    dirty_mask |= (1u << bi);
                }
            }
        }
        ++consumed;
        const int g_next = __builtin_amdgcn_readfirstlane(group + consumed);
        if (g_next >= count || g_next >= heads.shape[1] || g_next >= sizes.shape[1])
            break;
        if (wp::hip_row_ptr(sizes, wu)[g_next] != 4)
            break;
        const int h_next = wp::hip_row_ptr(heads, wu)[g_next];
        if (h_next < 0 || h_next >= widths.shape[1] || h_next > states.shape[1] - 4
            || h_next > weights.shape[1] - 4 || h_next > addresses.shape[1] - 4)
            break;
        if (wp::hip_row_ptr(widths, wu)[h_next] != 15)
            break;
        const int adr_next = wp::hip_row_ptr(addresses, wu)[h_next];
        if (adr_next < 0 || adr_next > indices.shape[2] - 15)
            break;
        int second = 0;
        if (lane < 15) {
            second = idx_row[adr_next + lane];
        }
        if (!__all(lane >= 15 || second == first))
            break;
        if (!load_group(h_next, jac, jsc, amask))
            break;
    }

    if (loaded_cur) {
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int idx = bi * 32 + lane;
            const int e = wp::min(idx, 119);
            const int c = static_cast<int>(kTriC[e]);
            const int r = e - ((c * (c + 1)) >> 1);
            const int dr = __shfl(first, r), dc = __shfl(first, c);
            if ((dirty_mask & (1u << bi)) != 0u) {
                h_plane[dc * h_s1 + dr] = cur[bi];
                if (h_nz_out != nullptr && hessian.shape[1] <= 96) {
                    const int tr = dc >> 4;
                    const int tc = dr >> 4;
                    if (tr < tc)
                        *h_nz_out |= (1u << wp::hip_sparse_off_idx(tr, tc));
                }
            }
        }
    }
    return consumed;
}
#endif
"""


def project_seed_fused_gram(adj, options, forward_body: str, forward_args: str, forward_tile_reset_str: str):
    """Emit a fused seed+Gram sibling kernel with 15-bit h_nz_mask tracking for chol0."""
    pair = adj.hip_sparse_pair
    if (
        not pair
        or "fast_fused" not in pair
        or "atomic_site" not in pair
        or "predicate_val" not in pair
        or forward_body.count(_MARKER) != 1
    ):
        return None
    arg_sizes = _arg_byte_sizes(adj)
    if arg_sizes is None:
        return None
    _label, orig_call, row_emit, col_emit = pair["atomic_site"]
    if forward_body.count(orig_call) != 1:
        return None

    v = pair["vars"]
    pred_val = int(pair["predicate_val"])
    seed_prefix = (
        "unsigned int _wp_h_nz = 0u;\n"
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_COALESCE_LOCAL_FP32)\n"
        "    {\n"
        "        const wp::launch_coord_t _wp_seed_coord = wp::launch_coord(_idx, dim);\n"
        "        wp::hip_seed_sparse_h_wave(\n"
        "            static_cast<int>(_wp_seed_coord.i), static_cast<int>(_wp_seed_coord.k), wp_seed_nv,\n"
        f"            wp_seed_m_elemid, wp_seed_nf, wp_seed_m, {v['weights']}, {v['states']},\n"
        f"            wp_seed_fric_id, {v['done']}, {v['output']}, {pred_val}, _wp_h_nz);\n"
        "    }\n"
        "#endif\n"
    )
    new_reset = forward_tile_reset_str
    mark_repl = (
        "#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_COALESCE_LOCAL_FP32)\n"
        f"        wp::hip_sparse_mark_nz(_wp_h_nz, {row_emit}, {col_emit}, {v['output']}.shape[1]);\n"
        "#endif\n"
        f"        {orig_call}"
    )
    publish_epilogue = (
        "\n#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1201__) && defined(WP_HIP_COALESCE_LOCAL_FP32)\n"
        "    {\n"
        "        const wp::launch_coord_t _wp_pub_coord = wp::launch_coord(_idx, dim);\n"
        "        wp::hip_seed_sparse_h_publish_nz(\n"
        f"            wp_chol_sb, static_cast<int>(_wp_pub_coord.i), static_cast<int>(_wp_pub_coord.k),\n"
        f"            {v['output']}.shape[1], _wp_h_nz);\n"
        "    }\n"
        "#endif\n"
    )
    new_body = (
        seed_prefix
        + forward_body.replace(_MARKER, pair["fast_fused"], 1).replace(orig_call, mark_repl, 1)
        + publish_epilogue
    )

    new_args = (
        forward_args
        + ",\n    wp::int32 wp_seed_nv"
        + ",\n    wp::array_t<wp::int32> wp_seed_m_elemid"
        + ",\n    wp::array_t<wp::int32> wp_seed_nf"
        + ",\n    wp::array_t<wp::float32> wp_seed_m"
        + ",\n    wp::array_t<wp::int32> wp_seed_fric_id"
        + ",\n    wp::array_t<wp::uint32> wp_chol_sb"
    )
    idx = {arg.label: i for i, arg in enumerate(adj.args)}
    names = pair["names"]
    read_roles = ("done", "nblock", "heads", "sizes", "addrs", "widths", "indices", "states", "data", "weights")
    meta = {
        "role": "h_gram",
        "num_args": len(adj.args),
        "arg_sizes": arg_sizes,
        "kernel_dim": adj.kernel_dim,
        "slots_idx": idx[names["slots"]],
        "d_idx": idx[names["weights"]],
        "state_idx": idx[names["states"]],
        "done_idx": idx[names["done"]],
        "h_idx": idx[names["output"]],
        "read_array_indices": [idx[names[r]] for r in read_roles],
        "active_value": int(pair["predicate_val"]),
    }
    return new_args, new_reset, new_body, meta
