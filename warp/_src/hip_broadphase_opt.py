"""General 2D pair-filter per-batch LDS geometry-cache sibling for gfx1201 (HIP)."""

import os
import re

import warp.config
from warp._src.types import array, float32, int32, mat33, matches_array_class, quat, vec2i, vec3

_ADDR_RE = re.compile(r"(var_\w+) = wp::address\((var_\w+), ([^)]+)\);")
_LOAD_RE = re.compile(r"(var_\w+) = wp::load\((var_\w+), (var_\w+), (var_\w+)\);")
_COPY_RE = re.compile(r"(var_\w+) = wp::copy\((var_\w+)\);")
_EXTRACT_RE = re.compile(r"(var_\w+) = wp::extract\((var_\w+), (var_\w+)\);")
_CMP_RE = re.compile(r"(var_\w+) = \((var_\w+) (==|!=|>=|<=|<|>) (var_\w+)\);")
_CALL_RE = re.compile(r"(?:(var_\w+) = )?(\w+)\(([^)]*)\);")
_TID2D_RE = re.compile(r"builtin_tid2d\((var_\w+), (var_\w+)\);")

# Maximum number of per-batch entities cached in dynamic LDS:
# 16B (pos+rbound) + 4B (margin+gap) + 1B (sleep flags) = 21B/entity -> <= 21.5 KB LDS.
_MAX_LDS_ENTITIES = 1024


def _clean_lines(body):
    return [
        line.strip()
        for line in body
        if line.strip() and not line.lstrip().startswith(("//", "#line"))
    ]


def _const_map(adj):
    return {v.emit(): v.constant for v in adj.variables if v.constant is not None}


def _is_array_of(t, ndim, dtype):
    return matches_array_class(t, array) and t.ndim == ndim and t.dtype is dtype


def _match_load_1d(lines, pos, arr_var, idx_var, consts):
    """Match address(arr, idx) + load + optional copy; return (next_pos, val_var) or None."""
    if pos + 1 >= len(lines):
        return None
    m_a = _ADDR_RE.fullmatch(lines[pos])
    if not m_a or m_a[2] != arr_var or m_a[3].strip() != idx_var:
        return None
    m_l = _LOAD_RE.fullmatch(lines[pos + 1])
    if not m_l or m_l[2] != m_a[1] or m_l[3] != arr_var or consts.get(m_l[4]) != 1:
        return None
    val_var = m_l[1]
    nxt = pos + 2
    if nxt < len(lines):
        m_c = _COPY_RE.fullmatch(lines[nxt])
        if m_c and m_c[2] == val_var:
            val_var = m_c[1]
            nxt += 1
    return nxt, val_var


def _analyze_sleep_fn(adj):
    """Structurally verify a 2-entity sleep/active skip predicate.

    Expected semantics:
        b1 = map1d[g1]; b2 = map1d[g2]
        s1 = state2d[w, b1]; s2 = state2d[w, b2]
        if s1 != AWAKE and s2 != AWAKE: return True
        [optional incremental]:
        p1 = prev2d[w, b1]; p2 = prev2d[w, b2]
        if p1 == AWAKE or p2 == AWAKE: return True
        return False
    """
    if adj.uses_grad_call or adj.has_source_loop or adj.called_user_functions:
        return None
    if len(adj.return_var or ()) != 1 or adj.return_var[0].ctype() != "bool":
        return None
    if len(adj.args) != 6:
        return None
    a_map, a_state, a_prev, a_w, a_g1, a_g2 = adj.args
    if not (
        _is_array_of(a_map.type, 1, int32)
        and _is_array_of(a_state.type, 2, int32)
        and _is_array_of(a_prev.type, 2, int32)
        and a_w.type is int32
        and a_g1.type is int32
        and a_g2.type is int32
    ):
        return None

    lines = _clean_lines(adj.blocks[0].body_forward)
    consts = _const_map(adj)
    if any(
        tok in line
        for line in lines
        for tok in ("wp::array_store", "wp::atomic_", "goto ")
    ):
        return None

    # Check that body loads map[g1], map[g2], state[w, b1], state[w, b2]
    m_map = [
        m
        for line in lines
        if (m := _ADDR_RE.fullmatch(line)) and m[2] == a_map.emit()
    ]
    if len(m_map) != 2 or {m[3].strip() for m in m_map} != {a_g1.emit(), a_g2.emit()}:
        return None

    m_state = [
        m
        for line in lines
        if (m := _ADDR_RE.fullmatch(line)) and m[2] == a_state.emit()
    ]
    if len(m_state) != 2:
        return None
    if not all(m[3].split(",")[0].strip() == a_w.emit() for m in m_state):
        return None

    # Find the != comparisons against the awake constant
    neq_vals = [
        consts.get(m[4])
        for line in lines
        if (m := _CMP_RE.fullmatch(line)) and m[3] == "!="
    ]
    if len(neq_vals) != 2 or neq_vals[0] is None or neq_vals[0] != neq_vals[1]:
        return None
    awake_val = int(neq_vals[0])

    # Check whether prev2d is accessed (incremental mode)
    m_prev = [
        m
        for line in lines
        if (m := _ADDR_RE.fullmatch(line)) and m[2] == a_prev.emit()
    ]
    if not m_prev:
        # Basic mode: must have no == comparisons and exact 1 conditional return true + final return false
        if any((m := _CMP_RE.fullmatch(line)) and m[3] == "==" for line in lines):
            return None
        if not any("&&" in line for line in lines) or any("||" in line for line in lines):
            return None
        return {"mode": "basic", "awake_val": awake_val}

    if len(m_prev) != 2 or not all(m[3].split(",")[0].strip() == a_w.emit() for m in m_prev):
        return None
    eq_vals = [
        consts.get(m[4])
        for line in lines
        if (m := _CMP_RE.fullmatch(line)) and m[3] == "=="
    ]
    if len(eq_vals) != 2 or eq_vals[0] != awake_val or eq_vals[1] != awake_val:
        return None
    if not (any("&&" in line for line in lines) and any("||" in line for line in lines)):
        return None
    return {"mode": "incremental", "awake_val": awake_val}


def _analyze_filter_fn(adj):
    """Structurally verify a 12-arg pair broadphase filter function and extract its callees."""
    if adj.uses_grad_call or adj.has_source_loop:
        return None
    if len(adj.return_var or ()) != 1 or adj.return_var[0].ctype() != "bool":
        return None
    if len(adj.args) != 12:
        return None
    (
        a_aabb,
        a_rbound,
        a_margin,
        a_gap,
        a_pmargin,
        a_pgap,
        a_xpos,
        a_xquat,
        a_g1,
        a_g2,
        a_pid,
        a_w,
    ) = adj.args
    if not (
        _is_array_of(a_aabb.type, 3, vec3)
        and _is_array_of(a_rbound.type, 2, float32)
        and _is_array_of(a_margin.type, 2, float32)
        and _is_array_of(a_gap.type, 2, float32)
        and _is_array_of(a_pmargin.type, 2, float32)
        and _is_array_of(a_pgap.type, 2, float32)
        and _is_array_of(a_xpos.type, 2, vec3)
        and _is_array_of(a_xquat.type, 2, quat)
        and a_g1.type is int32
        and a_g2.type is int32
        and a_pid.type is int32
        and a_w.type is int32
    ):
        return None

    lines = _clean_lines(adj.blocks[0].body_forward)
    if any(
        tok in line
        for line in lines
        for tok in ("wp::array_store", "wp::atomic_", "goto ")
    ):
        return None

    # Classify callees strictly by argument & return C++ types (no name matching!)
    _F32 = "wp::float32"
    _V3 = "wp::vec_t<3, wp::float32>"
    _Q4 = "wp::quat_t<wp::float32>"
    _M33 = "wp::mat_t<3, 3, wp::float32>"
    quat_fn = None
    plane_fn = None
    sphere_fn = None
    box_fns_by_name = {}
    for f in adj.called_user_functions:
        if f.native_snippet is not None or f.adj is None:
            return None
        f_adj = f.adj
        if len(f_adj.return_var or ()) != 1:
            return None
        ret_c = f_adj.return_var[0].ctype()
        arg_cs = [a.ctype() for a in f_adj.args]
        if ret_c == _M33 and arg_cs == [_Q4]:
            quat_fn = f.native_func
        elif ret_c == "bool" and arg_cs == [_F32, _F32, _F32, _V3, _V3, _M33]:
            plane_fn = f.native_func
        elif ret_c == "bool" and arg_cs == [_F32, _F32, _F32, _F32, _V3, _V3]:
            sphere_fn = f.native_func
        elif ret_c == "bool" and arg_cs == [_V3, _V3, _V3, _V3, _F32, _F32, _V3, _V3, _M33, _M33]:
            box_fns_by_name[f.native_func] = f
        else:
            return None

    # Preserve exact call order of box filters (e.g. AABB before OBB)
    box_fns = []
    for line in lines:
        m = _CALL_RE.fullmatch(line)
        if m and m[2] in box_fns_by_name and m[2] not in box_fns:
            box_fns.append(m[2])

    # Must have at least sphere or box filter to benefit from per-world LDS caching
    if sphere_fn is None and not box_fns:
        return None
    if (plane_fn is not None or box_fns) and quat_fn is None:
        return None

    # Verify structural presence of pairid >= 0 margin selection and rbound == 0.0 plane checks
    consts = _const_map(adj)
    has_pid_ge0 = any(
        (m := _CMP_RE.fullmatch(line)) and m[2] == a_pid.emit() and m[3] == ">=" and consts.get(m[4]) == 0
        for line in lines
    )
    if not has_pid_ge0:
        return None
    zero_f_cmps = sum(
        1
        for line in lines
        if (m := _CMP_RE.fullmatch(line)) and m[3] == "==" and consts.get(m[4]) == 0.0
    )
    if zero_f_cmps != 2:
        return None

    return {
        "quat_fn": quat_fn,
        "plane_fn": plane_fn,
        "sphere_fn": sphere_fn,
        "box_fns": box_fns,
    }


def _match_pair_filter_kernel(adj):
    """Structurally match a 2D pair-filter kernel (worldid, elementid) -> filtered emit."""
    if (
        adj.kernel_dim != 2
        or adj.deterministic.enabled
        or adj.uses_grad_call
        or adj.has_source_loop
    ):
        return None

    lines = _clean_lines(adj.blocks[0].body_forward)
    if len(lines) < 12:
        return None

    consts = _const_map(adj)
    arg_by_emit = {a.emit(): (i, a) for i, a in enumerate(adj.args)}
    callee_by_name = {f.native_func: f for f in adj.called_user_functions}

    pos = 0
    m_tid = _TID2D_RE.fullmatch(lines[pos])
    if not m_tid:
        return None
    v_world, v_elem = m_tid[1], m_tid[2]
    pos += 1

    # Optional early-out guard: if (woke[0] == 0) return;
    woke_idx = None
    if pos + 4 < len(lines):
        m_wa = _ADDR_RE.fullmatch(lines[pos])
        if (
            m_wa
            and m_wa[2] in arg_by_emit
            and _is_array_of(arg_by_emit[m_wa[2]][1].type, 1, int32)
            and consts.get(m_wa[3].strip()) == 0
        ):
            m_wl = _LOAD_RE.fullmatch(lines[pos + 1])
            m_wc = _CMP_RE.fullmatch(lines[pos + 2]) if m_wl else None
            if (
                m_wl
                and m_wl[2] == m_wa[1]
                and m_wl[3] == m_wa[2]
                and consts.get(m_wl[4]) == 1
                and m_wc
                and m_wc[2] == m_wl[1]
                and m_wc[3] == "=="
                and consts.get(m_wc[4]) == 0
                and lines[pos + 3] == f"if ({m_wc[1]}) {{"
                and lines[pos + 4] == "return;"
                and lines[pos + 5] == "}"
            ):
                woke_idx = arg_by_emit[m_wa[2]][0]
                pos += 6

    # Primary pair load: geom = pair_arr[elem]; g1 = geom[0]; g2 = geom[1];
    m_pa = _ADDR_RE.fullmatch(lines[pos]) if pos < len(lines) else None
    if not m_pa or m_pa[2] not in arg_by_emit or m_pa[3].strip() != v_elem:
        return None
    pair_arr_idx, pair_arr_arg = arg_by_emit[m_pa[2]]
    if not _is_array_of(pair_arr_arg.type, 1, vec2i):
        return None
    res = _match_load_1d(lines, pos, pair_arr_arg.emit(), v_elem, consts)
    if res is None:
        return None
    pos, v_geom = res
    if pos + 1 >= len(lines):
        return None
    m_e0 = _EXTRACT_RE.fullmatch(lines[pos])
    m_e1 = _EXTRACT_RE.fullmatch(lines[pos + 1])
    if (
        not m_e0
        or not m_e1
        or m_e0[2] != v_geom
        or m_e1[2] != v_geom
        or consts.get(m_e0[3]) != 0
        or consts.get(m_e1[3]) != 1
    ):
        return None
    v_g1, v_g2 = m_e0[1], m_e1[1]
    pos += 2

    # Type lookups: t1 = type_arr[g1]; t2 = type_arr[g2];
    m_ta = _ADDR_RE.fullmatch(lines[pos]) if pos < len(lines) else None
    if not m_ta or m_ta[2] not in arg_by_emit:
        return None
    type_arr_idx, type_arr_arg = arg_by_emit[m_ta[2]]
    if not _is_array_of(type_arr_arg.type, 1, int32):
        return None
    r1 = _match_load_1d(lines, pos, type_arr_arg.emit(), v_g1, consts)
    if r1 is None:
        return None
    pos, v_t1 = r1
    r2 = _match_load_1d(lines, pos, type_arr_arg.emit(), v_g2, consts)
    if r2 is None:
        return None
    pos, v_t2 = r2

    # Optional sleep skip call: v_skip = sleep_fn(bodyid, awake, awake_prev, w, g1, g2); if (v_skip) { return; }
    sleep_info = None
    bodyid_idx = awake_idx = awake_prev_idx = None
    if pos + 3 < len(lines):
        m_sc = _CALL_RE.fullmatch(lines[pos])
        if m_sc and m_sc[1] and m_sc[2] in callee_by_name:
            sc_args = [a.strip() for a in m_sc[3].split(",") if a.strip()]
            if (
                len(sc_args) == 6
                and sc_args[3] == v_world
                and sc_args[4] == v_g1
                and sc_args[5] == v_g2
                and sc_args[0] in arg_by_emit
                and sc_args[1] in arg_by_emit
                and sc_args[2] in arg_by_emit
                and lines[pos + 1] == f"if ({m_sc[1]}) {{"
                and lines[pos + 2] == "return;"
                and lines[pos + 3] == "}"
            ):
                s_fn = callee_by_name[m_sc[2]]
                if s_fn.adj is not None:
                    s_info = _analyze_sleep_fn(s_fn.adj)
                    if s_info is not None:
                        sleep_info = s_info
                        bodyid_idx = arg_by_emit[sc_args[0]][0]
                        awake_idx = arg_by_emit[sc_args[1]][0]
                        awake_prev_idx = arg_by_emit[sc_args[2]][0]
                        pos += 4

    # Secondary pair metadata load: pairid = pairid_arr[elem];
    m_p2 = _ADDR_RE.fullmatch(lines[pos]) if pos < len(lines) else None
    if not m_p2 or m_p2[2] not in arg_by_emit or m_p2[3].strip() != v_elem:
        return None
    pairid_arr_idx, pairid_arr_arg = arg_by_emit[m_p2[2]]
    if not _is_array_of(pairid_arr_arg.type, 1, vec2i):
        return None
    r_p2 = _match_load_1d(lines, pos, pairid_arr_arg.emit(), v_elem, consts)
    if r_p2 is None:
        return None
    pos, v_pairid = r_p2

    # pid0 = pairid[0]
    if pos >= len(lines):
        return None
    m_pid0 = _EXTRACT_RE.fullmatch(lines[pos])
    if not m_pid0 or m_pid0[2] != v_pairid or consts.get(m_pid0[3]) != 0:
        return None
    v_pid0 = m_pid0[1]
    pos += 1

    # Broadphase filter call: v_hit = filter_fn(aabb, rbound, margin, gap, pmargin, pgap, xpos, xquat, g1, g2, pid0, w);
    if pos >= len(lines):
        return None
    m_fc = _CALL_RE.fullmatch(lines[pos])
    if not m_fc or not m_fc[1] or m_fc[2] not in callee_by_name:
        return None
    fc_args = [a.strip() for a in m_fc[3].split(",") if a.strip()]
    if (
        len(fc_args) != 12
        or fc_args[8] != v_g1
        or fc_args[9] != v_g2
        or fc_args[10] != v_pid0
        or fc_args[11] != v_world
        or not all(a in arg_by_emit for a in fc_args[:8])
    ):
        return None
    filter_fn = callee_by_name[m_fc[2]]
    if filter_fn.adj is None:
        return None
    filter_info = _analyze_filter_fn(filter_fn.adj)
    if filter_info is None:
        return None
    v_hit = m_fc[1]
    pos += 1

    # Combine with `or pairid[1] >= 0`:
    #   v_comb = v_hit;
    #   if (!v_comb) {
    #       v_pid1 = wp::extract(v_pairid, 1);
    #       v_ge = (v_pid1 >= 0);
    #       v_comb = v_comb || v_ge;
    #   }
    if pos + 5 >= len(lines):
        return None
    m_assign = re.fullmatch(r"(var_\w+) = (var_\w+);", lines[pos])
    if not m_assign or m_assign[2] != v_hit:
        return None
    v_comb = m_assign[1]
    if lines[pos + 1] != f"if (!{v_comb}) {{":
        return None
    m_pid1 = _EXTRACT_RE.fullmatch(lines[pos + 2])
    m_ge = _CMP_RE.fullmatch(lines[pos + 3])
    if (
        not m_pid1
        or m_pid1[2] != v_pairid
        or consts.get(m_pid1[3]) != 1
        or not m_ge
        or m_ge[2] != m_pid1[1]
        or m_ge[3] != ">="
        or consts.get(m_ge[4]) != 0
        or lines[pos + 4] != f"{v_comb} = {v_comb} || {m_ge[1]};"
        or lines[pos + 5] != "}"
    ):
        return None
    pos += 6

    # Final emit block:
    #   if (v_comb) {
    #       emit_fn(nmax, g1, g2, t1, t2, worldid, pairid, nout, out0, out1, out2);
    #   }
    if pos + 2 != len(lines) - 1:
        return None
    if lines[pos] != f"if ({v_comb}) {{" or lines[pos + 2] != "}":
        return None
    m_ec = _CALL_RE.fullmatch(lines[pos + 1])
    if not m_ec or m_ec[1] or m_ec[2] not in callee_by_name:
        return None
    ec_args = [a.strip() for a in m_ec[3].split(",") if a.strip()]
    if len(ec_args) < 7:
        return None
    # Verify emit_fn arguments: (..., g1, g2, t1, t2, w, pairid, ...)
    # Replace local vars with placeholders so we can emit exact call
    emit_arg_exprs = []
    local_map = {
        v_g1: "g1",
        v_g2: "g2",
        v_t1: "t1",
        v_t2: "t2",
        v_world: "worldid",
        v_pairid: "pairid",
    }
    for ea in ec_args:
        if ea in local_map:
            emit_arg_exprs.append(local_map[ea])
        elif ea in arg_by_emit:
            emit_arg_exprs.append(ea)
        else:
            return None

    return {
        "woke_idx": woke_idx,
        "pair_arr_idx": pair_arr_idx,
        "pairid_arr_idx": pairid_arr_idx,
        "type_arr_idx": type_arr_idx,
        "bodyid_idx": bodyid_idx,
        "awake_idx": awake_idx,
        "awake_prev_idx": awake_prev_idx,
        "sleep_info": sleep_info,
        "aabb_idx": arg_by_emit[fc_args[0]][0],
        "rbound_idx": arg_by_emit[fc_args[1]][0],
        "margin_idx": arg_by_emit[fc_args[2]][0],
        "gap_idx": arg_by_emit[fc_args[3]][0],
        "pmargin_idx": arg_by_emit[fc_args[4]][0],
        "pgap_idx": arg_by_emit[fc_args[5]][0],
        "xpos_idx": arg_by_emit[fc_args[6]][0],
        "xquat_idx": arg_by_emit[fc_args[7]][0],
        "filter_info": filter_info,
        "emit_fn": m_ec[2],
        "emit_arg_exprs": emit_arg_exprs,
    }


def _emit_sibling_source(adj, forward_name, sib_name, info):
    """Emit the gfx1201 dynamic-LDS per-batch pair-filter sibling kernel."""
    args = adj.args

    def arg_name(idx):
        return f"var_{args[idx].label}"

    sig_args = [f"    wp::launch_bounds_t<2> dim"]
    for a in args:
        sig_args.append(f"    {a.ctype()} var_{a.label}")
    sig_str = ",\n".join(sig_args)

    v_pair = arg_name(info["pair_arr_idx"])
    v_pairid = arg_name(info["pairid_arr_idx"])
    v_type = arg_name(info["type_arr_idx"])
    v_aabb = arg_name(info["aabb_idx"])
    v_rbound = arg_name(info["rbound_idx"])
    v_margin = arg_name(info["margin_idx"])
    v_gap = arg_name(info["gap_idx"])
    v_pmargin = arg_name(info["pmargin_idx"])
    v_pgap = arg_name(info["pgap_idx"])
    v_xpos = arg_name(info["xpos_idx"])
    v_xquat = arg_name(info["xquat_idx"])

    fi = info["filter_info"]
    sleep_info = info["sleep_info"]

    woke_check = ""
    if info["woke_idx"] is not None:
        v_woke = arg_name(info["woke_idx"])
        woke_check = f"    if ({v_woke}.data[0] == 0) return;\n"

    if fi["plane_fn"] is not None:
        plane_branch_1 = f"""                const wp::quat_t<wp::float32>* __restrict__ p_xq = {v_xquat}.data + static_cast<size_t>(worldid) * static_cast<size_t>(ngeom);
                const wp::mat_t<3, 3, wp::float32> xmat1 = {fi["quat_fn"]}(p_xq[g1]);
                hit = {fi["plane_fn"]}(rb2, m1, m2, xpos1, xpos2, xmat1);"""
        plane_branch_2 = f"""                const wp::quat_t<wp::float32>* __restrict__ p_xq = {v_xquat}.data + static_cast<size_t>(worldid) * static_cast<size_t>(ngeom);
                const wp::mat_t<3, 3, wp::float32> xmat2 = {fi["quat_fn"]}(p_xq[g2]);
                hit = {fi["plane_fn"]}(rb1, m1, m2, xpos2, xpos1, xmat2);"""
    else:
        plane_branch_1 = "                hit = true;"
        plane_branch_2 = "                hit = true;"

    has_sphere = fi["sphere_fn"] is not None
    if has_sphere:
        fast_sphere_loop = """        unsigned int cand_mask = 0u;
        if (force_hit || is_plane || use_pm) {
            cand_mask = active_mask;
        } else if (active_mask == full_w_mask) {
            const wp::vec_t<3, wp::float32>* __restrict__ px1 = s_xpos + g1;
            const wp::vec_t<3, wp::float32>* __restrict__ px2 = s_xpos + g2;
            if (w_cnt == 8) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const wp::vec_t<3, wp::float32> dif = wp::sub(px2[k * ngeom_pad], px1[k * ngeom_pad]);
                    if (wp::dot(dif, dif) <= bound_sq) cand_mask |= (1u << k);
                }
            } else if (w_cnt == 4) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const wp::vec_t<3, wp::float32> dif = wp::sub(px2[k * ngeom_pad], px1[k * ngeom_pad]);
                    if (wp::dot(dif, dif) <= bound_sq) cand_mask |= (1u << k);
                }
            } else {
                for (int k = 0; k < w_cnt; ++k) {
                    const wp::vec_t<3, wp::float32> dif = wp::sub(px2[k * ngeom_pad], px1[k * ngeom_pad]);
                    if (wp::dot(dif, dif) <= bound_sq) cand_mask |= (1u << k);
                }
            }
        } else {
            const wp::vec_t<3, wp::float32>* __restrict__ px1 = s_xpos + g1;
            const wp::vec_t<3, wp::float32>* __restrict__ px2 = s_xpos + g2;
            unsigned int am = active_mask;
            while (am != 0u) {
                const int k = __ffs(am) - 1;
                am &= (am - 1u);
                const wp::vec_t<3, wp::float32> dif = wp::sub(px2[k * ngeom_pad], px1[k * ngeom_pad]);
                if (wp::dot(dif, dif) <= bound_sq) cand_mask |= (1u << k);
            }
        }
        if (cand_mask == 0u) continue;
"""
        pm_sphere_check = f"""                if (use_pm) {{
                    hit = {fi["sphere_fn"]}(rb1, rb2, m1, m2, xpos1, xpos2);
                }} else {{
                    hit = true;
                }}
"""
    else:
        fast_sphere_loop = "        unsigned int cand_mask = active_mask;\n"
        pm_sphere_check = "                hit = true;\n"

    box_aabb_hoist = ""
    box_code = ""
    if fi["box_fns"]:
        box_aabb_hoist = f"""        const bool shared_aabb = ({v_aabb}.shape[0] == 1);
        wp::vec_t<3, wp::float32> sh_c1, sh_s1, sh_c2, sh_s2;
        if (shared_aabb && !force_hit && !is_plane) {{
            const wp::vec_t<3, wp::float32>* __restrict__ p_aabb0 = {v_aabb}.data;
            sh_c1 = p_aabb0[g1 * 2];
            sh_s1 = p_aabb0[g1 * 2 + 1];
            sh_c2 = p_aabb0[g2 * 2];
            sh_s2 = p_aabb0[g2 * 2 + 1];
        }}
"""
        box_calls = []
        for bf in fi["box_fns"]:
            box_calls.append(
                f"                    if (hit) hit = {bf}(c1, c2, s1, s2, m1, m2, xpos1, xpos2, xmat1, xmat2);"
            )
        box_calls_str = "\n".join(box_calls)
        box_code = f"""                if (hit) {{
                    const wp::quat_t<wp::float32>* __restrict__ p_xq = {v_xquat}.data + static_cast<size_t>(worldid) * static_cast<size_t>(ngeom);
                    const wp::mat_t<3, 3, wp::float32> xmat1 = {fi["quat_fn"]}(p_xq[g1]);
                    const wp::mat_t<3, 3, wp::float32> xmat2 = {fi["quat_fn"]}(p_xq[g2]);
                    wp::vec_t<3, wp::float32> c1, s1, c2, s2;
                    if (shared_aabb) {{
                        c1 = sh_c1;
                        s1 = sh_s1;
                        c2 = sh_c2;
                        s2 = sh_s2;
                    }} else {{
                        const int aabb_row = worldid % {v_aabb}.shape[0];
                        const wp::vec_t<3, wp::float32>* __restrict__ p_aabb = {v_aabb}.data + static_cast<size_t>(aabb_row) * static_cast<size_t>(ngeom) * 2u;
                        c1 = p_aabb[g1 * 2];
                        s1 = p_aabb[g1 * 2 + 1];
                        c2 = p_aabb[g2 * 2];
                        s2 = p_aabb[g2 * 2 + 1];
                    }}
{box_calls_str}
                }}
"""

    emit_call = f"{info['emit_fn']}({', '.join(info['emit_arg_exprs'])});"

    sleep_lds_decl = ""
    sleep_preload = ""
    sleep_pair_check = "        unsigned int active_mask = full_w_mask;\n"
    if sleep_info is not None:
        v_bodyid = arg_name(info["bodyid_idx"])
        v_awake = arg_name(info["awake_idx"])
        v_awake_prev = arg_name(info["awake_prev_idx"])
        awake_val = sleep_info["awake_val"]
        is_inc = sleep_info["mode"] == "incremental"
        if is_inc:
            sleep_lds_decl = (
                "    unsigned char* __restrict__ s_awake = reinterpret_cast<unsigned char*>(s_xpos + w_cnt * ngeom_pad);\n"
                "    unsigned char* __restrict__ s_prev = s_awake + ngeom_pad;\n"
                "    __shared__ unsigned int s_any_active;\n"
                "    if (tid == 0) s_any_active = 0u;\n"
                "    __syncthreads();\n"
            )
            sleep_preload = f"""    const wp::int32* __restrict__ p_bodyid = {v_bodyid}.data;
    const size_t nbody_stride = static_cast<size_t>({v_awake}.shape[1]);
    unsigned int local_active = 0u;
    for (int g = tid; g < ngeom; g += bdim) {{
        const int b = p_bodyid[g];
        unsigned int am = 0u;
        unsigned int pm = 0u;
        for (int k = 0; k < w_cnt; ++k) {{
            const size_t w_off = static_cast<size_t>(w_base + k) * nbody_stride + b;
            if ({v_awake}.data[w_off] == {awake_val}) am |= (1u << k);
            if ({v_awake_prev}.data[w_off] == {awake_val}) pm |= (1u << k);
        }}
        if ((am & ~pm) != 0u) local_active = 1u;
        s_awake[g] = static_cast<unsigned char>(am);
        s_prev[g] = static_cast<unsigned char>(pm);
    }}
    if (__any(local_active != 0u) && (__lane_id() == 0)) atomicOr(&s_any_active, 1u);
    __syncthreads();
    if (s_any_active == 0u) return;
"""
            sleep_pair_check = """        unsigned int active_mask = (static_cast<unsigned int>(s_awake[g1]) | static_cast<unsigned int>(s_awake[g2]))
                                 & ~(static_cast<unsigned int>(s_prev[g1]) | static_cast<unsigned int>(s_prev[g2]))
                                 & full_w_mask;
        if (active_mask == 0u) continue;
"""
        else:
            sleep_lds_decl = (
                "    unsigned char* __restrict__ s_awake = reinterpret_cast<unsigned char*>(s_xpos + w_cnt * ngeom_pad);\n"
                "    __shared__ unsigned int s_any_active;\n"
                "    if (tid == 0) s_any_active = 0u;\n"
                "    __syncthreads();\n"
            )
            sleep_preload = f"""    const wp::int32* __restrict__ p_bodyid = {v_bodyid}.data;
    const size_t nbody_stride = static_cast<size_t>({v_awake}.shape[1]);
    unsigned int local_active = 0u;
    for (int g = tid; g < ngeom; g += bdim) {{
        const int b = p_bodyid[g];
        unsigned int am = 0u;
        for (int k = 0; k < w_cnt; ++k) {{
            const size_t w_off = static_cast<size_t>(w_base + k) * nbody_stride + b;
            if ({v_awake}.data[w_off] == {awake_val}) am |= (1u << k);
        }}
        if (am != 0u) local_active = 1u;
        s_awake[g] = static_cast<unsigned char>(am);
    }}
    if (__any(local_active != 0u) && (__lane_id() == 0)) atomicOr(&s_any_active, 1u);
    __syncthreads();
    if (s_any_active == 0u) return;
"""
            sleep_pair_check = """        unsigned int active_mask = (static_cast<unsigned int>(s_awake[g1]) | static_cast<unsigned int>(s_awake[g2])) & full_w_mask;
        if (active_mask == 0u) continue;
"""

    return f"""
#if defined(__gfx1201__)
struct alignas(8) wp_pf_rb_mg_t_{sib_name} {{
    float rb;
    float mg;
}};

extern "C" __launch_bounds__(256) __global__ void {sib_name}(
{sig_str})
{{
{woke_check}    const int nworld = dim.shape[0];
    const int npair = dim.shape[1];
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int num_blocks = static_cast<int>(gridDim.x);
    int w_base;
    int w_cnt;
    int e_start;
    int e_step;
    if (num_blocks < nworld) {{
        const int k_worlds = (nworld + num_blocks - 1) / num_blocks;
        w_base = static_cast<int>(blockIdx.x) * k_worlds;
        if (w_base >= nworld) return;
        w_cnt = nworld - w_base;
        if (w_cnt > k_worlds) w_cnt = k_worlds;
        e_start = tid;
        e_step = bdim;
    }} else if (num_blocks == nworld) {{
        w_base = static_cast<int>(blockIdx.x);
        w_cnt = 1;
        e_start = tid;
        e_step = bdim;
    }} else {{
        const int bpw = num_blocks / nworld;
        w_base = static_cast<int>(blockIdx.x) / bpw;
        w_cnt = 1;
        const int chunk = static_cast<int>(blockIdx.x) - w_base * bpw;
        e_start = chunk * bdim + tid;
        e_step = bpw * bdim;
    }}
    const unsigned int full_w_mask = (1u << w_cnt) - 1u;

    const int ngeom = {v_xpos}.shape[1];
    const int ngeom_pad = (ngeom + 3) & ~3;

    extern __shared__ unsigned char wp_pf_smem[];
    wp_pf_rb_mg_t_{sib_name}* __restrict__ s_rb_mg = reinterpret_cast<wp_pf_rb_mg_t_{sib_name}*>(wp_pf_smem);
    wp::vec_t<3, wp::float32>* __restrict__ s_xpos = reinterpret_cast<wp::vec_t<3, wp::float32>*>(s_rb_mg + ngeom_pad);
{sleep_lds_decl}{sleep_preload}    const int rb_row = ({v_rbound}.shape[0] > 1) ? (w_base % {v_rbound}.shape[0]) : 0;
    const int m_row = ({v_margin}.shape[0] > 1) ? (w_base % {v_margin}.shape[0]) : 0;
    const int g_row = ({v_gap}.shape[0] > 1) ? (w_base % {v_gap}.shape[0]) : 0;
    const float* __restrict__ p_rbound = {v_rbound}.data + static_cast<size_t>(rb_row) * static_cast<size_t>(ngeom);
    const float* __restrict__ p_margin = {v_margin}.data + static_cast<size_t>(m_row) * static_cast<size_t>(ngeom);
    const float* __restrict__ p_gap = {v_gap}.data + static_cast<size_t>(g_row) * static_cast<size_t>(ngeom);
    for (int g = tid; g < ngeom; g += bdim) {{
        wp_pf_rb_mg_t_{sib_name} rm;
        rm.rb = p_rbound[g];
        rm.mg = p_margin[g] + p_gap[g];
        s_rb_mg[g] = rm;
    }}
    for (int k = 0; k < w_cnt; ++k) {{
        const wp::vec_t<3, wp::float32>* __restrict__ p_xpos_k = {v_xpos}.data + static_cast<size_t>(w_base + k) * static_cast<size_t>(ngeom);
        wp::vec_t<3, wp::float32>* __restrict__ s_xpos_k = s_xpos + k * ngeom_pad;
        for (int g = tid; g < ngeom; g += bdim) {{
            s_xpos_k[g] = p_xpos_k[g];
        }}
    }}
    __syncthreads();

    const wp::vec_t<2, wp::int32>* __restrict__ p_geom_pair = {v_pair}.data;
    const wp::vec_t<2, wp::int32>* __restrict__ p_pairid = {v_pairid}.data;
    const wp::int32* __restrict__ p_geom_type = {v_type}.data;
    const bool has_pmargin = ({v_pmargin}.shape[1] > 0 && {v_pmargin}.shape[1] == {v_pgap}.shape[1]);
    const int pm_n = {v_pmargin}.shape[0];
    const int pg_n = {v_pgap}.shape[0];
    const size_t pm_stride = static_cast<size_t>({v_pmargin}.shape[1]);
    const size_t pg_stride = static_cast<size_t>({v_pgap}.shape[1]);

    for (int e = e_start; e < npair; e += e_step) {{
        const wp::vec_t<2, wp::int32> geom = p_geom_pair[e];
        const int g1 = geom[0];
        const int g2 = geom[1];
{sleep_pair_check}        const wp::vec_t<2, wp::int32> pairid = p_pairid[e];
        const wp_pf_rb_mg_t_{sib_name} rm1 = s_rb_mg[g1];
        const wp_pf_rb_mg_t_{sib_name} rm2 = s_rb_mg[g2];
        const float rb1 = rm1.rb;
        const float rb2 = rm2.rb;
        const float eff_m1 = rm1.mg;
        const float eff_m2 = rm2.mg;
        const int pid0 = pairid[0];
        const int pid1 = pairid[1];
        const bool use_pm = (has_pmargin && pid0 >= 0);
        const bool force_hit = (pid1 >= 0);
        const bool is_plane = (rb1 == 0.0f || rb2 == 0.0f);
        const float bound = ((rb1 + rb2) + eff_m1) + eff_m2;
        const float bound_sq = bound * bound;

{fast_sphere_loop}{box_aabb_hoist}        const int t1 = p_geom_type[g1];
        const int t2 = p_geom_type[g2];
        while (cand_mask != 0u) {{
            const int k = __ffs(cand_mask) - 1;
            cand_mask &= (cand_mask - 1u);
            const int worldid = w_base + k;
            const wp::vec_t<3, wp::float32> xpos1 = s_xpos[k * ngeom_pad + g1];
            const wp::vec_t<3, wp::float32> xpos2 = s_xpos[k * ngeom_pad + g2];
            bool hit = force_hit;
            if (!hit) {{
                float m1 = eff_m1;
                float m2 = eff_m2;
                if (use_pm) {{
                    const int pm_row = (pm_n > 1) ? (worldid % pm_n) : 0;
                    const int pg_row = (pg_n > 1) ? (worldid % pg_n) : 0;
                    m1 = {v_pmargin}.data[static_cast<size_t>(pm_row) * pm_stride + pid0]
                       + {v_pgap}.data[static_cast<size_t>(pg_row) * pg_stride + pid0];
                    m2 = 0.0f;
                }}
                if (rb1 == 0.0f) {{
{plane_branch_1}
                }} else if (rb2 == 0.0f) {{
{plane_branch_2}
                }} else {{
{pm_sphere_check}{box_code}                }}
            }}
            if (hit) {{
                {emit_call}
            }}
        }}
    }}
}}
#endif
"""


def maybe_emit_pair_filter_lds(kernel, device, options, hip_forward_param_roles):
    """Emit a per-batch LDS-cached pair-filter sibling if the kernel matches."""
    if (
        device != "cuda"
        or hip_forward_param_roles is None
        or (options.get("mode") or warp.config.mode) != "release"
        or options.get("lineinfo")
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or warp.config.verify_fp
        or warp.config.verify_autograd_array_access
        or options.get("fast_math")
        or not options.get("fuse_fp", True)
        or options.get("optimization_level") not in (None, 3)
        or options.get("extra_build_options")
        or options.get("entry_point_abi") == "external_constant_params"
    ):
        return ""
    arch = str(options.get("output_arch", "")).partition(":")[0]
    if arch != "gfx1201":
        return ""

    adj = kernel.adj
    if adj.emits_adjoint():
        return ""
    info = _match_pair_filter_kernel(adj)
    if info is None:
        return ""

    from warp._src.codegen import cuda_kernel_forward_name  # noqa: PLC0415

    forward_name = cuda_kernel_forward_name(kernel)
    sib_name = forward_name + "_pair_filter_lds"

    meta = {
        "has_sleep": info["sleep_info"] is not None,
        "sleep_incremental": info["sleep_info"] is not None and info["sleep_info"]["mode"] == "incremental",
        "woke_idx": info["woke_idx"],
        "pair_arr_idx": info["pair_arr_idx"],
        "pairid_arr_idx": info["pairid_arr_idx"],
        "type_arr_idx": info["type_arr_idx"],
        "bodyid_idx": info["bodyid_idx"],
        "awake_idx": info["awake_idx"],
        "awake_prev_idx": info["awake_prev_idx"],
        "aabb_idx": info["aabb_idx"],
        "rbound_idx": info["rbound_idx"],
        "margin_idx": info["margin_idx"],
        "gap_idx": info["gap_idx"],
        "pmargin_idx": info["pmargin_idx"],
        "pgap_idx": info["pgap_idx"],
        "xpos_idx": info["xpos_idx"],
        "xquat_idx": info["xquat_idx"],
        "max_entities": _MAX_LDS_ENTITIES,
    }
    hip_forward_param_roles[sib_name] = meta
    return _emit_sibling_source(adj, forward_name, sib_name, info)


def _is_c_contiguous(arr, allow_empty=False):
    if arr is None:
        return False
    if arr.size == 0:
        return allow_empty
    return bool(arr.is_contiguous)


def select_pair_filter_lds_launch(hooks, values, device, bounds):
    """Runtime dispatch guard and launch geometry for the LDS pair-filter sibling.

    Returns (kernel_fn, launch_size, block_dim, max_blocks, grid_stride, smem_bytes)
    or None to fall back to the default kernel.
    """
    meta = hooks.hip_pair_filter_lds_meta
    if meta is None or bounds.coord_mult != 1 or os.environ.get("WARP_HIP_PAIR_FILTER_LDS", "1") == "0":
        return None
    nworld = int(bounds.shape[0])
    npair = int(bounds.shape[1])
    if nworld <= 0 or npair < 256:
        return None

    xpos = values[meta["xpos_idx"]]
    if not _is_c_contiguous(xpos) or xpos.ndim != 2 or xpos.shape[0] != nworld:
        return None
    ngeom = int(xpos.shape[1])
    max_entities = int(meta.get("max_entities", _MAX_LDS_ENTITIES))
    if ngeom <= 0 or ngeom > max_entities:
        return None

    pair_arr = values[meta["pair_arr_idx"]]
    pairid_arr = values[meta["pairid_arr_idx"]]
    type_arr = values[meta["type_arr_idx"]]
    rbound = values[meta["rbound_idx"]]
    margin = values[meta["margin_idx"]]
    gap = values[meta["gap_idx"]]
    pmargin = values[meta["pmargin_idx"]]
    pgap = values[meta["pgap_idx"]]
    xquat = values[meta["xquat_idx"]]
    aabb = values[meta["aabb_idx"]]

    if not (
        _is_c_contiguous(pair_arr)
        and pair_arr.shape[0] >= npair
        and _is_c_contiguous(pairid_arr)
        and pairid_arr.shape[0] >= npair
        and _is_c_contiguous(type_arr)
        and type_arr.shape[0] >= ngeom
        and _is_c_contiguous(rbound)
        and rbound.shape[0] >= 1
        and rbound.shape[1] == ngeom
        and _is_c_contiguous(margin)
        and margin.shape[0] >= 1
        and margin.shape[1] == ngeom
        and _is_c_contiguous(gap)
        and gap.shape[0] >= 1
        and gap.shape[1] == ngeom
        and _is_c_contiguous(pmargin, allow_empty=True)
        and _is_c_contiguous(pgap, allow_empty=True)
        and _is_c_contiguous(xquat)
        and xquat.shape[0] == nworld
        and xquat.shape[1] == ngeom
        and _is_c_contiguous(aabb)
        and aabb.shape[0] >= 1
        and aabb.shape[1] == ngeom
        and aabb.shape[2] == 2
    ):
        return None

    woke_idx = meta.get("woke_idx")
    if woke_idx is not None:
        woke = values[woke_idx]
        if not _is_c_contiguous(woke) or woke.shape[0] < 1:
            return None

    has_sleep = bool(meta.get("has_sleep"))
    if has_sleep:
        bodyid = values[meta["bodyid_idx"]]
        awake = values[meta["awake_idx"]]
        if not (
            _is_c_contiguous(bodyid)
            and bodyid.shape[0] >= ngeom
            and _is_c_contiguous(awake)
            and awake.shape[0] == nworld
            and awake.shape[1] >= 1
        ):
            return None
        if meta.get("sleep_incremental"):
            awake_prev = values[meta["awake_prev_idx"]]
            if not (
                _is_c_contiguous(awake_prev)
                and awake_prev.shape[0] == nworld
                and awake_prev.shape[1] == awake.shape[1]
            ):
                return None

    ngeom_pad = (ngeom + 3) & ~3
    sleep_bytes_per_geom = (2 if meta.get("sleep_incremental") else 1) if has_sleep else 0
    shared_rb_mg = (rbound.shape[0] == 1 and margin.shape[0] == 1 and gap.shape[0] == 1)

    # Choose multi-world factor K in (8, 4, 2, 1) when rbound/margin/gap are shared across worlds:
    # Each block loads pair_arr/pairid_arr ONCE and tests K worlds from LDS, cutting global
    # pair-list bandwidth by Kx while keeping dynamic LDS <= 32 KB (>= 2 WGs/WGP).
    target_blocks = max(256, int(device.sm_count) * 4)
    k_worlds = 1
    if shared_rb_mg and nworld >= target_blocks * 2:
        for cand_k in (8, 4, 2):
            if nworld < target_blocks * cand_k:
                continue
            cand_smem = ngeom_pad * (8 + 12 * cand_k + sleep_bytes_per_geom)
            if cand_smem <= 32768:
                k_worlds = cand_k
                break

    smem_bytes = ngeom_pad * (8 + 12 * k_worlds + sleep_bytes_per_geom)
    smem_bytes = (smem_bytes + 15) & ~15

    block_dim = 256
    if k_worlds > 1:
        num_blocks = (nworld + k_worlds - 1) // k_worlds
    elif nworld >= target_blocks:
        num_blocks = nworld
    else:
        max_bpw_by_pairs = max(1, npair // 1024)
        bpw = min(max(1, target_blocks // nworld), max_bpw_by_pairs)
        num_blocks = nworld * bpw

    launch_size = num_blocks * block_dim
    return (hooks.hip_pair_filter_lds, launch_size, block_dim, 0, 0, smem_bytes)
