"""General RDNA4 branch-loop optimizations: last-stored value reuse, compact sibling, and small 1D int32 LDS staging."""

import ast
import os
import re

import warp.config

from warp._src.types import array, int32, matches_array_class, quat, type_size_in_bytes

MAX_SMALL_TABLE_ELEMS = 66
MIN_SMALL_TABLES = 4
MAX_SMALL_TABLES = 16
MAX_REUSE_ARRAYS = 1
MAX_REUSE_FLOATS = 4

_TID2D = re.compile(r"builtin_tid2d\((var_\w+), (var_\w+)\);")
_ADDR_1D = re.compile(r"(var_\d+) = wp::address\((var_\w+), (var_\w+)\);")
_ADDR_2D = re.compile(r"(var_\d+) = wp::address\((var_\w+), (var_\w+), (var_\w+)\);")
_LOAD = re.compile(r"(var_\d+) = wp::load\((var_\d+), (var_\w+), (var_\d+)\);")
_STORE_2D = re.compile(r"wp::array_store\((var_\w+), (var_\w+), (var_\w+), (var_\w+)\);")
_STORE_ANY = re.compile(r"wp::array_store\((var_\w+),")
_ASSIGN_VAR = re.compile(r"(var_\w+)\s*=|wp::assign\((var_\w+),")
_FORBIDDEN_TOKENS = ("atomic_", "__syncthreads", "tile_", "wp::store(")


def _is_comment_or_blank(line):
    s = line.strip()
    return not s or s.startswith("//") or s.startswith("#line")


def _callee_is_pure(func, seen=None):
    if func.native_snippet is not None:
        return False
    if seen is None:
        seen = set()
    if func in seen:
        return True
    seen.add(func)
    adj = getattr(func, "adj", None)
    if adj is None or adj.uses_grad_call or adj.unvalidated_ref_calls:
        return False
    for line in adj.blocks[0].body_forward:
        if _is_comment_or_blank(line):
            continue
        if "array_store(" in line or any(tok in line for tok in _FORBIDDEN_TOKENS):
            return False
    return all(_callee_is_pure(c, seen) for c in adj.called_user_functions)


def _eligible_kernel(adj, options):
    if (
        options.get("mode", "release") != "release"
        or options.get("verify_fp")
        or warp.config.verify_fp
        or options.get("verify_autograd_array_access")
        or warp.config.verify_autograd_array_access
        or options.get("fast_math")
        or options.get("lineinfo")
        or not options.get("fuse_fp", True)
        or options.get("optimization_level") not in (None, 3)
        or options.get("extra_build_options")
        or adj.deterministic.enabled
        or adj.uses_grad_call
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or not adj.has_source_loop
        or adj.kernel_dim != 2
        or getattr(adj, "total_required_shared_forward", 0) != 0
    ):
        return False
    if any(
        any(tok in line for tok in _FORBIDDEN_TOKENS)
        for line in adj.blocks[0].body_forward
        if not _is_comment_or_blank(line)
    ):
        return False
    return all(_callee_is_pure(f) for f in adj.called_user_functions)


def _collect_2d_array_accesses(body, start_idx, end_idx, arr_name, row_var):
    """Validate all references to 2D array `arr_name` inside `start_idx..end_idx`.

    Returns (loads, stores) or (None, None) if any unsupported access pattern is seen.
    `loads`: list of (load_line_idx, dst_var, addr_var, read_idx_var, rank_var)
    `stores`: list of (store_line_idx, store_idx_var, store_val_var)
    """
    loads = []
    stores = []
    addr_to_idx = {}
    pat = re.compile(rf"\b{re.escape(arr_name)}\b")
    for i in range(start_idx + 1, end_idx):
        s = body[i].strip()
        if _is_comment_or_blank(s) or not pat.search(s):
            continue
        m_addr = _ADDR_2D.fullmatch(s)
        if m_addr and m_addr[2] == arr_name and m_addr[3] == row_var:
            addr_to_idx[m_addr[1]] = (i, m_addr[4])
            continue
        m_load = _LOAD.fullmatch(s)
        if m_load and m_load[3] == arr_name and m_load[2] in addr_to_idx:
            addr_line, read_idx = addr_to_idx[m_load[2]]
            for j in range(addr_line + 1, i):
                ms = _ASSIGN_VAR.match(body[j].strip())
                if ms and (ms[1] == read_idx or ms[2] == read_idx):
                    return None, None
            loads.append((i, m_load[1], m_load[2], read_idx, m_load[4]))
            continue
        m_store = _STORE_2D.fullmatch(s)
        if m_store and m_store[1] == arr_name and m_store[2] == row_var:
            stores.append((i, m_store[3], m_store[4]))
            continue
        return None, None
    return loads, stores


def _prev_non_comment(body, idx, lower_bound):
    for i in range(idx - 1, lower_bound, -1):
        if not _is_comment_or_blank(body[i]):
            return i
    return None


def _reuse_ctype_and_width(dtype):
    if dtype is quat:
        return "wp::quat_t<wp::float32>", 4
    return None


def _apply_host_disjoint_loop_reuse(adj, body, options):
    """Forward last-stored 2D quat/vec values across loop iterations when host proved outputs disjoint."""
    all_arrays = {a.emit() for a in adj.args if matches_array_class(a.type, array)}

    row_var = None
    start_idx = None
    end_idx = None
    for i, line in enumerate(body):
        s = line.strip()
        if start_idx is None:
            m = _TID2D.fullmatch(s)
            if m:
                row_var = m[1]
            elif s == "start_for_0:;":
                start_idx = i
        elif s == "end_for_0:;":
            end_idx = i
            break
    if row_var is None or start_idx is None or end_idx is None:
        return body

    for i in range(start_idx + 1, end_idx):
        s = body[i].strip()
        if _is_comment_or_blank(s):
            continue
        m = _ASSIGN_VAR.match(s)
        if m and (m[1] == row_var or m[2] == row_var):
            return body

    written_arrays = set()
    for i in range(start_idx + 1, end_idx):
        s = body[i].strip()
        if _is_comment_or_blank(s) or not s.startswith("wp::array_store("):
            continue
        m = _STORE_ANY.match(s)
        if not m or m[1] not in all_arrays:
            return body
        written_arrays.add(m[1])
    if not written_arrays:
        return body

    viewed_arrays = set()
    for line in body:
        s = line.strip()
        if _is_comment_or_blank(s) or "wp::view(" not in s:
            continue
        for name in all_arrays:
            if re.search(rf"\bwp::view\({re.escape(name)}\b", s):
                viewed_arrays.add(name)

    tracked = []
    total_floats = 0
    for a in adj.args:
        if not (matches_array_class(a.type, array) and a.type.ndim == 2):
            continue
        info = _reuse_ctype_and_width(a.type.dtype)
        if info is None:
            continue
        ctype, width = info
        arr_name = a.emit()
        if arr_name in viewed_arrays or arr_name not in written_arrays:
            continue
        loads, stores = _collect_2d_array_accesses(body, start_idx, end_idx, arr_name, row_var)
        if not loads or not stores:
            continue

        last_load_line = max(x[0] for x in loads)
        inner_depth = 0
        for i in range(start_idx + 1, last_load_line + 1):
            s = body[i].strip()
            if s.startswith("start_for_") and s.endswith(":;"):
                inner_depth += 1
            elif s.startswith("end_for_") and s.endswith(":;"):
                inner_depth -= 1
        if inner_depth != 0:
            continue

        if len(tracked) >= MAX_REUSE_ARRAYS or total_floats + width > MAX_REUSE_FLOATS:
            continue
        tracked.append((arr_name, ctype, loads, stores))
        total_floats += width

    if not tracked:
        return body

    load_map = {}
    store_map = {}
    for k, (arr_name, _ctype, loads, stores) in enumerate(tracked):
        for idx, dst, addr, ridx, rank in loads:
            load_map[idx] = (k, arr_name, dst, addr, ridx, rank)
        for idx, s_idx, s_val in stores:
            store_map[idx] = (k, arr_name, s_idx, s_val)

    out = []
    bb_cached_loads = {}  # (k, ridx_var) -> dst_var within current straight-line basic block
    for i, line in enumerate(body):
        s = line.strip()
        pad = line[: len(line) - len(line.lstrip())]
        if i == start_idx:
            for k, (arr_name, ctype, _loads, _stores) in enumerate(tracked):
                out.append(f"{pad}{ctype} wp_last_{k};")
                out.append(f"{pad}wp::int32 wp_last_{k}_idx = 0;")
                out.append(f"{pad}bool wp_last_{k}_valid = false;")
                out.append(f"{pad}const bool wp_last_{k}_row_ok = ({row_var} >= 0 && {row_var} < {arr_name}.shape[0]);")
            out.append(line)
            continue
        if start_idx < i < end_idx:
            if not _is_comment_or_blank(s):
                if (
                    "{" in s
                    or "}" in s
                    or s.startswith(("if (", "if(", "else", "goto "))
                    or s.endswith(":;")
                ):
                    bb_cached_loads.clear()
            if i in load_map:
                k, arr_name, dst, addr, ridx, rank = load_map[i]
                key = (k, ridx)
                cached = bb_cached_loads.get(key)
                if cached is not None:
                    out.append(f"{pad}{dst} = {cached};")
                else:
                    out.append(
                        f"{pad}{dst} = (wp_last_{k}_valid && {ridx} == wp_last_{k}_idx) "
                        f"? wp_last_{k} : wp::load({addr}, {arr_name}, {rank});"
                    )
                    bb_cached_loads = {
                        ck: cv for ck, cv in bb_cached_loads.items() if ck[1] != dst and cv != dst
                    }
                    bb_cached_loads[key] = dst
                continue
            if i in store_map:
                k, arr_name, s_idx, s_val = store_map[i]
                bb_cached_loads.clear()
                out.append(line)
                out.append(
                    f"{pad}wp_last_{k}_valid = wp_last_{k}_row_ok && {s_idx} >= 0 "
                    f"&& {s_idx} < {arr_name}.shape[1]; "
                    f"wp_last_{k}_idx = {s_idx}; wp_last_{k} = {s_val};"
                )
                continue
            if s.startswith("wp::array_store("):
                bb_cached_loads.clear()
                out.append(line)
                continue
            if not _is_comment_or_blank(s):
                m_assign = _ASSIGN_VAR.match(s)
                if m_assign:
                    v = m_assign[1] or m_assign[2]
                    if bb_cached_loads:
                        bb_cached_loads = {
                            ck: cv for ck, cv in bb_cached_loads.items() if ck[1] != v and cv != v
                        }
        out.append(line)
    return out


def apply_loop_quat_reuse(adj, body, options, *, host_disjoint=False):
    """Forward a thread's last-stored 2D quat (or vec2/3/4 when host_disjoint) across loop iterations."""
    if not options.get("hip_loop_quat_reuse") or not _eligible_kernel(adj, options):
        return body

    if host_disjoint:
        return _apply_host_disjoint_loop_reuse(adj, body, options)

    all_arrays = {a.emit() for a in adj.args if matches_array_class(a.type, array)}
    quat_arrays = {
        a.emit()
        for a in adj.args
        if matches_array_class(a.type, array) and a.type.ndim == 2 and a.type.dtype is quat
    }
    if not quat_arrays:
        return body

    # Locate builtin_tid2d and outer start_for_0 / end_for_0.
    row_var = None
    start_idx = None
    end_idx = None
    for i, line in enumerate(body):
        s = line.strip()
        if start_idx is None:
            m = _TID2D.fullmatch(s)
            if m:
                row_var = m[1]
            elif s == "start_for_0:;":
                start_idx = i
        elif s == "end_for_0:;":
            end_idx = i
            break
    if row_var is None or start_idx is None or end_idx is None:
        return body

    # Find the final goto start_for_0; immediately before end_for_0:;.
    final_goto = _prev_non_comment(body, end_idx, start_idx)
    if final_goto is None or body[final_goto].strip() != "goto start_for_0;":
        return body

    # The terminal statement before final_goto must be wp::array_store(q_arr, row_var, store_idx, store_val);
    term_store_idx = _prev_non_comment(body, final_goto, start_idx)
    if term_store_idx is None:
        return body
    term_match = _STORE_2D.fullmatch(body[term_store_idx].strip())
    if term_match is None or term_match[1] not in quat_arrays or term_match[2] != row_var:
        return body

    q_arr = term_match[1]

    # row_var must be loop-invariant inside start_for_0..end_for_0.
    for i in range(start_idx + 1, end_idx):
        s = body[i].strip()
        if _is_comment_or_blank(s):
            continue
        m = _ASSIGN_VAR.match(s)
        if m and (m[1] == row_var or m[2] == row_var):
            return body

    q_loads, q_stores = _collect_2d_array_accesses(body, start_idx, end_idx, q_arr, row_var)
    if not q_loads or not q_stores:
        return body

    last_load_line = max(x[0] for x in q_loads)

    # Reject if any inner loop spans across a load of q_arr.
    inner_depth = 0
    for i in range(start_idx + 1, last_load_line + 1):
        s = body[i].strip()
        if s.startswith("start_for_") and s.endswith(":;"):
            inner_depth += 1
        elif s.startswith("end_for_") and s.endswith(":;"):
            inner_depth -= 1
    if inner_depth != 0:
        return body

    last_q_store_line, last_s_idx_v, last_s_val_v = q_stores[-1]
    q_load_map = {idx: (dst, addr, ridx, rank) for idx, dst, addr, ridx, rank in q_loads}

    out = []
    for i, line in enumerate(body):
        s = line.strip()
        pad = line[: len(line) - len(line.lstrip())]
        if i == start_idx:
            out.append(f"{pad}wp::quat_t<wp::float32> wp_last_q;")
            out.append(f"{pad}wp::int32 wp_last_q_idx = 0;")
            out.append(f"{pad}bool wp_last_q_valid = false;")
            out.append(f"{pad}const bool wp_last_q_row_ok = ({row_var} >= 0 && {row_var} < {q_arr}.shape[0]);")
            out.append(line)
            continue
        if start_idx < i < end_idx:
            if i in q_load_map:
                dst, addr, ridx, rank = q_load_map[i]
                out.append(
                    f"{pad}{dst} = (wp_last_q_valid && {ridx} == wp_last_q_idx) "
                    f"? wp_last_q : wp::load({addr}, {q_arr}, {rank});"
                )
                continue
            if i == last_q_store_line:
                out.append(line)
                out.append(
                    f"{pad}wp_last_q_valid = wp_last_q_row_ok && {last_s_idx_v} >= 0 "
                    f"&& {last_s_idx_v} < {q_arr}.shape[1]; "
                    f"wp_last_q_idx = {last_s_idx_v}; wp_last_q = {last_s_val_v};"
                )
                continue
            if s.startswith("wp::array_store("):
                out.append(line)
                out.append(f"{pad}wp_last_q_valid = false;")
                continue
            if s == "goto start_for_0;" and i < last_q_store_line:
                out.append(f"{pad}wp_last_q_valid = false;")
                out.append(line)
                continue
        out.append(line)
    return out


def analyze_branch_loop_compact(adj, options):
    """Identify 2D loop kernels eligible for a host-dispatched compact-stride + broadcast + disjoint sibling.

    Returns (compact_begin, meta) or None.
    """
    if os.environ.get("WARP_HIP_BRANCH_LOOP_COMPACT", "1") == "0":
        return None
    if str(options.get("output_arch", "")).partition(":")[0] != "gfx1201":
        return None
    if not _eligible_kernel(adj, options):
        return None

    from warp._src.codegen import Var  # noqa: PLC0415

    arrays_by_label = {}
    all_arrays = []
    for idx, arg in enumerate(adj.args):
        if matches_array_class(arg.type, array):
            arrays_by_label[arg.label] = (idx, arg)
            all_arrays.append((idx, arg))
    if not all_arrays:
        return None

    # Find 2D arrays broadcast via `... % arr.shape[0]` anywhere in the kernel (including inside loops).
    broadcast_labels = set()
    for expr in ast.walk(adj.tree):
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
        if name in arrays_by_label and arrays_by_label[name][1].type.ndim >= 2:
            broadcast_labels.add(name)

    if len(broadcast_labels) < 3:
        return None

    # Collect all written array arguments so host dispatch can prove pairwise disjointness.
    emit_to_idx = {arg.emit(): idx for idx, arg in all_arrays}
    written_indices = set()
    for line in adj.blocks[0].body_forward:
        s = line.strip()
        if _is_comment_or_blank(s) or not s.startswith("wp::array_store("):
            continue
        m = _STORE_ANY.match(s)
        if not m or m[1] not in emit_to_idx:
            return None
        written_indices.add(emit_to_idx[m[1]])

    # Emit constant parameter field assignments before the grid-stride loop so LLVM SROA folds
    # strides[last] == sizeof(T) and broadcast shape[0] == 1 into compile-time constants.
    assigns = []
    broadcast_indices = []
    for idx, arg in all_arrays:
        if arg.label in broadcast_labels:
            assigns.append(f"    {arg.emit()}.shape[0] = 1;")
            broadcast_indices.append(idx)
        ctype = Var.dtype_to_ctype(arg.type.dtype)
        assigns.append(f"    {arg.emit()}.strides[{arg.type.ndim - 1}] = sizeof({ctype});")

    compact_begin = "\n".join(assigns) + "\n"
    meta = {
        "all_arrays": [[idx, arg.type.ndim, type_size_in_bytes(arg.type.dtype)] for idx, arg in all_arrays],
        "broadcast_indices": sorted(broadcast_indices),
        "written_indices": sorted(written_indices),
    }
    return compact_begin, meta


def apply_small_table_lds(adj, body, options, has_layout_wrapper=False):
    """Stage small 1D read-only int32 tables (<= 66 elems) into LDS for 2D block-256 loop kernels.

    Returns (new_body, lds_begin, lds_end).
    """
    if (
        not options.get("hip_small_table_lds")
        or has_layout_wrapper
        or options.get("block_dim") != 256
        or not _eligible_kernel(adj, options)
    ):
        return body, "", ""

    all_arrays = {a.emit(): a for a in adj.args if matches_array_class(a.type, array)}
    candidates = [
        a.emit()
        for a in adj.args
        if matches_array_class(a.type, array) and a.type.ndim == 1 and a.type.dtype is int32
    ]
    if len(candidates) < MIN_SMALL_TABLES:
        return body, "", ""

    # Identify all written array parameters.
    written = set()
    for line in body:
        s = line.strip()
        if _is_comment_or_blank(s):
            continue
        m = _STORE_ANY.match(s)
        if m and m[1] in all_arrays:
            written.add(m[1])
        elif "wp::view(" in s:
            # Conservative: if a view is taken of an array, treat it as potentially written if any store exists.
            for name in all_arrays:
                if re.search(rf"\bwp::view\({re.escape(name)}\b", s):
                    written.add(name)

    # For each candidate 1D int32 table, verify every reference is a clean address+load pair.
    staged = []
    replacements = {}  # load_line_idx -> (dst, table_slot, idx_var, addr_var, tbl_name, rank_var)
    for tbl in candidates:
        if tbl in written:
            continue
        pat = re.compile(rf"\b{re.escape(tbl)}\b")
        ref_lines = [i for i, line in enumerate(body) if not _is_comment_or_blank(line) and pat.search(line)]
        if not ref_lines:
            continue
        ok = True
        tbl_loads = []
        used_idx_set = set()
        k = 0
        while k < len(ref_lines):
            i = ref_lines[k]
            m_addr = _ADDR_1D.fullmatch(body[i].strip())
            if not m_addr or m_addr[2] != tbl:
                ok = False
                break
            addr_var, idx_var = m_addr[1], m_addr[3]
            if k + 1 >= len(ref_lines):
                ok = False
                break
            j = ref_lines[k + 1]
            # Only comments/blanks allowed between address and load.
            if any(not _is_comment_or_blank(body[t]) for t in range(i + 1, j)):
                ok = False
                break
            m_load = _LOAD.fullmatch(body[j].strip())
            if not m_load or m_load[2] != addr_var or m_load[3] != tbl:
                ok = False
                break
            # Ensure addr_var is not referenced anywhere else.
            addr_pat = re.compile(rf"\b{re.escape(addr_var)}\b")
            if any(
                t not in (i, j) and not _is_comment_or_blank(body[t]) and addr_pat.search(body[t])
                for t in range(len(body))
            ):
                ok = False
                break
            tbl_loads.append((j, m_load[1], idx_var, addr_var, m_load[4]))
            used_idx_set.add(i)
            used_idx_set.add(j)
            k += 2
        if ok and tbl_loads:
            slot = len(staged)
            staged.append(tbl)
            for j, dst, idx_var, addr_var, rank_var in tbl_loads:
                replacements[j] = (dst, slot, idx_var, addr_var, tbl, rank_var)

    if not (MIN_SMALL_TABLES <= len(staged) <= MAX_SMALL_TABLES):
        return body, "", ""

    new_body = list(body)
    for j, (dst, slot, idx_var, addr_var, tbl, rank_var) in replacements.items():
        pad = new_body[j][: len(new_body[j]) - len(new_body[j].lstrip())]
        new_body[j] = (
            f"{pad}{dst} = (wp_lds_fast ? wp_lds_tbl[{slot}][{idx_var}] "
            f": wp::load({addr_var}, {tbl}, {rank_var}));"
        )

    # Build LDS staging prologue/epilogue outside the grid-stride loop.
    n_tbl = len(staged)
    written_sorted = sorted(written)
    conds = ["blockDim.x == 256", "blockDim.y == 1", "blockDim.z == 1"]
    for tbl in staged:
        conds.append(
            f"{tbl}.data && {tbl}.ndim == 1 && {tbl}.shape[0] > 0 "
            f"&& {tbl}.shape[0] <= {MAX_SMALL_TABLE_ELEMS} && {tbl}.strides[0] == sizeof(wp::int32)"
        )
    for tbl in staged:
        for out_arr in written_sorted:
            conds.append(f"wp::hip_arrays_disjoint({tbl}, {out_arr})")

    loads_code = "\n".join(
        f"        if (wp_lds_i < {tbl}.shape[0]) wp_lds_tbl[{slot}][wp_lds_i] = wp::index({tbl}, wp_lds_i);"
        for slot, tbl in enumerate(staged)
    )
    lds_begin = (
        f"    __shared__ wp::int32 wp_lds_tbl[{n_tbl}][{MAX_SMALL_TABLE_ELEMS}];\n"
        f"    const bool wp_lds_ok = ({' && '.join(conds)});\n"
        f"    struct wp_lds_true_t {{ static constexpr bool value = true; }};\n"
        f"    struct wp_lds_false_t {{ static constexpr bool value = false; }};\n"
        f"    auto wp_lds_run = [&](auto wp_lds_tag) __attribute__((always_inline)) {{\n"
        f"        constexpr bool wp_lds_fast = decltype(wp_lds_tag)::value;\n"
    )
    lds_end = (
        f"    }};\n"
        f"    if (wp_lds_ok) {{\n"
        f"        const int wp_lds_i = threadIdx.x;\n"
        f"{loads_code}\n"
        f"        __syncthreads();\n"
        f"        wp_lds_run(wp_lds_true_t{{}});\n"
        f"    }} else {{\n"
        f"        wp_lds_run(wp_lds_false_t{{}});\n"
        f"    }}\n"
    )
    return new_body, lds_begin, lds_end
