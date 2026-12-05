"""Conservative AMD read scheduling for forward, scalar grid kernels."""

import re

import warp.config

from warp._src.types import array, int32, matches_array_class, type_is_value, vec3

# No synchronization, writes, allocation, native extensions, or memory observers.
_VALUE_OPS = {
    "abs",
    "add",
    "copy",
    "dot",
    "extract",
    "float",
    "matrix",
    "mul",
    "slice",
    "sub",
    "unot",
    "vector",
    "where",
}
_READ_OPS = _VALUE_OPS | {"address", "load"}
_ADDRESS = re.compile(r"(var_\d+) = wp::address\((var_\w+), (var_\w+)(?:, (var_\w+))?\);")
_ADDRESS_ANY = re.compile(r"(var_\d+) = wp::address\((var_\w+), (var_\w+(?:, var_\w+)*)\);")
_LOAD = re.compile(r"(var_\d+) = wp::load\((var_\d+), (var_\w+), (var_\d+)\);")
_COPY = re.compile(r"(var_\d+) = wp::copy\((var_\d+)\);")
_LHS_ASSIGN = re.compile(r"(var_\w+)\s*=")
_IF = re.compile(r"if \(!?var_\d+\) \{")


_VAR = r"var_\w+"
_ARGS = rf"(?:{_VAR}(?:, {_VAR})*)?"
_CALL = re.compile(rf"({_VAR}) = ((?:wp::)?\w+)(?:<[\w:, ]+>)?\(({_ARGS})\);")
_PLAIN = re.compile(rf"{_VAR} = (?:{_VAR}|{_VAR} (?:\|\||&&) {_VAR}|\({_VAR} (?:==|!=|>=|<=|<|>) {_VAR}\));")
_HELPERS = {"wp::" + name for name in _READ_OPS} | {"wp::mat_t", "wp::vec_t", "wp::slice_t"}


def _pure_statement(line, user_funcs, local_values):
    if (
        line in ("}", "else {")
        or _IF.fullmatch(line)
        or re.fullmatch(rf"return {_VAR};", line)
        or _PLAIN.fullmatch(line)
    ):
        return True
    call = _CALL.fullmatch(line)
    if call:
        return call[2] in _HELPERS or call[2] in user_funcs
    # Reference-shaped matrix and vector parameters are excluded. Only SSA locals can
    # be modified by this statement. All array-slot stores and native expressions fail closed.
    inplace = re.fullmatch(rf"wp::assign_inplace\(({_VAR}), {_VAR}, {_VAR}\);", line)
    return bool(inplace and inplace[1] in local_values)


def _readonly(adj):
    calls = adj.hip_scalar_calls
    if (
        calls is None
        or adj.uses_grad_call
        or adj.unvalidated_ref_calls
        or any("goto " in line for line in adj.blocks[0].body_forward if not line.lstrip().startswith("//"))
    ):
        return False
    if len(adj.return_var or ()) != 1 or not type_is_value(adj.return_var[0].type):
        return False
    if any(
        not (type_is_value(a.type) or matches_array_class(a.type, array) and type_is_value(a.type.dtype))
        for a in adj.args
    ):
        return False
    allowed = _READ_OPS
    if "assign_inplace" in calls:
        # An entirely value-only function can update its own local matrices and vectors.
        if not calls <= _VALUE_OPS | {"assign_inplace"} or not all(type_is_value(a.type) for a in adj.args):
            return False
        allowed = allowed | {"assign_inplace"}
    if not calls <= allowed or not all(
        f.native_snippet is None and _readonly(f.adj) for f in adj.called_user_functions
    ):
        return False
    children = {f.native_func for f in adj.called_user_functions}
    local_values = {v.emit() for v in adj.variables if type_is_value(v.type)} if "assign_inplace" in calls else set()
    return all(
        _pure_statement(line.strip(), children, local_values)
        for line in adj.blocks[0].body_forward
        if line.strip() and not line.lstrip().startswith(("//", "#line"))
    )


def _jumps(lines):
    # The lowered structured forward body uses only if/else, returns and fallthrough.
    # Reject any other braced statement, label, early transfer or computed jump.
    jumps = {}
    stack = []
    next_else = {}
    for i, (_, line) in enumerate(lines):
        if _IF.fullmatch(line):
            stack.append(i)
        elif line == "else {":
            if i - 1 not in next_else:
                return None
            stack.append(i)
            jumps[next_else[i - 1]] = (next_else[i - 1] + 1, i + 1)
        elif line == "}":
            if not stack:
                return None
            begin = stack.pop()
            if lines[begin][1] == "else {":
                jumps[begin - 1] = (i + 1,)
            else:
                jumps[begin] = (begin + 1, i + 1)
                next_else[i] = begin
        elif line.startswith("return "):
            jumps[i] = ()
        elif "{" in line or "}" in line or ":" == line[-1:] or not line.startswith("var_") or "goto " in line:
            return None
    return None if stack else jumps


def _hoist(adj, original, lines):
    if not _readonly(adj) or adj.return_var[0].ctype() != "bool":
        return original
    params = {a.emit(): a for a in adj.args}
    vectors = {
        key
        for key, a in params.items()
        if matches_array_class(a.type, array) and a.type.ndim == 2 and a.type.dtype is vec3
    }
    if not vectors:
        return original
    # Index and array descriptors are direct immutable parameters throughout this function.
    if any(any(line.startswith(k + " =") for k in params) for _, line in lines):
        return original
    addresses = []
    for i, (line_index, expr) in enumerate(lines):
        m = _ADDRESS.fullmatch(expr)
        if m and m[2] in vectors and m[3] in params and m[4] in params and not original[line_index].startswith(" "):
            if params[m[3]].type is int32 and params[m[4]].type is int32:
                addresses.append((i, *m.groups()))
    if len(addresses) != 2 or addresses[0][2:4] != addresses[1][2:4] or addresses[0][4] == addresses[1][4]:
        return original
    # Put the paired reads immediately following the unconditional address-computation prefix.
    start = 0
    while start < len(lines) and lines[start][1].startswith("var_") and " = wp::address(" in lines[start][1]:
        start += 1
    if not 0 < start < addresses[0][0]:
        return original
    jumps = _jumps(lines)
    if jumps is None:
        return original
    body = original.copy()
    moved = []
    for ai, addr, source, _, _ in addresses:
        uses = []
        for i, (_, expr) in enumerate(lines):
            if i == ai or not re.search(rf"\b{addr}\b", expr):
                continue
            match = _LOAD.fullmatch(expr)
            if not match or match[2] != addr or match[3] != source:
                return original
            uses.append((i, match))
        if len(uses) < 3:
            return original
        guaranteed = {i for i, _ in uses}
        for i in range(len(lines) - 1, start - 1, -1):
            succ = jumps.get(i, (i + 1,))
            if succ and all(j in guaranteed for j in succ):
                guaranteed.add(i)
        if start not in guaranteed:
            return original
        if any(next((v.constant for v in adj.variables if v.emit() == m[4]), None) != 2 for _, m in uses):
            return original
        name = f"wp_read_{addr}"
        moved += [lines[ai][1], f"const auto {name}=wp::load({addr}, {source}, 2);"]
        body[lines[ai][0]] = ""
        for i, m in uses:
            src_i = lines[i][0]
            body[src_i] = body[src_i].replace(m[0], f"{m[1]} = {name};")
    at = lines[start - 1][0] + 1
    return body[:at] + moved + body[at:]


def _sink(adj, original, lines):
    if not adj.hip_scalar_calls <= {"address", "builtin_tid2d", "copy", "extract", "load"}:
        return original
    tables = {
        a.emit() for a in adj.args if matches_array_class(a.type, array) and a.type.ndim == 1 and a.type.dtype is int32
    }
    if not tables or len(lines) < 8 or lines[-1][1] != "}" or not _IF.fullmatch(lines[-3][1]):
        return original
    # No hidden direct writes, loops, output parameters, or extra thread-index intrinsics
    # in the region crossed by the late loads. Ordinary assignments only write their SSA locals.
    prefix = lines[:-3]
    if sum("builtin_tid2d(" in expr for _, expr in prefix) != 1 or not prefix[0][1].startswith("builtin_tid2d("):
        return original
    if any(
        not (expr.startswith("var_") and " = " in expr or _IF.fullmatch(expr) or expr in ("}", "else {"))
        for _, expr in prefix[1:]
    ):
        return original
    # Only the final conditional sink may have observable effects. Identify the exact call,
    # including overload, and reject if the same effectful callee appears in any crossed code.
    terminal = lines[-2][1].partition("(")[0]
    effects = {f.native_func for f in adj.called_user_functions if f.native_snippet is not None or not _readonly(f.adj)}
    if effects != {terminal} or any(re.search(rf"\b{re.escape(terminal)}\(", line) for _, line in lines[:-2]):
        return original
    pure_callees = {f.native_func for f in adj.called_user_functions} - effects
    if any(not _pure_statement(line, pure_callees, set()) for _, line in prefix[1:]):
        return original
    body = original.copy()
    moved = []
    for i, (src, expr) in enumerate(lines[:-5]):
        a = _ADDRESS.fullmatch(expr)
        if not a or a[2] not in tables or a[4] or original[src].startswith(" "):
            continue
        load = _LOAD.fullmatch(lines[i + 1][1])
        if not load or (load[2], load[3]) != (a[1], a[2]):
            continue
        copy = re.fullmatch(rf"(var_\d+) = wp::copy\({load[1]}\);", lines[i + 2][1])
        if not copy or not re.search(rf"\b{copy[1]}\b", lines[-2][1]):
            continue
        # The effectful call is the sole consumer; no mutable alias crosses a write.
        fields = {a[1], load[1], copy[1]}
        if any(
            fields.intersection(re.findall(r"\bvar_\w+\b", line))
            for j, (_, line) in enumerate(lines)
            if j not in (i, i + 1, i + 2, len(lines) - 2)
        ):
            return original
        if any(re.search(rf"\b(?:{a[2]}|{a[3]})\s*=", line) for _, line in lines[i + 1 : -2]):
            return original
        for j in (i, i + 1, i + 2):
            at = lines[j][0]
            moved.append("    " + body[at])
            body[at] = ""
    if len(moved) != 6:
        return original
    at = lines[-2][0]
    return body[:at] + moved + body[at:]


def forward_body(adj, original, kernel):
    options = adj.builder_options
    if (
        not options.get("hip_read_motion")
        or not adj.hip_scalar_calls
        or options.get("output_arch") != "gfx1201"
        or options.get("block_dim") != 128
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.deterministic.enabled
        or adj.uses_grad_call
        or adj.has_source_loop
        or options.get("mode", "release") != "release"
        or options.get("lineinfo")
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or warp.config.verify_autograd_array_access
        or warp.config.verify_fp
        or options.get("fast_math")
        or not options.get("fuse_fp", True)
        or options.get("optimization_level") not in (None, 3)
        or options.get("extra_build_options")
    ):
        return original
    lines = [
        (i, line.strip())
        for i, line in enumerate(original)
        if line.strip() and not line.lstrip().startswith(("//", "#line"))
    ]
    return _sink(adj, original, lines) if kernel else _hoist(adj, original, lines)


def _sink_func_loads(adj, original, lines):
    """Sink pure address/load chains past branches and early exits, and reuse dominating loads."""
    if not _readonly(adj) or _jumps(lines) is None:
        return original

    # Count LHS definitions per variable to guarantee single-assignment (SSA) for moved vars.
    def_counts = {}
    for _, expr in lines:
        m = _LHS_ASSIGN.match(expr)
        if m:
            def_counts[m[1]] = def_counts.get(m[1], 0) + 1

    # Build structured block tree: root block is 0.
    block_of = [0] * len(lines)
    path_of = [()] * len(lines)
    depth_of = [0] * len(lines)
    block_open_line = {0: -1}
    block_has_return = {}
    early_exits_in_block = {}  # block_id -> list of stmt indices where an if { ... return; } ends
    next_bid = 1
    stack = [0]
    for i, (_, expr) in enumerate(lines):
        if _IF.fullmatch(expr) or expr == "else {":
            block_of[i] = stack[-1]
            path_of[i] = tuple(stack)
            depth_of[i] = len(stack) - 1
            bid = next_bid
            next_bid += 1
            block_open_line[bid] = i
            block_has_return[bid] = False
            stack.append(bid)
        elif expr == "}":
            closed = stack.pop()
            block_of[i] = stack[-1]
            path_of[i] = tuple(stack)
            depth_of[i] = len(stack) - 1
            # Record an early-exit if-block whose body ends with a return statement.
            if block_has_return.get(closed) and _IF.fullmatch(lines[block_open_line[closed]][1]):
                early_exits_in_block.setdefault(stack[-1], []).append(i)
        else:
            cur = stack[-1]
            block_of[i] = cur
            path_of[i] = tuple(stack)
            depth_of[i] = len(stack) - 1
            if expr.startswith("return "):
                block_has_return[cur] = True

    array_params = {
        a.emit()
        for a in adj.args
        if matches_array_class(a.type, array) and type_is_value(a.type.dtype)
    }
    if not array_params:
        return original

    # Pre-tokenize variables per line for fast use lookup.
    vars_per_line = [set(re.findall(r"\bvar_\w+\b", expr)) for _, expr in lines]

    def _uses_of(var_name, exclude):
        return [j for j, vs in enumerate(vars_per_line) if j not in exclude and var_name in vs]

    # Collect pure address (and optional load + copy) chains to sink.
    insert_before = {}  # target_stmt_idx -> list of (chain_stmt_indices)
    sunk_stmts = set()
    i = 0
    while i < len(lines):
        if i in sunk_stmts:
            i += 1
            continue
        m_addr = _ADDRESS_ANY.fullmatch(lines[i][1])
        if not m_addr or m_addr[2] not in array_params:
            i += 1
            continue
        addr_var, arr_var = m_addr[1], m_addr[2]
        if def_counts.get(addr_var, 0) != 1:
            i += 1
            continue
        idx_vars = [x.strip() for x in m_addr[3].split(",")]
        input_vars = {arr_var, *idx_vars}
        chain = [i]
        out_var = addr_var

        # Optionally extend chain with contiguous load (+ copy) if intermediate var is single-use.
        if i + 1 < len(lines) and block_of[i + 1] == block_of[i]:
            m_load = _LOAD.fullmatch(lines[i + 1][1])
            if (
                m_load
                and m_load[2] == addr_var
                and m_load[3] == arr_var
                and def_counts.get(m_load[1], 0) == 1
                and _uses_of(addr_var, {i, i + 1}) == []
            ):
                chain.append(i + 1)
                input_vars.add(m_load[4])
                out_var = m_load[1]
                if i + 2 < len(lines) and block_of[i + 2] == block_of[i]:
                    m_copy = _COPY.fullmatch(lines[i + 2][1])
                    if (
                        m_copy
                        and m_copy[2] == out_var
                        and def_counts.get(m_copy[1], 0) == 1
                        and _uses_of(out_var, {i + 1, i + 2}) == []
                    ):
                        chain.append(i + 2)
                        out_var = m_copy[1]

        # None of the inputs may be mutated anywhere in the function.
        if any(def_counts.get(v, 0) > 1 for v in input_vars):
            i += len(chain)
            continue

        chain_set = set(chain)
        uses = _uses_of(out_var, chain_set)
        if not uses:
            i += len(chain)
            continue

        # Lowest common ancestor block of all uses.
        common = list(path_of[uses[0]])
        for u in uses[1:]:
            pu = path_of[u]
            k = 0
            while k < len(common) and k < len(pu) and common[k] == pu[k]:
                k += 1
            common = common[:k]
        lca_block = common[-1]
        lca_depth = len(common) - 1

        # Find the statement in lca_block that immediately precedes or is the earliest use.
        first_use = min(uses)
        if block_of[first_use] == lca_block:
            target_i = first_use
        else:
            # Climb from first_use's block up to the child of lca_block, taking its opening header.
            pu = path_of[first_use]
            child_bid = pu[lca_depth + 1]
            target_i = block_open_line[child_bid]
            # If child_bid is an `else {`, we cannot insert before `else {`; skip sinking into else header.
            if lines[target_i][1] == "else {":
                i += len(chain)
                continue

        # Ensure we actually move into a deeper branch OR past an early-exit return in the same block.
        def_block = block_of[i]
        def_depth = depth_of[i]
        moves_deeper = lca_depth > def_depth
        crosses_early_exit = (
            lca_block == def_block
            and any(chain[-1] < ex < target_i for ex in early_exits_in_block.get(def_block, ()))
        )
        if target_i <= chain[-1] or not (moves_deeper or crosses_early_exit):
            i += len(chain)
            continue

        # Ensure no input variable is defined after `i` (i.e. all inputs dominate `target_i`).
        if any(
            (m := _LHS_ASSIGN.match(lines[j][1])) and m[1] in input_vars
            for j in range(chain[-1] + 1, target_i + 1)
        ):
            i += len(chain)
            continue

        insert_before.setdefault(target_i, []).extend(chain)
        sunk_stmts.update(chain)
        i += len(chain)

    body = original.copy()
    if insert_before:
        # Blank out moved original lines and splice them before each target_i with matching indent.
        for stmt_idx in sunk_stmts:
            body[lines[stmt_idx][0]] = ""
        # Splice in reverse order of source line index so indices remain valid.
        for target_i in sorted(insert_before.keys(), reverse=True):
            src_at = lines[target_i][0]
            pad = original[src_at][: len(original[src_at]) - len(original[src_at].lstrip())]
            moved = [pad + lines[idx][1] for idx in insert_before[target_i]]
            body = body[:src_at] + moved + body[src_at:]

    # Pass B: dominating redundant wp::load(addr, arr, rank) elimination in this read-only function.
    cur_lines = [
        (idx, line.strip())
        for idx, line in enumerate(body)
        if line.strip() and not line.lstrip().startswith(("//", "#line"))
    ]
    cur_def_counts = {}
    for _, expr in cur_lines:
        m = _LHS_ASSIGN.match(expr)
        if m:
            cur_def_counts[m[1]] = cur_def_counts.get(m[1], 0) + 1

    dom_loads = [{}]
    for src_idx, expr in cur_lines:
        if _IF.fullmatch(expr) or expr == "else {":
            dom_loads.append({})
        elif expr == "}":
            if len(dom_loads) > 1:
                dom_loads.pop()
        else:
            m_load = _LOAD.fullmatch(expr)
            if m_load and m_load[3] in array_params and cur_def_counts.get(m_load[2], 0) == 1:
                key = (m_load[2], m_load[3])
                prev = None
                for scope in reversed(dom_loads):
                    if key in scope:
                        prev = scope[key]
                        break
                if prev is not None:
                    pad = body[src_idx][: len(body[src_idx]) - len(body[src_idx].lstrip())]
                    body[src_idx] = f"{pad}{m_load[1]} = {prev};"
                else:
                    dom_loads[-1][key] = m_load[1]

    return body


def _sink_kernel_loads(adj, original, lines):
    """Sink pure prefix array loads into a single terminal conditional block in a forward kernel."""
    if adj.hip_scalar_calls is None or adj.unvalidated_ref_calls:
        return original
    if len(lines) < 6 or lines[-1][1] != "}":
        return original

    # Locate the opening `if (var_k) {` matching the final closing `}`.
    depth = 0
    term_if = None
    for i in range(len(lines) - 1, -1, -1):
        expr = lines[i][1]
        if expr == "}":
            depth += 1
        elif _IF.fullmatch(expr) or expr == "else {":
            depth -= 1
            if depth == 0:
                if _IF.fullmatch(expr):
                    term_if = i
                break
    if term_if is None or term_if < 4:
        return original

    prefix = lines[:term_if]
    if not any("builtin_tid" in expr for _, expr in prefix[:2]):
        return original
    if any(
        not (
            expr.startswith("var_") and " = " in expr
            or expr.startswith("builtin_tid")
            or _IF.fullmatch(expr)
            or expr in ("}", "else {", "continue;", "return;")
        )
        for _, expr in prefix
    ):
        return original

    # Ensure no effectful user callee appears in the prefix.
    effects = {
        f.native_func for f in adj.called_user_functions if f.native_snippet is not None or not _readonly(f.adj)
    }
    pure_callees = {f.native_func for f in adj.called_user_functions} - effects
    for _, expr in prefix:
        if expr.startswith("builtin_tid") or expr in ("continue;", "return;"):
            continue
        if not _pure_statement(expr, pure_callees, set()):
            return original
        if any(re.search(rf"\b{re.escape(ef)}\(", expr) for ef in effects):
            return original

    # Restrict sinking to read-only arrays never written in the kernel or passed to effectful callees.
    written_or_escaped = set()
    for _, expr in lines:
        if any(tok in expr for tok in ("array_store(", "wp::store(", "atomic_")):
            written_or_escaped.update(re.findall(r"\bvar_\w+\b", expr))
        for ef in effects:
            if re.search(rf"\b{re.escape(ef)}\(", expr):
                written_or_escaped.update(re.findall(r"\bvar_\w+\b", expr))

    tables = {
        a.emit()
        for a in adj.args
        if matches_array_class(a.type, array)
        and a.type.ndim in (1, 2)
        and type_is_value(a.type.dtype)
        and a.emit() not in written_or_escaped
    }
    if not tables:
        return original

    body = original.copy()
    moved = []
    term_pad = original[lines[term_if + 1][0]][
        : len(original[lines[term_if + 1][0]]) - len(original[lines[term_if + 1][0]].lstrip())
    ]
    vars_per_line = [set(re.findall(r"\bvar_\w+\b", expr)) for _, expr in lines]
    i = 0
    while i + 2 < term_if:
        src, expr = lines[i]
        a = _ADDRESS_ANY.fullmatch(expr)
        if not a or a[2] not in tables or original[src].startswith(" "):
            i += 1
            continue
        load = _LOAD.fullmatch(lines[i + 1][1])
        if not load or (load[2], load[3]) != (a[1], a[2]):
            i += 1
            continue
        copy = _COPY.fullmatch(lines[i + 2][1])
        if not copy or copy[2] != load[1]:
            i += 1
            continue
        fields = {a[1], load[1], copy[1]}
        # Must be used inside the terminal if-block and nowhere outside the chain + terminal block.
        used_in_term = any(copy[1] in vars_per_line[j] for j in range(term_if + 1, len(lines) - 1))
        if not used_in_term:
            i += 3
            continue
        if any(
            fields & vars_per_line[j]
            for j in range(len(lines))
            if j not in (i, i + 1, i + 2) and not (term_if < j < len(lines) - 1)
        ):
            i += 3
            continue
        idx_vars = [x.strip() for x in a[3].split(",")]
        inputs = {a[2], *idx_vars}
        if any(
            (m := _LHS_ASSIGN.match(lines[j][1])) and m[1] in inputs
            for j in range(i + 1, term_if + 1)
        ):
            i += 3
            continue
        for j in (i, i + 1, i + 2):
            moved.append(term_pad + lines[j][1])
            body[lines[j][0]] = ""
        i += 3

    if not moved:
        return original
    at = lines[term_if + 1][0]
    return body[:at] + moved + body[at:]


def sink_branch_loads(adj, original, kernel):
    """General pass to sink unused pure loads into branches / past early exits."""
    options = adj.builder_options
    if (
        not options.get("hip_sink_branch_loads")
        or not adj.hip_scalar_calls
        or adj.used_by_backward_kernel
        or adj.force_adjoint_codegen
        or adj.deterministic.enabled
        or adj.uses_grad_call
        or adj.has_source_loop
        or options.get("mode", "release") != "release"
        or options.get("lineinfo")
        or options.get("verify_fp")
        or options.get("verify_autograd_array_access")
        or warp.config.verify_autograd_array_access
        or warp.config.verify_fp
        or options.get("fast_math")
        or not options.get("fuse_fp", True)
        or options.get("optimization_level") not in (None, 3)
        or options.get("extra_build_options")
    ):
        return original
    lines = [
        (i, line.strip())
        for i, line in enumerate(original)
        if line.strip() and not line.lstrip().startswith(("//", "#line"))
    ]
    if not lines:
        return original
    return _sink_kernel_loads(adj, original, lines) if kernel else _sink_func_loads(adj, original, lines)
