# SPDX-License-Identifier: Apache-2.0
"""Project control and addresses of repeated spatial-vector reads onto a compact per-block bitmap."""

import re
from collections import defaultdict

import warp as wp
from warp._src import types

_VAR = r"var_\w+"
_TEMP = r"var_\d+"
_ARGS = rf"(?:{_VAR}(?:, {_VAR})*)?"
_PURE = rf"(?:wp::(?:add|mul|copy|cross|extract|where)|wp::vec_t<[36], wp::float32>)\((?:{_ARGS}|\{{{_ARGS}\}})\)"
_ASSIGN = re.compile(rf"({_TEMP}) = (.*);")
_CTRL = re.compile(
    rf"(?:if \(({_TEMP})\) \{{|if \(iter_cmp\(({_TEMP})\) == 0\) goto end_for_\d+;|(?:start|end)_for_\d+:;|goto start_for_\d+;|else \{{|\}})"
)
_LOAD = re.compile(rf"wp::load\(({_TEMP}), ({_VAR}), ({_TEMP})\)")
_ADDR = re.compile(rf"wp::address\(({_VAR}), ({_TEMP})\)")
_VIEW = re.compile(rf"wp::view\(({_VAR}), ({_TEMP})\)")


def _ops(adj):
    return [
        line
        for item in adj.blocks[0].body_forward
        for raw in item.splitlines()
        if (line := raw.strip()) and not line.startswith("//")
    ]


def _value_function(f):
    primitives = (wp.float32, wp.int32, wp.vec3, wp.spatial_vector)
    if (
        f.native_snippet is not None
        or f.adj.called_user_functions
        or f.adj.ref_params
        or any(not any(types.types_equal(v.type, t) for t in primitives) for v in (*f.adj.args, *f.adj.variables))
    ):
        return False
    return all(
        re.fullmatch(rf"return {_TEMP};", line) or ((m := _ASSIGN.fullmatch(line)) and re.fullmatch(_PURE, m[2]))
        for line in _ops(f.adj)
    )


def project(adj, options, forward):
    if (
        options.get("output_arch") != "gfx1201"
        or options.get("block_dim") != 256
        or not options.get("hip_coalesce_local_fp32")
        or options.get("hip_streaming_vector_loads") is True
        or options.get("mode") != "release"
        or options.get("verify_fp")
        or options.get("fast_math")
        or options.get("lineinfo")
        or options.get("verify_autograd_array_access")
        or not options.get("fuse_fp", True)
        or options.get("optimization_level") not in (None, 3)
        or options.get("enable_backward")
        or options.get("extra_build_options")
        or options.get("cluster_dim")
        or not options.get("enable_wide_array_access", True)
        or adj.deterministic.enabled
        or adj.uses_grad_call
        or adj.get_total_required_shared()
        or adj.kernel_dim != 2
    ):
        return None
    args = {a.emit(): a for a in adj.args}
    if any(
        not types.matches_array_class(a.type, wp.array)
        or a.type.ndim not in (1, 2)
        or a.type.dtype not in (wp.int32, wp.float32, wp.spatial_vector)
        for a in args.values()
    ):
        return None
    if any(not _value_function(f) for f in adj.called_user_functions):
        return None
    calls = {f.native_func for f in adj.called_user_functions}
    ops = _ops(adj)
    if not ops or not (tid := re.fullmatch(rf"builtin_tid2d\(({_TEMP}), ({_TEMP})\);", ops[0])):
        return None
    world = tid[1]

    def typed(arg, rank, dtype):
        return arg in args and args[arg].type.ndim == rank and args[arg].type.dtype is dtype

    var_types = {v.emit(): v.type for v in adj.variables}
    views, pointers = {}, {}
    gathers = defaultdict(list)
    writes, keep, needed = set(), {0}, set()
    definitions = defaultdict(list)
    for i, line in enumerate(ops[1:], 1):
        if branch := _CTRL.fullmatch(line):
            keep.add(i)
            needed.update(g for g in branch.groups() if g)
            continue
        if store := re.fullmatch(rf"wp::array_store\(({_VAR}), {_TEMP}, {_TEMP}, {_TEMP}\);", line):
            if not typed(store[1], 2, wp.spatial_vector):
                return None
            writes.add(store[1])
            continue
        if move := re.fullmatch(rf"wp::assign\(({_TEMP}), ({_TEMP})\);", line):
            if not any(types.types_equal(var_types.get(move[1]), t) for t in (wp.int32, wp.float32, wp.spatial_vector)):
                return None
            definitions[move[1]].append((i, {move[2]}))
            continue
        if not (m := _ASSIGN.fullmatch(line)):
            return None
        dest, rhs = m.groups()
        if dest in definitions:
            return None
        definitions[dest].append((i, set(re.findall(_VAR, rhs))))
        if view := _VIEW.fullmatch(rhs):
            if view[1] not in args or view[2] != world:
                return None
            views[dest] = view[1]
        elif addr := _ADDR.fullmatch(rhs):
            if addr[1] not in args and addr[1] not in views:
                return None
            pointers[dest] = addr.groups()
        elif load := _LOAD.fullmatch(rhs):
            if load[1] not in pointers or pointers[load[1]][0] != load[2]:
                return None
            if typed(views.get(load[2]), 2, wp.spatial_vector):
                gathers[load[2]].append((i, pointers[load[1]][1]))
        elif not (
            re.fullmatch(_PURE, rhs)
            or re.fullmatch(rf"wp::(?:range|iter_next)\({_ARGS}\)", rhs)
            or re.fullmatch(rf"\({_TEMP} == {_TEMP}\)", rhs)
            or ((user := re.fullmatch(rf"(\w+)\({_ARGS}\)", rhs)) and user[1] in calls)
        ):
            return None
    if world in definitions or tid[2] in definitions:
        return None
    if len(gathers) != 1 or len(writes) < 2:
        return None
    view, sites = next(iter(gathers.items()))
    source = views[view]
    if len(sites) < 8 or source in writes or list(views.values()).count(source) != 1:
        return None

    replacements, meta = {}, set()
    for i, col in sites:
        keep.add(i)
        needed.add(col)
        replacements[
            i
        ] = f"""if ((unsigned){col} >= (unsigned){source}.shape[1]) {{ atomicOr(&wp_stage_invalid,1u); goto wp_stage_done; }}
        {{ unsigned key=(unsigned({world})-wp_stage_first)*unsigned({source}.shape[1])+unsigned({col});
           atomicOr(wp_stage_requested+key/32,1u<<(key%32)); }}"""
    pending = list(needed)
    visited = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        for i, deps in definitions[name]:
            # A projected condition/address must depend on immutable metadata.
            # Reject control from payload reads and values computed by user code.
            if i in replacements:
                return None
            keep.add(i)
            pending.extend(deps)
            if m := _ASSIGN.fullmatch(ops[i]):
                rhs = m[2]
                if addr := _ADDR.fullmatch(rhs):
                    root, col = addr.groups()
                    if not typed(root, 1, wp.int32):
                        return None
                    meta.add(root)
                    replacements[i] = (
                        f"if ((unsigned){col} >= (unsigned){root}.shape[0]) {{ atomicOr(&wp_stage_invalid,1u); goto wp_stage_done; }}\n"
                        + ops[i]
                    )
                elif not (
                    _LOAD.fullmatch(rhs)
                    or re.fullmatch(rf"wp::(?:copy|add|range|iter_next|where)\({_ARGS}\)", rhs)
                    or re.fullmatch(rf"\({_TEMP} == {_TEMP}\)", rhs)
                ):
                    return None
    # iter_next mutates the range state even when its returned index is unused.
    # A projected loop without its advance would never reach the exit test.
    if any(i not in keep and re.fullmatch(rf"{_TEMP} = wp::iter_next\({_TEMP}\);", line) for i, line in enumerate(ops)):
        return None
    if not meta:
        return None
    # Only direct parameter stores were accepted. Reject escaped/rebound array descriptors,
    # including view assignment through a phi. A cached descriptor must name this root throughout.
    if any(types.matches_array_class(t, wp.array) and var not in views for var, t in var_types.items()):
        return None
    if any(len(definitions[v]) != 1 for v in views | pointers):
        return None
    decl, sep, _ = forward.partition("// forward\n")
    old = f"{view} = wp::view({source}, {world});"
    if not sep or forward.count(old) != 1:
        return None
    restored = forward.replace(
        old,
        old
        + f"\n        if (!wp_stage_invalid) {view}.data = (decltype({view}.data))(wp_stage_data + (unsigned({world})-wp_stage_first)*unsigned({source}.shape[1])*6);",
    )
    code = "\n".join(replacements.get(i, ops[i]) for i in sorted(keep))
    code = re.sub(r"\b((?:start|end)_for_\d+)\b", r"wp_stage_\1", code)
    setup = f"""static_assert(sizeof(wp::vec_t<6,float>) == 24);
    __shared__ wp::uint32 wp_stage_data[1856*6], wp_stage_requested[58], wp_stage_invalid;
    size_t wp_stage_seed=size_t(blockIdx.x)*blockDim.x;
    unsigned wp_stage_width=dim.shape[1],wp_stage_first=(unsigned)(wp_stage_seed/wp_stage_width);
    size_t wp_stage_last=wp_stage_seed+blockDim.x<dim.size ? wp_stage_seed+blockDim.x : dim.size;
    unsigned wp_stage_count=unsigned(((wp_stage_last-1)/wp_stage_width-wp_stage_first+1)*{source}.shape[1]);
    if (!threadIdx.x) wp_stage_invalid=0;
    for (unsigned i=threadIdx.x;i<58;i+=blockDim.x) wp_stage_requested[i]=0;
    __syncthreads();
    size_t _idx=wp_stage_seed+threadIdx.x;
    if (_idx<dim.size) {{
        {decl}
        {code}
        wp_stage_done:;
    }}
    __syncthreads();
    if (!wp_stage_invalid) for(unsigned i=threadIdx.x;i<wp_stage_count;i+=blockDim.x) {{
        if (!(wp_stage_requested[i/32] & (1u<<(i%32)))) continue;
        auto val={source}.data[wp_stage_first*unsigned({source}.shape[1])+i];
        __builtin_memcpy(&wp_stage_data[i*6],&val,sizeof(val));
    }}
    __syncthreads();"""
    idx = {arg: i for i, arg in enumerate(args)}
    return setup, restored, ([idx[source]], sorted(idx[x] for x in meta), sorted(idx[x] for x in writes))
