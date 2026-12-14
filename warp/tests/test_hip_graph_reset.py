# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

from warp._src import hip_graph_planner as planner


def array(data, stride, size=8):
    return SimpleNamespace(data=data, ndim=1, shape=(size,), strides=(stride,))


class TestHipGraphReset(unittest.TestCase):
    def run_chain(self, roles, *, color_stride=4, last_offset=2048, writer_arrays=(0, 1)):
        scratch = 0x10000
        color = array(0x20000, color_stride)
        fields = [array(scratch + offset, stride) for offset, stride in zip(
            (0, 256, 512, 1024, last_offset), (12, 12, 36, 36, 36), strict=True
        )]
        params = {2: dict(enumerate([color, *fields])), 3: {0: fields[0]}}
        if 1 in writer_arrays:
            params[3][1] = color
        meta = SimpleNamespace(role="reset_zero5_color", info={"color_arg_idx": 0, "arr_indices": list(range(1, 6))},
                               sibling_func=4)
        nodes = list(range(1, len(roles) + 1))
        edges = list(zip(nodes[:-1], nodes[1:], strict=True))
        kernels = {n: SimpleNamespace(func=f, kernel_params=f, meta=meta if f == 2 else None,
                                      grid=1, block=1, shared_bytes=0) for n, f in zip(nodes, roles, strict=True)}
        core = Mock()
        core.wp_hip_graph_bypass_and_destroy_node.return_value = True
        with ExitStack() as st:
            def mock(name, **kw):
                return st.enter_context(patch.object(planner, name, **kw))

            st.enter_context(patch.dict(planner.os.environ, {"WARP_EXPERIMENTAL_HIP_RESET_ZERO5_COLOR": "1"}))
            fmap = mock("_get_hip_memops_func_map", return_value={1: "zero1"})
            mock("_get_memops_zero_spans", return_value=[(scratch, 4096)])
            mock("_read_array_desc", side_effect=lambda p, i: params[p][i])
            mock("_read_launch_bounds", return_value=SimpleNamespace(size=8))
            swap = mock("_set_kernel_node_info", return_value=True)
            st.enter_context(patch.dict(planner._RW_REGISTRY, {2: (tuple(range(6)), ()), 3: (writer_arrays, (0,))}))
            count = planner._plan_pass_reset_zero5_color(core, 0, 10, nodes, edges, kernels,
                                                         *planner._build_adj(edges), 1)
        self.assertEqual(count, core.wp_hip_graph_bypass_and_destroy_node.call_count)
        self.assertEqual(count, swap.call_count)
        return count, fmap.call_count

    def test_writer_order(self):
        self.assertEqual(self.run_chain([1, 3, 2, 1]), (1, 1))
        self.assertEqual(self.run_chain([1, 2, 3, 1]), (0, 1))
        self.assertEqual(self.run_chain([1, 2, 2, 1]), (0, 1))

    def test_descriptor_guards(self):
        self.assertEqual(self.run_chain([1, 3, 1]), (0, 0))
        # A missing or scalar second argument never appears in the array registry.
        self.assertEqual(self.run_chain([1, 3, 2, 1], writer_arrays=(0,)), (0, 1))
        self.assertEqual(self.run_chain([1, 2, 1], color_stride=8), (0, 1))
        self.assertEqual(self.run_chain([1, 2, 1], last_offset=4096 - 36), (0, 1))

    def test_refresh_after_mutations(self):
        node_sets = [[1, 2, 3], [1, 3], [3]]
        edge_sets = [[(1, 2), (2, 3)], [(1, 3)], []]
        core = Mock()
        with ExitStack() as st:
            def mock(name, **kw):
                return st.enter_context(patch.object(planner, name, **kw))

            st.enter_context(patch.dict(planner._LAST_PARENT_GRAPH, {123: (77, core)}))
            st.enter_context(patch.dict(planner.os.environ, {"WARP_HIP_GRAPH_PLANNER": "1"}))
            mock("_ensure_native_api", return_value=True)
            mock("_plan_pass15b_dead_buffer_pruning")
            mock("_get_graph_nodes", side_effect=node_sets)
            mock("_get_graph_edges", side_effect=edge_sets)
            mock("_inspect_kernel_node", side_effect=lambda c, n: (n, 1))
            mock("_plan_pass_reset_fill1", return_value=1)
            zero = mock("_plan_pass_reset_zero5_color", return_value=1)
            force = mock("_plan_pass2_zero_force_fusion")
            mock("_plan_pass8_rne_fusion")
            mock("_plan_pass12_cacc_fusion")
            planner._plan_root_graph_before_end(123)
        self.assertEqual(zero.call_args.args[3:6], ([1, 3], [(1, 3)], {1: 1, 3: 3}))
        self.assertEqual(force.call_args.args[4], {3: 3})
