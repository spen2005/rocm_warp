# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from warp._src import hip_graph_planner as h


class TestConditional(unittest.TestCase):
    def setUp(self):
        self.destroyed = []
        self.kind = {1: 0, 2: 0, 3: 14, 4: 7}
        self.kernel = SimpleNamespace(func=11)
        self.core = SimpleNamespace(
            wp_hip_graph_node_get_type=lambda n: self.kind[n.value],
            wp_hip_graph_matches_loop_wait=lambda *args: args == (20, 2, 3, 99),
            wp_hip_graph_bypass_and_destroy_node=self.remove,
        )

    def remove(self, graph, node):
        self.destroyed.append(node.value)
        return 1

    def check(self, edges=((1, 2), (2, 3)), predicate=99, proof=h._ClearedWhile(1, 11, 99)):
        with (
            patch.object(h, "_get_graph_edges", return_value=edges),
            patch.object(h, "_inspect_kernel_node", return_value=(self.kernel, 1)),
        ):
            return h._remove_cleared_while(self.core, 10, 2, proof, predicate, 20)

    def test_while_removed(self):
        self.assertEqual(self.check(), 1)
        self.assertEqual(self.destroyed, [3, 2])

    def test_other_predicates(self):
        for v in (0, 98, 100):
            self.assertFalse(self.check(predicate=v))
        self.assertFalse(self.check(proof=h._ClearedWhile(1, 22, 99)))
        self.assertFalse(self.destroyed)

    def test_nonterminal(self):
        for edge in ((1, 4), (4, 2), (4, 3), (2, 4), (3, 4)):
            self.assertFalse(self.check(((1, 2), (2, 3), edge)))
        self.assertFalse(self.check(((1, 4), (4, 2), (2, 3))))
        self.assertFalse(self.destroyed)

    def test_bridge_and_markers(self):
        for node, kind in ((2, 3), (3, 6), (3, 0), (3, 7)):
            with patch.dict(self.kind, {node: kind}):
                self.assertFalse(self.check())
        self.core.wp_hip_graph_matches_loop_wait = lambda *args: False
        self.assertFalse(self.check())
        self.assertFalse(self.destroyed)

    def test_predicate_ownership(self):
        from warp._src.hip_persistent_solver import PersistentEllipticSolveArgs, PersistentSolveArgs

        for cls in (PersistentSolveArgs, PersistentEllipticSolveArgs):
            args = cls(nsolving=128, nworld=128)
            self.assertEqual(h._fused_solver_result(1, 11, args), h._ClearedWhile(1, 11, 128))
            for offset in range(4):
                args.done = 128 + offset
                self.assertEqual(h._fused_solver_result(1, 11, args), 2)
            args.done = 0
            args.nworld = 0
            self.assertEqual(h._fused_solver_result(1, 11, args), 2)

    def test_unrecognized_fill(self):
        node = SimpleNamespace(func=33, kernel_params=1)
        with (
            patch.object(h, "_get_hip_memops_func_map", return_value={33: "memop8"}),
            patch.object(h, "_read_param_ptr") as read,
        ):
            self.assertIsNone(h._get_memops_fill32_span(node))
            read.assert_not_called()

    def test_failed_graph_is_unusable(self):
        from warp._src.context import Graph, capture_launch, capture_resume

        graph = SimpleNamespace(_hip_planning_failed=True, device=SimpleNamespace(is_cpu=False))
        for operation in (Graph._check_native_export, capture_launch, capture_resume):
            with self.assertRaisesRegex(RuntimeError, "partially rewritten"):
                operation(graph)

    def test_failed_deletion(self):
        self.core.wp_hip_graph_bypass_and_destroy_node = lambda g, n: n.value == 3
        self.assertFalse(self.check())
        with self.assertRaises(RuntimeError):
            h._remove_solver_init(self.core, 10, [1, 3], 4)


if __name__ == "__main__":
    unittest.main()
