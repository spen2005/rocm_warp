# SPDX-License-Identifier: Apache-2.0

import itertools
import math
import threading
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import warp as wp
from warp._src import context


def _view(ptr, shape):
    strides = tuple(4 * math.prod(shape[i + 1 :]) for i in range(len(shape)))
    return SimpleNamespace(ptr=ptr, shape=shape, strides=strides, dtype=wp.float32, is_contiguous=True)


class TestHipIKFusion(unittest.TestCase):
    rows = 5

    def setUp(self):
        self.device = object()
        self.stream = SimpleNamespace(cuda_stream=1)
        self.bounds = SimpleNamespace(shape=(self.rows,), size=self.rows)

    def _dispatch(self, role, args, bounds=None):
        return context._try_hip_pair_fuse_launch(
            self.device, self.stream, None, SimpleNamespace(hip_pair_fuse_role=role), bounds or self.bounds,
            args, None, 256, 0, None,
        )

    @contextmanager
    def _residual_chain(self, position=0, rotation=3, limits=((6, 2), (8, 3))):
        columns = 6 + sum(width for _, width in limits)
        residual = _view(0x10000, (self.rows, columns))
        body = _view(0x20000, (self.rows,))
        mapping = _view(0x30000, (self.rows,))
        with (
            patch.object(context, "_hip_pending_chain", []),
            patch.object(context, "_hip_zero_pending_count", 0),
            patch.object(context, "_flush_hip_pending_launch"),
        ):
            self.assertTrue(self._dispatch("ik_pos_res", [body, None, None, None, position, 1, mapping, residual]))
            self.assertTrue(self._dispatch("ik_rot_res", [body, None, None, None, False, rotation, 1, mapping, residual]))
            for start, width in limits:
                bounds = SimpleNamespace(size=self.rows * width, shape=(self.rows, width))
                args = [None, None, None, None, width, 1, start, residual]
                self.assertTrue(self._dispatch("ik_limit_res", args, bounds))
            yield residual

    def test_cost_reduction_order(self):
        costs = _view(0x40000, (self.rows,))
        cases = (
            (0, 3, (), 6, True),
            (0, 3, ((6, 2), (8, 3)), 11, True),
            (3, 0, (), 6, False),
            (0, 3, ((9, 2), (6, 3)), 11, False),
            (0, 3, ((7, 2),), 8, False),
            (0, 3, ((6, 2),), 7, False),
        )
        for position, rotation, limits, count, expected in cases:
            with self.subTest(position=position, limits=limits, count=count):
                with self._residual_chain(position, rotation, limits) as residual:
                    self.assertEqual(self._dispatch("ik_compute_costs", [residual, count, costs]), expected)

    @contextmanager
    def _update_chain(self):
        costs = _view(0x40000, (self.rows,))
        current_cost = _view(0x50000, (self.rows,))
        accepted = _view(0x60000, (self.rows,))
        with self._residual_chain() as residual:
            nres = residual.shape[1]
            self.assertTrue(self._dispatch("ik_compute_costs", [residual, nres, costs]))
            self.assertTrue(self._dispatch("ik_accept_reject", [current_cost, costs, None, 0.5, accepted]))
            coords = _view(0x70000, (self.rows, 4))
            dest = _view(0x80000, coords.shape)
            target_residual = _view(0x90000, residual.shape)
            yield [coords, residual, costs, accepted, 4, nres, 1.1, 0.1, 4.0, dest, target_residual, current_cost, None]

    def test_update_extents(self):
        for count in (-1, 0, 3, 4, 5):
            with self.subTest(count=count), self._update_chain() as args:
                args[4] = count
                self.assertEqual(self._dispatch("ik_update_lm_state", args), 0 <= count <= 4)
        for slot, shape in ((0, (4, 4)), (9, (5, 5)), (1, (5, 12)), (10, (5, 12))):
            with self.subTest(slot=slot), self._update_chain() as args:
                args[slot] = _view(args[slot].ptr, shape)
                if slot == 0:
                    args[9] = _view(args[9].ptr, shape)
                if slot == 1:
                    args[10] = _view(args[10].ptr, shape)
                self.assertFalse(self._dispatch("ik_update_lm_state", args))

    def test_update_copy_ranges(self):
        for i, j in itertools.combinations((0, 1, 9, 10), 2):
            with self.subTest(overlap=(i, j)), self._update_chain() as args:
                # Keep the producer's residual pointer intact while overlapping the two views.
                dst, src = (i, j) if j == 1 else (j, i)
                args[dst] = _view(args[src].ptr + 4, args[dst].shape)
                self.assertFalse(self._dispatch("ik_update_lm_state", args))
        for slot in (0, 1, 9, 10):
            with self.subTest(null=slot), self._update_chain() as args:
                args[slot].ptr = 0
                self.assertFalse(self._dispatch("ik_update_lm_state", args))
        with self._update_chain() as args:
            args[9] = _view(args[0].ptr + self.rows * args[0].strides[0], args[9].shape)
            self.assertTrue(self._dispatch("ik_update_lm_state", args))

    def test_residual_zero_dispatch(self):
        residual = _view(0x10000, (self.rows, 8))
        mapping = _view(0x20000, (self.rows,))
        target = _view(0x30000, (self.rows, 3))
        cost = _view(0x40000, (self.rows,))
        size = self.rows * 8 * 4
        for case in ("full", "concurrent", "input_alias", "cost_alias", "partial_rows", "partial_columns", "partial_fill", "no_cost", "single"):
            with self.subTest(case=case):
                calls = []
                self.device = SimpleNamespace(context=7, _hip_zero_pending={})
                stream = self.stream.cuda_stream
                rows = self.rows - (case == "partial_rows")
                bounds = SimpleNamespace(shape=(rows,), size=rows)
                pos_target = _view(residual.ptr + 4, target.shape) if case == "input_alias" else target
                cost_target = _view(residual.ptr + 4, cost.shape) if case == "cost_alias" else cost
                pos_args = [target, pos_target, 0, None, 0, 1, mapping, residual]
                hooks = SimpleNamespace(hip_pair_fuse_role="ik_pos_res", hip_nogs_forward=1, forward=2,
                                        cluster_dim=1, forward_smem_bytes=0)
                core = SimpleNamespace(
                    wp_memset_device=lambda _ctx, _ptr, _val, _size, st: calls.append(("fill", st)),
                    wp_cuda_launch_kernel=lambda *args: calls.append(("single", args[-2])),
                )
                pending_fill = (residual.ptr, 0, size - 4 if case == "partial_fill" else size, 0)
                self.device._hip_zero_pending[stream] = [pending_fill]
                with (
                    patch.object(context, "runtime", SimpleNamespace(core=core)),
                    patch.object(context, "_hip_pending_chain", []),
                    patch.object(context, "_hip_zero_pending_count", 1),
                    patch.object(context, "_emit_hip_pos_rot_res_chain",
                                 side_effect=lambda chain, zero_skipped: calls.append(("residual", zero_skipped))),
                ):
                    self.assertTrue(context._try_hip_pair_fuse_launch(
                        self.device, self.stream, None, hooks, bounds, pos_args, None, 256, 0, None,
                    ))
                    self.assertEqual(calls, [("fill", stream)] if case == "partial_fill" else [])
                    if case != "single":
                        self.assertTrue(self._dispatch("ik_rot_res", [target, target, 0, None, False, 3, 1, mapping, residual], bounds))
                        width = 1 if case == "partial_columns" else 2
                        lim_bounds = SimpleNamespace(shape=(rows, width), size=rows * width)
                        self.assertTrue(self._dispatch("ik_limit_res", [None, None, None, None, width, 1, 6, residual], lim_bounds))
                        if case != "no_cost":
                            self.assertTrue(self._dispatch("ik_compute_costs", [residual, 6 + width, cost_target], bounds))
                    # A flush requested on a different stream still honors the original fill's stream and order.
                    other = SimpleNamespace(cuda_stream=stream + 1)
                    if case == "concurrent":
                        started = threading.Event()
                        finished = threading.Event()

                        def flush():
                            started.set()
                            context._flush_hip_zero_batch(self.device, self.stream)
                            finished.set()

                        thread = threading.Thread(target=flush)
                        check = context._hip_residual_chain_covers_zero

                        def concurrent_check(chain):
                            thread.start()
                            self.assertTrue(started.wait(2))
                            self.assertFalse(finished.wait(0.05))
                            return check(chain)

                        with patch.object(context, "_hip_residual_chain_covers_zero", concurrent_check):
                            context._flush_hip_zero_batch(self.device, other)
                        thread.join(2)
                        self.assertTrue(finished.is_set())
                    else:
                        context._flush_hip_zero_batch(self.device, other)
                    if case in ("full", "concurrent"):
                        self.assertEqual(calls, [("residual", True)])
                    else:
                        last = ("single", stream) if case == "single" else ("residual", False)
                        self.assertEqual(calls, [("fill", stream), last])
                    self.assertEqual(context._hip_zero_pending_count, 0)
                    self.assertEqual(self.device._hip_zero_pending, {})
