# SPDX-License-Identifier: Apache-2.0

import unittest

import warp as wp
from warp._src import hip_graph_planner as planner


@wp.kernel(enable_backward=False)
def _copy_matrix(aux: wp.array[int], a: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float], d: wp.array2d[float]):
    i, j = wp.tid()
    if wp.static(True):
        out[i, j] = a[i, j]
    else:
        out[i, j] = b[i, j]


@wp.kernel(enable_backward=False)
def _diagonal(aux: wp.array[int], a: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float], d: wp.array2d[float]):
    i, i = wp.tid()
    out[i, i] = a[i, i]


@wp.kernel(enable_backward=False)
def _conditional(aux: wp.array[int], a: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float], d: wp.array2d[float]):
    i, j = wp.tid()
    if aux[i] > 0:
        out[i, j] = a[i, j]
    else:
        out[i, j] = b[i, j]


class TestSmallSolve(unittest.TestCase):
    def test_exact_copy(self):
        module = _copy_matrix.module
        options = dict(module.options, output_arch="gfx1201", mode="release", block_dim=256, enable_backward=False)
        module._run_codegen(options, False)
        self.assertTrue(planner._is_indexed_matrix_copy(_copy_matrix.adj, 1, 3))
        self.assertFalse(planner._is_indexed_matrix_copy(_copy_matrix.adj, 2, 3))
        self.assertFalse(planner._is_indexed_matrix_copy(_diagonal.adj, 1, 3))
        self.assertFalse(planner._is_indexed_matrix_copy(_conditional.adj, 1, 3))

    def test_registration_reuse(self):
        from unittest.mock import patch

        class Owner:
            pass

        owner = Owner()
        addr = 0xBADD
        tags = [3, planner._RW_TAG_SOLVE_INIT_DOF_DENSE, 1, 6]
        with patch.dict(planner._RW_REGISTRY), patch.dict(planner._DENSE_COPY_OWNERS):
            planner.register_kernel_rw(addr, range(5), tags, copy_owner=owner)
            self.assertIs(planner._DENSE_COPY_OWNERS[addr], owner)
            planner.register_kernel_rw(addr, [1], [1])
            self.assertNotIn(addr, planner._DENSE_COPY_OWNERS)
            planner.register_kernel_rw(addr, range(5), tags, copy_owner=owner)
            del owner
            self.assertNotIn(addr, planner._DENSE_COPY_OWNERS)

    def test_subwave_guards(self):
        from warp._src.hip_persistent_solver import _emit_persistent_solver_cu

        options = dict(
            tile_size=8, nv_const=8, ls_iterations=8, upper=True, skip_noflip=False,
            st_sat=0, st_quad=1, st_lneg=2, st_lpos=3, is_sparse=False,
            fuse_init=True, rc_cap=8, always_rc=True, subwave_size=8,
        )
        name, source = _emit_persistent_solver_cu(**options)
        self.assertIn("_sw8", name)
        self.assertIn("constexpr int kWorldsPerWg = 16;", source)
        for key, value in (("rc_cap", 16), ("is_sparse", True), ("fuse_init", False),
                           ("always_rc", False), ("nv_const", 9), ("tile_size", 16), ("subwave_size", 4)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _emit_persistent_solver_cu(**(options | {key: value}))
