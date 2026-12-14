# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import warp as wp
from warp._src import hip_graph_planner as planner
from warp._src import hip_tendon_wave as tendon


class Arg:
    def __init__(self, label, ndim=2):
        self.name = label
        self.type = wp.array(dtype=wp.float32, ndim=ndim)

    def emit(self):
        return self.name


class TestHipRowLdsPair(unittest.TestCase):
    def test_only_adjacent_registered_siblings(self):
        nodes = {1: SimpleNamespace(func=11), 2: SimpleNamespace(func=12)}
        regs = {i: {"compact_pair_source": ("source",)} for i in (11, 12)}
        with patch.dict(planner._ROW_LDS_ATOMIC_REGISTRY, regs, clear=True):
            def match(mode="auto", fwd=None, rev=None):
                return planner._compact_pair_successor(
                    1, mode, nodes, {1: [2]} if fwd is None else fwd, {2: [1]} if rev is None else rev
                )

            self.assertIs(match(), nodes[2])
            self.assertIsNone(match("0"))
            self.assertIsNone(match(fwd={1: [3], 3: [2]}))
            self.assertIsNone(match(fwd={1: [2, 3]}))
            self.assertIsNone(match(rev={2: [1, 3]}))
            del planner._ROW_LDS_ATOMIC_REGISTRY[12]
            self.assertIsNone(match())

    def test_direct_access_proof(self):
        adj = SimpleNamespace(args=[Arg("var_in"), Arg("var_out")])
        body = (
            "var_3 = wp::address(var_in, var_0, var_1);\n"
            "var_5 = wp::load(var_3, var_in, var_4);\n"
            "wp::array_store(var_out, var_0, var_1, var_5);"
        )

        def layout(source):
            return tendon._compact_pair_layout(adj, source, (), {}, "var_0", "var_1", (), "var_in")

        self.assertEqual(layout(body)["outputs"], [1])
        self.assertIsNone(layout(body + "\n*var_3 = var_5;"))
        self.assertIsNone(layout(body + "\nopaque(var_in);"))
        self.assertIsNone(layout(body.replace("var_out, var_0, var_1", "var_out, var_1, var_0")))

    def test_disjoint_local_storage_and_capacity(self):
        pair = {"layouts": [(0, 2, 4, True), (1, 2, 4, True)], "ro": 0, "outputs": []}
        meta = {"pair": pair, "arg_decls": ["wp::array_t<float> var_ro", "wp::array_t<float> var_dst"],
                "target_indices": [1]}
        meta2 = dict(meta)
        descs = {}
        bounds = SimpleNamespace(shape=(7, 157))
        producers = [(SimpleNamespace(func=f, kernel_params=f), bounds) for f in (10, 20)]
        for f in (10, 20):
            for i, ptr in enumerate((0x10000, 0x40000)):
                descs[f, i] = SimpleNamespace(
                    ndim=2, shape=(7, 400), strides=(1600, 4), data=ptr, flags=planner.ARRAY_FLAG_HIP_LOCAL_ALLOCATION
                )

        with patch.object(planner, "_read_array_desc", side_effect=lambda k, i: descs[k, i]), patch.dict(
            planner._RW_REGISTRY, {10: ((0, 1), (1,)), 20: ((0, 1), (1,))}
        ):
            def match():
                return planner._compact_pair_slice_words(-1, (meta, meta2), producers)

            self.assertTrue(match())
            for field, value in (("data", 0x40000), ("flags", 0), ("strides", (1604, 4))):
                with self.subTest(field=field), patch.object(descs[20, 0], field, value):
                    self.assertFalse(match())
            for d in descs.values():
                d.shape = (7, 900)
                d.strides = (3600, 4)
            self.assertEqual(match(), 2816)
            for d in descs.values():
                d.shape = (7, 1500)
                d.strides = (6000, 4)
            self.assertFalse(match())
