# SPDX-License-Identifier: Apache-2.0

import unittest

from warp._src.codegen import _rewrite_local_bvh_query, _split_ray_stack


class TestHipBVHCursor(unittest.TestCase):
    def query(self, name):
        return (
            f"    wp::bvh_query_t {name};\n"
            f"    {name} = wp::bvh_query_ray(var_tree, var_o, var_d, var_root);\n"
            f"    var_23 = wp::bvh_query_ray_next({name}, var_index, var_distance);\n"
        )

    def test_independent_stacks(self):
        src = self.query("var_1") + self.query("var_10") + "// use(var_1);\n"
        out = _rewrite_local_bvh_query(src)
        for name in ("var_1", "var_10"):
            self.assertIn(f"wp::bvh_query_ray_cursor_t {name}{{}};", out)
            self.assertIn(f"wp::bvh_query_ray_init_packed({name},", out)
            self.assertIn(f"{name}.ray_stack_nodes = {name}_store.nodes;", out)
            self.assertIn(f"{name}.ray_stack_t = {name}_store.distances;", out)
        self.assertTrue(out.endswith("// use(var_1);\n"))

    def test_query_identity_required(self):
        src = self.query("var_1")
        for use in ("copy = var_1;", "f(var_1);", "ptr = &var_1;", "return var_1;", "var_1 = wp::bvh_query_ray(a);"):
            with self.subTest(use=use):
                out = _rewrite_local_bvh_query(src + use)
                self.assertNotIn("ray_cursor_t", out)
                self.assertIn("wp::bvh_query_local_t var_1;", out)
        self.assertNotIn("ray_cursor_t", _rewrite_local_bvh_query(src.replace("query_ray", "query_aabb")))

    def test_skipped_initialization(self):
        decl, init, advance = self.query("var_5").splitlines()
        out = _rewrite_local_bvh_query("\n".join([decl, "if (var_0) {", init, "}", advance, ""]))
        self.assertIn("wp::bvh_query_ray_cursor_t var_5{};", out)
        self.assertLess(out.index("var_5{};"), out.index("if (var_0)"))
        self.assertLess(out.index("if (var_0)"), out.index("var_5.ray_stack_nodes"))

    def test_shared_ray_owns_overflow(self):
        src = self.query("var_1")
        out = _split_ray_stack(src, local=False)
        self.assertIn("int var_1_tail[wp::bvh_query_short_ray_t::tail_size];", out)
        self.assertIn("var_1 = wp::bvh_query_short_ray(", out)
        self.assertIn("var_1.tail = var_1_tail;", out)
        for suffix in ("return var_1;", "call(var_1);", "var_2 = var_1;"):
            escaped = src + suffix
            self.assertEqual(_split_ray_stack(escaped, local=False), escaped)
