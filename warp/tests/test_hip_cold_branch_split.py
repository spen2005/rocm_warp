# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import warp as wp
from warp._src import hip_cold_branch_split as split


@wp.struct
class _State:
    table: wp.array(dtype=wp.int32)
    index: int


@wp.func
def _set_index(state: _State, value: int):
    state.index = value
    return value > 0, state


@wp.kernel
def _consume(states: wp.array(dtype=_State), output: wp.array(dtype=wp.int32)):
    k = wp.tid()
    cold, state = _set_index(states[k], k)
    if cold:
        output[k] = state.index


class TestHipColdGrid(unittest.TestCase):
    def test_filter_must_be_independent_of_physical_thread(self):
        body = [
            "var_0 = builtin_tid1d();",
            "var_5 = wp::range(var_0, var_1, var_2);",
            "// a comment mentioning var_0 and builtin_tid1d()",
            "var_11 = wp::address(var_data, var_10);",
        ]
        self.assertTrue(split._only_range_uses_tid(body, "var_0", 0, 1))
        for use in (
            "var_9 = wp::copy(var_0);",
            "var_9 = builtin_tid1d();",
            "get_pair(var_0, var_9, var_10);",
            "var_9 = (var_0 >= var_3);",
        ):
            with self.subTest(use=use):
                self.assertFalse(split._only_range_uses_tid([body[0], use, *body[1:]], "var_0", 0, 2))
                self.assertFalse(split._only_range_uses_tid([*body, use], "var_0", 0, 1))


class TestHipColdCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        options = _consume.module.options | {
            "block_dim": 32,
            "output_arch": "gfx1201",
            "hip_coalesce_local_fp32": True,
            "enable_backward": False,
        }
        _consume.module._run_codegen(options, is_cpu=False)

    def record(self):
        adj = _consume.adj
        lines = adj.blocks[0].body_forward
        cold = next(i for i, line in enumerate(lines) if split._IF_VAR_RE.fullmatch(line.strip()))
        cond = split._IF_VAR_RE.fullmatch(lines[cold].strip())[1]
        # The code-size threshold selects expensive producers. Exercise the transform with
        # a small producer whose fields and return paths can be checked directly.
        return split._cold_record(adj, cold, split._find_matching_brace(lines, cold), cond, {_set_index: 500}, {})

    def test_numeric_field_checkpoint(self):
        record = self.record()
        self.assertIsNotNone(record)
        cut, words, save, restore = record
        call = split._VOID_CALL_RE.fullmatch(_consume.adj.blocks[0].body_forward[cut].strip())
        state_in, _, _, state_out = split._split_call_args(call[2])
        self.assertIn(f"{state_out} = {state_in};", restore)
        self.assertEqual(words, 1)
        self.assertTrue(any(".index" in line for line in save))
        self.assertTrue(any(".index" in line for line in restore))
        self.assertFalse(any(".table" in line for line in save + restore))

    def test_reject_aliased_input_and_output(self):
        block = _consume.adj.blocks[0]
        body = block.body_forward.copy()
        i = next(i for i, line in enumerate(body) if line.startswith(_set_index.native_func + "("))
        call = split._VOID_CALL_RE.fullmatch(body[i])
        args = split._split_call_args(call[2])
        args[-1] = args[0]
        body[i] = f"{call[1]}({', '.join(args)});"
        with patch.object(block, "body_forward", body):
            self.assertIsNone(self.record())

    def test_opaque_or_indirect_write(self):
        body = _set_index.adj.blocks[0].body_forward
        for statement in (
            "external::mutate(var_0);",
            "wp::opaque<float>(var_0);",
            "*var_0 = var_1;",
            "var_0 = &((var_state).index);",
            "var_state.table = var_other;",
        ):
            with (
                self.subTest(statement=statement),
                patch.object(_set_index.adj.blocks[0], "body_forward", [statement, *body]),
            ):
                self.assertIsNone(self.record())

    def test_missing_provenance_or_reference_input(self):
        for attr, value in (("hip_scalar_calls", None), ("hip_scalar_calls", {None}), ("ref_params", {"state": True})):
            with self.subTest(attr=attr, value=value), patch.object(_set_index.adj, attr, value):
                self.assertIsNone(self.record())


class TestHipOutlinedTail(unittest.TestCase):
    def test_earlier_alias_prevents_projection(self):
        lines = ["var_1 = wp::mul(var_10, var_23);"]
        self.assertTrue(split._isolated_projection(lines, "var_1", "var_2"))
        for name in ("var_1", "var_2"):
            escaped = [*lines, f"var_4 = wp::index({name}, var_5);"]
            self.assertFalse(split._isolated_projection(escaped, "var_1", "var_2"))

    def test_aggregate_outputs(self):
        inputs = ["int x", "wp::vec_t<3, wp::float32> & ret_0", "wp::mat_t<3, 3, wp::float32> & ret_1"]
        args = ["x", "_tail_ret_0", "_tail_ret_1"]
        stores = ["ret_0 = var_1;", "ret_1 = var_2;"]
        lines = ["if (x) {", *stores, "return;", "}", *stores, "return;"]
        name, decl, params, values, body, copies = split._aggregate_tail_returns("test", inputs, args, lines)
        self.assertEqual(name, "test_result")
        self.assertIn("wp::mat_t<3, 3, wp::float32> ret_1;", decl)
        self.assertEqual((params, values), (["int x"], ["x"]))
        self.assertEqual(body.count("return test_result{var_1, var_2};"), 2)
        self.assertEqual(copies, ["    ret_0 = _tail_result.ret_0;", "    ret_1 = _tail_result.ret_1;"])
        for invalid in ([], ["return;"], stores, stores[::-1], stores[:1], [stores[0], "foo();", stores[1]],
                        ["use(ret_0);", *stores], ["ret_0 = compute();", stores[1]]):
            with self.subTest(invalid=invalid):
                self.assertIsNone(split._aggregate_tail_returns("test", inputs, args, [*invalid, "return;"] if invalid != stores else stores))


if __name__ == "__main__":
    unittest.main()
