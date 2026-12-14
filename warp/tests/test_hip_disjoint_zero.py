# SPDX-License-Identifier: Apache-2.0

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from warp._src import context, hip_graph_planner as planner


class TestDisjointZero(unittest.TestCase):
    def test_checked_layout_and_provenance(self):
        base, fill = 0x1000, 0x2000
        view = SimpleNamespace(data=base, ndim=2, shape=(10, 4), strides=(16, 4), flags=0)
        owners = {base: (base, 160, lambda: view), fill: (fill, 1024, lambda: view)}
        node = SimpleNamespace(func=1, kernel_params=5)
        with patch.dict(planner._RW_REGISTRY, {1: ((0,), ())}), \
             patch.object(planner, "_read_array_desc", return_value=view) as read:
            def match(start=fill, size=128):
                return planner._disjoint_zero_layout_ok(owners, node, [(0, 2, 4)], start, size)

            self.assertTrue(match())
            self.assertFalse(match(base))
            self.assertFalse(match(fill, 2048))
            self.assertFalse(match(fill + 16))
            with patch.dict(owners, {base: (base, 160, lambda: None)}):
                self.assertFalse(match())
            with patch.object(view, "strides", (32, 4)):
                self.assertFalse(match())
            with patch.dict(planner._RW_REGISTRY, {1: ((1,), ())}):
                read.reset_mock()
                self.assertFalse(match())
                read.assert_not_called()

    def test_only_active_capture_on_ending_stream(self):
        core = Mock()
        rt = SimpleNamespace(core=core)
        records = (17, 42, {}, {123: {}})
        with patch.object(planner, "_get_capturing_hip_graph", return_value=91) as find, \
             patch.object(planner, "_ensure_native_api", return_value=False):
            core.wp_cuda_stream_is_capturing.return_value = True
            core.wp_cuda_stream_get_capture_id.return_value = 17
            planner._finish_disjoint_zero(records, None, SimpleNamespace(cuda_stream=11), rt)
            find.assert_not_called()
            core.wp_cuda_stream_get_capture_id.return_value = 18
            planner._finish_disjoint_zero(records, None, SimpleNamespace(cuda_stream=42), rt)
            find.assert_not_called()
            core.wp_cuda_stream_get_capture_id.return_value = 17
            planner._finish_disjoint_zero(records, None, SimpleNamespace(cuda_stream=42), rt)
            find.assert_called_once_with(42)

    def test_overlap_disables_both_captures(self):
        dev = SimpleNamespace(is_hip=True, captures={}, arch_str="gfx1201")
        a, b = Mock(cuda_stream=11), Mock(cuda_stream=12)
        first = SimpleNamespace(_hip_linearize_enabled=True, apic=False)
        second = SimpleNamespace(_hip_linearize_enabled=True, apic=False)
        with patch.object(context, "runtime", SimpleNamespace(captures={})), \
             patch.dict(context.os.environ, {"WARP_EXPERIMENTAL_HIP_DISJOINT_ZERO": "1", "WARP_HIP_GRAPH_PLANNER": "1"}):
            context._register_capture(dev, a, first, 13)
            self.assertEqual(first._hip_disjoint_zero[:2], (13, 11))
            context._register_capture(dev, b, second, 14)
            self.assertIsNone(first._hip_disjoint_zero)
            self.assertIsNone(second._hip_disjoint_zero)

    def test_source_preserves_other_entries_and_preprocessor_scope(self):
        header = 'extern "C" __launch_bounds__(256) __global__ void '
        tail = "\n    const size_t _idx = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;\n}\n"
        src = header + "other(int x) {}\n#ifdef SOME_FLAG\n" + header + "f(int x)\n{" + tail + "#endif\n"
        result = planner._disjoint_zero_source(src, "f")
        self.assertTrue(result.startswith(src[:src.index(header + "f(")]))
        self.assertTrue(result.endswith(tail + "#endif\n"))
        self.assertIsNone(planner._disjoint_zero_source(src.replace("threadIdx.x;", "gridDim.x;"), "f"))

    def test_resident_certificate_requires_native_capture_id(self):
        record = (17, 42, {}, {})
        table = {}
        graph = SimpleNamespace(_hip_disjoint_zero=record, _hip_element_resident=table)
        device = SimpleNamespace(context=91, captures={42: graph}, is_cuda=True, is_mempool_supported=True)
        rt = SimpleNamespace(is_hip=True, core=Mock())
        allocator = context.CudaMempoolAllocator(device)
        with patch.object(context, "runtime", rt), patch.object(context.warp.config, "hip_graph_resident_arrays", True), \
             patch.object(context, "_set_alloc_tag_if_tracking"):
            for native_id in (0, 18, 17):
                def allocate(ctx, size, out):
                    ctypes.cast(out, ctypes.POINTER(ctypes.c_uint64))[0] = native_id
                    return 4096
                rt.core.wp_alloc_graph_resident_array_ex.side_effect = allocate
                self.assertEqual(allocator.allocate(64), 4096)
                self.assertEqual(table, {4096: 64} if native_id == 17 else {})

    def test_resident_allocator_capture_ended_before_snapshot(self):
        class EndingCapture(dict):
            def values(self):
                self.clear()
                return super().values()

        rt = SimpleNamespace(is_hip=True, core=Mock())
        rt.core.wp_alloc_graph_resident_array.return_value = 4096
        device = SimpleNamespace(context=91, captures=EndingCapture({42: object()}), is_cuda=True, is_mempool_supported=True)
        with patch.object(context, "runtime", rt), patch.object(context.warp.config, "hip_graph_resident_arrays", True), \
             patch.object(context, "_set_alloc_tag_if_tracking"):
            self.assertEqual(context.CudaMempoolAllocator(device).allocate(64), 4096)
            rt.core.wp_alloc_graph_resident_array.assert_called_once_with(91, 64)

    def test_expired_owner_requires_exact_native_extent(self):
        base = 4096
        view = SimpleNamespace(data=base + 4, ndim=1, shape=(15,), strides=(4,))
        owners = {view.data: (base, 64, lambda: None)}
        node = SimpleNamespace(func=1, kernel_params=5, block=(32, 1, 1), grid=(1, 1, 1))
        bounds = SimpleNamespace(size=15, shape=(15,), coord_mult=1)
        with patch.dict(planner._RW_REGISTRY, {1: ((0,), ())}), \
             patch.object(planner, "_read_launch_bounds", return_value=bounds), \
             patch.object(planner, "_read_array_desc", return_value=view):
            def match(table):
                return planner._element_zero_targets(owners, node, [(0, 1, 4)], [(view.data, 60)], table)
            self.assertEqual(match({base: 64}), ((0, 4),))
            for table in (None, {}, {base: 60}, {view.data: 64}):
                self.assertIsNone(match(table))

    def test_mixed_element_clear_requires_exact_disjoint_ownership(self):
        n = 17
        src, out, extra = 0x1000, 0x2000, 0x3000
        local = (src, 24 * n)
        word = (extra, 4 * n)
        views = [SimpleNamespace(data=p, ndim=1, shape=(n,), strides=(sz,)) for p, sz in ((src, 24), (out, 4))]
        owners = {p: (p, sz, lambda: None) for p, sz in (local, (out, 4 * n), word)}
        resident = {p: owner[1] for p, owner in owners.items()}
        node = SimpleNamespace(func=1, kernel_params=5, block=(32, 1, 1), grid=(1, 1, 1))
        bounds = SimpleNamespace(size=n, shape=(n,), coord_mult=1)
        with patch.dict(planner._RW_REGISTRY, {1: ((0, 1), (1,))}), \
             patch.object(planner, "_read_launch_bounds", return_value=bounds), \
             patch.object(planner, "_read_array_desc", side_effect=lambda params, i: views[i]):
            def match(spans, allow=True):
                return planner._element_zero_layout(owners, node, [(0, 1, 24), (1, 1, 4)], spans, resident, allow)

            for spans in ((local, word), (word, local)):
                self.assertEqual(match(spans), (((0, 24),), extra))
                self.assertIsNone(match(spans, False))
            for wrong in ((out, 4 * n), (src + 16, 4 * n), (extra + 4, 4 * n),
                          (extra, 4 * n - 4), (extra + 256, 4 * n), local):
                self.assertIsNone(match((local, wrong)))
            with patch.dict(resident, {extra: 4 * n + 4}):
                self.assertIsNone(match((local, word)))
            with patch.dict(owners, {extra: (extra, 4 * n + 4, lambda: object())}):
                self.assertIsNone(match((local, word)))

    def test_element_zero_rejects_escaping_array_condition(self):
        source = """extern "C" __launch_bounds__(256) __global__ void f(
    wp::launch_bounds_t<1> dim,
    wp::array_t<wp::float32> var_input)
{
    const size_t _idx = static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
    if (_idx >= dim.size) return;
    wp::float32 var_4;
    // forward
    var_0 = builtin_tid1d();
    var_1 = wp::address(var_input, var_0);
    var_2 = wp::load(var_1, var_input, var_9);
    var_3 = wp::copy(var_input);
    var_4 = wp::where(var_3, var_2, var_2);
}
"""
        def candidate(text):
            return planner._element_zero_source(text, "f", ((0, 4),))

        self.assertIsNotNone(candidate(source))
        early = source.replace("    var_3 = wp::copy", "    if (var_2) { return; }\n    var_3 = wp::copy")
        mixed = planner._element_zero_source(early, "f", ((0, 4),), True)
        self.assertEqual(mixed.count("wp_clear_word"), 2)
        self.assertLess(mixed.index("if (_idx >= dim.size) return"), mixed.index("[&]()"))
        self.assertLess(mixed.index("if (var_2) { return; }"), mixed.index("}();"))
        self.assertEqual(mixed[mixed.index("}();"):].count("__builtin_memset("), 2)
        escaped = source.replace("var_3, var_2, var_2", "var_3, var_3, var_3")
        self.assertIsNone(candidate(escaped))
        self.assertIsNone(candidate(source.replace("wp::float32 var_4;", "wp::array_t<float> var_4;")))

    def test_fill_blocks_cover_every_word_once(self):
        for block in (1, 32, 64, 256):
            for words in (512, 513, 514, 515, 1025, 140001):
                size = words * 4
                extra = min(128, (size + block * 16 - 1) // (block * 16))
                seen = bytearray(words)
                for i in range(extra * block):
                    for j in range(i, words // 4, extra * block):
                        for k in range(4):
                            seen[4 * j + k] += 1
                    if i < words % 4:
                        seen[(words // 4) * 4 + i] += 1
                self.assertEqual(seen, bytes([1]) * words)
