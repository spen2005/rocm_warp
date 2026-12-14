# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestHipLaunch(unittest.TestCase):
    def test_large_scalar_2d_block_size(self):
        # Build a call tree large enough to select the scalar 2D workgroup
        # optimization. Warp reads the function definitions from the source file.
        for read in ("none", "nested", "direct"):
            with self.subTest(read=read), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / f"hip_launch_{read}.py"
                source = ["import warp as wp"]
                for index in range(41):
                    value = f"f{index - 1}(x)" if index else "x"
                    if not index and read == "nested":
                        value = "x + wp.block_dim()"
                    source.append(f"@wp.func\ndef f{index}(x: int):\n    return {value} + 1")
                source.extend(
                    [
                        "@wp.kernel(enable_backward=False, grid_stride=False)",
                        "def check(a: wp.array2d(dtype=wp.int32)):",
                        "    i, j = wp.tid()",
                        "    x = i + j",
                    ]
                )
                if read == "direct":
                    source.append("    x = x + wp.block_dim()")
                source.extend(["    x = f40(x)"] * 240)
                source.append("    a[i, j] = x")
                path.write_text("\n".join(source) + "\n", encoding="utf-8")
                spec = importlib.util.spec_from_file_location(path.stem, path)
                module = importlib.util.module_from_spec(spec)
                with patch.dict(sys.modules, {path.stem: module}):
                    spec.loader.exec_module(module)
                    kernel_module = module.check.module
                    options = kernel_module.options | {
                        "mode": "release",
                        "block_dim": 256,
                        "output_arch": "gfx1201",
                        "hip_coalesce_local_fp32": True,
                        "enable_backward": False,
                    }
                    _, _, meta, *_ = kernel_module._run_codegen(options, is_cpu=False)
                    self.assertEqual(any(key.endswith("_bd_agnostic") for key in meta), read == "none")
