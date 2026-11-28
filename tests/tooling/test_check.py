"""Exercise verifier decisions with isolated compile databases."""

import json
import os
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
CHECK = runpy.run_path(str(ROOT / "scripts/check.py"))


class CompileDatabaseTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.build = Path(temporary.name).resolve()
        self.source = ROOT / "tests/profile/native_cuda_safety_test.cu"
        self.toolkit = self.build / "CUDA toolkit"
        self.nvcc = self.toolkit / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        host = self.build / ("cl.exe" if os.name == "nt" else "g++-13")
        self.arguments = [
            str(self.nvcc),
            f"-ccbin={host}",
            "-std=c++20",
            "--generate-code=arch=compute_75,code=[sm_75]",
            "--generate-code=arch=compute_75,code=[compute_75]",
            "-x",
            "cu",
            "-c",
            str(self.source),
            "-o",
            "safety.o",
        ]
        if os.name == "nt":
            self.arguments.append("-Xcompiler=/EHsc,/MD")
        self.host = host

    def write_database(self):
        entries = [{"directory": str(self.build), "file": str(self.source), "arguments": self.arguments}]
        (self.build / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")

    def translate(self):
        self.write_database()
        (entry,) = CHECK["compilation_entries"](self.build)
        return CHECK["cuda_frontend_arguments"](ROOT, entry)

    def test_explicit_nvcc_path(self):
        compiler, host, flags = self.translate()
        self.assertEqual(compiler, self.nvcc)
        self.assertEqual(host, self.host)
        self.assertIn(f"--cuda-path={self.toolkit}", flags)
        self.assertIn("--cuda-gpu-arch=sm_75", flags)

    def test_bare_nvcc_fabricates_toolkit_path(self):
        self.arguments[0] = self.nvcc.name
        compiler, _, flags = self.translate()
        self.assertEqual(compiler, self.build / self.nvcc.name)
        self.assertIn(f"--cuda-path={self.build.parent}", flags)
        self.assertNotIn(f"--cuda-path={self.toolkit}", flags)

    def test_unsupported_nvcc_option(self):
        self.arguments.append("--use_fast_math")
        with self.assertRaisesRegex(ValueError, "unsupported NVCC option --use_fast_math"):
            self.translate()

    def test_missing_virtual_architecture(self):
        self.arguments.remove("--generate-code=arch=compute_75,code=[compute_75]")
        with self.assertRaisesRegex(ValueError, "requires the qualified sm_75/compute_75 architecture pair"):
            self.translate()

    def test_requested_source_absent(self):
        self.write_database()
        check_tidy = CHECK["check_tidy"]
        args = SimpleNamespace(
            build_dir=self.build, clang_tidy="clang-tidy", files=[str(ROOT / "native/ofx_exports.cpp")]
        )
        with patch.dict(check_tidy.__globals__, pinned=lambda tool, *_: tool, run=lambda *_: None):
            with self.assertRaisesRegex(ValueError, r"files absent .*native/ofx_exports\.cpp"):
                check_tidy(args)
