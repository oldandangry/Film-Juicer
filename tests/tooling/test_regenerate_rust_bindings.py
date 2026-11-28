"""Check the independent binding toolchain admissions."""

import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

ROOT = Path(__file__).resolve().parents[2]
BINDINGS = runpy.run_path(str(ROOT / "scripts/regenerate-rust-bindings.py"))
CHECK_VERSION = BINDINGS["check_clang_version"]


class BindingVersionTests(unittest.TestCase):
    def test_executable_patch_with_vendor_prefix(self):
        CHECK_VERSION("Clang executable", "Ubuntu clang version 22.1.8 (vendor)\nTarget: x86_64-pc-linux-gnu\n")

    def test_installed_directory_does_not_count_as_a_second_banner(self):
        CHECK_VERSION(
            "Clang executable",
            "Ubuntu clang version 22.1.8 (vendor)\n"
            "Target: x86_64-pc-linux-gnu\n"
            "Thread model: posix\n"
            "InstalledDir: /tmp/tool/clang version\n",
        )

    def test_installed_directory_cannot_supply_a_missing_banner(self):
        with self.assertRaisesRegex(RuntimeError, "expected Clang executable major 22"):
            CHECK_VERSION("Clang executable", "LLVM version 22.1.3\nInstalledDir: /opt/clang version 22.1.3")

    def test_loaded_library_patch_at_end_of_text(self):
        CHECK_VERSION("loaded libclang", "clang version 22.1.3")

    def test_executable_wrong_major(self):
        with self.assertRaisesRegex(RuntimeError, "expected Clang executable major 22"):
            CHECK_VERSION("Clang executable", "clang version 21.1.8")

    def test_library_wrong_major(self):
        with self.assertRaisesRegex(RuntimeError, "expected loaded libclang major 22"):
            CHECK_VERSION("loaded libclang", "clang version 23.0.0")

    def test_missing_clang_version(self):
        for text in ("LLVM version 22.1.3", "clang version 22.1.3invalid", ""):
            with self.subTest(text=text), self.assertRaisesRegex(RuntimeError, "expected Clang executable major 22"):
                CHECK_VERSION("Clang executable", text)

    def test_ambiguous_clang_versions(self):
        with self.assertRaisesRegex(RuntimeError, "expected loaded libclang major 22"):
            CHECK_VERSION("loaded libclang", "clang version 22.1.8\nclang version 18.1.3")

    def test_incomplete_or_extra_report_stops_before_generation(self):
        main = BINDINGS["main"]
        tool = str(Path(sys.executable).resolve())
        argv = ["regenerate-rust-bindings.py", "--check"]
        for option in ("--bindgen", "--clang", "--libclang", "--rustfmt"):
            argv.extend([option, tool])

        valid = "clang version 22.1.3"
        for report in (valid + "(", valid + "\nclang version (unknown)"):
            for source in ("Clang executable", "loaded libclang"):
                with self.subTest(source=source, report=report):
                    executable_report = report if source == "Clang executable" else valid
                    library_report = report if source == "loaded libclang" else valid
                    run = Mock(side_effect=["bindgen 0.72.1\n", executable_report])
                    libclang_version = Mock(return_value=library_report)
                    with (
                        patch.object(sys, "argv", argv),
                        patch.dict(main.__globals__, run=run, libclang_version=libclang_version),
                        self.assertRaisesRegex(RuntimeError, f"expected {source} major 22"),
                    ):
                        main()
                    self.assertEqual(run.call_args_list, [call([tool, "--version"]), call([tool, "--version"])])
                    if source == "Clang executable":
                        libclang_version.assert_not_called()
                    else:
                        libclang_version.assert_called_once_with(Path(tool))
