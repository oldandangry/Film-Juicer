"""Exercise verifier decisions and maintenance entry points."""

import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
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


class WindowsExportTests(unittest.TestCase):
    direct = "1    0 00011000 OfxGetNumberOfPlugins = OfxGetNumberOfPlugins"
    plugin = "2    1 00012000 OfxGetPlugin"

    def table(self, *rows):
        return "\n".join(("    ordinal hint RVA      name", "", *rows, "", "  Summary", "    1000 .text"))

    def test_direct_exports(self):
        self.assertEqual(
            CHECK["check_windows_exports"](self.table(self.direct, self.plugin)),
            {"OfxGetNumberOfPlugins", "OfxGetPlugin"},
        )

    def test_required_name_as_forwarder(self):
        forwarded = "2    1          OfxGetPlugin (forwarded to helper.Entry)"
        with self.assertRaisesRegex(ValueError, r"OfxGetPlugin \(forwarder to helper\.Entry\)"):
            CHECK["check_windows_exports"](self.table(self.direct, forwarded))

    def test_required_name_as_alias(self):
        with self.assertRaisesRegex(ValueError, r"OfxGetPlugin \(alias to DifferentEntry\)"):
            CHECK["check_windows_exports"](self.table(self.direct, self.plugin + " = DifferentEntry"))

    def test_extra_export_rows(self):
        extra_rows = {
            "3    2 00013000 ?observer@@YAXXZ": r"\?observer@@YAXXZ \(direct\)",
            "3    2 00013000 OfxGetPlugin": "duplicate Windows export: OfxGetPlugin",
            "3    2          Observer (forwarded to helper.Entry)": r"Observer \(forwarder to helper\.Entry\)",
            "3    2 00013000 Observer = DifferentEntry": r"Observer \(alias to DifferentEntry\)",
            "3      00013000 [NONAME] OfxGetPlugin": r"<ordinal-only> \(ordinal-only to OfxGetPlugin\)",
            "unchecked row": "unparseable Windows export row: unchecked row",
        }
        for row, reason in extra_rows.items():
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, reason):
                CHECK["check_windows_exports"](self.table(self.direct, self.plugin, row))


class BundleInputTests(unittest.TestCase):
    def test_resource_inventory(self):
        resources = CHECK["runtime_resources"]()
        self.assertEqual(len(resources), 104)
        bank_files = {"manifest.json", "records.f32", "sums.f32"}
        self.assertEqual(
            {resource for resource in resources if resource.startswith("grain/")},
            {
                f"grain/{bank}/{file}"
                for bank in (
                    "portra-400",
                    "gold-200",
                    "ektar-100",
                    "c200",
                    "pro-400h",
                    "xtra-400",
                    "ultramax-400",
                    "verita-200d",
                    "vision3-250d",
                    "vision3-500t",
                    "provia-100f",
                    "ektachrome-100",
                    "kodachrome-64",
                    "velvia-100",
                    "vision3-50d",
                    "vision3-200t",
                    "portra-160",
                    "portra-800",
                    "portra-800-push1",
                    "portra-800-push2",
                )
                for file in bank_files
            },
        )

    def test_reject_malformed_resource_lists(self):
        resources = CHECK["runtime_resources"]
        malformed = (
            'set(JUICER_RUNTIME_RESOURCES "profile.json")',
            "set(JUICER_RUNTIME_RESOURCES ../profile.json)",
            "set(JUICER_RUNTIME_RESOURCES a.json;b.json)",
            "set(JUICER_RUNTIME_RESOURCES a.json a.json)",
            "set(JUICER_RUNTIME_RESOURCES a.json)\nset(JUICER_RUNTIME_RESOURCES b.json)",
            "set(JUICER_RUNTIME_RESOURCES a.json\N{NO-BREAK SPACE}b.json)",
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cmake").mkdir()
            config = root / "cmake/JuicerResources.cmake"
            with patch.dict(resources.__globals__, ROOT=root):
                for content in malformed:
                    config.write_text(content, encoding="utf-8")
                    with self.subTest(content=content), self.assertRaisesRegex(ValueError, "resource"):
                        resources()

    def test_reject_bracket_commented_resource_list(self):
        resources = CHECK["runtime_resources"]
        relative = Path("cmake/JuicerResources.cmake")
        baseline = (ROOT / relative).read_text(encoding="utf-8")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / relative.parent).mkdir()
            (root / relative).write_text(f"#[=[\n{baseline}\n#]=]\n", encoding="utf-8")
            with patch.dict(resources.__globals__, ROOT=root), self.assertRaisesRegex(ValueError, "resource list"):
                resources()

    def test_platform_notice_sources(self):
        windows = CHECK["bundle_notices"]("Win64")
        linux = CHECK["bundle_notices"]("Linux-x86-64")
        self.assertEqual(windows.keys() - linux.keys(), {"Contents/Legal/msvc-runtime/PROVENANCE.md"})
        self.assertEqual(
            linux.keys() - windows.keys(),
            {
                "Contents/Legal/gcc-runtime/PROVENANCE.md",
                "Contents/Legal/gcc-runtime/GPL-3.0-only.txt",
                "Contents/Legal/gcc-runtime/GCC-RUNTIME-LIBRARY-EXCEPTION-3.1.txt",
            },
        )
        for name in ("OpenFX-LICENSE.txt", "OFXS-LICENSE.txt"):
            self.assertEqual(windows[f"Contents/Legal/ofxs/{name}"], ROOT / "third_party/ofxs/Legal" / name)
        self.assertEqual(
            windows["Contents/Legal/fotufilm/EKTAR-100-NOTICE.md"], ROOT / "Resources/grain/ektar-100/NOTICE.md"
        )
        self.assertEqual(windows["Contents/Legal/fotufilm/C200-NOTICE.md"], ROOT / "Resources/grain/c200/NOTICE.md")
        self.assertEqual(
            windows["Contents/Legal/fotufilm/PRO-400H-NOTICE.md"], ROOT / "Resources/grain/pro-400h/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/XTRA-400-NOTICE.md"], ROOT / "Resources/grain/xtra-400/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/ULTRAMAX-400-NOTICE.md"], ROOT / "Resources/grain/ultramax-400/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/VERITA-200D-NOTICE.md"], ROOT / "Resources/grain/verita-200d/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/VISION3-250D-NOTICE.md"], ROOT / "Resources/grain/vision3-250d/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/VISION3-500T-NOTICE.md"], ROOT / "Resources/grain/vision3-500t/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/VISION3-50D-NOTICE.md"], ROOT / "Resources/grain/vision3-50d/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/VISION3-200T-NOTICE.md"], ROOT / "Resources/grain/vision3-200t/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/PORTRA-160-NOTICE.md"], ROOT / "Resources/grain/portra-160/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/PORTRA-800-NOTICE.md"], ROOT / "Resources/grain/portra-800/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/PORTRA-800-PUSH1-NOTICE.md"],
            ROOT / "Resources/grain/portra-800-push1/NOTICE.md",
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/PORTRA-800-PUSH2-NOTICE.md"],
            ROOT / "Resources/grain/portra-800-push2/NOTICE.md",
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/PROVIA-100F-NOTICE.md"], ROOT / "Resources/grain/provia-100f/NOTICE.md"
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/EKTACHROME-100-NOTICE.md"],
            ROOT / "Resources/grain/ektachrome-100/NOTICE.md",
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/KODACHROME-64-NOTICE.md"],
            ROOT / "Resources/grain/kodachrome-64/NOTICE.md",
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/VELVIA-100-NOTICE.md"],
            ROOT / "Resources/grain/velvia-100/NOTICE.md",
        )
        self.assertEqual(
            windows["Contents/Legal/fotufilm/GOLD-200-NOTICE.md"], ROOT / "Resources/grain/gold-200/NOTICE.md"
        )
        self.assertEqual(windows["Contents/Legal/fotufilm/NOTICE.md"], ROOT / "Resources/grain/portra-400/NOTICE.md")

    def test_configured_license_bytes_follow_each_mapping(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            build = root / "build"
            bundle = root / "stage/juicer.ofx.bundle"
            build.mkdir()
            members = {
                "Contents/Linux-x86-64/juicer.ofx": build / "juicer.ofx",
                "Contents/Legal/CUDA/CUDA-LICENSE.txt": root / "cuda.txt",
                "Contents/Legal/CUDA/cuFFT-LICENSE.txt": root / "fft.txt",
            }
            rows = [str(ROOT)]
            for member, source in members.items():
                source.write_text(source.name, encoding="utf-8")
                installed = bundle / member
                installed.parent.mkdir(parents=True, exist_ok=True)
                installed.write_bytes(source.read_bytes())
                rows.append(f"juicer.ofx.bundle/{member}\t{source}")
            (build / "bundle-inputs.tsv").write_text("\n".join(rows), encoding="utf-8")
            mapped = CHECK["bundle_build_inputs"](build, "Linux-x86-64")
            self.assertEqual(mapped, members)
            CHECK["check_stage"](bundle, mapped)
            cuda, cufft = tuple(members)[1:]
            for altered, other in ((cuda, cufft), (cufft, cuda)):
                with self.subTest(member=altered):
                    (bundle / altered).write_bytes(members[other].read_bytes())
                    with self.assertRaisesRegex(ValueError, f"staged bytes differ for {altered} from input"):
                        CHECK["check_stage"](bundle, mapped)
                    (bundle / altered).write_bytes(members[altered].read_bytes())


class BundleArchiveTests(unittest.TestCase):
    def test_requires_complete_gzip_stream(self):
        bundle = "juicer.ofx.bundle"
        content = b"archive member"
        hashes = {"resource": hashlib.sha256(content).hexdigest()}
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "bundle.tar.gz"
            with tarfile.open(archive, "w:gz") as packaged:
                root = tarfile.TarInfo(bundle)
                root.type = tarfile.DIRTYPE
                packaged.addfile(root)
                member = tarfile.TarInfo(f"{bundle}/resource")
                member.size = len(content)
                packaged.addfile(member, io.BytesIO(content))
            complete = archive.read_bytes()
            CHECK["check_archive"](archive, bundle, hashes, set())

            corrupt_crc = bytearray(complete)
            corrupt_crc[-8] ^= 1
            for fault, damaged in (("missing footer", complete[:-8]), ("bad footer CRC", corrupt_crc)):
                with self.subTest(fault=fault):
                    archive.write_bytes(damaged)
                    with self.assertRaisesRegex(ValueError, r"invalid bundle archive .*bundle\.tar\.gz"):
                        CHECK["check_archive"](archive, bundle, hashes, set())


class MaintenanceEntryTests(unittest.TestCase):
    def test_import_probe_with_unrelated_argv(self):
        source = """
import runpy
from unittest.mock import patch

with (
    patch('argparse.ArgumentParser.parse_args', side_effect=AssertionError('parsed arguments')),
    patch('ctypes.CDLL', side_effect=AssertionError('opened module')),
    patch('pathlib.Path.open', side_effect=AssertionError('opened file')),
    patch('unittest.TestCase.run', side_effect=AssertionError('ran probe')),
):
    runpy.run_path('tests/ofx/probe.py')
"""
        result = subprocess.run(
            [sys.executable, "-c", source, "--unrelated-argument"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout + result.stderr, "")

    def test_d65_reference_checkout_path(self):
        modules = {name: ModuleType(name) for name in ("numpy", "colour", "agx_emulsion", "agx_emulsion.config")}
        modules["agx_emulsion.config"].SPECTRAL_SHAPE = object()
        with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()):
            helper = runpy.run_path(str(ROOT / "Resources/illuminants/D65.py"))
        self.assertEqual(helper["AGX_ROOT"], ROOT / "external/agx-emulsion")
