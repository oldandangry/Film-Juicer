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

    def write_database(self, *entries):
        if not entries:
            entries = [{"directory": str(self.build), "file": str(self.source), "arguments": self.arguments}]
        (self.build / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")

    def compile_entry(self, source, target):
        suffix = ".obj" if os.name == "nt" else ".o"
        output = self.build / "CMakeFiles" / f"{target}.dir" / (source + suffix)
        return {
            "directory": str(self.build),
            "file": str(ROOT / source),
            "arguments": ["c++", "-c", str(ROOT / source), "-o", str(output)],
            "output": str(output),
        }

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

    def test_bare_nvcc_toolkit_path(self):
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

    @unittest.skipUnless(os.name == "nt", "Windows NVCC runtime options")
    def test_windows_host_runtime(self):
        for option, expected in (("MT", "static"), ("MD", "dll"), ("MDd", "dll_dbg")):
            with self.subTest(option=option):
                self.arguments[-1] = f"-Xcompiler=/EHsc,-{option}"
                self.assertIn(f"-fms-runtime-lib={expected}", self.translate()[2])

    @unittest.skipUnless(os.name == "nt", "Windows NVCC runtime options")
    def test_invalid_windows_runtime(self):
        self.arguments[-1] = "-Xcompiler=/EHsc"
        with self.assertRaisesRegex(ValueError, "requires MSVC, /EHsc and"):
            self.translate()
        self.arguments.extend(["-Xcompiler=-MT", "-Xcompiler=/O2,/MD"])
        with self.assertRaisesRegex(ValueError, "conflicting CUDA host runtime options MT and MD"):
            self.translate()

    def test_requested_source_absent(self):
        self.write_database()
        (self.build / "CMakeCache.txt").write_text("JUICER_RELEASE_CONSUMER:INTERNAL=ON\n", encoding="utf-8")
        check_tidy = CHECK["check_tidy"]
        args = SimpleNamespace(
            build_dir=self.build, clang_tidy="clang-tidy", files=[str(ROOT / "native/ofx_exports.cpp")]
        )
        with patch.dict(check_tidy.__globals__, pinned=lambda tool, *_: tool, run=lambda *_: None):
            with self.assertRaisesRegex(ValueError, r"files absent .*native/ofx_exports\.cpp"):
                check_tidy(args)

    def test_full_analysis_needs_producer(self):
        self.write_database(
            self.compile_entry("src/PreparedCudaFrame.cpp", "juicer_native"),
            self.compile_entry("src/Logging.cpp", "juicer_host"),
        )
        check_tidy = CHECK["check_tidy"]
        args = SimpleNamespace(build_dir=self.build, files=[])
        for cache in (None, "CMAKE_BUILD_TYPE:STRING=Release\n", "JUICER_RELEASE_CONSUMER:INTERNAL=ON\n"):
            with self.subTest(cache=cache):
                if cache is not None:
                    (self.build / "CMakeCache.txt").write_text(cache, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Full analysis requires a producer compile database"):
                    check_tidy(args)

    def test_stale_consumer_database(self):
        (self.build / "CMakeCache.txt").write_text("JUICER_RELEASE_CONSUMER:INTERNAL=OFF\n", encoding="utf-8")
        native = self.compile_entry("src/PreparedCudaFrame.cpp", "juicer_native")
        host = self.compile_entry("src/Logging.cpp", "juicer_host")
        variant = self.compile_entry("src/PreparedCudaFrame.cpp", "JuicerTallFrameTests")
        variant["arguments"].insert(1, "-DJUICER_FAILURE_TEST_SEAMS=1")
        args = SimpleNamespace(build_dir=self.build, clang_tidy="clang-tidy", files=[], jobs=1)
        for case, entries in {
            "consumer": [variant, self.compile_entry("src/Logging.cpp", "JuicerHashContractTests")],
            "no native": [variant, host],
            "no host": [native],
            "unknown output": [native, {k: v for k, v in host.items() if k != "output"}],
            "other build": [
                native,
                dict(host, output=str(self.build / "other/CMakeFiles/juicer_host.dir/Logging.cpp.o")),
            ],
        }.items():
            with self.subTest(case=case), patch("subprocess.run", side_effect=AssertionError("unexpected tool launch")):
                self.write_database(*entries)
                with self.assertRaisesRegex(ValueError, "Full analysis requires a producer compile database"):
                    CHECK["check_tidy"](args)

    def test_valid_analysis_scopes(self):
        native = self.compile_entry("src/PreparedCudaFrame.cpp", "juicer_native")
        host = self.compile_entry("src/Logging.cpp", "juicer_host")
        variant = self.compile_entry("src/PreparedCudaFrame.cpp", "JuicerTallFrameTests")
        check_tidy = CHECK["check_tidy"]
        for profile, testing, consumer, commands, files in (
            ("Release", "OFF", "OFF", [native, host], []),
            ("Debug", "ON", "OFF", [native, host, variant], []),
            ("Release", "ON", "ON", [variant], [variant["file"]]),
        ):
            with self.subTest(profile=profile, testing=testing):
                args = SimpleNamespace(build_dir=self.build, clang_tidy="clang-tidy", files=files, jobs=1)
                (self.build / "CMakeCache.txt").write_text(
                    f"CMAKE_BUILD_TYPE:STRING={profile}\nBUILD_TESTING:BOOL={testing}\n"
                    f"JUICER_RELEASE_CONSUMER:INTERNAL={consumer}\n",
                    encoding="utf-8",
                )
                self.write_database(*commands)
                with (
                    patch.dict(check_tidy.__globals__, pinned=lambda tool, *_: tool, run=lambda *_: None),
                    patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=b"")) as analyze,
                ):
                    check_tidy(args)
                self.assertEqual(analyze.call_count, len({command["file"] for command in commands}))

    def test_cuda_finding_fails(self):
        self.write_database()
        (self.build / "CMakeCache.txt").write_text("JUICER_RELEASE_CONSUMER:INTERNAL=ON\n", encoding="utf-8")
        check_tidy = CHECK["check_tidy"]
        args = SimpleNamespace(build_dir=self.build, clang_tidy="clang-tidy", files=[str(self.source)], jobs=1)
        for host_fails in (False, True):

            def analyze(command, host_fails=host_fails, **_):
                return SimpleNamespace(returncode=int(("--cuda-host-only" in command) == host_fails), stdout=b"")

            globals_ = {
                "pinned": lambda tool, *_: tool,
                "run": lambda *_, **__: str(self.source),
            }
            with (
                self.subTest(host_fails=host_fails),
                patch.dict(check_tidy.__globals__, globals_),
                patch("subprocess.run", analyze),
            ):
                with self.assertRaisesRegex(ValueError, "failed for 1 of 2 compile invocations"):
                    check_tidy(args)


class WindowsExportTests(unittest.TestCase):
    direct = "1    0 00011000 OfxGetNumberOfPlugins = OfxGetNumberOfPlugins"
    plugin = "2    1 00012000 OfxGetPlugin"

    def table(self, *rows):
        return "\n".join(("    ordinal hint RVA      name", "", *rows, "", "  Summary", "    1000 .text"))

    def test_cufft_requires_direct_exports(self):
        names = sorted(CHECK["CUFFT_EXPORTS"])
        rows = [f"{i + 1} {i:X} 00013000 {name}" for i, name in enumerate(names)]
        CHECK["check_cufft_exports"](self.table(*rows, "99 F0 00013000 OtherVendorOperation"))
        with self.assertRaisesRegex(ValueError, "missing cuFFT exports"):
            CHECK["check_cufft_exports"](self.table(*rows[1:]))
        with self.assertRaisesRegex(ValueError, "unexpected cuFFT export .*forwarder"):
            CHECK["check_cufft_exports"](self.table(f"1 0 {names[0]} (forwarded to other.Entry)", *rows[1:]))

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


class WindowsImportTests(unittest.TestCase):
    def imports(self, *dlls, delayed=()):
        lines = ["Dump of file juicer.ofx", "File Type: DLL", "  Section contains the following imports:"]
        for dll in dlls:
            lines.extend(
                (
                    f"    {dll}",
                    "             180004000 Import Address Table",
                    "             180003000 Import Name Table",
                    "                     0 time date stamp",
                    "                     0 Index of first forwarder reference",
                    "                          E6 CreateFileW",
                )
            )
        if delayed:
            lines.append("  Section contains the following delay load imports:")
            for dll in delayed:
                lines.extend(
                    (
                        f"    {dll}",
                        "              00000001 Characteristics",
                        "      0000000180005000 Address of HMODULE",
                        "      0000000180006000 Import Address Table",
                        "      0000000180007000 Import Name Table",
                        "      0000000000000000 Bound Import Name Table",
                        "      0000000000000000 Unload Import Name Table",
                        "                     0 time date stamp",
                        "                                    0000000180008000     0 WaitOnAddress",
                    )
                )
        return "\n".join((*lines, "  Summary", "    11168000 .data", "        1000 .text", "        1000 _RDATA"))

    def test_system_and_vendor_imports(self):
        self.assertEqual(
            CHECK["check_windows_imports"](
                self.imports("KERNEL32.dll", delayed=("api-ms-win-core-synch-l1-2-0.dll",)), "juicer.ofx"
            ),
            {"kernel32.dll", "api-ms-win-core-synch-l1-2-0.dll"},
        )
        self.assertEqual(
            CHECK["check_windows_imports"](self.imports("KERNEL32.dll"), "cufft64_12.dll"), {"kernel32.dll"}
        )

    def test_forbidden_runtime_imports(self):
        for name in ("cufft64_12.dll", "cudart64_13.dll", "nvcuda.dll", "vcruntime140.dll"):
            with self.subTest(name=name), TemporaryDirectory() as temporary:
                module = Path(temporary) / "juicer.ofx"
                module.with_name(name).touch()
                for report in (self.imports("KERNEL32.dll", name), self.imports("KERNEL32.dll", delayed=(name,))):
                    with self.assertRaisesRegex(ValueError, name):
                        CHECK["check_windows_imports"](report, module.name)

    def test_malformed_report_rejected(self):
        for report in (
            "  Summary",
            self.imports("KERNEL32.dll").replace("  Summary", ""),
            self.imports("VCRUNTIME140.dll extra words"),
            self.imports("KERNEL32.dll").replace("  Summary", "      arbitrary malformed dependency.dll\n  Summary"),
            self.imports("KERNEL32.dll") + "\n    cufft64_12.dll",
            self.imports("KERNEL32.dll").replace("1000 .text", "unexpected .text"),
            self.imports("KERNEL32.dll", delayed=("helper.dll",)).replace(
                "delay load imports", "miscellaneous imports"
            ),
        ):
            with self.subTest(report=report), self.assertRaises(ValueError):
                CHECK["windows_imports"](report)


class BundleInputTests(unittest.TestCase):
    def test_cuda_sibling_inventory(self):
        with TemporaryDirectory() as directory:
            build = Path(directory).resolve()
            bundle = build / "juicer.ofx.bundle"
            names = [
                "Contents/Win64/juicer.ofx",
                "Contents/Win64/cufft64_12.dll",
                "Contents/Win64/cudart64_13.dll",
                "Contents/Legal/CUDA/CUDA-LICENSE.txt",
                "Contents/Legal/CUDA/cuFFT-LICENSE.txt",
            ]
            mapping = build / "bundle-inputs.tsv"
            rows = [f"juicer.ofx.bundle/{name}\t{build / Path(name).name}" for name in names]
            for entries, error in (
                (rows, None),
                (rows[:1] + rows[2:], "missing bundle input"),
                (rows + rows[1:2], "invalid bundle input"),
                (
                    rows + [f"juicer.ofx.bundle/Contents/Win64/msvcp140_atomic_wait.dll\t{build / 'stale.dll'}"],
                    "invalid bundle input",
                ),
                (rows + [f"juicer.ofx.bundle/Contents/Win64/other.dll\t{build / 'extra.dll'}"], "invalid bundle input"),
            ):
                mapping.write_text("\n".join((str(ROOT), *entries)), encoding="utf-8")
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        CHECK["bundle_build_inputs"](build, "Win64")
                else:
                    inputs = CHECK["bundle_build_inputs"](build, "Win64")
                    self.assertEqual(list(inputs), names)
            for name, source in inputs.items():
                source.write_text(name, encoding="utf-8")
                installed = bundle / name
                installed.parent.mkdir(parents=True, exist_ok=True)
                installed.write_bytes(source.read_bytes())
            CHECK["check_stage"](bundle, inputs)
            (bundle / "Contents/Win64/vcruntime140.dll").touch()
            with self.assertRaisesRegex(ValueError, "vcruntime140.dll"):
                CHECK["check_stage"](bundle, inputs)

    def test_resource_inventory(self):
        resources = CHECK["runtime_resources"]()
        self.assertEqual(len(resources), 106)
        self.assertIn("luts/spectral_upsampling/athanor2027_reflectance_xy_tc.npy", resources)
        self.assertIn("luts/spectral_upsampling/ATHANOR-NOTICE.md", resources)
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

    def test_bracket_commented_list(self):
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
        for name in ("LICENSE", "NAME-AND-ARTWORK.md"):
            self.assertEqual(windows[f"Contents/Legal/{name}"], ROOT / name)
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

    def test_license_bytes_by_mapping(self):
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
    def test_release_package_identity(self):
        with TemporaryDirectory() as directory:
            build = Path(directory)
            stage = build / "candidate"
            stage.mkdir()
            archive = stage / "juicer-Win64.tar.gz"
            archive.write_bytes(b"production archive")
            module_hash = hashlib.sha256(b"production module").hexdigest()
            archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
            identity = f"Platform: Win64\nProfile: Release\nBranch: testing\nCommit: {'abc1' * 10}\nInputs SHA256: {'2' * 64}\n"
            source = build / "bundle-source.txt"
            source.write_text(identity, encoding="utf-8")
            trace = build / "bundle-install-trace.json"
            trace.write_bytes(b"production install")
            trace_hash = hashlib.sha256(trace.read_bytes()).hexdigest()
            info = stage / "BUILD-INFO.txt"
            stamp = build / "bundle-stage.stamp"
            hashes = {"Contents/Win64/juicer.ofx": module_hash}
            bundle_hash = hashlib.sha256(f"{module_hash}  Contents/Win64/juicer.ofx\n".encode()).hexdigest()
            original = (
                f"{identity}Libraries SHA256: {'3' * 64}\nTracked files: clean\n"
                "Packaged UTC: 2026-12-26T18:53:30Z\nPurpose: Release candidate\nBUILD_TESTING: OFF\nJUICER_BUILD_BENCHMARKS: OFF\n"
                f"Module SHA256: {module_hash}\nBundle SHA256: {bundle_hash}\n"
                f"Install trace SHA256: {trace_hash}\nArchive SHA256: {archive_hash}\n"
            )
            info.write_text(original, encoding="utf-8")
            stamp.write_bytes(info.read_bytes())

            def audit():
                return CHECK["check_build_info"](stage, build, "Win64", "Release", hashes)

            self.assertEqual(audit(), archive)
            for label, file, before, after in (
                ("record", info, b"abc", b"xyz"),
                ("producer", stamp, b"abc", b"xyz"),
                ("source", source, b"abc", b"xyz"),
                ("repack", archive, b"production", b"other"),
                ("trace", trace, b"production", b"other"),
            ):
                with self.subTest(label):
                    saved = file.read_bytes()
                    file.write_bytes(saved.replace(before, after))
                    with self.assertRaises(ValueError):
                        audit()
                    file.write_bytes(saved)
            for altered in (
                original.replace("BUILD_TESTING: OFF", "BUILD_TESTING: ON"),
                original.replace("BENCHMARKS: OFF", "BENCHMARKS: ON"),
                original.replace(module_hash, "0" * 64),
                original.replace(bundle_hash, "0" * 64),
                original.replace(f"Install trace SHA256: {trace_hash}\n", ""),
                original.replace(archive_hash, "none"),
                original.replace(archive_hash, "missing"),
                original.replace("Profile: Release", "Profile: Debug"),
                original.replace("Purpose: Release candidate\n", ""),
                original.replace("Tracked files: clean\n", ""),
                original.replace("Packaged UTC: 2026-12-26T18:53:30Z\n", ""),
            ):
                with self.subTest(altered):
                    info.write_text(altered, encoding="utf-8")
                    stamp.write_bytes(info.read_bytes())
                    with self.assertRaises(ValueError):
                        audit()

            archive.unlink()
            info.write_text(original, encoding="utf-8")
            stamp.write_bytes(info.read_bytes())
            with self.assertRaises(ValueError):
                audit()
            info.write_text(original.replace(archive_hash, "none"), encoding="utf-8")
            stamp.write_bytes(info.read_bytes())
            self.assertIsNone(audit())
            with self.assertRaises(ValueError):
                CHECK["check_build_info"](stage, build, "Win64", "Release", hashes, require_archive=True)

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


class SourceHygieneTests(unittest.TestCase):
    def problems(self, path, *lines):
        return "\n".join(CHECK["native_problems"](Path(path), "\n".join(lines)))

    def repository(self, files):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.git(root, "init", "-q")
        self.git(root, "config", "core.autocrlf", "false")
        self.write(root, files)
        return root

    def write(self, root, files):
        for path, text in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8", newline="\n")
        self.git(root, "add", "-A")

    def git(self, root, *arguments):
        subprocess.run(["git", "-C", root, *arguments], check=True, capture_output=True)

    def test_suppressions_need_a_reason(self):
        for line in (
            "// NOLINTNEXTLINE",
            "// NOLINTNEXTLINE(bugprone-branch-clone)",
            "// NOLINTBEGIN(bugprone-branch-clone):",
            "int radius, // NOLINT",
            "int radius, // NOLINT(bugprone-branch-clone)",
        ):
            with self.subTest(line=line):
                for previous in ("", "    int x = 0;", "//", "// --", "// NOLINTEND(bugprone-branch-clone)"):
                    self.assertIn("src/a.cpp:2: NOLINT", self.problems("src/a.cpp", previous, line))
                self.assertEqual(self.problems("src/a.cpp", "    // Coordinates are ordered x, y.", line), "")
                for reason in (" Ordered x, y.", ": Ordered x, y.", " - Ordered x, y.", " `x` precedes `y`."):
                    self.assertEqual(self.problems("src/a.cpp", line.rstrip(":") + reason), "")
        self.assertEqual(self.problems("src/a.cpp", "// NOLINTEND(bugprone-branch-clone)"), "")

    def test_log_access_exception(self):
        for line in (
            "#include <filesystem>",
            "#include <fstream>",
            "# include <fcntl.h>",
            "#include <io.h>",
            'const char* path = std::getenv("JUICER_PATH");',
            '_dupenv_s(&path, &size, "JUICER_PATH");',
            "extern char** environ;",
            'GetEnvironmentVariableW(L"JUICER_PATH", path, size);',
            "const wchar_t* block = GetEnvironmentStringsW();",
            'FILE* file = fopen("curve.csv", "rb");',
            'FILE* file = _wfopen(path, L"rb");',
            'FILE* file = _wfsopen(path, L"rb", _SH_DENYNO);',
            "std::ifstream stream(path);",
            "std::wofstream stream(path);",
            "if (std::filesystem::exists(path)) {",
            "HANDLE file = CreateFileW(path, GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);",
            """if (separator == '"') file = fopen(path, "rb");""",
            """if (separator == '\\'') file = fopen(path, "rb");""",
            'report("https://example.com"); file = fopen(path, "rb");',
            "const int size = 1'000; FILE* file = fopen(path, mode); const char end = 'x';",
            '/* The host selects the mode. */ auto mode = std::getenv("JUICER_MODE");',
            '/* The host selects\nthe mode.\n */ auto mode = std::getenv("JUICER_MODE");',
        ):
            with self.subTest(line=line):
                number = line.count("\n") + 1
                for path in (
                    "src/Cuda/a.cu",
                    "src/Cuda/JuicerCudaDriver.cpp",
                    "src/Cuda/Diffusion/CufftBinding.cpp",
                    "native/a.cpp",
                ):
                    self.assertIn(f"{path}:{number}: file or environment access", self.problems(path, line))
                self.assertEqual(self.problems("src/Logging.cpp", line), "")
                self.assertEqual(self.problems("tests/ofx/a.cpp", line), "")
        for text in (
            "driver.open(libraryName);",
            "if (!open(libraryName)) {",
            'HMODULE library = LoadLibraryA("nvcuda.dll");',
            'void* library = dlopen("libcuda.so.1", RTLD_NOW);',
            "// Do not use std::getenv here.",
            "/* std::getenv is reserved for the log. */ int x = 0;",
            "/* The caller selects the policy.\n   Avoid std::getenv here because the callback can reenter. */",
            "/* The caller selects the policy.\n * Avoid std::getenv here.\n */",
            'report("fopen failed");',
            'const char* help = R"msg(Host "diagnostics"\nDo not call std::getenv)msg";',
        ):
            with self.subTest(text=text):
                self.assertEqual(self.problems("src/a.cpp", text), "")

    def test_cufft_metadata_only(self):
        binding = "src/Cuda/Diffusion/CufftBinding.cpp"
        call = (
            "CreateFileW(path, FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, "
            "nullptr, OPEN_EXISTING, 0, nullptr);"
        )
        self.assertEqual(self.problems(binding, "HANDLE file = " + call), "")
        wrapped = call.replace("path, ", "path.c_str(),\n    ")
        self.assertEqual(self.problems(binding, wrapped), "")
        self.assertIn(f"{binding}:3: file or environment access", self.problems(binding, wrapped, "getenv(name);"))
        for path in ("src/Cuda/Diffusion/DiffusionBuild.cpp", "src/Cuda/CufftBinding.cpp", "native/CufftBinding.cpp"):
            with self.subTest(path=path):
                self.assertIn("file or environment access", self.problems(path, call))
        for forbidden in (
            call.replace("CreateFileW", "CreateFileA"),
            call.replace("FILE_READ_ATTRIBUTES", "GENERIC_READ"),
            call.replace("FILE_READ_ATTRIBUTES", "FILE_READ_ATTRIBUTES | GENERIC_WRITE"),
            call.replace("OPEN_EXISTING", "CREATE_ALWAYS"),
            call.replace("0, nullptr", "FILE_FLAG_DELETE_ON_CLOSE, nullptr"),
            call + " getenv(name);",
            call + " " + call.replace("FILE_READ_ATTRIBUTES", "GENERIC_READ"),
        ):
            with self.subTest(forbidden=forbidden):
                self.assertIn("file or environment access", self.problems(binding, forbidden))

    def test_private_workbench_references(self):
        # Joined here so that the check does not find this test.
        workbench, guide, archive = "." + "juicer-local/plan.md", "AGENTS" + ".md", "ArchiveOld" + "TestingFiles/a.cpp"
        tools, validation = "tools" + "/curve.h", "validation" + "/private.cmake"
        windows_tools = "\\tools" + "\\curve.h"
        allowed = {
            ".gitignore": workbench,
            "ruff.toml": workbench,
            "tests/film/preflash-fixtures/manifest.json": f"{workbench} {tools}",
            "tests/output.cmake": f"set(a out/{validation} tests/{tools})\nset(b ${{out}}/{validation} ${{BINARY_DIR}}/{tools})\n",
            "docs/overview.md": f"[build]({tools}) [host]({validation})\n",
        }
        found = {
            "README.md": f"see {workbench}",
            "docs/guide.md": f"see {guide}",
            "rust/build.rs": f"//! {archive}",
            "scripts/run.ps1": f"& .{windows_tools}",
            "scripts/run.sh": f"python3 {tools}",
            "src/Loader.cpp": f'#include "../{tools}"',
            "src/Windows.cpp": f'#include "..{windows_tools}"',
            "tests/film/preflash-fixtures/load.py": f'open("{workbench}")',
            "tests/private.cmake": f"include({validation})",
            "tests/rooted.cmake": f"include(${{CMAKE_SOURCE_DIR}}/{validation})",
        }
        root = self.repository(allowed)
        self.assertEqual(CHECK["private_references"](root), [])
        self.write(root, found)
        self.assertCountEqual(CHECK["private_references"](root), [f"{path}:1:{text}" for path, text in found.items()])

    def test_document_links(self):
        guide = "# Build `x` & Test\n## [Linked](other.md) title\n## Windows\n  ## Windows\n"
        tracked = [
            Path(path) for path in ("README.md", "docs/guide.md", "docs/image.png", "docs/a b.md", "docs/a(b).md")
        ]

        def broken(text):
            return CHECK["broken_links"]({Path("README.md"): text, Path("docs/guide.md"): guide}, tracked)

        valid = """[a](docs/guide.md) [b](docs/guide.md#build-x--test) [c](<docs/guide.md#linked-title>) [d](docs/)
[e](https://example.com/missing.md) [f](mailto:a@example.com) <img src="docs/image.png"> [g](#top)
[h](/docs/guide.md) [i](<docs/a b.md>) [j](docs/a%20b.md) [k](docs/a(b).md) [l]( docs/guide.md "Title" )
[m](docs/guide.md#windows) [n](docs/guide.md#windows-1) [`o`](docs/guide.md) [p][guide] a footnote[^1]
`[example](missing.md)` ``[`example`](missing.md)``
# Top

[guide]: docs/guide.md
[^1]: Footnote text.
```
[example](missing.md)
```
~~~text
[example](missing.md)
~~~
"""
        guide_link = ["docs/guide.md: link to an untracked or missing path: other.md"]
        self.assertEqual(broken(valid), guide_link)
        for link, problem in (
            ("[a](docs/Guide.md)", "an untracked or missing path: docs/Guide.md"),
            ("[a](../outside.md)", "an untracked or missing path: ../outside.md"),
            ("[a]( missing.md )", "an untracked or missing path: missing.md"),
            ("[a](/missing.md)", "an untracked or missing path: /missing.md"),
            ("[a](<missing file.md>)", "an untracked or missing path: missing file.md"),
            ("[a][guide]\n\n[guide]: missing.md", "an untracked or missing path: missing.md"),
            ("[`a`]\n\n[`a`]: missing.md", "an untracked or missing path: missing.md"),
            ("`code` [a](missing.md) `code`", "an untracked or missing path: missing.md"),
            ("```code```\n[a](missing.md)", "an untracked or missing path: missing.md"),
            ('<img src="docs/missing.png">', "an untracked or missing path: docs/missing.png"),
            ('<a href="missing.md">', "an untracked or missing path: missing.md"),
            ("[a](docs/guide.md#absent)", "a missing heading: docs/guide.md#absent"),
            ("[a](docs/guide.md#windows-2)", "a missing heading: docs/guide.md#windows-2"),
            ("[a](#absent)", "a missing heading: #absent"),
        ):
            with self.subTest(link=link):
                self.assertEqual(broken(link), [f"README.md: link to {problem}", *guide_link])

    def test_hygiene_command(self):
        root = self.repository(
            {
                "scripts/check.py": (ROOT / "scripts/check.py").read_text(encoding="utf-8"),
                "README.md": "[guide](docs/café.md#café)\n",
                "docs/café.md": "# Café\n",
                "src/Loader.cpp": "int load();\n",
            }
        )

        def commit():
            identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false")
            self.git(root, *identity, "commit", "-q", "-m", "state")

        def hygiene(*options):
            # Only the streams are UTF-8, so the command still has to decode Git's paths itself.
            return subprocess.run(
                [sys.executable, root / "scripts/check.py", "hygiene", *options],
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                capture_output=True,
                encoding="utf-8",
                check=False,
            )

        commit()
        clean = hygiene()
        self.assertEqual(clean.returncode, 0, clean.stderr)
        native = {"src/Loader.cpp": 'int load(); // NOLINT\nauto* file = fopen(path, "rb");\n'}
        documents = {"docs/café.md": "# Café\n[a](missing.md)\n", "docs/private.md": "." + "juicer-local/plan.md\n"}
        self.write(root, native | documents)
        native_problems = ("src/Loader.cpp:1: NOLINT", "src/Loader.cpp:2: file or environment access")
        document_problems = ("docs/café.md: link to an untracked or missing path", "docs/private.md:1:")
        commit()
        for options, reported, skipped in (
            ((), native_problems + document_problems, ()),
            (("--base", "HEAD~1"), native_problems + document_problems, ()),
            (("--base", "HEAD"), document_problems, native_problems),
        ):
            with self.subTest(options=options):
                result = hygiene(*options)
                self.assertNotEqual(result.returncode, 0)
                for problem in reported:
                    self.assertIn(problem, result.stderr)
                for problem in skipped:
                    self.assertNotIn(problem, result.stderr)


class MaintenanceEntryTests(unittest.TestCase):
    def test_import_ignores_argv(self):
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
