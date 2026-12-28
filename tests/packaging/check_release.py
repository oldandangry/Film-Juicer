"""Exercise the Release producer and consumer graphs on disposable files."""

import hashlib
import os
import runpy
import shutil
import stat
import subprocess
import sys
import unittest
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
CHECK = runpy.run_path(str(ROOT / "scripts/check.py"))
ARCH = "Win64" if os.name == "nt" else "Linux-x86-64"


class ReleaseBundleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.build = self.root / "build"
        self.stage = self.root / "stage" / "candidate"
        self.contents = self.stage / "juicer.ofx.bundle/Contents"
        self.info = self.stage / "BUILD-INFO.txt"
        self.archive = self.stage / f"juicer-{ARCH}.tar.gz"
        self.module = self.build / "juicer.ofx"
        self.stamp = self.build / "bundle-stage.stamp"
        self.env = dict(os.environ, SOURCE_DATE_EPOCH="946684800")
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            self.env.pop(key, None)
        self.write(".gitignore", "/build/\n/stage/\n")
        for name in ("JuicerProduct.cmake", "JuicerBundle.cmake", "JuicerBuildInfo.cmake", "juicer.exports"):
            self.write("cmake/" + name, (ROOT / "cmake" / name).read_text(encoding="utf-8"))
        self.write("CMakeLists.txt", Path(__file__).with_name("CMakeLists.txt").read_text(encoding="utf-8"))
        self.write("Benchmarks.cmake", (ROOT / "tests/Benchmarks.cmake").read_text(encoding="utf-8"))
        self.write("cmake/JuicerSettings.cmake", "add_library(juicer_settings INTERFACE)\n")
        self.write("cmake/JuicerResources.cmake", "set(JUICER_RUNTIME_RESOURCES example.txt noise/large.bin)\n")
        self.write("Resources/example.txt", "original data\n")
        self.write("Resources/noise/large.bin", "0123456789abcdef" * 65536)
        for name in CHECK["bundle_notices"](ARCH).values():
            path = self.root / name.relative_to(ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.read_bytes())
        for name in ("LICENSE", "cudart64_13.dll", "cufft64_12.dll"):
            self.write("toolkit/" + name, name)
        for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
            self.write(name, (ROOT / name).read_text(encoding="utf-8"))
        # A tiny C++ archive stands in for Rust. Only the real packages
        # exercise Cargo and the platform export and dependency inspection.
        self.write(
            "cmake/JuicerRust.cmake",
            """
if(JUICER_RELEASE_CONSUMER)
    add_library(film_juicer_rust STATIC IMPORTED GLOBAL)
    set_property(TARGET film_juicer_rust PROPERTY IMPORTED_LOCATION
        "${CMAKE_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}film_juicer_rust${CMAKE_STATIC_LIBRARY_SUFFIX}")
else()
    add_library(film_juicer_rust STATIC src/standin.cpp)
    add_custom_target(juicer_rust_production_build DEPENDS film_juicer_rust)
endif()
""",
        )
        for name in ("host", "native", "standin", "Cuda/JuicerCudaResourceOperations"):
            self.write(f"src/{name}.cpp", "static_assert(true);\n")
        self.write("native/ofx_exports.cpp", 'extern "C" int OfxGetNumberOfPlugins() { return 1; }\n')
        self.write(
            "lister.cpp",
            """
#include <cstdlib>
#include <fstream>
#include <iostream>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main() {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::ifstream listing(std::getenv("FIXTURE_LISTING"), std::ios::binary);
    if (listing.peek() != EOF) std::cout << listing.rdbuf();
    return std::atoi(std::getenv("FIXTURE_LISTING_EXIT"));
}
""",
        )
        self.write("sentinel.cpp", '#include <fstream>\nint main() { std::ofstream("launched") << "unexpected"; }\n')
        self.write("scripts/audit.py", (ROOT / "scripts/check.py").read_text(encoding="utf-8"))
        self.write(
            "scripts/check.py",
            """
import audit
audit.check_bundle_module = lambda module, dumpbin: ([], [])
raise SystemExit(audit.main())
""",
        )
        self.command("git", "init", "-q", "-b", "fixture")
        self.command("git", "add", ".")
        self.commit()

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def commit(self):
        self.command(
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgSign=false",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "fixture",
        )

    def command(self, *args, fail=False):
        result = subprocess.run(
            args, cwd=self.root, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        print(*args, "exit", result.returncode, flush=True)
        self.assertEqual(result.returncode != 0, fail, result.stdout)
        return result.stdout

    def configure(self, tests="OFF", benchmarks="OFF", rule="initial", fail=False, flags="", options=()):
        return self.command(
            "cmake",
            "-S",
            ".",
            "-B",
            "build",
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_INSTALL_PREFIX={self.root}/stage",
            f"-DBUILD_TESTING={tests}",
            f"-DJUICER_BUILD_BENCHMARKS={benchmarks}",
            f"-DRULE_TOKEN={rule}",
            f"-DCMAKE_CXX_FLAGS={flags}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            *options,
            fail=fail,
        )

    def build_target(self, target="bundle-archive", fail=False):
        return self.command("cmake", "--build", "build", "--target", target, fail=fail)

    def audit_archive(self, fail=False):
        self.command(
            sys.executable,
            "scripts/check.py",
            "bundle",
            "--stage",
            self.stage,
            "--build-dir",
            self.build,
            "--require-archive",
            fail=fail,
        )

    def inventory(self):
        return {
            p: (hashlib.sha256(p.read_bytes()).digest(), p.stat().st_mtime_ns)
            for p in (self.module, self.stamp, *self.stage.rglob("*"))
            if p.is_file()
        }

    def reject(self, target):
        before = self.inventory()
        output = self.build_target(target, fail=True)
        print(output, flush=True)
        self.assertIn("Auditing existing Release candidate", output)
        self.assertNotIn("Linking CXX shared module", output)
        self.assertFalse((self.build / "launched").exists())
        self.assertEqual(before, self.inventory())

    def test_stage_without_archive(self):
        self.configure()
        self.build_target("bundle-stage")
        self.assertIn("Archive SHA256: none\n", self.info.read_text())
        self.assertFalse(self.archive.exists())
        before = self.inventory()
        for tests, benchmarks, target in (("ON", "OFF", "all"), ("OFF", "ON", "JuicerProductionPreparedRenderProbe")):
            with self.subTest(target=target):
                self.configure(tests, benchmarks)
                self.build_target(target)
                self.build_target("bundle-stage")
                self.reject("bundle-archive")
                self.assertEqual(before, self.inventory())
                self.archive.write_bytes(b"stale distribution")
                self.reject(target)
                self.archive.unlink()
                source = self.root / "Resources/example.txt"
                member = self.contents / "Resources/example.txt"
                data = source.read_bytes()
                source.write_bytes(b"matching alteration")
                member.write_bytes(source.read_bytes())
                self.reject(target if tests == "ON" else "JuicerRenderBenchmark")
                source.write_bytes(data)
                member.write_bytes(data)
                self.build_target(target)
                before = self.inventory()

    def test_archive_is_explicit(self):
        self.configure()
        self.build_target("bundle-stage")
        module = self.contents / ARCH / "juicer.ofx"
        staged = module.stat().st_mtime_ns
        self.build_target("bundle-archive")
        self.assertEqual(module.stat().st_mtime_ns, staged)
        self.assertIn(
            f"Archive SHA256: {hashlib.sha256(self.archive.read_bytes()).hexdigest()}\n", self.info.read_text()
        )
        before = self.inventory()
        self.build_target("bundle-stage")
        self.build_target("bundle-archive")
        self.assertEqual(before, self.inventory())
        self.configure("ON")
        self.archive.unlink()
        self.reject("all")
        self.reject("bundle-archive")
        self.configure("ON", fail=True)
        self.configure()
        self.build_target("bundle-archive")
        self.assertTrue(self.archive.is_file())
        self.write("Resources/example.txt", "changed input\n")
        self.build_target("bundle-stage")
        self.assertFalse(self.archive.exists())
        self.assertIn("Archive SHA256: none\n", self.info.read_text())
        self.configure("ON")
        self.build_target("all")

    def test_archive_replaces_temporary_links_without_writing_through_them(self):
        self.configure()
        self.build_target("bundle-stage")
        sentinels = {}
        for output in (self.archive, self.info, self.stamp):
            sentinel = self.build / f"{output.name}.sentinel"
            sentinel.write_bytes(b"unrelated content")
            Path(f"{output}.tmp").hardlink_to(sentinel)
            sentinels[output] = sentinel

        self.build_target("bundle-archive")
        self.audit_archive()
        for output, sentinel in sentinels.items():
            with self.subTest(output=output.name):
                self.assertEqual(sentinel.read_bytes(), b"unrelated content")
                self.assertFalse(output.samefile(sentinel))
                self.assertFalse(os.path.lexists(f"{output}.tmp"))

    def test_failed_publication_preserves_unrelated_files(self):
        self.configure()
        self.build_target("bundle-stage")
        sentinel = self.build / "sentinel"
        sentinel.write_bytes(b"unrelated content")
        Path(f"{self.archive}.tmp").hardlink_to(sentinel)
        Path(f"{self.info}.tmp").hardlink_to(sentinel)
        obstruction = Path(f"{self.stamp}.tmp")
        obstruction.mkdir()
        self.build_target("bundle-archive", fail=True)
        self.assertEqual(sentinel.read_bytes(), b"unrelated content")
        self.assertFalse(self.info.exists())
        self.assertFalse(self.stamp.exists())
        obstruction.rmdir()
        self.build_target("bundle-archive")
        self.audit_archive()
        self.assertEqual(sentinel.read_bytes(), b"unrelated content")

    def test_obstructed_archive_names_are_refused(self):
        self.configure()
        self.build_target("bundle-stage")
        outside = self.build / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep")
        before = self.snapshot(outside)
        for output in (self.archive, *(Path(f"{path}.tmp") for path in (self.archive, self.info, self.stamp))):
            for kind in ("directory", "alias"):
                with self.subTest(output=output.name, kind=kind):
                    if kind == "alias":
                        self.alias(output, outside)
                    else:
                        output.mkdir()
                    stage = self.inventory() if output == self.archive else None
                    for _ in range(2):
                        self.assertIn("Invalid bundle output path", self.build_target(fail=True))
                        self.assertEqual(self.snapshot(outside), before)
                        # Only a request that has begun to write drops the records.
                        self.assertEqual(self.info.exists(), output == self.archive)
                        self.assertEqual(self.stamp.exists(), output == self.archive)
                    if stage:
                        self.assertEqual(self.inventory(), stage)
                    if kind == "alias":
                        self.remove_alias(output)
                    else:
                        output.rmdir()
                    self.assertEqual("Staging Release" in self.build_target("bundle-stage"), output != self.archive)
        self.build_target()
        self.audit_archive()

    def test_obstructed_names_stop_staging(self):
        self.configure()
        self.build_target()
        outside = self.build / "outside"
        outside.mkdir()
        sentinel = outside / "keep.txt"
        sentinel.write_text("keep")
        sentinel.chmod(stat.S_IREAD)
        records = (self.info, self.stamp)
        outputs = [(output, "alias") for output in (*records, self.archive)]
        outputs += [(Path(f"{output}.tmp"), "alias") for output, _ in outputs]
        if os.name == "nt":
            outputs += [(output, "read-only link") for output in (*records, self.archive)]
        for output, kind in outputs:
            with self.subTest(output=output.name, kind=kind):
                output.unlink(missing_ok=True)
                if kind == "alias":
                    self.alias(output, outside)
                else:
                    output.hardlink_to(sentinel)
                before = self.snapshot(outside)
                if output in records:
                    # An archive request leaves the other record alone too.
                    self.build_target("bundle-archive", fail=True)
                self.commit()
                for _ in range(2):
                    self.assertIn("bundle output", self.build_target("bundle-stage", fail=True))
                    self.assertEqual(self.snapshot(outside), before)
                    for record in set(records) - {output}:
                        self.assertEqual(record.exists(), output in records)
                if kind == "alias":
                    self.remove_alias(output)
                else:
                    sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)
                    output.unlink()
                    sentinel.chmod(stat.S_IREAD)
                self.build_target()
                self.audit_archive()
        sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)

    @unittest.skipUnless(os.name == "nt", "Windows open handles prevent removal")
    def test_locked_stage_records_stop_compression_and_allow_retry(self):
        for index, paths in enumerate(((self.info, self.stamp), (self.stamp,), (self.info,))):
            with self.subTest(locked=[p.name for p in paths]):
                self.configure(rule=f"locked-{index}")
                self.build_target("bundle-stage")
                self.assertFalse(self.archive.exists())
                with ExitStack() as handles:
                    for path in paths:
                        handles.enter_context(path.open("rb"))
                    self.build_target("bundle-archive", fail=True)
                    self.assertFalse(self.archive.exists())
                    self.assertFalse(Path(f"{self.archive}.tmp").exists())
                self.build_target("bundle-archive")
                self.audit_archive()

    @unittest.skipUnless(os.name == "nt", "Windows open handles prevent removal")
    def test_locked_archive_temporary_link_blocks_writes(self):
        self.configure()
        self.build_target("bundle-stage")
        sentinel = self.build / "sentinel"
        sentinel.write_bytes(b"unrelated content")
        temporary = Path(f"{self.archive}.tmp")
        temporary.hardlink_to(sentinel)
        with temporary.open("rb"):
            self.build_target("bundle-archive", fail=True)
            self.assertFalse(self.archive.exists())
            self.assertEqual(sentinel.read_bytes(), b"unrelated content")
        self.build_target("bundle-archive")
        self.audit_archive()
        self.assertEqual(sentinel.read_bytes(), b"unrelated content")

    @unittest.skipUnless(os.name == "nt", "Windows shares the read-only attribute across hard links")
    def test_read_only_temporary_links_keep_their_protection_on_retry(self):
        for output in (self.archive, self.info, self.stamp):
            with self.subTest(output=output.name):
                self.configure(rule=output.name)
                self.build_target("bundle-stage")
                sentinel = self.build / f"{output.name}.sentinel"
                sentinel.write_bytes(b"unrelated content")
                temporary = Path(f"{output}.tmp")
                temporary.hardlink_to(sentinel)
                sentinel.chmod(stat.S_IREAD)
                # The first refusal can invalidate the stage. A retry then
                # runs the clean install rule before it can try archiving.
                for _ in range(2):
                    self.build_target("bundle-archive", fail=True)
                    self.assertTrue(sentinel.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
                    self.assertEqual(sentinel.read_bytes(), b"unrelated content")
                    self.assertTrue(temporary.samefile(sentinel))
                sentinel.chmod(stat.S_IWRITE)
                temporary.unlink()
                self.build_target("bundle-archive")
                self.audit_archive()

    def test_debug_has_no_archive_target(self):
        self.configure(tests="ON", options=["-DCMAKE_BUILD_TYPE=Debug"])
        self.build_target("bundle-stage")
        stage = self.stage.parent / "diagnostic"
        self.assertIn("Archive SHA256: none\n", (stage / "BUILD-INFO.txt").read_text())
        self.build_target("bundle-archive", fail=True)
        self.assertFalse((stage / self.archive.name).exists())
        self.command(sys.executable, "scripts/check.py", "bundle", "--stage", stage, "--build-dir", self.build)

    def test_release_build_scope(self):
        self.configure()
        self.build_target("juicer_analysis_inputs")
        self.build_target()
        before = self.inventory()
        for tests, benchmarks in (("OFF", "OFF"), ("ON", "OFF"), ("OFF", "ON")):
            consumer = tests == "ON" or benchmarks == "ON"
            for name in ("JUICER_RUST_SOURCE_DIR", "JUICER_SETTINGS_ROOT"):
                with self.subTest(tests=tests, benchmarks=benchmarks, name=name):
                    refusal = self.configure(tests, benchmarks, options=[f"-D{name}={self.root}/src"], fail=True)
                    self.assertIn(f"{name} must resolve to the project root", refusal)
                    self.assertFalse((self.build / "launched").exists())
                    self.assertEqual(self.inventory(), before)
                    self.configure(tests, benchmarks, options=[f"-D{name}={self.root}/src/.."])
                    self.build_target()
                    self.assertEqual(self.inventory(), before)
            output = self.build_target("juicer_analysis_inputs", fail=consumer)
            if consumer:
                self.assertIn("Release consumers lack production compile commands", output)
                tidy = self.command(sys.executable, "scripts/check.py", "tidy", "--build-dir", self.build, fail=True)
                self.assertIn("Full analysis requires a producer compile database", tidy)
            self.assertEqual(self.inventory(), before)

    def test_damage_stops_consumers(self):
        self.configure()
        self.build_target()
        for tests, benchmarks, target in (("ON", "OFF", "all"), ("OFF", "ON", "JuicerRenderBenchmark")):
            with self.subTest(target):
                self.configure(tests, benchmarks)
                self.build_target()
                self.build_target("juicer", fail=True)
                self.command("cmake", "--install", "build", "--prefix", self.stage, fail=True)
                self.assertNotIn(
                    "native/ofx_exports.cpp",
                    (self.build / "build.ninja").read_text(encoding="utf-8").replace("\\", "/"),
                )
                library = Path((self.build / "bundle-libraries.txt").read_text(encoding="utf-8").splitlines()[0])
                missing = [self.module, self.info, self.stamp, self.contents / "Legal/LICENSE"]
                if os.name == "nt":
                    missing.append(self.contents / ARCH / "cufft64_12.dll")
                for path in missing:
                    print("remove", path)
                    data = path.read_bytes()
                    path.unlink()
                    self.reject(target)
                    if path == self.module:
                        self.reject("bundle-archive")
                        self.configure(tests, benchmarks, fail=True)
                    path.write_bytes(data)
                    if path == self.module:
                        self.configure(tests, benchmarks)
                for path in (
                    self.root / "src/host.cpp",
                    self.root / "Resources/example.txt",
                    self.contents / "Resources/example.txt",
                    library,
                    self.contents / ARCH / "juicer.ofx",
                    self.archive,
                    self.info,
                    self.build / "bundle-inputs.tsv",
                    self.build / "bundle-install-trace.json",
                ):
                    print("alter", path)
                    data = path.read_bytes()
                    path.write_bytes(data + b"changed")
                    self.reject(target)
                    path.write_bytes(data)
                extra = self.contents / "unexpected"
                extra.touch()
                self.reject(target)
                extra.unlink()
                for kind in ("hard link",) if os.name == "nt" else ("hard link", "symlink"):
                    resource = self.contents / "Resources/example.txt"
                    self.replace(resource, kind, self.root / "Resources/example.txt")
                    self.reject(target)
                    resource.unlink()
                    resource.write_bytes((self.root / "Resources/example.txt").read_bytes())
                self.command("git", "switch", "-c", "other-" + tests)
                self.reject(target)
                self.command("git", "switch", "fixture")
                self.configure(tests, benchmarks, flags="-DCHANGED=1")
                self.reject(target)
                self.configure(tests, benchmarks)
                self.build_target()
        self.commit()
        self.reject("bundle-archive")

    def test_package_rule_and_timestamp(self):
        self.configure()
        start = datetime.now(UTC).replace(microsecond=0)
        self.build_target()
        packaged = next(
            line.split(": ", 1)[1] for line in self.info.read_text().splitlines() if line.startswith("Packaged UTC:")
        )
        self.assertLessEqual(start, datetime.fromisoformat(packaged))
        self.assertLessEqual(datetime.fromisoformat(packaged), datetime.now(UTC))
        before = self.inventory()
        self.configure("ON")
        self.build_target("all")
        self.configure()
        self.assertNotIn("Staging Release", self.build_target())
        self.assertEqual(before, self.inventory())
        self.configure(rule="changed")
        changed = self.build_target()
        self.assertIn("rule changed", changed)
        self.assertNotIn("Linking CXX shared module", changed)
        self.assertNotIn("Staging Release", self.build_target())

    def test_packaging_failure_and_retry(self):
        self.configure()
        self.build_target()
        for fault in ("fail-install", "fail-tar", "bundle-stage.stamp.tmp"):
            with self.subTest(fault):
                path = self.build / fault
                if fault.endswith(".tmp"):
                    path.mkdir()
                else:
                    path.touch()
                self.info.unlink()
                print(fault, self.build_target(fail=True), flush=True)
                self.assertFalse(self.info.exists())
                self.assertFalse(self.stamp.exists())
                if path.is_dir():
                    path.rmdir()
                else:
                    path.unlink()
                if fault == "fail-tar":
                    Path(str(self.archive) + ".tmp").rmdir()
                self.build_target()
                self.assertEqual(self.info.read_bytes(), self.stamp.read_bytes())
                self.configure("ON")
                self.build_target()
                self.configure()

    def test_failed_compression_keeps_evidence_and_allows_retry(self):
        # Python accepts -E too. While the stage holds this tar script, the
        # real rule runs it, and it gives CMake's own tar one missing input.
        rule = self.root / "cmake/JuicerBuildInfo.cmake"
        rule.rename(rule.with_name("BuildInfo.cmake"))
        self.write(
            "cmake/JuicerBuildInfo.cmake",
            f"""
if(mode STREQUAL "archive" AND EXISTS "${{stage}}/tar")
    set(CMAKE_COMMAND "{Path(sys.executable).as_posix()}")
endif()
include("${{CMAKE_CURRENT_LIST_DIR}}/BuildInfo.cmake")
""",
        )
        partial = Path(f"{self.archive}.tmp")
        outputs = [str(path) for path in (self.info, self.stamp, self.archive, partial)]
        self.configure()
        self.build_target("bundle-stage")
        fault = self.stage / "tar"
        fault.write_text(
            f"""
import os, subprocess, sys
survivors = [path for path in {outputs} if os.path.lexists(path)]
if survivors:
    sys.exit(f"present before compression: {{survivors}}")
sys.exit(subprocess.call(["cmake", "-E", *sys.argv, "missing-input"]))
""",
            encoding="utf-8",
        )
        output = self.build_target(fail=True)
        print(output, flush=True)
        self.assertNotIn("present before compression", output)
        self.assertIn("missing-input", output)
        self.assertIn("Problem creating tar", output)
        self.assertEqual(partial.read_bytes()[:2], b"\x1f\x8b")
        for path in (self.info, self.stamp, self.archive):
            self.assertFalse(path.exists(), path)
        self.audit_archive(fail=True)
        fault.unlink()
        self.build_target()
        self.assertFalse(partial.exists())
        self.assertEqual(self.info.read_bytes(), self.stamp.read_bytes())
        self.audit_archive()
        self.configure("ON")
        self.build_target("all")

    def restage(self, fail=False):
        # A new commit changes the recorded identity and none of the inputs.
        self.commit()
        output = self.build_target("bundle-stage", fail=fail)
        self.assertIn("Staging Release", output)
        self.assertEqual(self.info.exists(), not fail)
        self.assertEqual(self.stamp.exists(), not fail)
        self.assertFalse(self.archive.exists())
        if not fail:
            self.check_ordinary_stage()
        return output

    def check_ordinary_stage(self):
        # The producer must get this right without help from the later audit.
        for path in (self.contents.parent, *self.contents.parent.rglob("*")):
            self.assertFalse(path.is_symlink() or path.is_junction(), path)
            if path.is_dir():
                self.assertTrue(any(path.iterdir()), path)
            else:
                self.assertTrue(path.is_file(), path)
                self.assertEqual(path.stat().st_nlink, 1, path)

    def audit_stage(self):
        self.command(sys.executable, "scripts/check.py", "bundle", "--stage", self.stage, "--build-dir", self.build)

    def replace(self, path, kind, outside):
        """Put a link to an outside file or directory, or an empty directory, at a staged name."""
        if path.is_dir():
            path.rmdir()
        path.unlink(missing_ok=True)
        if kind == "hard link":
            path.hardlink_to(outside)
        elif kind == "symlink":
            path.symlink_to(outside)
        elif kind == "junction":
            self.command("cmd", "/c", "mklink", "/J", path, outside)
        else:
            path.mkdir()

    def alias(self, path, outside):
        self.replace(path, "junction" if os.name == "nt" else "symlink", outside)

    def remove_alias(self, path):
        if os.name == "nt":
            path.rmdir()
        else:
            path.unlink()

    def snapshot(self, top):
        """Record what an unrelated tree holds: bytes, attributes, times and file identities."""
        found = {}
        for path in top.rglob("*"):
            state = path.stat()
            data = path.read_bytes() if path.is_file() else None
            found[path] = (data, state.st_mode, state.st_mtime_ns, state.st_ino, state.st_nlink)
        return found

    def change_unnoticed(self, path):
        """Reverse the bytes of a file and keep its size and time."""
        before = path.stat()
        path.write_bytes(path.read_bytes()[::-1])
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    def test_restaging_keeps_only_verified_members(self):
        self.configure()
        self.build_target("bundle-stage")
        source = self.root / "Resources/noise/large.bin"
        member = self.contents / "Resources/noise/large.bin"
        data = source.read_bytes()
        original = member.stat()
        self.restage()
        self.assertEqual((member.stat().st_ino, member.stat().st_mtime_ns), (original.st_ino, original.st_mtime_ns))
        self.audit_stage()

        def alter():
            member.write_bytes(data[:-1] + b"x")
            os.utime(member, ns=(original.st_atime_ns, original.st_mtime_ns))

        def truncate():
            member.write_bytes(data[: len(data) // 2])

        def replace_with_directory():
            member.unlink()
            member.mkdir()

        def add_stale_member():
            (self.contents / "Resources/stale").mkdir()
            (self.contents / "Resources/stale/large.bin").write_bytes(data)

        def leave_interrupted_install():
            member.write_bytes(data[:4096])
            (self.contents / "Resources/example.txt").unlink()
            (self.contents / "Legal/LICENSE").unlink()

        for damage in (alter, truncate, replace_with_directory, add_stale_member, leave_interrupted_install):
            with self.subTest(damage.__name__):
                damage()
                self.restage()
                self.assertEqual(member.read_bytes(), data)
                self.assertFalse((self.contents / "Resources/stale").exists())
                self.audit_stage()
        source.write_bytes(data[::-1])
        self.restage()
        self.assertEqual(member.read_bytes(), data[::-1])
        self.audit_stage()

    def test_restaging_copies_the_module_only_when_it_changes(self):
        padding = "static volatile char padding[1 << 20] = {1};\n"
        self.write(
            "native/ofx_exports.cpp", padding + 'extern "C" int OfxGetNumberOfPlugins() { return padding[0]; }\n'
        )
        self.configure()
        self.build_target("bundle-stage")
        staged = self.contents / ARCH / "juicer.ofx"
        data = self.module.read_bytes()
        self.assertEqual(staged.read_bytes(), data)
        second = self.module.stat().st_mtime_ns // 10**9

        # An earlier module is replaced on the first attempt.
        staged.write_bytes(data[:-1] + b"x")
        os.utime(staged, (second - 60, second - 60))
        self.assertNotIn("Staged members differ", self.restage())
        self.assertEqual(staged.read_bytes(), data)

        # CMake keeps whole seconds of the linker's time. Only the comparison
        # finds other bytes at that time, unless something rewrote the module.
        staged.write_bytes(data[:-1] + b"x")
        os.utime(staged, (second, second))
        self.assertIn("Staged members differ", self.restage())
        self.assertEqual(staged.read_bytes(), data)
        self.audit_stage()

    def test_staging_accepts_only_what_the_install_rules_supply(self):
        self.configure()
        self.build_target("bundle-stage")
        source = self.root / "Resources/noise/large.bin"
        member = self.contents / "Resources/noise/large.bin"
        stale = self.contents / "Resources/stale/large.bin"
        data = source.read_bytes()
        times = (source.stat().st_atime_ns, source.stat().st_mtime_ns)

        # The first version of the refresh trusted this separate list. Trees
        # it built still hold one, here with an extra row and a wrong input.
        altered = self.build / "altered.bin"
        altered.write_bytes(data[::-1])
        os.utime(altered, ns=times)
        rows = {stale: source, member: altered}
        self.write(
            "build/bundle-members.tsv",
            "".join(f"{path.relative_to(self.stage).as_posix()}\t{rows[path].as_posix()}\n" for path in rows),
        )
        for seeded in (False, True):
            with self.subTest("leftover list", seeded=seeded):
                if seeded:
                    stale.parent.mkdir()
                    stale.write_bytes(data)
                    member.write_bytes(data[::-1])
                    os.utime(member, ns=times)
                self.restage()
                self.assertFalse(stale.parent.exists())
                self.assertEqual(member.read_bytes(), data)
                self.audit_stage()

        for fault in ("add-member", "alter-member"):
            with self.subTest(fault):
                (self.build / fault).touch()
                self.assertIn("A clean stage does not match its rules", self.restage(fail=True))
                self.build_target(fail=True)
                self.assertFalse(self.info.exists() or self.stamp.exists() or self.archive.exists())
                (self.build / fault).unlink()
                self.restage()
                self.audit_stage()

        # This rule is in the install program, which never runs it.
        self.configure(rule="excluded")
        for seeded in (False, True):
            with self.subTest("excluded rule", seeded=seeded):
                if seeded:
                    stale.parent.mkdir()
                    stale.write_bytes(data)
                self.restage()
                self.assertFalse(stale.parent.exists())
                self.audit_stage()
        # Neither does it run this one, which gives an installed name other
        # bytes of the same size and time.
        alternate = self.root / "Resources/noise/alternate.bin"
        alternate.write_bytes(data[::-1])
        os.utime(alternate, ns=times)
        self.configure(rule="alternate")
        for state in ("fresh", "seeded"):
            with self.subTest("excluded rule for an installed name", state=state):
                member.unlink()
                if state == "seeded":
                    member.write_bytes(data[::-1])
                    os.utime(member, ns=times)
                self.restage()
                self.assertEqual(member.read_bytes(), data)
                self.audit_stage()
        for rule, message in (("duplicate", "Two install rules supply"), ("directory", "Unsupported install rule")):
            with self.subTest(rule=rule):
                self.configure(rule=rule)
                self.assertIn(message, self.restage(fail=True))
        self.configure()
        self.build_target()
        self.audit_archive()

    def test_staging_ignores_the_install_environment(self):
        self.configure()
        self.build_target("bundle-stage")
        elsewhere = self.build / "elsewhere"
        for name, value in (
            ("CMAKE_INSTALL_MODE", "ABS_SYMLINK"),
            ("CMAKE_INSTALL_MODE", "SYMLINK_OR_COPY"),
            ("DESTDIR", str(elsewhere)),
        ):
            with self.subTest(name, value=value):
                self.env[name] = value
                self.restage()
                self.assertFalse(elsewhere.exists())
                del self.env[name]
                self.audit_stage()

    def test_staging_refuses_links_and_empty_directories(self):
        self.configure()
        self.build_target("bundle-stage")
        member = self.contents / "Resources/example.txt"
        extra = self.contents / "Resources/extra"
        data = member.read_bytes()
        outside = self.build / "outside/file.txt"
        outside.parent.mkdir()
        outside.write_bytes(data)
        hook = self.build / "install-hook.cmake"
        create = f'file(REMOVE "{member.as_posix()}")\nfile(CREATE_LINK "{outside.as_posix()}" "{member.as_posix()}"'
        faults = {"hard link": create + ")", "empty directory": f'file(MAKE_DIRECTORY "{extra.as_posix()}")'}
        if os.name == "nt":
            native = [str(path).replace("/", "\\") for path in (extra, outside.parent)]
            faults["junction"] = f"execute_process(COMMAND cmd /c mklink /J [[{native[0]}]] [[{native[1]}]])"
        else:
            faults["symlink"] = create + " SYMBOLIC)"
            faults["pipe"] = f'execute_process(COMMAND mkfifo "{extra.as_posix()}")'
        for name, fault in faults.items():
            with self.subTest(name):
                # A fault in every attempt must leave no success record.
                hook.write_text(fault, encoding="utf-8")
                entry = "d//Contents/Resources/extra" if name == "empty directory" else "x//Contents/Resources/"
                self.assertIn(entry, self.restage(fail=True))
                self.build_target(fail=True)
                self.assertFalse(self.info.exists() or self.stamp.exists() or self.archive.exists())
                # A fault in the first attempt only is replaced by a clean stage.
                hook.write_text('file(REMOVE "${CMAKE_CURRENT_LIST_FILE}")\n' + fault, encoding="utf-8")
                self.assertIn("Staged members differ", self.restage())
                self.assertFalse(extra.exists() or hook.exists())
                self.assertEqual((member.read_bytes(), outside.read_bytes()), (data, data))
                self.assertFalse(member.samefile(outside))
                self.audit_stage()

        # The second attempt must not clear the attribute that Windows shares
        # between hard links while it removes the first one.
        outside.chmod(stat.S_IREAD)
        hook.write_text(faults["hard link"], encoding="utf-8")
        for _ in range(2):
            self.restage(fail=True)
            self.assertFalse(outside.stat().st_mode & stat.S_IWRITE)
            self.assertEqual(outside.read_bytes(), data)
        hook.unlink()
        outside.chmod(stat.S_IREAD | stat.S_IWRITE)
        self.restage()
        self.audit_stage()

    def test_archiving_refuses_a_changed_stage(self):
        self.configure()
        member = self.contents / "Resources/example.txt"
        extra = self.contents / "Resources/extra"
        outside = self.build / "outside/file.txt"
        outside.parent.mkdir()
        kinds = [("hard link", member), ("empty directory", extra)]
        kinds.append(("junction", extra) if os.name == "nt" else ("symlink", member))
        for kind, path in kinds:
            with self.subTest(kind):
                self.build_target("bundle-stage")
                data = member.read_bytes()
                outside.write_bytes(data)
                before = self.archive.read_bytes() if self.archive.exists() else None
                self.replace(path, kind, outside.parent if kind == "junction" else outside)
                self.assertIn("Release stage changed before archiving", self.build_target(fail=True))
                # Nothing new is published and no record vouches for what is there.
                for output in (self.info, self.stamp, Path(f"{self.archive}.tmp")):
                    self.assertFalse(output.exists(), output)
                self.assertEqual(self.archive.read_bytes() if self.archive.exists() else None, before)
                # The refusal alone makes the next request stage again.
                self.build_target()
                self.check_ordinary_stage()
                self.assertFalse(extra.exists())
                self.assertEqual((member.read_bytes(), outside.read_bytes()), (data, data))
                self.assertFalse(member.samefile(outside))
                self.audit_archive()
                self.archive.write_bytes(b"altered archive")
                self.assertIn("Archive differs from the production record", self.build_target(fail=True))
                self.assertFalse(self.info.exists() or self.stamp.exists())
                self.build_target()
                self.audit_archive()

    def test_names_do_not_decide_what_belongs(self):
        self.configure()
        self.build_target("bundle-stage")
        resources = self.contents / "Resources"
        outside = self.build / "outside.txt"
        outside.write_bytes(b"unrelated content")
        # CMake reads the first two as false and splits or joins lists at the
        # next two. The last ones add lines to a listing.
        names = ["extra-NOTFOUND", "0", "semi;colon", "open[bracket", "\u00e9t\u00e9 \u4e2d"]
        if os.name != "nt":
            names += ["back\\slash", "trailing ", "line\nbreak", "line\nf", "example.txt\n"]
        hook = self.build / "install-hook.cmake"
        for name in names:
            extra = resources / name
            with self.subTest(ascii(name), during="installation"):
                hook.write_text(f"file(MAKE_DIRECTORY [==[{extra.as_posix()}]==])", encoding="utf-8")
                self.assertIn("A clean stage does not match its rules", self.restage(fail=True))
                hook.unlink()
                self.restage()
                self.assertFalse(extra.exists())
            with self.subTest(ascii(name), during="an archive request"):
                extra.mkdir()
                self.assertIn("Release stage changed before archiving", self.build_target(fail=True))
                self.assertFalse(self.info.exists() or self.stamp.exists() or self.archive.exists())
                self.build_target()
                self.assertFalse(extra.exists())
                self.audit_archive()
            with self.subTest(ascii(name), during="cleanup"):
                extra.hardlink_to(outside)
                self.restage()
                self.assertFalse(extra.exists())
                self.assertEqual(outside.read_bytes(), b"unrelated content")
                self.audit_stage()

    def test_unsupported_install_names_are_refused(self):
        self.configure(rule="name")
        self.assertIn("Unsupported install name", self.build_target("bundle-stage", fail=True))
        self.assertFalse(self.info.exists() or self.stamp.exists())
        self.configure()
        self.build_target()
        self.audit_archive()

    def test_incomplete_listings_are_refused(self):
        self.configure()
        self.build_target()
        self.build_target("fixture_lister")
        bundle = self.contents.parent
        listing = self.build / "listing.txt"
        lines = ["d//"]
        for path in sorted(bundle.rglob("*")):
            lines.append(("d//" if path.is_dir() else "f//") + path.relative_to(bundle).as_posix())
        whole = "".join(line + "\n" for line in lines).encode()
        search = self.env["PATH"]

        def substitute(content, code):
            listing.write_bytes(content)
            self.env["PATH"] = str(self.build / "lister") + os.pathsep + search
            self.env["FIXTURE_LISTING"] = str(listing)
            self.env["FIXTURE_LISTING_EXIT"] = str(code)

        # This complete listing passes, so the cases below test its content.
        substitute(whole, 0)
        self.restage()
        self.build_target()
        for name, content, code in (
            ("empty", b"", 0),
            ("cut", whole[: len(whole) // 2], 0),
            ("one missing", whole.replace(lines[-1].encode() + b"\n", b""), 0),
            ("repeated", whole + lines[-1].encode() + b"\n", 0),
            ("other text", b"access denied\n", 0),
            ("failed", whole, 1),
        ):
            with self.subTest(name):
                self.env["PATH"] = search
                self.build_target()
                substitute(content, code)
                before = self.archive.read_bytes()
                self.build_target(fail=True)
                self.assertEqual(self.archive.read_bytes(), before)
                # A listing that says nothing is no evidence against the stage.
                self.assertEqual(self.info.exists(), name in ("empty", "other text", "failed"))
                self.assertEqual(self.stamp.exists(), self.info.exists())
                self.restage(fail=True)
        self.env["PATH"] = search
        self.restage()
        self.build_target()
        self.audit_archive()

    def check_archive_requests(self, faults):
        """Refuse each fault with and without a recorded archive, then recover."""
        source = self.root / "Resources/example.txt"
        for fault in faults:
            for recorded in (False, True):
                with self.subTest(fault.__name__, recorded=recorded):
                    self.commit()
                    self.build_target("bundle-archive" if recorded else "bundle-stage")
                    before = self.archive.read_bytes() if recorded else None
                    fault()
                    # Nothing that Ninja compares has changed.
                    output = self.build_target(fail=True)
                    self.assertNotIn("Staging Release", output)
                    self.assertIn("Release stage changed before archiving", output)
                    self.assertFalse(self.info.exists() or self.stamp.exists())
                    self.assertFalse(Path(f"{self.archive}.tmp").exists())
                    self.assertEqual(self.archive.read_bytes() if self.archive.exists() else None, before)
                    self.build_target()
                    self.assertEqual((self.contents / "Resources/example.txt").read_bytes(), source.read_bytes())
                    self.audit_archive()

    def test_archiving_checks_the_current_inputs(self):
        self.configure()

        def change_input():
            self.change_unnoticed(self.root / "Resources/example.txt")

        def change_member():
            self.change_unnoticed(self.contents / "Resources/example.txt")

        def change_module():
            self.change_unnoticed(self.contents / ARCH / "juicer.ofx")

        self.check_archive_requests((change_input, change_member, change_module))
        # An unchanged request rewrites nothing.
        before = self.inventory()
        self.assertNotIn("Staging Release", self.build_target())
        self.assertEqual(self.inventory(), before)
        if os.name != "nt" and os.geteuid() != 0:
            # An input that cannot be read is no evidence against the stage.
            source = self.root / "Resources/example.txt"
            source.chmod(0)
            self.build_target(fail=True)
            source.chmod(stat.S_IREAD | stat.S_IWRITE)
            self.assertEqual(self.inventory(), before)
            self.assertNotIn("Staging Release", self.build_target())

    def test_archiving_checks_the_install_evidence(self):
        self.configure()
        trace = self.build / "bundle-install-trace.json"

        def remove_trace():
            trace.unlink()

        def replace_trace():
            # The same run, with an unchanged copy in place of one input.
            source = self.root / "Resources/example.txt"
            copy = self.build / "example.txt"
            copy.write_bytes(source.read_bytes())
            text = trace.read_text(encoding="utf-8")
            self.assertIn(source.as_posix(), text)
            trace.write_text(text.replace(source.as_posix(), copy.as_posix()), encoding="utf-8")

        def change_one_record():
            self.info.write_text(self.info.read_text().replace("Purpose: ", "Purpose: other "))

        self.check_archive_requests((remove_trace, replace_trace, change_one_record))

    def test_staging_protects_files_at_its_working_names(self):
        self.configure()
        self.build_target("bundle-stage")
        sentinel = self.build / "sentinel"
        for name in ("install_manifest.txt", "bundle-install-trace.json"):
            path = self.build / name
            for read_only in (False, True):
                with self.subTest(name, read_only=read_only):
                    path.unlink(missing_ok=True)
                    sentinel.write_bytes(b"unrelated content")
                    path.hardlink_to(sentinel)
                    if read_only:
                        sentinel.chmod(stat.S_IREAD)
                    # Elsewhere removing one name leaves the mode alone.
                    refused = read_only and os.name == "nt"
                    for _ in range(2):
                        self.restage(fail=refused)
                        self.assertEqual(sentinel.read_bytes(), b"unrelated content")
                        self.assertEqual(bool(sentinel.stat().st_mode & stat.S_IWRITE), not read_only)
                        self.assertEqual(path.samefile(sentinel), refused)
                    sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)
                    self.restage()
            with self.subTest(name, directory=True):
                path.unlink()
                path.mkdir()
                unrelated = path / "unrelated.txt"
                unrelated.write_text("keep")
                for _ in range(2):
                    self.assertIn("Invalid bundle output path", self.restage(fail=True))
                    self.assertEqual(unrelated.read_text(), "keep")
                unrelated.unlink()
                path.rmdir()
                self.restage()
                self.audit_stage()

    def test_restaging_never_adopts_a_linked_member(self):
        self.configure()
        self.build_target("bundle-stage")
        member = self.contents / "Resources/noise/large.bin"
        data = member.read_bytes()
        outside = self.build / "outside"
        outside.mkdir()
        alias = outside / "large.bin"
        alias.hardlink_to(member)
        self.restage()
        self.assertFalse(member.samefile(alias))
        self.assertEqual(alias.read_bytes(), data)
        self.assertEqual((member.stat().st_nlink, alias.stat().st_nlink), (1, 1))
        self.audit_stage()

        if os.name != "nt":
            member.unlink()
            member.symlink_to(alias)
            self.restage()
            self.assertFalse(member.is_symlink())
            self.assertEqual(alias.read_bytes(), data)
            self.audit_stage()

    def test_stage_directories_must_be_real(self):
        self.configure()
        self.build_target()
        # Unrelated content uses the names that staging owns. Ninja itself would
        # create the directories that are missing here.
        outside = self.build / "outside"
        for name in ("BUILD-INFO.txt", self.archive.name, f"{self.archive.name}.tmp", "juicer.ofx.bundle/keep.txt"):
            path = outside / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"unrelated content")
            path.chmod(stat.S_IREAD)
        before = self.snapshot(outside)
        aside = self.build / "aside"
        for directory in (self.stage, self.contents.parent, self.contents, self.contents / "Resources/noise"):
            for target in ("bundle-stage", "bundle-archive"):
                with self.subTest(directory=directory.name, target=target):
                    directory.rename(aside)
                    self.alias(directory, outside)
                    if target == "bundle-stage":
                        self.commit()
                    for _ in range(2):
                        self.assertIn("Not an ordinary stage directory", self.build_target(target, fail=True))
                        self.assertEqual(self.snapshot(outside), before)
                    self.remove_alias(directory)
                    aside.rename(directory)
                    # Behind a stage alias the records are not ours to remove.
                    self.assertEqual(self.info.exists(), directory == self.stage)
                    self.assertEqual(self.stamp.exists(), directory == self.stage)
                    self.build_target()
                    self.audit_archive()

        # These aliases lead to the real files, so nothing looks out of date.
        for directory in (self.stage, self.contents.parent, self.contents / "Resources/noise"):
            with self.subTest("alias of the real files", directory=directory.name):
                directory.rename(aside)
                self.alias(directory, aside)
                real = {path: state for path, state in self.snapshot(aside).items() if path != aside / self.info.name}
                self.assertIn("Not an ordinary stage directory", self.build_target(fail=True))
                after = self.snapshot(aside)
                self.assertEqual({path: after[path] for path in real}, real)
                self.remove_alias(directory)
                aside.rename(directory)
                self.assertEqual("Staging Release" in self.build_target(), directory != self.stage)
                self.audit_archive()

        for directory in (self.stage, self.contents / "Resources"):
            with self.subTest("file", directory=directory.name):
                directory.rename(aside)
                directory.write_text("unrelated content")
                self.assertIn("Not an ordinary stage directory", self.build_target(fail=True))
                self.assertEqual(directory.read_text(), "unrelated content")
                directory.unlink()
                self.build_target()
                self.audit_archive()
                shutil.rmtree(aside)
        for path in before:
            path.chmod(stat.S_IREAD | stat.S_IWRITE | stat.S_IEXEC)

    def test_restaging_protects_read_only_hard_links(self):
        self.configure()
        self.build_target("bundle-stage")
        sentinel = self.build / "sentinel"
        refused = os.name == "nt"  # Elsewhere removing one name leaves the mode alone.
        # Staging owns nothing beside the bundle, the records and the archive.
        neighbor = self.stage / "juicer.ofx.bundle.held/Contents/leftover.bin"
        neighbor.parent.mkdir(parents=True)
        neighbor.write_bytes(b"unrelated content")
        beside = self.snapshot(self.stage / "juicer.ofx.bundle.held")
        for link in (self.contents / "Resources/leftover.bin", self.contents / "Legal/LICENSE"):
            with self.subTest(link=link.relative_to(self.stage)):
                sentinel.write_bytes(b"unrelated content")
                link.unlink(missing_ok=True)
                link.hardlink_to(sentinel)
                sentinel.chmod(stat.S_IREAD)
                for _ in range(2):
                    self.restage(fail=refused)
                    self.assertEqual(sentinel.read_bytes(), b"unrelated content")
                    self.assertFalse(sentinel.stat().st_mode & stat.S_IWRITE)
                    self.assertEqual(link.exists() and link.samefile(sentinel), refused)
                sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)
                link.unlink(missing_ok=True)
                self.restage()
                self.audit_stage()
        # A read-only file without another name is an ordinary old member.
        (self.contents / "Resources/example.txt").chmod(stat.S_IREAD)
        self.write("Resources/example.txt", "replaced data\n")
        self.restage()
        self.assertEqual((self.contents / "Resources/example.txt").read_text(), "replaced data\n")
        self.audit_stage()
        self.assertEqual(self.snapshot(self.stage / "juicer.ofx.bundle.held"), beside)

    def test_interrupted_restaging_allows_retry(self):
        self.configure()
        self.build_target("bundle-stage")
        member = self.contents / "Resources/noise/large.bin"
        original = member.stat().st_ino
        fault = self.build / "fail-install"
        fault.touch()
        self.restage(fail=True)
        fault.unlink()
        self.restage()
        self.assertEqual(member.stat().st_ino, original)
        self.audit_stage()
        if os.name == "nt":
            # A stray file calls for a clean tree. An open handle prevents
            # removal of the old one.
            stray = self.contents / "Resources/stray"
            stray.touch()
            with (self.contents / "Resources/example.txt").open("rb"):
                self.restage(fail=True)
            self.restage()
            self.assertFalse(stray.exists())
            self.audit_stage()


if __name__ == "__main__":
    unittest.main(verbosity=2)
