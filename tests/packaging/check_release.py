"""Exercise the Release producer and consumer graphs on disposable files."""

import hashlib
import os
import runpy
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
                for kind in ("hard link",) if os.name == "nt" else ("hard link", "link"):
                    resource = self.contents / "Resources/example.txt"
                    resource.unlink()
                    self.place(resource, kind, self.root / "Resources/example.txt")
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

    def audit_stage(self, fail=False):
        self.command(
            sys.executable,
            "scripts/check.py",
            "bundle",
            "--stage",
            self.stage,
            "--build-dir",
            self.build,
            fail=fail,
        )

    def restage(self, fail=False):
        # A new commit changes the recorded identity and none of the inputs.
        self.commit()
        output = self.build_target("bundle-stage", fail=fail)
        self.assertIn("Staging Release", output)
        self.assertEqual((self.info.exists(), self.stamp.exists()), (not fail, not fail))
        if not fail:
            self.audit_stage()
        return output

    def place(self, path, kind, target=None):
        """Put something other than an ordinary file of its own at a path."""
        if kind == "directory":
            path.mkdir()
        elif kind == "empty file":
            path.touch()
        elif kind == "pipe":
            os.mkfifo(path)
        elif kind == "hard link":
            path.hardlink_to(target)
        elif os.name == "nt":
            self.command("cmd", "/c", "mklink", "/J", path, target)
        else:
            path.symlink_to(target)

    def discard(self, path):
        if path.is_dir() and not path.is_symlink():
            path.rmdir()
        else:
            path.unlink()

    def snapshot(self, *tops):
        """Record names, bytes, attributes, times and file identities, including the tops."""
        found = {}
        for path in (path for top in tops for path in (top, *top.rglob("*"))):
            state = path.lstat()
            found[path] = (
                path.read_bytes() if path.is_file() else None,
                (state.st_mode, getattr(state, "st_file_attributes", None)),
                (state.st_mtime_ns, state.st_ctime_ns),
                (state.st_ino, state.st_nlink),
            )
        return found

    def outside(self):
        directory = self.build / "outside"
        directory.mkdir()
        (directory / "keep.txt").write_text("unrelated content")
        return directory

    def change_unnoticed(self, path):
        """Reverse the bytes of a file and keep its size and time."""
        before = path.stat()
        path.write_bytes(path.read_bytes()[::-1])
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    def test_obstructed_records_are_refused_unchanged(self):
        self.configure()
        self.build_target()
        outside = self.outside()
        keep = outside / "keep.txt"
        aside = self.build / "aside"
        # The link leads to the right bytes. A junction needs a directory.
        kinds = {"directory": None, "link": outside if os.name == "nt" else aside, "empty file": None}
        if os.name == "nt":
            # Replacing one name here would clear the read-only attribute of both.
            kinds["hard link"] = keep
        identity = [self.build / name for name in ("bundle-source.txt", "bundle-install.cmake")]
        for output in (self.info, self.stamp, self.archive, *identity):
            for kind, target in kinds.items():
                with self.subTest(output=output.name, kind=kind):
                    output.rename(aside)
                    self.place(output, kind, target)
                    keep.chmod(stat.S_IREAD)
                    self.commit()
                    before = self.snapshot(self.stage, self.stamp, output, outside)
                    for request in ("bundle-stage", "bundle-archive"):
                        refusal = "Refusing to replace" if kind == "hard link" else "Not an ordinary bundle file"
                        self.assertIn(refusal, self.build_target(request, fail=True))
                        self.assertEqual(self.snapshot(self.stage, self.stamp, output, outside), before)
                    keep.chmod(stat.S_IREAD | stat.S_IWRITE)
                    self.discard(output)
                    aside.rename(output)
        self.build_target()
        self.audit_archive()

    def test_stage_directories_must_be_real(self):
        self.configure()
        self.build_target()
        aside = self.build / "aside"
        # These use names that staging owns. Ninja itself would create the
        # directories that are missing here.
        outside = self.build / "outside"
        for name in (self.info.name, self.archive.name, f"{self.archive.name}.tmp", "juicer.ofx.bundle/keep.txt"):
            path = outside / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"unrelated content")
        resources = self.contents / "Resources"
        for directory in (self.stage, self.contents.parent, resources, resources / "noise"):
            for target in (outside, aside, None):
                with self.subTest(directory=directory.name, target=target and target.name):
                    directory.rename(aside)
                    if target:
                        self.place(directory, "link", target)
                    else:
                        directory.write_bytes(b"unrelated content")
                    before = self.snapshot(self.stage, self.stamp, outside, aside)
                    output = self.build_target(fail=True)
                    self.commit()
                    # Ninja must hold back the staging rule even when it keeps going.
                    output += self.command(
                        "cmake", "--build", "build", "--target", "bundle-stage", "--", "-k", "0", fail=True
                    )
                    self.assertEqual(output.count("Not an ordinary stage directory"), 2)
                    self.assertEqual(self.snapshot(self.stage, self.stamp, outside, aside), before)
                    self.discard(directory)
                    aside.rename(directory)
        self.build_target()
        self.audit_archive()

    def test_staging_protects_files_at_its_working_names(self):
        self.configure()
        self.build_target("bundle-stage")
        outside = self.outside()
        manifest = self.build / "install_manifest.txt"
        for path in (manifest, *(Path(f"{output}.tmp") for output in (self.archive, self.info, self.stamp))):
            for kind in ("directory", "link"):
                with self.subTest(path=path.name, kind=kind):
                    path.unlink(missing_ok=True)
                    self.place(path, kind, outside)
                    before = self.snapshot(path, outside)
                    for _ in range(2):
                        self.assertIn("Invalid bundle output path", self.restage(fail=True))
                        self.assertEqual(self.snapshot(path, outside), before)
                    self.discard(path)
        # CMake writes its manifest in place, so another name of it would change.
        manifest.unlink(missing_ok=True)
        sentinel = outside / "keep.txt"
        manifest.hardlink_to(sentinel)
        sentinel.chmod(stat.S_IREAD)
        if os.name == "nt":
            before = self.snapshot(outside)
            for _ in range(2):
                self.restage(fail=True)
                self.assertEqual(self.snapshot(outside), before)
            sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)
        mode = sentinel.stat().st_mode
        self.restage()
        self.assertEqual((sentinel.read_text(), sentinel.stat().st_mode), ("unrelated content", mode))
        self.assertFalse(manifest.samefile(sentinel))

    def test_staging_starts_from_an_empty_bundle(self):
        self.write("alternate.bin", "from an inactive rule\n")
        # Earlier versions of staging read these lists. Old trees still hold them.
        for name in ("bundle-members.tsv", "bundle-layout.txt", "bundle-install-trace.json"):
            self.write(f"build/{name}", "d//Contents/Resources/stale\n")
        # The builder may spell the path of the stage in any valid way.
        self.configure(rule="inactive", options=[f"-DCMAKE_INSTALL_PREFIX={self.build}/../stage"])
        self.build_target("bundle-stage")
        self.audit_stage()

        resources = self.contents / "Resources"
        outside = self.outside()
        keep = outside / "keep.txt"
        beside = self.stage / "beside.txt"
        beside.write_bytes(b"unrelated content")
        names = ["extra-NOTFOUND", "0", "\u00e9t\u00e9 \u4e2d"]
        if os.name != "nt":
            names += ["semi;colon", "open[bracket", "back\\slash", "trailing ", "line\nbreak", "example.txt\n"]
        for request, kind in (("bundle-stage", "hard link"), ("bundle-archive", "directory")):
            with self.subTest(request):
                # Give the old bundle every kind of damage that Ninja cannot
                # see. Files outside the bundle must survive.
                (outside / "large.bin").hardlink_to(resources / "noise/large.bin")
                kept = {path: path.read_bytes() for path in (beside, *outside.iterdir())}
                self.change_unnoticed(resources / "example.txt")
                self.change_unnoticed(self.contents / ARCH / "juicer.ofx")
                (self.contents / "Legal/LICENSE").write_bytes(b"cut")
                (self.contents / "Legal/spektrafilm/README.md").unlink()
                (self.contents / "Legal/spektrafilm/README.md").mkdir()
                (resources / "stale").mkdir()
                (resources / "stale/alternate.bin").write_bytes(b"stale")
                self.place(resources / "outside", "link", outside)
                if os.name != "nt":
                    self.place(resources / "pipe", "pipe")
                    (self.contents / "Legal/NAME-AND-ARTWORK.md").unlink()
                    self.place(self.contents / "Legal/NAME-AND-ARTWORK.md", "link", keep)
                for name in names:
                    self.place(resources / name, kind, keep)
                if request == "bundle-stage":
                    self.restage()
                else:
                    self.assertNotIn("Staging Release", self.build_target())
                    self.audit_archive()
                self.assertEqual({path: path.read_bytes() for path in (beside, *outside.iterdir())}, kept)
                self.assertEqual({path.stat().st_nlink for path in kept}, {1})
                (outside / "large.bin").unlink()

        self.change_unnoticed(self.root / "Resources/noise/large.bin")
        self.restage()

    def test_staging_ignores_the_install_settings_of_the_caller(self):
        self.configure()
        elsewhere = self.build / "elsewhere"
        self.env.update(CMAKE_INSTALL_MODE="ABS_SYMLINK", DESTDIR=str(elsewhere))
        self.build_target("bundle-stage")
        self.audit_stage()
        self.build_target()
        self.audit_archive()
        self.assertFalse(elsewhere.exists())

    def test_defective_install_rules_are_refused(self):
        self.configure()
        outside = self.outside()
        member = self.contents / "Resources/example.txt"
        extra = self.contents / "Resources/extra"
        same = outside / "example.txt"
        same.write_bytes((self.root / "Resources/example.txt").read_bytes())
        link = f'file(REMOVE "{member.as_posix()}")\nfile(CREATE_LINK "{same.as_posix()}" "{member.as_posix()}"'
        recorded = {
            "extra member": f'file(WRITE "{extra.as_posix()}" "extra")',
            "altered member": f'file(APPEND "{member.as_posix()}" "altered")',
            "missing member": f'file(REMOVE "{member.as_posix()}")',
            "hard link": link + ")",
        }
        # The build record lists files and their bytes. It cannot show these, so
        # the producer must not accept a bundle that holds one.
        hidden = {"empty directory": f'file(MAKE_DIRECTORY "{extra.as_posix()}/empty")'}
        if os.name == "nt":
            native = [str(path).replace("/", "\\") for path in (extra, outside)]
            hidden["junction"] = f"execute_process(COMMAND cmd /c mklink /J [[{native[0]}]] [[{native[1]}]])"
        else:
            hidden["symlink"] = link + " SYMBOLIC)"
        hook = self.build / "install-hook.cmake"
        for name, fault in (recorded | hidden).items():
            with self.subTest(name):
                hook.write_text(fault, encoding="utf-8")
                self.build_target(fail=name in hidden)
                self.assertEqual((self.info.exists(), self.stamp.exists()), (name in recorded,) * 2)
                self.audit_archive(fail=True)
                hook.unlink()
                self.build_target()
                self.audit_archive()
        self.assertEqual(sorted(path.name for path in outside.iterdir()), ["example.txt", "keep.txt"])

    def test_archive_requests_use_the_current_inputs(self):
        self.configure()
        for target in ("bundle-stage", "bundle-archive"):
            with self.subTest(after=target):
                self.commit()
                self.build_target(target)
                # Ninja compares times, so it sees none of these changes.
                self.change_unnoticed(self.root / "Resources/example.txt")
                self.change_unnoticed(self.contents / "Resources/noise/large.bin")
                self.change_unnoticed(self.contents / ARCH / "juicer.ofx")
                self.assertNotIn("Staging Release", self.build_target())
                self.audit_archive()

    def test_archive_requests_replace_unsound_evidence(self):
        self.configure()
        self.build_target()
        records = (self.info, self.stamp)
        for name, paths, old, new in (
            ("one record", (self.info,), b"Purpose: ", b"Purpose: other "),
            ("line endings", (self.info,), *((b"\r\n", b"\n") if os.name == "nt" else (b"\n", b"\r\n"))),
            ("option", records, b"BUILD_TESTING: OFF", b"BUILD_TESTING: ON"),
            ("time", records, b"Packaged UTC: ", b"Packaged UTC: about "),
            ("digest", records, b"Archive SHA256: ", b"Archive SHA256: 0"),
            ("archive", (self.archive,), b"\x1f\x8b", b"altered"),
        ):
            with self.subTest(name):
                before = self.archive.stat().st_mtime_ns
                for path in paths:
                    data = path.read_bytes()
                    self.assertIn(old, data)
                    path.write_bytes(data.replace(old, new))
                self.assertNotIn("Staging Release", self.build_target())
                self.assertEqual(self.info.read_bytes(), self.stamp.read_bytes())
                self.assertNotEqual(self.archive.stat().st_mtime_ns, before)
                self.audit_archive()

    def test_interrupted_archive_requests_allow_retry(self):
        self.configure()
        self.build_target()
        hook = self.build / "install-hook.cmake"
        for name, fault in (
            ("installation", 'message(FATAL_ERROR "synthetic install failure")'),
            ("publication", f'file(MAKE_DIRECTORY "{self.info.as_posix()}")'),
        ):
            with self.subTest(name):
                hook.write_text(fault, encoding="utf-8")
                self.assertNotIn("Staging Release", self.build_target(fail=True))
                self.assertFalse(self.info.is_file() or self.stamp.exists())
                self.audit_archive(fail=True)
                hook.unlink()
                if name == "publication":
                    self.info.rmdir()
                self.assertIn("Staging Release", self.build_target())
                self.audit_archive()
        if os.name == "nt":
            member = self.contents / "Resources/example.txt"
            for target, path in (
                ("bundle-archive", member),
                ("bundle-stage", member),
                ("bundle-archive", self.info),
                ("bundle-archive", self.stamp),
            ):
                with self.subTest("open file", target=target, path=path.name):
                    if target == "bundle-stage":
                        self.commit()
                    before = self.snapshot(self.stage, self.stamp)
                    with path.open("rb"):
                        self.build_target(target, fail=True)
                    # Either the request changed nothing or no pair of records is left.
                    if self.info.exists() and self.stamp.exists():
                        self.assertEqual((path, self.snapshot(self.stage, self.stamp)), (self.info, before))
                    self.build_target()
                    self.audit_archive()

    def test_read_only_hard_links_keep_their_protection(self):
        self.configure()
        self.build_target("bundle-stage")
        sentinel = self.build / "sentinel"
        sentinel.write_bytes(b"unrelated content")
        # Windows changes the last three names unless a path starts like this.
        stage = Path(f"\\\\?\\{self.stage}") if os.name == "nt" else self.stage
        contents = stage / "juicer.ofx.bundle/Contents"
        names = ("leftover.bin", "zzz-tail", "trailing.", "trailing ", "example.txt.")
        links = [contents / "Legal/LICENSE", *(contents / "Resources" / name for name in names)]
        if os.name != "nt":
            # Removing one name leaves the mode of the file alone here.
            for link in links:
                link.unlink(missing_ok=True)
                link.hardlink_to(sentinel)
            sentinel.chmod(stat.S_IREAD)
            self.restage()
            self.assertEqual(sentinel.read_bytes(), b"unrelated content")
            self.assertEqual((stat.S_IMODE(sentinel.stat().st_mode), sentinel.stat().st_nlink), (stat.S_IREAD, 1))
            return
        for link in links:
            with self.subTest(link=link.name):
                link.unlink(missing_ok=True)
                link.hardlink_to(sentinel)
                sentinel.chmod(stat.S_IREAD)
                before = self.snapshot(stage, self.stamp, sentinel)
                self.commit()
                for target in ("bundle-stage", "bundle-archive"):
                    self.assertIn("Refusing to remove", self.build_target(target, fail=True))
                    self.assertEqual(self.snapshot(stage, self.stamp, sentinel), before)
                sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)
                link.unlink()
        # The check cannot list this directory, so it does not see the link in
        # it. The removal cannot list it either and must fail.
        closed = contents / "Resources/closed"
        closed.mkdir()
        (closed / "leftover.bin").hardlink_to(sentinel)
        sentinel.chmod(stat.S_IREAD)
        before = self.snapshot(sentinel)
        self.command("icacls", self.contents / "Resources/closed", "/deny", "*S-1-1-0:(RD)")
        try:
            for _ in range(2):
                self.assertIn("Error removing directory", self.restage(fail=True))
                self.assertEqual(self.snapshot(sentinel), before)
        finally:
            self.command("icacls", self.contents / "Resources/closed", "/remove:d", "*S-1-1-0")
        sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)
        self.build_target()
        self.audit_archive()

    @unittest.skipIf(os.name == "nt", "Windows files cannot be pipes")
    def test_pipes_cannot_block_a_request(self):
        self.configure()
        self.build_target()
        aside = self.build / "aside"
        request = ("timeout", "60", "cmake", "--build", "build", "--target")
        audit = ("timeout", "60", sys.executable, "scripts/check.py", "bundle", "--stage", self.stage)
        audit += ("--build-dir", self.build, "--require-archive")
        names = ("bundle-source.txt", "bundle-install.cmake", "bundle-inputs.tsv", "bundle-libraries.txt")
        for path in (self.info, self.stamp, self.archive, *(self.build / name for name in names)):
            with self.subTest(path=path.name):
                path.rename(aside)
                self.place(path, "pipe")
                for target in ("bundle-stage", "bundle-archive"):
                    self.assertIn("Not an ordinary bundle file", self.command(*request, target, fail=True))
                self.assertRegex(self.command(*audit, fail=True), "Not an ordinary|invalid")
                path.unlink()
                aside.rename(path)
        self.assertNotIn("Staging Release", self.build_target())

        with self.subTest("hashed files"):
            self.place(self.root / "native/pipe", "pipe")
            hook = self.build / "install-hook.cmake"
            hook.write_text(f'execute_process(COMMAND mkfifo "{self.contents}/pipe")', encoding="utf-8")
            self.command(*request, "bundle-archive")
            self.assertIn("unexpected staged member", self.command(*audit, fail=True))
            hook.unlink()
            self.command(*request, "bundle-archive")
            self.command(*audit)
        with self.subTest("consumer"):
            self.stamp.rename(aside)
            self.place(self.stamp, "pipe")
            output = self.command("timeout", "60", "cmake", "-DBUILD_TESTING=ON", "build", fail=True)
            self.assertIn("Missing or empty Release candidate input", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
