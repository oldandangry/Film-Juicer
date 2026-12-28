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
        self.held = self.stage / "juicer.ofx.bundle.held"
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
                if os.name != "nt":
                    resource = self.contents / "Resources/example.txt"
                    resource.unlink()
                    resource.symlink_to(self.root / "Resources/example.txt")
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
        if not fail:
            self.assertFalse(self.held.exists())
            self.command(sys.executable, "scripts/check.py", "bundle", "--stage", self.stage, "--build-dir", self.build)
        return output

    def test_restaging_keeps_only_verified_members(self):
        self.configure()
        self.build_target("bundle-stage")
        source = self.root / "Resources/noise/large.bin"
        member = self.contents / "Resources/noise/large.bin"
        data = source.read_bytes()
        original = member.stat()
        self.restage()
        self.assertEqual((member.stat().st_ino, member.stat().st_mtime_ns), (original.st_ino, original.st_mtime_ns))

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

        def leave_interrupted_refresh():
            held = self.held / member.relative_to(self.contents.parent)
            held.parent.mkdir(parents=True)
            member.rename(held)
            held.write_bytes(data[::-1])
            os.utime(held, ns=(original.st_atime_ns, original.st_mtime_ns))

        for damage in (alter, truncate, replace_with_directory, add_stale_member, leave_interrupted_refresh):
            with self.subTest(damage.__name__):
                damage()
                self.restage()
                self.assertEqual(member.read_bytes(), data)
                self.assertFalse((self.contents / "Resources/stale").exists())
        source.write_bytes(data[::-1])
        self.restage()
        self.assertEqual(member.read_bytes(), data[::-1])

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

        for fault in ("add-member", "alter-member"):
            with self.subTest(fault):
                (self.build / fault).touch()
                self.assertIn("A clean stage does not match its rules", self.restage(fail=True))
                self.build_target(fail=True)
                self.assertFalse(self.info.exists() or self.stamp.exists() or self.archive.exists())
                (self.build / fault).unlink()
                self.restage()

        # This rule is in the install program, which never runs it.
        self.configure(rule="excluded")
        for seeded in (False, True):
            with self.subTest("excluded rule", seeded=seeded):
                if seeded:
                    stale.parent.mkdir()
                    stale.write_bytes(data)
                self.restage()
                self.assertFalse(stale.parent.exists())
        self.configure()
        self.build_target()
        self.audit_archive()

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

        # An interrupted refresh left the same bytes, now linked elsewhere.
        member.unlink()
        leftover = self.held / member.relative_to(self.contents.parent)
        leftover.parent.mkdir(parents=True)
        leftover.hardlink_to(alias)
        self.restage()
        self.assertFalse(member.samefile(alias))

        # The linked directory holds exactly the expected bytes.
        member.unlink()
        member.parent.rmdir()
        if os.name == "nt":
            self.command("cmd", "/c", "mklink", "/J", member.parent, outside)
        else:
            member.parent.symlink_to(outside)
        self.assertTrue(member.samefile(alias))
        self.restage()
        self.assertFalse(member.parent.is_symlink() or member.parent.is_junction())
        self.assertFalse(member.samefile(alias))
        self.assertEqual(alias.read_bytes(), data)

        if os.name != "nt":
            member.unlink()
            member.symlink_to(alias)
            self.restage()
            self.assertFalse(member.is_symlink())
            self.assertEqual(alias.read_bytes(), data)

    def test_restaging_protects_read_only_hard_links(self):
        self.configure()
        self.build_target("bundle-stage")
        sentinel = self.build / "sentinel"
        refused = os.name == "nt"  # Elsewhere removing one name leaves the mode alone.
        for link in (self.held, self.held / "Contents/leftover.bin", self.contents / "Resources/leftover.bin"):
            with self.subTest(link=link.relative_to(self.stage)):
                sentinel.write_bytes(b"unrelated content")
                link.parent.mkdir(parents=True, exist_ok=True)
                link.hardlink_to(sentinel)
                sentinel.chmod(stat.S_IREAD)
                for _ in range(2):
                    self.restage(fail=refused)
                    self.assertEqual(sentinel.read_bytes(), b"unrelated content")
                    self.assertFalse(sentinel.stat().st_mode & stat.S_IWRITE)
                    self.assertEqual(link.exists(), refused)
                sentinel.chmod(stat.S_IREAD | stat.S_IWRITE)
                link.unlink(missing_ok=True)
                self.restage()
        # A read-only file without another name is an ordinary old member.
        (self.contents / "Resources/example.txt").chmod(stat.S_IREAD)
        self.restage()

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
        if os.name == "nt":
            # An open handle prevents removal of the old tree.
            with (self.contents / "Resources/example.txt").open("rb"):
                self.restage(fail=True)
            self.restage()


if __name__ == "__main__":
    unittest.main(verbosity=2)
