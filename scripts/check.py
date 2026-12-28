#!/usr/bin/env python3
"""Run independent source, compiler and package checks."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import posixpath
import re
import shlex
import subprocess
import sys
import tarfile
import tomllib
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIRS = {"native", "src", "tests"}
TRANSLATIONS = {".c", ".cc", ".cpp", ".cxx", ".cu"}
HEADERS = {".h", ".hh", ".hpp", ".hxx", ".cuh", ".inc", ".inl", ".ixx"}
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
DEPENDENCIES = {
    "film-juicer-core": {"libm", "serde", "serde_json", "triomphe"},
    "film-juicer-plugin": {"film-juicer-core"},
}
RUST_NOTICE_RELEASES = {
    "itoa": "1.0.18",
    "libm": "0.2.15",
    "memchr": "2.8.3",
    "proc-macro2": "1.0.107",
    "quote": "1.0.47",
    "serde": "1.0.229",
    "serde_core": "1.0.229",
    "serde_derive": "1.0.229",
    "serde_json": "1.0.151",
    "syn": "3.0.6",
    "triomphe": "0.1.17",
    "unicode-ident": "1.0.26",
    "zmij": "1.0.23",
}


def run(command, *, cwd=ROOT, capture=False):
    return subprocess.run(
        [str(argument) for argument in command],
        cwd=cwd,
        text=True,
        check=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout


def pinned(executable, version_argument, pattern):
    version = run([executable, version_argument], capture=True)
    if not re.search(pattern, version, re.MULTILINE):
        raise ValueError(f"unexpected {executable} version: {version.strip()}")
    return executable


def git_paths(*arguments):
    output = subprocess.run(["git", *arguments, "-z"], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout
    return {Path(path) for path in output.decode("utf-8").split("\0") if path}


def source_paths(base=None):
    if base is None:
        paths = git_paths("ls-files", "--cached", "--others", "--exclude-standard")
    else:
        paths = git_paths("diff", "--name-only", "--diff-filter=ACMRT", base)
        paths |= git_paths("ls-files", "--others", "--exclude-standard")
    return sorted(path for path in paths if (ROOT / path).is_file())


def native_paths(paths):
    return [
        path
        for path in paths
        if path.parts[0] in NATIVE_DIRS
        and path.suffix in TRANSLATIONS | HEADERS
        and not set(path.parts) & {"fixtures", "generated", "vendor", "vendored"}
    ]


def check_format(args):
    paths = [Path(p) for p in args.files] if args.files else source_paths(args.base)
    if args.files:
        paths = [path.resolve().relative_to(ROOT) for path in paths]
    paths = native_paths(paths)
    if paths:
        formatter = pinned(args.clang_format, "--version", r"clang-format version 22\.")
        flags = ["-i"] if args.fix else ["--dry-run", "--Werror"]
        # Limit command length on Windows.
        for start in range(0, len(paths), 100):
            run([formatter, "--style=file", *flags, *paths[start : start + 100]])


# Only logging has general file and environment access.
HOST_ACCESS_OWNER = "src/Logging.cpp"
HOST_ACCESS = re.compile(
    r"#\s*include\s*<(?:filesystem|fstream|fcntl\.h|io\.h)>|"
    r"\b(?:_?w?getenv(?:_s)?|secure_getenv|_w?dupenv_s|_?environ|GetEnvironment(?:Variable|Strings)[AW]?|"
    r"_?w?f(?:re|s)?open(?:_s)?|CreateFile(?:2|[AW])?|std::w?[io]?fstream|std::filesystem)\b"
)
# Match only the API name so the line numbers and every other access survive the exception.
CUFFT_IDENTITY_OPEN = re.compile(
    r"\bCreateFileW(?=\s*\(\s*\w+(?:\.c_str\(\))?\s*,\s*FILE_READ_ATTRIBUTES\s*,"
    r"\s*FILE_SHARE_READ\s*\|\s*FILE_SHARE_WRITE\s*\|\s*FILE_SHARE_DELETE\s*,"
    r"\s*nullptr\s*,\s*OPEN_EXISTING\s*,\s*0\s*,\s*nullptr\s*\))"
)
COMMENT_OR_LITERAL = re.compile(
    r"//[^\n]*|/\*.*?(?:\*/|\Z)|"
    r"R\"([^\s()\\]*)\(.*?\)\1\"|\"(?:\\.|[^\"\\\n])*\"|'(?:\\[^\n][^'\n]*|[^'\\\n])'",
    re.DOTALL,
)
SUPPRESSION = re.compile(r"NOLINT(?!END)(?:NEXTLINE|BEGIN)?(?:\([^)]*\))?\W*(?P<reason>\w?)")


def native_line_problem(path, line, code, previous):
    """Name the rule a native source line breaks, if any. Its code has no comments or literals."""
    if line.rstrip(" \t") != line:
        return "trailing whitespace"
    if re.search(r"^(<<<<<<< |=======$|>>>>>>> |\|\|\|\|\|\|\| )", line):
        return "conflict marker"
    if re.search(r"\b(?:std::endl|JUICER_TESTS|JUICER_BUILD_VALIDATION)\b", line):
        return "std::endl or a retired build flag"
    if path.suffix in HEADERS and re.match(r"^\s*using\s+namespace\b", line):
        return "using namespace in a header"
    suppression = SUPPRESSION.search(line)
    if suppression and not suppression["reason"]:
        if not re.match(r"\s*//.*\w", previous) or "NOLINT" in previous:
            return "NOLINT without a reason beside it or in a // comment on the line above"
    if path.parts[0] in {"src", "native"} and path.as_posix() != HOST_ACCESS_OWNER and HOST_ACCESS.search(code):
        return "file or environment access outside logging or the cuFFT identity check"
    return None


def native_problems(path, text):
    """Each native source line that breaks a rule, with its number and the rule."""
    code = COMMENT_OR_LITERAL.sub(lambda match: " " + "\n" * match[0].count("\n"), text)
    if path.as_posix() == "src/Cuda/Diffusion/CufftBinding.cpp":
        code = CUFFT_IDENTITY_OPEN.sub("", code)
    problems = []
    previous = ""
    for number, (line, line_code) in enumerate(zip(text.split("\n"), code.split("\n"), strict=True), 1):
        if problem := native_line_problem(path, line, line_code, previous):
            problems.append(f"{path.as_posix()}:{number}: {problem}: {line.strip()}")
        previous = line
    return problems


def private_references(root=ROOT):
    """Tracked lines that name private workbench paths. Fixture JSON may record them as provenance."""
    # Bracket expressions keep these searches from finding themselves.
    names = "[.]juicer-local|AGENTS[.]md|Archive[O]ldTestingFiles"
    # The ignored folders in the project root. The link check already covers Markdown.
    root_folders = r"(^|[^[:alnum:]_./\}-]|[.][/\]|SOURCE_DIR[}]/)(tools|validation)[/\]"
    exclusions = (".gitignore", "ruff.toml", "**/*fixtures*/**/*.json")
    found = []
    for pattern, excluded in ((names, exclusions), (root_folders, (*exclusions, "**/*.md"))):
        pathspecs = [f":(exclude,glob){path}" for path in excluded]
        result = subprocess.run(
            ["git", "grep", "-nIE", pattern, "--", ".", *pathspecs],
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
        if result.returncode > 1:  # 1 means no match
            raise ValueError(f"git grep failed: {result.stderr.strip()}")
        found += result.stdout.splitlines()
    return found


# A fence of backticks has no further backtick on its opening line.
FENCED_CODE = re.compile(r"^[ \t]*(`{3,}(?=[^`\n]*$)|~{3,}).*?(?:^[ \t]*\1|\Z)", re.MULTILINE | re.DOTALL)
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(?:[^\n]|\n(?!\s*\n))+?(?<!`)\1(?!`)")
# An inline link or reference definition, then an HTML attribute.
LINK = re.compile(
    r"(?:\]\(|^ {0,3}\[(?!\^)[^]\n]+\]:)\s*(?:<([^>\n]+)>|((?:\([^()\s]*\)|[^()\s])+))|\b(?:src|href)=\"([^\"]+)\"",
    re.MULTILINE,
)


def heading_anchors(text):
    """The fragment GitHub gives each Markdown heading. A repeated heading gets a numbered one."""
    anchors = set()
    for heading in re.findall(r"^ {0,3}#+[ \t]+(.+?)[ \t]*#*$", text, re.MULTILINE):
        title = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", heading).lower()
        anchor = slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
        repeat = 0
        while anchor in anchors:
            repeat += 1
            anchor = f"{slug}-{repeat}"
        anchors.add(anchor)
    return anchors


def broken_links(documents, tracked):
    """Local links in Markdown documents, given as text by path, that lead to no tracked path or heading."""
    texts = {path: FENCED_CODE.sub("", text) for path, text in documents.items()}
    targets = {path.as_posix() for path in tracked} | {
        parent.as_posix() for path in tracked for parent in PurePosixPath(path).parents
    }
    broken = []
    for path, text in texts.items():
        for match in LINK.finditer(CODE_SPAN.sub("`", text)):
            link = match[1] or match[2] or match[3]
            if re.match(r"[a-z][a-z+.-]*:", link, re.IGNORECASE):
                continue
            file, _, anchor = link.partition("#")
            base = "" if file.startswith("/") else path.parent.as_posix()
            target = posixpath.normpath(posixpath.join(base, unquote(file).lstrip("/"))) if file else path.as_posix()
            if target not in targets:
                broken.append(f"{path.as_posix()}: link to an untracked or missing path: {link}")
            elif anchor and Path(target) in texts and unquote(anchor) not in heading_anchors(texts[Path(target)]):
                broken.append(f"{path.as_posix()}: link to a missing heading: {link}")
    return broken


def check_hygiene(args):
    run(["git", "diff", "--check", args.base or "HEAD"])
    failed = []
    for path in native_paths(source_paths(args.base)):
        failed += native_problems(path, (ROOT / path).read_text(encoding="utf-8"))
    failed += [f"{line} (private workbench path)" for line in private_references()]
    tracked = [path for path in git_paths("ls-files") if (ROOT / path).is_file()]
    documents = {
        path: (ROOT / path).read_text(encoding="utf-8")
        for path in sorted(tracked)
        if path.suffix == ".md" and path.parts[0] != "third_party"
    }
    failed += broken_links(documents, tracked)
    if failed:
        raise ValueError("source hygiene violations:\n" + "\n".join(failed))
    shipping_json = [
        path
        for path in native_paths(source_paths())
        if path.parts[0] in {"src", "native"} and "nlohmann/json.hpp" in (ROOT / path).read_text(encoding="utf-8")
    ]
    if shipping_json:
        raise ValueError(f"shipping sources include the test-only nlohmann header: {shipping_json}")


def check_tooling(args):
    tests = unittest.TestSuite()
    for directory, pattern in (("tests/tooling", "test*.py"), ("tests/grain", "test_generate_film_bank.py")):
        selection = unittest.TestLoader().discover(str(ROOT / directory), pattern=pattern)
        if selection.countTestCases() == 0:
            raise ValueError(f"no tooling tests discovered in {directory} matching {pattern}")
        tests.addTests(selection)
    if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
        raise ValueError("tooling tests failed")
    ruff = pinned(args.ruff, "--version", r"^ruff 0\.15\.22$")
    run([ruff, "check", "--no-cache"])
    run([ruff, "format", "--check", "--no-cache"])
    shellcheck = pinned(args.shellcheck, "--version", r"^version: 0\.11\.0$")
    actionlint = pinned(args.actionlint, "-version", r"^1\.7\.12$")
    scripts = [path for path in source_paths() if path.parts[0] in {"scripts", "tests"} and path.suffix == ".sh"]
    run([shellcheck, "--external-sources", "--source-path=SCRIPTDIR", *scripts])
    run([actionlint, "-shellcheck", shellcheck, "-pyflakes", ""])


def rust_notices():
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    external = [package for package in lock["package"] if "source" in package]
    releases = {package["name"]: package["version"] for package in external}
    if len(external) != len(releases) or releases != RUST_NOTICE_RELEASES:
        raise ValueError(f"Cargo.lock notice allowlist differs: {releases}")
    notice_dir = ROOT / "third_party/rust"
    provenance = (notice_dir / "PROVENANCE.md").read_text(encoding="utf-8")
    hashes = dict(re.findall(r"\|\s*\[[^]]+\]\(([^)]+)\)\s*\|\s*\x60([a-f0-9]{64})\x60", provenance))
    for package in external:
        name, version = package["name"], package["version"]
        if package["source"] != REGISTRY or package["checksum"] not in provenance:
            raise ValueError(f"invalid notice provenance for {name} {version}")
        if not any(path.startswith(f"{name}-{version}/") for path in hashes):
            raise ValueError(f"missing notice for {name} {version}")
    actual = {path.relative_to(notice_dir).as_posix() for path in notice_dir.rglob("*") if path.is_file()}
    if actual != set(hashes) | {"PROVENANCE.md"}:
        raise ValueError("Rust notice files differ from recorded provenance")
    for path, expected in hashes.items():
        if digest(notice_dir / path) != expected:
            raise ValueError(f"modified Rust notice: {path}")
    return actual


def check_rust(args):
    cargo = args.cargo
    rust_notices()
    toolchain = tomllib.loads((ROOT / "rust-toolchain.toml").read_text(encoding="utf-8"))["toolchain"]["channel"]
    pinned(cargo, "--version", rf"^cargo {re.escape(toolchain)} ")
    run([cargo, "fmt", "--all", "--", "--check"])
    metadata = json.loads(run([cargo, "metadata", "--locked", "--format-version", "1"], capture=True))
    packages = {package["id"]: package for package in metadata["packages"]}
    resolved = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    members = [packages[member] for member in metadata["workspace_members"]]
    if {package["name"] for package in members} != DEPENDENCIES.keys() or len(members) != len(DEPENDENCIES):
        raise ValueError("unexpected Cargo workspace membership")
    for member in members:
        name = member["name"]
        manifest = ROOT / "rust" / name / "Cargo.toml"
        if Path(member["manifest_path"]).resolve() != manifest or member["links"]:
            raise ValueError(f"unexpected layout or native linkage for {name}")
        if any("custom-build" in target["kind"] for target in member["targets"]):
            raise ValueError(f"{name} must leave native build ownership with CMake")
        if not tomllib.loads(manifest.read_text(encoding="utf-8")).get("lints", {}).get("workspace"):
            raise ValueError(f"{name} must inherit workspace lints")
        if {dependency["name"] for dependency in member["dependencies"]} != DEPENDENCIES[name]:
            raise ValueError(f"unexpected direct dependencies for {name}")
        for dependency in member["dependencies"]:
            source = None if dependency["name"] == "film-juicer-core" else REGISTRY
            if dependency["kind"] is not None or dependency["source"] != source:
                raise ValueError(f"unexpected dependency kind or source for {name}: {dependency['name']}")
        for edge in resolved[member["id"]]["deps"]:
            dependency = packages[edge["pkg"]]
            if dependency["name"] == "film-juicer-core":
                if Path(dependency["manifest_path"]).resolve() != ROOT / "rust/film-juicer-core/Cargo.toml":
                    raise ValueError("plugin resolves a non-workspace core")
            elif dependency["name"] not in DEPENDENCIES[name] or dependency["source"] != REGISTRY:
                raise ValueError(f"unexpected resolved dependency for {name}: {dependency['name']}")
    if "#![forbid(unsafe_code)]" not in (ROOT / "rust/film-juicer-core/src/lib.rs").read_text(encoding="utf-8"):
        raise ValueError("film-juicer-core must forbid unsafe code")
    command = [cargo, "clippy", "--workspace", "--locked", "--all-targets"]
    if args.release:
        command += ["--release"]
    run([*command, "--", "-D", "warnings"])


@dataclass(frozen=True)
class CompilationEntry:
    path: str
    directory: Path
    arguments: tuple[str, ...]


def split_command(command):
    if os.name != "nt":
        return tuple(shlex.split(command))
    # Windows CMake uses native quoting, including attached -I"paths with spaces".
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    split = shell32.CommandLineToArgvW
    split.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_int)]
    split.restype = ctypes.POINTER(ctypes.c_wchar_p)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    count = ctypes.c_int()
    memory = split(command, ctypes.byref(count))
    if not memory:
        raise ValueError("cannot parse Windows compiler command")
    try:
        return tuple(memory[index] for index in range(count.value))
    finally:
        kernel32.LocalFree(memory)


def cuda_frontend_arguments(root: Path, entry: CompilationEntry) -> tuple[Path, Path, list[str]]:
    """Translate the supported CMake/NVCC dialect; never discard unknown options."""
    arguments = entry.arguments
    if not arguments or Path(arguments[0]).name.lower() not in {"nvcc", "nvcc.exe"}:
        raise ValueError(f"CUDA entry must invoke NVCC directly: {entry.path}")
    nvcc = (entry.directory / arguments[0]).resolve()
    frontend: list[str] = []
    host: Path | None = None
    architectures: set[str] = set()
    language = False
    source = False
    exception_mode = False
    runtime = None
    runtime_options = {"MD": "dll", "MDd": "dll_dbg", "MT": "static"}
    index = 1
    while index < len(arguments):
        argument = arguments[index]
        index += 1

        def operand(option: str = argument) -> str:
            nonlocal index
            if index == len(arguments):
                raise ValueError(f"missing operand for {option}: {entry.path}")
            value = arguments[index]
            index += 1
            return value

        if argument.startswith(("-D", "-U", "-I")):
            value = argument[2:] or operand()
            frontend.extend([argument[:2], value])
        elif argument == "-isystem":
            frontend.extend([argument, operand()])
        elif argument.startswith("-isystem="):
            frontend.extend(["-isystem", argument.partition("=")[2]])
        elif argument in {"-std=c++20", "--std=c++20"}:
            frontend.append("-std=c++20")
            language = True
        elif argument.startswith(("-ccbin=", "--compiler-bindir=")):
            host = (entry.directory / argument.partition("=")[2]).resolve()
        elif argument.startswith("--generate-code="):
            architectures.add(argument.partition("=")[2])
        elif argument.startswith("-Xcompiler="):
            # NVCC accepts comma-separated options and CMake's quoted groups.
            for flag in argument.partition("=")[2].replace(",", " ").split():
                if os.name == "nt":
                    option = flag.removeprefix("/").removeprefix("-")
                    if option == "EHsc":
                        exception_mode = True
                    elif option in runtime_options:
                        if runtime is not None and runtime != option:
                            raise ValueError(
                                f"conflicting CUDA host runtime options {runtime} and {option}: {entry.path}"
                            )
                        runtime = option
                    elif option in {"O2", "Od"}:
                        frontend.append("-O2" if option == "O2" else "-O0")
                    elif option in {"Ob0", "Ob2", "Oi", "Gy", "Gw", "GF", "RTC1", "Z7", "FS"} or option.startswith(
                        "Fd"
                    ):
                        # Inlining, object layout, runtime instrumentation and PDB output only.
                        continue
                    else:
                        raise ValueError(f"unsupported CUDA host option {flag}: {entry.path}")
                elif flag in {"-fPIC", "-fPIE", "-fvisibility=hidden"}:
                    frontend.append(flag)
                else:
                    raise ValueError(f"unsupported CUDA host option {flag}: {entry.path}")
        elif argument == "-x":
            if operand() != "cu":
                raise ValueError(f"CUDA entry must use -x cu: {entry.path}")
        elif argument == "-c":
            source_path = (entry.directory / operand()).resolve()
            if source_path == (root / entry.path).resolve():
                source = True
            else:
                raise ValueError(f"CUDA source operand differs from database file: {entry.path}")
        elif argument == "-o":
            operand()
        elif argument in {"-g", "-O0", "-O1", "-O2", "-O3"}:
            frontend.append(argument)
        elif argument in {"-forward-unknown-to-host-compiler", "--cudart=hybrid", "-Xptxas=-O3", "-lineinfo"}:
            # Driver dispatch, runtime linking, assembler optimization and line tables do not configure the AST.
            continue
        else:
            raise ValueError(f"unsupported NVCC option {argument}: {entry.path}")
    if not language or not source or host is None:
        raise ValueError(f"CUDA entry requires C++20, a source operand and an explicit host compiler: {entry.path}")
    if architectures != {"arch=compute_75,code=[sm_75]", "arch=compute_75,code=[compute_75]"}:
        raise ValueError(f"CUDA entry requires the qualified sm_75/compute_75 architecture pair: {entry.path}")
    if os.name == "nt":
        if host.name.lower() != "cl.exe" or not exception_mode or runtime is None:
            raise ValueError(f"CUDA Windows entry requires MSVC, /EHsc and /MT, /MD or /MDd: {entry.path}")
        frontend.extend(
            [
                "-fms-runtime-lib=" + runtime_options[runtime],
                "-fms-extensions",
                "-fms-compatibility",
                "-fdelayed-template-parsing",
            ]
        )
    elif not re.fullmatch(r"(?:[\w-]+-)?g\+\+-13", host.name):
        raise ValueError(f"CUDA Linux entry requires the GCC 13 host compiler: {entry.path}")
    return (
        nvcc,
        host,
        ["-xcuda", f"--cuda-path={nvcc.parent.parent}", "--cuda-gpu-arch=sm_75", "-fexceptions", *frontend],
    )


def prepare_cuda_overlay(root: Path, log_dir: Path) -> Path:
    """Keep Clang 22/CUDA 13.2 parsing adaptations out of product include paths."""
    overlay = log_dir / "cuda-include"
    (overlay / "openrand").mkdir(parents=True, exist_ok=True)
    (overlay / "texture_fetch_functions.h").write_text(
        "// CUDA 13 removed this header; Clang 22's runtime wrapper still includes it.\n#pragma once\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        (overlay / "cmath").write_text(
            "// MSVC 14.44's std::lerp calls fma(long double), which Clang's CUDA headers do not declare.\n"
            "#pragma once\n"
            "namespace std { __attribute__((device)) long double fma(long double, long double, long double); }\n"
            "#include_next <cmath>\n",
            encoding="utf-8",
        )
    vendor = root / "third_party/openrand/util.h"
    try:
        text = vendor.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read CUDA analysis input: {vendor}: {exc}") from exc
    condition = "#ifdef __CUDA_ARCH__\n"
    if text.count(condition) != 1:
        raise ValueError("OpenRAND CUDA attribute guard changed; review the Clang analysis adaptation")
    # Clang parses both host/device callables in the same pass. Retain the vendor's
    # entire implementation and license; only make its attributes visible in both passes.
    (overlay / "openrand/util.h").write_text(
        text.replace(condition, "#if defined(__CUDACC__)\n"),
        encoding="utf-8",
    )
    return overlay


def compilation_entries(build, *, require_producer=False):
    # A failed reconfigure can update the cache without regenerating the database.
    # Instrumented tests also compile product sources, so check the owning targets.
    missing_targets = set()
    if require_producer:
        missing_targets = {build / "CMakeFiles/juicer_native.dir", build / "CMakeFiles/juicer_host.dir"}
    raw_entries = json.loads((build / "compile_commands.json").read_text(encoding="utf-8"))
    entries = []
    for raw in raw_entries:
        directory = Path(raw["directory"])
        path = (directory / raw["file"]).resolve()
        if not path.is_relative_to(ROOT) or not native_paths([path.relative_to(ROOT)]):
            continue
        if missing_targets and directory.resolve() == build and isinstance(raw.get("output"), str):
            output = (directory / raw["output"]).resolve()
            if output.suffix in {".o", ".obj"}:
                missing_targets.difference_update(output.parents)
        arguments = tuple(raw["arguments"]) if "arguments" in raw else split_command(raw["command"])
        entries.append(CompilationEntry(path.relative_to(ROOT).as_posix(), directory, arguments))
    if missing_targets:
        targets = ", ".join(sorted(target.stem for target in missing_targets))
        raise ValueError(
            f"Full analysis requires a producer compile database. Missing object outputs for {targets} in {build}. "
            "Regenerate Release with testing and benchmarks OFF or Debug with testing ON."
        )
    if not entries:
        raise ValueError(f"no Film-Juicer translation units in {build}")
    return entries


def check_tidy(args):
    build = args.build_dir.resolve()
    if not args.files:
        cache = build / "CMakeCache.txt"
        if (
            not cache.is_file()
            or "JUICER_RELEASE_CONSUMER:INTERNAL=OFF" not in cache.read_text(encoding="utf-8").splitlines()
        ):
            raise ValueError(
                "Full analysis requires a producer compile database. Configure Release with testing and benchmarks OFF "
                "or Debug with testing ON. In a Release consumer, select explicit files for test variants only."
            )
    entries = compilation_entries(build, require_producer=not args.files)
    selected = {Path(path).resolve().relative_to(ROOT).as_posix() for path in args.files}
    missing = selected - {entry.path for entry in entries}
    if missing:
        raise ValueError(f"files absent from the configured compile database: {sorted(missing)}")
    tidy = pinned(args.clang_tidy, "--version", r"(?:LLVM|clang-tidy) version 22\.")
    run([tidy, "--verify-config"])
    entries = [entry for entry in entries if not selected or entry.path in selected]
    # clang-tidy reads every native compile variant for a named C or C++ file.
    native = {entry.path for entry in entries if Path(entry.path).suffix != ".cu"}
    # The largest files take minutes, so start them first instead of waiting for one at the end.
    native = sorted(native, key=lambda path: (-(ROOT / path).stat().st_size, path))
    with TemporaryDirectory(prefix="juicer-clang-cuda-") as temporary:
        overlay = prepare_cuda_overlay(ROOT, Path(temporary))
        commands = [([tidy, "-p", build, "--warnings-as-errors=*", ROOT / path], ROOT) for path in native]
        for entry in dict.fromkeys(entry for entry in entries if Path(entry.path).suffix == ".cu"):
            _, host, arguments = cuda_frontend_arguments(ROOT, entry)
            if os.name != "nt":
                library = Path(run([host, "-print-file-name=libstdc++.so"], capture=True).strip())
                if not library.is_file():
                    raise ValueError(f"GCC runtime for Clang CUDA analysis is unavailable: {library}")
                arguments.insert(0, f"--gcc-install-dir={library.parent}")
            # The build gives NVCC no warning flags, so the analysis checks CUDA sources for them.
            # The two exceptions are notices about the analysis setup, not the source.
            warnings = [
                "-Wall",
                "-Wextra",
                "-Wno-unknown-cuda-version",
                "-Wno-delayed-template-parsing-in-cxx20",
            ]
            flags = ["-D_NV_RSQRT_SPECIFIER=", "-I", str(overlay), *arguments, *warnings]
            # NVCC compiles each source for the GPU and the host, and __CUDA_ARCH__ is only defined for the GPU.
            # Clang analyzes the GPU side unless told otherwise.
            for side in ([], ["--cuda-host-only"]):
                commands.append(
                    (
                        [
                            tidy,
                            "--warnings-as-errors=*",
                            ROOT / entry.path,
                            "--",
                            *flags,
                            *side,
                        ],
                        entry.directory,
                    )
                )
        scope = " for selected files (configured variants only)" if selected else ""
        print(f"Analyzing {len(commands)} compile invocations{scope}", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as workers:

            def analyze(command, directory):
                arguments = [str(argument) for argument in command]
                return subprocess.run(
                    arguments, cwd=directory, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
                )

            failures = 0
            # Parallel runs would mix their lines if they wrote to the terminal themselves.
            for analysis in as_completed([workers.submit(analyze, *command) for command in commands]):
                result = analysis.result()
                sys.stdout.buffer.write(result.stdout)
                sys.stdout.flush()
                failures += result.returncode != 0
        if failures:
            raise ValueError(f"clang-tidy failed for {failures} of {len(commands)} compile invocations")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def runtime_resources():
    path = ROOT / "cmake/JuicerResources.cmake"
    config = path.read_text(encoding="utf-8", newline="").replace("\r\n", "\n")
    # Leave bracket-comment openers intact so the literal grammar rejects them.
    config = re.sub(r"(?m)^[ \t]*#(?!\[=*\[)[^\n]*", "", config)
    match = re.fullmatch(r"[ \t\n]*set\(JUICER_RUNTIME_RESOURCES[ \t\n]+([^()]+)\)[ \t\n]*", config)
    if not match:
        raise ValueError(f"{path}: expected one literal resource list in set(JUICER_RUNTIME_RESOURCES ...)")
    resources = re.findall(r"[^ \t\n]+", match[1])
    component = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
    for resource in resources:
        if not re.fullmatch(rf"{component}(?:/{component})*", resource):
            raise ValueError(f"invalid runtime resource path: {resource}")
    if not resources or len(resources) != len(set(resources)):
        raise ValueError("runtime resource list is empty or contains duplicates")
    return resources


def bundle_notices(platform):
    notices = {
        "LICENSE": "LICENSE",
        "NAME-AND-ARTWORK.md": "NAME-AND-ARTWORK.md",
        "fotufilm/NOTICE.md": "Resources/grain/portra-400/NOTICE.md",
        "fotufilm/EKTAR-100-NOTICE.md": "Resources/grain/ektar-100/NOTICE.md",
        "fotufilm/C200-NOTICE.md": "Resources/grain/c200/NOTICE.md",
        "fotufilm/PRO-400H-NOTICE.md": "Resources/grain/pro-400h/NOTICE.md",
        "fotufilm/XTRA-400-NOTICE.md": "Resources/grain/xtra-400/NOTICE.md",
        "fotufilm/ULTRAMAX-400-NOTICE.md": "Resources/grain/ultramax-400/NOTICE.md",
        "fotufilm/VERITA-200D-NOTICE.md": "Resources/grain/verita-200d/NOTICE.md",
        "fotufilm/VISION3-250D-NOTICE.md": "Resources/grain/vision3-250d/NOTICE.md",
        "fotufilm/VISION3-500T-NOTICE.md": "Resources/grain/vision3-500t/NOTICE.md",
        "fotufilm/VISION3-50D-NOTICE.md": "Resources/grain/vision3-50d/NOTICE.md",
        "fotufilm/VISION3-200T-NOTICE.md": "Resources/grain/vision3-200t/NOTICE.md",
        "fotufilm/PORTRA-160-NOTICE.md": "Resources/grain/portra-160/NOTICE.md",
        "fotufilm/PORTRA-800-NOTICE.md": "Resources/grain/portra-800/NOTICE.md",
        "fotufilm/PORTRA-800-PUSH1-NOTICE.md": "Resources/grain/portra-800-push1/NOTICE.md",
        "fotufilm/PORTRA-800-PUSH2-NOTICE.md": "Resources/grain/portra-800-push2/NOTICE.md",
        "fotufilm/PROVIA-100F-NOTICE.md": "Resources/grain/provia-100f/NOTICE.md",
        "fotufilm/EKTACHROME-100-NOTICE.md": "Resources/grain/ektachrome-100/NOTICE.md",
        "fotufilm/KODACHROME-64-NOTICE.md": "Resources/grain/kodachrome-64/NOTICE.md",
        "fotufilm/VELVIA-100-NOTICE.md": "Resources/grain/velvia-100/NOTICE.md",
        "fotufilm/GOLD-200-NOTICE.md": "Resources/grain/gold-200/NOTICE.md",
        **{f"ofxs/{name}": f"third_party/ofxs/Legal/{name}" for name in ("OpenFX-LICENSE.txt", "OFXS-LICENSE.txt")},
    }
    vendor_notices = [
        "fotufilm/LICENSE.Fotufilm",
        "fotufilm/ENGINE-NOTICE.md",
        "ofxs/PROVENANCE.json",
        "openrand/LICENSE.MIT",
        "spektrafilm/SPEKTRAFILM_LICENSE.txt",
        "spektrafilm/README.md",
        *(f"rust/{name}" for name in rust_notices()),
    ]
    if platform == "Win64":
        vendor_notices.append("msvc-runtime/PROVENANCE.md")
    else:
        vendor_notices.extend(
            [
                "gcc-runtime/PROVENANCE.md",
                "gcc-runtime/GPL-3.0-only.txt",
                "gcc-runtime/GCC-RUNTIME-LIBRARY-EXCEPTION-3.1.txt",
            ]
        )
    notices.update({name: f"third_party/{name}" for name in vendor_notices})
    return {f"Contents/Legal/{name}": ROOT / source for name, source in notices.items()}


OFX_EXPORTS = {"OfxGetNumberOfPlugins", "OfxGetPlugin"}
WINDOWS_RUNTIME_DLLS = {"cudart64_13.dll", "cufft64_12.dll"}
CUFFT_EXPORTS = {
    "cufftCreate",
    "cufftSetAutoAllocation",
    "cufftMakePlanMany",
    "cufftSetWorkArea",
    "cufftSetStream",
    "cufftExecR2C",
    "cufftExecC2R",
    "cufftDestroy",
}
WINDOWS_SYSTEM_DLLS = {"kernel32.dll", "ntdll.dll", "bcryptprimitives.dll", "ucrtbase.dll"}


def bundle_build_inputs(build, platform):
    module = f"Contents/{platform}/juicer.ofx"
    required = {module, "Contents/Legal/CUDA/CUDA-LICENSE.txt", "Contents/Legal/CUDA/cuFFT-LICENSE.txt"}
    if platform == "Win64":
        required.update(f"Contents/Win64/{name}" for name in WINDOWS_RUNTIME_DLLS)
    mapping = build / "bundle-inputs.tsv"
    source_root, *rows = mapping.read_text(encoding="utf-8").splitlines()
    if not Path(source_root).is_absolute() or Path(source_root).resolve() != ROOT:
        raise ValueError(f"{mapping} belongs to source tree {source_root}, expected {ROOT}")
    inputs = {}
    for row in rows:
        member, sep, source = row.partition("\t")
        name = member.removeprefix("juicer.ofx.bundle/")
        if (
            not sep
            or "\t" in source
            or not member.startswith("juicer.ofx.bundle/")
            or name in inputs
            or name not in required
            or not Path(source).is_absolute()
        ):
            raise ValueError(f"invalid bundle input mapping in {mapping}: {row}")
        inputs[name] = Path(source)
    if missing := required - inputs.keys():
        raise ValueError(f"missing bundle input mappings in {mapping}: {sorted(missing)}")
    if not inputs[module].resolve().is_relative_to(build):
        raise ValueError(f"built module for {module} is outside originating build directory {build}: {inputs[module]}")
    return inputs


def windows_export_rows(output):
    in_table = False
    rows = []
    for line in output.splitlines():
        line = line.strip()
        if not in_table:
            in_table = re.fullmatch(r"ordinal\s+hint\s+RVA\s+name", line) is not None
            continue
        if line == "Summary":
            return rows
        if not line:
            continue
        if match := re.fullmatch(r"\d+\s+(?:[0-9A-Fa-f]{8}\s+)?\[NONAME\](?:\s+(.+))?", line):
            rows.append((None, "ordinal-only", match[1]))
        elif match := re.fullmatch(r"\d+\s+[0-9A-Fa-f]+\s+(?:[0-9A-Fa-f]{8}\s+)?(\S+) \(forwarded to (.+)\)", line):
            rows.append((match[1], "forwarder", match[2]))
        elif match := re.fullmatch(r"\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]{8}\s+(\S+)(?:\s+=\s+(\S+))?", line):
            rows.append((match[1], "alias" if match[2] else "direct", match[2]))
        else:
            raise ValueError(f"unparseable Windows export row: {line}")
    raise ValueError("missing or incomplete Windows export table")


def check_windows_exports(output):
    names = set()
    for public, form, target in windows_export_rows(output):
        if public not in OFX_EXPORTS or form == "forwarder" or (form == "alias" and target != public):
            detail = f" to {target}" if target else ""
            raise ValueError(f"unexpected Windows export {public or '<ordinal-only>'} ({form}{detail})")
        if public in names:
            raise ValueError(f"duplicate Windows export: {public}")
        names.add(public)
    if missing := OFX_EXPORTS - names:
        raise ValueError(f"missing Windows exports: {sorted(missing)}")
    return names


def windows_imports(output):
    normal = "  Section contains the following imports:"
    delayed = "  Section contains the following delay load imports:"
    metadata = {
        normal: ("Import Address Table", "Import Name Table", "time date stamp", "Index of first forwarder reference"),
        delayed: (
            "Characteristics",
            "Address of HMODULE",
            "Import Address Table",
            "Import Name Table",
            "Bound Import Name Table",
            "Unload Import Name Table",
            "time date stamp",
        ),
    }
    # Dumpbin prints an address before the hint in the delay table. The
    # decorated symbol name occupies one column in both observed formats.
    symbols = {
        normal: r" {6,}[0-9A-Fa-f]{1,4} +[A-Za-z_?@$][\w.?@$]*",
        delayed: r" {6,}[0-9A-Fa-f]+ +[0-9A-Fa-f]{1,4} +[A-Za-z_?@$][\w.?@$]*",
    }
    lines = iter(line.rstrip() for line in output.splitlines() if line.strip())
    if not re.fullmatch(r"Dump of file .+", next(lines, "")) or next(lines, "") not in {
        "File Type: DLL",
        "File Type: EXECUTABLE IMAGE",
    }:
        raise ValueError("unrecognized Windows import report header")

    imports = set()
    section = None
    has_symbols = False
    for line in lines:
        if line in metadata:
            if section is not None and (section != normal or line != delayed or not has_symbols):
                raise ValueError(f"invalid Windows import section: {line}")
            section = line
            has_symbols = False
        elif line == "  Summary" and has_symbols:
            break
        elif section and (match := re.fullmatch(r"    ([\w.-]+\.dll)", line, re.IGNORECASE)):
            imports.add(match[1].lower())
            has_symbols = False
            for label in metadata[section]:
                row = next(lines, "")
                if not re.fullmatch(r" {6,}[0-9A-Fa-f]+ +" + label, row):
                    raise ValueError(f"invalid Windows import metadata for {match[1]}: expected {label}, got {row!r}")
            row = next(lines, "")
            if not re.fullmatch(symbols[section], row):
                raise ValueError(f"invalid Windows import symbol for {match[1]}: {row!r}")
            has_symbols = True
        elif not (has_symbols and re.fullmatch(symbols[section], line)):
            raise ValueError(f"unparseable Windows import row: {line}")
    else:
        raise ValueError("missing or incomplete Windows import table")

    summary = list(lines)
    if not summary:
        raise ValueError("missing Windows import summary totals")
    for row in summary:
        if not re.fullmatch(r" {4,}[0-9A-Fa-f]+ +[A-Za-z_.][\w.]*", row):
            raise ValueError(f"unparseable Windows import summary row: {row}")
    return imports


def check_windows_imports(output, module):
    dependencies = windows_imports(output)
    allowed = WINDOWS_SYSTEM_DLLS if module == "juicer.ofx" else {"kernel32.dll"}
    api_sets = module != "cufft64_12.dll"
    forbidden = {
        name
        for name in dependencies - allowed
        if not (api_sets and re.fullmatch(r"api-ms-win-(?:core|crt)-[\w-]+-l\d+-\d+-\d+\.dll", name))
    }
    if forbidden:
        raise ValueError(f"incorrect Win64 dependencies for {module}: {sorted(forbidden)}")
    return dependencies


def check_cufft_exports(output):
    remaining = CUFFT_EXPORTS.copy()
    for name, form, target in windows_export_rows(output):
        if name in CUFFT_EXPORTS:
            if name not in remaining or form == "forwarder" or (form == "alias" and target != name):
                raise ValueError(f"unexpected cuFFT export {name} ({form})")
            remaining.remove(name)
    if remaining:
        raise ValueError(f"missing cuFFT exports: {sorted(remaining)}")


def check_bundle_module(module, dumpbin):
    if os.name == "nt":
        exports = check_windows_exports(run([dumpbin, "/nologo", "/exports", module], capture=True))
        dependencies = check_windows_imports(run([dumpbin, "/nologo", "/imports", module], capture=True), module.name)
        for name in sorted(WINDOWS_RUNTIME_DLLS):
            vendor = module.with_name(name)
            check_windows_imports(run([dumpbin, "/nologo", "/imports", vendor], capture=True), name)
        check_cufft_exports(run([dumpbin, "/nologo", "/exports", module.with_name("cufft64_12.dll")], capture=True))
    else:
        raw_exports = run(["nm", "-D", "--defined-only", "--format=posix", module], capture=True)
        exports = [line.split()[0] for line in raw_exports.splitlines()]
        if len(exports) != len(OFX_EXPORTS) or set(exports) != OFX_EXPORTS:
            raise ValueError(f"unexpected OFX exports: {exports}")
        raw_dependencies = run(["readelf", "-d", module], capture=True)
        dependencies = set(re.findall(r"\(NEEDED\).*\[([^]]+)\]", raw_dependencies))
        allowed = {"libgcc_s.so.1", "libm.so.6", "libc.so.6", "ld-linux-x86-64.so.2"}
        if not {"libm.so.6", "libc.so.6"} <= dependencies <= allowed:
            raise ValueError(f"incorrect Linux runtime dependencies: {dependencies}")
    return exports, dependencies


def check_stage(bundle, sources):
    directories = {parent.as_posix() for member in sources for parent in PurePosixPath(member).parents if parent.name}
    files = {}
    if bundle.is_symlink() or bundle.is_junction() or not bundle.is_dir():
        raise ValueError(f"missing or invalid staged bundle directory: {bundle}")
    for path in sorted(bundle.rglob("*")):
        member = path.relative_to(bundle).as_posix()
        if path.is_symlink() or path.is_junction() or (not path.is_dir() and not path.is_file()):
            raise ValueError(f"unexpected staged member type: {member}")
        if path.is_dir():
            if member not in directories:
                raise ValueError(f"unexpected staged directory: {member}")
        elif path.stat().st_nlink != 1:
            raise ValueError(f"staged member has another hard link: {member}")
        elif member in sources:
            files[member] = path
        else:
            raise ValueError(f"unexpected staged member: {member}")
    if missing := sources.keys() - files.keys():
        raise ValueError(f"missing staged members: {sorted(missing)}")

    hashes = {}
    for member, path in files.items():
        source = sources[member]
        hashes[member] = digest(path)
        if hashes[member] != digest(source):
            raise ValueError(f"staged bytes differ for {member} from input {source}")
        if member.startswith("Contents/Legal/") and re.search(
            rb"(?:[A-Za-z]:[/\\]Users[/\\]|/(?:home|mnt/[a-z]/Users)/)", path.read_bytes()
        ):
            raise ValueError(f"personal path in legal notice: {member}")
    return hashes, directories


def check_archive(archive, bundle_name, hashes, directories):
    remaining = {f"{bundle_name}/{name}": sha256 for name, sha256 in hashes.items()}
    remaining_dirs = {bundle_name, *(f"{bundle_name}/{name}" for name in directories)}
    try:
        with gzip.open(archive, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r:") as packaged:
            for member in packaged:
                if member.isdir() and member.name in remaining_dirs:
                    remaining_dirs.remove(member.name)
                    continue
                expected = remaining.pop(member.name, None)
                if not member.isfile() or expected is None:
                    raise ValueError(f"unexpected archive member: {member.name}")
                with packaged.extractfile(member) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise ValueError(f"archive bytes differ from stage: {member.name}")
            # The tar terminator can precede the gzip footer. Read through gzip EOF.
            while compressed.read(1024 * 1024):
                pass
    except (EOFError, gzip.BadGzipFile, tarfile.TarError, zlib.error) as error:
        raise ValueError(f"invalid bundle archive {archive}: {error}") from error
    if remaining or remaining_dirs:
        raise ValueError(f"archive misses staged members: {sorted(remaining.keys() | remaining_dirs)}")


def check_build_info(stage, build, platform, profile, hashes, require_archive=False):
    info = stage / "BUILD-INFO.txt"
    stamp = build / "bundle-stage.stamp"
    source = build / "bundle-source.txt"
    trace = build / "bundle-install-trace.json"
    for path in (info, stamp, source, trace):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or invalid production file: {path}")
    if info.read_bytes() != stamp.read_bytes():
        raise ValueError(f"{info} differs from the original packaging record")
    identity = source.read_text(encoding="utf-8")
    text = info.read_text(encoding="utf-8")
    if not text.startswith(identity) or not identity.startswith(f"Platform: {platform}\nProfile: {profile}\n"):
        raise ValueError(f"production identity mismatch in {info}")
    if not re.fullmatch(
        r"Platform: \S+\nProfile: (?:Release|Debug)\nBranch: [^\n]+\nCommit: (?:[a-f0-9]{40}|unavailable)\n"
        r"Inputs SHA256: [a-f0-9]{64}\nLibraries SHA256: [a-f0-9]{64}\n"
        r"Tracked files: (?:clean|modified|unavailable)\nPackaged UTC: \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\n"
        r"Purpose: [^\n]+\nBUILD_TESTING: (?:ON|OFF)\nJUICER_BUILD_BENCHMARKS: (?:ON|OFF)\n"
        r"Module SHA256: [a-f0-9]{64}\nBundle SHA256: [a-f0-9]{64}\nInstall trace SHA256: [a-f0-9]{64}\n"
        r"Archive SHA256: (?:none|[a-f0-9]{64})\n",
        text,
    ):
        raise ValueError(f"incomplete or malformed build record: {info}")
    fields = text.splitlines()
    if profile == "Release" and not {"BUILD_TESTING: OFF", "JUICER_BUILD_BENCHMARKS: OFF"} <= set(fields):
        raise ValueError("Release requires a production package with testing and benchmarks off")
    module_hash = hashes[f"Contents/{platform}/juicer.ofx"]
    entries = "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
    bundle_hash = hashlib.sha256(entries.encode("utf-8")).hexdigest()
    if f"Module SHA256: {module_hash}" not in fields or f"Bundle SHA256: {bundle_hash}" not in fields:
        raise ValueError(f"module or staged bundle differs from {info}")
    if f"Install trace SHA256: {digest(trace)}" not in fields:
        raise ValueError(f"install trace differs from {info}")

    archive = stage / f"juicer-{platform}.tar.gz"
    if "Archive SHA256: none" in fields:
        if require_archive or os.path.lexists(archive):
            raise ValueError(f"no archive recorded for {archive}")
        return None
    if profile != "Release" or archive.is_symlink() or not archive.is_file():
        raise ValueError(f"missing or invalid Release archive: {archive}")
    if f"Archive SHA256: {digest(archive)}" not in fields:
        raise ValueError(f"archive differs from {info}")
    return archive


def check_bundle(args):
    if args.stage.is_symlink() or args.stage.is_junction():
        raise ValueError(f"invalid stage: {args.stage}")
    stage = args.stage.resolve()
    build = args.build_dir.resolve()
    platform = "Win64" if os.name == "nt" else "Linux-x86-64"
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    profile_match = re.search(r"^CMAKE_BUILD_TYPE:[^=]+=(Release|Debug)$", cache, re.MULTILINE)
    if not profile_match:
        raise ValueError(f"missing build profile in {build}")
    profile = profile_match[1]
    run(
        [
            args.cmake,
            "-Dmode=verify",
            f"-Dbuild={build.as_posix()}",
            f"-Dsource={ROOT.as_posix()}",
            f"-Dprofile={profile}",
            f"-Darch={platform}",
            "-P",
            ROOT / "cmake/JuicerBuildInfo.cmake",
        ]
    )
    bundle = stage / "juicer.ofx.bundle"
    resources = runtime_resources()
    sources = bundle_build_inputs(build, platform) | bundle_notices(platform)
    sources.update({f"Contents/Resources/{name}": ROOT / "Resources" / name for name in resources})
    hashes, directories = check_stage(bundle, sources)
    archive = check_build_info(stage, build, platform, profile, hashes, args.require_archive)
    if archive is not None:
        check_archive(archive, bundle.name, hashes, directories)
    module = bundle / "Contents" / platform / "juicer.ofx"
    exports, dependencies = check_bundle_module(module, args.dumpbin)
    notices = sum(name.startswith("Contents/Legal/") for name in hashes)
    print(
        f"{module.name}: {len(exports)} exports, {len(dependencies)} dependencies, {len(resources)} resources, {notices} notices"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    formatting = commands.add_parser("format", help="run pinned clang-format on native source")
    formatting.add_argument("--base")
    formatting.add_argument("--fix", action="store_true")
    formatting.add_argument("--clang-format", default=os.environ.get("JUICER_CLANG_FORMAT", "clang-format"))
    formatting.add_argument("files", nargs="*")
    formatting.set_defaults(check=check_format)

    hygiene = commands.add_parser("hygiene", help="check whitespace and native source hygiene")
    hygiene.add_argument("--base")
    hygiene.set_defaults(check=check_hygiene)

    rust = commands.add_parser("rust", help="check the locked workspace and all Rust targets")
    rust.add_argument("--cargo", default="cargo")
    rust.add_argument("--release", action="store_true")
    rust.set_defaults(check=check_rust)

    tidy = commands.add_parser("tidy", help="analyze the configured native compile database")
    tidy.add_argument("--build-dir", required=True, type=Path)
    tidy.add_argument("--clang-tidy", default=os.environ.get("JUICER_CLANG_TIDY", "clang-tidy"))
    tidy.add_argument("--jobs", type=int, default=2)
    tidy.add_argument("files", nargs="*", help="optional translation unit selection")
    tidy.set_defaults(check=check_tidy)

    tooling = commands.add_parser("tooling", help="run tooling tests, Ruff, ShellCheck, and actionlint")
    tooling.add_argument("--ruff", default="ruff")
    tooling.add_argument("--shellcheck", default="shellcheck")
    tooling.add_argument("--actionlint", default="actionlint")
    tooling.set_defaults(check=check_tooling)

    bundle = commands.add_parser("bundle", help="inspect a native stage and any recorded archive")
    bundle.add_argument("--stage", required=True, type=Path)
    bundle.add_argument("--build-dir", required=True, type=Path)
    bundle.add_argument("--cmake", default="cmake")
    bundle.add_argument("--dumpbin", default="dumpbin")
    bundle.add_argument("--require-archive", action="store_true", help="require a completed Release archive")
    bundle.set_defaults(check=check_bundle)

    args = parser.parse_args()
    try:
        args.check(args)
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
