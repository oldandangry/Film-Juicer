# Building Film-Juicer

Open this folder directly in Visual Studio 2026 and select a CMake preset.
The shared build uses Ninja, Rust 1.98.1, C++20 and CUDA C++20 with CUDA
Toolkit 13.2. CMake invokes Cargo for the two-crate Rust workspace and links the
resulting `film-juicer-plugin` static library into the OFX module.
See the [ownership and maintenance map](../CONTRIBUTING.md#ownership-and-maintenance-map)
for model, host, ABI and native execution entry points.
The OpenFX 1.4 headers and the native tests’ nlohmann JSON headers are vendored.

Use CMake 4.3 or newer and Ninja. Install the Visual Studio C++/CMake and Clang
tools, MSVC 14.51 or 14.44, the Windows SDK, and CUDA 13.2. Set `CUDA_PATH_V13_2` to that toolkit.
CUDA 13.2 crashes with MSVC 14.52, the default in Visual Studio 18.12. There,
install MSVC 14.51 or 14.44 as an individual component and select it with
`-vcvars_ver`. GitHub Actions uses 14.44 because its Windows image includes it.
Visual Studio supplies the x64 developer environment when selecting a Windows
preset. Command-line Windows builds need an x64 developer command prompt with
CMake, Ninja and the VS LLVM tools available. ClangCl builds use MSVC explicitly
as NVCC's host compiler; both configurations use ThinLTO for C++.
Linux also requires LLVM LLD on `PATH` as `ld.lld` (for example, LLVM 22's
`bin` directory). The Linux presets select LLD without changing the GCC or
NVCC compilers, CUDA runtime linkage, or exported OFX symbols.

Install the exact Rust/Cargo 1.98.1 toolchain selected by
`rust-toolchain.toml` before configuring. rustfmt and Clippy are also required
by the tracked quality gate. With the current platform's own rustup:

```sh
rustup toolchain install 1.98.1 --profile minimal --component rustfmt --component clippy
rustc --version --verbose
cargo --version
```

Install and run this separately on each supported target:
`x86_64-pc-windows-msvc` in Windows and `x86_64-unknown-linux-gnu` in WSL or
native Linux. The Windows installation does not supply Linux Cargo or rustc.
CMake rejects a missing tool, a different Rust release, or the wrong native
target instead of falling back.

| Preset | Compiler | Configuration |
| --- | --- | --- |
| `windows-clang-debug` | ClangCl + NVCC/MSVC | Optimised Debug with ThinLTO |
| `windows-clang-release` | ClangCl + NVCC/MSVC | Release with ThinLTO |
| `linux-debug` | GCC + NVCC/GCC | Optimised Debug |
| `linux-release` | GCC + NVCC/GCC | Release |

Debug and Release share compiler optimisation levels: `/O2` for Windows host
C++, `-O3` for Linux host C++ and CUDA, and Rust `opt-level = 3` with sixteen
code-generation units. Debug retains symbols, assertions, Rust debug assertions,
overflow checks, and invariant diagnostics. Both configurations retain standard
C/C++ assertions and Rust overflow checks. Optimised debugging can show inlined
calls, reordered stepping, or variables that have been optimised away. Fast math
remains disabled; the existing numerical fixtures are unchanged.
MSVC `/RTC` checks are incompatible with `/O2`; optimised Debug retains `/sdl`
and assertions instead of requesting those incompatible compiler options.

Native file diagnostics use the compile gate in [Logging.h](../src/Logging.h)
and the sink in [Logging.cpp](../src/Logging.cpp). Debug uses
`JUICER_DIAGNOSTICS` for the runtime level (0–3, default 0) and optionally
`JUICER_DIAGNOSTICS_PATH` for the output file. The standard Release presets
compile out the sink and trace calls.

For example:

```sh
cmake --preset linux-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset linux-release --target bundle-stage
```

Use `windows-clang-release` on Windows. The preset's build cache lives in
`out/build/<preset>`. Look under `out/stage/<preset>` for the packaged output.

| Folder | Contents and use |
| --- | --- |
| `candidate/` | Release built with tests and benchmarks off. All Release module tests and benchmarks read this copy. |
| `diagnostic/` | Debug bundle for diagnostics and tests. |

Each contains `juicer.ofx.bundle` and `BUILD-INFO.txt`.
The text file records the platform, profile, branch, commit, tracked file state
at packaging, wall-clock UTC time, purpose, build options and SHA-256 hashes
of the inputs, static libraries, module, installed bundle and install trace.
Setting `SOURCE_DATE_EPOCH` does not change the recorded packaging time.
Git fields can be unavailable for source distributions. Detached checkouts
show the commit. The record stays outside the bundle and its archive. The
record identifies a build and confers no release approval.

With both options off, `bundle-stage` stages again when an input's time,
membership, branch or commit changes or a stage output is missing. It first
removes the previous success records. It updates the old tree if every name
in it has the declared type and otherwise installs a clean one. It ignores
`CMAKE_INSTALL_MODE` and `DESTDIR`. CMake's trace of that run names the
members and the inputs to hash, so a rule that did not run has no effect.
Success requires exactly those files with their inputs' hashes, each an
ordinary file with one name, and only the directories that hold them. If an
updated tree fails, it installs a clean one, and refuses if that fails too.

`bundle-archive` repeats this comparison with the current inputs before it
compresses or accepts an archive, even when staging had nothing to do. An
up-to-date `bundle-stage` request compares only times, like any Ninja target.
The bundle audit compares the bytes.

A refusal leaves these results:

| Cause | Success records | Next step |
| --- | --- | --- |
| The stage directory is a link or a file | Unchanged, with everything behind the link | Remove it and repeat |
| A directory inside the bundle is a link or a file | Removed | Remove it and repeat, which stages again |
| A link, directory or protected file at a record's name | Unchanged | Remove it and repeat |
| A link or directory at the archive's name | Unchanged for an archive request, removed for staging | Remove it and repeat |
| A link, directory or protected file at a temporary name, the install manifest or the install trace | Removed | Remove it and repeat, which stages again |
| A protected file in the old bundle | Removed. The bundle stays | Remove the file and repeat |
| Another Windows program holds a record open | One or both stay. Nothing is staged or compressed | Close it and repeat |
| The stage, an input, the install trace or a record differs | Removed. An older archive stays without a record | Repeat, which stages again |
| The archive differs from its record | Removed | Repeat, which stages again and replaces it |
| Compression or publication fails | Removed before it starts | Repeat, which stages again |
| Listing or hashing itself fails | Unchanged for an archive request, removed for staging | Correct the cause and repeat |

An archive request removes the records only when it finds a mismatch or begins
to write a new archive. A protected file is a read-only file on Windows with
another hard link, because removing one name clears the attribute for all of
them. Records, temporary files and the archive are refused when read-only,
even with a single name. At the archive's name such a file stops staging. An
archive request compares it with the record like any other archive.

Staging also refuses a member with two rules, a name outside letters, digits,
spaces and `._+-`, and any rule that is not `install(FILES)` or the module's
`install(TARGETS)`. It follows links above the stage directory, which are the
builder's choice.

Check [stage identity](../tests/README.md#stage-identity-and-reuse)
before the next use, including linked Release tests. Preserve required
controls and failure evidence first. Restaging invalidates the previous
archive.

The record binds every installed file by relative path and SHA-256 and
initially records `Archive SHA256: none`.

Use the loose stage for validation. Create a compressed Linux product
only on explicit request for a Linux Release package. For a requested
distribution, build `bundle-archive` on the Release producer
before the production audit. This target stages any pending changes, writes
`juicer-<arch>.tar.gz` and records its SHA-256. An unchanged, matching
archive is reused. Pass `--require-archive` to the bundle audit when an
archive is required. A recorded archive is always checked, including during
testing. Debug has no archive target. For a correction confined to archive
publication or cleanup, follow the [archive-only checks](../tests/README.md#archive-only-corrections).

With either option enabled, Release imports the existing static libraries.
It cannot compile, relink, install or repackage the product. Its read-only
audit uses Python 3.13 and the same binary inspection tools as the production
audit. It checks the current source, build settings and revision against
the original production record as well as the complete stage and any recorded
archive. If production inputs change or a check fails, correct the
cause and repeat the [production checks](#testing-off-production-package)
before using the new package. Preserve any package still under review first.

Windows links the
Microsoft runtime statically. Its package places `cufft64_12.dll` and
`cudart64_13.dll` beside `juicer.ofx`. OFX Load opens the configured cuFFT
sibling and retains it through native shutdown. Replace the whole bundle
with Resolve and scanning processes closed.

Linux presets use `/usr/bin/g++-13` for C++ and NVCC host compilation. They do
not encode a CUDA installation path. If CUDA 13.2 is not the system default,
select it before configuring:

```sh
export CUDAToolkit_ROOT=/absolute/path/to/cuda-13.2
export CUDACXX="$CUDAToolkit_ROOT/bin/nvcc"
```

Do not bypass NVCC's supported-compiler checks. WSL and native Linux use these
same presets in separate checkouts or build caches. WSL needs only the Linux
CUDA toolkit and Windows NVIDIA driver integration; never install a Linux
display driver into WSL.

Keep a Windows checkout and its build caches on the Windows filesystem, and a
WSL checkout and its caches on the Linux filesystem, such as under `/home`.
Compiling Linux sources and writing large static-linked test binaries through
`/mnt/c` adds cross-filesystem overhead. Configure fresh caches in the appropriate
checkout; existing CMake/Cargo caches contain absolute paths and cannot be moved
while retaining their preparation evidence.

Ninja uses separate pools of at most eight compile jobs and two link jobs.
Limit total concurrency with `cmake --build --parallel <count>` or
`CMAKE_BUILD_PARALLEL_LEVEL`. Use a fresh `-B` directory and separate
`CMAKE_INSTALL_PREFIX` to check an independent closure beside an existing stage.

The product uses the project's own Rust workspace and headers. If set,
`JUICER_RUST_SOURCE_DIR` and `JUICER_SETTINGS_ROOT` must resolve to the
project root. CMake normalizes equivalent paths before using them.

For production analysis in Release, use the producer's compile database
**before enabling either testing or benchmarks**. With both options OFF,
`juicer_analysis_inputs` builds the native CUDA and host object targets
and the production Rust archive. After the Python-free build, run
`python3.13 scripts/check.py tidy --build-dir out/build/linux-release`
with the analysis tools available.

For coverage of the native product and tests together, use Debug with
testing ON. Use the corresponding Windows preset and Python in the
developer shell on Windows.

```sh
cmake --preset linux-debug -DBUILD_TESTING=ON
cmake --build --preset linux-debug --target juicer_analysis_inputs
python3.13 scripts/check.py tidy --build-dir out/build/linux-debug --clang-tidy clang-tidy-22
```

Release consumers import the production archives. Their compile database
omits product commands and can include instrumented copies of the same
source. Both `juicer_analysis_inputs` and unfiltered `tidy` refuse that
configuration. Pass explicit files to `tidy` for focused checks of the
available variants. Full analysis requires the matching CMake cache.

Use `scripts/format_touched_files.sh` for native formatting. See
[native ABI and binding maintenance](ffi.md) for pinned bindgen commands.

The build preserves explicit SM 7.5 machine code plus compute_75 PTX. It does
not select the build machine's CPU/GPU architecture. Windows uses the CUDA
13.2 hybrid runtime through an explicit CMake integration; Linux links cudart
and cuFFT statically. The Linux module also links its GNU C++ support runtime
statically and localizes those implementation symbols at the OFX C boundary so
host libraries cannot interpose an incompatible libstdc++ implementation. See
[Linux installation](linux.md) for host requirements.

## Grain v2 banks

See [Grain v2 bank authoring](grain-v2-bank-authoring.md) to generate and compare a
stock bank with the pinned Swift tool in scratch.

The standard Film-Juicer bundle includes the spectral scanner, Grain v2 banks
and notices for Kodak Portra 160, 400 and 800 (normal, Push 1 and Push 2),
Kodak Gold 200, Kodak Ektar 100, Fujifilm C200,
Fujifilm Pro 400H, Fujifilm X-Tra 400, Kodak Ultramax 400, Kodak Verita 200D,
Kodak Vision3 50D, 200T, 250D and 500T, Fujifilm Provia 100F and Velvia 100,
Kodak Ektachrome 100 and Kodak Kodachrome 64. It uses the
established OFX identifier, `com.juicer.Juicer`. The grain model defaults to
**Legacy**.
Use the Release preset and `bundle-stage`. See the
[Grain v2 settings and limits](../README.md#grain-v2-beta).

Archived Grain Preview projects use `com.juicer.Juicer.GrainPreview`. On a
project copy, open the project with its archived plug-in available and record
the preview node's settings, keyframes and connections. Add the regular Juicer
effect, reproduce those settings and animations, and compare at proxy and Full
resolution before removing the preview node from the copy. Keep the source
project export and its corresponding bundle for recovery. Standard Juicer nodes
keep their existing identifier and saved grain-model selection. Nodes without
a saved selection default to **Legacy**.

## Public test suite

The testing-enabled build supplies CTest's executables and fixtures.
Release module tests use the production candidate from the same preset. Run Windows and WSL GPU checks
one OS at a time. CTest uses a 300-second per-test timeout.
The examples below show full selections. Follow the
[local scope and filters](../tests/README.md#routine-local-selections).
For a focused check, build just the selected executables and prerequisites
in the existing preset, including resources, staging and audits where
required. Filtering CTest alone leaves the default build unchanged.

A Windows-only Release check needs only the complete Windows
[production and test sequence](../tests/README.md#release-package-checks).
When both platforms are required, finish both production checks before
enabling tests in either Release tree. Build the selected tests, re-audit
the same stage before CTest and keep the Release setup fixture enabled.

The following example uses WSL Debug. The testing-enabled build supplies the
registered binaries, runtime resources and staged module used by the production
render probe.

```sh
cmake --preset linux-debug -DBUILD_TESTING=ON &&
cmake --build --preset linux-debug &&
python3.13 scripts/check.py bundle --stage out/stage/linux-debug/diagnostic --build-dir out/build/linux-debug &&
ctest --preset linux-debug -L '^host$' --no-tests=error --output-on-failure
```

Require a successful build and same-preset audit before running any staged
CTest selection. After a build or audit failure, correct the cause and repeat
both steps before continuing. Run the Rust workspace checks and GPU selection
with the matching tools and preset once the build and audit pass.

```sh
export CARGO_TARGET_DIR="$PWD/out/build/linux-debug/cargo"
cargo nextest run --workspace --locked
cargo test --workspace --doc --locked
ctest --preset linux-debug -L '^gpu$' -LE '^multi-gpu$' --no-tests=error --output-on-failure
```

For Release, follow the [package and test sequence](../tests/README.md#release-package-checks)
before running the matching host and GPU selections. Use these Cargo commands.

```sh
export CARGO_TARGET_DIR="$PWD/out/build/linux-release/cargo"
cargo nextest run --workspace --locked --release
cargo test --workspace --doc --locked --release
```

## Testing-OFF production package

Stage once per required Release preset and production identity with
testing and benchmarks off.
Run the package build in a toolchain environment without Python. Run both
strict C11 probes with CUDA hidden. Use Python 3.13 afterwards to inspect
the staged files, dependencies, exports, resources and notices.

```sh
cmake --preset linux-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE
cmake --build --preset linux-release --target bundle-stage JuicerProductionOfxProbe JuicerProductionCudaAbiProbe
CUDA_VISIBLE_DEVICES=-1 out/build/linux-release/tests/bin/JuicerProductionOfxProbe out/stage/linux-release/candidate/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
CUDA_VISIBLE_DEVICES=-1 out/build/linux-release/tests/bin/JuicerProductionCudaAbiProbe
python3.13 scripts/check.py bundle --stage out/stage/linux-release/candidate --build-dir out/build/linux-release
```

On Windows follow the [isolated probe commands](../tests/README.md#release-package-checks).
Keep the CUDA Toolkit available to the build. Run the bundle check from the VS x64 developer
shell with `dumpbin` available. Supply the build directory that produced the
stage. The audit reads its configured module, runtime and SDK license paths,
checks the staged files against those paths and the repository inputs, then
checks any recorded archive against the verified stage.

When qualifying a native Linux Resolve environment, run the focused OFX
host-compatibility probe both normally and with Resolve's `libProResRAW.so`
preloaded as documented in [the OFX probe guide](../tests/ofx/README.md). This
protects Load/Describe/Unload from host C++ runtime symbol collisions; it still
does not replace a Resolve render.

Visual Studio uses this CMake project directly; the retired MSBuild solution and
project files are not required. MSVC and the Windows SDK remain required as
the Windows ABI, standard-library, and NVCC host toolchain.
