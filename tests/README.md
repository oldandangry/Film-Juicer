# Film-Juicer public tests

Native tests use the CMake product toolchains. Install Python 3.13 for the
host fixture and tooling checks.
Install Rust 1.98.1 and prebuilt cargo-nextest 0.9.143 for the workspace tests.
See the [build prerequisites](../docs/building.md).

### Validation cadence

Run the nearest affected test while editing. Before review, run each applicable
profile and platform from a fresh testing-enabled build. Use the corresponding
Windows preset in an x64 developer shell. Run the GPU selections on Windows
and WSL one at a time. CTest applies a 300-second limit per test and a requested
selection with zero tests fails.

The following example uses WSL Debug. The testing-enabled build supplies the
registered binaries, runtime resources and staged module used by the production
render probe.

```sh
cmake --preset linux-debug -DBUILD_TESTING=ON &&
cmake --build --preset linux-debug &&
python3.13 scripts/check.py bundle --stage out/stage/linux-debug/testing --build-dir out/build/linux-debug &&
ctest --preset linux-debug -L '^host$' --no-tests=error --output-on-failure
```

Require the build and its same-preset audit to pass before staged CTest. If
either fails, correct the cause, rebuild and audit before continuing. After
both pass, run the Rust and GPU selections for that profile.

```sh
export CARGO_TARGET_DIR="$PWD/out/build/linux-debug/cargo"
cargo nextest run --workspace --locked
cargo test --workspace --doc --locked
ctest --preset linux-debug -L '^gpu$' -LE '^multi-gpu$' --no-tests=error --output-on-failure
```

Repeat the CMake and CTest steps with the Release preset. Run these Cargo
commands for Release.

```sh
export CARGO_TARGET_DIR="$PWD/out/build/linux-release/cargo"
cargo nextest run --workspace --locked --release
cargo test --workspace --doc --locked --release
```

CMake builds the production archive for the module and linked native tests.
Cargo runs the core borrow-expiry doctest
and its compiling counterpart in both profiles. The plug-in is a static library,
so Cargo reports that it has no doctests.

Use `ctest --preset linux-debug -N` to discover names. For a focused run, use
`-R` with an anchored test-name expression alongside `--no-tests=error`.
The `host` label requires no GPU or driver at runtime. The `gpu` label needs
a device and driver. `multi-gpu` marks coverage for hosts with two devices.
`reference` describes fixture provenance. No current CTest registration uses
that label. Retain the CTest and Cargo output and exit status for review.

### Comparing external optics captures

Ordinary Gaussian and halation capture tests use the checked-in payload for
their OS and build profile. To compare a complete external capture, set
`FJ_GAUSSIAN_NATIVE_CAPTURE` or `FJ_HALATION_NATIVE_CAPTURE` to its path and
select the corresponding ignored test explicitly. Use the matching Cargo
target directory and add `--release` for Release captures.

```sh
cargo nextest run -p film-juicer-core --locked --run-ignored ignored-only -E 'test(=optics::gaussian::tests::external_native_capture)'
cargo nextest run -p film-juicer-core --locked --run-ignored ignored-only -E 'test(=optics::halation_frame::tests::external_native_capture)'
```

### Release package checks

Configure the production closure separately, with testing and benchmarks off.
Run the package build in a toolchain environment without Python. Run both
strict C11 probes with CUDA hidden. Use Python 3.13 afterwards to inspect
the archive, dependencies, exports, resources and notices.

```sh
cmake --preset linux-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset linux-release --target bundle-archive JuicerProductionOfxProbe JuicerProductionCudaAbiProbe
CUDA_VISIBLE_DEVICES=-1 out/build/linux-release/tests/bin/JuicerProductionOfxProbe out/stage/linux-release/shipping/latest/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
CUDA_VISIBLE_DEVICES=-1 out/build/linux-release/tests/bin/JuicerProductionCudaAbiProbe
python3.13 scripts/check.py bundle --stage out/stage/linux-release/shipping/latest --build-dir out/build/linux-release
```

On Windows use the VS x64 developer shell. The ABI target produces its own
cuFFT sibling, even with testing disabled. Give only the probe children a
System32-only PATH.

```powershell
cmake --preset windows-clang-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE
cmake --build --preset windows-clang-release --target JuicerProductionCudaAbiProbe
cmake --build --preset windows-clang-release --target bundle-archive JuicerProductionOfxProbe
$bin = "out/build/windows-clang-release/tests/bin"
$stage = "out/stage/windows-clang-release/shipping/latest"
$module = (Resolve-Path "$stage/juicer.ofx.bundle/Contents/Win64/juicer.ofx").Path
$cold = New-Item -ItemType Directory -Force "out/validation/windows-clang-release/cold-$PID"
Copy-Item -LiteralPath "$bin/JuicerProductionOfxProbe.exe" -Destination $cold.FullName
cmake -E env CUDA_VISIBLE_DEVICES=-1 "PATH=$env:SystemRoot\System32" "$($cold.FullName)\JuicerProductionOfxProbe.exe" $module
cmake -E env CUDA_VISIBLE_DEVICES=-1 "PATH=$env:SystemRoot\System32" "$bin/JuicerProductionCudaAbiProbe.exe"
python scripts/check.py bundle --stage $stage --build-dir out/build/windows-clang-release
```

Check each exit status before proceeding. Rebuild and audit with testing
enabled before reusing the preset for staged CTest. The Windows-only
`Ofx.Host.WindowsLoad.*` cases run one process each and use disposable
copies of the OFX and cuFFT. For clean-machine acceptance run the host from
`tests/windows-load/` with `Vendor <absolute-dll>` and with
`Lifecycle <absolute-ofx> <scratch-root>` and `Missing <absolute-ofx> <scratch-root>`.
Use an unrelated working directory and writable scratch. The host hard-links
Resources where possible and copies them when linking fails. The Preload
case requires a scratch filesystem that supports hard links for its explicit
same-file alias check.

### Suite map

| Area | Test and fixture owners |
| --- | --- |
| Rust model, publication and assets | [Core tests](../rust/film-juicer-core/tests), [core fixtures](../rust/film-juicer-core/tests/fixtures) and unit tests beside their source owners. |
| ABI, value preparation and owner lifetime | [ABI and bindings](../docs/ffi.md) and [native FFI cases](ffi). |
| OFX host callbacks, production renders and recovery | [OFX host fixtures](ofx/README.md), [production staged probe](ffi/production-ofx-render.cpp), and the staged frame and Print edit cases. |
| Grain v2 Full and proxy sampling | [Optical aperture cases](grain/film_apertures_test.cpp), [Portra 400 tables](grain/portra-table-fixtures) and independent tables and probes for [Portra 160](grain/portra-160-reference), [Portra 800](grain/portra-800-reference), [Portra 800 Push 1](grain/portra-800-push1-reference), [Portra 800 Push 2](grain/portra-800-push2-reference), [Gold](grain/gold-reference), [Ektar](grain/ektar-reference), [C200](grain/c200-reference), [Pro 400H](grain/pro-400h-reference), [X-Tra 400](grain/xtra-400-reference), [Ultramax 400](grain/ultramax-400-reference), [Verita 200D](grain/verita-200d-reference), [Vision3 50D](grain/vision3-50d-reference), [Vision3 200T](grain/vision3-200t-reference), [Vision3 250D](grain/vision3-250d-reference), [Vision3 500T](grain/vision3-500t-reference), [Provia 100F](grain/provia-100f-reference), [Ektachrome 100](grain/ektachrome-100-reference), [Kodachrome 64](grain/kodachrome-64-reference) and [Velvia 100](grain/velvia-100-reference). |
| Scanner spectra, binding and schedules | [Scanner cases](scanner). |
| Device resources, exact-context lifetimes and failure ordering | [Resource cases](resource), [native CUDA ABI cases](ffi) and the epoch admission and retirement [route cases](scanner/routes_test.cpp). |
| Explicit performance work | [Benchmark guide](benchmarks/README.md). |

`Scanner.Gpu.Routes` links the [scanner route cases](scanner/routes_test.cpp)
with the [OFX cancellation and stale-selection cases](ofx/cancellation_test.cpp)
because they share its observed native entry. Select it for epoch admission,
retirement or OFX cancellation changes; an `Ofx` name filter does not run them.

Core-only fixtures live with the Rust crate. Native and cross-language fixtures
live here, including the [DIR boundary capture](dir/boundary-fixtures),
[Print preflash cases and products](print/preflash-fixtures), the
[Portra 400 tables](grain/portra-table-fixtures) and the
[scanner binding vectors](scanner/color-fixtures/scanner-binding-v1.json).
The staged OFX probe opens the preset-named fixture and checks its reference
preset before reading the shared rows for that operating system.

`Ofx.Gpu.ThumbnailRecipes` compares host-tagged thumbnails with renders of
the same grade with the thumbnail effects disabled by hand. It also checks
flag handling and the return to ordinary rendering on the same instance.

The [Portra 800 Push 1](grain/portra-800-push1-reference) and
[Push 2](grain/portra-800-push2-reference) reference sets include frozen
Swift tables and signed samples. The staged push witness exercises both
negative routes, profile switching, thumbnails, proxy sampling, and
spectral guard behavior.

For a matched Gold 200 comparison, the testing-enabled render probe accepts
`--gold-look MODULE SOURCE_RGBA_F32 OUTPUT_DIRECTORY WIDTH HEIGHT`.
Use a packed linear BT.2020 Float32 RGBA raster and an unused output directory.
The probe renders sRGB Float32 RGBA through the staged standard effect at
36 mm and frame 37 on both negative routes. It runs Legacy with the saved
descriptor defaults and Grain v2 at 0 EV, 1 µm and Colour 1. The four outputs
have identical framing within each source. Use the Release bundle under
review as the module argument.

Use `--provia-look`, `--ektachrome-look`, `--kodachrome-look` or
`--velvia-look` with the same arguments for a grain-off and Grain v2 pair on
each positive route. Positive Print uses Kodak Portra Endura. The
[Velvia 100 reference](grain/velvia-100-reference) supplies Swift tables and
signed samples for the aperture tests. The staged Velvia witness checks both
routes, stock switching, proxy sampling, and exact recovery after projection
and spectral rejections. Its bank fault test uses copied bundles.

Fixture manifests record logical preset membership, stored parts and original
capture provenance. A part can provide complete fields or replace named row
positions with preset-specific words. Historical captures and command
inventories remain available at the fixed archive tag.

Keep the checked-in fixture bytes and expected values fixed during ordinary
tests. Compare output with the independent expectation that the case names.
Write generated test outputs under the preset's validation directory. Reference
generation and benchmarking are explicit maintenance operations. Follow the
[contributor checks](../CONTRIBUTING.md#required-checks) for quality and ABI
changes. Resolve and live-driver-loss acceptance have their own evidence.

The [tagged test guide](https://github.com/oldandangry/Film-Juicer/blob/archive/spectral-cutover-2026-11/tests/README.md)
records the original migration suites and commands for reproducing that baseline.
The [tagged scanner LUT captures](https://github.com/oldandangry/Film-Juicer/tree/archive/spectral-cutover-2026-11/tests/scanner/lut-fixtures)
remain available with their original manifest.
