# Film-Juicer public tests

Native tests use the CMake product toolchains. Install Python 3.13 for the
host fixture and tooling checks.
Install Rust 1.98.1 and prebuilt cargo-nextest 0.9.143 for the workspace tests.
See the [build prerequisites](../docs/building.md).

### Validation cadence

Choose [local scope](#routine-local-selections) from the diff, the actual
consumers and the failures they can observe. Record the reason once and
revisit it when the change or evidence changes. Combine risks and follow
stricter requirements. Hosted jobs keep their existing triggers and selections.

**While editing**, start on Windows in an x64 developer shell. Exercise
the nearest real consumer and the failure path that would expose a defect.
Add Debug for diagnostics, assertions or a test or analysis that needs
that configuration. Add WSL for Linux behavior, portability, another
toolchain or required cross-platform coverage. Running a tool through WSL
alone requires no Linux build.

| Change | First check |
| --- | --- |
| Planning, review or unshipped prose | Inspect the relevant evidence and check wording, commands, whitespace and links. Reproduce a specific gap when needed. |
| Tool, generator or test | Exercise the changed path, callers and negative inputs. Preserve every assertion and use the real toolchain or staged consumer where applicable. |
| Rust | Check affected crates, features, tests and doctests, including callers across native, publication and host boundaries. |
| Native code or headers | Compile and analyze affected translation units and transitive header consumers. Include both CUDA compilation sides and the relevant linked or staged tests. |
| Product behavior or performance | Use the audited Windows Release product for production claims and measurements. Preserve exact controls, measurement conditions, failure cases and trial reviews. |
| Installed data, packaging, loader or verification | Trace the producer through the actual stage and affected consumers, including failures and recovery. |
| Shared harness, dispatch, ABI or toolchain | Trace all affected configurations and exercise the changed boundary and its failure cases early. |

Map native selections through [CTest registration](CMakeLists.txt), including
wrappers, setup, resources and staging. A test filter does not restrict
the build. Reuse the preset and build the selected executables and
prerequisites together in each required configuration. Refresh affected
outputs when inputs change. Check commands with
`ctest --preset <preset> -N -V`.

**At cutover**, run the complete affected families, their callers and
neighboring failure paths using current builds of the candidate. On
Windows and WSL, compile and analyze affected native code and header
consumers. On both systems run the applicable host, Rust and GPU
checks in every profile that ships or exercises the change. Keep required
formatting, lint and analysis. Compilation alone supplies no runtime
coverage. The [full qualification rule](#routine-local-selections) takes
precedence over a narrower family selection.

Serialize GPU runs across Windows and WSL. CTest applies a 300-second
limit per test. A requested selection with zero tests fails.

The following full selection uses WSL Debug. The testing-enabled build supplies the
registered binaries, runtime resources and staged module used by the production
render probe.

```sh
cmake --preset linux-debug -DBUILD_TESTING=ON &&
cmake --build --preset linux-debug &&
python3.13 scripts/check.py bundle --stage out/stage/linux-debug/diagnostic --build-dir out/build/linux-debug &&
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

For Release, follow the [package and test sequence](#release-package-checks)
before running the matching host and GPU selections. Use these Cargo commands.

```sh
export CARGO_TARGET_DIR="$PWD/out/build/linux-release/cargo"
cargo nextest run --workspace --locked --release
cargo test --workspace --doc --locked --release
```

When qualifying changes to the frame reader or publication, run workspace
nextest with `--features film-juicer-plugin/publication-test-support` in each
preset's Cargo directory. This exercises the cross-crate rebuild rendezvous
with production reader keys. CMake shipping builds use the default features.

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

### Routine local selections

**Run a fresh full four-preset matrix** for every retained product-code
change. This includes a leaf edit, a change to diagnostic log flushing
or a late correction, even if compiled bytes match. Changes to execution
behavior or shared infrastructure also require full qualification, subject
only to the isolated exceptions below. Qualify the stable revision in
Debug and Release on both Windows and WSL. Run all required host and GPU
tests, setup, feature variants, workspace nextest, doctests and analysis.
Hosted native jobs hide CUDA devices and cannot replace local GPU coverage.

Full qualification covers changes to the shared harness, test selection,
fixture infrastructure, discovery, dispatch, failure policy, assertion
coverage, toolchains, product or package graphs, verification, ABI, exports,
settings, features, runtime files and paths, resources, decoding,
scientific or numerical behavior, stocks, grain, spectral or Print math,
rendering, geometry, launch or sweep policy, seeds, OFX admission,
ownership, lifetimes and CUDA. Include changed expectations,
product failure investigations, uncertain impact, release
qualification and explicit mandates. No exception overrides a requirement
for fresh evidence.

For a correction, review the delta and repeat affected checks and any
invalidated qualification. Classify a merge with a new tree by its combined
effect since the last qualified base. Separate parent passes and matching
patch IDs cannot qualify the combination. A review, handoff, rejected
experiment or new commit ID alone requires no matrix. Check
[stage identity](#stage-identity-and-reuse) before the next use.

The following narrower scopes apply only in isolation. Establish that a
test defect is confined to the test before taking a narrower path.

| Change | Minimum local checks |
| --- | --- |
| Unshipped prose | Whitespace, links, referenced commands and contextual review. No build. |
| Isolated tooling or disposable test correction without changing product inputs, dispatch, coverage or verifier | Affected tests on Windows and WSL, applicable formatting and lint. For tidy, include positive and negative real inputs in memory, a direct command and both CUDA sides. For disposable tests run the whole [packaging suite](#release-package-checks) on both systems. No product build needed. |
| Native test body only, such as cleanup in one case | Build and analyze the target, run its complete family and neighboring consumers in all four presets. Keep actual staged checks for staged or loader paths. A tall-frame test change runs all 37 in each preset. |
| Installed, non-executable content alone with unchanged membership and no runtime reader, such as a notice correction | Both disposable suites, all four builds and package checks, all host, full Rust and doctests, all staged GPU routes and affected linked consumers. Require the equivalence checks below. |
| Producer correction confined to archive publication or cleanup | Apply the [archive-only checks](#archive-only-corrections) on both systems. Reuse only proven unchanged downstream results. |

For the installed-content exception, identify staged commands from
`juicer_add_staged_test` and Release `audited_release` requirements. Check
the equivalent Debug commands. Expect 49 Windows or 38 Linux staged routes
per preset including host, of which 36 are GPU. Run the exact GPU names
with an anchored `-R` union and the full GPU label flags, including automatic
Release setup. Compare shipping inputs, effective flags, libraries, modules,
dependencies, resources and commands against a known good control. Account
for the intended content, record and archive differences. Use the full
matrix without a control or on any unexplained difference.

#### Archive-only corrections

Only publication or cleanup of the archive, temporary names and paired
records may change, along with directly supporting disposable regressions
and prose. A graph split or a change to product code, installed content,
shipping flags, verification, loading, runtime dependencies, consumer
dispatch, fixture requirements or existing expectations requires the full
matrix. Check the actual rules and every changed graph edge. A producer
script can change `Inputs SHA256` even with identical installed files.
Trace the difference to the allowed operations.

On **both Windows and WSL**, run the full [disposable packaging suite](#release-package-checks).
Exercise actual compression, archive and record integrity, failed publication,
invalidation, cleanup and retry on disposable inputs. Cover a failing
compression command as well as an obstructed path. Check real Release
stages, isolated probes, both audits, read-only consumption and fixture
order. Run actual staged loader and render checks on each system, including
every affected path. Include both profiles wherever staging or cleanup is
shared. Retain generated rules, commands and file inventories across the switch.

Match the installed files, scientific data, module, loaded dependencies,
paths, flags, test binaries and invocations against a passing control.
Apply the [reuse checks](#stage-identity-and-reuse) to every downstream
result. Keep all other required checks. Mixed scope, missing proof or an
unexplained difference restores the full matrix.

#### Routine broad runs

These apply only to unrelated, low-risk work that warrants
broad validation and meets no full qualification trigger. Keep all host
checks and workspace doctests in both broad modes. MultiDevice stays
optional. Count automatic Release host setup separately from GPU cases.

| Preset | Full single GPU | Routine single GPU | Routine Rust placement proofs |
| --- | ---: | ---: | ---: |
| Windows Release | 85 | 52 | 20 |
| WSL Release | 85 | 36 | 20 |
| Windows Debug | 85 | 28 | 2 |
| WSL Debug | 85 | 28 | 2 |

Routine GPU runs omit only the 33 [tall stress cases](#tall-frames-and-long-halation-sweeps)
per preset plus the following name exclusions. WSL Release omits 16 bank
faults. Both Debug presets omit the same banks and eight staged witnesses.
Keep Ektar and Velvia100 bank faults, the baseline, VeritaAndVision3 and
Velvia staged witnesses, FilmProcessing and independent lifetime tests.
Use the last command with either Debug preset.

```sh
ctest --preset windows-clang-release -L '^gpu$' -LE '^(multi-gpu|tall-stress)$' --no-tests=error --output-on-failure
ctest --preset linux-release -L '^gpu$' -LE '^(multi-gpu|tall-stress)$' -E '^Ffi[.]Gpu[.](C200|Pro400H|Xtra400|UltraMax400|Verita200D|Vision3250D|Vision3500T|Provia100F|Ektachrome100|Kodachrome64|Vision350D|Vision3200T|Portra160|Portra800|Portra800Push1|Portra800Push2)BankFailure$' --no-tests=error --output-on-failure
ctest --preset linux-debug -L '^gpu$' -LE '^(multi-gpu|tall-stress)$' -E '^Ffi[.]Gpu[.]((C200|Pro400H|Xtra400|UltraMax400|Verita200D|Vision3250D|Vision3500T|Provia100F|Ektachrome100|Kodachrome64|Vision350D|Vision3200T|Portra160|Portra800|Portra800Push1|Portra800Push2)BankFailure|GrainV2(XtraAndUltraMax|Provia|Ektachrome|Kodachrome|Vision350DAnd200T|Portra160|Portra800|Portra800Push)Staged)$' --no-tests=error --output-on-failure
```

In both Debug workspaces, keep the Portra 400 and Velvia 100 placement
proofs and every other ordinary workspace test. Run all placement proofs
on both Release toolchains. Keep the existing ignored-test policy.

```sh
cargo nextest run --workspace --locked -E 'default() - (package(=film-juicer-core) & kind(lib) & test(/^film::density::grain_v2::tests::(c200|ektar|ektachrome_100|gold|kodachrome_64|portra_160|portra_800|portra_800_push1|portra_800_push2|pro_400h|provia_100f|ultramax_400|verita_200d|vision3_50d|vision3_200t|vision3_250d|vision3_500t|xtra_400)_continuous_footprint_certificate$/))'
```

Before using a reduced selection, compare full and filtered `ctest -N -V`
on the same preset and flags. Compare test names and arguments, including
stock, polarity and witness mode. Compare `cargo nextest list` with and
without `-E` using the same workspace and profile as the run. Check the
binary IDs and full test names. Require exactly the named omissions and
retain newly added unrelated cases. Use the full matrix on unexplained
drift or an empty selection. Confirm completions against discovery.

The local trade-off is later detection of large-frame and long-sweep
regressions, stock-specific Linux path defects,
Debug-only render and recovery failures, or Debug-only placement and
rounding regressions.

### Stage identity and reuse

Unshipped prose or review alone needs no build or restaging. A branch
switch or new commit changes stage identity even for an identical tree.
Before the next stage use, check branch, commit and complete build identity.
Even linked Release tests import production libraries. Refresh stale Release
stages through the [production sequence](#release-package-checks). Refresh
and audit a required Debug stage in its own testing-enabled preset.
Never edit a stamp to claim success or repair records from a consumer.

For reuse after a provenance-only refresh, rule out full-run triggers. Match
`Inputs SHA256`, module, installed names and bytes, linked libraries,
settings and case inputs to the passing control. Verify the fresh record
and stamp and account for every changed field. Classify any input change
on its merits. A refresh alone cannot satisfy fresh qualification.

Where reuse is allowed, keep each pass under its original revision with
its command, transcript and exit status. Establish the following before
relying on it.

- Match actual inputs, including source, headers, generated rules,
  toolchain, flags, features, executable and library bytes, runtime files,
  fixtures, relevant environment, paths and loader behavior. For GPU cases
  match the device and driver version. Trace any upstream difference to
  where its effects end.
- Compare full and selected discovery. Check CTest names, executables,
  arguments, labels, filters, fixtures and setup order. Match nextest
  binary IDs, names, profiles and features. Account for omissions and new
  registrations. Counts alone cannot prove equivalence.
- A changed module invalidates **every case that loads it**. A changed
  executable, library, fixture or other case input invalidates its consumers.
  Missing identity, an unresolved relevant failure or a requirement for a
  fresh observation precludes reuse. Run the missing checks. Use the full
  matrix if impact is uncertain or an exception fails.

Compare ordinary runner output and exit status with the expected selection.
Empty or incomplete selections fail. Distinguish new passes, reused passes,
failures and outstanding checks. Identify optional, ignored, waived and
deferred work separately. An outstanding check blocks the corresponding
claim. Never combine partial runs into a fresh qualification.

### Colour controls

The original spectral fixtures use fixed input and output settings. Two short
GPU cases run alongside them on each preset to cover the selectable curves
and output range. Neither writes image expectations. See the [independent
vectors and tolerances](../rust/film-juicer-core/tests/fixtures/color/extended.md).

- `Scanner.Gpu.ColourTransforms` checks transfer functions, adapted colour,
  raw reconstruction, the centre-weighted meter and manual and automatic
  exposure before film response. The production CUDA helpers use a varying
  chromaticity table or separate spectral channel responses so the small
  chart can isolate each reconstruction method. The writer checks cover
  signed and above-one codes for every output, clipping and overflow.
- `Ofx.Gpu.ColourControls` runs the staged plug-in with real stocks. It
  checks timed controls, thumbnails and recovery, and compares all ten
  output curves against the catalogue and independent scalar equations
  with clipping on and off. Both linear and encoded results must return
  to the same words after a clip edit and reversal.
  Sharpened cube corners exercise negative and above-one values. A corrected
  white on positive stock exercises AP1 compression without sharpening.
  Debug writes the diagnostic log in a temporary directory.

The scanner route and DIR suites also check the asynchronous failure and
recovery path. Ordinary tall-frame tests compare split and whole launches.

### Wide halation

[Core schedule tests](../rust/film-juicer-core/src/optics/halation_frame.rs)
and [projection tests](../rust/film-juicer-plugin/src/cuda/frame_policy.rs)
check the executing grid of each blur. Only positive-strength reflection
bounces 2 and 3 can halve sigma, and only at full sigma of at least 15 px
with both sides even and at least 8 px. Scatter, bounces 1, 4 and 5, odd
frames and frames with a shorter side below 8 use full size. The wide path
starts at exactly 32 px **after** this choice for stock and custom filters.
A 40 px bounce reduced to 20 px keeps its previous words. Several paths
can run in one frame.

The [original captures](../rust/film-juicer-core/tests/fixtures/optics/halation-frame/README.md)
remain intact. Tests compare 48 of 52 cases and 16 of 20 products unchanged,
derive the wide words for `pixel-one`, `pixel-small` and the four `active/3`
products, and check Gaussian errors for the two inputs whose gain rounds to
zero. [ABI checks](../docs/ffi.md) cover the new value and existing layout.

`Scanner.Gpu.Routes` runs the [device comparisons](scanner/halation_test.cpp).
The exact check uses rounded factors, fused updates and every float store.
The separate accuracy check uses unrounded double factors, feedback and
stores. It bounds maximum absolute error by one millionth of the absolute
reference peak for each raster. The same selection checks the first 1,200 px
bounce after a failed frame. `Ofx.Host.Render` checks the message and lease
order without a GPU. `Ofx.Gpu.FrameAndPrintEdits` runs the staged probe with
`--frame-and-print-edits` and checks the first wide-halation picture after
reopening. `Ffi.Gpu.ProductionPreparedRender` runs the probe with `--summary`.

### Finished film with DIR off

`Profile.Gpu.NativeSafety` runs the [finished film readings](dir/reference/README.md#finished-film-readings)
in every GPU selection. It compares both device samplers with the independent
reference on all 88 curves, isolates the three changed results on custom curves
and launches production development from source RGB and camera-linear planes.
Run it with `-R '^Profile\.Gpu\.NativeSafety$'` on a built tree. The reference
is checked in. The GPU test needs no Python generation or external profiles.
Keep `Scanner.Gpu.Routes` and `Scanner.Gpu.DirLayouts` for selected exposure
axes, active DIR and cached, mixed and recomputed inputs.

### DIR identities and source faults

The core tests force the recipe finish. They also check
[the independent tables and pictures](dir/reference/README.md) for all 88
developments and 21 fractional cases. `Film.Gpu.Dir` and `Film.Gpu.DirSpread`
run the CUDA calculation with the recorded tables. `Scanner.Gpu.Routes`
also checks source, spread and final density against an independent reading
of the actual Rust tables on Direct and Print. The staged
`Ofx.Gpu.DirControls` compares moving and settled frames at the same time
and checks timed reads. `Ofx.Gpu.FrameAndPrintEdits` includes the first
frame of reopened grades and a check for narrowing of stock strengths.

For DIR construction, projection or submission
changes, also run the following from the workspace root with each affected
preset's `CARGO_TARGET_DIR` as above. Add `--release` for Release.

```sh
cargo nextest run --locked -p film-juicer-plugin --features dir-test-support -E 'test(prepared_dir_identity)'
```

This enables the constructor injections across the crate boundary. Keep
the feature out of product builds. The default projection test covers
ordinary inactive, zero-width and spatial recipes.

`Scanner.Gpu.DirLayouts` links production Rust. Its native tests supply the
mapped Rust fields, force the spread finish during decode and check actual
prepared tables, payloads, launches and cold and warm pixels on both routes.
They also sample the device flag immediately after combined and streamed DIR
sources and check deferred attribution, stopped work and recovery. The extra
readbacks run only in the source-fault test. `Scanner.Gpu.Routes` compares
edits on two instances and streams with first pictures from fresh instances.
These small cases run in each GPU selection because ordinary pixel comparisons
cannot detect a reserved key or a fault lost before filtering.

The same Routes selection exercises GPU table publication on every preset.
`TablePublication` changes the selected exposure axis with DIR off, injects
copy and event failures, and compares returns and retries on another stream
with fresh controls. It checks film, output gamut, the four Print sets,
both axes of each wide filter and the separate Legacy grain owner. It also
checks late errors at poll and final drain. `TableStreams` holds one frame
while other streams join its actual event or finish independent warm reads.
These small tests need [observed operations](resource/observed_operations.cpp)
because correct pixels alone cannot show whether a wait occurred or whether
an untouched allocation survived. The observations stay in test targets.

`Resource.Gpu.PinnedUpload` checks the same transfer path with guarded
inputs on either side of 128 MiB. It compares every byte, including the
16-byte final piece, and exercises shared STBN ranges, paired curves and
partial Print writes. An independent thread releases a held stream after
the test observes the host wait. The tests use live events in logical
epochs on one device. Injected event errors and simulated loss exercise
failure attribution and cleanup. They do not establish live driver loss.
Run this case with `Resource.Gpu.DeferredDestroy`, `Scanner.Gpu.Routes`
and `Scanner.Gpu.DirLayouts` when changing staging or upload lifetimes.
These cases run in each GPU selection because small tables rarely fill
the shared pool or exercise recovery between pieces.

### Tall frames and long halation sweeps

The full GPU selection includes all 37 cases. Routine runs keep
`Direct.Ordinary`, `Print.Ordinary`, `Grain.Prepared` and `Halation.Bands`,
including stop, gate-tap and setup-failure checks. Verify that
`tall-stress` selects exactly `Halation.Quality`, `Halation.Stock8`,
`Halation.Stock35` and both Direct and Print for each of these extents
under `Ofx.Gpu.TallFrames.`.

```text
8x131070 7x131071 8x131080 8x524280 7x524281 8x1048560 7x1048561 8x1048562
8x2097120 7x2097121 8x2097122 7x5592405 8x5592406 524281x8 2097121x8
```

For stress-only discovery add `-N -V` to this command. No routine case may
appear in that selection.

```sh
ctest --preset linux-debug -L '^tall-stress$' -LE '^multi-gpu$' --no-tests=error --output-on-failure
```

`Ofx.Gpu.TallFrames.*` uses [the in-process OFX host](ofx/tall_frames_test.cpp)
with observed CUDA objects and test replacements for the block-row and band limits.
The ordinary entries compare whole pictures at 65,535, 3 and 5 block rows.
The small cases read a plane immediately after each striding launch. They
poison overwrite-only outputs and compare live inputs before and after
in-place operations. The Print carrier case holds the picture fixed through
both scratch layouts with and without forced 64-sample carries.
The prepared grain entry binds the dye and correlation kernels independently.
It covers pointer sharing, cyan layers and both tiled blur paths.

The extent entries run Direct and Print with fixed exposure, first with DIR off
and then with DIR on without spatial spread. [GPU checks](ofx/tall_frame_pixels.cu)
compare every word, including alpha and padding, with an independently indexed
64-row control on the repeating input. Distinct clean draws at both caps
are sampled before reuse and checked against a compact render. Halation,
grain, defects, optics and diffusion retain their global positions. The tests
move the grid and sweep boundaries separately, comparing whole results and
both sides of each seam at the original coordinates. A coordinate-only
probe checks gate mask taps near the binary32 integer precision limit. Grain v2 requires a rendered footprint
of at least 0.25 texels, so longer extents use legacy grain. These tests need
substantial free device memory. They check headroom before allocation and
share the GPU lock with other single-device tests.

[Band tests](scanner/halation_bands_test.cpp) check the carried recurrence,
the turn, reduced planes and recovery after a failed launch. A controlled
signal checks that the image and sweep pilots stop the current sequence.
The separate `HalationBands.Preflight` filter in `JuicerTallFrameTests`
measures staged line lengths on both axes. [Long lines](scanner/halation_test.cpp)
repeat the exact and double-reference comparisons, including both stock
four-column cases with isolated blurs, weighted prefixes and RGB at both
band lengths. The maximum custom tail has an execution and finiteness
check. Run the group with the matching preset after building and auditing.

```sh
ctest --preset linux-debug -R '^Ofx[.]Gpu[.]TallFrames[.].+$' --no-tests=error --output-on-failure
```

These cases include spatial DIR with different row limits and two band
lengths. The [line reference](dir/tall_spread.cpp) checks the small results
and probes both sets of seams on large images. The 8 × 131,080 case includes
reduced grids. Keep the timing and free-memory stops in place for pilots.
The separate packed start tests in `Scanner.Gpu.Routes` exercise the real
callback on either side of 128 MiB with the upload pool partly occupied.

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

Follow the [selected scope](#routine-local-selections). A Windows-only
Release check runs the complete Windows sequence and may skip the WSL
stage. When both platforms are required, finish both production checks
before enabling tests in either Release tree. This includes every retained
product-code qualification. If a focused check expands to both systems,
establish that order for the combined run.

Stage once per required Release preset and production identity with
testing and benchmarks off. Use a toolchain environment without Python. Run both
strict C11 probes with CUDA hidden. Use Python 3.13 afterwards to inspect
the production record, dependencies, exports, resources and notices.
Validate the loose stage. Create a Linux product archive only on explicit
request for a Linux Release package. Never create a Linux Debug archive.
For a requested distribution build, replace `bundle-stage` with
`bundle-archive` in the producer commands and pass `--require-archive` to the
bundle checks. An archive recorded by the producer remains mandatory regardless
of the flag. The audit checks the current platform's archive path and
rejects a missing recorded file, altered bytes or an unrecorded file there.

```sh
cmake --preset linux-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE
cmake --build --preset linux-release --target bundle-stage JuicerProductionOfxProbe JuicerProductionCudaAbiProbe
CUDA_VISIBLE_DEVICES=-1 out/build/linux-release/tests/bin/JuicerProductionOfxProbe out/stage/linux-release/candidate/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
CUDA_VISIBLE_DEVICES=-1 out/build/linux-release/tests/bin/JuicerProductionCudaAbiProbe
python3.13 scripts/check.py bundle --stage out/stage/linux-release/candidate --build-dir out/build/linux-release
```

On Windows use the VS x64 developer shell. The ABI target produces its own
cuFFT sibling, even with testing disabled. Give only the probe children a
System32-only PATH.

```powershell
cmake --preset windows-clang-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF -DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE
cmake --build --preset windows-clang-release --target JuicerProductionCudaAbiProbe
cmake --build --preset windows-clang-release --target bundle-stage JuicerProductionOfxProbe
$bin = "out/build/windows-clang-release/tests/bin"
$stage = "out/stage/windows-clang-release/candidate"
$module = (Resolve-Path "$stage/juicer.ofx.bundle/Contents/Win64/juicer.ofx").Path
$cold = New-Item -ItemType Directory -Force "out/validation/windows-clang-release/cold-$PID"
Copy-Item -LiteralPath "$bin/JuicerProductionOfxProbe.exe" -Destination $cold.FullName
cmake -E env CUDA_VISIBLE_DEVICES=-1 "PATH=$env:SystemRoot\System32" "$($cold.FullName)\JuicerProductionOfxProbe.exe" $module
cmake -E env CUDA_VISIBLE_DEVICES=-1 "PATH=$env:SystemRoot\System32" "$bin/JuicerProductionCudaAbiProbe.exe"
python scripts/check.py bundle --stage $stage --build-dir out/build/windows-clang-release
```

Check each exit status before proceeding. After all required production
checks pass, keep the same checkout, build directory and toolchain. With
Python available, build the selected tests and audit the **same** `candidate/`
again before CTest. The examples build the full test suite.

```sh
cmake --preset linux-release -U CMAKE_DISABLE_FIND_PACKAGE_Python3 -DBUILD_TESTING=ON -DJUICER_BUILD_BENCHMARKS=OFF &&
cmake --build --preset linux-release &&
python3.13 scripts/check.py bundle --stage out/stage/linux-release/candidate --build-dir out/build/linux-release
```

```powershell
cmake --preset windows-clang-release -U CMAKE_DISABLE_FIND_PACKAGE_Python3 -DBUILD_TESTING=ON -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset windows-clang-release
python scripts/check.py bundle --stage out/stage/windows-clang-release/candidate --build-dir out/build/windows-clang-release
```

The Release test build imports the production libraries. It has no rules
to rebuild or install the product. In a Release consumer `bundle-stage`
requests a full read-only audit and `bundle-archive` additionally requires
an existing recorded archive. CTest also runs the
`Ffi.Host.ReleaseCandidate` setup fixture once before a selection that
loads the Release bundle, even when running only GPU cases. Leave fixture
setup enabled and count this host check separately from GPU results.

Protect controls, failure evidence, required symbols and reproduction
inputs before any overwrite. Preserve the stage, `BUILD-INFO.txt`, stamp
and any recorded archive through validation. For packaging changes keep
both build graphs and commands. Compare separate hash, size and modification
time inventories before enabling tests, after building them and after
running them.

Run the disposable suite on both systems for packaging and its tests,
configuration, install rules, package verification, fixture gating, CI
affecting those paths and release qualification. Omit it on unrelated
local edits. Both hosted Release jobs retain it.

Use `python3.13 tests/packaging/check_release.py` (Windows `python` in the
developer shell) to exercise the graph on small disposable files. It checks
missing and altered inputs, the benchmark launch guard without a benchmark
run, branch and option changes, project-root validation, the analysis target
in both roles, the unchanged round trip, install rule invalidation, failure
recovery and packaging time with a fixed source epoch. One case gives the
real compression command a missing input. It must fail with its error and
partial file kept, no success record and an ordinary retry. The suite checks
that a temporary hard link present before the request or created by the
last install cannot redirect compression or survive valid archive reuse.
Both saved records must match the expected bytes. Even a trailing carriage
return on both forces replacement. The producer must reject missing,
duplicate, substituted or reordered library paths before updating identity.
The producer and audit must reject a module mapping that points to a copy
elsewhere in the build directory, even when the bytes match.

Staging cases damage the old bundle, add links and unusual names to it and
expect a clean one. Other cases obstruct the records, the archive, their
temporary names and the stage directories, set `CMAKE_INSTALL_MODE` and
`DESTDIR`, change inputs or evidence without a new time and stop a request
partway. After the fault is cleared, an ordinary retry and audit must pass.
The audit must reject what a defective install rule adds, alters or removes.
On Linux the suite bounds requests with writerless pipes, including ones
in place of settings, a linked library, the built module or the generated
install program. The last install also puts pipes at the archive and both
saved record names in separate cases.
The Release audit uses the saved production install program.

Identity checks the declared parents before Ninja creates stage directories.
A current `bundle-stage` can skip installation. An early failure can leave
both records intact while directories, metadata or producer scratch change.
The producer must withdraw both records before recursive deletion or
installation. An interrupted replacement must leave no matching pair for
partial output. Missing declared stage outputs force a new install. An
early refusal alone need not do so. Always audit before use.

Every `bundle-archive` producer request reinstalls the loose inputs and
the built module into an empty bundle. The suite checks loose input edits
with restored timestamps after both loose and archived stages. Reinstalling
and auditing cannot establish that a backdated source was recompiled.

On Windows the suite holds records and temporary files open, checks that
the producer stops before compression and retries after the handles close.
It checks surviving records and outside files before recovery, including
hard-link identity and read-only protection at both publication destinations.
Archive reuse must refuse either saved record if the last install made it
read-only. Clearing the obstruction must allow both targets and the audit.
Saving a read-only install program must leave a writable copy for subsequent
requests. The producer refuses a prefix containing `[` before changing the
stage.
Each case uses its own temporary directory, so named cases can run at the
same time, for example `check_release.py ReleaseBundleTests.test_archive_is_explicit`.
The fixture substitutes a small archive for Rust and omits binary export
inspection. The actual product still needs both production probes and audits.

Run the selected [host, GPU and Rust checks](#validation-cadence) for each
required Release preset after its audit passes. The second audit verifies
the original packaging record, module and bundle hashes, staged inputs, exports
and runtime dependencies. For a recorded archive it also verifies the
archive hash, every member and the complete gzip stream. A missing or changed candidate
blocks testing. Preserve the evidence, correct the cause and repeat the
production and test checks. For a damaged output that Ninja sees as
up to date, invalidate the producer's `bundle-stage.stamp` after preserving
it and rebuild with both options off. Never substitute a build-cache module. Linked
unit tests retain their own executables and test fixtures.

The Windows-only
`Ofx.Host.WindowsLoad.*` cases run one process each. Scratch layouts use a
private OFX copy. Cases that load the staged cuFFT sibling hard-link it and
unlink the scratch name before recursive cleanup. Missing links its preloaded
namesake the same way.
They use a private copy if the DLL has the Windows read-only attribute so
cleanup cannot clear it on the staged file. They also copy across volumes
or on filesystems without hard links. Each copy reports the reason and byte
count. Other link errors fail setup. Preload keeps a private namesake because
it must be a different file from the sibling. Its later alias shares the
sibling. Both names use ordinary scratch cleanup when the sibling is private.
Export uses a separate OFX copy as the invalid sibling.
For clean-machine acceptance run the host from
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
| DIR photographic reference | [Finished curves and hand calculations](dir/reference/README.md), [Python checks](tooling/test_generate_dir_reference.py), the [core film test](../rust/film-juicer-core/src/film.rs) `dir_reference_development` and [device readings](profile/native_cuda_safety_test.cu). |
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
live here, including the [DIR reference](dir/reference/README.md),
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
