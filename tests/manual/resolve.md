# DaVinci Resolve acceptance

CTest proves the public numerical, preparation, CUDA, and synthetic OFX
contracts. A short Resolve check covers the proprietary-host boundary that
CTest cannot exercise.

Migration status: the owner reported this checklist passed on Windows Release
on 2026-09-19. No further Windows Resolve evidence is outstanding for the
public test-suite consolidation.

The owner also reported native Linux migration and validation complete and
passing on 2026-09-19, including the installed Resolve-library preload. No
further Linux owner-run evidence is outstanding for this consolidation.

## Candidate preparation

From a Visual Studio 18 x64 developer PowerShell in `C:\Dev\Codex`:

```powershell
cmake --preset windows-clang-release -DBUILD_TESTING=ON
cmake --build --preset windows-clang-release
ctest --preset windows-clang-release
cmake --preset windows-clang-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset windows-clang-release --target bundle-archive
```

The unfiltered CTest command is the complete automated run on a supported GPU
machine. With testing off, the archive target cleanly restages the shipping
candidate at:

```text
C:\Dev\Codex\out\stage\windows-clang-release\shipping\latest\juicer.ofx.bundle
```

Never copy the `testing` stage into Resolve.

Close Resolve, preserve any existing Juicer bundle outside the OFX search
directories, and copy the complete candidate to the normal plug-in directory:

```text
C:\Program Files\Common Files\OFX\Plugins
```

Do not install only the `.ofx` binary.

## Focused host check

Use a disposable project and a short chart or clip with neutral gray, saturated
color, shadows, highlights, and a hard bright edge. Keep input/output settings
fixed and check:

- Juicer is discovered under **OpenFX → Negative-juice**, its profile lists
  populate, and an instance can be added and removed.
- Kodak Portra 400 renders through negative direct and negative print routes.
- Kodak Ektachrome 100 renders through positive direct and positive print
  routes. Use Kodak Professional Portra Endura for the two print checks.
- An RGBA input preserves opaque, fractional, and transparent alpha.
- Scatter/halation Off, scatter only, back-reflection only, and Both render at
  full and half scale without an obvious physical-scale discontinuity.
- A longer render can be cancelled and followed by a successful render.
- Two instances can render and be removed, after which the project and Resolve
  close without a crash, hang, CUDA error, or stuck resource.

A dated owner statement that this focused checklist passed is sufficient for
the migration record. Save extra captures or diagnostics only when they help
explain a failure; a mandatory evidence form is intentionally not used.

This consolidation changed no production rendering or resource ownership, so
Debug repetition, forced context reset, profiling, benchmarks, and reference
regeneration are not acceptance gates.

## Spectral scanner and saved projects

Repeat the four route checks above on one deterministic frame after the approved
host installation. Verify finite output for each route.

- Open one disposable copy of the ordinary cubic project and one disposable copy
  of the Grain Preview cubic project. Record the loaded plug-in IDs and verify
  that each copy retains its film and paper choices, route, and unrelated
  animated controls.
- Confirm that the scanner grid control no longer appears or accepts keyframes.
  Record any host message or load failure involving the saved scanner setting.
- Render frames spanning the old scanner keyframes. Compare the unrelated
  animated controls with the original export. Resave and reopen each disposable
  copy, then repeat the checks.
- Retain the hashed project originals, per-route frame captures and the owner's
  delivered-look decision.
Record the installed bundle hash and any unavailable saved-project or platform
check. Repository tests cover CUDA output and resource transitions but cannot
establish Resolve's handling of a removed OFX parameter.
