# Benchmarks

For Release, first complete the [production package checks](../README.md#release-package-checks).
Keep the audited candidate in the same preset. Release benchmark builds
require Python 3.13 and the package inspection tools, even with tests off.
The benchmark target audits all loose files, any recorded archive, the producer inputs
and the revision before launch. A failed check blocks launch and leaves
the stage intact. Configure with `JUICER_BUILD_BENCHMARKS=ON` and build
`JuicerRenderBenchmark` to time the guarded cold and warm render cohort. The
elapsed time includes loading, rendering and readback. The harness loads the
staged OFX module and requires a CUDA device.

The [tagged benchmark guide](https://github.com/oldandangry/Film-Juicer/blob/archive/spectral-cutover-2026-11/tests/benchmarks/README.md)
records the historical comparison tools and capture inputs.
