# Author a Grain v2 bank

The maintenance command lists capture stocks through the same catalog as the
effect. It evaluates the selected profile's CDF3 curves at its Float32 exposure
knots, at gamma 1 before development normalization or DIR. The response is in
C/M/Y order. For a positive stock the adapter reflects each record about the
sum of its endpoints for Fotufilm's increasing internal curve and sets its
reversal flag.

Use Ubuntu 24.04 x86-64, Python 3.13, the repository's pinned Rust, and Swift 6.1.2.
Verify the Ubuntu Swift archive with its detached signature and the Swift 6.x
release key before extraction. Check out Fotufilm at the exact revision below.
The command builds only the explicit maintenance tool, in a scratch directory
that it creates. Halide is disabled. The product build, fixture consumers and
the plug-in read frozen assets. [Swift tarball verification](https://www.swift.org/install/linux/tarball/) ·
[Pinned Fotufilm revision](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600)

```sh
scratch=$(mktemp -d)
python3.13 scripts/generate-film-bank.py prepare \
  --fotufilm /path/to/fotufilm-engine \
  --swift /path/to/swift-6.1.2-RELEASE-ubuntu24.04/usr/bin/swift \
  --output "$scratch/tool"
python3.13 scripts/generate-film-bank.py list
python3.13 scripts/generate-film-bank.py generate \
  --tool "$scratch/tool" --stock kodak_gold_200 \
  --calibration tests/grain/calibration/gold-200.json \
  --output "$scratch/kodak_gold_200"
```

For another stock, choose its exact capture key from `list` and supply a new
calibration JSON. A separate key identifies each push variant. Every field in
the Gold example is required. The destination must be a new directory.
[Portra 160 calibration](../tests/grain/calibration/portra-160.json) ·
[Portra 400 calibration](../tests/grain/calibration/portra-400.json) ·
[Portra 800 calibration](../tests/grain/calibration/portra-800.json) ·
[Portra 800 Push 1 calibration](../tests/grain/calibration/portra-800-push1.json) ·
[Portra 800 Push 2 calibration](../tests/grain/calibration/portra-800-push2.json) ·
[Gold calibration](../tests/grain/calibration/gold-200.json) ·
[Ektar calibration](../tests/grain/calibration/ektar-100.json) ·
[C200 calibration](../tests/grain/calibration/c200.json) ·
[Pro 400H calibration](../tests/grain/calibration/pro-400h.json) ·
[X-Tra 400 calibration](../tests/grain/calibration/xtra-400.json) ·
[Ultramax 400 calibration](../tests/grain/calibration/ultramax-400.json) ·
[Verita 200D calibration](../tests/grain/calibration/verita-200d.json) ·
[Vision3 50D calibration](../tests/grain/calibration/vision3-50d.json) ·
[Vision3 200T calibration](../tests/grain/calibration/vision3-200t.json) ·
[Vision3 250D calibration](../tests/grain/calibration/vision3-250d.json) ·
[Vision3 500T calibration](../tests/grain/calibration/vision3-500t.json) ·
[Provia 100F calibration](../tests/grain/calibration/provia-100f.json) ·
[Kodachrome 64 calibration](../tests/grain/calibration/kodachrome-64.json) ·
[Velvia 100 calibration](../tests/grain/calibration/velvia-100.json)

| Calibration field | Meaning |
| --- | --- |
| `strength` | Coating-model input in density units (D). Cite the measurement, fitting method or authored value and its density convention. |
| `size_mm` | Physical Fotufilm grain size in millimetres. Supply the value used by the calibration method. |
| `layer_weights` | Three positive weights in C/M/Y order. |
| `base_density_offset` | Offset added to net CDF3 for the gross density used to index the coating. The loader removes this offset when interpreting net density. |
| `fog_density` | Separate grain-forming fog for the coating model. |
| `read_density` | `net` or `gross` for the RMS target, matching its source convention. |
| `radius_span` | Fotufilm crystal radius span, from 1 to 20 inclusive. |
| `sublayer_shares` | Four Fotufilm sublayer shares that sum to 1. Each emitted JSON number must decode to a Float32 strictly between 0 and 1. |
| `coating_density_scale` | Fotufilm coating density scale, from 0.25 to 4 inclusive. |
| `provenance` | A `basis` of `measured`, `fitted`, `authored` or `trial` and a `source` that identifies what was measured or assumed. |

Run `python3.13 tests/grain/test_generate_film_bank.py` from the repository
root to check calibration admission without starting Cargo or Swift.

Reuse a source calibration when stock, process and density conventions match.
Record which individual parameters came from a measurement and which remain
estimates. Shipped banks use Film-Juicer's own density curves and +0.10 D
working offset. Vision3 50D and 200T use trial amplitudes derived from Kodak's
48 µm granularity plots and existing Vision3 coating settings. Portra 160 uses
a trial strength informed by relative print-grain ordering and inherits its
grain size and dye weights from the Portra 400 model. Normal Portra 800 uses
a 0.011 D trial strength estimated from the Portra and Ultramax family
comparison. Portra 800 Push 1 and Push 2 carry that target into independent
fits of their pushed density responses. The recovered
Provia 100F strength carries forward an earlier RMS fit. Kodak Ektachrome
100, Kodak Kodachrome 64 and Fujifilm Velvia 100 each use a stock-specific
strength fitted to the optical 48 µm RMS at gross visual density 1.0.

For Fujifilm Velvia 100, the published target is 0.008 D optical RMS at
gross diffuse visual D = 1.0 through a 48 µm aperture. A coating-model
input of 0.008 D yielded 0.004431 D centered optical RMS. The fitted
`strength` of 0.0138 D yielded 0.007867 D centered optical RMS in both
Swift and production CUDA.
Velvia 100 uses its own CDF3 response and borrows Provia 100F's coating
assumptions. [Ektachrome 100 calibration](../tests/grain/calibration/ektachrome-100.json) ·
[Velvia 100 bank notice](../Resources/grain/velvia-100/NOTICE.md)

A catalogue sweep may use explicitly labelled trial parameters, including
for push variants. Those trials exercise coating generation.

The manifest hashes both payloads, the source profile and the exported response.
It records the calibration, polarity, adapter hashes, Swift version, Fotufilm
revision, coating seed and footprint measurement seed. The directory also
contains the evaluated response, independent footprint statistics at 1, 9.375
and 32 texels, and 3,360 reference samples from the pinned Swift sampler. Add
more tables with repeatable `--footprint` arguments. The qualified range is
1 to 37.5 texels, inclusive. At large widths, Fotufilm's centre-placement
measurement can clip the square at the placement margin. For ordinary
verification use the frozen independent tables and probes.

Shipping any additional stock also requires its own density and spectral
qualification, resource attribution, package entry and explicit product
admission. See the [Gold notice](../Resources/grain/gold-200/NOTICE.md) and
[Portra certificate](../tests/grain/portra-grain-v2-certificate.md).

## Reproduce a certificate from a frozen bank

From the checkout root, use the pinned Rust toolchain to derive the seven
compiled Grain v2 certificate declarations. The example reads the bank's
little-endian Float32 `records.f32` and `sums.f32` in C/M/Y and exposure-level
order. It needs no bank generation setup.

```sh
run_dir=$(mktemp -d)
cargo run --locked --release -p film-juicer-core --example derive_grain_certificate -- \
  Resources/grain/portra-160 "$run_dir/portra-160.rs"
```

The command writes `portra-160.rs` to the separate output directory. Choose an
existing directory on a filesystem that supports hard links and a fresh output
filename. Publication happens after derivation and preserves any existing file.
Use the bank's `manifest.json` to verify both input hashes and compare the emitted
declarations with the [stock module](../rust/film-juicer-core/src/film/density/portra_160.rs)
when reproducing a shipped certificate.

This procedure covers the 19 shipped banks with derived declarations. Portra 400
has separately authored placement and periodic tables with their own calibration
and route proof. See the [Portra 400 certificate and proof](../tests/grain/portra-grain-v2-certificate.md).
