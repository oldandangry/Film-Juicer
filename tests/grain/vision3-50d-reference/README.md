# Kodak Vision3 50D Grain v2 reference

The [bank generator](../../../docs/grain-v2-bank-authoring.md) used the
Film-Juicer CDF3 response and the [rounded trial calibration](../calibration/vision3-50d.json)
with `--stock kodak_vision3_50d --footprint 37.5`. It ran on
Ubuntu 24.04 with Swift 6.1.2 and pinned Fotufilm. The
[bank manifest](../../../Resources/grain/vision3-50d/manifest.json)
records the inputs and digests. The [bank notice](../../../Resources/grain/vision3-50d/NOTICE.md)
gives the Kodak graph edition and the calibration's optical-to-dye approximation.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `c29b3205549b3abecdd4d37a41fcdf6868d960237bddcba4107e50fd1b81dbed` |
| `footprint-9.375.f32` | `2e9ae828fb88ebd3b130f7399b28cd93679976e6b8fd7eebd37ddf32aac261d9` |
| `footprint-32.f32` | `1eed73c85ec3770873cdd0fdcb297a864bc9b8ba0a7aabdbf1c27321104c0836` |
| `footprint-37.5.f32` | `ee6f251d25c3b9e7c6409f3c40ee7d091990efc9cd8eec88b9144c2f9ca0c8d8` |
| `reference.tsv` | `fdfe51202ab7b906aabc177d4e0775c2a3a00d8e21f0696b951be5c3530221a5` |

Probe columns give the pitch, footprint, X, Y, seed, record index, net density
and signed density delta. The scalar sampler checks all 3,360 rows. The
production aperture witness uses the independent 9.375- and 37.5-texel
tables for Full and proxy sampling at fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

The [density certificate](../../../rust/film-juicer-core/src/film/density/grain_v2.rs)
uses the bank's placement and periodic extrema. The
[spectral witness](../../../rust/film-juicer-core/src/scanner/film_spectral_witness.rs)
uses this stock's curves and dyes.
