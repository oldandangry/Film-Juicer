# Kodak Vision3 200T Grain v2 reference

The [bank generator](../../../docs/grain-v2-bank-authoring.md) used the
Film-Juicer CDF3 response and the [rounded trial calibration](../calibration/vision3-200t.json)
with `--stock kodak_vision3_200t --footprint 37.5`. It ran on
Ubuntu 24.04 with Swift 6.1.2 and pinned Fotufilm. The
[bank manifest](../../../Resources/grain/vision3-200t/manifest.json)
records the inputs and digests. The [bank notice](../../../Resources/grain/vision3-200t/NOTICE.md)
gives the Kodak graph edition and the calibration's optical-to-dye approximation.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `6f06d0f5d663a2305ee34c918630b5a2813b1f5b3971c289d559e4053b581ed9` |
| `footprint-9.375.f32` | `3dc59b0a550d0f2744997a2707f442cbcdf7c28b7bf216c7abaf6719fbe959dd` |
| `footprint-32.f32` | `d1a1e07147d2fce54db47797fdd1789a7b1e1d1fed155cf47c144a3fc19b39f9` |
| `footprint-37.5.f32` | `48f57ef167307ad861a4d66cd384ed0928f775ce140166b2123538e0689b9a14` |
| `reference.tsv` | `af005cf163741e4205a20fbba6bf47da9b58423aac2f87ead9ad29e4a9b29378` |

Probe columns give the pitch, footprint, X, Y, seed, record index, net density
and signed density delta. The scalar sampler checks all 3,360 rows. The
production aperture witness uses the independent 9.375- and 37.5-texel
tables for Full and proxy sampling at fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

The [density certificate](../../../rust/film-juicer-core/src/film/density/grain_v2.rs)
uses the bank's placement and periodic extrema. The
[spectral witness](../../../rust/film-juicer-core/src/scanner/film_spectral_witness.rs)
uses this stock's curves and dyes.
