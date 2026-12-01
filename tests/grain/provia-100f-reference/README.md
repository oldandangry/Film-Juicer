# Fujifilm Provia 100F Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock fujifilm_provia_100f --calibration tests/grain/calibration/provia-100f.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Fujifilm Provia 100F bank notice](../../../Resources/grain/provia-100f/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/provia-100f/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `8b8345a4e5a7a0991b67c0e06d713ece57d5b6217945ea241d7b75148c8b3d5a` |
| `footprint-32.f32` | `16cf153e3f8d43f7d42baece12a9b1139e883611f01050636b36ac39845bcd4a` |
| `footprint-37.5.f32` | `23fb7fbec23c2091ccb8cffd74ae39f3403cd75ef0dd30d45cf7f8ec9c0746d9` |
| `footprint-9.375.f32` | `eee6d1c23d69c29844df8ea91dd952323c4e71d0c004623e765cf71a441bf246` |
| `reference.tsv` | `e483703ff9f47d0c74d27755e8d67c93a8d2e3f317acd747f490870e8ba8407f` |

Probe columns are pitch, footprint, X, Y, seed, record index, raw-bank net
coordinate and signed density delta. The scalar sampler checks all 3,360
independent rows in authored level order. For physical developed net density
`N`, the production aperture witness queries the scalar sampler at
the gross coordinate `maximum_gross - N` for that record, expressed in the
oracle's net units by subtracting the stored offset. It compares the signed
delta to grain-on minus grain-off at the original physical density using the
Swift 9.375 and 37.5 texel tables, fixed seeds and fractional time on both
positive routes.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Fujifilm Provia 100F's frozen bank.
Spectral checks use Fujifilm Provia 100F's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
