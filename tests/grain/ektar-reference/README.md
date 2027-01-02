# Ektar 100 Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock kodak_ektar_100 --calibration tests/grain/calibration/ektar-100.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Ektar bank notice](../../../Resources/grain/ektar-100/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/ektar-100/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `a264b9aaadcbf18eff4bd97481ec9a5e80e53e304e14f11fb02fba1759e3297a` |
| `footprint-32.f32` | `ab1dd367e0b63686dad0cd2dc2e46bedb3001245c035b8245e584939c9ff6a54` |
| `footprint-37.5.f32` | `93884ab69ba8473e67199855a69df82ae548e17dcfd792fc8b216082d9e30499` |
| `footprint-9.375.f32` | `141c12994745c6c6e009f3b38c6c6a3e9b7f8ee7cc4b5a5978925f36411b9eec` |
| `reference.tsv` | `78e0502aaa0b51ede1d9a7d4b116c4be2654c50517e0d0d67258a8081b3d7678` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Ektar's frozen bank.
Spectral checks use Ektar's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
