# Kodak Ultramax 400 Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock kodak_ultramax_400 --calibration tests/grain/calibration/ultramax-400.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Kodak Ultramax 400 bank notice](../../../Resources/grain/ultramax-400/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/ultramax-400/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `4fd20c9417fa1097d32bfb122cbdd5d826c5d1132bed0bceb66a811e52e32edd` |
| `footprint-32.f32` | `6dd7ee79d739ec549e6318b0cca39f8f24f8ba16d646b8f0c2d39708aff2465c` |
| `footprint-37.5.f32` | `50175360bcf8f99584eb334fd2ab0b82e26e66ae488f3acb6bdbe252ce766dd6` |
| `footprint-9.375.f32` | `800f0885e15c817d5427c688e1e845073f321fdb9da64e5e741f4f86f98b230c` |
| `reference.tsv` | `f938f4742b4bf46a54a24e7a412123f236609e90e0a011b9b1ab7cfdaa602538` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Kodak Ultramax 400's frozen bank.
Spectral checks use Kodak Ultramax 400's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
