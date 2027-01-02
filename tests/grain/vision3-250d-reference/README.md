# Kodak Vision3 250D Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock kodak_vision3_250d --calibration tests/grain/calibration/vision3-250d.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Kodak Vision3 250D bank notice](../../../Resources/grain/vision3-250d/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/vision3-250d/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `87946e8ba9ad5e021004e04be26999061646b75ded3e9522b10886c0a47ed7bf` |
| `footprint-32.f32` | `5dd40bd00af635db274dabbd6fa289cc088f2715b2b96deaa728d08299ab34a1` |
| `footprint-37.5.f32` | `14e09759f7c7b24f51b7e42dbbcb7f3b9ec36eb9d3ab4b12fe4ea6d5c7751d20` |
| `footprint-9.375.f32` | `3a627da58cefe532eaefe155c95a1036b2b3276120804b718cf9f6a63bd8b161` |
| `reference.tsv` | `fb048275beb10435e7705440d7288820e85abbc5aa5b1b8192d840cda367dc50` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Kodak Vision3 250D's frozen bank.
Spectral checks use Kodak Vision3 250D's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
