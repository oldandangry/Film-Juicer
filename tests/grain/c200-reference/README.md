# Fujifilm C200 Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock fujifilm_c200 --calibration tests/grain/calibration/c200.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[C200 bank notice](../../../Resources/grain/c200/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/c200/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `34ccf1a482c6d8d60c6d62f2494c5624a603b3668a4ab982dadccc0d3497e79b` |
| `footprint-32.f32` | `22652ecd5180360b63c1968c85dc89bdda9ef53c5e5bce92127823319bc46fe9` |
| `footprint-37.5.f32` | `4c3538db76b3f6de231711c0141c2c25aa0858ef4b869aee655bb30d9731fbe8` |
| `footprint-9.375.f32` | `6e054fca1f7f85fc198ba5337cea7e9b8030694244249f44abf626a509b92666` |
| `reference.tsv` | `351dae136164a341fe9c1e71f87ddbba25ce9051efb992f794a1f77e4a3a414e` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Fujifilm C200's frozen bank.
Spectral checks use Fujifilm C200's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
