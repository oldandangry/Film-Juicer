# Fujifilm Pro 400H Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock fujifilm_pro_400h --calibration tests/grain/calibration/pro-400h.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Pro 400H bank notice](../../../Resources/grain/pro-400h/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/pro-400h/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `70fda37060d2321b891c1c266cfc638063630f4563c0440a56ecb4828c6924c4` |
| `footprint-32.f32` | `d71751d186b26635f121e4566b29457bbf08b80ccbe5a5f28e4a05538eb39449` |
| `footprint-37.5.f32` | `2c31626c3d3dd70c6b9dfce5942ed847487d9de351d3e864ac9bb7e36a187497` |
| `footprint-9.375.f32` | `d3b5222791797d9719c5661e772286c469168db52218505de808438bc7581e5d` |
| `reference.tsv` | `cd843c9b4af0650bd55e0ff659bb17083bd05fd110abe944b8517beb05aa2842` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Fujifilm Pro 400H's frozen bank.
Spectral checks use Fujifilm Pro 400H's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
