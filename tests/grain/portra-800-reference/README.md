# Kodak Portra 800 Grain v2 reference

The [bank generator](../../../docs/grain-v2-bank-authoring.md) used the normal
Portra 800 CDF3 response and the [0.011 D trial calibration](../calibration/portra-800.json)
with `--stock kodak_portra_800 --footprint 2 --footprint 37.5`. It ran on
Ubuntu 24.04 with Swift 6.1.2 and pinned Fotufilm. The
[bank manifest](../../../Resources/grain/portra-800/manifest.json) records the inputs
and payload digests. The [bank notice](../../../Resources/grain/portra-800/NOTICE.md)
describes the print-grain evidence and assumptions.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `c8ac8a5af4eabd3f1d8dad1e015d72718cb6be39208bbdedcea891550b3c6e5f` |
| `footprint-2.f32` | `30b14322d5f4c10516ddd3e5e4255846599e25532db168e699f3c2591a595837` |
| `footprint-9.375.f32` | `f9e3d909d813c1cba3874f03ea471e555305de90752894fc88dc1a80f5983e47` |
| `footprint-32.f32` | `537d6e1c651ade698b0466c31698afc6aea989bee47914c781bf8e3b9a835007` |
| `footprint-37.5.f32` | `da103d3dcc4bb3076889ead049b16ae74ea57d80715da552a67e9fd536ac8050` |
| `reference.tsv` | `56ee7481424e710f18bf1ccd2478caa5c72c23d6d2e0f54959c85b5abad18852` |

The 3,360 signed density probes record the pitch, footprint, X, Y, seed,
record index, net density and density delta. The production aperture witness
uses the independent 9.375- and 37.5-texel tables for Full and proxy sampling
at fixed seeds and fractional time. [Native cases](../film_apertures_test.cpp)
