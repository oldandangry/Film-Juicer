# Fujifilm X-Tra 400 Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock fujifilm_xtra_400 --calibration tests/grain/calibration/xtra-400.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Fujifilm X-Tra 400 bank notice](../../../Resources/grain/xtra-400/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/xtra-400/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `b3cc11786e9d6f91976a2bc79a533a05014f0aa94214546ba1cdd295be4525fc` |
| `footprint-32.f32` | `59b4e98906683c562b6a5fa4bf15112595209964ce7d0385e79e3d7f719d45de` |
| `footprint-37.5.f32` | `387f2a9db107bc85962b30c047539206133c179e02dd08911edd426414a5f18b` |
| `footprint-9.375.f32` | `b945a5d30ae19b8f05b8eb3377361bcc5b270d316586e588702563d629fd1760` |
| `reference.tsv` | `615a5ac1ed0dee59393a331c5f8043d7cd44ceb2ba1d33dadf7be98e66908603` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Fujifilm X-Tra 400's frozen bank.
Spectral checks use Fujifilm X-Tra 400's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
