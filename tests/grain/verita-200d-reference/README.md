# Kodak Verita 200D Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock kodak_verita_200d --calibration tests/grain/calibration/verita-200d.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Kodak Verita 200D bank notice](../../../Resources/grain/verita-200d/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/verita-200d/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `ae958df4e8120c3beb2964c7f8c0695d55eca966c5ffeecd548a17b4cb88db10` |
| `footprint-32.f32` | `ddddd060d70ea742ab85fa14b66b3e834810e2acc5433d240820daa41457306c` |
| `footprint-37.5.f32` | `3cb6366129026eb2a37add9bf12d2215b9df21d0660b9bfe205d14996ed0c9ae` |
| `footprint-9.375.f32` | `5e788456d2258e3a059af8e165712650d45979dbb02fb3defac64228017b95cc` |
| `reference.tsv` | `805bc8353436c509472f2565d656f81f09e9831342efa62a3bcd2e09f032572e` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Kodak Verita 200D's frozen bank.
Spectral checks use Kodak Verita 200D's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
