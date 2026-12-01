# Kodak Vision3 500T Grain v2 reference

The maintained [bank generator](../../../docs/grain-v2-bank-authoring.md)
built these independent Swift tables and signed-density probes with
`--stock kodak_vision3_500t --calibration tests/grain/calibration/vision3-500t.json
--footprint 37.5`. The generator used the pinned Fotufilm revision from the
[Kodak Vision3 500T bank notice](../../../Resources/grain/vision3-500t/NOTICE.md) and Swift
6.1.2 on Ubuntu 24.04. Both generated payload hashes match the frozen
[shipping bank manifest](../../../Resources/grain/vision3-500t/manifest.json).
The independent 37.5-texel table covers the calibrated proxy boundary.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `85467c72197a49e1bece1e1370a0e0ea741885b0f703a7bc9c0a0f99f72a3538` |
| `footprint-32.f32` | `027bc48fe4201659fdd076b64420d47ffed3dd19b858be49312b85077d094b60` |
| `footprint-37.5.f32` | `a744c154380990c89a746a8c517438a65df02331db6f4d981d7b703e6a966426` |
| `footprint-9.375.f32` | `fbb2339e17a9eafaa456ed9e83411a549ec85988364ca1818d5a112c477b784b` |
| `reference.tsv` | `b1673491b31145cd247746709cfb28578c9900e8b296b9bee3518168ca859b6d` |

Probe columns are pitch, footprint, X, Y, seed, record index, net density and
signed density delta. The scalar sampler checks all 3,360 independent rows.
The production aperture witness uses the Swift 9.375 and 37.5 texel tables to
check Full and proxy sampling with fixed seeds and fractional time.
[Aperture and sampler cases](../film_apertures_test.cpp)

Density certificates recompute placement extrema, paired light deficits,
scaled density deltas and wide periodic enclosures from Kodak Vision3 500T's frozen bank.
Spectral checks use Kodak Vision3 500T's film development curves and dye densities.
[Density bounds](../../../rust/film-juicer-core/src/film/density/grain_v2.rs) ·
[Shared enclosure mathematics](../portra-grain-v2-certificate.md)
