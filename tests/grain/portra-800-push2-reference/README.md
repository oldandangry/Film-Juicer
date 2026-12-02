# Kodak Portra 800 Push +2 Grain v2 reference

The [bank generator](../../../docs/grain-v2-bank-authoring.md) used the Push +2
CDF3 response and the [0.011 D trial calibration](../calibration/portra-800-push2.json)
with `--stock kodak_portra_800_push2 --footprint 2 --footprint 37.5`.
It ran on Ubuntu 24.04 with Swift 6.1.2 and pinned Fotufilm. The
[manifest](../../../Resources/grain/portra-800-push2/manifest.json) records the inputs and
payload digests. The [bank notice](../../../Resources/grain/portra-800-push2/NOTICE.md)
describes the calibration basis.

| File | SHA-256 |
| --- | --- |
| footprint-1.f32 | 1d5b3a362dafaf94e16b455cc24bea467ad5e524ffd0b4c49165247e734bc0b1 |
| footprint-2.f32 | 28744a32cb0c2f6d5b9b20457a0393f3e599d998583a22f647f1eff7a2e74828 |
| footprint-9.375.f32 | a2a62aa7c65d8f3b5ed9011f1e49c4a8c5d3be39e9d8f89e032a6bed6866c901 |
| footprint-32.f32 | 21707932258ad7c8f527a2ce11ae5cf7f44ac5b06b5270d5ae06ced180f135cf |
| footprint-37.5.f32 | 53fd77633c97c429f3c325ef52e084a7ff26fff0f89429c11f748ed3acadb866 |
| reference.tsv | 4afeea2786f205d4e290b218cf111f2cbbed68d201f6732cf4e17eefafca7afa |

The 3,360 signed probes record the pitch, footprint, X, Y, seed, record
index, net density and density delta. The production aperture witness uses
the independent 9.375- and 37.5-texel tables for Full and proxy sampling.
[Native cases](../film_apertures_test.cpp)
