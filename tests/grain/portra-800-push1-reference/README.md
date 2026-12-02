# Kodak Portra 800 Push +1 Grain v2 reference

The [bank generator](../../../docs/grain-v2-bank-authoring.md) used the Push +1
CDF3 response and the [0.011 D trial calibration](../calibration/portra-800-push1.json)
with `--stock kodak_portra_800_push1 --footprint 2 --footprint 37.5`.
It ran on Ubuntu 24.04 with Swift 6.1.2 and pinned Fotufilm. The
[manifest](../../../Resources/grain/portra-800-push1/manifest.json) records the inputs and
payload digests. The [bank notice](../../../Resources/grain/portra-800-push1/NOTICE.md)
describes the calibration basis.

| File | SHA-256 |
| --- | --- |
| footprint-1.f32 | 46144723874b8b526a0a262957c478e97952be0cf167c16afc3aabd06e2721e8 |
| footprint-2.f32 | e6e045e51f897bebad63d8c63def18b8b79423b8e3b35d68616619af189ba6b4 |
| footprint-9.375.f32 | e0988a1683e9978978ce77d6b4904a1f2bc15f706e2f29d4f3a7c9e8a3e99a6e |
| footprint-32.f32 | 3d6551ca85e805e06464e98aab6479fbe1c09703d7ef8f69c9b6359123334f27 |
| footprint-37.5.f32 | a6929a845c15e485db94747784e5923d6b91cd97d2e6969dd4fb6d410662794c |
| reference.tsv | f05e66e69836e660e9792e622b874174d789668e67ae1c3bfb5bcf3938a08ab5 |

The 3,360 signed probes record the pitch, footprint, X, Y, seed, record
index, net density and density delta. The production aperture witness uses
the independent 9.375- and 37.5-texel tables for Full and proxy sampling.
[Native cases](../film_apertures_test.cpp)
