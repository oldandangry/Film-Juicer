# Kodak Portra 160 Grain v2 reference

The [bank generator](../../../docs/grain-v2-bank-authoring.md) used the
Portra 160 CDF3 response and the [trial calibration](../calibration/portra-160.json)
with `--stock kodak_portra_160 --footprint 37.5`. It ran on
Ubuntu 24.04 with Swift 6.1.2 and pinned Fotufilm. The
[bank manifest](../../../Resources/grain/portra-160/manifest.json) records
the inputs and payload digests, and the
[bank notice](../../../Resources/grain/portra-160/NOTICE.md) describes the
print-grain evidence and assumptions.

| File | SHA-256 |
| --- | --- |
| `footprint-1.f32` | `973f5b2cd818696e7a4a0e17720c578cf7296bfd86d28fa9a1a9eed340345864` |
| `footprint-9.375.f32` | `cf4b8d813e16de2024b76d65b4ea4dfbd4a3033abdd1ef5ca3cc738ededf23ab` |
| `footprint-32.f32` | `d89bf449ebbfd7ec091bdeb8e6f1293831ce16ab5327335dacca0cab3be8cbdc` |
| `footprint-37.5.f32` | `2f82cbad48d858919ec2de35601d40d691bf38ff7ecb565b270d032c794e5c9f` |
| `reference.tsv` | `0e92e9d0c6827cce7523fc9db50c383ac9f4839fb064b47bfdc9c646fecdbace` |

The 3,360 signed density probes record the pitch, footprint, X, Y, seed,
record index, net density and density delta. The production aperture witness
uses the independent 9.375- and 37.5-texel tables for Full and proxy sampling
at fixed seeds and fractional time. [Native cases](../film_apertures_test.cpp)
