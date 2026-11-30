# Portra normalization fixtures

The [bank generator](../../../docs/grain-v2-bank-authoring.md) captured these
tables and probes with Swift 6.1.2 and Fotufilm revision
`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`, using the frozen Portra 400 bank
at the published 0.009 D strength. Use `--stock kodak_portra_400` and
`--calibration tests/grain/calibration/portra-400.json` with extra footprints
12.5, 18.75 and 37.5. The 0.25-texel table comes from the same Swift capture
tool run in frozen-bank mode (`FROZEN_FILM_BANK`) on those exact bank bytes.
[Calibration](../calibration/portra-400.json) ·
[Shipping manifest](../../../Resources/grain/portra-400/manifest.json)

Each 102-word little-endian Float32 table contains three records. Each
record holds 17 footprint mean densities, 16 adjacent correlations and
one neutral padding word. The 3,360 probes cover the calibrated placement
and wide-cell coordinates with independent seeds.
[Aperture and sampler cases](../film_apertures_test.cpp) ·
[Density certificate](../portra-grain-v2-certificate.md)

| File | SHA-256 |
| --- | --- |
| `footprint-0.25.f32` | `83778d728bb9a80de6ab4d12d66b2bc563d9b5e4a8d071b322791d84929a4c89` |
| `footprint-1.f32` | `c57c2177ca9f0b2b39a1c4d534adf084e658496fd96fb28ab6aa02bcc8de758d` |
| `footprint-9.375.f32` | `366f79449247d2cab7c7ded060324cf93d2da05518d7bcfb340370089f59eaf2` |
| `footprint-12.5.f32` | `44bb3958a8cf4c6337ee5da637931708f19a6e432082ec4751bfebb3639d6e35` |
| `footprint-18.75.f32` | `b0df58965e7d48eb1815bd3ef47f9cd72c976c69d2d4e9970582542b02fa80b6` |
| `footprint-32.f32` | `036a05034607ecd878bae8f1f9ed3cc48e742ab59f8d754b16440f31b0b1d211` |
| `footprint-37.5.f32` | `efd615c2b827d4fb8b0cf97b4d21350e6f1706a987644f691cda83fca313ac64` |
| `reference.tsv` | `77ea173e792dec957b29b8f7ca184ef47cf0fec5cf25b67cf85ce0faefad9b65` |
