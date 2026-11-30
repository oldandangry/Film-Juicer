# Portra 400 Grain v2 bank

Film-Juicer generated the record and summed-area-table payloads from its
[spektrafilm](https://github.com/andreavolpato/spektrafilm)-derived Kodak Portra
400 profile by Andrea Volpato, distributed under CC BY-SA 4.0. The bank uses
Film-Juicer's evaluated CDF3 response at gamma 1 with DIR off.

Film-Juicer generated the bank with the [Fotufilm engine](https://fotufilm.com),
copyright 2026 MUAStudio Inc., at
[`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).
The Apache License 2.0 applies to the engine source.

The frozen Portra 400 grain bank bundled with Film-Juicer (`records.f32` and `sums.f32`) is redistributed under the Creative Commons Attribution-ShareAlike 4.0 International license (CC BY-SA 4.0).
[CC BY-SA 4.0 license text](https://creativecommons.org/licenses/by-sa/4.0/legalcode).

The version 1 manifest identifies the stock and lists SHA-256 digests for
`records.f32` and `sums.f32`.

Film-Juicer uses the published Portra 400 calibration from MUAStudio Inc.'s
Fotufilm stock profile, licensed under CC BY-SA 4.0. Juicer uses its own
+0.10 D bank working offset.
[Fotufilm Portra 400 settings](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/Sources/FotufilmCore/Stocks/portra400.json) ·
[Fotufilm profile license](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt)

| Calibration setting | Value |
| --- | --- |
| RMS strength at the 48 µm reference aperture | 0.009 D |
| Stock grain size | 0.005 mm |
| C/M/Y layer weights | 0.700 / 1.000 / 1.350 |
| Film-Juicer working base-density offset | +0.10 D |
| Grain fog density | 0.03 D |
| Reference density convention | Net density |
| Crystal radius span | 6 |
| Sublayer shares | 0.25 / 0.25 / 0.25 / 0.25 |
| Coating density scale | 1 |

| Material | Source checkout | Installed bundle |
| --- | --- | --- |
| Manifest and bank payloads | `Resources/grain/portra-400/` | `Contents/Resources/grain/portra-400/` |
| This bank notice | `Resources/grain/portra-400/NOTICE.md` | `Contents/Legal/fotufilm/NOTICE.md` |
| Fotufilm engine license | `third_party/fotufilm/LICENSE.Fotufilm` | `Contents/Legal/fotufilm/LICENSE.Fotufilm` |
| spektrafilm asset license | `third_party/spektrafilm/SPEKTRAFILM_LICENSE.txt` | `Contents/Legal/spektrafilm/SPEKTRAFILM_LICENSE.txt` |
| spektrafilm attribution | `third_party/spektrafilm/README.md` | `Contents/Legal/spektrafilm/README.md` |
