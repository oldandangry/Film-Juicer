# Fujifilm Provia 100F Grain v2 bank

Film-Juicer generated the record and summed-area-table payloads from its
[spektrafilm](https://github.com/andreavolpato/spektrafilm)-derived Fujifilm
Provia 100F profile (`fujifilm_provia_100f.json`) by Andrea Volpato,
distributed under CC BY-SA 4.0. The bank uses Film-Juicer's evaluated CDF3
response at gamma 1 with DIR off, reflected into Fotufilm's increasing
internal curve with reversal polarity.

The [Fotufilm engine](https://fotufilm.com), copyright 2026 MUAStudio Inc.,
generated the coating at revision
[`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).
The Apache License 2.0 applies to the engine source.

The bank payloads are redistributed under the Creative Commons
Attribution-ShareAlike 4.0 International license.
[CC BY-SA 4.0 license text](https://creativecommons.org/licenses/by-sa/4.0/legalcode).

The version 1 manifest identifies the stock and its payload SHA-256 digests.
Film-Juicer uses the recovered Provia calibration, including the earlier
fitted 48 µm RMS strength and the +0.10 D working density offset. The
Fotufilm stock profile is by MUAStudio Inc. under CC BY-SA 4.0.
[Fotufilm Fujifilm Provia 100F settings](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/Sources/FotufilmCore/Stocks/provia100f.json) ·
[Fotufilm profile license](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt)

| Calibration setting | Value |
| --- | --- |
| RMS strength at the 48 µm reference aperture | 0.008 D |
| Stock grain size | 0.004 mm |
| C/M/Y layer weights | 0.750 / 1.000 / 1.200 |
| Film-Juicer working base-density offset | +0.10 D |
| Original Fotufilm C/M/Y base densities | 0.073489 / 0.073489 / 0.073489 D |
| Grain fog density | 0.03 D |
| Reference density convention | Net density |
| Crystal radius span | 6 |
| Sublayer shares | 0.25 / 0.25 / 0.25 / 0.25 |
| Coating density scale | 1 |

The bundle installs this notice as
`Contents/Legal/fotufilm/PROVIA-100F-NOTICE.md` with the engine license and the
spektrafilm attribution and license.
