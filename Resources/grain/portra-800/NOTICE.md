# Kodak Portra 800 Grain v2 bank

Film-Juicer evaluated the CDF3 development response of its
[spektrafilm](https://github.com/andreavolpato/spektrafilm)-derived profile
(`kodak_portra_800.json`) at gamma 1 with DIR off. The source profile
is by Andrea Volpato and is distributed under CC BY-SA 4.0.

The [Fotufilm engine](https://fotufilm.com), copyright 2026 MUAStudio Inc.,
generated the coating at revision
[`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).
Apache License 2.0 applies to the engine source. The generated bank data is
distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode).

Kodak reports Print Grain Index values of 48, 70 and 99 for 4×6, 8×10 and
16×20 inch prints from a 24 × 36 mm Portra 800 negative. Print Grain Index
describes perceived grain in diffuse-light prints. Film-Juicer uses a
0.011 D trial RMS target estimated from the Portra and Ultramax family
comparison. The size, dye weights, fog and population settings carry
over from those grain models. [Kodak E-4040](https://kodakprofessional.com/sites/default/files/2025-07/e4040.pdf#page=3) ·
[Fotufilm profile attribution](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt)

| Calibration setting | Value |
| --- | --- |
| Trial RMS target at the circular 48 µm aperture | 0.011 D |
| C/M/Y layer weights | 0.7 / 1 / 1.35 |
| Authored grain size | 0.005 mm |
| Film-Juicer working density offset | +0.10 D |
| Grain fog density | 0.03 D |
| Reference density convention | Net density |
| Crystal radius span | 6 |
| Sublayer shares | 0.25 / 0.25 / 0.25 / 0.25 |
| Coating density scale | 1 |

The version 1 manifest records the source profile, evaluated response,
calibration, seeds and payload digests. The bundle includes this notice
as `Contents/Legal/fotufilm/PORTRA-800-NOTICE.md` alongside the engine and
spektrafilm licenses.
