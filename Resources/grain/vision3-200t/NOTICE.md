# Kodak Vision3 200T Grain v2 bank

Film-Juicer evaluated the CDF3 development response of its
[spektrafilm](https://github.com/andreavolpato/spektrafilm)-derived profile
(`kodak_vision3_200t.json`) at gamma 1 with DIR off. The source profile
is by Andrea Volpato and is distributed under CC BY-SA 4.0.

The [Fotufilm engine](https://fotufilm.com), copyright 2026 MUAStudio Inc.,
generated the coating at revision
[`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).
Apache License 2.0 applies to the engine source. The generated bank data is
distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode).

Film-Juicer research FJ-GRAIN-CAL-01 digitized Kodak's paired characteristic
and diffuse RMS granularity graph from H-1-5213t. The circular 48 µm
reference values are 0.005204 / 0.006379 / 0.015382 D in optical R/G/B, each measured at
its own Dmin + 1. The trial calibration approximates those optical readings
with C/M/Y dye-record amplitudes. The March 2026 edition omits most of the blue granularity trace.
[Kodak technical information, 5213, May 2010, page 4](https://juneleung.github.io/filmdoc/Kodak/CrNeg/5213-Vision3-200T.pdf)

Film-Juicer used the existing Vision3 coating settings as priors. The Fotufilm
source profiles for the Vision3 family are by MUAStudio Inc. under CC BY-SA 4.0.
[Fotufilm profile attribution](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt)

| Calibration setting | Value |
| --- | --- |
| Trial RMS strength at the 48 µm reference aperture | 0.0064 D |
| C/M/Y layer weights | 0.8 / 1 / 2.4 |
| Authored grain size | 0.004 mm |
| Film-Juicer working density offset | +0.10 D |
| Grain fog density | 0.03 D |
| Reference density convention | Net density |
| Crystal radius span | 6 |
| Sublayer shares | 0.25 / 0.25 / 0.25 / 0.25 |
| Coating density scale | 1 |

The version 1 manifest records the source profile, evaluated response,
calibration, seeds and payload digests. The bundle installs this notice as
`Contents/Legal/fotufilm/VISION3-200T-NOTICE.md` with the engine and
spektrafilm licenses.
