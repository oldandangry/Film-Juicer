# Kodak Ektar 100 Grain v2 bank

Film-Juicer generated the record and summed-area-table payloads from its
[spektrafilm](https://github.com/andreavolpato/spektrafilm)-derived Kodak Ektar
100 profile by Andrea Volpato, distributed under CC BY-SA 4.0. The bank uses
Film-Juicer's evaluated CDF3 response at gamma 1 with DIR off.

The [Fotufilm engine](https://fotufilm.com), copyright 2026 MUAStudio Inc.,
generated the coating at revision
[`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).
The Apache License 2.0 applies to the engine source.

The Ektar bank payloads are redistributed under the Creative Commons
Attribution-ShareAlike 4.0 International license.
[CC BY-SA 4.0 license text](https://creativecommons.org/licenses/by-sa/4.0/legalcode).

The version 1 manifest identifies the stock and its payload SHA-256 digests.
The bank uses the authored [Fotufilm Ektar settings](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/Sources/FotufilmCore/Stocks/ektar100.json),
including 0.006 strength at the 48 µm reference aperture and C/M/Y weights of
0.700 / 1.000 / 1.350. The
[Fotufilm profile license](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt)
attributes the original profile to MUAStudio Inc. under CC BY-SA 4.0. The [Ektar calibration](../../../tests/grain/calibration/ektar-100.json)
specifies Film-Juicer's +0.10 D working offset, the 0.03 D fog and net-density
reference. The bundle installs this notice as
`Contents/Legal/fotufilm/EKTAR-100-NOTICE.md` with the engine license and the
spektrafilm attribution and license.
