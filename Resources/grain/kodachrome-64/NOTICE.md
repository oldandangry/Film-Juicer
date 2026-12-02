# Kodak Kodachrome 64 Grain v2 bank

Film-Juicer generated the records and summed-area tables from its
[Spektrafilm](https://github.com/andreavolpato/spektrafilm)-derived Kodak
Kodachrome 64 profile (`kodak_kodachrome_64.json`) by Andrea Volpato, under
CC BY-SA 4.0. The bank uses the Film-Juicer CDF3 response at gamma 1 before
DIR. The authoring adapter reflects each positive record into Fotufilm's
increasing internal curve.

The [Fotufilm engine](https://fotufilm.com), copyright 2026 MUAStudio Inc.,
generated the coating at revision
[`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).
The Apache License 2.0 applies to the engine source. The original Fotufilm
Kodachrome 64 profile and the bank payloads are distributed under the
[Creative Commons Attribution-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-sa/4.0/legalcode).
[Fotufilm Kodachrome 64 profile](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/Sources/FotufilmCore/Stocks/kodachrome64.json) ·
[Fotufilm profile license](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt)

Kodak E-88 and E-55 specify 0.010 D RMS at gross diffuse visual density 1.0
with a 48 µm aperture. Film-Juicer fitted the model strength to 0.0174 D.
The bank measured 0.01001 D centered RMS across three placements at the
gross visual read point calculated from the Film-Juicer dye spectra and
spectral base. The 0.10 D bank offset sets the model coordinate. The
0.004 mm cloud size, 0.75 / 1 / 1.2 C/M/Y weights, 0.03 D fog,
radius span 6, four equal sublayers and coating scale 1 retain the
Fotufilm model settings.
[Kodak E-88, p. 4](https://ifsa.co.cr/htm/pdf/kodak/e88-2009_06.pdf#page=4) ·
[Kodak E-55, p. 4](https://125px.com/docs/film/kodak/e55-2009_06.pdf#page=4)

The manifest identifies the stock, authoring inputs and payload digests.
The bundle includes this notice at
`Contents/Legal/fotufilm/KODACHROME-64-NOTICE.md`.
