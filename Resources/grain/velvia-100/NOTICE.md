# Fujifilm Velvia 100 Grain v2 bank

Film-Juicer generated the records and summed-area tables from its
[Spektrafilm](https://github.com/andreavolpato/spektrafilm)-derived Fujichrome
Velvia 100 Professional (RVP 100) profile, `fujifilm_velvia_100.json`, by
Andrea Volpato. The bank uses Velvia 100's evaluated CDF3 response at
gamma 1 before DIR. The adapter reflects each record into the increasing
curve required by Fotufilm.

The [Fotufilm engine](https://fotufilm.com), copyright 2026 MUAStudio Inc.,
generated the coating at revision
[`87a3f46af093a9e6bf76acf21aca83d3b9e2c600`](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).
Apache License 2.0 applies to the engine source. The bank payloads, the
Spektrafilm profile and the Fotufilm donor profile are distributed under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/legalcode).
[Fotufilm Provia 100F source parameters](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/Sources/FotufilmCore/Stocks/provia100f.json) ·
[Fotufilm profile license](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt)

Fujifilm AF3-202E specifies 0.008 D RMS at gross diffuse visual D 1.0 through
a 48 µm aperture. Film-Juicer fitted the strength input to 0.0138 D against
this target, using Velvia 100's dye spectra and spectral base. The bank
measured 0.00787 D centered RMS across three placements. The 0.10 D working
offset sets the bank coordinate. Provia 100F supplies the starting 0.004 mm
size, 0.75 / 1 / 1.2 C/M/Y weights, 0.03 D fog, radius span 6, four equal
sublayers and coating scale 1. These are coating model assumptions.
[Fujifilm AF3-202E, pp. 7–8](https://asset.fujifilm.com/master/emea/files/2020-10/2f3c7f90a0b0c6e605e84f98b7d489c2/films_velvia-100_datasheet_01.pdf#page=7)

The manifest identifies the stock, authoring inputs and payload digests.
The bundle includes this notice at
`Contents/Legal/fotufilm/VELVIA-100-NOTICE.md`.
