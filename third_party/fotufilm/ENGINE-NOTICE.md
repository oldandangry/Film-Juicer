# Fotufilm Film reference

[Fotufilm](https://fotufilm.com)

Copyright 2026 MUAStudio Inc.

The [Apache License, Version 2.0](LICENSE.Fotufilm) governs the upstream
engine source used for the sampler and reference capture. The source pin is
[87a3f46af093a9e6bf76acf21aca83d3b9e2c600](https://github.com/DhaliwalX/fotufilm-engine/tree/87a3f46af093a9e6bf76acf21aca83d3b9e2c600).

The Film reference tests adapt FilmTiles.h and the placement hash from Random.h
to CUDA. The capture probe extracts the scope of the
loop in FilmGrainTiles.swift needed to sample signed full-frame coordinates.
It reuses the upstream table builder, placement, footprint and blend helpers.

The analytic rectangle and constant-light cases are Film-Juicer test stimuli.
Film-Juicer packages the frozen Portra 400, Gold 200, Ektar 100, C200 and
Pro 400H banks. Each
bank notice records profile and generator attribution and identifies the
accompanying licenses.

The Gold 200, Ektar 100, C200 and Pro 400H banks and the Provia 100F research bank derive from
Film-Juicer profiles with Andrea Volpato / spektrafilm CC BY-SA 4.0 lineage.
The bank calibration provenance identifies stock-specific settings and cites the
MUAStudio/Fotufilm
[CC BY-SA 4.0 film-profile notice](https://github.com/DhaliwalX/fotufilm-engine/blob/87a3f46af093a9e6bf76acf21aca83d3b9e2c600/licenses/FILM-PROFILES.txt).
