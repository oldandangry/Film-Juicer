+++
title = "Performance and project status"
lede = "What render time depends on, where the project stands, and whose work it is built on."
+++

## Performance

Render time depends on the resolution and on the effects you use. Grain, DIR, diffusion, halation and scanner finishing all add to it.

For smoother playback while grading, set the film, exposure and print balance first, then add those effects. Judge grain and fine detail at the final output resolution, because a reduced preview cannot show them accurately.

## Project status

Film-Juicer is under active development. Changes to the photographic model and its implementation can change existing renders, so check each new version against your grade. The [release notes](../releases/index.html) say which releases change rendering.

Film-Juicer brings spektrafilm's photographic model to Resolve, with controls suited to grading. It has its own grain, dust and scratches, and leaves out some of spektrafilm's options, so the two will not always match.

More features from spektrafilm may be added as the plug-in develops. Metal support is planned, but there is no timeline yet.

To build the plug-in yourself, the [building guide]({{repository_files}}docs/building.md) covers the toolchain and CMake presets, and the [test guide]({{repository_files}}tests/README.md) the test suite.

## Credits and licence

**Andrea Volpato** created [spektrafilm](https://github.com/andreavolpato/spektrafilm), whose photographic model, profiles and reference implementation make Film-Juicer possible. If you find the plug-in useful, please support the original project too. The reconstruction methods also draw on the work of **Johannes Hanika (Hanatos)** and **Ian Mallett and Cem Yuksel**. The Athanor 2027 table by [Paulo Cunha Martins - Alchemy Color](https://github.com/alchemy-color/athanor) is distributed unchanged under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The Grain v2 data was generated with the [Fotufilm](https://fotufilm.com) engine by MUAStudio Inc. and is distributed under CC BY-SA 4.0.

Film-Juicer software is licensed under **GPL-3.0-only**; see the [licence]({{repository_files}}LICENSE). Spektrafilm software is licensed under GPLv3. Spektrafilm profiles, LUTs and their direct derivatives are separately licensed under **CC BY-SA 4.0**, with their upstream attribution and modification notices retained; see the [spektrafilm asset licence](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt).

Other third-party components keep their own licences and copyright notices. Product and company names identify the materials and models referenced; Film-Juicer is not affiliated with or endorsed by their manufacturers or rights holders.

## Name and artwork

The GPL covers the software. It does not cover the Film-Juicer name, the banners and icon, or the photographs on this site.

You may share unmodified copies as they are. If you distribute a modified version, give it its own name and artwork, say that it is modified, and do not present it as official. You can still say that it is based on Film-Juicer. The [name and artwork terms]({{repository_files}}NAME-AND-ARTWORK.md) give the details.

## Support

If Film-Juicer is useful to you and you would like to support its development: [Buy me a coffee](https://buymeacoffee.com/oldandangry).

## Further reading

- [spektrafilm](https://github.com/andreavolpato/spektrafilm): the reference implementation and photographic model.
- [Mallett and Yuksel, Spectral Primary Decomposition for Rendering with sRGB Reflectance](https://diglib.eg.org/items/bbffa865-e99c-4c1f-bd33-70102dc8af78).
- Giorgianni and Madden, *Digital Color Management*, 2nd edition.
- Hunt, *The Reproduction of Colour*, 6th edition.
