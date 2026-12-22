+++
title = "Performance and project status"
lede = "What render time depends on, where the project stands, and whose work it is built on."
+++

## Performance

Spectral calculations, spatial DIR, grain, diffusion, halation and scanner finishing all contribute to render time. Resolution and the spatial extent of an effect matter too, so no single frame rate holds for every combination.

The v1.1 series reduces grain memory use and accelerates the scanner and halation CUDA paths. The gains still depend on the selected route, the resolution and the spatial effects you enable.

For interactive work, establish the stock, route, exposure and print balance first, then add the spatial effects you need. Judge grain and other small-scale detail at the intended output resolution: a reduced preview cannot show exactly how those features will resolve in the final image.

The GPU will suffer according to your ambitions.

## Project status

Film-Juicer is under active development. Changes to the photographic model and its implementation can change existing renders, so check each new version against your grade. The [release notes](../releases/index.html) say which releases change rendering.

The aim is to bring the photographic model into Resolve with native CUDA rendering and controls suited to grading. Film-Juicer does not reproduce every option of the Python reference application, and its grain and artifact controls have their own implementation. The shared model is the foundation; do not assume the two produce identical results under every setting.

More features from spektrafilm may be added as the plug-in develops. Metal support is planned, but there is no timeline yet.

To build the plug-in yourself, the [building guide]({{repository_files}}docs/building.md) covers the toolchain and CMake presets, and the [test guide]({{repository_files}}tests/README.md) the test suite.

## Credits and licence

**Andrea Volpato** created [spektrafilm](https://github.com/andreavolpato/spektrafilm), whose photographic model, profiles and reference implementation make Film-Juicer possible. If the plug-in is useful to you, please visit and support the original project: a considerable amount of the work you benefit from happened there. The reconstruction methods also draw on the work of **Johannes Hanika (Hanatos)** and **Ian Mallett and Cem Yuksel**. The Athanor 2027 table by [Paulo Cunha Martins - Alchemy Color](https://github.com/alchemy-color/athanor) is distributed unchanged under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Film-Juicer software is licensed under **GPL-3.0-only**; see the [licence]({{repository_files}}LICENSE). Spektrafilm software is licensed under GPLv3. Spektrafilm profiles, LUTs and their direct derivatives are separately licensed under **CC BY-SA 4.0**, with their upstream attribution and modification notices retained; see the [spektrafilm asset licence](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt).

Other third-party components keep their own licences and copyright notices. Product and company names identify the materials and models referenced; Film-Juicer is not affiliated with or endorsed by their manufacturers or rights holders.

If Film-Juicer is useful to you and you would like to support its development: [Buy me a coffee](https://buymeacoffee.com/oldandangry).

## Further reading

- [spektrafilm](https://github.com/andreavolpato/spektrafilm): the reference implementation and photographic model.
- [Mallett and Yuksel, Spectral Primary Decomposition for Rendering with sRGB Reflectance](https://diglib.eg.org/items/bbffa865-e99c-4c1f-bd33-70102dc8af78).
- Giorgianni and Madden, *Digital Color Management*, 2nd edition.
- Hunt, *The Reproduction of Colour*, 6th edition.
