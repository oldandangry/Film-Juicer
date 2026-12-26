<p align="center">
  <picture>
    <source media="(max-width: 960px) and (prefers-color-scheme: dark)" srcset="Resources/readme/banner-compact-dark.svg">
    <source media="(max-width: 960px)" srcset="Resources/readme/banner-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="Resources/readme/banner-dark.svg">
    <img width="100%" src="Resources/readme/banner-light.svg" alt="Film-Juicer, OpenFX for DaVinci Resolve. Exposed, developed, printed, scanned.">
  </picture>
</p>

<p align="center">
  <strong>Free, open-source film-emulation plug-in for DaVinci&nbsp;Resolve</strong><br>
  Windows and Linux · NVIDIA&nbsp;GPU&nbsp;required
</p>

<p align="center">
  <a href="#install"><strong>Install</strong></a> · <a href="#getting-started">Get started</a> · <a href="#the-process">Process</a>&nbsp;·&nbsp;<a href="#stocks">Stocks</a>
</p>

> [!NOTE]
> Film-Juicer is built on **[spektrafilm](https://github.com/andreavolpato/spektrafilm)** by [Andrea Volpato](https://github.com/andreavolpato). Its photographic model, profile data and reference implementation are the foundation of this plug-in. Please consider supporting that project.

Film-Juicer models how a film stock responds to light, how it develops, and how it is printed and scanned. It is under active development. Changes to the photographic model can change existing renders, so check a new version against your grade.

## Install

<!-- install: written by scripts/build-site.py --readme-assets -->
[Film-Juicer 1.1.1](https://github.com/oldandangry/Film-Juicer/releases/tag/v1.1.1) needs an NVIDIA Turing GPU or newer, a driver supporting CUDA 13.2 and Resolve set to CUDA processing. There is no CPU, OpenCL or Metal path. Both packages include the CUDA runtime. You don't need the CUDA Toolkit, Python or spektrafilm.

### Windows 10/11 x64

Close Resolve and run [**Juicer-Setup-1.1.1.exe**](https://github.com/oldandangry/Film-Juicer/releases/download/v1.1.1/Juicer-Setup-1.1.1.exe). Reopen Resolve and look for **Juicer** under **OpenFX → Negative-juice**.

### Linux x86-64

Download [**juicer-Linux-v1.1.1-x86-64.tar.gz**](https://github.com/oldandangry/Film-Juicer/releases/download/v1.1.1/juicer-Linux-v1.1.1-x86-64.tar.gz). The bundle needs glibc 2.38 or newer and the NVIDIA driver's `libcuda.so.1`. Resolve on Linux has been reported working on Arch/CachyOS. Other distributions are not yet broadly validated.

Close Resolve. When updating, first move the old `juicer.ofx.bundle` out of the OFX search directories. Copying over it leaves files the new release no longer ships.

Copy the whole bundle, including `Contents/Resources` and `Contents/Legal`.

```sh
tar -xzf juicer-Linux-v1.1.1-x86-64.tar.gz
sudo mkdir -p /usr/OFX/Plugins/
sudo cp -a juicer.ofx.bundle /usr/OFX/Plugins/
```
<!-- /install -->

## Getting started

1. Feed a scene-linear signal and set **Input color space** to its primaries.
2. Choose a **Film stock** and a **Print paper**. The defaults are Portra 400 and Portra Endura.
3. Set exposure with **Exposure Compensation Ev**. **Camera auto exposure** is on by default; turn it off to set exposure by hand, without the meter responding to changes in the image.
4. Balance the print with **Print exposure** and the enlarger offsets.
5. Set **Output color space** and **Apply output CCTF** for the next node. The default output is encoded sRGB.

Get the exposure, print balance and colour management right before you add grain, diffusion and halation.

## The process

<p>
  <picture>
    <source media="(max-width: 960px) and (prefers-color-scheme: dark)" srcset="Resources/readme/process-compact-dark.svg">
    <source media="(max-width: 960px)" srcset="Resources/readme/process-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="Resources/readme/process-dark.svg">
    <img width="100%" src="Resources/readme/process-light.svg" alt="Film-Juicer pipeline. 01 Capture: spectral exposure, diffusion, halation. 02 Develop: dye density, DIR couplers, grain. 03 Print: enlarger, print exposure, print material. 04 Scan: XYZ, output RGB, finishing.">
  </picture>
</p>

Light is sampled at 81 wavelengths from 380 to 780 nm. The model uses the stock's spectral sensitivity to calculate exposure, develops that exposure into dye density, and calculates how light passes through the resulting material.

Negatives are printed before they are scanned. The enlarger exposes a paper or print film, which adds its own sensitivity, development and dyes. Change the film, the filtration or the print material and the print changes too, so expect to rebalance.

## Stocks

<!-- comparison: written by scripts/build-site.py --readme-assets -->
<p align="center">
  <img width="49%" src="site/renders/hero/comparison-before.jpg" alt="Before, the window and sewing machine with Resolve’s display transform">
  <img width="49%" src="site/renders/hero/comparison-after.jpg" alt="After, the same frame through Film-Juicer">
</p>

**Before** (left) uses Resolve’s Color Space Transform. **After** (right) uses Film-Juicer 2.0.0 with Kodak Portra 800, pulled one stop and printed onto Kodak Vision 2383.
<!-- /comparison -->

<!-- stock-table: written by scripts/build-site.py --readme-assets -->
| Material | Profiles |
| --- | --- |
| Negative&nbsp;·&nbsp;16 | Fujifilm C200, Pro 400H, X-Tra 400 · Kodak Ektar 100, Gold 200, Portra 160, Portra 400, Portra 800, Portra 800 (Push 1), Portra 800 (Push 2), Ultramax 400, Verita 200D, Vision3 50D, Vision3 200T, Vision3 250D, Vision3 500T |
| Reversal&nbsp;·&nbsp;4 | Fujifilm Provia 100F, Velvia 100 · Kodak Ektachrome 100, Kodachrome 64 |
| Print&nbsp;·&nbsp;8 | Fujifilm Crystal Archive Type II · Kodak Ektacolor Edge, Professional Endura Premier, Professional Portra Endura, Professional Supra Endura, Professional Ultra Endura, Vision 2383, Vision Premier 2393 |
<!-- /stock-table -->

Each figure plots one stock's profile as stored, on the axes every stock shares: a capture film, then a print paper.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Resources/readme/kodak_portra_800-dark.svg">
    <img width="100%" src="Resources/readme/kodak_portra_800-light.svg" alt="Kodak Portra 800 profile: spectral sensitivity, characteristic curves and spectral dye density with the minimum and midscale densities, plotted from Resources/profiles/kodak_portra_800.json.">
  </picture>
</p>

Full size: [Kodak Portra 800](Resources/readme/kodak_portra_800-light.svg?raw=true)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Resources/readme/kodak_ektacolor_edge-dark.svg">
    <img width="100%" src="Resources/readme/kodak_ektacolor_edge-light.svg" alt="Kodak Ektacolor Edge profile: spectral sensitivity, characteristic curves and spectral dye density with the minimum and midscale densities, plotted from Resources/profiles/kodak_ektacolor_edge.json.">
  </picture>
</p>

Full size: [Kodak Ektacolor Edge](Resources/readme/kodak_ektacolor_edge-light.svg?raw=true)

## Build from source

From a configured developer environment on Windows:

```powershell
cmake --preset windows-clang-release
cmake --build --preset windows-clang-release
cmake --install out/build/windows-clang-release
```

On Linux or WSL, use the `linux-release` preset the same way. CMake stages the complete OFX bundle under `out/stage/<preset>`. The [building guide](docs/building.md) covers the toolchain and presets, [tests/README.md](tests/README.md) the test suite, and the [contributor checks](CONTRIBUTING.md#required-checks) what a change must pass.

## Credits and licence

**Andrea Volpato** created [spektrafilm](https://github.com/andreavolpato/spektrafilm), whose photographic model, profiles and reference implementation make Film-Juicer possible. The reconstruction methods also draw on the work of **Johannes Hanika (Hanatos)** and **Ian Mallett and Cem Yuksel**. The Athanor 2027 table by [Paulo Cunha Martins - Alchemy Color](https://github.com/alchemy-color/athanor) is distributed unchanged under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The profile figures above are Film-Juicer visualisations of spektrafilm data.

Film-Juicer software is licensed under **GPL-3.0-only**; see [LICENSE](LICENSE). Spektrafilm software is licensed under GPLv3. Spektrafilm profiles, LUTs and their direct derivatives are separately licensed under **CC BY-SA 4.0**, with their upstream attribution and modification notices retained. See the [spektrafilm asset licence](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt).

The Film-Juicer name, banners, icon and photographs are not covered by the GPL. Unmodified copies may keep them. A modified version that you distribute needs its own name and artwork; see [name and artwork](NAME-AND-ARTWORK.md).

Other third-party components retain their respective licences and copyright notices. Product and company names identify the materials and models being referenced; Film-Juicer is not affiliated with or endorsed by their manufacturers or rights holders.

---

Support development: [☕ Buy me a coffee](https://buymeacoffee.com/oldandangry).
