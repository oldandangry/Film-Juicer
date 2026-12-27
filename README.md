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

[Film-Juicer 1.1.1](https://github.com/oldandangry/Film-Juicer/releases/tag/v1.1.1) renders exclusively through CUDA. You need an NVIDIA Turing GPU or newer, a driver supporting CUDA 13.2 and Resolve set to CUDA processing. Both packages include the CUDA runtime. You don't need the CUDA Toolkit, Python or spektrafilm.

The downloads below are for 1.1.1. The examples describe the development version on `testing`, which adds and renames some controls.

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

## Getting started

1. Feed a scene-linear signal and set **Input color space** to its primaries. Leave **Decode input CCTF** off for linear input.
2. Choose a **Film stock** and a **Scan route**. The default is Portra 400 on **Negative print scan**, printed onto Portra Endura.
3. Set exposure with **Camera offset (EV)**. **Auto exposure (camera)** is on by default. Turn it off for a fixed starting exposure.
4. On a print route, choose **Print paper** and balance the print with **Print exposure (×)** and the enlarger Y/M/C offsets.
5. Set **Output color space** and **Apply output CCTF** for the next node. The default output is encoded sRGB.

Get the exposure, print balance and colour management right before you add grain, diffusion and halation.

<details>
<summary>Working in DaVinci Wide Gamut / Intermediate</summary>

Before Juicer, use a Color Space Transform to convert DaVinci Wide Gamut / DaVinci Intermediate to DaVinci Wide Gamut / Linear. Select **DaVinci Wide Gamut** as the input and leave **Decode input CCTF** off.

To return to the same working space, select **DaVinci Wide Gamut Intermediate** as the output and enable **Apply output CCTF**. With the checkbox off, the output uses linear values. Final RGB values are clipped to 0–1 in either case.

</details>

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

A direct scan reads the developed film. A print route adds the enlarger and a second photosensitive material before scanning, as shown above. Change the film, the filtration or the print material and the print changes too, so expect to rebalance.

## Stocks

<p align="center">
  <img width="49%" src="Resources/readme/comparison-before.jpg" alt="Before, the window and sewing machine with Resolve’s display transform">
  <img width="49%" src="Resources/readme/comparison-after.jpg" alt="After, the same frame through Film-Juicer">
</p>

**Before** (left) uses Resolve’s Color Space Transform. **After** (right) uses Film-Juicer 2.0.0 with Kodak Portra 800, pulled one stop and printed onto Kodak Vision 2383.

| Material | Profiles |
| --- | --- |
| Negative&nbsp;·&nbsp;16 | Fujifilm C200, Pro 400H, X-Tra 400 · Kodak Ektar 100, Gold 200, Portra 160, Portra 400, Portra 800, Portra 800 (Push 1), Portra 800 (Push 2), Ultramax 400, Verita 200D, Vision3 50D, Vision3 200T, Vision3 250D, Vision3 500T |
| Reversal&nbsp;·&nbsp;4 | Fujifilm Provia 100F, Velvia 100 · Kodak Ektachrome 100, Kodachrome 64 |
| Print&nbsp;·&nbsp;8 | Fujifilm Crystal Archive Type II · Kodak Ektacolor Edge, Professional Endura Premier, Professional Portra Endura, Professional Supra Endura, Professional Ultra Endura, Vision 2383, Vision Premier 2393 |

The figures use the same axes so you can compare a capture film with a print paper. Each curve comes from the stored profile.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Resources/readme/kodak_portra_800-dark.svg">
    <img width="100%" src="Resources/readme/kodak_portra_800-light.svg" alt="Kodak Portra 800 profile: spectral sensitivity, characteristic curves and spectral dye density with the minimum and midscale densities, plotted from Resources/profiles/kodak_portra_800.json.">
  </picture>
</p>

[View the Kodak Portra 800 chart at full size](Resources/readme/kodak_portra_800-light.svg)

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Resources/readme/kodak_ektacolor_edge-dark.svg">
    <img width="100%" src="Resources/readme/kodak_ektacolor_edge-light.svg" alt="Kodak Ektacolor Edge profile: spectral sensitivity, characteristic curves and spectral dye density with the minimum and midscale densities, plotted from Resources/profiles/kodak_ektacolor_edge.json.">
  </picture>
</p>

[View the Kodak Ektacolor Edge chart at full size](Resources/readme/kodak_ektacolor_edge-light.svg)

### Film Push/Pull

**Film Push/Pull** changes development from −2 to +2 stops. Zero gives normal development. Enable **Change camera EV with Push/Pull** to give the film one stop less light for a +1 push or one stop more for a −1 pull. With the link off, the camera offset stays fixed.

On a print route, **Balance print for camera EV** includes the camera offset and any linked exposure change when balancing the print. Adjust the enlarger Y/M/C offsets to correct a remaining cast.

You can animate Push/Pull. The exposure link stays fixed. The two pre-pushed Portra 800 profiles and Kodachrome 64 disable both controls. Returning to a supported stock restores your settings.

Most responses are estimates, including all −2 settings. Strong DIR settings can create false edges in smooth gradients. Check the image at full resolution, especially after pushing. [Stock data, model and limits](docs/film-processing.md)

### Grain v2 (beta)

In **Grain**, enable **Add grain** and change **Model** from **Legacy** to **Grain v2 (beta)**. Start with **Amount 0 EV**, **Size 1 µm** and **Colour 1**. All 20 capture stocks are supported. Choose the camera film format before adjusting grain and judge the result at the intended output resolution.

At small formats and high gain, some stocks can reach a density or spectral limit. Reduce **Amount** or increase the camera film format if Juicer reports a range error.

<details>
<summary>Grain calibration, tested limits and thumbnail behaviour</summary>

Grain v2 uses the selected 8–120 mm camera format and supports finite frame times from −1,000,000 through +1,000,000 frames, inclusive.

**Calibration**

At a 48 µm aperture, the trial RMS targets are 0.0075 D for [Portra 160](Resources/grain/portra-160/NOTICE.md) and 0.011 D for [Portra 800](Resources/grain/portra-800/NOTICE.md), [Push 1](Resources/grain/portra-800-push1/NOTICE.md) and [Push 2](Resources/grain/portra-800-push2/NOTICE.md). These are family estimates. Each bank fits its own development curve. [Velvia 100](Resources/grain/velvia-100/NOTICE.md) uses Fujifilm's gross diffuse visual granularity at the same aperture.

**Tested limits**

These Full-resolution cases used an 8 mm format and 0.5 µm size. Each reached a limit at +3 EV. The last column gives settings that rendered the test frame. Results depend on the frame and the other controls.

| Stock | Frame width (px) | Colour | Tested recovery (EV) |
| --- | --- | --- | --- |
| Ultramax 400 | 4,832 | 0.35 | +2.5 |
| Vision3 500T | 4,832 | 0.35 | +2.5 |
| Vision3 250D | 16,000 | 0.35 | +2.5 |
| Vision3 500T | 16,000 | 0.35 | +2 |
| Vision3 200T | 16,000 | 0.35 | +2.75 |
| Portra 800 Push 1 | 16,000 | 0 | +2.75 |
| Ektachrome 100 | 4,832 and 16,000 | 0, 0.35 and 1 | +2.25 |
| Kodachrome 64 | 4,832 and 16,000 | 0, 0.35 and 1 | +2.50 to +2.75 |
| Velvia 100 | 4,832 and 16,000 | 0, 0.35 and 1 | +2.20 to +2.45 |

**Thumbnails**

Resolve thumbnails explicitly flagged by the host retain the film look, dust and scratches with Grain v2 suppressed. Timeline and proxy frames retain the selected grain at the same dimensions. The [Windows thumbnail build](https://github.com/oldandangry/Film-Juicer/commit/4e7f533d2bf649d629e8dd1ca1a2a70391f213d6) was checked in Resolve. Later wide-proxy changes have OFX and CUDA test coverage and await separate Resolve assessment. [Build and migration instructions](docs/building.md#grain-v2-banks)

</details>

## Build from source

Follow the [building guide](docs/building.md) to set up the toolchain. On Windows, build the release archive from a configured developer shell.

```powershell
cmake --preset windows-clang-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset windows-clang-release --target bundle-archive
```

On Linux or WSL, substitute `linux-release` in both commands. The bundle, archive and `BUILD-INFO.txt` appear together in `out/stage/<preset>/candidate/`. See the [test guide](tests/README.md) and [contributor checks](CONTRIBUTING.md#required-checks) for validation.

## Credits and licence

**Andrea Volpato** created [spektrafilm](https://github.com/andreavolpato/spektrafilm), whose photographic model, profiles and reference implementation make Film-Juicer possible. The reconstruction methods also draw on the work of **Johannes Hanika (Hanatos)** and **Ian Mallett and Cem Yuksel**.

**Plug-in.** The Film-Juicer plug-in and its source code are licensed under [GPL-3.0-only](LICENSE). Spektrafilm software is licensed under GPLv3.

**Website and resources.** © 2026 oldandangry. All rights reserved. The plug-in licence grants no rights to the website or its resources. Reuse of the website code, design, diagrams, text, images and other resources owned by oldandangry requires prior written permission. See the [website terms](NAME-AND-ARTWORK.md#website-content) for exceptions.

**Stock data and charts.** Spektrafilm profiles © 2026 Andrea Volpato. Film-Juicer converted the data into the figures above, website charts, tables and comparison curves. The profiles, LUTs and their direct derivatives, including these figures and curves, remain under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with upstream attribution and modification notices retained. See the [spektrafilm asset licence](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt).

**Other data.** The unchanged [Athanor 2027 table](Resources/luts/spectral_upsampling/ATHANOR-NOTICE.md) is © 2024–2026 Paulo Cunha Martins – Alchemy Color, [CC BY-SA 4.0](https://github.com/alchemy-color/athanor/blob/main/LICENSE-DATA.md). Grain v2 data was generated with the [Fotufilm](https://fotufilm.com) engine by MUAStudio Inc. and is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Name and artwork.** The GPL does not cover the Film-Juicer name, banners, icon or photographs. Unmodified copies of the plug-in may keep them. If you distribute a modified version, follow the [name and artwork terms](NAME-AND-ARTWORK.md).

Other third-party components retain their respective licences and copyright notices. Product and company names identify the materials and models being referenced; Film-Juicer is not affiliated with or endorsed by their manufacturers or rights holders.

---

[☕ Buy me a coffee](https://buymeacoffee.com/oldandangry) to support development.
