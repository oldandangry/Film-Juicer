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

Film-Juicer models how a film stock responds to light, how it develops, and how it is printed and scanned.

Version 2.0.0 is a major rewrite of Film-Juicer. The photographic model and OpenFX integration are now written in Rust, with image rendering handled by C++ and CUDA.

This release introduces a new DIR model, Film Push/Pull (beta) and Grain v2 (beta). It supports DaVinci Intermediate, ACEScct and several camera log encodings directly. [What's new in 2.0.0](https://github.com/oldandangry/Film-Juicer/releases/tag/v2.0.0)

## ![](docs/readme/section-mark.svg)Install

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/mount-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/mount-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/mount-dark.svg">
    <img width="100%" src="docs/readme/mount-light.svg" alt="Drawing 01. A lens element, screws and locking rings line up with a bayonet mount.">
  </picture>
</p>

Film-Juicer 2.0.0 requires an NVIDIA Turing GPU or newer, a driver supporting CUDA 13.2 and DaVinci Resolve set to CUDA processing. Both packages include the CUDA runtime. You don't need the CUDA Toolkit, Python or spektrafilm.

> [!IMPORTANT]
> **Upgrading from 1.1.1**
>
> Save a copy of the project before updating. There is no 1.1.1 rendering mode. The new DIR model gives less saturated colour by default. To bring an existing grade closer to its previous saturation, raise **Amount** in **DIR couplers** and compare at full resolution. If later nodes rely on RGB being limited to 0–1, enable **Clip output**. [Other changes to check](https://github.com/oldandangry/Film-Juicer/releases/tag/v2.0.0)

### Windows 10/11 x64

Close Resolve and run the [Windows installer][windows]. Reopen Resolve and look for **Juicer** under **OpenFX → Negative-juice**.

### Linux x86-64

The [Linux bundle][linux] requires glibc 2.39 or newer and the NVIDIA driver's `libcuda.so.1`. Film-Juicer has been reported working on Arch Linux and CachyOS. Other distributions have had limited testing.

Close Resolve. Move any previous `juicer.ofx.bundle` out of the OpenFX search paths. Copying over it leaves obsolete files behind.

Save the archive as `juicer-linux.tar.gz` in an empty directory. From that directory, extract and install the complete bundle, including `Contents/Resources` and `Contents/Legal`.

```sh
tar -xzf juicer-linux.tar.gz
sudo mkdir -p /usr/OFX/Plugins/
sudo cp -a juicer.ofx.bundle /usr/OFX/Plugins/
```

## ![](docs/readme/section-mark.svg)Getting started

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/iris-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/iris-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/iris-dark.svg">
    <img width="100%" src="docs/readme/iris-light.svg" alt="Drawing 02. A calibrated iris opens around a point of light.">
  </picture>
</p>

**Colour management.** Film-Juicer defaults to linear DaVinci Wide Gamut in and encoded sRGB out. Match the input to the signal at the node. Set the output independently for the next operation. The scan already includes the tonal response of the film and, on print routes, the paper. Check how a downstream look or display transform shapes those tones.

**Exposure.** By default, **Auto exposure (camera)** meters each frame. It can counteract an upstream gain change and shift exposure within a shot. Disable it for footage already balanced upstream. **Camera offset (EV)** applies with either setting.

**Print balance.** Film-Juicer starts with Portra 400 printed onto Portra Endura and **Balance print for camera EV** enabled. It compensates for the camera offset and any exposure change linked to Film Push/Pull. Disable it to hold print exposure constant as you vary the offset. A direct **Scan route** bypasses the print controls.

Set **Camera film format (mm)** before judging grain, halation, diffusion or the spread of DIR. The default long edge is 35 mm.

<details>
<summary>Working in DaVinci Wide Gamut / Intermediate</summary>

Select **DaVinci Wide Gamut / DaVinci Intermediate** and turn on **Decode input CCTF**. If a Color Space Transform already delivers linear DWG, turn decoding off. The original **DaVinci Wide Gamut** entry always takes linear input.

To return to the same timeline, select **DaVinci Wide Gamut Intermediate** as the output and enable **Apply output CCTF**.

</details>

[Colour management in 2.0.0][colour-guide] covers camera log inputs, ACEScct and output range.

<details>
<summary>Output encoding and clipping</summary>

**Clip output** is always available and off by default. Turn it on to limit final RGB to 0–1. It acts after any output encoding and leaves alpha unchanged.

| Apply output CCTF | Clip output | Result |
| --- | --- | --- |
| On | Off (default) | Selected curve without a final clamp |
| On | On | Selected curve, clipped to 0–1 |
| Off | Off | Linear RGB without a final clamp |
| Off | On | Linear RGB, clipped to 0–1 |

**Output gamut compression** is on by default. It softens bright highlights and reduces chroma near the gamut boundary before scanner optics. Sharpening can still produce values below zero or above one. For maximum range, turn off both compression and clipping and leave scanner black and white correction off.

Choose **DaVinci Wide Gamut Intermediate** and leave **Apply output CCTF** on for an Intermediate timeline. Negative linear values follow the straight portion of the Intermediate curve. Turn encoding off if the next node expects linear DWG. Use Resolve for the final SDR, PQ or HLG display transform.

1.1.1 limited final RGB to 0–1. When reopening an older grade, check **Clip output**. It defaults to off in 2.0.0. Enable it to restore the previous limit.

</details>

## ![](docs/readme/section-mark.svg)The process

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/spectrum-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/spectrum-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/spectrum-dark.svg">
    <img width="100%" src="docs/readme/spectrum-light.svg" alt="Drawing 03. A prism fans a beam of light into a spectrum.">
  </picture>
</p>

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

## ![](docs/readme/section-mark.svg)Stocks

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/emulsion-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/emulsion-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/emulsion-dark.svg">
    <img width="100%" src="docs/readme/emulsion-light.svg" alt="Drawing 04. Three grain-filled layers of amber, carmine and blue-green glass open like petals around a silver crystal.">
  </picture>
</p>

<p align="center">
  <img width="49%" src="Resources/readme/comparison-before.jpg" alt="Before, a close-up of a child in a red jumper with hands clasped">
  <img width="49%" src="Resources/readme/comparison-after.jpg" alt="After, the same portrait with warmer skin tones, deeper shadows and visible grain">
</p>

**Before** (left) uses Resolve’s Color Space Transform. **After** (right) uses Film-Juicer 2.0.0 with Kodak Portra 400, pulled half a stop and printed onto Kodak Professional Supra Endura.

> [!WARNING]
> **[Reversal (slide) film][reversal-guide] rendering is currently poor.** This affects Provia 100F, Velvia 100, Ektachrome 100 and Kodachrome 64. For now, I recommend **Athanor** under **Spectral upsampling** and adjusting **Amount** in **DIR couplers**.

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

**Film Push/Pull is in beta.** Further changes are likely. Pushing extends development and pulling shortens it. Both can change contrast, colour and tonal response.

The range is −2 to +2 stops on 17 stocks. The two pre-pushed Portra 800 profiles and Kodachrome 64 have fixed development. Most responses are estimates, including all two-stop pulls.

By default, the control changes development alone. With **Change camera EV with Push/Pull** enabled, a one-stop push reduces camera exposure by one stop. A one-stop pull increases it by one stop.

[Stock data, model and limitations](docs/film-processing.md)

### Development tuning

Development inhibitor release (DIR) affects colour separation and local contrast as the film's layers develop. Film-Juicer models how the layers influence one another and how that influence spreads across the image. [DIR couplers in 2.0.0][dir-guide]

### Grain v2 (beta)

In **Grain**, enable **Add grain** and select **Grain v2 (beta)** under **Model**. **Legacy** remains the default.

Grain v2 uses a simulated emulsion created for each of the 20 capture stocks. Each of the film's three colour layers contributes its own grain, and the texture varies with exposure and development. A clear blue sky, a face and a deep shadow can all show different grain in the same frame.

The grain forms part of the developed film, so printing and scanning shape its appearance along with the rest of the picture.

Film format matters, too. A Super 16 frame needs considerably more enlargement than a Super 35 frame to fill the same screen, making the grain more apparent.

Try switching between Kodak Ektar 100 and Portra 800 without touching the grain controls. Then change the film format and look again.

| Control | Effect |
| --- | --- |
| **Amount (EV)** | How pronounced the grain is. Zero EV gives the stock's calibrated starting strength. |
| **Size (µm)** | The physical scale of the grain. |
| **Colour** | How much colour variation the grain contributes. |

Check a full-resolution frame before a long export. A reduced preview can hide both grain and [rendering limits][grain-guide].

## ![](docs/readme/section-mark.svg)Build from source

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/objective-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/objective-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/objective-dark.svg">
    <img width="100%" src="docs/readme/objective-light.svg" alt="Drawing 05. A section through a compound lens shows the glass, barrel and converging rays.">
  </picture>
</p>

Film-Juicer is written in Rust, C++ and CUDA. CMake manages the build, including the Rust workspace.

Follow the [building guide](docs/building.md) to set up the toolchain. On Windows, build the release archive from a configured developer shell.

```powershell
cmake --preset windows-clang-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset windows-clang-release --target bundle-archive
```

On Linux or WSL, substitute `linux-release` in both commands. Use `bundle-stage` for development and validation without compression. The bundle, `BUILD-INFO.txt` and any requested archive appear together in `out/stage/<preset>/candidate/`. See the [test guide](tests/README.md) and [contributor checks](CONTRIBUTING.md#required-checks) for validation.

## ![](docs/readme/section-mark.svg)Credits and licence

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/imago-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/imago-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/imago-dark.svg">
    <img width="100%" src="docs/readme/imago-light.svg" alt="Drawing 06. A moth with wings of leaded glass carries the FJ monogram.">
  </picture>
</p>

**Andrea Volpato** created [spektrafilm](https://github.com/andreavolpato/spektrafilm), whose photographic model, profiles and reference implementation make Film-Juicer possible. The reconstruction methods also draw on the work of **Johannes Hanika (Hanatos)** and **Ian Mallett and Cem Yuksel**.

**Plug-in.** The Film-Juicer plug-in and its source code are licensed under [GPL-3.0-only](LICENSE). Spektrafilm software is licensed under GPLv3.

**Website and resources.** © 2026 oldandangry. All rights reserved. The plug-in licence grants no rights to the website or its resources. Reuse of the website code, design, diagrams, text, images and other resources owned by oldandangry requires prior written permission. See the [website terms](NAME-AND-ARTWORK.md#website-content) for exceptions.

**Stock data and charts.** Spektrafilm profiles © 2026 Andrea Volpato. Film-Juicer converted the data into the figures above, website charts, tables and comparison curves. The Film Push/Pull calibration also derives from spektrafilm's profiles and is licensed under CC BY-SA 4.0. The profiles, LUTs and their direct derivatives, including these figures and curves, remain under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with upstream attribution and modification notices retained. See the [spektrafilm asset licence](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt).

**Other data.** The unchanged [Athanor 2027 table](Resources/luts/spectral_upsampling/ATHANOR-NOTICE.md) is © 2024–2026 Paulo Cunha Martins – Alchemy Color, [CC BY-SA 4.0](https://github.com/alchemy-color/athanor/blob/main/LICENSE-DATA.md). Grain v2 data was generated with the [Fotufilm](https://fotufilm.com) engine by MUAStudio Inc. and is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Name and artwork.** The GPL does not cover the Film-Juicer name, banners, icon or photographs. Unmodified copies of the plug-in may keep them. If you distribute a modified version, follow the [name and artwork terms](NAME-AND-ARTWORK.md).

Other third-party components retain their respective licences and copyright notices. Product and company names identify the materials and models being referenced; Film-Juicer is not affiliated with or endorsed by their manufacturers or rights holders.

---

[☕ Buy me a coffee](https://buymeacoffee.com/oldandangry) to support development.

[windows]: https://github.com/oldandangry/Film-Juicer/releases/download/v2.0.0/Juicer-Setup-2.0.0.exe
[linux]: https://github.com/oldandangry/Film-Juicer/releases/download/v2.0.0/Film-Juicer-Linux-2.0.0-x86-64.tar.gz
[colour-guide]: https://oldandangry.github.io/Film-Juicer/manual/colour.html#input
[reversal-guide]: https://oldandangry.github.io/Film-Juicer/manual/process.html#reversal-slide-film
[dir-guide]: https://oldandangry.github.io/Film-Juicer/manual/process.html#development-tuning
[grain-guide]: https://oldandangry.github.io/Film-Juicer/manual/process.html#grain-v2-beta
