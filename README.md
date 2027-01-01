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

Film-Juicer models how a film stock responds to light, how it develops, and how it is printed and scanned. Film-Juicer uses its own model of development inhibitor release (DIR) and its own wide diffusion filter. It is under active development. Changes to the photographic model can change existing renders, so check a new version against your grade.

## ![](docs/readme/section-mark.svg)Install

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/mount-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/mount-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/mount-dark.svg">
    <img width="100%" src="docs/readme/mount-light.svg" alt="Drawing 01. A lens element, screws and locking rings line up with a bayonet mount.">
  </picture>
</p>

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

## ![](docs/readme/section-mark.svg)Getting started

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/iris-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/iris-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/iris-dark.svg">
    <img width="100%" src="docs/readme/iris-light.svg" alt="Drawing 02. A calibrated iris opens around a point of light.">
  </picture>
</p>

1. Set **Input color space** to match the signal reaching the node. Leave **Decode input CCTF** off for linear RGB. Turn it on to decode the curve named in the menu.
2. Choose a **Film stock** and a **Scan route**. The default is Portra 400 on **Negative print scan**, printed onto Portra Endura.
3. Set exposure with **Camera offset (EV)**. **Auto exposure (camera)** is on by default. Turn it off for a fixed starting exposure.
4. On a print route, choose **Print paper** and balance the print with **Print exposure (×)** and the enlarger Y/M/C offsets.
5. Set **Output color space** and **Apply output CCTF** for the next node. The default output is encoded sRGB.

Get the exposure, print balance and colour management right before you add grain, diffusion and halation.

<details>
<summary>Working in DaVinci Wide Gamut / Intermediate</summary>

Select **DaVinci Wide Gamut / DaVinci Intermediate** and turn on **Decode input CCTF**. If a Color Space Transform already delivers linear DWG, turn decoding off. The original **DaVinci Wide Gamut** entry always takes linear input.

To return to the same timeline, select **DaVinci Wide Gamut Intermediate** as the output and enable **Apply output CCTF**.

</details>

<details>
<summary>Choosing a camera or timeline colour space</summary>

The dropdown selects the primaries. **Decode input CCTF** controls only the transfer curve. Changing the dropdown preserves your checkbox setting.

| Input | With decoding on | With decoding off |
| --- | --- | --- |
| DaVinci Wide Gamut | Linear DWG | Linear DWG |
| ITU-R BT.2020 | BT.2020 | Linear BT.2020 |
| ACES2065-1 | Linear AP0 | Linear AP0 |
| sRGB / Rec.709 | sRGB | Linear Rec.709 |
| DaVinci Wide Gamut / DaVinci Intermediate | DaVinci Intermediate | Linear DWG |
| ACEScct (AP1) | ACEScct | Linear AP1 (ACEScg) |
| Sony S-Gamut3.Cine / S-Log3 | S-Log3 | Linear S-Gamut3.Cine |
| ARRI Wide Gamut 3 / LogC3 EI 800 | LogC3 EI 800 | Linear AWG3 |
| ARRI Wide Gamut 4 / LogC4 | LogC4 | Linear AWG4 |
| Rec.709 / Gamma 2.4 | Gamma 2.4 | Linear Rec.709 |

Use the camera choice only when the node receives that camera signal. If Resolve has already converted Sony footage to DWG/Intermediate, choose DWG/Intermediate. For an ACEScct timeline, choose **ACEScct (AP1)** on both menus and enable both CCTF switches. For Rec.709 footage, choose the input curve that matches the footage. The **Rec. 709** output uses Gamma 2.4.

</details>

<details>
<summary>Keeping highlights and negative values for further grading</summary>

**Clip output** is always available and off by default. Turn it on to limit final RGB to 0–1. It acts after any output encoding and leaves alpha unchanged.

| Apply output CCTF | Clip output | Result |
| --- | --- | --- |
| On | Off (default) | Selected curve without a final clamp |
| On | On | Selected curve, clipped to 0–1 |
| Off | Off | Linear RGB without a final clamp |
| Off | On | Linear RGB, clipped to 0–1 |

**Output gamut compression** is on by default. It softens bright highlights and reduces chroma near the gamut boundary before scanner optics. Sharpening can still produce values below zero or above one. For maximum range, turn off both compression and clipping and leave scanner black and white correction off.

Choose **DaVinci Wide Gamut Intermediate** and leave **Apply output CCTF** on for an Intermediate timeline. Negative linear values follow the straight portion of the Intermediate curve. Turn encoding off if the next node expects linear DWG. Use Resolve for the final SDR, PQ or HLG display transform.

When reopening an older grade, check **Clip output**. An unchecked value now also affects encoded output. Turn it on to restore the previous 0–1 limit.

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

Pushing film means giving it more time in the developer. Pulling it means giving it less. Both can change the contrast, colour and tonal response of the film.

Film-Juicer models these changes individually for 17 of the 20 capture stocks, from −2 to +2 stops. By default, **Film Push/Pull** changes development alone. With **Change camera EV with Push/Pull** enabled, a one-stop push gives the film one stop less light and develops it for longer. A one-stop pull gives it one stop more light and shortens development.

The Portra 400 portrait above was pulled half a stop. Try the same pull on a few different stocks and compare how they handle highlights, shadows and colour.

The two pre-pushed Portra 800 profiles and Kodachrome 64 have fixed development. Many of the modelled responses are estimates, including all two-stop pulls.

DIR uses the film curve after this change in development. It preserves the response to an even grey exposure.

[Stock data, model and limitations](docs/film-processing.md)

### Development tuning

DIR couplers let developing layers influence one another. The stock setting uses the film's strengths. Custom strengths let you change how much each layer influences each of the others. Diffusion spreads that influence to nearby parts of the picture.

Saved grades with DIR enabled can look different, including grades with no push or pull. Check colour and edge contrast at full resolution on both film scans and prints. For a comparison with the developed film alone, set the DIR amount to zero.

### Grain v2 (beta)

Grain is as much a part of a film stock's character as its colour or contrast.

Grain v2 uses a simulated emulsion created for each of the 20 capture stocks. Each of the film's three colour layers contributes its own grain, and the texture varies with exposure and development. A clear blue sky, a face and a deep shadow can all show different grain in the same frame.

The grain forms part of the developed film, so printing and scanning shape its appearance along with the rest of the picture.

Film format matters, too. A Super 16 frame needs considerably more enlargement than a Super 35 frame to fill the same screen, making the grain more apparent.

Try switching between Kodak Ektar 100 and Portra 800 without touching the grain controls. Then change the film format and look again.

| Control | Effect |
| --- | --- |
| **Amount (EV)** | How pronounced the grain is. Zero EV gives the stock's calibrated starting strength. |
| **Size (µm)** | The physical scale of the grain. |
| **Colour** | How much colour variation the grain contributes. |

Judge the grain at the intended output resolution. A reduced preview can hide much of the texture.

## ![](docs/readme/section-mark.svg)Build from source

<p>
  <picture>
    <source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="docs/readme/objective-compact-dark.svg">
    <source media="(max-width: 700px)" srcset="docs/readme/objective-compact-light.svg">
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/objective-dark.svg">
    <img width="100%" src="docs/readme/objective-light.svg" alt="Drawing 05. A section through a compound lens shows the glass, barrel and converging rays.">
  </picture>
</p>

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

**Stock data and charts.** Spektrafilm profiles © 2026 Andrea Volpato. Film-Juicer converted the data into the figures above, website charts, tables and comparison curves. The profiles, LUTs and their direct derivatives, including these figures and curves, remain under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with upstream attribution and modification notices retained. See the [spektrafilm asset licence](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt).

**Other data.** The unchanged [Athanor 2027 table](Resources/luts/spectral_upsampling/ATHANOR-NOTICE.md) is © 2024–2026 Paulo Cunha Martins – Alchemy Color, [CC BY-SA 4.0](https://github.com/alchemy-color/athanor/blob/main/LICENSE-DATA.md). Grain v2 data was generated with the [Fotufilm](https://fotufilm.com) engine by MUAStudio Inc. and is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Name and artwork.** The GPL does not cover the Film-Juicer name, banners, icon or photographs. Unmodified copies of the plug-in may keep them. If you distribute a modified version, follow the [name and artwork terms](NAME-AND-ARTWORK.md).

Other third-party components retain their respective licences and copyright notices. Product and company names identify the materials and models being referenced; Film-Juicer is not affiliated with or endorsed by their manufacturers or rights holders.

---

[☕ Buy me a coffee](https://buymeacoffee.com/oldandangry) to support development.
