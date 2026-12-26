<p align="center">
  <img src="docs/film-juicer-banner.png" alt="Film-Juicer" width="1280">
</p>


> [!IMPORTANT]
> Film-Juicer is built on **[spektrafilm](https://github.com/andreavolpato/spektrafilm)** by [Andrea Volpato](https://github.com/andreavolpato). Its photographic model, profile data, and reference implementation are the foundation of this plug-in. Film-Juicer would not exist without that work. Please consider adding your support to this project.

Film-Juicer brings the exposure, development, printing, and scanning of photographic film into DaVinci Resolve. It is an OpenFX plug-in for Windows and x86-64 Linux, with rendering handled by NVIDIA CUDA.

You choose a capture stock, expose it, and decide whether to scan the film directly or print it onto another photosensitive material first. Exposure, filtration, grain, and diffusion act at their respective stages, so changing how the negative is exposed also changes what the enlarger and scanner have to work with.

Underneath, the model works with light sampled at 81 wavelengths, from 380 to 780 nm. It uses the stock's spectral sensitivity to calculate exposure, develops that exposure into dye density, and calculates how light passes through the resulting material. LUTs accelerate parts of this process, including spectral reconstruction and scanning. The overall response comes from the interaction of these stages.

This is quite a lot of machinery to put between two RGB images. The attraction is being able to work with the photographic process itself, and follow an adjustment through to its consequences.

> [!NOTE]
> **Film-Juicer 1.1.1** is available for Windows and Linux from [GitHub Releases](https://github.com/oldandangry/Film-Juicer/releases/tag/v1.1.1). This maintenance release focuses on scanner cleanup, state correctness, and expanded regression coverage.

### Compatibility notes for the v1.1 series

The v1.1 series refreshes the existing 20 capture and 8 print profiles from the pinned spektrafilm experimental colour cohort and derives both capture and print density curves from their fitted Gaussian models. It also adds Arctic 2026 beta04 reconstruction and input/output gamut compression; both compression controls default on where applicable. Hanatos remains the reconstruction default, and Mallett remains available as a basis method without TC input compression.

Compared with v1.0.1, this is an intentional rendering-behaviour replacement. Existing parameter IDs, stock IDs, saved selections, and their meanings are retained, but existing projects can produce different pixels. Changes include the profile and filtration refit, corrected sRGB/Rec.709 input coefficients shared by Mallett input conversion, corrected Hanatos input projection and window white, film-raw auto-exposure metering with exposure applied after reconstruction, model-derived density curves, and native-white/first-boundary output compression. **Add halation** is also enabled by default for new instances. There is no hidden legacy mode, old-profile substitution, or preset conversion layer.

The v1.1 series also adopts spektrafilm experimental's supported-colour DIR presets and nonlinear chemistry: negative film uses a saturating donor response, while positive film applies the receiver response after the complete spatial mixture. The spatial tail defaults to 200 micrometres at weight `0.03`, and the advanced controls expose donor/receiver K and tail scale/weight without adding a legacy render mode. Scanner unsharp must still be set explicitly to `0, 0` for an unsharpened reference comparison because the plug-in default remains `0.7, 0.7`. See [Experimental spectral update testing](docs/experimental-spectral-update-testing.md) for the historical comparison and numerical validation boundary.

Version 1.1.1 is a maintenance release relative to v1.1.0. It removed **Scanner use LUT** and retained **Scanner LUT resolution** for the cubic scanner shipped in that release. There are no intentional broad rendering changes from v1.1.0.

## Support Film-Juicer

If Film-Juicer is useful to you and you'd like to support its development: [☕ Buy me a coffee](https://buymeacoffee.com/oldandangry).

## Features

- 20 capture-film profiles and 8 paper or print-film profiles, derived from spektrafilm.
- Direct and optical-print scanning for negative and positive capture film.
- Hanatos 2025, Mallett 2019, Arctic 2026 beta04, and Athanor 2027 spectral reconstruction.
- Input gamut compression for TC reconstruction and white-aware OkLch output compression.
- Stock-specific sensitivity, development curves, and spectral dye density.
- Separate film and print gamma controls for development contrast.
- DIR couplers for interactions within and between film layers, including spatial effects.
- Grain formed in film-density space, with physical format scaling and creative controls.
- Emulsion scatter, halation, and camera or enlarger diffusion.
- Spectral enlarger filtration, print exposure, and preflash.
- Scanner black/white correction, print-scan glare, lens blur, and sharpening.
- Gate weave, with separate film and gate dust and scratches.

## Requirements and installation

- Windows 10/11 x64 or x86-64 Linux.
- A working DaVinci Resolve installation configured for CUDA GPU processing.
- An NVIDIA Turing GPU or newer (compute capability 7.5 or higher), with a driver that supports CUDA 13.2.

Rendering requires CUDA; there is no CPU, OpenCL, or Metal render path. The release packages include the required CUDA runtime components. You do not need to install the CUDA Toolkit, Python, or spektrafilm to use the plug-in.

### Windows

1. Download [**Juicer-Setup-1.1.1.exe**](https://github.com/oldandangry/Film-Juicer/releases/download/v1.1.1/Juicer-Setup-1.1.1.exe).
2. Close Resolve and run the installer.
3. Restart Resolve and find **Juicer** under **OpenFX → Negative-juice**.

### Linux

Download [**juicer-Linux-v1.1.1-x86-64.tar.gz**](https://github.com/oldandangry/Film-Juicer/releases/download/v1.1.1/juicer-Linux-v1.1.1-x86-64.tar.gz). Choose the bundle under **Assets**, rather than GitHub's source-code archives.

The published v1.1.1 bundle requires **glibc 2.38 or newer**, including the system C math library and x86-64 dynamic loader, plus the NVIDIA driver's **libcuda.so.1**. CUDA, cuFFT, and the GNU C++ support runtime are statically linked into the plug-in; no separate CUDA or C++ runtime package is needed for Film-Juicer. Resolve still needs its own normal system dependencies.

Use a current NVIDIA driver compatible with CUDA 13.2. NVIDIA lists **595.45.04** as the corresponding Linux driver baseline; this is a driver recommendation, not a minimum version independently tested for Film-Juicer. See [NVIDIA's CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html). Linux Resolve use has been reported working on Arch/CachyOS; compatibility with other distributions has not yet been broadly validated. Meeting the glibc requirement alone does not establish Resolve compatibility.

Close Resolve. If updating an existing installation, move the old `juicer.ofx.bundle` outside the OFX search directories before copying the new bundle.

In a terminal opened in the directory containing the download, run:

```sh
tar -xzf juicer-Linux-v1.1.1-x86-64.tar.gz
sudo mkdir -p /usr/OFX/Plugins/
sudo cp -a juicer.ofx.bundle /usr/OFX/Plugins/
```

The installed binary should be at:

```text
/usr/OFX/Plugins/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
```

Copy the **entire bundle**, keeping `Contents/Resources` and `Contents/Legal` intact. Restart Resolve and find **Juicer** under **OpenFX → Negative-juice**.

If the plug-in does not appear or cannot render, check your driver and system libraries:

```sh
nvidia-smi
getconf GNU_LIBC_VERSION
ldd /usr/OFX/Plugins/juicer.ofx.bundle/Contents/Linux-x86-64/juicer.ofx
```

Look for missing libraries or a `GLIBC_… not found` message, and confirm that Resolve is using CUDA. The driver library is loaded at runtime, so it will not appear in this `ldd` listing. Systems with glibc older than 2.38 need a compatible build or a newer distribution to use this release bundle.

## Getting started

Start with a shot whose exposure and colour you know reasonably well. A familiar face and a few highlights will tell you more than an image already carrying six creative transforms.

1. Prepare a scene-linear signal and set **Input color space** to match its primaries. Leave **Decode input CCTF** off when the input is already linear. See the colour-management section below for the supported encodings.
2. Select a **Film stock** and **Scan route**. The defaults are Portra 400 and Negative print scan, printing onto Portra Endura.
3. Use **Camera offset (EV)** to adjust capture exposure. **Auto exposure (camera)** is on by default. Turn it off for a fixed starting exposure, or choose how it reads the scene with **Metering method**.
4. On a print route, choose **Print paper**, then adjust **Print exposure (×)** and the enlarger Y/M/C offsets to balance the print.
5. Set **Output color space** and **Apply output CCTF** for the signal your next node expects. The default output is encoded sRGB, so change it if you are returning to a different working space.
6. Once the colour and tonal response are in place, set the film format and refine grain, diffusion, halation, and scanner finishing.

Get stock, exposure, route, and colour management right first. Adding dirt to a colour-management problem gives you a dirty colour-management problem. The dust has done its job. The rest is still up to you.

## Colour management

Film-Juicer needs to know what the incoming RGB values mean. Selecting the right gamut is only half of that: the transfer function must also be accounted for.

The exposure model expects scene-linear light. DaVinci Intermediate and ACEScct are log encodings, and selecting DWG or ACES primaries does not decode them. In the UI, **CCTF** means *colour component transfer function*: the encoding or decoding applied to each RGB channel.

| Input color space | With Decode input CCTF off | With Decode input CCTF on |
| --- | --- | --- |
| DaVinci Wide Gamut | Linear DWG | No additional decoding |
| ITU-R BT.2020 | Linear BT.2020 | BT.2020 transfer-function decoding |
| ACES2065-1 | Linear ACES AP0 | No additional decoding |
| sRGB / Rec.709 | Linear sRGB/Rec.709 primaries | sRGB transfer-function decoding |

The combined **sRGB / Rec.709** label refers to their shared primaries. Its decoder uses the sRGB curve, which is different from gamma 2.4 and the BT.709 camera encoding. Linearise other encodings in Resolve before they enter the plug-in.

### Working in DWG / DaVinci Intermediate

For a node receiving DWG/Intermediate, use a Color Space Transform before Juicer to convert **DaVinci Wide Gamut / DaVinci Intermediate** to **DaVinci Wide Gamut / Linear**. Set Juicer's input to **DaVinci Wide Gamut**, with input decoding off.

To return DWG/Intermediate, select **DaVinci Wide Gamut Intermediate** as the output and enable **Apply output CCTF**. Your downstream nodes then receive that encoding. If you disable the checkbox, the output uses DWG primaries with linear values instead.

The same principle applies to ACES: convert the incoming encoding and primaries to a supported linear input, then make the return transform explicit. For example, ACEScct uses AP1 primaries, while Film-Juicer's **ACES2065-1** entry uses AP0. Both the gamut and encoding need to match.

These conversions establish the signal format. They do not decide where the film rendering belongs in your grade or how a downstream display transform should treat it. Check the whole chain, particularly if a display or look transform is already present.

### Output and range

Output choices are sRGB, DCI-P3, Display P3, Adobe RGB (1998), BT.2020, ProPhoto RGB, ACES2065-1, DaVinci Wide Gamut Intermediate, and Rec.709. **Apply output CCTF** enables the selected space's encoding; with it off, Film-Juicer returns linear RGB in those primaries. ACES2065-1 is linear in either case.

The default-on **Output gamut compression** control uses white-aware OkLch compression to bring out-of-gamut colours toward the selected output space before final clipping.

Rec.709 output uses gamma 2.4, even though the input's combined sRGB / Rec.709 entry decodes sRGB. Keep that difference in mind if you are sending an encoded image through the plug-in.

> [!IMPORTANT]
> Final RGB values are clipped to **0–1 after output encoding**, or after colour conversion when encoding is disabled. Turning off **Apply output CCTF** does not provide an unrestricted linear output. Any values clipped here are unavailable to downstream nodes, so check the output range before relying on later highlight or gamut recovery.

Decoding a display-encoded image removes its transfer function; it cannot undo a tone map or recover scene information already lost upstream. For scene-based exposure work, feed Film-Juicer the image before those operations.

## Direct scan or optical print?

The route determines which developed material reaches the scanner.

| Scan route | Path |
| --- | --- |
| **Negative direct scan** | Negative film → scanner |
| **Negative print scan** | Negative film → enlarger → paper or print film → scanner |
| **Positive direct scan** | Positive film → scanner |
| **Positive print scan** | Positive film → enlarger → paper or print film → scanner |

The capture profile determines the negative or positive behaviour. When you select a film in the panel, Film-Juicer keeps the stored scan route if its polarity still matches. If it differs, the panel selects **Negative print scan** for a negative or **Positive direct scan** for a slide. A time change leaves the stored route alone. During rendering, the film determines the polarity and the stored route determines whether the frame goes through the enlarger.

Direct scanning gives you the capture material's response through the scanner. A print route adds another material, with its own sensitivity, development response, and dyes. The **Print paper** menu includes both photographic papers and motion-picture print films.

Printing is a substantial part of the colour rendering. Light from the enlarger passes through the developed capture film and exposes the print layers. Change the capture stock, enlarger filtration, or print medium and you change that interaction. Expect to rebalance when moving between them.

### Film Push/Pull

**Film Push/Pull** simulates film development from −2 to +2 stops. Positive values push and negative values pull. Zero gives normal development. Contrast, brightness and colour depend on the stock.

Use **Auto exposure (camera)** to set the starting exposure from the input. **Metering method** controls which parts of the scene influence Auto and is available while Auto is on. **Camera offset (EV)** adjusts exposure after metering. +1 doubles the light reaching the film.

With **Change camera EV with Push/Pull** off, changing development keeps the camera offset fixed. With the link on, +1 push gives the film one stop less light and −1 pull gives it one stop more. The saved camera offset stays fixed. You can enable the link at zero stops before animating Push/Pull.

On a Print route, **Balance print for camera EV** includes the camera offset and linked change when selecting the developed print reference. With it off, the reference uses the same development at zero offset. Both settings agree at zero total offset. **Print exposure (×)** adjusts light reaching the paper after balancing. These two controls are available on Print. Contrast and colour can still change. Use the enlarger Y/M/C offsets to balance a remaining cast.

The 14 normal negatives, Ektachrome 100, Provia 100F and Velvia 100 support Push/Pull. The two pre-pushed Portra 800 profiles and Kodachrome 64 disable both controls. Returning to a supported stock restores the saved settings. Push/Pull can be animated. The link is a static switch.

Most settings are estimates, including every −2 setting. Strong DIR settings can create false edges in smooth gradients. Check the image at full resolution, especially after pushing. [Stock data, model and limits](docs/film-processing.md)

### Timed controls and saved grades

Film-Juicer reads each applicable control once at the requested frame time, including on the first frame after reopening. Keyframed settings apply at that time. A frame that overlaps a multi-control edit can see part of the edit, and the next requested frame reads the settled settings. Interactive and draft requests use the full supplied resolution. Print preflash reads its colour offsets only when its timed amount is positive.

**Use stock** uses the selected film's DIR strengths. A film selection or a **Use stock** notice while the switch is on copies those strengths into the custom controls. With the switch off, the stored custom values apply. On a new instance, the four custom strength controls start at Portra 400's values. On reopening, explicitly supplied values still apply according to the host's restore order. An omitted value starts at the descriptor default and can be replaced by a panel write.

## Inside the photographic process

![Film-Juicer pipeline: spectral exposure, film development, direct or optical-print scanning, and RGB output.](Resources/readme/photographic_pipeline.svg)

The order matters. Camera diffusion spreads exposure before film development; scanner blur acts on the developed image near the end. Grain becomes part of the film density and is carried through printing and scanning. These operations can produce different results even when they appear to soften or texture the same image.

### Spectral exposure

RGB gives us three values. Photographic layers respond to a range of wavelengths, so the model needs a spectral representation of the incoming light before it can expose them.

**Hanatos 2025**, the default, uses a precomputed spectral reconstruction LUT. **Arctic 2026 beta04** and **[Athanor 2027](Resources/luts/spectral_upsampling/ATHANOR-NOTICE.md)** use separate reflectance tables with the same D65 projection and film sensitivity integration. The default-on **Input gamut compression** control applies to these TC reconstruction methods. **Mallett 2019** instead uses a compact set of spectral basis functions defined for linear sRGB and does not use TC input compression. That sRGB basis makes Mallett a more constrained model for wide-gamut colours; Hanatos is the default starting point for those workflows.

No reconstruction method can recover the original scene spectrum from RGB. Many different spectra can produce the same three values. Reconstruction supplies a plausible spectrum that the film model can work with, and its assumptions are part of the result.

The selected stock's spectral sensitivities determine the exposure of the red-, green-, and blue-sensitive layers. Camera UV/IR filtration modifies that sensitivity, while the exposure controls set how much light reaches the model.

### Profiles and development

A stock profile describes several stages of photographic behaviour. The Portra 800 data makes the distinction easier to see:

<p align="center">
  <img src="Resources/readme/kodak_portra_800_spektrafilm_with_spectral_density.svg" alt="Portra 800 profile showing spectral sensitivity, characteristic curves, and spectral density" width="100%">
</p>

From left to right:

- **Spectral sensitivity** describes how each layer responds across the wavelength range.
- **Characteristic curves** relate exposure to developed density, including the toe, contrast, and shoulder.
- **Spectral density** describes how the developed material absorbs light at different wavelengths.

The density panel shows the cyan, magenta, and yellow contributions (**C**, **M**, **Y**), the processed unexposed material (**Min**), and a neutral midscale reference (**Mid**). Min and Mid are reference spectra, not two extra dye layers. The figure retains negative dye contributions associated with the profile's masking-coupler model and leaves missing source samples blank.

These figures show the bundled profile data. In particular, the characteristic panel plots the stored curves; it is not a reconstruction of the separate fitted layer model.

During development, layer exposures become dye densities. **DIR**, short for developer-inhibitor-releasing couplers, models how development in one layer inhibits development within that layer and in the others. Negative stocks use a saturating donor response; positive stocks apply a saturating receiver response after the spatial contributions have arrived. Its spatial component mixes a core and optional tail across neighbouring areas, affecting colour separation, local contrast, and apparent sharpness.

For grading, this means an exposure change can alter more than brightness. It moves the image through the stock's response and changes the densities handed to the next stage.

### Development tuning

The collapsed **Tuning** group above **Output encoding** contains two development-contrast controls:

| Control | Applies to | Range | Default |
| --- | --- | --- | --- |
| **Film gamma factor** | Capture-film development on every route | 0.05–4.0 | 1.0 |
| **Print gamma factor** | Print-medium development on print routes | 0.5–2.0 | 1.0 |

Values below 1 reduce development contrast; values above 1 increase it. Both sliders display 0.5–2.0; type a value to use the wider film-gamma range. Neither control is animated. Switching to a direct route disables print gamma and retains its value for when you return to printing.

This release also corrects the default print-development model and replaces the stock DIR presets, chemistry, and spatial-tail default. Existing grades can therefore change even with both gamma controls at 1.0; check established renders after updating. The DIR **Advanced** group contains the negative-film donor K, positive-film receiver K, tail scale, and tail weight controls. K values must remain positive and all consumed controls must remain finite and representable as the renderer's FP32 values. Some otherwise finite combinations cannot produce monotonic corrected density curves and are rejected before render admission with a detailed error instead of falling back to an older state.

### Scatter, halation, and diffusion

Emulsion scatter spreads light within the film. Halation models light returning through the emulsion after reflection, contributing to the coloured spread around bright features. Both act on film-layer exposure before development.

**Add halation** enables the scatter/halation stage and is on by default. Separate amount and spatial-scale controls adjust scatter and halation, with the film profile supplying the halation response. The scale controls change the spread; the amount controls change its contribution.

**Advanced Halation** exposes RGB scatter core widths, tail scales and tail weights. **Reflection Source: Profile** follows the selected film stock; **Custom** uses your saved RGB reflection strengths and first-bounce widths. Custom starts from fixed defaults, so switching from Profile can change the image immediately. Switching stocks or returning to Profile preserves the saved Custom values. Widths are in micrometres and scale with the camera film format. **Bounces** and **Bounce Decay** control the reflection spread; **Renormalize** preserves uniform exposure, while turning it off makes the reflection additive.

**Highlight Reconstruction** works independently of **Add halation**. **Highlight Boost (EV)** sets the maximum boost in stops; zero disables it. **Highlight Protection (EV)** sets the onset above a film-linear exposure of 0.184. **Highlight Boost Range** concentrates the response near the peak at zero and spreads it more broadly above the onset at one. The response uses the brightest film-linear RGB sample in the rendered frame, after exposure and before camera diffusion and spatial halation. Preview resolution can therefore affect the measured peak and the result.

Camera and print diffusion are separate stages, with Glimmerglass, Black Pro-Mist, Pro-Mist, and CineBloom families. Camera diffusion acts before film development. Print diffusion acts on the enlarger exposure before print development. Core, halo, bloom, warmth, and scale controls let you adjust the selected family's response.

Start by choosing where you want the diffusion to happen. That decision usually matters more than another small adjustment to its radius.

### Grain, format, and physical artifacts

Grain is generated in film-density space. Its appearance depends on exposure and density, particle statistics, layer structure, and the subsequent print and scan. Fine, Medium, and Coarse presets provide starting points; **Grain Amount, Size, Sharpness, Chroma, and Texture** are the main creative controls. Advanced settings expose particle area, sublayers, uniformity, dye-cloud blur, size mixtures, and micro-structure.

**Camera film format (mm)** sets the longest dimension of the simulated capture area. It is a physical length, not a stock or gauge selector: a value of 35 means a 35 mm long image area. The current range is 8–120 mm. This scale feeds grain, DIR, diffusion, and halation, so establish it before refining their appearance.

Film dust and scratches are attached to the virtual strip. Gate artifacts are attached to the gate, with weave introducing movement between the two. Keeping them separate makes their behaviour under motion more convincing. Gate weave defaults to zero.

Dust and scratches remain under refinement. You can already add enough dirt to suggest that the archive was stored in a cement mixer, but restraint tends to survive client review better.

#### Grain v2 (beta)

Grain v2 supports all 20 bundled capture profiles in the standard **Juicer**
effect. Use **Positive Direct** or **Positive Print** for **Fujifilm Velvia 100**,
**Fujifilm Provia 100F**, **Kodak Ektachrome 100** and **Kodak Kodachrome 64**.
Use **Negative Direct** or **Negative Print** for the bundled negative stocks.

Portra 160 uses its own developed density curves with a **0.0075 D trial RMS target** at a 48 µm aperture. Kodak's Print Grain Index supports the relative ordering of Ektar 100, Portra 160 and Portra 400. The strength is a bounded family estimate, with grain size and dye weights inherited from the Portra 400 model. [Portra 160 calibration and sources](Resources/grain/portra-160/NOTICE.md)

Normal Portra 800 uses its own developed density curves and a **0.011 D trial RMS target** at the same aperture, estimated from the Portra and Ultramax family comparison. [Portra 800 calibration and sources](Resources/grain/portra-800/NOTICE.md)

Portra 800 Push 1 and Push 2 use the same **0.011 D trial RMS target**. Each bank fits its own pushed development curve, so grain varies with dye density and process. [Push 1 calibration](Resources/grain/portra-800-push1/NOTICE.md) · [Push 2 calibration](Resources/grain/portra-800-push2/NOTICE.md)

In **Grain**, enable **Add grain** and switch **Model** from **Legacy** to **Grain v2 (beta)**. The starting values are **Amount 0 EV**, **Size 1 µm** and **Colour 1**. Grain v2 uses the selected 8–120 mm camera format and supports finite frame times from −1,000,000 through +1,000,000 frames, inclusive.

Grain v2 follows each positive stock's reversal density response. With the starting controls, the positive stocks have higher grain RMS at 2.0 D than at 0.25 D of net developed dye density. Velvia 100 uses a stock-specific strength fitted to Fujifilm's gross diffuse visual granularity at a 48 µm aperture. [Velvia 100 calibration and sources](Resources/grain/velvia-100/NOTICE.md)

The archived Grain Preview effect had Full-resolution failures at small film formats with Portra 400 at Amount +3 EV, Size 0.5 µm and Colour 1. Grain v2 in the standard Juicer effect passed those settings on Negative Direct and Negative Print at both 8 mm and 11.66 mm, using 3,840 × 96, 4,832 × 96 and 4,832 × 2,016 Full frames in native Windows and Linux CUDA tests. Legacy remains the default grain model.

Kodak Ultramax 400 can reach the density or spectral limit at high gain and a narrow sampling footprint. At 8 mm, Size 0.5 µm and Colour 0.35, a 4,832-pixel Full frame is admitted at Amount +2.5 EV and rejected at +3 EV on both negative routes. Reduce Amount or use a larger camera film format if Juicer reports a density or transmission range error.

Kodak Vision3 500T reaches the same spectral limit at +3 EV in that 4,832-pixel case and renders at +2.5 EV. On a 16,000-pixel Full frame with the same Format, Size and Colour, Vision3 250D and Vision3 500T both reach the spectral limit at +3 EV. The tested recovery settings for that frame are +2.5 EV for 250D and +2 EV for 500T.

At 8 mm and Size 0.5 µm on a 16,000-pixel Full frame, Vision3 200T reaches the spectral limit at +3 EV and Colour 0.35. It renders at +2.75 EV with those controls.

On a 16,000-pixel Full frame at 8 mm, Size 0.5 µm and Colour 0, Kodak Portra 800 Push 1 reaches the spectral limit at Amount +3 EV on both Negative Direct and Negative Print. Reducing Amount to +2.75 EV recovers the render with the other settings held fixed.

At 8 mm and Size 0.5 µm, Kodak Ektachrome 100 reaches the CMY projection limit at Amount +3 EV on 4,832- and 16,000-pixel Full frames. Amount +2.25 EV recovers the fixed frame at Colour 0, 0.35 and 1 on both positive routes.

At 8 mm and Size 0.5 µm, Kodachrome 64 reaches a projection or spectral
limit at Amount +3 EV on 4,832- and 16,000-pixel Full frames. The tested
recovery amounts ranged from +2.50 to +2.75 EV across those widths and
Colour 0, 0.35 and 1 on both positive routes.

At 8 mm and Size 0.5 µm, Velvia 100 reaches a projection or spectral limit
at Amount +3 EV on 4,832- and 16,000-pixel Full frames. Tested recovery
amounts ranged from +2.20 to +2.45 EV across those widths and Colour 0, 0.35
and 1 on both positive routes.

Resolve thumbnails explicitly flagged by the host render the film look and any enabled dust and scratches with Grain v2 suppressed. Timeline and proxy frames retain the selected grain, including at the same small dimensions.

On 19 November 2026, the owner tested and accepted the Windows flagged-thumbnail package at [`4e7f533`](https://github.com/oldandangry/Film-Juicer/commit/4e7f533d2bf649d629e8dd1ca1a2a70391f213d6) in DaVinci Resolve. The individual flag, thumbnail-size and timeline recovery cases come from staged OFX tests. Later wide-proxy behavior was checked with staged OFX and linked OFX/CUDA tests and awaits its own Resolve assessment. [Build and project migration instructions](docs/building.md#grain-v2-banks)

### The enlarger and print medium

The enlarger combines its illuminant with spektrafilm's Custom dichroic filter model. **Enlarger Y/M/C offsets** are expressed in Kodak CC units around the neutral calibration for the selected combination. At zero, the calibration's filtration is still in place.

**Print exposure (×)** multiplies the light reaching the paper after balancing. Use 1× for the baseline or 2× for twice the light. **Print preflash** adds a uniform exposure before print development, changing the response most noticeably where the image contributes little exposure. **Balance print for camera EV** includes the effective camera offset when selecting the developed grey reference.

**Preflash Y/M/C offsets** start from the same neutral calibration as the
enlarger and adjust the flash light independently. Positive Y, M and C reduce
blue, green and red light, respectively. The offsets change both color and
energy. Use **Print preflash** to adjust the amount. The offsets stay editable
when the amount is zero, and renders sample the amount and active offsets at
the requested frame.

Portra 400 printed on Portra Endura under TH-KG3 starts at
`[0, 51.8405, 51.2543]` CC in cyan, magenta, yellow order. An Enlarger C offset
of +12 gives a main light of `[12, 51.8405, 51.2543]` CC. Preflash Y/M/C offsets
of −3, +5 and +10 give the flash light `[10, 56.8405, 48.2543]` CC. Resetting the
three preflash offsets returns the flash to neutral while the main cyan offset
still applies to the image exposure.

The selected print medium then develops that exposure according to its own response. Here is Kodak Ektacolor Edge:

<p align="center">
  <img src="Resources/readme/kodak_ektacolor_edge_spektrafilm_with_spectral_density.svg" alt="Ektacolor Edge print profile showing spectral sensitivity, characteristic curves, and spectral density" width="100%">
</p>

The panels describe the same properties as the Portra figure, but for the receiving material. Together, the two profiles describe both sides of the printing process. There is an appealingly stupid amount of work involved in recreating the act of shining a lamp through a negative. At least you can turn the room lights on.

### Scanning and finishing

The scanner calculates the colour of the developed film or print under its viewing illuminant, converts it through CIE XYZ, and returns RGB in the selected output space. CUDA integrates the prepared 81-wavelength spectra for each developed pixel.

**Scanner black correction** and **Scanner white correction** set the route's black/white normalisation. Print routes can also add **Glare**, which introduces veiling light at the scan stage. **Scanner lens blur** and **Scanner unsharp mask** provide final softness and sharpening before output encoding.

These controls are useful for finishing the scan. If you are trying to change how the film was exposed or how the print was balanced, return to those earlier stages first.

## Included stocks

### Capture film — 20 profiles

- Fujifilm C200, Pro 400H, Provia 100F, Velvia 100, and X-Tra 400.
- Kodak Ektachrome 100, Ektar 100, Gold 200, Kodachrome 64, Ultramax 400, and Verita 200D.
- Kodak Portra 160, 400, and 800, plus separate Portra 800 Push 1 and Push 2 profiles.
- Kodak Vision3 50D, 200T, 250D, and 500T.

### Print media — 8 profiles

- Fujifilm Crystal Archive Type II.
- Kodak Vision 2383 and Vision Premier 2393.
- Kodak Ektacolor Edge.
- Kodak Professional Endura Premier, Portra Endura, Supra Endura, and Ultra Endura.

The profiles inherit spektrafilm's measurements, fitted models, and reference conditions. They give each stock a defined response within the simulation. Real rolls, processing lines, paper batches, and scanners vary, so a stock name cannot promise an exact match to every physical example. Use the profiles as photographic materials to work with, and judge the resulting image in the context of your grade.

## Performance

Spectral calculations, spatial DIR, grain, diffusion, halation, and scanner finishing all contribute to render time. Resolution and the spatial extent of an effect matter too, so there is no single useful frame-rate claim for every combination.

The v1.1 series reduces grain memory use and accelerates the scanner and halation CUDA paths. Actual gains still depend on the selected route, resolution, and enabled spatial effects.

For interactive work, establish the stock, route, exposure, and print balance first, then add the spatial effects you need. Judge grain and other small-scale detail at the intended output resolution; a reduced preview cannot show exactly how those features will resolve in the final image.

The GPU will suffer according to your ambitions.

## Building from source

Open the repository folder directly in Visual Studio and select a shared CMake
preset. The shared build uses Ninja, Rust/Cargo 1.98.1 (pinned in
[`rust-toolchain.toml`](rust-toolchain.toml)), C++20, CUDA C++20, and CUDA Toolkit
13.2. CMake owns the two-crate Rust workspace build and links the
`film-juicer-plugin` static library into the OFX module. See the
[building guide](docs/building.md) for setup and the
[ownership and maintenance map](CONTRIBUTING.md#ownership-and-maintenance-map)
for the Rust model/host and native CUDA boundaries.

| Preset | Host compiler | Configuration |
| --- | --- | --- |
| `windows-clang-debug` | ClangCL + NVCC/MSVC | Optimised Debug with ThinLTO |
| `windows-clang-release` | ClangCL + NVCC/MSVC | Release with ThinLTO |
| `linux-debug` | GCC 13 + NVCC/GCC | Optimised Debug |
| `linux-release` | GCC 13 + NVCC/GCC | Release |

The Windows presets are **windows-clang-debug** and
**windows-clang-release**, using ClangCl from Visual Studio 2026, CUDA Toolkit
13.2, and C++20 for both host and CUDA code. MSVC and the Windows SDK
remain required for the Windows ABI and as NVCC's host toolchain. The build uses
the vendored OpenFX 1.4 C headers, including the Resolve CUDA extensions, and
the vendored JSON headers for native tests. A sibling SDK checkout and Eigen
are unnecessary. [OpenFX vendor inventory](third_party/ofxs/README.md)

From a configured developer environment, run:

```powershell
cmake --preset windows-clang-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset windows-clang-release --target bundle-archive
```

Find the Release bundle, compressed archive and `BUILD-INFO.txt` together
in `out/stage/<preset>/candidate/`. The file identifies the build and its
hashes. Release tests use that same bundle. For Debug, replace `release`
with `debug` and look in `out/stage/<preset>/diagnostic/`.

On Linux or WSL, use the corresponding Linux preset:

```sh
cmake --preset linux-release -DBUILD_TESTING=OFF -DJUICER_BUILD_BENCHMARKS=OFF
cmake --build --preset linux-release --target bundle-archive
```

The shared Linux presets use `/usr/bin/g++-13` and leave the CUDA installation
path machine-independent. See the [building guide](docs/building.md) for CUDA
13.2 setup, including `CUDACXX` and `CUDAToolkit_ROOT`. WSL and native Linux
should use separate checkouts or build caches. The stage folders sit under the
configured install prefix, which defaults to `out/stage/<preset>/`.

The maintained public CMake/CTest suite, Python 3.13 setup, host/GPU labels,
fixture boundaries, and exact test commands are documented in
[tests/README.md](tests/README.md). Enable test targets with `-DBUILD_TESTING=ON`.
The default plug-in build keeps testing off and excludes Rust test metadata.
Follow the [contributor checks](CONTRIBUTING.md#required-checks) for qualification
on `testing`.

## Project status

Film-Juicer is under active development. Changes to the photographic model and its implementation can change existing renders, so treat version changes as something to check against your grade.

The aim is to bring the photographic model into Resolve with native CUDA rendering and controls suited to grading. Film-Juicer does not reproduce every option in the Python reference application, and its grain and artifact controls have their own implementation. The shared model is the foundation; the two applications should not be assumed to produce identical results under every setting.

More features from spektrafilm may be added as the plug-in develops. Metal support is planned, but there is no timeline yet.

## Credits and licence

**Andrea Volpato** created [spektrafilm](https://github.com/andreavolpato/spektrafilm), whose photographic model, profiles, and reference implementation make Film-Juicer possible. The reconstruction methods also draw on the work of **Johannes Hanika (Hanatos)** and **Ian Mallett and Cem Yuksel**.

The profile figures above are Film-Juicer visualisations of spektrafilm data. If the plug-in is useful to you, please visit and support the original project. A considerable amount of the work you are benefiting from happened there.

The Athanor 2027 table by Paulo Cunha Martins - Alchemy Color is distributed unchanged under [CC BY-SA 4.0](Resources/luts/spectral_upsampling/ATHANOR-NOTICE.md).

Film-Juicer software is licensed under **GPL-3.0-only**; see [LICENSE](LICENSE). Spektrafilm software is licensed under GPLv3. Spektrafilm profiles, LUTs, and their direct derivatives are separately licensed under **CC BY-SA 4.0**, with their upstream attribution and modification notices retained. See the [spektrafilm asset licence](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt).

The Film-Juicer name, banners, icon and photographs are not covered by the GPL. Unmodified copies may keep them. A modified version that you distribute needs its own name and artwork; see [name and artwork](NAME-AND-ARTWORK.md).

Other third-party components retain their respective licences and copyright notices. Product and company names identify the materials and models being referenced; Film-Juicer is not affiliated with or endorsed by their manufacturers or rights holders.

## Further reading

- [spektrafilm](https://github.com/andreavolpato/spektrafilm) — the reference implementation and photographic model.
- [Mallett and Yuksel — Spectral Primary Decomposition for Rendering with sRGB Reflectance](https://diglib.eg.org/items/bbffa865-e99c-4c1f-bd33-70102dc8af78).
- Giorgianni and Madden — *Digital Color Management*, 2nd edition.
- Hunt — *The Reproduction of Colour*, 6th edition.
