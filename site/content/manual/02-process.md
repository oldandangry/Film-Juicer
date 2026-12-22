+++
title = "The photographic process"
lede = "The order matters. Camera diffusion spreads exposure before film development; scanner blur acts on the developed image near the end."
+++

Light is sampled at {{wavelength_count}} wavelengths, from {{wavelength_low}} to {{wavelength_high}} nm. The model uses the stock's spectral sensitivity to calculate exposure, develops that exposure into dye density, and calculates how light passes through the resulting material. LUTs accelerate parts of the process, including spectral reconstruction and scanning.

Grain becomes part of the film density and is carried through printing and scanning. Operations that seem to soften or texture the same image can therefore give different results, depending on where they act.

## Spectral exposure

RGB gives us three values. Photographic layers respond to a range of wavelengths, so the model needs a spectral representation of the incoming light before it can expose them.

**Spectral upsampling** chooses the reconstruction. **Hanatos**, the default, uses the precomputed Hanatos 2025 spectral reconstruction LUT. **Arctic** and **Athanor** use the Arctic 2026 beta04 and Athanor 2027 reflectance reconstruction LUTs, with the same D65 projection and film sensitivity integration. The default-on **Input gamut compression** control applies to these TC reconstruction methods. **Mallett** instead uses the Mallett 2019 set of spectral basis functions defined for linear sRGB and does not use TC input compression. That sRGB basis makes Mallett a more constrained model for wide-gamut colours; Hanatos is the starting point for those workflows.

```note
title = "Reconstruction"
observation = "Many different spectra produce the same three RGB values, so no method can recover the original scene spectrum."
consequence = "Reconstruction supplies a plausible spectrum for the film model to work with. Its assumptions are part of the result."
status = "Unrecoverable. Choose a method, not a truth."
```

```exhibit
caption = "One frame through each reconstruction. The crop shows the same region at 100 %."
switch = "Spectral upsampling"
renders = "spectral-upsampling"
```

The selected stock's spectral sensitivities determine the exposure of the red-, green- and blue-sensitive layers. Camera UV/IR filtration modifies that sensitivity, while the exposure controls set how much light reaches the model.

### Controls at this stage

| Control | Default | Note |
| --- | --- | --- |
| Spectral upsampling | Hanatos | Starting point for wide-gamut work |
| Input gamut compression | On | TC methods only; not Mallett |
| Camera auto exposure | On | Turn off to set exposure by hand |

## Profiles and development

A stock profile describes several stages of photographic behaviour. Each [specimen sheet](../stocks/index.html) plots one profile in three charts:

- **Spectral sensitivity** describes how each layer responds across the wavelength range.
- **Characteristic curves** relate exposure to developed density, including the toe, contrast and shoulder.
- **Spectral dye density** describes how the developed material absorbs light at different wavelengths.

The density chart shows the cyan, magenta and yellow contributions (**C**, **M**, **Y**), the processed unexposed material (**Min**) and a neutral midscale reference (**Mid**). Min and Mid are reference spectra, not two extra dye layers. The chart keeps the negative dye contributions of the profile's masking-coupler model and leaves missing samples blank. The characteristic curves are the stored curves, not a reconstruction of the separate fitted layer model. The [Kodak Portra 800](../stocks/kodak_portra_800.html) data makes the distinction easier to see.

During development, layer exposures become dye densities. **DIR**, short for developer-inhibitor-releasing couplers, models how development in one layer inhibits development within that layer and in the others. Negative stocks use a saturating donor response; positive stocks apply a saturating receiver response after the spatial contributions have arrived. The spatial component mixes a core and an optional tail across neighbouring areas, affecting colour separation, local contrast and apparent sharpness.

For grading, this means an exposure change can alter more than brightness. It moves the image through the stock's response and changes the densities handed to the next stage.

### Development tuning

The collapsed **Tuning** group above **Output encoding** holds two development-contrast controls:

| Control | Applies to | Range | Default |
| --- | --- | --- | --- |
| Film gamma factor | Capture-film development on every route | 0.05–4.0 | 1.0 |
| Print gamma factor | Print-medium development on print routes | 0.5–2.0 | 1.0 |

Values below 1 reduce development contrast; values above 1 increase it. Both sliders show 0.5–2.0; type a value to use the wider film-gamma range. Neither control is animated. Switching to a direct route disables print gamma and keeps its value for when you return to printing.

The DIR **Advanced** group holds the negative-film donor K, positive-film receiver K, tail scale and tail weight. K values must stay positive, and every control the renderer uses must stay finite and representable as an FP32 value. Some otherwise finite combinations cannot produce monotonic corrected density curves; they are rejected before rendering with a detailed error, rather than falling back to an older state.

## Scatter, halation and diffusion

Emulsion scatter spreads light within the film. Halation models light returning through the emulsion after reflection, which adds the coloured spread around bright features. Both act on film-layer exposure before development.

**Add halation** enables the scatter and halation stage and is on by default. Separate amount and spatial-scale controls adjust scatter and halation, with the film profile supplying the halation response. The scale controls change the spread; the amount controls change its contribution.

**Advanced Halation** exposes RGB scatter core widths, tail scales and tail weights. With **Reflection Source** set to **Profile**, reflection follows the selected film stock; **Custom** uses your saved RGB reflection strengths and first-bounce widths. Custom starts from fixed defaults, so switching from Profile can change the image immediately. Switching stocks or returning to Profile keeps the saved Custom values. Widths are in micrometres and scale with the camera film format. **Bounces** and **Bounce Decay** control the reflection spread; **Renormalize** preserves uniform exposure, while turning it off makes the reflection additive.

**Highlight Reconstruction** works independently of **Add halation**. **Highlight Boost (EV)** sets the maximum boost in stops; zero disables it. **Highlight Protection (EV)** sets the onset above a film-linear exposure of 0.184. **Highlight Boost Range** concentrates the response near the peak at zero and spreads it more broadly above the onset at one. The response uses the brightest film-linear RGB sample in the rendered frame, after exposure and before camera diffusion and spatial halation, so preview resolution can affect the measured peak and the result.

Camera and print diffusion are separate stages, each with Glimmerglass, Black Pro-Mist, Pro-Mist and CineBloom families. Camera diffusion acts before film development; print diffusion acts on the enlarger exposure before print development. Core, halo, bloom, warmth and scale controls adjust the selected family's response.

Start by choosing where you want the diffusion to happen. That decision usually matters more than another small adjustment to its radius.

## Grain, format and physical artifacts

Grain is generated in film-density space. Its appearance depends on exposure and density, particle statistics, layer structure and the print and scan that follow. Fine, Medium and Coarse presets provide starting points; **Grain Amount (EV)**, **Grain Size (px)**, **Grain Sharpness**, **Grain Chroma** and **Grain Texture** are the main creative controls. Advanced settings expose particle area, sublayers, uniformity, dye-cloud blur, size mixtures and micro-structure.

**Camera film format (mm)** sets the longest dimension of the simulated capture area. It is a physical length, not a stock or gauge selector: 35 means a 35 mm long image area. The range is 8–120 mm. This scale feeds grain, DIR, diffusion and halation, so set it before refining their appearance.

Film dust and scratches are attached to the virtual strip. Gate artifacts are attached to the gate, with weave moving the two against each other. Keeping them separate makes their behaviour under motion more convincing. Gate weave defaults to zero.

Dust and scratches remain under refinement. You can already add enough dirt to suggest that the archive was stored in a cement mixer, but restraint tends to survive client review better.

### Grain v2 (beta)

Grain v2 supports all 20 bundled capture profiles in the standard **Juicer** effect. Use **Positive direct scan** or **Positive print scan** for [Fujifilm Velvia 100](../stocks/fujifilm_velvia_100.html), [Fujifilm Provia 100F](../stocks/fujifilm_provia_100f.html), [Kodak Ektachrome 100](../stocks/kodak_ektachrome_100.html) and [Kodak Kodachrome 64](../stocks/kodak_kodachrome_64.html), and **Negative direct scan** or **Negative print scan** for the bundled negative stocks.

In **Grain**, enable **Add grain** and switch **Model** from **Legacy** to **Grain v2 (beta)**. The starting values are **Amount (EV)** 0, **Size (µm)** 1 and **Colour** 1. Grain v2 uses the selected 8–120 mm camera format and supports finite frame times from −1,000,000 to +1,000,000 frames, inclusive. Legacy remains the default grain model.

Each grain bank's notice gives its calibration settings and sources:

- [Portra 160](../stocks/kodak_portra_160.html) uses its own developed density curves with a **0.0075 D trial RMS target** at a 48 µm aperture. Kodak's Print Grain Index supports the relative ordering of Ektar 100, Portra 160 and Portra 400. The strength is a bounded family estimate, with grain size and dye weights inherited from the Portra 400 model. [Calibration notice]({{repository_files}}Resources/grain/portra-160/NOTICE.md)
- Normal [Portra 800](../stocks/kodak_portra_800.html) uses its own developed density curves and a **0.011 D trial RMS target** at the same aperture, estimated from the Portra and Ultramax family comparison. [Calibration notice]({{repository_files}}Resources/grain/portra-800/NOTICE.md)
- Portra 800 Push 1 and Push 2 use the same **0.011 D trial RMS target**. Each bank fits its own pushed development curve, so grain varies with dye density and process. [Push 1 notice]({{repository_files}}Resources/grain/portra-800-push1/NOTICE.md) · [Push 2 notice]({{repository_files}}Resources/grain/portra-800-push2/NOTICE.md)
- Velvia 100 uses a stock-specific strength fitted to Fujifilm's gross diffuse visual granularity at a 48 µm aperture. [Calibration notice]({{repository_files}}Resources/grain/velvia-100/NOTICE.md)

Grain v2 follows each positive stock's reversal density response. With the starting controls, the positive stocks have higher grain RMS at 2.0 D than at 0.25 D of net developed dye density.

At high gain and a narrow sampling footprint, a stock can reach the density, spectral or projection limit of the model, and Juicer then reports a range error instead of rendering. The table lists the tested cases, all at an 8 mm camera format and Size 0.5 µm on Full frames, with the routes where the test record names them. Reduce **Amount (EV)** or use a larger camera film format if Juicer reports a density or transmission range error.

| Stock | Frame width | Colour | Routes | Limit | Stopped at | Renders at |
| --- | --- | --- | --- | --- | --- | --- |
| Kodak Ultramax 400 | 4,832 px | 0.35 | Both negative | Density or spectral | +3 EV | +2.5 EV |
| Kodak Vision3 500T | 4,832 px | 0.35 | Not recorded | Spectral | +3 EV | +2.5 EV |
| Kodak Vision3 250D | 16,000 px | 0.35 | Not recorded | Spectral | +3 EV | +2.5 EV |
| Kodak Vision3 500T | 16,000 px | 0.35 | Not recorded | Spectral | +3 EV | +2 EV |
| Kodak Vision3 200T | 16,000 px | 0.35 | Not recorded | Spectral | +3 EV | +2.75 EV |
| Kodak Portra 800 Push 1 | 16,000 px | 0 | Both negative | Spectral | +3 EV | +2.75 EV |
| Kodak Ektachrome 100 | 4,832 and 16,000 px | 0, 0.35 and 1 | Both positive | CMY projection | +3 EV | +2.25 EV |
| Kodak Kodachrome 64 | 4,832 and 16,000 px | 0, 0.35 and 1 | Both positive | Projection or spectral | +3 EV | +2.50 to +2.75 EV |
| Fujifilm Velvia 100 | 4,832 and 16,000 px | 0, 0.35 and 1 | Both positive | Projection or spectral | +3 EV | +2.20 to +2.45 EV |

The archived Grain Preview effect failed at Full resolution on small film formats with Portra 400 at Amount +3 EV, Size 0.5 µm and Colour 1. Grain v2 in the standard Juicer effect passed those settings on Negative direct scan and Negative print scan at 8 mm and 11.66 mm, on 3,840 × 96, 4,832 × 96 and 4,832 × 2,016 Full frames in native Windows and Linux CUDA tests.

Resolve thumbnails that the host explicitly flags render the film look and any enabled dust and scratches with Grain v2 suppressed. Timeline and proxy frames keep the selected grain, including at the same small dimensions. The owner tested and accepted the Windows flagged-thumbnail package in DaVinci Resolve on 19 November 2026, at [`4e7f533`]({{repository_url}}/commit/4e7f533d2bf649d629e8dd1ca1a2a70391f213d6). The individual flag, thumbnail-size and timeline recovery cases come from staged OFX tests. Later wide-proxy behaviour was checked with staged OFX and linked OFX/CUDA tests and awaits its own Resolve assessment. The [building guide]({{repository_files}}docs/building.md#grain-v2-banks) covers building the grain banks and migrating projects.

## Enlarger and print medium

The enlarger combines its illuminant with spektrafilm's Custom dichroic filter model. **Enlarger Y offset**, **Enlarger M offset** and **Enlarger C offset** are in Kodak CC units around the neutral calibration for the selected combination. At zero, the calibration's filtration is still in place.

**Print exposure** is a multiplier: 1.0 is the baseline and 2.0 doubles the exposure. It differs from the camera's exposure compensation, which is in stops. **Print preflash** adds a uniform exposure before print development, changing the response most where the image contributes little exposure. **Print exposure compensation** uses a simulated mid-grey reference to compensate for the camera exposure adjustment when calculating print exposure.

The selected print medium then develops that exposure according to its own response. Its [specimen sheet](../stocks/kodak_ektacolor_edge.html) plots the same three properties as a capture film's, for the receiving material; together, the two profiles describe both sides of the printing process. There is an appealingly stupid amount of work involved in recreating the act of shining a lamp through a negative. At least you can turn the room lights on.

## Scanning and finishing

The scanner calculates the colour of the developed film or print under its viewing illuminant, converts it through CIE XYZ, and returns RGB in the selected output space. CUDA integrates the prepared {{wavelength_count}}-wavelength spectra for each developed pixel.

**Scanner black correction** and **Scanner white correction** set the route's black and white normalisation. Print routes can also add **Glare**, which introduces veiling light at the scan stage. **Scanner lens blur** and **Scanner unsharp mask** provide the final softness and sharpening before output encoding.

These controls finish the scan. If you are trying to change how the film was exposed or how the print was balanced, return to those earlier stages first.
