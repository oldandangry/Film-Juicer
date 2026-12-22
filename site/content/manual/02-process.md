+++
title = "The photographic process"
lede = "What Film-Juicer does to an image, in order: exposure, development, printing and scanning."
+++

Film-Juicer works with the spectrum of light, at {{wavelength_count}} wavelengths from {{wavelength_low}} to {{wavelength_high}} nm. It exposes the film using the stock's own sensitivity, develops that exposure into dye, and calculates how light passes through the result.

Each stage acts on the one before, so similar controls can look different depending on where they work. Camera diffusion softens the light before the film is developed. Scanner blur softens the finished image. Grain is part of the film, so it is printed and scanned along with the picture.

## Spectral exposure

An RGB image has three values for each pixel, but film responds to the whole spectrum. Film-Juicer therefore has to estimate a spectrum for each colour before it can expose the film. **Spectral upsampling** sets how.

**Hanatos** is the default and a good starting point, especially for wide-gamut footage. **Arctic** and **Athanor** are alternatives that work in a similar way with different data. **Mallett** is built on the sRGB primaries, so it is less suited to wide-gamut colours. **Input gamut compression** is on by default and applies to every method except Mallett.

```note
title = "Reconstruction"
text = "Many different spectra give the same RGB values, so the original one cannot be recovered. Each method makes a different estimate, which is why they give slightly different colours."
```

```exhibit
caption = "The same frame with each spectral upsampling method, and a 100% crop."
switch = "Spectral upsampling"
renders = "spectral-upsampling"
```

**Exposure Compensation Ev** and **Camera auto exposure** set how much light reaches the film.

## Profiles and development

A stock profile describes several stages of photographic behaviour. Each [specimen sheet](../stocks/index.html) plots one profile in three charts:

- **Spectral sensitivity** describes how each layer responds across the wavelength range.
- **Characteristic curves** relate exposure to developed density, including the toe, contrast and shoulder.
- **Spectral dye density** describes how the developed material absorbs light at different wavelengths.

The dye density chart shows the cyan, magenta and yellow dyes (**C**, **M**, **Y**), the unexposed film after processing (**Min**) and a neutral mid-tone (**Mid**).

During development, exposure becomes dye density. As one layer of the film develops, it also holds back development in itself and in the other layers. The chemicals responsible are called **DIR** couplers (developer-inhibitor-releasing). The effect spreads slightly into neighbouring areas of the image, and it changes colour separation, local contrast and apparent sharpness.

An exposure change therefore alters more than brightness. It moves the image along the stock's curves, so contrast and colour change too.

### Development tuning

The **Tuning** group, after **Print**, adjusts the contrast of development:

| Control | What it changes | Range | Default |
| --- | --- | --- | --- |
| Film gamma factor | Contrast of the film | 0.05 to 4.0 | 1.0 |
| Print gamma factor | Contrast of the print | 0.5 to 2.0 | 1.0 |
| Shadow comp | Opens the print's shadows (right) or deepens them (left) | −1.0 to 1.0 | 0 |
| Highlight comp | Darkens the print's highlights (right) or brightens them (left) | −1.0 to 1.0 | 0 |

Gamma values below 1 reduce contrast, and values above 1 increase it. The film slider stops at 0.5 and 2.0, but you can type a value outside that range. Shadow comp and Highlight comp leave the mid-tones where they are. None of these controls can be animated.

The **Advanced** group under **DIR couplers** sets how the effect levels off and how far it spreads. **Langmuir donor K** applies to negative films and **Langmuir receiver K** to reversal (slide) films. **Diffusion tail** and **Diffusion tail weight** control the wider part of the spread. Some extreme combinations do not give a usable density curve. Juicer then shows an error instead of rendering.

## Scatter, halation and diffusion

Emulsion scatter spreads light within the film. Halation models light returning through the emulsion after reflection, which adds the coloured spread around bright features. Both act on film-layer exposure before development.

**Add halation** enables the scatter and halation stage and is on by default. Separate amount and spatial-scale controls adjust scatter and halation, with the film profile supplying the halation response. The scale controls change the spread; the amount controls change its contribution.

**Advanced Halation** exposes RGB scatter core widths, tail scales and tail weights. With **Reflection Source** set to **Profile**, reflection follows the selected film stock; **Custom** uses your saved RGB reflection strengths and first-bounce widths. Custom starts from fixed defaults, so switching from Profile can change the image immediately. Switching stocks or returning to Profile keeps the saved Custom values. Widths are in micrometres and scale with the camera film format. **Bounces** and **Bounce Decay** control the reflection spread; **Renormalize** preserves uniform exposure, while turning it off makes the reflection additive.

**Highlight Reconstruction** boosts the brightest parts of the image before diffusion and halation. It works even when **Add halation** is off. **Highlight Boost (EV)** sets the largest boost in stops, and zero turns it off. **Highlight Protection (EV)** sets how many stops above mid-grey the boost begins. With **Highlight Boost Range** at 0, the boost stays close to the brightest point. At 1, it reaches further down. The boost is measured from the brightest pixel in the frame, so a low-resolution preview can differ slightly from the final render.

Camera and print diffusion are separate stages, each with Glimmerglass, Black Pro-Mist, Pro-Mist and CineBloom families. Camera diffusion acts before film development; print diffusion acts on the enlarger exposure before print development. Core, halo, bloom, warmth and scale controls adjust the selected family's response.

Decide first whether the diffusion belongs on the camera or on the print. That choice usually matters more than small changes to its size.

## Grain, format and physical artifacts

Grain is part of the film's density, so it varies with exposure and is printed and scanned with the picture. It is off by default. Turn on **Add grain** to use it.

The default model is **Legacy**. Start from a **Grain Preset** (Fine, Medium or Coarse), then adjust **Grain Amount (EV)**, **Grain Size (px)**, **Grain Sharpness**, **Grain Chroma** and **Grain Texture**. The **Advanced** group has finer control over particle size, uniformity and clumping.

**Camera film format preset** offers common sizes such as Super 16, 35 mm and 6x7. You can also type the longest side of the image area into **Camera film format (mm)**, from 8 to 120 mm. The size affects grain, DIR, diffusion and halation, so set it before you adjust them.

Film dust and film scratches move with the film. Gate dust and gate scratches stay still while the picture moves behind them. **Gate weave** adds that movement, and is off by default. Dust and scratches are still being improved.

### Grain v2 (beta)

Grain v2 is a newer grain model with its own data for all 20 films. In **Grain**, turn on **Add grain** and change **Model** from **Legacy** to **Grain v2 (beta)**. It has three controls:

| Control | Range | Default |
| --- | --- | --- |
| Amount (EV) | −3 to +3 | 0 |
| Size (µm) | 0.5 to 4 | 1 |
| Colour | 0 to 1 | 1 |

With a small film format, a high **Amount (EV)** and a small **Size (µm)**, the grain can go beyond what the model can represent. Juicer then shows a range error instead of rendering. Lower **Amount (EV)** by up to one stop, or use a larger film format.

Resolve's thumbnails can appear without Grain v2. The timeline always shows it.

Each film's page in [Stocks](../stocks/index.html) links to the sources for its grain data.

## Printing

**Print paper** lists photographic papers and motion-picture print films. It stays the same when you change the film, so check the film's page in [Stocks](../stocks/index.html) for a suggested print.

**Enlarger Y offset**, **Enlarger M offset** and **Enlarger C offset** adjust the colour of the enlarger's light in Kodak CC units. Zero is a neutral balance calibrated for the film and paper you chose, so you only add your own correction. Expect to rebalance when you change either one.

**Print exposure** is a multiplier: 1.0 is the baseline and 2.0 doubles the exposure. It differs from the camera's exposure compensation, which is in stops. **Print preflash** adds a uniform exposure before print development, changing the response most where the image contributes little exposure. **Print exposure compensation** uses a simulated mid-grey reference to compensate for the camera exposure adjustment when calculating print exposure.

**Preflash Y offset**, **Preflash M offset** and **Preflash C offset** adjust the colour of the preflash only.

You do not need to set **Scan route**. It follows the film: negative films are printed, and reversal (slide) films are scanned directly. You can change it to experiment, for example to scan a negative without printing it.

## Scanning and finishing

The scanner calculates the colour of the developed film or print under its viewing light, and converts it to the output colour space.

**Scanner black correction** and **Scanner white correction** set the black and white points, and are off by default. **Glare** adds a little stray light to prints, and is on by default. **Scanner lens blur** and **Scanner unsharp mask** set the final softness and sharpness. Some sharpening is on by default.

Use these controls to finish the scan. To change how the film was exposed or how the print was balanced, go back to those stages.
