+++
title = "Colour management and routes"
lede = "Film-Juicer needs to know what the incoming RGB values mean, and what the next node expects back. The scan route decides which material reaches the scanner."
+++

## Colour management

Selecting the right gamut is only half of describing the incoming signal: the transfer function must also be accounted for.

The exposure model expects scene-linear light. DaVinci Intermediate and ACEScct are log encodings, and selecting DWG or ACES primaries does not decode them. In the controls, **CCTF** means *colour component transfer function*: the encoding or decoding applied to each RGB channel.

| Input color space | Decode input CCTF off | Decode input CCTF on |
| --- | --- | --- |
| DaVinci Wide Gamut | Linear DWG | No additional decoding |
| ITU-R BT.2020 | Linear BT.2020 | BT.2020 transfer-function decoding |
| ACES2065-1 | Linear ACES AP0 | No additional decoding |
| sRGB / Rec.709 | Linear sRGB/Rec.709 primaries | sRGB transfer-function decoding |

The combined **sRGB / Rec.709** label refers to their shared primaries. Its decoder uses the sRGB curve, which differs from gamma 2.4 and from the BT.709 camera encoding. Linearise other encodings in Resolve before they enter the plug-in.

## Working in DWG and DaVinci Intermediate

For a node receiving DWG/Intermediate, put a Color Space Transform before Juicer from **DaVinci Wide Gamut** with **DaVinci Intermediate** gamma to **DaVinci Wide Gamut** with **Linear** gamma. Set Juicer's input to **DaVinci Wide Gamut**, with input decoding off.

To return DWG/Intermediate, select **DaVinci Wide Gamut Intermediate** as the output and enable **Apply output CCTF**. Your downstream nodes then receive that encoding. With the checkbox off, the output uses DWG primaries with linear values instead.

The same principle applies to ACES: convert the incoming encoding and primaries to a supported linear input, then make the return transform explicit. ACEScct, for example, uses AP1 primaries, while Film-Juicer's **ACES2065-1** entry uses AP0. Both the gamut and the encoding need to match.

These conversions establish the signal format. They do not decide where the film rendering belongs in your grade, or how a downstream display transform should treat it. Check the whole chain, particularly if a display or look transform is already present.

## Output and range

The output choices are sRGB, DCI-P3, Display P3, Adobe RGB (1998), BT.2020, ProPhoto RGB, ACES2065-1, DaVinci Wide Gamut Intermediate and Rec.709. **Apply output CCTF** enables the selected space's encoding; with it off, Film-Juicer returns linear RGB in those primaries. ACES2065-1 is linear either way.

The default-on **Output gamut compression** control uses white-aware OkLch compression to bring out-of-gamut colours toward the selected output space before the final clip.

Rec.709 output uses gamma 2.4, even though the input's combined sRGB / Rec.709 entry decodes sRGB. Keep that difference in mind if you send an encoded image through the plug-in.

```note
title = "Output range"
observation = "Final RGB values are clipped to 0–1 after output encoding, or after colour conversion when encoding is off. Turning off **Apply output CCTF** does not give an unrestricted linear output."
consequence = "Values clipped here are unavailable to downstream nodes. Check the output range before relying on later highlight or gamut recovery."
```

Decoding a display-encoded image removes its transfer function; it cannot undo a tone map or recover scene information already lost upstream. For scene-based exposure work, feed Film-Juicer the image before those operations.

## Direct scan or optical print?

The route decides which developed material reaches the scanner.

| Scan route | Path |
| --- | --- |
| Negative direct scan | Negative film → scanner |
| Negative print scan | Negative film → enlarger → paper or print film → scanner |
| Positive direct scan | Positive film → scanner |
| Positive print scan | Positive film → enlarger → paper or print film → scanner |

The capture profile decides the negative or positive behaviour. Film-Juicer resolves the route to that profile while keeping your choice of direct scan or printing.

Direct scanning gives you the capture material's response through the scanner. A print route adds another material, with its own sensitivity, development response and dyes. The **Print paper** menu includes both photographic papers and motion-picture print films; the [register](../stocks/index.html) lists them.

Printing is a substantial part of the colour rendering. Light from the enlarger passes through the developed capture film and exposes the print layers. Change the capture stock, the enlarger filtration or the print medium and you change that interaction, so expect to rebalance when moving between them.
