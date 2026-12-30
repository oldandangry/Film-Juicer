# Film processing data and arithmetic

[Using the controls](../README.md#film-pushpull) · [Stock selection](../rust/film-juicer-core/src/film/processing/catalogue.rs) · [Interpolation](../rust/film-juicer-core/src/film/processing.rs) · [Development and regression checks](../rust/film-juicer-core/src/film.rs)

The core film module owns the calibration. The input is nominal lab compensation in stops, independent of the meter. Zero bypasses all stock tables. For nonzero requests, require the exact film key, polarity and matching 256-point log10 exposure grid. The same processing controls apply to Direct and Print. A change to a table is a photographic change.

## Calibration sources

The arrays adapt Andrea Volpato's [spektrafilm](https://github.com/andreavolpato/spektrafilm/tree/28bf883e1672e884307edc75852549376e13644e) profiles. The [distributed notice](../third_party/spektrafilm/README.md) and [original terms](../third_party/spektrafilm/SPEKTRAFILM_LICENSE.txt) apply to the derived data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [bundled profiles](../Resources/profiles) retain individual sources, dates and versions. No network lookup or table generation occurs at build or render time.

The [calibration directory](../rust/film-juicer-core/src/film/processing) has one file per film, named for its exact stock key. Each dye table has one row per knot on the [shared 256-point log10 exposure grid](../rust/film-juicer-core/src/film/processing/exposure_grid.rs), in ascending order. CMY denotes cyan, magenta and yellow optical density after channel minimum subtraction. Base arrays are **absolute** spectral optical density in 5 nm steps starting at 405 nm. Preserve other wavelengths, including absent samples.

The grid and prepared profile normal use binary32. All calibrated dye and minimum endpoints, slide anchors, D55 offsets and placement coefficients use binary64. Evaluation widens the fixed inputs exactly and uses binary64 until each prepared binary32 result, including the two joins described below. The native interface and CUDA continue to use binary32. Extra precision preserves the chosen estimates without increasing the evidence for their photographic accuracy.

| Film files (without `.rs`) | Origin and engineering choices |
| --- | --- |
| `kodak_portra_800` | Three-donor pull estimate and revised dual-trace +2 D55 fit. The historical +2 endpoint input had SHA-256 `2b9f60546b3616e19710bbab91291e48087a59020f26bc11ff060e8458846bd0`. |
| `kodak_portra_160`, `kodak_portra_400`, `kodak_gold_200`, `kodak_ultramax_400`, `kodak_ektar_100`, `fujifilm_c200`, `fujifilm_pro_400h`, `fujifilm_xtra_400` | Pooled dye-change estimates with a fixed spectral base. |
| `kodak_vision3_200t`, `kodak_vision3_250d`, `kodak_vision3_500t`, `kodak_vision3_50d` | VISION3 200T uses two readings of the [5213 time curves](https://www.kodak.com/content/pdfs/motion/KODAK-VISION3-200T-5213-7213-technical-information.pdf#page=3), a bounded shorter-time response, and a joint dye and minimum fit at 220 s. The clipped high red boundary assumes +0.25 D. The other VISION3 films use transfers based on their normal slopes and the donor minimum change. |
| `kodak_verita_200d` | Estimates use a per-dye transfer from 200T and the change in unexposed density. |
| `kodak_ektachrome_100`, `fujifilm_provia_100f`, `fujifilm_velvia_100` | Four anchors per stock at −1, −½, +1 and +2, with D55 offsets and push placement. Pushed Provia loses 14% of normal density span and width per stop. E100 and Velvia lose 7% each. Provia placement is better supported at +2 than at +1. |

The historical upper motion endpoint selection had SHA-256 `610d6168b31937e6b3b3b0671340ab216334482ff05b4c77d6d1f89d01b90d01`. VISION3 50D stores 71 minimum samples per endpoint, the other VISION3 films 76 and VERITA 200D 59.

### Recovering the endpoint precision

- Portra 800 uses the revised +2 knots before their original cast. For the pull, take the fitted normal N, evaluate its D55 grey g at −1.74 plus registration 1.6488354564402423 and each channel offset, and form S = N × (1 − a / (1 + b × N / g)). Use a = (0.48032120898789044, 0.5008636311872855, 0.42756598264529777) and b = 0.818569232641549. The estimate is N + 0.7779153490551723 × (S − N). Both endpoints still round to their original binary32 values. Intermediate grades can change. The other eight still films retain their pooled estimates.
- For each slide preserve the study's sampled normal and D55 pivot. Subtract each shaped anchor's own channel minima in binary64 before any rounding. Both translated reads and exact pull anchors can change. For interpolation from zero, read the original prepared profile normal.
- VISION3 50D, 250D and 500T use the fitted 200T dyes and minimum together at 220 s before rounding. Subtract the donor blank change from its exposed change, scale by recipient-to-donor normal slope, add the recipient blank change and solve for the dyes with the transferred minimum. Recompute the 280 s projection from that pair and each film's frozen normal. The 140 s transfers, 200T itself and VERITA's separate per-dye transfer retain their original precision.

## Evaluation

Write `R(a,t,b) = (1/a − 1/t)/(1/a − 1/b)`. Times are model coordinates in seconds. They are not instructions for running a lab. Over a negative interval, blend from normal N to the selected endpoint E with weight w. Preserve `N + w(E − N)` on pull and `(1 − w)N + wE` on push. Copy a full endpoint at unit weight. Negatives already encode speed.

- Still negatives use −p for pull and R(195,195 + 30p,255) for push.
- Motion negatives use R(180,180 + 30p,140) on pull and R(180,180 + 40p,220) through +1. A one-stop pull therefore samples 150 s. Above +1 use the actual binary32 +1 result A as the starting point and R(220,220 + 60(p − 1),280). Use the same weights on the supported minimum.
- The upper motion projection is F = (1 − h)N + hE with h = R(180,280,220) and E the 220 s endpoint. Keep this spectral minimum. For 50D and VERITA only, use D = F − A, z = clamp((A / max(A) − 0.20) / 0.40, 0, 1) per dye and s = z²(3 − 2z). The stored upper dye is A + (1 − s) × 0.020 × tanh(D / 0.020) + s × D/2.
- Below −1 use u = −p − 1 and the actual binary32 −1 result Y. All negatives use Y + 6u/(15 − u) × (Y − N), also for a changing minimum. At −2 that adds 3/7 of the first change. All −2 responses are extrapolations.
- Slides align adjacent anchors a,b on the original grid. With L = log10(2), sample the start at x + (p − a)L and the end at that coordinate minus (b − a)L. Clamp the reads at the ends, then blend with (p − a)/(b − a). Below −1 sample the −1 table at g + ((x − uL) − g)/(1 + 0.035u), where g is the channel D55 offset plus L. Keep the spectral base fixed. Only for pushed Provia move the final grid to x − 0.25pL. Do not shift the dyes again or change the camera link. Film gamma also acts on the translated grid.
- Restore the normal sampled channel minimum once for authored readers. Legacy sublayers split this total in proportion to the original layers at each knot. A zero sum is usable only for a zero target. Negative or nonfinite sums fail preparation. This preserves totals, without independently modelling the response of each emulsion layer.

## Maintenance and verification

Treat the decimal arrays as the canonical numerical inputs. Published curves alone cannot reconstruct a fitted dye separation. Keep the [normal sampling contract](../rust/film-juicer-core/tests/fixtures/profile/README.md), stock keys and knot order fixed. To reproduce an existing build use these files directly, retaining all digits. For a reviewed calibration revision, supply the replacement arrays at the declared precision, reproduce changed endpoint arithmetic in binary64, and round once at each specified binary32 boundary. Update the source attribution, supporting observations, uncertainty and independent reference checks together. Do not refresh an expectation from the implementation under test.

Check the compiled calibration before blending. In stock key order, hash each film's little-endian binary64 values with FNV-1a. Use pull then push for stills, shorter then longer then upper for motion with the minimum after each dye table, and the four anchors then offsets and placement for slides. FNV-1a over the little-endian stock hashes gives `0x3fff82b2277d0f81`. Widening previously rounded samples fails this check even where prepared endpoints agree.

From the repository root, run `cargo nextest run --locked -p film-juicer-core -E 'test(processing_)|test(=recipe::tests::grain_bounds_across_routes)|binary(portra_allocation)'` with the [matching Cargo directory](../tests/README.md#validation-cadence). The tests enforce all 17 stock digests and reject a changed interior knot for each stock at nonzero stops. The digests use FNV-1a over the little-endian stop, development, curve and layer identities, 768 CMY words and 81 base words for each of 413 positions. The 680 Grain v2 bounds across Direct and Print give the ordered digest `0x27a7c9b2feb65391`. Run the staged `Ofx.Gpu.FilmProcessing` test after building and auditing the same preset. These checks cover numerical compatibility. External observations are needed to assess photographic accuracy.

Film-Juicer derives the film response without development inhibitor release (DIR) from the finished curve for the chosen push or pull. It then applies inhibition using the local and surrounding exposures. An even grey exposure reproduces the finished curve, including when diffusion is enabled. Metering and print balance still use that curve.

The [reference cases](../tests/dir/reference/README.md) include 21 previously reversed steps at fractional developments. All 21 increase with the new calculation. These probes cover specific channels and intervals. Inspect colour ramps and edges in saved grades with active DIR at full resolution.
