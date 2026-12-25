# Film processing data and arithmetic

[Using the controls](../README.md#film-pushpull) · [Stock selection](../rust/film-juicer-core/src/film/processing/catalogue.rs) · [Interpolation](../rust/film-juicer-core/src/film/processing.rs) · [Development and regression checks](../rust/film-juicer-core/src/film.rs)

The core film module owns the calibration. The input is nominal lab compensation in stops, independent of the meter. Zero bypasses all stock tables. For nonzero requests, require the exact film key, polarity and matching 256-point log10 exposure grid. The same processing controls apply to Direct and Print. A change to a table is a photographic change.

## Calibration sources

The arrays adapt Andrea Volpato's [spektrafilm](https://github.com/andreavolpato/spektrafilm/tree/28bf883e1672e884307edc75852549376e13644e) profiles. The [distributed notice](../third_party/spektrafilm/README.md) and [original terms](../third_party/spektrafilm/SPEKTRAFILM_LICENSE.txt) apply to the derived data under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [bundled profiles](../Resources/profiles) retain individual sources, dates and versions. No network lookup or table generation occurs at build or render time.

The following are calibration inputs, with one row per exposure knot in ascending order. CMY denotes cyan, magenta and yellow optical density after subtracting the normal sampled minimum of each channel. Base arrays are **absolute** spectral optical density in 5 nm steps starting at 405 nm. Preserve other wavelengths, including absent samples. The axis and slide anchors use binary32. Preserve each declared type, including the binary64 motion endpoints.

| Data under `rust/film-juicer-core/src/film/processing/` | Origin and engineering choices |
| --- | --- |
| `portra_800.rs` | Kodak Portra 800 +2 D55 fitted response, revised dual-trace fit. The endpoint source table had SHA-256 `2b9f60546b3616e19710bbab91291e48087a59020f26bc11ff060e8458846bd0`. Preserve the binary32 samples. |
| `development_data.rs` | Three-donor estimate for Portra 800 pull. VISION3 200T uses two readings of the [5213 time curves](https://www.kodak.com/content/pdfs/motion/KODAK-VISION3-200T-5213-7213-technical-information.pdf#page=3), a bounded shorter-time response, and a joint dye and minimum fit at 220 s. The clipped high red boundary assumes +0.25 D. The other VISION3 films use transfers based on their normal slopes and the donor minimum change. |
| `catalogue_data.rs` | Portra 160/400, Gold 200, UltraMax 400, Ektar 100, C200, Pro 400H and Superia X-Tra 400 use pooled dye changes and a fixed spectral base. VERITA 200D uses a per-dye transfer from 200T and the change in unexposed density. These are estimates, including both consumer Fujifilm stocks. |
| `upper_and_reversal.rs` | Upper motion estimates and four slide anchors per stock at −1, −½, +1 and +2. The upper endpoint selection had SHA-256 `610d6168b31937e6b3b3b0671340ab216334482ff05b4c77d6d1f89d01b90d01`. Pushed Provia loses 14% of normal density span and width per stop. E100 and Velvia lose 7% each. Provia placement is better supported at +2 than at +1. |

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

Verify SHA-256 on LF source bytes. From the repository root, run `cargo nextest run --locked -p film-juicer-core -E 'test(processing_)|binary(portra_allocation)'` with the [matching Cargo directory](../tests/README.md#validation-cadence). The stock digests use FNV-1a over the little-endian stop, development, curve and layer identities, 768 CMY words and 81 base words for each of 413 positions. Both routes also check Grain v2 bounds. Run the staged `Ofx.Gpu.FilmProcessing` test after building and auditing the same preset. A matching digest verifies numerical compatibility. Only external observations can test photographic accuracy.

| Source | SHA-256 |
| --- | --- |
| `catalogue_data.rs` | `344114433b9a4b13beccb255b8d8111290ec5d29ed7d9b1f8afdaa4b32815950` |
| `development_data.rs` | `9e41df5f9302bc5b91eb2e2ef8a472d8c1c1b86a9f26b703240b684756f01d8e` |
| `portra_800.rs` | `95b0ecb97a193bc9008a3e3eb74137e396074ac626d558341e1ec3ef4317ef30` |
| `upper_and_reversal.rs` | `e3b3c892a6ad883e2fb9c2034b5b847c6de6f298de548b7b6d78b26b6bc792c3` |
