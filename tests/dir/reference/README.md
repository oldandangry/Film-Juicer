# DIR reference inputs

The [Python calculation](../../../scripts/generate-dir-reference.py) takes the
finished film after development. It is an independent test of the photographic
math. The plug-in does not load it or these records.

## Reproduce the inputs

The key in `curves.json` is (`stock`, `stops`). A stock is a profile stem in
[Resources/profiles](../../../Resources/profiles). Stops are binary64 EV,
written as 16 lowercase hex digits. All bit strings put the most significant
digit first. The axis has 256 binary32 log10 exposure words. The 768
`normalized` words are binary32 optical density above the minimum, in
exposure-major CMY order. Each word has eight hex digits. The three
columns correspond to the red, green and blue layers. `positive` selects
slide film.

1. For the 20 stocks in sorted order, use positive zero stops and read
   `axis`, `normalized` and `polarity` from the `profiles` map of the
   [native development capture](../../../rust/film-juicer-core/tests/fixtures/film/development/development-shared-schema.json).
   Its [manifest](../../../rust/film-juicer-core/tests/fixtures/film/development/manifest.json)
   identifies the original source. Flatten the density triples without
   changing their order. Format each unsigned integer as a binary32 word.
2. Append the 17 stocks in `PROCESSING_DIGESTS` in sorted order, at −2, −1,
   +1 and +2 EV each. Use the [double precision calibration](../../../rust/film-juicer-core/src/film/processing)
   from commit `1a77e279`. Kodachrome 64 and both named Portra 800 Push
   profiles appear only at zero. The [core test](../../../rust/film-juicer-core/src/film.rs)
   `dir_reference_development` reconstructs each record with the real profile,
   direct route for its polarity, gamma 1 and layers enabled. For each
   `Development::with_processing` take the bits from `log_exposure()`
   and flattened `normalized_curves_cmy()`. Positive Provia stops translate
   the axis. The spectral base, authored densities and compensated axes
   have other uses. The 413-position sweep per stock separately checks
   fractional joins and both zero signs.
3. Read the decimals in [film_processing_defaults](../../../rust/film-juicer-core/src/profile/sampled.rs)
   directly as binary64. Select slide, tungsten cinema, other cinema or
   still negative strengths, then apply the Provia, Velvia and Kodachrome
   exceptions. Put the three same-layer strengths on the diagonal and
   the remaining pairs in R→GB, G→RB, B→RG order. This gives
   `strengths[donor][receiver]` before the two multipliers. Widening the
   existing binary32 controls changes some values.
4. Serialize the array as JSON. [The input digest](curves.sha256) covers the UTF-8 bytes
   of Python `json.dumps(records, sort_keys=True, separators=(",", ":"))`
   without a newline. Whitespace in the file is immaterial.

The normal profiles include 16 negatives and four slides. The calibration
was checked against independent endpoint calculations before use. An older
single precision export differs in 13 of the 68 developed curves.

## Check the calculation

Run these commands from the repository root with Python 3.13. On Windows
use `python` for `python3.13`. Set the Cargo target directory for the chosen
build as in the [test guide](../../README.md#validation-cadence).

```sh
python3.13 -B -S scripts/generate-dir-reference.py --check
python3.13 -B -m unittest discover -v -s tests/tooling -p test_generate_dir_reference.py
cargo nextest run --locked -p film-juicer-core --release -E 'test(dir_reference_development) | test(processing_)'
```

The first command verifies the input digest, compares the small examples and film readings
and checks scale order and exact grey at every knot on all 88 curves.
Routine Python tests exercise individual numerical cases. Neither the Python
nor the Rust tests regenerate checked-in files.

For explicit maintenance, write a proposed set of examples to a **new**
file. This command refuses to overwrite a file. Obtain owner approval before
storing new expectations. Compare the proposal against the independent
calculation and the existing file before considering a change.

```sh
python3.13 -B -S scripts/generate-dir-reference.py --output proposed-examples.json
```

## Finished film readings

[reader.json](reader.json) uses the same stock and exact stops as the
input records. The three grids share queries between films with identical
axis words. Each packed string lists binary32 words in the order above.
For each axis take the previous float, the knot and the next float at all
256 positions, followed by the 255 midpoints rounded to binary32.
For each of 0.05, 0.5, 1, 1.375 and 4, round gamma to binary32, divide
each target by gamma and round to binary32 to get the raw log exposure.
Multiply once using `Film.grade`. Each zero-based index selects the actual
rounded product from `graded`, in order of first occurrence. Of 450,120
queries, 26,542 land beside their target. Unit gamma reaches all targets.

For each film and distinct graded position, `read` on the finished axis
with `scale=False` supplies one CMY triple in `cmy`. These 312,438 words
cover 1,350,360 device readings. For example, on unpushed C200, interval
40 (zero-based), the first column at midpoint `bff1b1b4` gives `3d83f885`.
Rounding the product before the add would give `3d83f884`.

With DIR inactive, [`read_finished_film`](../../../src/Cuda/Film/FilmTables.cuh)
reads the finished film curve. With DIR active,
[`develop_dir`](../../../src/Cuda/Film/DirDensity.cuh) calls `dir_density`
for each receiver. When the grey and arriving holds are equal, `read_dir`
reads the finished axis directly. Otherwise it reads the density on the
derived binary64 scale after applying the hold difference.

[Print paper](../../../src/Cuda/JuicerCudaDeviceHelpers.cuh) still uses
`sample_density_at_logE_device`. The [GPU test](../../profile/native_cuda_safety_test.cu)
uses that sampler to compare the previous film reading with the finished
reading and checks the graded word. Separate cases isolate the differences.

| Input | Previous film word | Finished film word |
| --- | --- | --- |
| Positive infinity on the 0 to 2 unit ramp, gamma 0.5 | `3f000000` | `3f800000` |
| Midpoint between −3e38 and +3e38 on a unit ramp | `00000000` | `3f000000` |
| −2⁻²⁶ on the asymmetric final interval, fraction rounded to 1 | `3f800004` | `3f800003` |

For explicit maintenance after approval, reproduce the record in a new
file. The [check command](#check-the-calculation) compares the checked-in
record without writing it.

```sh
python3.13 -B -S scripts/generate-dir-reference.py --reader-output proposed-reader.json
```

## Hand calculation

`examples.json` uses log exposures 0 and 1 and unit density ramps on all
layers, rising for negatives and falling for positives. Gamma, amount,
multipliers and Langmuir knees are 1. Only green sends to red at strength
¼. Protection allows other layers twice the rate of the receiving layer.
The scale and hold split any excess equally, with no reserve.

The red receiver has a single donor of weight 1. Both ramps send a share
equal to graded exposure between the knots. For the negative the donor
peak is ¾. For the slide the receiver saturates before amount is applied.
The negative hold at share `v` is `3v/16`. The slide hold is
`3v/(8(1+v))`. The 4,096-cell running sum gives the following checks.
The slide sums land one binary64 step above the ideal fractions.

| Film | Half hold | Full hold | Red density at (½, 1, 0) |
| --- | --- | --- | --- |
| Negative | 3/32 | 3/16 | 0.3968849 |
| Slide | 1/8 | 3/16 | 0.5687434 |

The [examples](examples.json) record the accumulated binary64 values as
16-digit hex words. Source and output triples use binary32 words in RGB
layer order. The [curves](curves.json) supply the same precision to both
the Rust and Python tests.

The curve without DIR keeps the finished samples on a new increasing
scale anchored nearest zero. Compare the hold at the receiver's own grey
exposure with the arriving hold. Equal holds read the finished curve
directly. Otherwise add their difference to the interpolated scale and
read the same densities there. Round the pixel gamma product, the donor
shares, the weights and each RGB mix step to binary32. Hold interpolation
uses a separate binary64 subtraction, multiplication and addition. The
last interpolation step for film samples is fused to the table precision.

## Compounding, spread and the fractional developments

[reversals.json](reversals.json) fixes 21 historical reversal requests.
The 15 distinct developments are captured from PR 5 (`1a77e279`).
Use `hundredths / 100` in binary64, Link off, layers enabled, gamma 1,
the named negative stock and both Direct and Print. Take the normal
axis and decimal stock strengths from `curves.json`. Read the normalized
CMY words from the developed film in the order above. Each zero-based
`curve` indexes one packed string, numbered in order of first use.
The [Rust tests](../../../rust/film-juicer-core/src/film/dir/activation_tests.rs)
check the entire development on each route and pin the case order and
original intervals separately. Widen the binary32 Amount word exactly,
use the decimal multiplier for both controls and leave the knees at 1.

[activation.json](activation.json) follows the input order in each group.
`stock` covers all 88 approved developments. `reversals` probes both
ends of the named interval, both adjacent floats at each end and 15
interior points. Each probe samples grey and a colour that changes the
named layer. `custom` includes both polarities, an idle receiver, a
nonmonotone donor, the hold subtraction witness and an overflowing
binary32 scale. The fifth example puts two red samples at one place on
the derived scale. The later density counts there. Grey still reads the
original film directly. The full scale remains binary64.

Packed words are most significant digit first. Shares are donor RGB
planes and weights are donor rows by receiver column. Scales and holds
are receiver columns. Pixel records give raw RGB log exposures, mixed
shares and developed densities in RGB layer order. The examples, selected
stocks and reversal ramps include complete tables for device comparisons.
The hold digests cover all 4,097 binary64 words per receiver. Each digest
uses FNV-1a 64 over the little-endian bytes of successive words.

`spread` gives the full dimensions, format in mm, physical widths in µm
and tail weight. It records the executing width, share, grid, update
factor and applicable coefficients for each slot. Each wide part has
three step coefficients, nine row-major turn weights and a digest over
horizontal then vertical starts, three doubles per position. Small
grids also keep the starts and top-first source and result pixels.
Micrometre-pitch synthetic grids isolate the filter thresholds.

The Windows Python 3.13 calculation supplied the records. The check
compares independently prepared scales within 1e−14 absolute because
the system `expm1` functions differ. It checks every other recorded word
exactly. A device using the same tables must match every result bit.
The 0.0001 D limit applies only to protected rounding reversals in real
film tests. It is never a table or pixel comparison tolerance.

Run the check commands above and the focused Rust tests below. The
second command is only for approved maintenance and requires a new path.

```sh
cargo nextest run --locked -p film-juicer-core --release -E 'test(film::dir::activation_tests::)'
python3.13 -B -S scripts/generate-dir-reference.py --activation-output proposed-activation.json
```

Build `JuicerDirTests` and select `^Film\.Gpu\.(Dir|DirSpread)$` with CTest.
The first selection checks the mixed shares for all 88 inputs. For every
complete table it also checks the final densities with local and supplied
arrivals. Each fractional case has a named ramp with 42 grey and colour
probes. The second selection checks all 23 active small pictures, repeating
the wide sweeps whole and in bands of one and seven samples. Device memory
starts with the bottom row. Stored reference pictures start with the top.
The separate `DirPilot.Sweeps` measurement uses synthetic starting weights
and requires a guarded run.

## Controls and scanner layouts

`controls.json` uses the 64 control inputs in the earlier film fixtures.
All 32 active cases have weights, full scales and share and hold digests.
The other 32 are inactive. `layouts.json` uses the earlier scanner inputs
with linear test curves, diagonal coupling and a three-pixel core. It
supplies arrivals and scanned outputs, and the coefficients and starts
for the test grids. Run `--check` as above. For separately approved
maintenance, use a fresh destination for each output.

```sh
python3.13 -B -S scripts/generate-dir-reference.py --control-output proposed-controls.json
python3.13 -B -S scripts/generate-dir-reference.py --layout-output proposed-layouts.json
```

The [picture tests](../picture_test.cpp) inspect the actual tables and
device readbacks. For a separate, explicit rounding study, set
`FJ_DIR_STUDY` to an unused JSONL path. Run the core's ignored
`protected_moves` test in Release, then run `DirStudy.Witnesses` in
`JuicerDirTests` with that file. For a separate set of generated profiles,
set `FJ_DIR_PROFILES` to the input paths separated as for PATH. These
operations are independent of normal test discovery and fixture generation.

## Attribution

Spektrafilm profiles © 2026 Andrea Volpato. Film-Juicer sampled, normalized
and developed these curves. The profiles and direct derivatives remain
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
See the [asset licence and credits](../../../README.md#credits-and-licence).
