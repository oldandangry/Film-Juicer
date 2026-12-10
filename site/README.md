# Film-Juicer website

This folder holds the source of the Film-Juicer website. It uses the design
language of [atq-graphics.com](https://atq-graphics.com/). The site is built
outside the CMake product build and is not part of the shipping archive.

| Path | Contents |
| --- | --- |
| `templates/` | Page templates. `base.html` is the shared header and footer; each page type has its own body template |
| `assets/css/site.css` | Colour, type and component styles |
| `assets/js/stocks.js` | Register filters, chart tabs, the compare overlay and the chart value readout |
| `assets/fonts/` | Jost, its licence and [provenance](assets/fonts/PROVENANCE.md) |
| `assets/icon.svg` | Browser tab icon: the rust block of the FJ mark |

## Build and preview

[`scripts/build-site.py`](../scripts/build-site.py) writes the complete site
to `out/site/`. It uses only the Python 3.13 standard library, makes no
network requests and writes the same bytes for the same inputs.

```sh
python scripts/build-site.py
python -m http.server 8765 --bind 127.0.0.1 --directory out/site
```

Then open <http://127.0.0.1:8765/>. `--output <dir>` writes elsewhere. The
script replaces only a directory that it wrote itself, or an empty one, and
renders every page before it removes the earlier build, so a failed build
leaves that build in place.

The stock pages come from repository data, never a hand list:

- `stocks/index.html`, the register, and one specimen sheet
  `stocks/<key>.html` per `Resources/profiles/<key>.json`. Material comes from
  the profile's `stage`, then `type`; use from `use`.
- The default marks come from `DEFAULT_FILM_KEY` and `DEFAULT_PRINT_KEY` in
  `rust/film-juicer-core/src/profile.rs`, each matched exactly once.
- Scan routes on a sheet use the labels of the plug-in's Scan route
  parameter in `rust/film-juicer-plugin/src/ofx/params/color.rs`; a test
  keeps the two in step.
- A capture sheet links its `target_print` and, where a
  `Resources/grain/<bank>/manifest.json` names the stock, that bank's
  calibration notice. Links to repository files name the `testing` branch,
  which carries the grain banks, until publication settles the public branch.
- `assets/data/curves/<key>.json` holds each stock's lines for the compare
  overlay, drawn by the same code as the sheets.

A profile, bank or default that the build cannot classify or plot stops it,
and the message names the profile file and the chart series. Profile file
names must be profile keys (lower-case letters, digits and underscores) and
cannot be `index`, which is the register page.

Placeholders in templates are written `{{name}}`, in lower case. A mistyped
placeholder or one without a value stops the build. The site cannot be built
into a folder inside `site/`.

[`tests/tooling/test_build_site.py`](../tests/tooling/test_build_site.py)
builds the site into a temporary directory and checks the rules below. It runs
with the other tooling checks:

```sh
python scripts/check.py tooling
```

## README assets

The same script draws the README's figures under `Resources/readme/` and
writes its stock table, from the same profiles, corners and colours as the
site:

| File | Contents |
| --- | --- |
| `banner-light.svg`, `banner-dark.svg` | The README banner, 1280 × 420 |
| `process-light.svg`, `process-dark.svg` | The four stages and both families of scan route, 830 px wide |
| `<key>-light.svg`, `<key>-dark.svg` | The three specimen-sheet charts of each README stock, 830 px wide |
| `social-preview.svg`, `social-preview.png` | The repository's 1280 × 640 link-card image, light only |

GitHub loads no fonts into README images, so their text is outlined from
`assets/fonts/Jost-Variable.ttf`: each glyph is defined once per file and
placed with `<use>`, kerned by the font's kern feature, without ligatures.
The README shows the light or dark file through `<picture>`, following the
reader's GitHub theme. The light theme repeats the palette tokens of
`assets/css/site.css`, and a tooling test fails when they differ; the dark
theme has its own colours. The banner and social preview keep a labelled
frame for the hero render until the reference renders exist.

Outlining needs fonttools, pinned in
[`scripts/site-requirements.txt`](../scripts/site-requirements.txt); the site
build does not. Because `--check` compares the figures byte for byte,
`--readme-assets` and `--check` refuse any other fonttools version. In a
virtual environment:

```sh
python -m pip install -r scripts/site-requirements.txt
python scripts/build-site.py --readme-assets
python scripts/build-site.py --check
```

`--readme-assets` rewrites the figures and the table between the
`stock-table` markers in the repository `README.md`. `--check` writes
nothing. It reports a figure that differs from a fresh render, a profile
figure whose `data-profile-digest` is not its profile's SHA-256, a stock
table that no longer matches the profiles, a missing social-preview PNG or
one that is not 1280 × 640, and any other file in `Resources/readme/`. The
tooling tests run the same comparison.

After the social preview changes, export its PNG with a headless Chromium
browser and an empty profile directory, for example on Windows:

```powershell
& "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --headless --disable-gpu --hide-scrollbars --user-data-dir=<empty directory> --window-size=1280,640 --screenshot=<repository>\Resources\readme\social-preview.png file:///<repository>/Resources/readme/social-preview.svg
```

`--check` confirms that the PNG is there at the upload size, not that it
shows the current SVG. The PNG is uploaded in the repository settings;
nothing in the README loads it.

## Site rules

These rules bind the site, the README assets, figures and later design work.

### Continuous corners

Every rounded rectangle uses the continuous-corner geometry of
atq-graphics.com, which is Apple's continuous corner. For a radius r, each
corner starts 1.52866483 × r from the corner point and is drawn as three
cubic Bézier segments. Coordinates are in units of r, measured from the
corner along the edge the curve leaves ("along") and in from that edge
("in"):

| Segment | Control 1 (along, in) | Control 2 (along, in) | End (along, in) |
| --- | --- | --- | --- |
| Start | | | 1.52866483, 0 |
| 1 | 1.08849296, 0 | 0.86840694, 0 | 0.63149379, 0.07491139 |
| 2 | 0.37282383, 0.16905956 | 0.16905956, 0.37282383 | 0.07491139, 0.63149379 |
| 3 | 0, 0.86840694 | 0, 1.08849296 | 0, 1.52866483 |

At r = 12 these give atq-graphics.com's published offsets: 18.34398,
13.06191552, 10.42088328, 7.57792548, 0.89893668, 4.47388596 and 2.02871472
px (`https://atq-graphics.com/assets/css/site.css`, read 10 December 2026).

- `scripts/build-site.py` is the only place the build takes these numbers
  from. It writes the corner tokens into the built stylesheet, and figures
  and banners take their SVG paths from the same outline.
- **Tokens:** r12 for modules, cards, specimen sheets and image surrounds; r8
  for images, code blocks and figures inside them. A token is generated once
  a page uses it. A new radius joins the token list in the script; no radius
  is typed inline.
- **CSS:** as on atq-graphics.com, `border-radius: var(--continuous-corner-r12)`
  as the fallback plus `clip-path: var(--continuous-corner-r12-clip)`, built
  with `shape()`. Top-only and bottom-only outlines keep atq-graphics.com's
  names, `--continuous-corner-r12-top-clip` and
  `--continuous-corner-r12-bottom-clip`.
- **SVG:** the same outline as a `<path d>`, never `rx` or `ry`.
- A box smaller than 2 × 1.52866483 × r on either side uses
  r = min(w, h) / (2 × 1.52866483), so the curves never overlap.
- Circles stay `50%` and square corners stay `0`: the rule covers rounded
  rectangles only.
- `clip-path` also clips outlines and shadows. Never clip a focusable element
  itself; clip a wrapper and keep the focus ring clear of its corners.

### Profile curves are actual data

Every film or print profile curve plots the stored data of
`Resources/profiles/<key>.json`. That covers spectral sensitivity,
characteristic curves, spectral dye density, base (Min) and midscale (Mid)
density, comparison overlays and any figure, banner or mock-up that shows a
curve.

- Plot stored quantities against their stored axes, and label the quantity
  and units:
  - `log_sensitivity` against `wavelengths`.
  - `density_curves` against `log_exposure`.
  - `channel_density`, `base_density` and `midscale_neutral_density` against
    `wavelengths`.
- Join stored samples with straight segments. Do not smooth, fit splines,
  resample, normalise, extrapolate, or evaluate the fitted
  `density_curves_model` in place of the stored curves. A line never extends
  past its first or last stored sample, and a missing sample inside it
  breaks the line.
- Use one axis range per chart type for all stocks, covering every stored
  value, so stocks compare and overlays share axes. Nothing is clipped
  silently: a narrower window must say on the chart what lies outside it.
  The ranges are fixed in `scripts/build-site.py`, and a stored value outside
  them stops the build:

  | Chart | x | y |
  | --- | --- | --- |
  | Spectral sensitivity | 380 to 780 nm | log sensitivity −14 to 2, the full stored range |
  | Characteristic curves | log exposure −3 to 4 | density −0.25 to 5 |
  | Spectral dye density | 380 to 780 nm | density −0.25 to 2.25 |
- Columns follow spektrafilm's order: the red-, green- and blue-sensitive
  layers, forming cyan, magenta and yellow dye, drawn in those dye colours.
  The build checks the dye columns' order from their density peaks. The
  sensitivity columns take the same order from spektrafilm unchecked: a
  sensitivity maximum does not identify its layer (Kodak 2383's
  red-sensitive layer peaks at 385 nm).
- Each chart names its profile key, profile version and file SHA-256. It
  credits spektrafilm by Andrea Volpato under CC BY-SA 4.0, which also governs
  the chart.
- Profiles are trusted scientific inputs: plot them as they are. Figures are
  regenerated only by the explicit maintenance command; ordinary tests check
  them against the current profiles without writing.
- No illustrative, placeholder or hand-drawn curves. A mock-up without data
  shows an empty, labelled plot area instead.

### Pages

- Fonts, scripts, styles, data and images are served from the site itself.
  No CDN, web font service, analytics or third-party script; links to other
  sites stay ordinary links.
- Pages work without JavaScript. Scripts only add filtering, tabs,
  comparison controls and the chart value readout; without them every chart
  is shown, and its table lists the values the readout would give.
- Every control is at least 44 × 44 px; only links inside running text are
  smaller. The focus ring is 2 px rust dark, 3 px clear of the element, shown
  for keyboard focus only and never removed. On darkroom and the surround it
  switches to rust on dark.
- The theme is light only, like atq-graphics.com. Renders sit on the neutral
  surround so they read the same in any system theme.
