# Film-Juicer website

This folder holds the source of the Film-Juicer website. It uses the design
language of [atq-graphics.com](https://atq-graphics.com/). The site is built
outside the CMake product build and is not part of the shipping archive.

| Path | Contents |
| --- | --- |
| `templates/` | Page templates. `base.html` is the shared header and footer; each page type has its own body template |
| `content/manual/` | The manual chapters, `<number>-<page>.md` |
| `content/releases/` | One file of release notes per GitHub release |
| `content/readme/` | Installation instructions and the stock comparison in the repository `README.md` |
| `renders/` | The [reference renders](#reference-renders) and `manifest.json`, which records what rendered them |
| `assets/css/site.css` | Colour, type and component styles |
| `assets/js/stocks.js` | The Stocks page's filters, the register's opening position, the comparison with a second stock, chart tabs and the chart value readout |
| `assets/js/site.js` | The landing page's comparison divider, the manual's exhibit switches and the mark on the section being read |
| `assets/fonts/` | Jost, its licence and [provenance](assets/fonts/PROVENANCE.md) |
| `assets/icon.svg` | Browser tab icon: the rust block of the FJ mark |
| `assets/paper-*.svg` | The drawings on the drafting paper, each for one kind of page |

## Build and preview

[`scripts/build-site.py`](../scripts/build-site.py) writes the complete site
to `out/site/`. It needs Python 3.13 and the Markdown renderer pinned in
[`scripts/site-requirements.txt`](../scripts/site-requirements.txt), makes no
network requests and writes the same bytes for the same inputs. In a virtual
environment:

```sh
python -m pip install -r scripts/site-requirements.txt
python scripts/build-site.py
python -m http.server 8765 --bind 127.0.0.1 --directory out/site
```

Then open <http://127.0.0.1:8765/>. `--output <dir>` writes elsewhere. The
script replaces only a directory that it wrote itself, or an empty one, and
renders every page before it removes the earlier build, so a failed build
leaves that build in place.

The stock pages come from repository data, never a hand list:

- `stocks/index.html`, a picture of every stock by material, and one specimen
  sheet `stocks/<key>.html` per `Resources/profiles/<key>.json`, with the
  register, the list of all stocks, beside it. Material comes from the
  profile's `stage`, then `type`; use from `use`.
- The default marks come from `DEFAULT_FILM_KEY` and `DEFAULT_PRINT_KEY` in
  `rust/film-juicer-core/src/profile.rs`, each matched exactly once.
- A film's sheet names and links its `target_print` above the scenes, which are
  printed onto it. Where a `Resources/grain/<bank>/manifest.json` names the
  stock, the sheet also links that bank's notice, which holds the sources and
  licences of its grain data. Links to repository files name the `testing`
  branch, which carries the grain banks, until publication settles the public
  branch.
- `assets/data/compare/<key>.json` holds what another stock's sheet needs to
  compare this one: its lines for the charts, drawn by the same code as the
  sheets, and the addresses and credit of the scenes its own sheet shows. A
  sheet loads the file, and then the four scenes, when a reader chooses the
  stock.

A profile, bank or default that the build cannot classify or plot stops it,
and the message names the profile file and the chart series. Profile file
names must be profile keys (lower-case letters, digits and underscores) and
cannot be `index`, which is the Stocks page.

Placeholders in templates are written `{{name}}`, in lower case. A mistyped
placeholder or one without a value stops the build. The site cannot be built
into a folder inside `site/`.

## Manual and release notes

The manual and the release notes are Markdown with TOML front matter between
`+++` lines:

- `manual/index.html` lists the chapters, and each chapter
  `content/manual/<number>-<page>.md` becomes `manual/<page>.html`. Chapters
  are numbered 01 upwards without gaps. Front matter: `title` and `lede`.
- `releases/index.html` holds every file under `content/releases/`, newest
  first, each at the anchor `v<version>`. Front matter: `version`, `tag` (the
  GitHub tag), `date`, `title` and `kind`; optionally `prerelease = true`,
  `windows` and `linux` (the release's asset file names) and
  `[requirements]`. Versions, tags and dates are unique; the date orders the
  notes. The notes open with a paragraph, the summary the landing page's
  release cards show.
- The newest release that is not a pre-release is the latest. It must give
  `windows`, `linux` and `[requirements]` (`gpu`, `cuda`, `cuda_notes`,
  `linux_driver`, `glibc`). The landing page, the
  install chapter and the README take the version, download links and
  requirements from it, so a release changes them in one place. Download
  links are GitHub release asset URLs, built from `tag` and the file names;
  the build calls no API.
- The placeholders change the numbers, not the statements around them. When
  a new release becomes the latest, reread `content/manual/01-install.md`
  and `content/readme/install.md`. Their statements about the bundle, such as
  where Resolve on Linux has been reported working, describe the release they
  were written for. The GeForce series in `content/manual/01-install.md` and
  `templates/home.html` are fixed text for the Turing generation.

Text in content files may use these placeholders, filled before the Markdown
is read: `version`, `release_url`, `windows_asset`, `windows_url`,
`linux_asset`, `linux_url`, the `[requirements]` fields, `film_default` and
`print_default` (links to the default stocks' sheets, for chapters and
release notes only), `wavelength_count`, `wavelength_low`,
`wavelength_high`, `repository_url` and `repository_files` (the base of
links to repository files).

Content uses paragraphs, `##` to `####` headings (release notes start at
`###`, under the release's own title), lists, tables, inline code, emphasis
and links. Raw HTML, images, quotes, indented code and rules stop the build,
with the file and line. Headings take ids from their text, and an id the
page already uses, in its template or elsewhere in the content, stops the
build too. A table needs a heading above it, which names its scroll region,
and its first column holds row headers. On a phone each row becomes a group
under its first cell, with every other cell beside its column's heading, so
keep a heading to about 22 characters. Fenced blocks are code (`sh`,
`powershell`, `text`) or one of these components, written as TOML:

| Fence | Fields | Renders as |
| --- | --- | --- |
| `note` | `title`, `text` | "Note / `title`" above one paragraph, with a rust edge |
| `warning` | `title`, `text` | "Warning / `title`" above one paragraph, with an ink edge |
| `exhibit` | `caption`, `renders`; `switch` when there is more than one variant | Exhibit `<chapter>-1`, `-2` … on the surround: each variant's frame above its 100 % crop, with a switch between variants and the renders' credit after the caption |

Components appear only in chapters, and exhibits are numbered by chapter.
Field text may use the same inline Markdown as the body. An exhibit's
`renders` names its entry in the render manifest, below.

[`tests/tooling/test_build_site.py`](../tests/tooling/test_build_site.py)
builds the site into a temporary directory and checks the rules below. It runs
with the other tooling checks:

```sh
python scripts/check.py tooling
```

## Reference renders

The landing page opens with a before-and-after comparison, and its process
section shows one frame as the negative and as the finished print. The
specimen sheets show four reference scenes, rendered through every stock, and
the landing page shows one of them through six films and the Stocks page
through all stocks. The manual's exhibits show one frame through each setting
of a control. The README banner and the social preview each frame one more
photograph.
`renders/manifest.json` records them:

- `film_juicer_version`: the release that rendered them.
- `comparison`: the `before` and `after` files, as paths under `renders/`,
  and what rendered the after: `film`, `print` and `route` as in a set below,
  and `development`, a development the profile's name does not give, worded
  for the caption, such as "pulled one stop" (`null` when there is none). The
  caption names both sides. Like the scenes, the two images carry no
  description.
- `process`: the `negative` and `finished` files, as paths under `renders/`,
  and the negative film, print and route behind them, as `film`, `print` and
  `route`. The two are labelled "Negative" and "Finished print", and like the
  scenes they carry no description.
- `banner` and `social_preview`: the photographs in the frames of the
  README banner and the social preview, as paths under `renders/`.
- `scenes`: in order, each scene's `file` name and `title`. The renders
  carry no description: their empty `alt` marks them as decorative, so screen
  readers read the visible caption, "Scene 01 · Skin", and skip the image.
- `landing_stocks`: the landing page's stock pictures. `scene` is the `file`
  of one scene, and `films` are six capture profiles, in the order shown. Six
  fill its rows of three and, on a phone, of two. Each picture links to the
  film's sheet and is the render shown there; the film's name, material and
  print come from the profiles. The Stocks page shows the same scene.
- `sets`: one entry per rendering. `directory` holds its four files, `film`
  is the capture profile, `print` the print profile (`null` on a direct
  route), and `route` the plug-in's Scan route label. The build checks that
  the route suits the film and print; no page shows it. The labels come from
  `rust/film-juicer-plugin/src/ofx/params/color.rs`, and a test keeps the two
  in step.
- `exhibits`: one entry per manual exhibit. `name` is what the exhibit's
  fence gives as `renders`, and `film`, `print` and `route` are as in a set.
  `variants`, in the switch's order, give each setting's `title`, as the
  switch names it, and its `frame` and `crop`, as paths under `renders/`.
  Like the scenes, the renders carry no description.

Each sheet shows one set. A capture film is printed onto its
`target_print`, or scanned directly when it names none. A print medium shows
the default capture film printed onto it. So the default print's sheet
shows the default film's own set. The credit above the scenes comes from the
manifest, and changes with the pictures when a reader switches to a second
stock.

To render a set:

- Use the same four frames and crops for every stock. Change only the film,
  print and route; leave every other control at its default.
- Export at 960 px wide and 3:2, about twice the largest size the pages
  show: about 520 px on a specimen sheet and 470 px on the landing page, in a
  window of 1600 px or wider. All stocks' renders of one scene share one
  size. The pages trim a frame a few pixels off 3:2 at its edges, and never
  stretch it.
- Keep Film-Juicer's default output, encoded sRGB, and export 8-bit JPEG
  with an sRGB ICC profile embedded. Browsers decode an image through its
  embedded profile, so a profile that names another curve, such as Rec.709
  gamma 2.4, changes how the render looks. The common "sRGB IEC61966-2.1"
  profile that image editors embed is sRGB too.

To render the comparison:

- Export both sides from the same frame and crop, at one size. The before
  side goes through Resolve's Color Space Transform to Rec.709 primaries
  with sRGB gamma, so both halves are encoded alike.
- The frame on the page takes the before render's shape, so any aspect
  ratio works; the current pair is 16:10. Export about 2048 px wide, twice
  the largest size the landing page shows, about 1000 px.
- Encode as for the scenes: 8-bit sRGB JPEG with the profile embedded.

To render the process photographs:

- Render one frame twice through the manifest's film: once as the negative,
  without printing it, and once printed onto the manifest's print.
- Cut the same region from both, so the subject is in each half. Export it at
  16:9 and 1456 px wide, twice the largest size the landing page shows, about
  728 px. On a narrow screen the halves are 16:15, trimmed at the sides, so
  keep the subject near the middle.
- Encode as for the scenes.

To change the banner or social preview photograph:

- Export the banner photograph at 4:3, about 840 × 630. At a README width
  of 1012 px the portrait is about 406 px wide. Keep the subject near the
  centre so it also fits the narrower 276 × 300 frame on phones.
- Export the social preview's at exactly 512 × 528 (32:33). Its PNG is
  1280 × 640, so the frame there is always 512 × 528 pixels, and more
  resolution would only be scaled away.
- A photograph is scaled to cover its frame, centred, and trimmed where
  it overflows.
- Encode as for the scenes, and keep the files small: the figures embed
  them, about a third larger than the JPEG.
- Run `--readme-assets` afterwards, and export the social preview's PNG
  again, as below. The site's pages show neither photograph, so the build
  copies neither.

To render an exhibit:

- Render the same frame through the manifest's film, print and route for
  every variant. Change only the control the exhibit varies, and leave
  every other control at its default.
- Export the frames at 1320 px wide. The exhibit is as wide as the text,
  and shows them at about half that, up to 664 px.
- Cut the crops at the frames' size, one to one from the full-resolution
  render and from the same region in each variant, so a crop is at 100 %
  on a high-density screen.
- Encode as for the scenes, every file at one quality setting, so the
  switch changes only the render.

These stop the build:

- a listed file that is missing;
- a sheet without its set, or a set that no sheet shows;
- a file under `renders/` that the manifest does not list;
- landing page stocks that are not six different capture films, or whose scene
  is not listed;
- an empty scene title, comparison development or exhibit variant title;
- renders of one scene in different sizes;
- comparison sides or process photographs that share a file or differ in size;
- process photographs whose film is not a negative or that name no print;
- an exhibit with no variants, two variants of one title, a file used
  twice, or frames or crops in different sizes;
- an exhibit no chapter shows, or a chapter's exhibit the manifest does
  not list;
- a file that is not a JPEG, has no embedded profile, or has a profile
  without sRGB's colorants and tone curve. The curve may be the ICC
  parametric form or a table that stays within 0.001 of it.

Directory and file names use lower-case letters, digits, `-` and `_`,
because they appear unescaped in paths and URLs. The build copies the files
the pages show unchanged to `out/site/renders/`.

## README assets

The same script draws the README's figures under `Resources/readme/` and
writes its generated sections, from the same profiles, corners and release
facts as the site:

| File | Contents |
| --- | --- |
| `banner-light.svg`, `banner-dark.svg` | The README banner, 1168 × 351, with the manifest's banner photograph embedded |
| `banner-compact-light.svg`, `banner-compact-dark.svg` | A two-line wordmark and the same portrait, 600 × 300 |
| `process-light.svg`, `process-dark.svg` | The four stages, 830 px wide |
| `process-compact-light.svg`, `process-compact-dark.svg` | The same stages in two rows, 360 px wide |
| `<key>-light.svg`, `<key>-dark.svg` | The three specimen-sheet charts of each README stock, 830 px wide |
| `social-preview.svg`, `social-preview.png` | The repository's 1280 × 640 link-card image, light only, with the manifest's social preview photograph embedded |

GitHub loads no fonts into README images, so their text is outlined from
`assets/fonts/Jost-Variable.ttf`: each glyph is defined once per file and
placed with `<use>`, kerned by the font's kern feature, without ligatures.
The README shows the light or dark file through `<picture>`, following the
reader's GitHub theme, at the full width of the text. At window widths up to
960 px the compact banner and process diagram come first in the source list.
This includes tablets where GitHub's sidebar narrows the README. Under each
stock's charts the README links to the light file at full size.
`?raw=true` makes GitHub open the
drawing itself, not its file page.

The README's images belong to GitHub's page, not to the site's paper. They have
no panel or frame, and take their text, line and grid colours from GitHub's
light and dark themes; rust and the dyes are the only other colours. The light
files have an opaque white ground, the colour of GitHub's light pages, so they
stay readable anywhere. The dark files have none, because GitHub's dark themes
have three different pages: `#0d1117`, `#212830` and `#010409`. Never link to a
dark file by itself: its light text would open on white.

The social preview appears on other sites, so it keeps the site's paper. It
repeats the palette tokens of `assets/css/site.css`, as the light files do for
rust and the dyes, and a tooling test fails when they differ. A browser draws
an SVG used as an image without loading any file it links to, so the banner and
social preview embed their photographs as base64 data.

Outlining needs fonttools, pinned in the same requirements file. Because
`--check` compares the figures byte for byte, `--readme-assets` and
`--check` refuse any other fonttools version. In a virtual environment:

```sh
python -m pip install -r scripts/site-requirements.txt
python scripts/build-site.py --readme-assets
python scripts/build-site.py --check
```

`--readme-assets` rewrites the figures and the generated sections of the
repository `README.md`, each between its markers
`<!-- <name>: written by scripts/build-site.py --readme-assets -->` and
`<!-- /<name> -->`. The stock table comes from the profiles.
`content/readme/install.md` takes the downloads and requirements from the
latest release. `content/readme/comparison.md` uses the landing page's
original before and after frames, render version and recipe from the render
manifest. The render version can differ from the latest release.
`--check` writes nothing. It reports a figure that
differs from a fresh render, a profile figure whose `data-profile-digest` is
not its profile's SHA-256, a generated section that differs from its source,
a missing social-preview PNG or one that is not 1280 × 640, and any other
file in `Resources/readme/`. A marked section without a source, or a source
without its markers, stops both commands. The tooling tests run the same
comparison.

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

### Text

- Write for someone deciding whether to use the plug-in, or looking something
  up. Say what a thing is or does, in plain words, without jokes or slogans.
- A label says what its section contains.
- Jost's lower case is small for its size. Sentences are at least 14 px, and
  labels at least 12 px.
- Scan routes stay in the background: a negative film is printed and a
  reversal film is scanned, and the plug-in sets the route when the film
  changes. The manual says so once, in its Printing section.
- Call the materials negative film, reversal film and print material. A
  chapter's first mention is "reversal (slide) film". "Positive" is only for
  the plug-in's own route labels.
- Test records, internal names, file paths and file hashes stay off the pages.
  Credits, sources and licences stay on them.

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
  `--continuous-corner-r12-bottom-clip`, and pair with
  `border-radius: r r 0 0` and `0 0 r r`. A tooling test checks that every
  rounded rule's radius and clip name the same token and corners.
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
- A chart fills the width it has, down to a 320 px window, and always shows
  the whole of both axes: the drawing is stretched, never cut or resampled,
  and its text and line widths stay the same size. A letter above a peak
  rises until no line crosses it; the line never moves for the letter.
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
- Each chart credits spektrafilm by Andrea Volpato, with the profile's
  version, under CC BY-SA 4.0, which also governs the chart. The page and the
  README figures show no file path or hash. Their SVGs carry the profile key,
  version and file SHA-256 as `data-` attributes, which the tests and `--check`
  compare with the profile.
- Profiles are trusted scientific inputs: plot them as they are. Figures are
  regenerated only by the explicit maintenance command; ordinary tests check
  them against the current profiles without writing.
- No illustrative, placeholder or hand-drawn curves. A mock-up without data
  shows an empty, labelled plot area instead.

### Pages

- Fonts, scripts, styles, data and images are served from the site itself.
  No CDN, web font service, analytics or third-party script; links to other
  sites stay ordinary links.
- The footer holds the header's links, the licences and a link to the name and
  artwork terms, so every page ends with a way on.
- Pages work without JavaScript. Scripts only add filtering, tabs, the
  register's opening at the sheet's own stock, comparison controls, exhibit
  switches, the chart value readout and the mark on the current section in
  a chapter or the release notes. Without scripts every chart and exhibit
  variant is shown, the comparison rests at its midpoint, and each
  chart's table lists the values the readout would give.
- The register keeps its place beside a sheet while the sheet scrolls. Filters
  stand on the Stocks page only.
- A window of 1100 px or narrower has no room for the register beside a
  sheet. There the sheet comes first, with links to all stocks and to its
  charts above it.
- A second stock is chosen once for a whole sheet, above the scenes or above
  the charts. The four scenes, their credit and the pressed button change
  together, once all four pictures have loaded, and the pictures keep their
  place. The sheet's title, chart readout and tables stay with its own
  stock.
- Controls are buttons, links or inputs with an accessible name. No `div` or
  `span` takes an interactive role, and no element has an inline event
  handler. Each page has one `h1`; a manual page also has its chapter index,
  pinned beside the text at 1000 px and wider.
- Every control is at least 44 × 44 px; only links inside running text are
  smaller. The focus ring is 2 px rust dark, 3 px clear of the element, shown
  for keyboard focus only and never removed. On darkroom and the surround it
  switches to rust on dark.
- The theme is light only, like atq-graphics.com. Renders sit on the neutral
  surround so they read the same in any system theme; the process photographs
  instead fill the top of their card.
- The drafting paper, after atq-graphics.com, lies behind the top of the page
  only and fades out before lists and reading text. It never shows through
  photographs, their surround or charts. Print and forced colours get plain
  paper. The 48 px grid tightens to 28 px when the navigation moves to a
  second row. Both sizes keep the lines even at common display scales, and
  their solid colours keep small text at 4.5:1.
- Home, Stocks and Releases use the layered drawings. The Manual index and
  its chapters use the arcs. Stock sheets have no drawing. Up to 640 px the
  drawing shares the small label’s row, leaving the full width for the title.
  In wider windows it scales beside the heading. On Home a narrow column
  shows a close-up of the first assembly and its annotation.
- From 1360 px, or 1440 px for chapters, the full-size drawings sit on the
  grid and may continue behind opaque cards. Only this placement requires
  a 16 px root font size because the grid is fixed in pixels while the type
  and cards scale with the reader’s settings.
