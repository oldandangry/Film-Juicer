#!/usr/bin/env python3
"""Build the Film-Juicer website from site/ and the stock profiles into out/site/, and the README
figures and generated sections from the same sources; never invoked by product builds."""

from __future__ import annotations

import argparse
import base64
import collections
import datetime
import hashlib
import html
import itertools
import json
import math
import re
import shutil
import sys
import tomllib
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
DEFAULT_OUTPUT = ROOT / "out" / "site"
PROFILES = ROOT / "Resources" / "profiles"
GRAIN_BANKS = ROOT / "Resources" / "grain"
PROFILE_SOURCE = ROOT / "rust" / "film-juicer-core" / "src" / "profile.rs"
RENDERS = SITE / "renders"
# Marks a directory this script wrote, so a rebuild may replace it.
OUTPUT_MARKER = ".build-site-output"

REPOSITORY_URL = "https://github.com/oldandangry/Film-Juicer"
# Outbound links to repository files name the branch that carries the grain banks;
# publication settles the public branch.
REPOSITORY_FILES = f"{REPOSITORY_URL}/blob/testing/"
RELEASES_URL = f"{REPOSITORY_URL}/releases"
SPEKTRAFILM_URL = "https://github.com/andreavolpato/spektrafilm"
AUTHOR_URL = "https://github.com/andreavolpato"
CC_BY_SA_URL = "https://creativecommons.org/licenses/by-sa/4.0/"

# Continuous corner of atq-graphics.com (Apple's continuous corner). A corner
# starts CORNER_START x r from the corner point and is three cubic segments.
# Points are (along, in) in units of r: the distance from the corner point
# along the edge the curve leaves, and the distance in from that edge.
CORNER_START = 1.52866483
CORNER_SEGMENTS = (
    ((1.08849296, 0.0), (0.86840694, 0.0), (0.63149379, 0.07491139)),
    ((0.37282383, 0.16905956), (0.16905956, 0.37282383), (0.07491139, 0.63149379)),
    ((0.0, 0.86840694), (0.0, 1.08849296), (0.0, CORNER_START)),
)
# Where "along" and "in" fall at each corner of a clockwise outline, as the
# (x, y) placements: measured from the near (left, top) or far (right, bottom) side.
CORNER_FRAMES = {
    "top-right": (("far", "along"), ("near", "in")),
    "bottom-right": (("far", "in"), ("far", "along")),
    "bottom-left": (("near", "along"), ("far", "in")),
    "top-left": (("near", "in"), ("near", "along")),
}
# Outline variants, named as on atq-graphics.com: the plain outline rounds every
# corner; "top" and "bottom" round that edge's two corners and keep the others square.
CORNER_VARIANTS = {
    "": tuple(CORNER_FRAMES),
    "top": ("top-right", "top-left"),
    "bottom": ("bottom-right", "bottom-left"),
}
# Radius tokens, named as on atq-graphics.com: r12 for modules, cards and
# surrounds, r8 for images inside them, each with the outline
# variants the site uses. A radius or variant joins this list with its first
# consumer; none is typed inline.
CORNER_TOKENS = (("r12", 12, ("", "top", "bottom")), ("r8", 8, ("",)))

# A profile file stem, used unescaped in markup, URLs and output paths. "index" would
# replace the Stocks page.
PROFILE_KEY = re.compile(r"[a-z0-9_]+")
PLACEHOLDER = re.compile(r"\{\{([a-z_]+)\}\}")
# Opening braces left once placeholders are removed: a mistyped placeholder.
STRAY_PLACEHOLDER = re.compile(r"\{\{[^{}]{0,40}\}?\}?")


class ProfileError(ValueError):
    """A profile, grain bank or default that the site cannot represent faithfully."""


class Material(NamedTuple):
    label: str
    role: str  # what the specimen sheet calls the stock
    routes: tuple[str, ...]  # the plug-in's scan routes for this material, as it labels them


# Material comes from the profile's stage, then type: Kodak 2383 and 2393 are
# film supports at the printing stage.
MATERIALS = {
    "negative": Material("Negative", "Negative film", ("Negative direct scan", "Negative print scan")),
    "reversal": Material("Reversal", "Reversal film", ("Positive direct scan", "Positive print scan")),
    "print": Material("Print", "Print material", ("Negative print scan", "Positive print scan")),
}
USES = {"still": "Stills", "cine": "Motion picture"}


class ProcessStage(NamedTuple):
    """One stage of the process, numbered by its place in PROCESS_STAGES. The README process
    figure and the landing page's process section both draw it."""

    title: str
    details: str  # the README figure's summary, as its description writes it; the figure capitalises it
    subtitle: str  # the landing page's line under the title
    steps: tuple[str, ...]  # what happens at this stage, as the landing page lists it


PROCESS_STAGES = (
    ProcessStage(
        "Capture",
        "spectral exposure, diffusion, halation",
        "Light reaches the film",
        (
            "RGB converted to a spectrum of light",
            "Each stock’s own sensitivity to colour",
            "Camera diffusion, scatter and halation",
        ),
    ),
    ProcessStage(
        "Develop",
        "dye density, DIR couplers, grain",
        "Exposure becomes dye",
        (
            "Each stock’s characteristic curves",
            "Interaction between the colour layers",
            "Grain, film dust and scratches",
        ),
    ),
    ProcessStage(
        "Print",
        "enlarger, print exposure, print material",
        "The enlarger exposes the print",
        (
            "Colour balance with Y, M and C filters",
            "Print exposure, preflash and diffusion",
            "Photographic papers and print films",
        ),
    ),
    ProcessStage(
        "Scan",
        "XYZ, output RGB, finishing",
        "The result returns to RGB",
        (
            "Colour under the right viewing light",
            "Black and white correction, glare",
            "Softness and sharpening",
        ),
    ),
)
# Profile columns follow spektrafilm's order: the red-, green- and blue-sensitive
# layers, forming cyan, magenta and yellow dye. load_stock checks the dye columns'
# order from their density peaks; the sensitivity columns cannot be checked that way.
LAYERS = (
    ("c", "C", "red-sensitive layer", "cyan dye"),
    ("m", "M", "green-sensitive layer", "magenta dye"),
    ("y", "Y", "blue-sensitive layer", "yellow dye"),
)
# The Rust core's default profiles, and the group of profiles each must name.
DEFAULT_KEY_CONSTANTS = {"DEFAULT_FILM_KEY": "capture", "DEFAULT_PRINT_KEY": "print"}


class Stock(NamedTuple):
    key: str  # profile file stem
    name: str
    material: str  # MATERIALS key
    use: str  # USES key
    version: str  # metadata.version
    digest: str  # SHA-256 of the profile file
    target_print: str | None  # profile key
    grain_bank: str | None  # directory under Resources/grain
    default: bool
    wavelengths: tuple[float, ...]
    log_exposure: tuple[float, ...]
    # Stored samples, None where the profile stores none; layer columns in LAYERS order.
    sensitivity: tuple[tuple[float | None, ...], ...]  # log_sensitivity
    curves: tuple[tuple[float | None, ...], ...]  # density_curves
    dye_density: tuple[tuple[float | None, ...], ...]  # channel_density
    base_density: tuple[float | None, ...]
    midscale_density: tuple[float | None, ...]  # midscale_neutral_density


class Axis(NamedTuple):
    low: float
    high: float
    ticks: tuple[float, ...]
    name: str
    unit: str = ""

    @property
    def title(self):
        return f"{self.name} ({self.unit})" if self.unit else self.name


class Chart(NamedTuple):
    slug: str  # element id, tab and compare-data key
    title: str
    tab: str  # chart button label
    cue: str  # what a newcomer can look for in it
    x: Axis
    y: Axis


class Series(NamedTuple):
    slug: str  # class and data name
    name: str  # table heading and direct label
    legend: str
    summary: str  # what the chart's accessible summary calls it
    values: tuple[float | None, ...]


# Axes shared by every profile (D11); a stored value outside them stops the build.
WAVELENGTH_AXIS = Axis(380.0, 780.0, (400.0, 500.0, 600.0, 700.0), "Wavelength", "nm")
CHARTS = (
    Chart(
        "sensitivity",
        "Spectral sensitivity",
        "Sensitivity",
        "Each line peaks where that layer is most sensitive to light.",
        WAVELENGTH_AXIS,
        Axis(-14.0, 2.0, tuple(float(tick) for tick in range(2, -15, -2)), "Log sensitivity"),
    ),
    Chart(
        "curves",
        "Characteristic curves",
        "Curves",
        "The steeper a line, the higher the contrast of that layer.",
        Axis(-3.0, 4.0, tuple(float(tick) for tick in range(-3, 5)), "Log exposure"),
        Axis(-0.25, 5.0, tuple(float(tick) for tick in range(6)), "Density"),
    ),
    Chart(
        "density",
        "Spectral dye density",
        "Dye density",
        "C, M and Y each peak at the colour of light that dye absorbs most.",
        WAVELENGTH_AXIS,
        Axis(-0.25, 2.25, (0.0, 0.5, 1.0, 1.5, 2.0), "Density"),
    ),
)


class Plot(NamedTuple):
    """A chart's plot area: SVG pixels in a README figure, stretched units on a sheet."""

    left: float
    right: float
    top: float
    bottom: float


# A sheet's plot area is 1000 units each way, and the page stretches it to the chart's own width and
# height, so every window shows the whole of both axes. Text and markers are placed in percent over
# it and keep their size.
SHEET_PLOT = Plot(0.0, 1000.0, 0.0, 1000.0)
# The plot areas, in CSS pixels, of a chart in a 320 px window, at the width where its text grows, and
# at the page's full width. The direct labels keep clear of the lines at each.
SHEET_PLOT_SIZES = ((178.0, 200.0), (500.0, 200.0), (950.0, 329.0))


class DirectLabel(NamedTuple):
    """A line's name beside it: the point it names in the plot's units, and its offset in pixels."""

    name: str
    x: float
    y: float
    dx: float
    dy: float  # to the text's baseline
    anchor: str


class Page(NamedTuple):
    path: str  # under the output root, with forward slashes
    title: str
    description: str
    section: str  # the SECTIONS entry the page belongs to; "" for none
    main: str  # the page's main content, placeholders filled


# The header's and footer's section links: (section, label, index page).
SECTIONS = (
    ("manual", "Manual", "manual/index.html"),
    ("stocks", "Stocks", "stocks/index.html"),
    ("releases", "Releases", "releases/index.html"),
)


def corner_curves(corner, radius):
    """The corner's three cubic segments; a point is ((x side, distance), (y side, distance))."""
    (x_side, x_measure), (y_side, y_measure) = CORNER_FRAMES[corner]

    def place(point):
        distance = {"along": point[0] * radius, "in": point[1] * radius}
        return (x_side, distance[x_measure]), (y_side, distance[y_measure])

    return [("curve", *(place(point) for point in segment)) for segment in CORNER_SEGMENTS]


def corner_outline(radius, rounded=CORNER_VARIANTS[""]):
    """Clockwise outline of a box, starting on the top edge: each corner in rounded is a
    continuous corner, and any other corner is square."""

    def towards(corner, side):
        return (side, CORNER_START * radius if corner in rounded else 0.0)

    def curves(corner):
        return corner_curves(corner, radius) if corner in rounded else []

    return [
        ("from", (towards("top-left", "near"), ("near", 0.0))),
        ("hline", towards("top-right", "far")),
        *curves("top-right"),
        ("vline", towards("bottom-right", "far")),
        *curves("bottom-right"),
        ("hline", towards("bottom-left", "near")),
        *curves("bottom-left"),
        ("vline", towards("top-left", "near")),
        *curves("top-left"),
    ]


def css_number(value):
    text = f"{value:.8f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def css_coordinate(coordinate):
    side, distance = coordinate
    length = "0" if distance == 0 else f"{css_number(distance)}px"
    if side == "near":
        return length
    return "100%" if distance == 0 else f"calc(100% - {length})"


def css_point(point):
    return f"{css_coordinate(point[0])} {css_coordinate(point[1])}"


def css_shape(radius, variant=""):
    """The outline as a CSS shape() for clip-path, laid out as atq-graphics.com writes it."""
    commands = []
    for command, *points in corner_outline(radius, CORNER_VARIANTS[variant]):
        match command:
            case "from":
                commands.append(f"from {css_point(points[0])}")
            case "hline" | "vline":
                commands.append(f"{command} to {css_coordinate(points[0])}")
            case "curve":
                first, second, end = points
                commands.append(
                    f"curve to {css_point(end)}\n"
                    f"      with {css_point(first)} from origin\n"
                    f"      / {css_point(second)} from origin"
                )
    return "shape(\n    " + ",\n    ".join([*commands, "close"]) + "\n  )"


def corner_tokens_css():
    """Custom properties for every corner token, named as on atq-graphics.com."""
    lines = ["/* Continuous-corner tokens, generated by scripts/build-site.py. */", ":root {"]
    for name, radius, variants in CORNER_TOKENS:
        lines.append(f"  --continuous-corner-{name}: {css_number(radius)}px;")
        for variant in variants:
            lines.append(
                f"  --continuous-corner-{name}{f'-{variant}' if variant else ''}-clip: {css_shape(radius, variant)};"
            )
    lines.append("}")
    return "\n".join(lines) + "\n"


# Profiles


def classify(info):
    """Material and use from the profile's stage, type and use; anything else stops the build."""
    match info.get("stage"), info.get("type"):
        case "printing", _:
            material = "print"
        case "filming", "negative":
            material = "negative"
        case "filming", "positive":
            material = "reversal"
        case stage, kind:
            raise ProfileError(f"no material for stage {stage!r} with type {kind!r}")
    if info.get("use") not in USES:
        raise ProfileError(f"no use for {info.get('use')!r}")
    return material, info["use"]


def stored_value(value, where):
    """A stored sample as a float; None where the profile stores no sample."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ProfileError(f"{where}: {value!r} is not a finite number")
    return float(value)


def stored_series(values, where):
    if not isinstance(values, list):
        raise ProfileError(f"{where}: not a list")
    return tuple(stored_value(value, f"{where}[{index}]") for index, value in enumerate(values))


def stored_columns(rows, where):
    """The layer columns of a [sample][layer] table."""
    if not isinstance(rows, list):
        raise ProfileError(f"{where}: not a list")
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(LAYERS):
            raise ProfileError(f"{where}[{index}]: expected {len(LAYERS)} values")
    return tuple(stored_series([row[layer] for row in rows], f"{where} column {layer}") for layer in range(len(LAYERS)))


def stored_axis(values, where):
    axis = stored_series(values, where)
    if not axis or None in axis or any(later <= earlier for earlier, later in itertools.pairwise(axis)):
        raise ProfileError(f"{where}: needs ascending samples with none missing")
    return axis


def peak(xs, values):
    """The stored sample with the highest value, as (x, value)."""
    value, x = max((value, x) for x, value in zip(xs, values, strict=True) if value is not None)
    return x, value


def natural_key(name):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def default_keys(source):
    """DEFAULT_FILM_KEY and DEFAULT_PRINT_KEY from the Rust core, each defined exactly once."""
    text = source.read_text(encoding="utf-8")
    keys = {}
    for constant in DEFAULT_KEY_CONSTANTS:
        found = re.findall(rf'^const {constant}: &str = "({PROFILE_KEY.pattern})";$', text, re.MULTILINE)
        if len(found) != 1:
            raise ProfileError(f"{source.name}: expected one definition of {constant}, found {len(found)}")
        keys[constant] = found[0]
    return keys


def grain_banks(directory):
    """Grain v2 bank directory by profile key, from each manifest's stock field."""
    banks = {}
    for manifest in sorted(directory.glob("*/manifest.json")):
        stock = json.loads(manifest.read_text(encoding="utf-8")).get("stock")
        if not isinstance(stock, str) or stock in banks:
            raise ProfileError(f"{manifest.parent.name}: stock {stock!r} is missing or already has a bank")
        if not (manifest.parent / "NOTICE.md").is_file():
            raise ProfileError(f"{manifest.parent.name}: the bank has no NOTICE.md")
        banks[stock] = manifest.parent.name
    return banks


def load_stock(path, banks, defaults):
    key = path.stem
    if not PROFILE_KEY.fullmatch(key) or key == "index":
        raise ProfileError("the file name is not a profile key: lower-case letters, digits and underscores, not index")
    content = path.read_bytes()
    profile = json.loads(content)
    info, data = profile["info"], profile["data"]
    if info.get("stock") != key:
        raise ProfileError(f"info.stock is {info.get('stock')!r}")
    material, use = classify(info)
    wavelengths = stored_axis(data["wavelengths"], "wavelengths")
    log_exposure = stored_axis(data["log_exposure"], "log_exposure")
    stock = Stock(
        key=key,
        name=info["name"],
        material=material,
        use=use,
        version=profile["metadata"]["version"],
        digest=hashlib.sha256(content).hexdigest(),
        target_print=info.get("target_print"),
        grain_bank=banks.get(key),
        default=key in defaults,
        wavelengths=wavelengths,
        log_exposure=log_exposure,
        sensitivity=stored_columns(data["log_sensitivity"], "log_sensitivity"),
        curves=stored_columns(data["density_curves"], "density_curves"),
        dye_density=stored_columns(data["channel_density"], "channel_density"),
        base_density=stored_series(data["base_density"], "base_density"),
        midscale_density=stored_series(data["midscale_neutral_density"], "midscale_neutral_density"),
    )
    # Every series plots on the shared axes: one sample per x, at least one stored,
    # every stored sample inside. Chart code relies on this.
    for chart in CHARTS:
        xs, series = chart_series(chart, stock)
        if xs[0] < chart.x.low or xs[-1] > chart.x.high:
            raise ProfileError(
                f"{chart.title}: {chart.x.name.lower()} runs {xs[0]:g} to {xs[-1]:g}, outside the shared axis"
            )
        for one in series:
            where = f"{chart.title}, {one.name}"
            if len(one.values) != len(xs):
                raise ProfileError(f"{where}: {len(one.values)} samples for {len(xs)} x values")
            stored = [(x, value) for x, value in zip(xs, one.values, strict=True) if value is not None]
            if not stored:
                raise ProfileError(f"{where}: the profile stores no samples")
            for x, value in stored:
                if not chart.y.low <= value <= chart.y.high:
                    raise ProfileError(
                        f"{where}: the sample ({x:g}, {value:g}) lies outside the shared axis, "
                        f"{chart.y.low:g} to {chart.y.high:g}"
                    )
    # Cyan dye absorbs the longest wavelengths and yellow the shortest. Sensitivity maxima
    # cannot confirm the order: Kodak 2383's red-sensitive layer peaks at 385 nm.
    dye_peaks = [peak(wavelengths, column)[0] for column in stock.dye_density]
    if not dye_peaks[0] > dye_peaks[1] > dye_peaks[2]:
        raise ProfileError(f"channel_density peaks at {dye_peaks} nm are not in cyan, magenta, yellow order")
    return stock


def load_stocks(profiles=PROFILES, banks_directory=GRAIN_BANKS, profile_source=PROFILE_SOURCE):
    """Every profile as a Stock in register order: capture film, then print media, by name.
    A profile, bank or default the site cannot classify or plot stops the build."""
    defaults = default_keys(profile_source)
    banks = grain_banks(banks_directory)
    stocks = []
    for path in sorted(profiles.glob("*.json")):
        try:
            stocks.append(load_stock(path, banks, set(defaults.values())))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            detail = str(error) if isinstance(error, ProfileError) else repr(error)
            raise ProfileError(f"{path.name}: {detail}") from error
    prints = {stock.key for stock in stocks if stock.material == "print"}
    groups = {"capture": {stock.key for stock in stocks} - prints, "print": prints}
    for constant, group in DEFAULT_KEY_CONSTANTS.items():
        if defaults[constant] not in groups[group]:
            raise ProfileError(f"{constant} names {defaults[constant]!r}, which is not a {group} profile")
    for stock in stocks:
        if stock.target_print is not None and stock.target_print not in prints:
            raise ProfileError(f"{stock.key}: target_print {stock.target_print!r} is not a print profile")
    for key, bank in banks.items():
        if key not in groups["capture"]:
            raise ProfileError(f"grain bank {bank}: stock {key!r} is not a capture profile")
    stocks.sort(key=lambda stock: (stock.material == "print", natural_key(stock.name)))
    return stocks


# Reference renders: site/renders/manifest.json lists what was rendered, and the sheets and the
# landing page show the renders from it.

# Render paths are used unescaped in markup, URLs and output paths.
RENDER_DIRECTORY = re.compile(r"[a-z0-9_-]+(?:/[a-z0-9_-]+)*")
RENDER_FILE = re.compile(r"[a-z0-9-]+\.jpg")
RENDER_PATH = re.compile(rf"(?:{RENDER_DIRECTORY.pattern}/)?{RENDER_FILE.pattern}")
# Renders are sRGB-encoded. An embedded profile must give sRGB's colorants, adapted to the ICC
# connection space's D50 white, and the sRGB tone curve: as an ICC parametric curve of type 3
# (g, a, b, c, d), or as a table that follows it, as in the common sRGB IEC61966-2.1 profile.
SRGB_COLORANTS = {
    "rXYZ": (0.4360747, 0.2225045, 0.0139322),
    "gXYZ": (0.3850649, 0.7168786, 0.0971045),
    "bXYZ": (0.1430804, 0.0606169, 0.7141733),
}
SRGB_CURVE = (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)
# A 16-bit table of the sRGB curve is within 0.00001 of it; gamma 2.2 is 0.0085 away.
SRGB_TABLE_TOLERANCE = 0.001


class RenderError(ValueError):
    """A reference render or manifest entry that the site cannot show faithfully."""


class Scene(NamedTuple):
    file: str  # the file name in each render set's directory
    title: str


class RenderImage(NamedTuple):
    path: str  # under site/renders, with forward slashes
    width: int
    height: int


class RenderSet(NamedTuple):
    """The reference scenes rendered through one capture film, and print where the route prints."""

    film: Stock
    paper: Stock | None  # None on a direct route
    images: tuple[RenderImage, ...]  # in scene order


class Comparison(NamedTuple):
    """The landing page's one frame before Film-Juicer, through the display transform of D6 in
    the site README, and after it."""

    before: RenderImage
    after: RenderImage
    film: Stock
    development: str | None  # a development the profile's name does not give, such as "pulled one stop"
    paper: Stock | None  # None on a direct route


class ProcessPhotographs(NamedTuple):
    """The landing page's one frame as the developed negative and as the finished print."""

    negative: RenderImage
    finished: RenderImage
    film: Stock
    paper: Stock


class LandingStocks(NamedTuple):
    """The landing page's one reference scene through several films, each as the film's sheet shows it."""

    scene: int  # index in Renders.scenes, for the Stocks page's pictures too
    films: tuple[Stock, ...]


class ExhibitVariant(NamedTuple):
    title: str  # the setting this variant shows, as the exhibit's switch names it
    frame: RenderImage
    crop: RenderImage  # a region of the frame at the render's full resolution


class ExhibitRenders(NamedTuple):
    """One manual exhibit's renders: one frame and crop through one film, print and route, for each
    setting of the control the exhibit varies."""

    film: Stock
    paper: Stock | None  # None on a direct route
    variants: tuple[ExhibitVariant, ...]


class Renders(NamedTuple):
    version: str  # the Film-Juicer release that rendered them
    comparison: Comparison
    process: ProcessPhotographs
    banner: RenderImage  # the photograph in the README banner's frame
    social_preview: RenderImage  # the photograph in the social preview's frame
    scenes: tuple[Scene, ...]
    landing_stocks: LandingStocks
    by_sheet: dict[str, RenderSet]  # the set each stock's sheet shows, by profile key
    exhibits: dict[str, ExhibitRenders]  # by the name a chapter's exhibit fence gives


def jpeg_header(data, where):
    """A JPEG's width, height and embedded ICC profile (None without one), from the segments
    before its image data."""
    if data[:2] != b"\xff\xd8":
        raise RenderError(f"{where}: not a JPEG file")
    size, chunks, position = None, {}, 2
    while position + 4 <= len(data) and data[position] == 0xFF and data[position + 1] != 0xDA:
        marker = data[position + 1]
        end = position + 2 + int.from_bytes(data[position + 2 : position + 4])
        body = data[position + 4 : end]
        if marker in (0xC0, 0xC1, 0xC2) and len(body) >= 5:
            size = int.from_bytes(body[3:5]), int.from_bytes(body[1:3])
        elif marker == 0xE2 and body[:12] == b"ICC_PROFILE\x00" and len(body) > 14:
            chunks[body[12]] = body[14:]
        position = end
    if size is None or 0 in size:
        raise RenderError(f"{where}: no image size in the JPEG header")
    profile = b"".join(chunks[number] for number in sorted(chunks)) if chunks else None
    return size[0], size[1], profile


def icc_number(field):
    """An ICC s15Fixed16Number."""
    return int.from_bytes(field, signed=True) / 65536


def srgb_decoded(value):
    """The linear value of an sRGB-encoded one, by SRGB_CURVE."""
    g, a, b, c, d = SRGB_CURVE
    return (a * value + b) ** g if value >= d else c * value


def is_srgb_curve(tag):
    """Whether an ICC tone curve tag is the sRGB curve: the parametric curve of type 3, or a table
    of two or more entries that follows it."""
    if tag[:4] == b"para":
        values = [icc_number(tag[12 + 4 * index : 16 + 4 * index]) for index in range(5)] if len(tag) >= 32 else []
        return (
            tag[8:10] == b"\x00\x03"
            and bool(values)
            and all(abs(value - want) <= 0.001 for value, want in zip(values, SRGB_CURVE, strict=True))
        )
    count = int.from_bytes(tag[8:12]) if tag[:4] == b"curv" and len(tag) >= 12 else 0
    return (
        count >= 2
        and len(tag) >= 12 + 2 * count
        and all(
            abs(int.from_bytes(tag[12 + 2 * index : 14 + 2 * index]) / 65535 - srgb_decoded(index / (count - 1)))
            <= SRGB_TABLE_TOLERANCE
            for index in range(count)
        )
    )


def srgb_problem(profile):
    """What keeps an ICC profile from describing sRGB, or None when it does."""
    tags = {}
    for index in range(int.from_bytes(profile[128:132])):
        entry = profile[132 + 12 * index : 144 + 12 * index]
        offset, size = int.from_bytes(entry[4:8]), int.from_bytes(entry[8:12])
        tags[entry[:4].decode("latin-1")] = profile[offset : offset + size]
    for name, expected in SRGB_COLORANTS.items():
        tag = tags.get(name, b"")
        values = [icc_number(tag[8 + 4 * index : 12 + 4 * index]) for index in range(3)] if len(tag) >= 20 else []
        if tag[:4] != b"XYZ " or any(abs(value - want) > 0.002 for value, want in zip(values, expected, strict=True)):
            return f"its {name} colorant is not sRGB's"
    for name in ("rTRC", "gTRC", "bTRC"):
        if not is_srgb_curve(tags.get(name, b"")):
            return f"its {name} tone curve is not sRGB's"
    return None


def render_image(directory, path):
    """A listed render's size, once its file is there with an sRGB profile."""
    file = directory / path
    if not file.is_file():
        raise RenderError(f"{path}: missing")
    width, height, profile = jpeg_header(file.read_bytes(), path)
    if profile is None:
        raise RenderError(f"{path}: no embedded colour profile; renders are sRGB with the profile embedded")
    if problem := srgb_problem(profile):
        raise RenderError(f"{path}: the embedded colour profile is not sRGB: {problem}")
    return RenderImage(path, width, height)


def listed_render(directory, path, where):
    """A render the manifest names by its path under site/renders."""
    if not isinstance(path, str) or not RENDER_PATH.fullmatch(path):
        raise RenderError(f"{where}: {path!r} is not a path of lower-case letters, digits, - and _, ending .jpg")
    return render_image(directory, path)


def manifest_text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise RenderError(f"{where}: needs text")
    return value


def render_stocks(by_key, film_key, print_key, route, where):
    """The film and print (None on a direct route) that a render names, once the film is a capture
    profile, the print a print profile, and the route one of the film's that prints exactly when a
    print is named."""
    film = by_key.get(film_key) if isinstance(film_key, str) else None
    paper = by_key.get(print_key) if isinstance(print_key, str) else None
    if film is None or film.material == "print":
        raise RenderError(f"{where}: film {film_key!r} is not a capture profile")
    if print_key is not None and (paper is None or paper.material != "print"):
        raise RenderError(f"{where}: print {print_key!r} is not a print profile")
    if not isinstance(route, str) or route not in MATERIALS[film.material].routes:
        raise RenderError(f"{where}: {route!r} is not a scan route of {film.name}")
    if (route in MATERIALS["print"].routes) != (paper is not None):
        raise RenderError(f"{where}: a print route names its print, and a direct route none")
    return film, paper


def render_pair(entry, names, directory, where):
    """The two renders of one frame and crop that a manifest entry names, in different files of one
    size."""
    first, second = (listed_render(directory, entry[name], where) for name in names)
    if first.path == second.path:
        raise RenderError(f"{where}: {names[0]} and {names[1]} need distinct files")
    if (first.width, first.height) != (second.width, second.height):
        raise RenderError(
            f"{where}: {names[0]} is {first.width} × {first.height} and {names[1]} {second.width} × {second.height}; "
            "both sides show one frame and crop"
        )
    return first, second


def load_comparison(entry, by_key, directory, where):
    """The before-and-after pair, and the stocks and development of the after."""
    before, after = render_pair(entry, ("before", "after"), directory, where)
    development = entry["development"]
    if development is not None:
        manifest_text(development, f"{where} development")
    film, paper = render_stocks(by_key, entry["film"], entry["print"], entry["route"], where)
    return Comparison(before, after, film, development, paper)


def load_process(entry, by_key, directory, where):
    """The process photographs: a negative film before printing, and its print."""
    negative, finished = render_pair(entry, ("negative", "finished"), directory, where)
    film, paper = render_stocks(by_key, entry["film"], entry["print"], entry["route"], where)
    if film.material != "negative" or paper is None:
        raise RenderError(f"{where}: shows a negative film and its print")
    return ProcessPhotographs(negative, finished, film, paper)


def load_landing_stocks(entry, by_key, scenes, where):
    """The landing page's stock pictures: a listed scene, and six different capture films, which fill
    its rows of three and, on a phone, of two."""
    files = [scene.file for scene in scenes]
    if entry["scene"] not in files:
        raise RenderError(f"{where}: {entry['scene']!r} is not the file of a scene")
    keys = entry["films"]
    if len(keys) != 6 or len(set(keys)) != 6:
        raise RenderError(f"{where}: needs six different films")
    for key in keys:
        if key not in by_key or by_key[key].material == "print":
            raise RenderError(f"{where}: film {key!r} is not a capture profile")
    return LandingStocks(files.index(entry["scene"]), tuple(by_key[key] for key in keys))


def load_exhibit(entry, by_key, directory, where):
    """An exhibit's variants, each a frame and crop in files of their own. The frames share one
    size and the crops another, so the exhibit's switch changes only the picture."""
    film, paper = render_stocks(by_key, entry["film"], entry["print"], entry["route"], where)
    variants = tuple(
        ExhibitVariant(
            manifest_text(variant["title"], f"{where} variant {number} title"),
            listed_render(directory, variant["frame"], f"{where} variant {number} frame"),
            listed_render(directory, variant["crop"], f"{where} variant {number} crop"),
        )
        for number, variant in enumerate(entry["variants"], 1)
    )
    if not variants or len({variant.title for variant in variants}) != len(variants):
        raise RenderError(f"{where}: needs one or more variants with different titles")
    paths = [image.path for variant in variants for image in (variant.frame, variant.crop)]
    if len(set(paths)) != len(paths):
        raise RenderError(f"{where}: every frame and crop needs a file of its own")
    for part in ("frame", "crop"):
        sizes = sorted({(getattr(variant, part).width, getattr(variant, part).height) for variant in variants})
        if len(sizes) > 1:
            listed = ", ".join(f"{width} × {height}" for width, height in sizes)
            raise RenderError(f"{where}: the {part}s differ in size ({listed}); every variant shows the same {part}")
    return ExhibitRenders(film, paper, variants)


def sheet_renders(stock, film_default):
    """(film key, print key or None) of the renders a stock's sheet shows: a capture film printed
    onto its target print, or scanned directly where it names none; a print medium with the
    default capture film printed onto it."""
    if stock.material == "print":
        return film_default.key, stock.key
    return stock.key, stock.target_print


def load_renders(stocks, directory=RENDERS):
    """The manifest's renders, the set each sheet shows and each exhibit's variants. A missing file,
    size, title or set, a set no sheet shows, a file the manifest does not list, renders of one
    scene, of the comparison, of the process photographs or of one exhibit's frames or crops in
    different sizes, or an image that is not sRGB stops the build."""
    name = "manifest.json"
    by_key = {stock.key: stock for stock in stocks}
    try:
        manifest = json.loads((directory / name).read_text(encoding="utf-8"))
        version = manifest_text(manifest["film_juicer_version"], f"{name}: film_juicer_version")
        comparison = load_comparison(manifest["comparison"], by_key, directory, f"{name}: comparison")
        process = load_process(manifest["process"], by_key, directory, f"{name}: process")
        banner = listed_render(directory, manifest["banner"], f"{name}: banner")
        social_preview = listed_render(directory, manifest["social_preview"], f"{name}: social_preview")
        scenes = tuple(
            Scene(entry["file"], manifest_text(entry["title"], f"{name}: scene {number} title"))
            for number, entry in enumerate(manifest["scenes"], 1)
        )
        landing_stocks = load_landing_stocks(manifest["landing_stocks"], by_key, scenes, f"{name}: landing_stocks")
        entries = [(entry["directory"], entry["film"], entry["print"], entry["route"]) for entry in manifest["sets"]]
        exhibits = {}
        for entry in manifest["exhibits"]:
            exhibit = manifest_text(entry["name"], f"{name}: exhibit name")
            if exhibit in exhibits:
                raise RenderError(f"{name}: exhibit {exhibit!r} is listed twice")
            exhibits[exhibit] = load_exhibit(entry, by_key, directory, f"{name}: exhibit {exhibit!r}")
    except RenderError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RenderError(f"{name}: {error!r}") from error
    for scene in scenes:
        if not isinstance(scene.file, str) or not RENDER_FILE.fullmatch(scene.file):
            raise RenderError(f"{name}: scene file {scene.file!r} is not lower-case letters, digits and hyphens, .jpg")
    if not scenes or len({scene.file for scene in scenes}) != len(scenes):
        raise RenderError(f"{name}: scenes need distinct files")
    sets, folders = {}, {}
    for folder, film_key, print_key, route in entries:
        where = f"{name}: set {folder!r}"
        if not isinstance(folder, str) or not RENDER_DIRECTORY.fullmatch(folder) or folder in folders.values():
            raise RenderError(f"{where}: needs a distinct directory of lower-case letters, digits, - and _")
        film, paper = render_stocks(by_key, film_key, print_key, route, where)
        if (film_key, print_key) in sets:
            raise RenderError(f"{where}: repeats the renders of set {folders[(film_key, print_key)]!r}")
        images = tuple(render_image(directory, f"{folder}/{scene.file}") for scene in scenes)
        sets[(film_key, print_key)] = RenderSet(film, paper, images)
        folders[(film_key, print_key)] = folder
    for number, scene in enumerate(scenes):
        sizes = sorted({(one.images[number].width, one.images[number].height) for one in sets.values()})
        if len(sizes) > 1:
            listed = ", ".join(f"{width} × {height}" for width, height in sizes)
            raise RenderError(f"{scene.title}: the renders differ in size ({listed}); every stock's crop is the same")
    film_default, _ = default_stocks(stocks)
    by_sheet = {}
    for stock in stocks:
        film_key, print_key = sheet_renders(stock, film_default)
        if (film_key, print_key) not in sets:
            onto = f" printed onto {by_key[print_key].name}" if print_key else ", scanned directly"
            raise RenderError(f"{stock.key}: no renders of {by_key[film_key].name}{onto} for its sheet")
        by_sheet[stock.key] = sets[(film_key, print_key)]
    unshown = sorted(folders[pair] for pair in sets.keys() - {sheet_renders(stock, film_default) for stock in stocks})
    if unshown:
        raise RenderError(f"{name}: set {unshown[0]!r} is on no sheet")
    renders = Renders(version, comparison, process, banner, social_preview, scenes, landing_stocks, by_sheet, exhibits)
    listed = {name, banner.path, social_preview.path} | render_paths(renders)
    present = sorted(file.relative_to(directory).as_posix() for file in directory.rglob("*") if file.is_file())
    for path in present:
        if path not in listed:
            raise RenderError(f"{path}: not in {name}")
    return renders


def render_paths(renders):
    """Every image the pages show, under site/renders. The banner and social preview
    photographs are not among them: the README figures embed them."""
    comparison, process = renders.comparison, renders.process
    shown = {image.path for image in (comparison.before, comparison.after, process.negative, process.finished)}
    shown |= {
        image.path
        for exhibit in renders.exhibits.values()
        for variant in exhibit.variants
        for image in (variant.frame, variant.crop)
    }
    return shown | {image.path for one in renders.by_sheet.values() for image in one.images}


# Charts: stored samples joined by straight lines, nothing else.


def chart_series(chart, stock):
    """The chart's x samples and its series, as stored in the profile."""
    columns = {"sensitivity": stock.sensitivity, "curves": stock.curves, "density": stock.dye_density}[chart.slug]
    series = [
        Series(slug, name, f"{name} · {layer}, {dye}", dye if chart.slug == "density" else layer, values)
        for (slug, name, layer, dye), values in zip(LAYERS, columns, strict=True)
    ]
    if chart.slug == "density":
        series += [
            Series("min", "Min", "Min · minimum density, unexposed", "minimum density", stock.base_density),
            Series("mid", "Mid", "Mid · neutral midscale density", "neutral midscale density", stock.midscale_density),
        ]
    return (stock.log_exposure if chart.slug == "curves" else stock.wavelengths), series


def axis_position(axis, value, start, end):
    """Where value falls between the pixel positions of the axis's low and high ends."""
    return start + (value - axis.low) / (axis.high - axis.low) * (end - start)


def chart_point(chart, x, y, plot):
    """The pixel position of a stored sample, which load_stock has placed inside the axes."""
    return axis_position(chart.x, x, plot.left, plot.right), axis_position(chart.y, y, plot.bottom, plot.top)


def svg_number(value):
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def series_runs(chart, xs, values, plot):
    """A series' unbroken runs of stored samples as points in the plot area. A missing sample ends a
    run."""
    runs, run = [], []
    for x, value in zip(xs, values, strict=True):
        if value is None:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(chart_point(chart, x, value, plot))
    return [*runs, run] if run else runs


def series_path(chart, xs, values, plot):
    """Straight segments between stored samples only. A lone sample is a dot, and no line reaches
    past its first or last stored sample."""
    return "".join(
        "M" + "L".join(f"{svg_number(px)} {svg_number(py)}" for px, py in run) + ("h0" if len(run) == 1 else "")
        for run in series_runs(chart, xs, values, plot)
    )


def figure_number(value):
    """A value rounded for chart text, with a typographic minus."""
    text = f"{value:.2f}"
    return "0.00" if text == "-0.00" else text.replace("-", "−")


def axis_number(value):
    return f"{value:g}".replace("-", "−")


def stored_text(value):
    """A stored number as the shortest text that reads back to it."""
    text = repr(value)
    return text.removesuffix(".0")


def spread(positions, gap, low, high):
    """Label baselines nudged at least gap apart within [low, high], keeping their order."""
    order = sorted(range(len(positions)), key=lambda index: positions[index])
    placed = [positions[index] for index in order]
    for index in range(1, len(placed)):
        placed[index] = max(placed[index], placed[index - 1] + gap)
    if placed[-1] > high:
        placed[-1] = high
        for index in range(len(placed) - 2, -1, -1):
            placed[index] = min(placed[index], placed[index + 1] - gap)
    result = [0.0] * len(positions)
    for index, position in zip(order, placed, strict=True):
        result[index] = max(low, position)
    return result


LABEL_HALF_WIDTH, LABEL_HEIGHT, LABEL_CLEARANCE = 6.0, 11.0, 3.0  # a capital letter at 14 to 15 px
LABEL_LIFTS = range(9, 60)  # from a letter's baseline to the peak it names, nearest first


def crosses_label(points, x, baseline):
    """Whether a line of straight segments passes within LABEL_CLEARANCE of a letter centred on x."""
    left, right = (x + side * (LABEL_HALF_WIDTH + LABEL_CLEARANCE) for side in (-1, 1))
    top, bottom = baseline - LABEL_HEIGHT - LABEL_CLEARANCE, baseline + LABEL_CLEARANCE
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        if x1 < left or x0 > right:
            continue
        ends = [y0 + (min(max(edge, x0), x1) - x0) / (x1 - x0) * (y1 - y0) for edge in (left, right)]
        if min(ends) < bottom and max(ends) > top:
            return True
    return False


def direct_labels(chart, xs, series, plot, sizes=None):
    """C, M and Y above each layer's stored peak, or past the last sample of each characteristic
    curve. A letter above a peak rises until no line of the chart crosses it, at each of sizes: the
    widths and heights in pixels that the plot area is shown at, or its own when None."""
    layers = series[: len(LAYERS)]
    width, height = plot.right - plot.left, plot.bottom - plot.top
    scales = [(across / width, down / height) for across, down in sizes or ((width, height),)]
    if chart.slug == "curves":
        pixel = 1 / min(down for _, down in scales)
        ends = []
        for one in layers:
            last = [(x, value) for x, value in zip(xs, one.values, strict=True) if value is not None][-1]
            ends.append(chart_point(chart, *last, plot)[1])
        return [
            DirectLabel(one.name, plot.right, y, 6, 5, "start")
            for one, y in zip(layers, spread(ends, 15 * pixel, plot.top - 15 * pixel, plot.bottom), strict=True)
        ]
    lines = [run for one in series for run in series_runs(chart, xs, one.values, plot)]
    labels = []
    for one in layers:
        px, py = chart_point(chart, *peak(xs, one.values), plot)
        lift = next(
            lift
            for lift in LABEL_LIFTS
            if not any(
                crosses_label([(x * across, y * down) for x, y in line], px * across, py * down - lift)
                for across, down in scales
                for line in lines
            )
        )
        labels.append(DirectLabel(one.name, px, py, 0, -lift, "middle"))
    return labels


def chart_summary(chart, stock, xs, series):
    """The chart's accessible name: what it plots, and where the stored data peaks or runs."""

    def stored(one):
        return [value for value in one.values if value is not None]

    layers, references = series[: len(LAYERS)], series[len(LAYERS) :]
    if chart.slug == "curves":
        parts = [
            f"{one.summary} from {figure_number(min(stored(one)))} to {figure_number(max(stored(one)))}"
            for one in layers
        ]
    else:
        parts = [
            f"{one.summary} peaks at {figure_number(value)}, {axis_number(x)} {chart.x.unit}"
            for one in layers
            for x, value in [peak(xs, one.values)]
        ]
    parts += [
        f"{one.summary} {figure_number(min(stored(one)))} to {figure_number(max(stored(one)))}" for one in references
    ]
    detail = "; ".join(parts)
    x_range = f"{axis_number(xs[0])} to {axis_number(xs[-1])}" + (f" {chart.x.unit}" if chart.x.unit else "")
    text = (
        f"{chart.title} of {stock.name}: {chart.y.name.lower()} against {chart.x.name.lower()}, {x_range}. "
        f"{detail[0].upper()}{detail[1:]}."
    )
    missing = sum(value is None for one in series for value in one.values)
    if missing:
        text += f" The profile has no data for {missing} samples, so those lines stop or break there."
    return text


def provenance(stock):
    return f"Data: spektrafilm profile {stock.version} by Andrea Volpato, CC BY-SA 4.0."


def grid_path(chart, plot):
    """Grid lines at every tick of both axes."""
    return "".join(
        f"M{svg_number(plot.left)} {svg_number(axis_position(chart.y, tick, plot.bottom, plot.top))}"
        f"H{svg_number(plot.right)}"
        for tick in chart.y.ticks
    ) + "".join(
        f"M{svg_number(axis_position(chart.x, tick, plot.left, plot.right))} {svg_number(plot.top)}"
        f"V{svg_number(plot.bottom)}"
        for tick in chart.x.ticks
    )


def axis_path(plot):
    """The x axis along the bottom and the y axis up the left of the plot."""
    return (
        f"M{svg_number(plot.left)} {svg_number(plot.bottom)}H{svg_number(plot.right)}"
        f"M{svg_number(plot.left)} {svg_number(plot.top)}V{svg_number(plot.bottom)}"
    )


def sheet_percent(units):
    """A position in SHEET_PLOT as a percentage of the plot area's width or height."""
    return f"{svg_number(units / 10)}%"


def chart_svg(chart, stock, xs, series):
    """A sheet's chart, which fills whatever width and height its frame gives it. The nested SVG
    stretches the lines and grid with their stroke widths unchanged; the text and the readout's
    markers lie over it in percent."""
    plot = SHEET_PLOT
    ticks = "".join(
        f'<text x="0" y="{sheet_percent(axis_position(chart.y, tick, plot.bottom, plot.top))}" dx="-0.5em" '
        f'dy="0.35em" text-anchor="end">{axis_number(tick)}</text>'
        for tick in chart.y.ticks
    ) + "".join(
        f'<text x="{sheet_percent(axis_position(chart.x, tick, plot.left, plot.right))}" y="100%" dy="1.5em" '
        f'text-anchor="middle">{axis_number(tick)}</text>'
        for tick in chart.x.ticks
    )
    layers = series[: len(LAYERS)]
    compare = "".join(f'<path class="series series-{one.slug}" data-series="{one.slug}" d=""/>' for one in layers)
    # Reference lines first, so the dye lines draw over them.
    lines = "".join(
        f'<path class="series series-{one.slug}" data-series="{one.slug}" d="{series_path(chart, xs, one.values, plot)}"/>'
        for one in [*series[len(LAYERS) :], *layers]
    )
    labels = "".join(
        f'<text x="{sheet_percent(label.x)}" y="{sheet_percent(label.y)}" dx="{label.dx}" dy="{label.dy}" '
        f'text-anchor="{label.anchor}">{label.name}</text>'
        for label in direct_labels(chart, xs, series, plot, SHEET_PLOT_SIZES)
    )
    cursor = "".join(f'<circle class="cursor-{one.slug}" r="4"/>' for one in series)
    return (
        f'<svg class="chart-plot" role="img" '
        f'aria-label="{html.escape(chart_summary(chart, stock, xs, series))}" data-profile="{stock.key}" '
        f'data-profile-version="{html.escape(stock.version)}" data-profile-digest="{stock.digest}">'
        f"<desc>{html.escape(provenance(stock))}</desc>"
        f'<svg class="chart-lines" viewBox="0 0 {svg_number(plot.right)} {svg_number(plot.bottom)}" '
        'preserveAspectRatio="none">'
        f'<path class="chart-grid" d="{grid_path(chart, plot)}"/>'
        f'<path class="chart-axis" d="{axis_path(plot)}"/>'
        f'<g class="chart-compare" data-compare-paths>{compare}</g>'
        f"<g>{lines}</g>"
        "</svg>"
        f'<g class="chart-ticks">{ticks}</g>'
        f'<text class="chart-axis-title" x="50%" y="100%" dy="3em" text-anchor="middle">{chart.x.title}</text>'
        # Moved halfway down before it turns: a rotation takes no percentages.
        '<svg class="chart-side" y="50%"><text class="chart-axis-title" transform="rotate(-90)" dy="-2.9em" '
        f'text-anchor="middle">{chart.y.title}</text></svg>'
        f'<g class="chart-labels">{labels}</g>'
        f'<g class="chart-cursor" data-chart-cursor display="none"><line y2="100%"/>{cursor}</g>'
        "</svg>"
    )


def chart_table(chart, stock, xs, series):
    """Every stored sample of the chart; rows carry the plot positions, in SHEET_PLOT's units, that the
    readout marks."""
    head = "".join(f'<th scope="col" data-series="{one.slug}">{one.name}</th>' for one in series)
    rows = []
    for index, x in enumerate(xs):
        cells = []
        for one in series:
            value = one.values[index]
            if value is None:
                cells.append("<td>—</td>")
            else:
                cells.append(
                    f'<td data-y="{svg_number(chart_point(chart, x, value, SHEET_PLOT)[1])}">{stored_text(value)}</td>'
                )
        px = svg_number(axis_position(chart.x, x, SHEET_PLOT.left, SHEET_PLOT.right))
        rows.append(f'<tr data-x="{px}"><th scope="row">{stored_text(x)}</th>{"".join(cells)}</tr>')
    return (
        '<details class="chart-table">'
        "<summary>Table of values</summary>"
        f'<div class="table-scroll" tabindex="0" role="region" aria-label="{chart.title}, values">'
        f"<table><caption>{chart.title} of {html.escape(stock.name)}. "
        "A dash means the profile has no data there.</caption>"
        f'<thead><tr><th scope="col">{chart.x.title}</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div></details>"
    )


def chart_figure(chart, stock):
    xs, series = chart_series(chart, stock)
    name = html.escape(stock.name)
    legend = "".join(
        f'<li><span class="legend-key legend-{one.slug}" aria-hidden="true"></span>{one.legend}</li>' for one in series
    )
    unit = f" {chart.x.unit}" if chart.x.unit else ""
    return (
        # The readout's heading, with {x} for the sample it reads.
        f'<figure class="chart" id="chart-{chart.slug}" data-chart="{chart.slug}" '
        f'data-reading="{name} at {chart.x.name.lower()} {{x}}{unit}">\n'
        f'<figcaption><h3 class="chart-title">{chart.title}</h3>'
        f'<p class="chart-cue">{chart.cue}</p></figcaption>\n'
        f'<ul class="chart-legend">{legend}</ul>\n'
        # While a second stock is overlaid, this names both; the readout and the table stay with the first.
        '<ul class="chart-legend" data-compare-legend hidden>'
        f'<li><span class="legend-key" aria-hidden="true"></span>Solid · {name}, with its values below</li>'
        '<li><span class="legend-key legend-compare" aria-hidden="true"></span>'
        "<span>Dashed · <span data-compare-name></span></span></li></ul>\n"
        f'<div class="chart-frame">{chart_svg(chart, stock, xs, series)}</div>\n'
        # The readout follows the pointer; the live region speaks keyboard steps only.
        '<p class="chart-readout" data-chart-readout hidden>'
        f"Tap the chart, point at it or use the arrow keys to read {name}’s values.</p>\n"
        '<p class="visually-hidden" data-chart-announce aria-live="polite"></p>\n'
        f"{chart_table(chart, stock, xs, series)}\n"
        "</figure>"
    )


def compare_data(stock, renders):
    """What another stock's sheet needs to compare this one: its name, its dye-layer lines on the
    shared axes, and the scenes its own sheet shows with what rendered them. Links and image addresses
    are as in its sheet, since only sheets read them."""
    paths = {}
    for chart in CHARTS:
        xs, series = chart_series(chart, stock)
        paths[chart.slug] = {one.slug: series_path(chart, xs, one.values, SHEET_PLOT) for one in series[: len(LAYERS)]}
    shown = renders.by_sheet[stock.key]
    root = root_of(sheet_path(stock))
    scenes = {"credit": scenes_credit(shown), "images": [f"{root}renders/{image.path}" for image in shown.images]}
    return {"name": stock.name, "paths": paths, "scenes": scenes}


# Content: the manual chapters and release notes are Markdown under site/content/, each with TOML
# front matter between +++ lines. {{name}} placeholders in their text, and in the README fragments
# under site/content/readme/, take release facts and stock defaults from content_values().

CONTENT = SITE / "content"
FRONT_MATTER = re.compile(r"\+\+\+\n(.*?)\n\+\+\+\n", re.DOTALL)
CHAPTER_FILE = re.compile(r"(\d{2})-([a-z]+)")  # number and page name, as in 02-process.md
# Values placed in URLs or in Markdown unescaped.
URL_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]*")
DOTTED_NUMBER = re.compile(r"\d+(?:\.\d+)+")
FIELD_PATTERNS = {
    "version": URL_WORD,
    "tag": URL_WORD,
    "windows": URL_WORD,
    "linux": URL_WORD,
    "gpu": re.compile(r"[A-Z][a-z]+"),
    "cuda": DOTTED_NUMBER,
    "linux_driver": DOTTED_NUMBER,
    "glibc": DOTTED_NUMBER,
    "cuda_notes": re.compile(r"https://[^\s()<>]+"),
}
CHAPTER_FIELDS = {"title": str, "lede": str}
RELEASE_FIELDS = {"version": str, "tag": str, "date": datetime.date, "title": str, "kind": str}
RELEASE_OPTIONAL_FIELDS = {"prerelease": bool, "windows": str, "linux": str, "requirements": dict}
# The latest release must state these, for the downloads and requirements the site and README show.
LATEST_RELEASE_FIELDS = ("windows", "linux", "requirements")
REQUIREMENT_FIELDS = {
    "gpu": str,
    "cuda": str,
    "cuda_notes": str,
    "linux_driver": str,
    "glibc": str,
}
# Fenced components: their TOML fields, required and optional.
COMPONENT_FIELDS = {
    "note": ({"title": str, "text": str}, {}),
    "warning": ({"title": str, "text": str}, {}),
    "exhibit": ({"caption": str, "renders": str}, {"switch": str}),
}
CODE_LANGUAGES = {"sh", "powershell", "text"}
# The Markdown content may use, by token type without _open or _close; anything else stops the build.
BLOCK_KINDS = {
    "heading",
    "paragraph",
    "inline",
    "bullet_list",
    "ordered_list",
    "list_item",
    "table",
    "thead",
    "tbody",
    "tr",
    "th",
    "td",
    "fence",
}
INLINE_KINDS = {"text", "softbreak", "code_inline", "strong", "em", "link"}
FIELD_TYPES = {str: "text", bool: "true or false", dict: "a table", list: "a list", datetime.date: "a date"}


class ContentError(ValueError):
    """A content file the site cannot render; the message names the file and line."""


class Chapter(NamedTuple):
    number: str  # two digits, from the file name
    name: str  # page name under manual/, from the file name
    title: str
    lede: str
    body: str  # Markdown, placeholders unfilled
    where: str  # the file, relative to the repository
    body_line: int  # the file line before the body's first line


class Release(NamedTuple):
    version: str
    tag: str
    date: datetime.date
    title: str
    kind: str
    prerelease: bool
    windows: str | None  # asset file names
    linux: str | None
    requirements: dict | None  # REQUIREMENT_FIELDS
    body: str
    where: str
    body_line: int


class Rendered(NamedTuple):
    html: str
    sections: tuple[tuple[str, str], ...]  # (id, text) of each second-level heading
    summary: str | None  # the opening paragraph as inline HTML, if the body opens with one
    exhibits: tuple[str, ...]  # the names of the manifest exhibits it shows


def relative(path):
    """A content path as diagnostics name it: relative to the repository when inside it."""
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def checked_fields(where, fields, required, optional):
    """fields, once every required name is present, no other name appears and each value has
    its type and, for values placed in URLs or Markdown, its pattern."""
    problems = [f"missing {name}" for name in required if name not in fields]
    problems += [f"unknown field {name}" for name in fields if name not in required and name not in optional]
    for name, value in fields.items():
        kind = required.get(name) or optional.get(name)
        if kind is None:
            continue
        if type(value) is not kind:
            problems.append(f"{name} must be {FIELD_TYPES[kind]}")
        elif name in FIELD_PATTERNS and not FIELD_PATTERNS[name].fullmatch(value):
            problems.append(f"{name} {value!r} does not match {FIELD_PATTERNS[name].pattern}")
    if problems:
        raise ContentError(f"{where}: {'; '.join(problems)}")
    return fields


def read_content(path, required, optional):
    """A content file's checked front matter, its Markdown body and the line before the body."""
    where = relative(path)
    text = path.read_text(encoding="utf-8")
    match = FRONT_MATTER.match(text)
    if match is None:
        raise ContentError(f"{where}: expected TOML front matter between +++ lines at the top")
    try:
        fields = tomllib.loads(match.group(1))
    except tomllib.TOMLDecodeError as error:
        raise ContentError(f"{where}: front matter: {error}") from error
    return checked_fields(where, fields, required, optional), text[match.end() :], text.count("\n", 0, match.end())


def load_chapters(directory=CONTENT / "manual"):
    chapters = []
    for path in sorted(directory.glob("*.md")):
        name = CHAPTER_FILE.fullmatch(path.stem)
        if name is None:
            raise ContentError(f"{relative(path)}: a chapter file is named <two-digit number>-<page name>.md")
        fields, body, body_line = read_content(path, CHAPTER_FIELDS, {})
        chapters.append(Chapter(*name.groups(), fields["title"], fields["lede"], body, relative(path), body_line))
    numbers = [chapter.number for chapter in chapters]
    if not chapters or numbers != [f"{index:02d}" for index in range(1, len(chapters) + 1)]:
        raise ContentError(f"{relative(directory)}: chapters must be numbered 01 upwards without gaps, not {numbers}")
    return chapters


def load_releases(directory=CONTENT / "releases"):
    """Every release, newest first."""
    releases = []
    for path in sorted(directory.glob("*.md")):
        fields, body, body_line = read_content(path, RELEASE_FIELDS, RELEASE_OPTIONAL_FIELDS)
        requirements = fields.get("requirements")
        if requirements is not None:
            checked_fields(f"{relative(path)} [requirements]", requirements, REQUIREMENT_FIELDS, {})
        releases.append(
            Release(
                fields["version"],
                fields["tag"],
                fields["date"],
                fields["title"],
                fields["kind"],
                fields.get("prerelease", False),
                fields.get("windows"),
                fields.get("linux"),
                requirements,
                body,
                relative(path),
                body_line,
            )
        )
    releases.sort(key=lambda release: release.date, reverse=True)
    for key in ("version", "tag", "date"):
        seen = collections.Counter(getattr(release, key) for release in releases)
        repeated = sorted(str(value) for value, count in seen.items() if count > 1)
        if repeated:
            raise ContentError(f"{relative(directory)}: more than one release has the {key} {', '.join(repeated)}")
    return releases


def latest_release(releases):
    """The newest release that is not a pre-release, which the downloads and README name."""
    latest = next((release for release in releases if not release.prerelease), None)
    if latest is None:
        raise ContentError("site/content/releases: no release that is not a pre-release")
    missing = [name for name in LATEST_RELEASE_FIELDS if getattr(latest, name) is None]
    if missing:
        raise ContentError(f"{latest.where}: the latest release must give {', '.join(missing)}")
    return latest


def download_url(release, asset):
    return f"{RELEASES_URL}/download/{release.tag}/{asset}"


def download_list(latest):
    """The latest release's download buttons, for the landing page and the release's own notes."""
    buttons = (
        (" download-button-filled", latest.windows, "Download for Windows", "Windows 10 or 11 · installer"),
        ("", latest.linux, "Download for Linux", f"x86-64 · .tar.gz · glibc {latest.requirements['glibc']}+"),
    )
    items = "".join(
        f'<li><a class="download-button{filled}" href="{download_url(latest, asset)}"><span>'
        f'<span class="download-name">{name}</span> <span class="download-file">{file}</span></span>'
        '<svg width="16" height="18" viewBox="0 0 16 18" fill="none" stroke="currentColor" stroke-width="1.4" '
        'aria-hidden="true"><path d="M8 1v12M3 8l5 5 5-5M1 17h14"/></svg></a></li>\n'
        for filled, asset, name, file in buttons
    )
    return f'<ul class="download-list">\n{items}</ul>'


def spectral_samples(stocks):
    """The wavelengths every profile samples."""
    sampled = {stock.wavelengths for stock in stocks}
    if len(sampled) != 1:
        raise ProfileError("the profiles do not share one set of wavelengths")
    return sampled.pop()


def content_values(stocks, latest):
    """Placeholder values for content and README fragments. None holds a newline, so filling them
    keeps every line in place. film_default and print_default are Markdown links relative to a
    page one folder deep, such as manual/install.html, so README fragments cannot use them."""
    film_default, print_default = default_stocks(stocks)
    wavelengths = spectral_samples(stocks)
    return {
        "version": latest.version,
        "release_url": f"{RELEASES_URL}/tag/{latest.tag}",
        "windows_asset": latest.windows,
        "windows_url": download_url(latest, latest.windows),
        "linux_asset": latest.linux,
        "linux_url": download_url(latest, latest.linux),
        **latest.requirements,
        "film_default": f"[{film_default.name}](../stocks/{film_default.key}.html)",
        "print_default": f"[{print_default.name}](../stocks/{print_default.key}.html)",
        "wavelength_count": str(len(wavelengths)),
        "wavelength_low": axis_number(wavelengths[0]),
        "wavelength_high": axis_number(wavelengths[-1]),
        "repository_url": REPOSITORY_URL,
        "repository_files": REPOSITORY_FILES,
    }


def filled(where, text, values):
    try:
        return render(text, values)
    except ValueError as error:
        raise ContentError(f"{where}: {error}") from error


def markdown_parser():
    try:
        from markdown_it import MarkdownIt
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "the site build needs markdown-it-py: python -m pip install -r scripts/site-requirements.txt"
        ) from error
    # Raw HTML is parsed so that it stops the build, rather than appearing as escaped text.
    return MarkdownIt("commonmark", {"html": True}).enable("table")


def heading_id(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class MarkdownPage:
    """Renders one content body: the Markdown kinds in BLOCK_KINDS and INLINE_KINDS, headings with
    ids, tables in a named scroll region whose cells carry their column's heading for the narrow
    layout, code blocks and the fenced components. Notes and exhibits are numbered by chapter, so
    they belong in chapters only; an exhibit shows the renders it names from renders, linked through
    root, the path from the page to the site's root. reserved holds the ids the rest of the page
    already uses; the body may not repeat them."""

    def __init__(
        self, parser, where, body_line, reserved, chapter=None, renders=None, root="", id_prefix="", top_heading="h2"
    ):
        self.parser = parser
        self.where = where
        self.body_line = body_line
        self.chapter = chapter
        self.renders = renders
        self.root = root
        self.id_prefix = id_prefix
        self.top_heading = top_heading  # the level sections start at; the page's own headings sit above it
        self.ids = set(reserved)
        self.counts = collections.Counter()
        self.exhibits = []  # the names of the manifest exhibits shown so far

    def at(self, token):
        return f"{self.where}:{self.body_line + token.map[0] + 1}" if token.map else self.where

    def unique_id(self, value, token):
        if value in self.ids:
            raise ContentError(f"{self.at(token)}: the id {value} is already used on this page")
        self.ids.add(value)
        return value

    def check_inline(self, children, at):
        for child in children:
            kind = child.type.removesuffix("_open").removesuffix("_close")
            if kind not in INLINE_KINDS:
                raise ContentError(f"{at}: {child.type} is not supported in site content")

    def inline(self, text, at):
        """A component field's text as inline HTML, under the same rules as the body."""
        tokens = self.parser.parseInline(text)
        for token in tokens:
            self.check_inline(token.children, at)
        return self.parser.renderer.render(tokens, self.parser.options, {})

    def render(self, body):
        from markdown_it.token import Token

        def raw(markup):
            token = Token("html_block", "", 0)
            token.content = markup + "\n"
            return token

        tokens = self.parser.parse(body)
        summary = None
        if tokens and tokens[0].type == "paragraph_open":
            summary = self.parser.renderer.renderInline(tokens[1].children, self.parser.options, {})
        output, sections = [], []
        heading = None  # the latest heading's id, which names the tables under it
        columns = []  # the current table's column headings
        row_header = None  # "open" at a body row's first cell, "close" until that cell ends
        labels = iter(())  # the headings of a body row's cells after its first
        for index, token in enumerate(tokens):
            at = self.at(token)
            kind = token.type.removesuffix("_open").removesuffix("_close")
            if kind not in BLOCK_KINDS:
                raise ContentError(f"{at}: {token.type} is not supported in site content")
            if token.type == "inline":
                self.check_inline(token.children, at)
            elif token.type == "heading_open":
                if token.tag < self.top_heading:
                    raise ContentError(f"{at}: sections here start at {'#' * int(self.top_heading[1])}")
                if token.tag > "h4":
                    raise ContentError(f"{at}: headings go no deeper than ####")
                text = "".join(child.content for child in tokens[index + 1].children)
                heading = self.unique_id(self.id_prefix + heading_id(text), token)
                token.attrSet("id", heading)
                if token.tag == self.top_heading:
                    sections.append((heading, text))
            elif token.type == "table_open":
                if heading is None:
                    raise ContentError(f"{at}: a table needs a heading above it to name it")
                output.append(raw(f'<div class="table-scroll" tabindex="0" role="region" aria-labelledby="{heading}">'))
                columns = []
            elif token.type == "th_open":
                token.attrSet("scope", "col")
                columns.append("".join(child.content for child in tokens[index + 1].children))
            elif token.type == "tr_open":
                row_header, labels = "open", iter(columns[1:])
            elif token.type == "td_open" and row_header == "open":
                # The first cell of a body row names the row.
                token.tag, row_header = "th", "close"
                token.attrSet("scope", "row")
            elif token.type == "td_open":
                token.attrSet("data-label", next(labels))
            elif token.type == "td_close" and row_header == "close":
                token.tag, row_header = "th", None
            if token.type == "fence":
                output.append(raw(self.fence(token, at)))
            else:
                output.append(token)
            if token.type == "table_close":
                output.append(raw("</div>"))
        return Rendered(
            self.parser.renderer.render(output, self.parser.options, {}), tuple(sections), summary, tuple(self.exhibits)
        )

    def fence(self, token, at):
        language = token.info.strip()
        if language in CODE_LANGUAGES:
            code = html.escape(token.content.removesuffix("\n"), quote=False)
            return f'<pre class="code"><code>{code}</code></pre>'
        if language not in COMPONENT_FIELDS:
            raise ContentError(
                f"{at}: a fence is a code block ({', '.join(sorted(CODE_LANGUAGES))}) or a component ({', '.join(COMPONENT_FIELDS)}), not {language!r}"
            )
        if self.chapter is None:
            raise ContentError(f"{at}: a {language} belongs in a manual chapter")
        try:
            fields = tomllib.loads(token.content)
        except tomllib.TOMLDecodeError as error:
            raise ContentError(f"{at}: {language}: {error}") from error
        checked_fields(f"{at}: {language}", fields, *COMPONENT_FIELDS[language])
        self.counts[language] += 1
        count = self.counts[language]
        if language == "exhibit":
            return self.exhibit(fields, count, token, at)
        element = self.unique_id(f"{language}-{self.chapter}-{count}", token)
        return (
            f'<aside class="{language}" aria-labelledby="{element}">\n'
            f'<p class="{language}-label" id="{element}">{language.capitalize()} / {html.escape(fields["title"])}</p>\n'
            f'<p class="{language}-text">{self.inline(fields["text"], at)}</p>\n'
            "</aside>"
        )

    def exhibit(self, fields, count, token, at):
        name = fields["renders"]
        exhibit = self.renders.exhibits.get(name)
        if exhibit is None:
            raise ContentError(f"{at}: exhibit renders {name!r} are not in site/renders/manifest.json")
        variants = exhibit.variants
        if len(variants) > 1 and "switch" not in fields:
            raise ContentError(f"{at}: an exhibit with several variants needs a switch label")
        self.exhibits.append(name)
        number = f"{self.chapter}-{count}"
        element = self.unique_id(f"exhibit-{number}", token)
        keys = [self.unique_id(f"{element}-{heading_id(variant.title)}", token) for variant in variants]
        switch = ""
        if len(variants) > 1:
            buttons = "".join(
                f'<button type="button" class="facet-option" data-variant-button="{key}" '
                f'aria-pressed="{"true" if index == 0 else "false"}">{html.escape(variant.title)}</button>'
                for index, (key, variant) in enumerate(zip(keys, variants, strict=True))
            )
            switch = (
                f'<div class="exhibit-switch" role="group" aria-label="{html.escape(fields["switch"])}" '
                f"data-exhibit-switch hidden>{buttons}</div>\n"
            )
        # Like the scenes, the renders carry no description: the caption says what they show.
        panels = "".join(
            f'<div class="exhibit-panel" id="{key}" data-variant="{key}">'
            f'<p class="exhibit-tag">{html.escape(variant.title)}</p>'
            + "".join(
                f'<img class="exhibit-{part}" src="{self.root}renders/{image.path}" width="{image.width}" '
                f'height="{image.height}" alt="" loading="lazy" decoding="async">'
                for part, image in (("frame", variant.frame), ("crop", variant.crop))
            )
            + "</div>"
            for key, variant in zip(keys, variants, strict=True)
        )
        return (
            f'<figure class="exhibit" id="{element}" data-exhibit>\n{switch}'
            f'<div class="exhibit-surround">{panels}</div>\n'
            f"<figcaption><b>Exhibit {number}</b> · {self.inline(fields['caption'], at)} "
            f"{render_credit(self.renders, exhibit)}</figcaption>\n"
            "</figure>"
        )


# Pages


def render(template, values):
    """Fill each {{name}} placeholder in one pass. A mistyped placeholder or one without a
    value stops the build."""
    malformed = STRAY_PLACEHOLDER.findall(PLACEHOLDER.sub("", template))
    if malformed:
        raise ValueError(f"malformed template placeholders: {malformed}")
    missing = set(PLACEHOLDER.findall(template)) - values.keys()
    if missing:
        raise ValueError(f"no value for template placeholders: {sorted(missing)}")
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def read_template(name):
    return (SITE / "templates" / name).read_text(encoding="utf-8")


def template_ids(name):
    """The ids a page of this template carries outside its content: the template's and base.html's."""
    return set(re.findall(r'\sid="([^"{]+)"', read_template("base.html") + read_template(name)))


def root_of(path):
    return "../" * path.count("/")


def facet_counts(stocks):
    """(facet, value, label, count) for every material and use."""
    counts = [
        ("material", key, material.label, sum(s.material == key for s in stocks)) for key, material in MATERIALS.items()
    ]
    counts += [("use", key, label, sum(s.use == key for s in stocks)) for key, label in USES.items()]
    return counts


def facet_bar(stocks):
    """The Stocks page's filters, shown by stocks.js."""
    groups = []
    for facet, label in (("material", "Material"), ("use", "Use")):
        buttons = [
            f'<button type="button" class="facet-option" data-facet="{facet}" data-value="" aria-pressed="true">'
            f'All <span class="facet-count">{len(stocks)}</span></button>'
        ]
        buttons += [
            f'<button type="button" class="facet-option" data-facet="{facet}" data-value="{value}" aria-pressed="false">'
            f'{name} <span class="facet-count">{count}</span></button>'
            for group, value, name, count in facet_counts(stocks)
            if group == facet
        ]
        # Where a row is too narrow for every choice it breaks between pairs, so none is left alone.
        pairs = "".join(
            f'<span class="facet-pair">{"".join(pair)}</span>' for pair in itertools.batched(buttons, 2, strict=False)
        )
        groups.append(
            f'<div class="facet" role="group" aria-label="Filter by {label.lower()}">'
            f'<span class="facet-label" aria-hidden="true">{label}</span>{pairs}</div>'
        )
    return '<div class="facets" data-facets hidden>' + "".join(groups) + "</div>"


def register(stocks, current):
    """The stocks by material and name, beside the sheet of the current one."""
    groups = []
    for key, material in MATERIALS.items():
        records = []
        for stock in stocks:
            if stock.material != key:
                continue
            mark = ' aria-current="page"' if stock.key == current else ""
            # Most stocks are for stills, so only the others say what they are for.
            note = "Default" if stock.default else USES[stock.use] if stock.use == "cine" else ""
            note = f' <span class="record-note">{note}</span>' if note else ""
            records.append(
                f'<li><a class="record" href="{stock.key}.html"{mark}><span>{html.escape(stock.name)}</span>{note}</a></li>'
            )
        groups.append(
            f'<div class="register-group">\n<p class="register-material" id="register-{key}"><span>{material.role}</span> '
            f'<span class="register-material-count">{len(records)}</span></p>\n'
            f'<ul aria-labelledby="register-{key}">\n' + "\n".join(records) + "\n</ul>\n</div>"
        )
    return (
        '<nav class="register" aria-label="Stocks">\n<div class="register-list" data-register-list>\n'
        + "\n".join(groups)
        + "\n</div>\n</nav>"
    )


def default_stocks(stocks):
    """The plug-in's default capture and print stocks."""
    film = next(stock for stock in stocks if stock.default and stock.material != "print")
    paper = next(stock for stock in stocks if stock.default and stock.material == "print")
    return film, paper


def stock_link(stock):
    return f'<a href="{stock.key}.html">{html.escape(stock.name)}</a>'


def maker_and_model(stock):
    maker, _, model = stock.name.partition(" ")
    return maker, model


def short_name(stock):
    """A stock's name without its maker, for the scene switch, where two have to fit side by side on a
    phone, and for the line under a stock picture."""
    return html.escape(maker_and_model(stock)[1].removeprefix("Professional "))


def sheet_path(stock):
    return f"stocks/{stock.key}.html"


def scenes_credit(render_set, current=None):
    """The film and print behind a sheet's scenes, each linked to its own sheet, except the sheet the
    reader is on."""

    def named(stock):
        return html.escape(stock.name) if stock is current else stock_link(stock)

    if render_set.paper is None:
        return f"{named(render_set.film)}, scanned without a print"
    return f"{named(render_set.film)} printed onto {named(render_set.paper)}"


def stock_counts(stocks):
    prints = sum(stock.material == "print" for stock in stocks)
    return f"{len(stocks) - prints} films / {prints} print materials"


def stock_groups(stocks, renders, root):
    """The Stocks page's pictures, by material: the landing page's scene through every stock."""
    groups = []
    for key, material in MATERIALS.items():
        pictures = []
        for stock in stocks:
            if stock.material != key:
                continue
            shown = renders.by_sheet[stock.key]
            line = USES[stock.use]
            if key == "print":
                line += f", printed from {short_name(shown.film)}"
            elif shown.paper is None:
                line += ", scanned without a print"
            else:
                line += f", printed onto {short_name(shown.paper)}"
            if stock.default:
                line += " · default"
            data = f' data-material="{key}" data-use="{stock.use}"'
            pictures.append(stock_picture(stock, renders, line, root, data))
        groups.append(
            f'<section aria-labelledby="{key}-title" data-stock-group>\n<div class="section-head">'
            f'<h2 class="section-title" id="{key}-title"><span class="marker" aria-hidden="true"></span>'
            f'{material.role}</h2><p class="section-meta" data-group-count>{len(pictures)} stocks</p></div>\n'
            '<ul class="stock-pictures on-dark">\n' + "\n".join(pictures) + "\n</ul>\n</section>"
        )
    return "\n".join(groups)


def stocks_page(stocks, renders):
    path = "stocks/index.html"
    film_default, print_default = default_stocks(stocks)
    values = {
        "root": root_of(path),
        "stock_counts": stock_counts(stocks),
        "stock_count": str(len(stocks)),
        "facets": facet_bar(stocks),
        "stock_groups": stock_groups(stocks, renders, root_of(path)),
        "film_default": stock_link(film_default),
        "print_default": stock_link(print_default),
        "spektrafilm_url": SPEKTRAFILM_URL,
        "author_url": AUTHOR_URL,
        "license_url": CC_BY_SA_URL,
    }
    return Page(
        path,
        "Stocks · Film-Juicer",
        f"The {len(stocks)} films and print materials in Film-Juicer, each with a specimen sheet "
        "plotted from its profile.",
        "stocks",
        render(read_template("stocks.html"), values),
    )


def grain_aside(stock):
    if stock.grain_bank is None:
        return ""
    notice = f"{REPOSITORY_FILES}Resources/grain/{quote(stock.grain_bank)}/NOTICE.md"
    return (
        '<aside aria-labelledby="grain-title">\n'
        '<h2 class="sheet-label" id="grain-title">Grain v2 data</h2>\n'
        f'<p><a href="{notice}">Sources and licences</a> for this stock’s grain data.</p>\n'
        "</aside>"
    )


def sheet_page(stock, stocks, renders):
    path = sheet_path(stock)
    role = [MATERIALS[stock.material].role, USES[stock.use]] + (["Default"] if stock.default else [])
    tabs = "".join(
        f'<button type="button" class="facet-option" data-chart-tab="{chart.slug}" '
        f'aria-pressed="{"true" if index == 0 else "false"}">{chart.tab}</button>'
        for index, chart in enumerate(CHARTS)
    )
    options = '<option value="">None</option>' + "".join(
        f'<optgroup label="{label}">'
        + "".join(
            f'<option value="{one.key}" data-switch-name="{short_name(one)}">{html.escape(one.name)}</option>'
            for one in stocks
            if one.key != stock.key and (one.material == "print") == printing
        )
        + "</optgroup>"
        for label, printing in (("Films", False), ("Print materials", True))
    )
    values = {
        "root": root_of(path),
        "register": register(stocks, stock.key),
        "role": " / ".join(role),
        "name": html.escape(stock.name),
        "switch_name": short_name(stock),
        "chart_tabs": tabs,
        "compare_options": options,
        "charts": "\n".join(chart_figure(chart, stock) for chart in CHARTS),
        "version": html.escape(stock.version),
        "spektrafilm_url": SPEKTRAFILM_URL,
        "author_url": AUTHOR_URL,
        "license_url": CC_BY_SA_URL,
        "grain": grain_aside(stock),
        "scenes_credit": scenes_credit(renders.by_sheet[stock.key], stock),
        "scenes": scene_figures(renders, renders.by_sheet[stock.key], root_of(path)),
        "render_version": html.escape(renders.version),
    }
    return Page(
        path,
        f"{stock.name} · Stocks · Film-Juicer",
        f"Specimen sheet for {stock.name}: spectral sensitivity, characteristic curves and spectral dye "
        "density, plotted from its profile.",
        "stocks",
        render(read_template("stock.html"), values),
    )


def scene_figures(renders, render_set, root):
    """One set's renders of the reference scenes, each with its scene number and title. By the
    owner's decision the renders carry no description: the empty alt marks them as decorative, so
    screen readers read the caption instead of the file name."""
    items = "".join(
        f'<li><figure class="scene"><img src="{root}renders/{image.path}" width="{image.width}" '
        f'height="{image.height}" alt="" loading="lazy" decoding="async">'
        f"<figcaption>Scene {number:02d} · {html.escape(scene.title)}</figcaption></figure></li>"
        for number, (scene, image) in enumerate(zip(renders.scenes, render_set.images, strict=True), 1)
    )
    return f'<ul class="scene-grid">{items}</ul>'


def rendered_stocks(renders, one):
    """The film, and the print where there is one, of a render, and the release that rendered it."""
    film = html.escape(one.film.name)
    stocks = f"{film} printed onto {html.escape(one.paper.name)}" if one.paper else film
    return f"{stocks} in Film-Juicer {html.escape(renders.version)}"


def render_credit(renders, one):
    """What rendered an exhibit, from the manifest."""
    return f"{rendered_stocks(renders, one)}, with all other settings at their defaults."


def comparison_side(image, side, root):
    """One side of the comparison. Like the scenes, it carries no description: the caption names
    both sides. A browser that dragged the picture itself would cancel the divider's drag."""
    return (
        f'<img class="comparison-{side}" src="{root}renders/{image.path}" width="{image.width}" '
        f'height="{image.height}" alt="" decoding="async" draggable="false">'
    )


def comparison_recipe(comparison):
    """The film, development and print of the comparison's after side, from the manifest."""
    recipe = comparison.film.name
    if comparison.development:
        recipe += f", {comparison.development}"
    if comparison.paper:
        recipe += f"{' and' if comparison.development else ''} printed onto {comparison.paper.name}"
    return html.escape(recipe, quote=False)


def process_photographs(renders, root):
    """The process photographs with their labels. Like the scenes, they carry no description."""
    process = renders.process
    return "\n".join(
        f'<li><img src="{root}renders/{image.path}" width="{image.width}" height="{image.height}" alt="" '
        f'loading="lazy" decoding="async"><span>{label}</span></li>'
        for image, label in ((process.negative, "Negative"), (process.finished, "Finished print"))
    )


def chain_stages():
    items = []
    for number, stage in enumerate(PROCESS_STAGES, 1):
        steps = "".join(f"<li>{html.escape(step)}</li>" for step in stage.steps)
        items.append(
            f'<li class="stage"><span class="stage-number" aria-hidden="true">{number:02d}</span>'
            f'<h3 class="stage-title">{stage.title}</h3><p class="stage-sub">{stage.subtitle}</p>'
            f'<ul class="stage-steps">{steps}</ul></li>'
        )
    return "\n".join(items)


def stock_picture(stock, renders, line, root, data=""):
    """The landing page's scene through one stock, with a line under its name. It links to the stock's
    sheet and is the render shown there. Like the scenes, it carries no description: the stock's name
    follows it."""
    image = renders.by_sheet[stock.key].images[renders.landing_stocks.scene]
    return (
        f'<li{data}><a class="stock-picture" href="{root}{sheet_path(stock)}"><img src="{root}renders/{image.path}" '
        f'width="{image.width}" height="{image.height}" alt="" loading="lazy" decoding="async">'
        f'<span class="stock-picture-name">{html.escape(stock.name)}</span> '
        f'<span class="stock-picture-material">{line}</span></a></li>'
    )


def stock_pictures(renders, root):
    """The landing page's one scene through several films."""
    items = []
    for film in renders.landing_stocks.films:
        shown = renders.by_sheet[film.key]
        material = MATERIALS[film.material].label
        if film.use == "cine":
            material = f"{USES[film.use]} {material.lower()}"
        if shown.paper is not None:
            material += f", printed onto {short_name(shown.paper)}"
        items.append(stock_picture(film, renders, material, root))
    return "\n".join(items)


def release_anchor(release):
    return f"v{release.version}"


def release_cards(releases, summaries, root):
    """The newest three releases as cards linking to their notes."""
    return "\n".join(
        f'<li class="release-card"><p class="release-card-meta">v{release.version} · {html.escape(release.kind)}</p>'
        f'<h3 class="release-card-title"><a href="{root}releases/index.html#{release_anchor(release)}">'
        f"{html.escape(release.title)}</a></h3>"
        f'<p class="release-card-summary">{summaries[release.version]}</p></li>'
        for release in releases[:3]
    )


def home_page(stocks, renders, releases, summaries, latest):
    path = "index.html"
    root = root_of(path)
    wavelengths = spectral_samples(stocks)
    values = {
        "root": root,
        "ruler_low": f"{axis_number(wavelengths[0])} nm",
        "ruler_high": f"{axis_number(wavelengths[-1])} nm",
        "sample_step": f"{css_number(100 / (len(wavelengths) - 1))}%",  # one short tick per sample
        "version": latest.version,
        "release_anchor": release_anchor(latest),
        "downloads": download_list(latest),
        "cuda": latest.requirements["cuda"],
        "spektrafilm_url": SPEKTRAFILM_URL,
        "author_url": AUTHOR_URL,
        "comparison_before": comparison_side(renders.comparison.before, "before", root),
        "comparison_after": comparison_side(renders.comparison.after, "after", root),
        "comparison_recipe": comparison_recipe(renders.comparison),
        "render_version": html.escape(renders.version),
        "stock_count": str(len(stocks)),
        "process_photographs": process_photographs(renders, root),
        "process_credit": f"{rendered_stocks(renders, renders.process)}.",
        "chain_stages": chain_stages(),
        "stock_counts": stock_counts(stocks),
        "stock_pictures": stock_pictures(renders, root),
        "release_cards": release_cards(releases, summaries, root),
    }
    return Page(
        path,
        "Film-Juicer · Film emulation for DaVinci Resolve",
        "Film-Juicer models photographic film inside DaVinci Resolve: how a stock responds to light, how it "
        "develops, and how it is printed and scanned.",
        "",
        render(read_template("home.html"), values),
    )


def chapter_path(chapter):
    return f"manual/{chapter.name}.html"


def chapter_page(chapter, rendered, chapters):
    path = chapter_path(chapter)
    position = chapters.index(chapter)
    index = "".join(
        f'<li><a href="#{element}"><b>{number:02d}</b> {html.escape(text)}</a></li>'
        for number, (element, text) in enumerate(rendered.sections, 1)
    )
    steps = ['<a class="chapter-step" href="index.html">← Return to the manual</a>']
    if position + 1 < len(chapters):
        following = chapters[position + 1]
        steps.append(
            f'<a class="chapter-step" href="{following.name}.html" rel="next">Next: {html.escape(following.title)} →</a>'
        )
    values = {
        "root": root_of(path),
        "number": chapter.number,
        "title": html.escape(chapter.title),
        "lede": html.escape(chapter.lede),
        "index": index,
        "body": rendered.html.strip("\n"),
        "steps": "".join(steps),
    }
    return Page(
        path,
        f"{chapter.title} · Manual · Film-Juicer",
        chapter.lede,
        "manual",
        render(read_template("chapter.html"), values),
    )


def manual_page(chapters, rendered):
    path = "manual/index.html"
    items = []
    for chapter in chapters:
        sections = "".join(
            f'<li><a href="{chapter.name}.html#{element}">{html.escape(text)}</a></li>'
            for element, text in rendered[chapter.number].sections
        )
        items.append(
            f'<li class="manual-chapter"><a class="manual-chapter-link" href="{chapter.name}.html">'
            f'<span class="manual-number">{chapter.number}</span>'
            f'<span class="manual-title">{html.escape(chapter.title)}</span></a>'
            f'<p class="manual-lede">{html.escape(chapter.lede)}</p>'
            f'<ol class="manual-sections">{sections}</ol></li>'
        )
    values = {"chapter_count": str(len(chapters)), "chapters": "\n".join(items)}
    return Page(
        path,
        "Manual · Film-Juicer",
        "The Film-Juicer manual: installation, the photographic process, colour management and project status.",
        "manual",
        render(read_template("manual.html"), values),
    )


def release_entry(release, rendered, latest):
    """One release's notes. The latest release has the landing page's download buttons, the others links."""
    anchor = release_anchor(release)
    downloads = ""
    links = []
    if release is latest:
        downloads = f"{download_list(release)}\n"
    else:
        links = [
            f'<a href="{download_url(release, asset)}">{label}</a>'
            for asset, label in ((release.windows, "Windows installer"), (release.linux, "Linux bundle"))
            if asset is not None
        ]
    links.append(f'<a href="{RELEASES_URL}/tag/{release.tag}">All files on GitHub</a>')
    requirements = ""
    if release.requirements is not None:
        needs = release.requirements
        linux = f" The Linux bundle needs glibc {needs['glibc']} or newer." if release.linux is not None else ""
        requirements = (
            f'<p class="release-needs">Needs an NVIDIA {needs["gpu"]} GPU or newer and a driver that supports '
            f"CUDA {needs['cuda']}.{linux}</p>\n"
        )
    return (
        f'<article class="release" id="{anchor}" aria-labelledby="{anchor}-title">\n'
        f'<p class="release-meta">v{release.version} · {html.escape(release.kind)} · '
        f'<time datetime="{release.date.isoformat()}">{release.date.day} {release.date:%B %Y}</time></p>\n'
        f'<h2 class="release-title" id="{anchor}-title">{html.escape(release.title)}</h2>\n'
        f"{rendered.html}{requirements}{downloads}"
        f'<p class="release-links">{" · ".join(links)}</p>\n'
        "</article>"
    )


def releases_page(releases, rendered, latest):
    path = "releases/index.html"
    index = "".join(
        f'<li><a href="#{release_anchor(release)}"><b>v{release.version}</b> '
        f"<span>{html.escape(release.title)}</span></a></li>"
        for release in releases
    )
    values = {
        "root": root_of(path),
        "release_count": str(len(releases)),
        "index": index,
        "releases": "\n".join(release_entry(release, rendered[release.version], latest) for release in releases),
    }
    return Page(
        path,
        "Release notes · Film-Juicer",
        "Every Film-Juicer release, newest first, with its downloads.",
        "releases",
        render(read_template("releases.html"), values),
    )


def site_pages(stocks, renders):
    """Every page: the content is loaded and rendered here, so a content error stops the build
    before anything is written."""
    chapters = load_chapters()
    releases = load_releases()
    latest = latest_release(releases)
    values = content_values(stocks, latest)
    parser = markdown_parser()
    chapter_ids = template_ids("chapter.html")
    chapter_bodies = {
        chapter.number: MarkdownPage(
            parser,
            chapter.where,
            chapter.body_line,
            chapter_ids,
            chapter.number,
            renders,
            root_of(chapter_path(chapter)),
        ).render(filled(chapter.where, chapter.body, values))
        for chapter in chapters
    }
    shown = {exhibit for rendered in chapter_bodies.values() for exhibit in rendered.exhibits}
    for exhibit in renders.exhibits:
        if exhibit not in shown:
            raise RenderError(f"manifest.json: exhibit {exhibit!r} is in no chapter")
    # Every release shares one page, with the anchor and title ids release_entry gives each.
    anchors = [release_anchor(release) for release in releases]
    release_ids = template_ids("releases.html") | {*anchors, *(f"{anchor}-title" for anchor in anchors)}
    release_bodies = {
        release.version: MarkdownPage(
            parser,
            release.where,
            release.body_line,
            release_ids,
            id_prefix=f"{release_anchor(release)}-",
            top_heading="h3",
        ).render(filled(release.where, release.body, values))
        for release in releases
    }
    for release in releases:
        if release_bodies[release.version].summary is None:
            raise ContentError(f"{release.where}: release notes open with a paragraph, their summary")
    summaries = {version: rendered.summary for version, rendered in release_bodies.items()}
    return [
        home_page(stocks, renders, releases, summaries, latest),
        stocks_page(stocks, renders),
        *(sheet_page(stock, stocks, renders) for stock in stocks),
        manual_page(chapters, chapter_bodies),
        *(chapter_page(chapter, chapter_bodies[chapter.number], chapters) for chapter in chapters),
        releases_page(releases, release_bodies, latest),
    ]


def section_links(page):
    """The header's and footer's links: the current section is marked, as the page itself on its index."""
    links = []
    for section, label, index in SECTIONS:
        current = ""
        if page.section == section:
            current = ' aria-current="page"' if page.path == index else ' aria-current="true"'
        links.append(f'<a class="site-nav-link" href="{root_of(page.path)}{index}"{current}>{label}</a>')
    return "\n".join(links)


def render_page(page):
    values = {
        "title": html.escape(page.title),
        "description": html.escape(page.description),
        "root": root_of(page.path),
        "section_links": section_links(page),
        "repository_url": REPOSITORY_URL,
        "main": page.main.strip("\n"),
    }
    return render(read_template("base.html"), values)


def prepare_output(output):
    if output.is_relative_to(SITE):
        raise RuntimeError(f"{output} is inside {SITE}; the site cannot be built into its own source")
    if output.exists():
        if not (output / OUTPUT_MARKER).is_file() and any(output.iterdir()):
            raise RuntimeError(f"{output} is not empty and was not written by build-site.py; not replacing it")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / OUTPUT_MARKER).write_bytes(b"")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build(output=DEFAULT_OUTPUT):
    """Write the complete site to output, replacing an earlier build there. Every page and
    data file is rendered before the earlier build is removed, so a failure leaves it intact."""
    output = Path(output).resolve()
    stocks = load_stocks()
    renders = load_renders(stocks)
    stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
    files = {"assets/css/site.css": corner_tokens_css() + "\n" + stylesheet}
    for stock in stocks:
        data = json.dumps(compare_data(stock, renders), ensure_ascii=False, separators=(",", ":"))
        files[f"assets/data/compare/{stock.key}.json"] = data + "\n"
    for page in site_pages(stocks, renders):
        files[page.path] = render_page(page)
    prepare_output(output)
    shutil.copytree(SITE / "assets", output / "assets", copy_function=shutil.copyfile)
    for image in sorted(render_paths(renders)):
        (output / "renders" / image).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RENDERS / image, output / "renders" / image)
    for path, text in files.items():
        write_text(output / path, text)
    return output


# README assets: SVG figures for the repository README under Resources/readme/. GitHub loads
# no fonts into images, so text is outlined from Jost. --readme-assets writes them and the
# README's generated sections: the stock table, and the fragments under site/content/readme/
# filled from the latest release and render manifest. --check compares all of them with a
# fresh render. Both need fonttools (scripts/site-requirements.txt).

README = ROOT / "README.md"
README_ASSETS = ROOT / "Resources" / "readme"
JOST = SITE / "assets" / "fonts" / "Jost-Variable.ttf"
SITE_REQUIREMENTS = ROOT / "scripts" / "site-requirements.txt"
JOST_WEIGHTS = (200, 300, 400, 500, 600)
X_ADVANCE = 0x0004  # the OpenType ValueFormat bit for an advance adjustment
README_FRAGMENTS = CONTENT / "readme"
README_SECTION_START = re.compile(r"<!-- ([a-z-]+): written by scripts/build-site\.py --readme-assets -->")
# Exported from social-preview.svg with the command in site/README.md, for the owner to
# upload in the repository settings; --check confirms it is there at the upload size.
SOCIAL_PREVIEW_PNG = ("social-preview.png", 1280, 640)
# Profile figures in the README: one capture film and one print paper.
README_PROFILES = ("kodak_portra_800", "kodak_ektacolor_edge")
README_PANEL_PLOT_HEIGHT = 180.0
RUST = "#c44b2b"


class Paper(NamedTuple):
    """Colours of the social preview: the site's palette. Other sites show it, so it brings its own
    ground."""

    ground: str
    ink: str
    muted: str
    rust: str  # the wordmark's second half
    line: str
    grid: str
    circle: str
    tick: str
    tick_fine: str


PAPER = Paper(
    ground="#f4f3ef",
    ink="#343230",
    muted="#6b6661",
    rust=RUST,
    line="#d8d3cc",
    grid="rgba(119,114,109,.11)",
    circle="rgba(119,114,109,.18)",
    tick="rgba(119,114,109,.5)",
    tick_fine="rgba(119,114,109,.32)",
)


class Theme(NamedTuple):
    """Colours of the light or dark README assets: GitHub's own page, text and line colours, with
    rust and the dyes as the only colours of ours."""

    name: str  # file name suffix
    ground: str | None  # None leaves the page showing through
    ink: str
    muted: str
    rust: str  # the wordmark's second half
    line: str
    tick: str
    tick_fine: str
    label: str  # small rust text
    chart_grid: str
    chart_axis: str
    dyes: tuple[
        str, str, str
    ]  # LAYERS order; each trio checked for colour-blind separation and 3:1 contrast on GitHub's pages


# GitHub's light themes all have a white page, so an opaque white ground is invisible there and keeps
# the drawing readable anywhere else. Its dark themes have three different pages, which only a
# transparent ground suits.
THEMES = (
    Theme(
        "light",
        ground="#ffffff",
        ink="#1f2328",
        muted="#59636e",
        rust=RUST,
        line="#d1d9e0",
        tick="#818b98",
        tick_fine="#b5bec8",
        label="#b3411f",
        chart_grid="#e6eaef",
        chart_axis="#b5bec8",
        dyes=("#0085a6", "#8e2f63", "#b07d14"),
    ),
    Theme(
        "dark",
        ground=None,
        ink="#f0f6fc",
        muted="#9198a1",
        rust="#e5633f",
        line="#3d444d",
        tick="#818b98",
        tick_fine="#59636e",
        label="#e8714d",
        chart_grid="rgba(145,152,161,.2)",
        chart_axis="#656c76",
        dyes=("#0f9bc4", "#cc5794", "#bf9220"),
    ),
)


TAGLINE = "Exposed, developed, printed, scanned."


class Face:
    """One weight of Jost: advances, kerning and outlines in font units."""

    def __init__(self, font, weight):
        from fontTools.varLib.instancer import instantiateVariableFont

        static = instantiateVariableFont(font, {"wght": weight})
        self.weight = weight
        self.units = static["head"].unitsPerEm
        self.ascent, self.descent = static["hhea"].ascent, -static["hhea"].descent
        self.cmap = static.getBestCmap()
        self.metrics = static["hmtx"].metrics
        self.glyphs = static.getGlyphSet()
        self.kerning = kerning_lookups(static)

    def kern(self, left, right):
        """The kern feature's adjustment between two glyphs: in each lookup, the first subtable
        whose coverage holds the left glyph applies."""
        total = 0
        for subtables in self.kerning:
            for coverage, subtable in subtables:
                if left in coverage:
                    first = subtable.ClassDef1.classDefs.get(left, 0)
                    second = subtable.ClassDef2.classDefs.get(right, 0)
                    value = subtable.Class1Record[first].Class2Record[second].Value1
                    total += getattr(value, "XAdvance", 0) or 0
                    break
        return total

    def placed(self, text, tracking):
        """Each glyph with its x offset, and the run's advance: kerning, then CSS letter-spacing
        (tracking, in em) after every glyph. Kerning is Jost's only default feature; its GSUB holds
        ss01 and tnum, which browsers leave off."""
        names = []
        for character in text:
            if ord(character) not in self.cmap:
                raise ValueError(f"{JOST.name} has no glyph for {character!r} in {text!r}")
            names.append(self.cmap[ord(character)])
        x, glyphs = 0.0, []
        for index, name in enumerate(names):
            glyphs.append((name, x))
            x += self.metrics[name][0] + tracking * self.units
            if index + 1 < len(names):
                x += self.kern(name, names[index + 1])
        return glyphs, x

    def width(self, text, size, tracking=0.0):
        return self.placed(text, tracking)[1] * size / self.units

    def outline(self, name):
        """A glyph's outline in font units, y up; empty for a blank glyph such as the space."""
        from fontTools.pens.svgPathPen import SVGPathPen

        pen = SVGPathPen(self.glyphs, ntos=svg_number)
        self.glyphs[name].draw(pen)
        return pen.getCommands()

    def line_height(self, size):
        """CSS line-height: normal."""
        return (self.ascent + self.descent) * size / self.units

    def baseline(self, top, size, line_height=None):
        """The baseline in a line box that starts at top, as CSS centres the glyphs in it;
        line_height is a multiple of size, or None for normal."""
        box = self.line_height(size) if line_height is None else line_height * size
        return top + (box - self.line_height(size)) / 2 + self.ascent * size / self.units


def kerning_lookups(font):
    """The kern feature's lookups in order, each a list of its pair subtables with their coverage
    as a set. Jost kerns by class-based pair positioning that adjusts the first glyph's advance;
    any other form stops the render rather than being set wrongly."""
    gpos = font["GPOS"].table
    indices = sorted(
        {
            index
            for record in gpos.FeatureList.FeatureRecord
            if record.FeatureTag == "kern"
            for index in record.Feature.LookupListIndex
        }
    )
    lookups = []
    for index in indices:
        lookup = gpos.LookupList.Lookup[index]
        subtables = []
        for subtable in lookup.SubTable:
            if lookup.LookupType != 2 or subtable.Format != 2:
                raise ValueError(
                    f"{JOST.name} kern lookup {index}: type {lookup.LookupType} format {subtable.Format} is not handled"
                )
            if subtable.ValueFormat1 not in (0, X_ADVANCE) or subtable.ValueFormat2 != 0:
                raise ValueError(
                    f"{JOST.name} kern lookup {index}: value formats {subtable.ValueFormat1} and "
                    f"{subtable.ValueFormat2} adjust more than the first glyph's advance"
                )
            subtables.append((set(subtable.Coverage.glyphs), subtable))
        lookups.append(subtables)
    return lookups


def jost_faces():
    """Every Jost weight the README assets use. --check compares the figures byte for byte, so only
    the pinned fonttools may draw them."""
    install = "python -m pip install -r scripts/site-requirements.txt"
    try:
        import fontTools
        from fontTools.ttLib import TTFont
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(f"the README assets need fonttools: {install}") from error

    pin = re.search(r"^fonttools==(\S+)$", SITE_REQUIREMENTS.read_text(encoding="utf-8"), re.MULTILINE)
    if pin is None:
        raise ValueError(f"{SITE_REQUIREMENTS.name}: expected a line fonttools==<version>")
    if fontTools.version != pin.group(1):
        raise RuntimeError(
            f"the README assets are drawn with fonttools {pin.group(1)}, pinned in {SITE_REQUIREMENTS.name}, "
            f"but this environment has {fontTools.version}: {install}"
        )
    font = TTFont(JOST)
    return {weight: Face(font, weight) for weight in JOST_WEIGHTS}


class Typesetter:
    """Outlined Jost for one SVG document: each glyph it sets is defined once, in font units,
    and placed with <use> wherever it appears."""

    def __init__(self, faces):
        self.faces = faces
        self.glyph_ids = {}  # (weight, glyph name) -> element id, or None for a blank glyph
        self.definitions = []

    def glyph(self, face, name):
        key = (face.weight, name)
        if key not in self.glyph_ids:
            outline = face.outline(name)
            self.glyph_ids[key] = f"g{len(self.definitions) + 1}" if outline else None
            if outline:
                self.definitions.append(f'<path id="{self.glyph_ids[key]}" d="{outline}"/>')
        return self.glyph_ids[key]

    def line(self, text, x, baseline, size, weight, fill, tracking=0.0, anchor="start"):
        """One line of text with x at its start, middle or end. data-text and data-size carry
        the words and pixel size for review and tests; the image's title and description
        carry them for readers."""
        face = self.faces[weight]
        glyphs, advance = face.placed(text, tracking)
        scale = size / face.units
        x -= {"start": 0.0, "middle": 0.5, "end": 1.0}[anchor] * advance * scale
        uses = []
        for name, offset in glyphs:
            glyph = self.glyph(face, name)
            if glyph:
                uses.append(f'<use href="#{glyph}"' + (f' x="{svg_number(offset)}"' if offset else "") + "/>")
        return (
            f'<g data-text="{html.escape(text)}" data-size="{svg_number(size)}" fill="{fill}" '
            f'transform="matrix({scale:.6g} 0 0 {-scale:.6g} {svg_number(x)} {svg_number(baseline)})">'
            + "".join(uses)
            + "</g>"
        )

    def defs(self):
        return "<defs>" + "".join(self.definitions) + "</defs>"


def wrap(face, text, size, width, tracking=0.0):
    """Words in lines no wider than width, breaking at spaces as a browser does."""
    lines, line = [], ""
    for word in text.split(" "):
        candidate = f"{line} {word}" if line else word
        if line and face.width(candidate, size, tracking) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return [*lines, line]


def corner_rect(x, y, width, height, radius):
    """A rectangle with four continuous corners, as SVG path data from the same outline as the
    CSS tokens. The radius shrinks to min(width, height) / (2 × CORNER_START) on a small box,
    so the curves never overlap."""
    radius = min(radius, min(width, height) / (2 * CORNER_START))

    def place(coordinate, origin, extent):
        side, distance = coordinate
        return svg_number(origin + distance if side == "near" else origin + extent - distance)

    def point(coordinates):
        return f"{place(coordinates[0], x, width)} {place(coordinates[1], y, height)}"

    commands = []
    for command, *points in corner_outline(radius):
        match command:
            case "from":
                commands.append(f"M{point(points[0])}")
            case "hline":
                commands.append(f"H{place(points[0], x, width)}")
            case "vline":
                commands.append(f"V{place(points[0], y, height)}")
            case "curve":
                commands.append("C" + " ".join(point(one) for one in points))
    return "".join(commands) + "Z"


def svg_document(width, height, title, description, setter, parts, attributes=""):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc"{attributes}>\n'
        f'<title id="title">{html.escape(title)}</title>\n'
        f'<desc id="desc">{html.escape(description)}</desc>\n'
        f"{setter.defs()}\n" + "\n".join(parts) + "\n</svg>\n"
    )


def page_ground(theme, width, height):
    """The README drawing's ground, for a theme that has one."""
    return [f'<path fill="{theme.ground}" d="M0 0h{width}v{height}h-{width}Z"/>'] if theme.ground else []


# Banner and social preview: the FJ mark and kicker, the title, the exposure ruler and the tagline
# beside the picture frame. The social preview sets them on paper, over a grid and a hairline
# circle. The parts both share take their colours from a Theme or from PAPER.


def backdrop(width, height, grid_left, circle_left, circle_top, circle_size):
    """The ground, the grid over the right side and the hairline circle. Grid lines are 1 px,
    47 px into each 48 px tile: columns from grid_left, rows up from the bottom edge. The
    circle has a 1 px border outside a circle_size box, as CSS draws it."""
    columns = "".join(
        f"M{svg_number(grid_left + x)} 0h1v{height}h-1Z" for x in range(47, math.ceil(width - grid_left), 48)
    )
    rows = "".join(
        f"M{svg_number(grid_left)} {y}H{width}v1H{svg_number(grid_left)}Z" for y in range(height - 48, -1, -48)
    )
    centre = circle_size / 2 + 1
    return [
        f'<path fill="{PAPER.ground}" d="M0 0h{width}v{height}h-{width}Z"/>',
        f'<path fill="{PAPER.grid}" d="{columns}{rows}"/>',
        f'<circle cx="{svg_number(circle_left + centre)}" cy="{svg_number(circle_top + centre)}" '
        f'r="{svg_number(circle_size / 2 + 0.5)}" fill="none" stroke="{PAPER.circle}"/>',
    ]


def mark_row(setter, colours, x, top, kicker, kicker_weight=600):
    """The rust FJ block, 60 px square, and the kicker beside it, both centred on the block."""
    face = setter.faces[600]
    baseline = face.baseline(top + 30 - face.line_height(28) / 2, 28)
    return [
        f'<path fill="{RUST}" d="M{svg_number(x)} {svg_number(top)}h60v60h-60Z"/>',
        setter.line("FJ", x + 30, baseline, 28, 600, "#ffffff", -0.05, "middle"),
        setter.line(kicker, x + 76, baseline, 28, kicker_weight, colours.muted, 0.08),
    ]


def title_line(setter, colours, x, baseline, size, words):
    """Title words set one after another on a baseline; words are (text, weight, rust)."""
    parts = []
    for text, weight, rust in words:
        parts.append(setter.line(text, x, baseline, size, weight, colours.rust if rust else colours.ink, -0.01))
        x += setter.faces[weight].width(text, size, -0.01)
    return parts


def ruler(colours, x, top, width, intervals=80):
    """The exposure scale under the title: fine and coarse ticks, its base line and the rust mark."""
    bottom = top + 12
    fine = "".join(
        f"M{svg_number(x + index * width / intervals)} {svg_number(bottom - 4)}h1v4h-1Z" for index in range(intervals)
    )
    coarse = "".join(f"M{svg_number(x + index * width / 8)} {svg_number(bottom - 9)}h1v9h-1Z" for index in range(8))
    return [
        f'<path fill="{colours.tick_fine}" d="{fine}"/>',
        f'<path fill="{colours.tick}" d="{coarse}"/>',
        f'<path fill="{colours.line}" d="M{svg_number(x)} {svg_number(bottom)}h{svg_number(width)}v1h-{svg_number(width)}Z"/>',
        f'<path fill="{RUST}" d="M{svg_number(x + 0.575 * width)} {svg_number(bottom - 4)}h40v7h-40Z"/>',
    ]


def framed_photo(photo, x, y, width, height):
    """A JPEG photograph in a continuous-corner frame, scaled to cover it, centred, and trimmed
    where it overflows. A browser draws an SVG used as an image without loading any file it
    links to, so the photograph is embedded."""
    data = base64.b64encode(photo).decode("ascii")
    box = f'x="{svg_number(x)}" y="{svg_number(y)}" width="{svg_number(width)}" height="{svg_number(height)}"'
    return [
        f'<clipPath id="photo-frame"><path d="{corner_rect(x, y, width, height, 12)}"/></clipPath>',
        f'<image href="data:image/jpeg;base64,{data}" {box} preserveAspectRatio="xMidYMid slice" '
        'clip-path="url(#photo-frame)"/>',
    ]


def banner(faces, theme, photo):
    """The title and portrait line up with the README's left and right text edges."""
    setter = Typesetter(faces)
    width, height, frame_width, size = 1168, 351, 468, 124
    parts = page_ground(theme, width, height)
    parts += mark_row(setter, theme, 0, 0, "OPENFX FOR DAVINCI RESOLVE", kicker_weight=500)
    title_top = 60 + 48
    words = (("FILM-", 200, False), ("JUICER", 300, True))
    # The F's stem, not the space before it, starts at the edge.
    bearing = faces[200].metrics["F"][1] * size / faces[200].units
    parts += title_line(setter, theme, -bearing, faces[200].baseline(title_top, size, 0.86), size, words)
    ruler_top = title_top + 0.86 * size + 36
    parts += ruler(theme, 0, ruler_top, width - frame_width - 48)
    tagline_top = ruler_top + 13 + 32
    parts.append(setter.line(TAGLINE, 0, faces[400].baseline(tagline_top, 32, 1.2), 32, 400, theme.ink))
    parts += framed_photo(photo, width - frame_width, 0, frame_width, height)
    description = f"Film-Juicer, OpenFX for DaVinci Resolve. {TAGLINE}"
    return svg_document(width, height, "Film-Juicer", description, setter, parts)


def compact_banner(faces, theme, photo):
    """Two lines leave room for a taller portrait. The introduction names Resolve below."""
    setter = Typesetter(faces)
    width, height, frame_width, size = 600, 300, 276, 98
    parts = page_ground(theme, width, height)
    parts += mark_row(setter, theme, 0, 0, "OPENFX", kicker_weight=500)
    # Align the F's stem and the tail of the J with the left edge.
    for word, weight, baseline, colour in (("FILM-", 200, 154, theme.ink), ("JUICER", 300, 240, theme.rust)):
        face = faces[weight]
        bearing = face.metrics[word[0]][1] * size / face.units
        parts.append(setter.line(word, -bearing, baseline, size, weight, colour, -0.01))
    parts += ruler(theme, 0, 283, width - frame_width - 32, intervals=32)
    parts += framed_photo(photo, width - frame_width, 0, frame_width, height)
    return svg_document(width, height, "Film-Juicer", "Film-Juicer, OpenFX for DaVinci Resolve.", setter, parts)


def social_preview(faces, photo):
    """The repository's link-card image, 1280 × 640, with photo in its frame: nothing in it is
    under 28 px."""
    setter = Typesetter(faces)
    width, height, margin, column = 1280, 640, 56, 600
    parts = backdrop(width, height, 0.46 * width, 330, -240, 600)
    parts += mark_row(setter, PAPER, margin, margin, "OPENFX · DAVINCI RESOLVE")
    title_top = margin + 60 + 34
    line = 0.86 * 136
    parts += title_line(setter, PAPER, margin, faces[200].baseline(title_top, 136, 0.86), 136, (("FILM-", 200, False),))
    parts += title_line(
        setter, PAPER, margin, faces[300].baseline(title_top + line, 136, 0.86), 136, (("JUICER", 300, True),)
    )
    ruler_top = title_top + 2 * line + 28
    parts += ruler(PAPER, margin, ruler_top, column)
    tagline_top = ruler_top + 13 + 24
    parts.append(setter.line(TAGLINE, margin, faces[300].baseline(tagline_top, 30, 1.2), 30, 300, PAPER.ink))
    credit_top = height - margin - faces[600].line_height(28)
    parts.append(
        setter.line("BUILT ON SPEKTRAFILM", margin, faces[600].baseline(credit_top, 28), 28, 600, PAPER.muted, 0.08)
    )
    frame_left = margin + column + 56
    parts += framed_photo(photo, frame_left, margin, width - margin - frame_left, height - 2 * margin)
    description = f"Film-Juicer, OpenFX for DaVinci Resolve. {TAGLINE} Built on spektrafilm."
    return svg_document(width, height, "Film-Juicer", description, setter, parts)


# The process figure: the four stages.


def process_description():
    """The process figure's description, which the README repeats as the figure's alt text."""
    stages = " ".join(f"{number:02d} {stage.title}: {stage.details}." for number, stage in enumerate(PROCESS_STAGES, 1))
    return f"Film-Juicer pipeline. {stages}"


def process_figure(faces, theme, *, compact=False):
    """Four stages in one row on desktop or two rows in a narrow README."""
    setter = Typesetter(faces)
    width, columns, size = (360, 2, 17) if compact else (830, 4, 14)
    gap = 28
    column = (width - (columns - 1) * gap) / columns
    body, top, bottom = [], 0.0, 0.0
    for index, stage in enumerate(PROCESS_STAGES):
        if index and index % columns == 0:
            top = bottom + gap
        left, y = (index % columns) * (column + gap), top
        body.append(setter.line(f"{index + 1:02d}", left, faces[600].baseline(y, 14), 14, 600, theme.label, 0.1))
        y += faces[600].line_height(14) + 4
        body.append(setter.line(stage.title.upper(), left, faces[600].baseline(y, 18), 18, 600, theme.ink))
        y += faces[600].line_height(18) + 4
        for line in wrap(faces[400], stage.details[:1].upper() + stage.details[1:], size, column):
            body.append(setter.line(line, left, faces[400].baseline(y, size, 1.35), size, 400, theme.muted))
            y += size * 1.35
        bottom = max(bottom, y)
    height = math.ceil(bottom)
    dividers = "".join(
        f"M{svg_number(index * (column + gap) - gap / 2)} 0h1V{height}h-1Z" for index in range(1, columns)
    )
    body.append(f'<path fill="{theme.line}" d="{dividers}"/>')
    parts = page_ground(theme, width, height) + body
    return svg_document(width, height, "Film-Juicer pipeline", process_description(), setter, parts)


# Profile figures: the three specimen-sheet charts of one stock, from its stored samples.


def series_style(theme, slug):
    """Stroke for a series, as the specimen sheets draw it."""
    match slug:
        case "min":
            return f'stroke="{theme.muted}" stroke-dasharray="6 5"'
        case "mid":
            return f'stroke="{theme.ink}" stroke-dasharray="1 5"'
    return f'stroke="{theme.dyes["cmy".index(slug)]}"'


def legend(setter, theme, items, left, top, width):
    """Swatch-and-label items flowing in lines across width; returns the parts and the bottom."""
    face, size, gap, swatch = setter.faces[400], 14, 18, 22
    line_height = face.line_height(size) + 4
    parts, x, y = [], left, top
    for slug, label in items:
        item = swatch + 8 + face.width(label, size)
        if x > left and x + item > left + width:
            x, y = left, y + line_height
        baseline = face.baseline(y, size)
        parts.append(
            f'<path fill="none" stroke-width="2" stroke-linecap="round" {series_style(theme, slug)} '
            f'd="M{svg_number(x + 1)} {svg_number(baseline - 5)}H{svg_number(x + swatch - 1)}"/>'
        )
        parts.append(setter.line(label, x + swatch + 8, baseline, size, 400, theme.muted))
        x += item + gap
    return parts, y + line_height


def axis_caption(chart):
    return f"{chart.y.title} / {chart.x.title}"


def profile_panel(setter, theme, chart, stock, left, top, width, caption_lines):
    """One chart: title, axis names, ticks, the stored lines and their direct labels; returns the
    parts and the bottom."""
    faces = setter.faces
    xs, series = chart_series(chart, stock)
    parts = []
    y = top
    parts.append(setter.line(chart.title.upper(), left, faces[600].baseline(y, 14), 14, 600, theme.ink, 0.1))
    y += faces[600].line_height(14)
    for line in wrap(faces[400], axis_caption(chart), 14, width):
        parts.append(setter.line(line, left, faces[400].baseline(y, 14), 14, 400, theme.muted))
        y += faces[400].line_height(14)
    # Room above the plot for the letter of a peak at the top of the axis.
    y = top + faces[600].line_height(14) + caption_lines * faces[400].line_height(14) + 16
    plot = Plot(left + 30, left + width - 14, y, y + README_PANEL_PLOT_HEIGHT)
    parts.append(f'<path fill="none" stroke="{theme.chart_grid}" d="{grid_path(chart, plot)}"/>')
    parts.append(f'<path data-axes="{chart.slug}" fill="none" stroke="{theme.chart_axis}" d="{axis_path(plot)}"/>')
    face = faces[400]
    for tick in chart.y.ticks:
        middle = axis_position(chart.y, tick, plot.bottom, plot.top)
        baseline = face.baseline(middle - face.line_height(14) / 2, 14)
        parts.append(setter.line(axis_number(tick), plot.left - 6, baseline, 14, 400, theme.muted, 0, "end"))
    for tick in chart.x.ticks:
        position = axis_position(chart.x, tick, plot.left, plot.right)
        baseline = face.baseline(plot.bottom + 4, 14)
        parts.append(setter.line(axis_number(tick), position, baseline, 14, 400, theme.muted, 0, "middle"))
    layers = series[: len(LAYERS)]
    for one in [*series[len(LAYERS) :], *layers]:
        parts.append(
            f'<path data-chart="{chart.slug}" data-series="{one.slug}" fill="none" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" {series_style(theme, one.slug)} '
            f'd="{series_path(chart, xs, one.values, plot)}"/>'
        )
    for label in direct_labels(chart, xs, series, plot):
        parts.append(
            setter.line(label.name, label.x + label.dx, label.y + label.dy, 14, 600, theme.ink, 0, label.anchor)
        )
    return parts, plot.bottom + 4 + face.line_height(14)


def profile_figure(faces, theme, stock):
    """Spectral sensitivity, characteristic curves and spectral dye density of one stock, plotted
    unmodified from its profile on the specimen sheets' shared axes, at 830 px."""
    setter = Typesetter(faces)
    width, gap = 830, 18
    parts = []
    y = 0.0
    kicker = MATERIALS[stock.material].role.upper()
    parts.append(setter.line(kicker, 0, faces[600].baseline(y, 14), 14, 600, theme.label, 0.14))
    y += faces[600].line_height(14) + 4
    parts.append(setter.line(stock.name.upper(), 0, faces[300].baseline(y, 30, 1.0), 30, 300, theme.ink))
    y += 30 + 14
    density = next(chart for chart in CHARTS if chart.slug == "density")
    items = [(one.slug, one.legend) for one in chart_series(density, stock)[1]]
    legend_parts, y = legend(setter, theme, items, 0, y, width)
    parts += legend_parts
    y += 20
    panel_width = (width - (len(CHARTS) - 1) * gap) / len(CHARTS)
    caption_lines = max(len(wrap(faces[400], axis_caption(chart), 14, panel_width)) for chart in CHARTS)
    bottoms = []
    for index, chart in enumerate(CHARTS):
        left = index * (panel_width + gap)
        panel, bottom = profile_panel(setter, theme, chart, stock, left, y, panel_width, caption_lines)
        parts += panel
        bottoms.append(bottom)
    y = max(bottoms) + 16
    parts.append(setter.line(provenance(stock), 0, faces[400].baseline(y, 14), 14, 400, theme.muted))
    y += faces[400].line_height(14)
    height = math.ceil(y)
    summaries = [chart_summary(chart, stock, *chart_series(chart, stock)) for chart in CHARTS]
    attributes = (
        f' data-profile="{stock.key}" data-profile-version="{html.escape(stock.version)}" '
        f'data-profile-digest="{stock.digest}"'
    )
    title = f"{stock.name}: profile curves"
    description = " ".join([*summaries, provenance(stock)])
    return svg_document(
        width, height, title, description, setter, page_ground(theme, width, height) + parts, attributes
    )


def readme_assets(stocks, faces, renders):
    """Every generated README asset by file name under Resources/readme/, with the banner and
    social preview photographs that renders names."""
    by_key = {stock.key: stock for stock in stocks}
    missing = [key for key in README_PROFILES if key not in by_key]
    if missing:
        raise ProfileError(f"README_PROFILES names {', '.join(missing)}, which Resources/profiles does not hold")
    banner_photo, preview_photo = (
        (RENDERS / image.path).read_bytes() for image in (renders.banner, renders.social_preview)
    )
    files = {"social-preview.svg": social_preview(faces, preview_photo)}
    for theme in THEMES:
        files[f"banner-{theme.name}.svg"] = banner(faces, theme, banner_photo)
        files[f"banner-compact-{theme.name}.svg"] = compact_banner(faces, theme, banner_photo)
        files[f"process-{theme.name}.svg"] = process_figure(faces, theme)
        files[f"process-compact-{theme.name}.svg"] = process_figure(faces, theme, compact=True)
        for key in README_PROFILES:
            files[f"{key}-{theme.name}.svg"] = profile_figure(faces, theme, by_key[key])
    return files


def readme_markers(name):
    return f"<!-- {name}: written by scripts/build-site.py --readme-assets -->", f"<!-- /{name} -->"


def readme_sections(stocks, renders):
    """The README's generated sections by marker name."""
    values = content_values(stocks, latest_release(load_releases()))
    comparison = renders.comparison
    values.update(
        before=comparison.before.path,
        after=comparison.after.path,
        render_version=renders.version,
        recipe=comparison_recipe(comparison),
    )
    sections = {"stock-table": stock_table(stocks)}
    for path in sorted(README_FRAGMENTS.glob("*.md")):
        sections[path.stem] = filled(relative(path), path.read_text(encoding="utf-8"), values).rstrip("\n")
    return sections


def replace_readme_sections(text, sections):
    """The README with each named section replaced. Every marked section must have a source, and
    each source's markers must appear once each, in order."""
    unknown = sorted(set(README_SECTION_START.findall(text)) - sections.keys())
    if unknown:
        raise ValueError(f"{README.name}: no source for the generated sections {', '.join(unknown)}")
    for name, content in sections.items():
        start, end = readme_markers(name)
        first, last = text.find(start), text.find(end)
        if text.count(start) != 1 or text.count(end) != 1 or last < first:
            raise ValueError(f"{README.name}: expected one {name} section between {start} and {end}")
        text = text[:first] + f"{start}\n{content}\n" + text[last:]
    return text


def stock_table(stocks):
    """The README's stock table: profile names by material, grouped by maker."""
    rows = ["| Material | Profiles |", "| --- | --- |"]
    for key, material in MATERIALS.items():
        names = [maker_and_model(stock) for stock in stocks if stock.material == key]
        makers = {}
        for maker, model in names:
            makers.setdefault(maker, []).append(model)
        profiles = " · ".join(f"{maker} {', '.join(models)}" for maker, models in makers.items())
        rows.append(f"| {material.label}&nbsp;·&nbsp;{len(names)} | {profiles} |")  # one unbroken line
    return "\n".join(rows)


def png_size(path):
    """The width and height in a PNG file's header."""
    header = path.read_bytes()[:24]
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"{path}: not a PNG file")
    return int.from_bytes(header[16:20]), int.from_bytes(header[20:24])


def check_readme(readme=README, assets=README_ASSETS):
    """How the committed README assets and generated sections differ from a fresh render; empty
    when they match."""
    stocks = load_stocks()
    by_key = {stock.key: stock for stock in stocks}
    renders = load_renders(stocks)
    expected = readme_assets(stocks, jost_faces(), renders)
    problems = []
    for name, text in expected.items():
        path = assets / name
        if not path.is_file():
            problems.append(f"{path}: missing")
            continue
        committed = path.read_text(encoding="utf-8")
        key = name.rsplit("-", 1)[0]
        digest = re.search(r'data-profile-digest="([0-9a-f]{64})"', committed)
        if key in by_key and (digest is None or digest.group(1) != by_key[key].digest):
            found = digest.group(1) if digest else "none"
            problems.append(
                f"{path}: embeds SHA-256 {found}, but Resources/profiles/{key}.json is {by_key[key].digest}"
            )
        elif committed != text:
            problems.append(f"{path}: differs from a fresh render")
    png, png_width, png_height = SOCIAL_PREVIEW_PNG
    if not (assets / png).is_file():
        problems.append(f"{assets / png}: missing")
    elif (size := png_size(assets / png)) != (png_width, png_height):
        problems.append(f"{assets / png}: {size[0]} × {size[1]} instead of {png_width} × {png_height}")
    unexpected = sorted(path.name for path in assets.iterdir() if path.name not in {*expected, png})
    problems += [f"{assets / name}: not a generated README asset" for name in unexpected]
    text = readme.read_text(encoding="utf-8")
    sections = readme_sections(stocks, renders)
    fresh = replace_readme_sections(text, sections)
    for name in sections:
        start, end = readme_markers(name)
        if fresh[fresh.index(start) : fresh.index(end)] != text[text.index(start) : text.index(end)]:
            problems.append(f"{readme}: the {name} section differs from its source")
    return problems


def write_readme(readme=README, assets=README_ASSETS):
    """Rewrite the generated README assets and the README's generated sections."""
    stocks = load_stocks()
    renders = load_renders(stocks)
    files = readme_assets(stocks, jost_faces(), renders)
    text = replace_readme_sections(readme.read_text(encoding="utf-8"), readme_sections(stocks, renders))
    for name, content in files.items():
        write_text(assets / name, content)
    write_text(readme, text)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="site directory (default: out/site)")
    mode.add_argument(
        "--readme-assets",
        action="store_true",
        help="write the README figures under Resources/readme/ and the README's generated sections, instead of the site",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the README figures or generated sections differ from a fresh render; writes nothing",
    )
    arguments = parser.parse_args()
    if arguments.check:
        problems = check_readme()
        for problem in problems:
            print(problem, file=sys.stderr)
        if problems:
            sys.exit(1)
        print("README figures and generated sections match their sources")
    elif arguments.readme_assets:
        for name in write_readme():
            print(f"wrote {README_ASSETS / name}")
        print(f"wrote the generated sections in {README}")
    else:
        print(f"wrote {build(arguments.output)}")


if __name__ == "__main__":
    main()
