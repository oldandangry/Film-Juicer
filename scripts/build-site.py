#!/usr/bin/env python3
"""Build the Film-Juicer website from site/ and the stock profiles into out/site/; never invoked
by product builds."""

from __future__ import annotations

import argparse
import hashlib
import html
import itertools
import json
import math
import re
import shutil
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
DEFAULT_OUTPUT = ROOT / "out" / "site"
PROFILES = ROOT / "Resources" / "profiles"
GRAIN_BANKS = ROOT / "Resources" / "grain"
PROFILE_SOURCE = ROOT / "rust" / "film-juicer-core" / "src" / "profile.rs"
# Marks a directory this script wrote, so a rebuild may replace it.
OUTPUT_MARKER = ".build-site-output"

# Outbound links to repository files name the branch that carries the grain banks;
# publication settles the public branch.
REPOSITORY_FILES = "https://github.com/oldandangry/Film-Juicer/blob/testing/"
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
# Radius tokens, named as on atq-graphics.com: r12 for modules, cards and
# surrounds, r8 for images and image slots inside them. A radius joins this
# list with its first consumer; none is typed inline.
CORNER_TOKENS = (("r12", 12), ("r8", 8))

# A profile file stem, used unescaped in markup, URLs and output paths. "index" would
# replace the register page.
PROFILE_KEY = re.compile(r"[a-z0-9_]+")
PLACEHOLDER = re.compile(r"\{\{([a-z_]+)\}\}")
# Opening braces left once placeholders are removed: a mistyped placeholder.
STRAY_PLACEHOLDER = re.compile(r"\{\{[^{}]{0,40}\}?\}?")


class ProfileError(ValueError):
    """A profile, grain bank or default that the site cannot represent faithfully."""


class Material(NamedTuple):
    label: str
    code: str  # register column
    role: str  # what the specimen sheet calls the stock
    routes: tuple[str, ...]  # the plug-in's scan routes for this material, as it labels them


# Material comes from the profile's stage, then type: Kodak 2383 and 2393 are
# film supports at the printing stage.
MATERIALS = {
    "negative": Material("Negative", "NEG", "Capture film", ("Negative direct scan", "Negative print scan")),
    "reversal": Material("Reversal", "REV", "Capture film", ("Positive direct scan", "Positive print scan")),
    "print": Material("Print", "PRT", "Print medium", ("Negative print scan", "Positive print scan")),
}
USES = {"still": "Stills", "cine": "Motion picture"}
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
        WAVELENGTH_AXIS,
        Axis(-14.0, 2.0, tuple(float(tick) for tick in range(2, -15, -2)), "Log sensitivity"),
    ),
    Chart(
        "curves",
        "Characteristic curves",
        "Curves",
        Axis(-3.0, 4.0, tuple(float(tick) for tick in range(-3, 5)), "Log exposure"),
        Axis(-0.25, 5.0, tuple(float(tick) for tick in range(6)), "Density"),
    ),
    Chart(
        "density",
        "Spectral dye density",
        "Dye density",
        WAVELENGTH_AXIS,
        Axis(-0.25, 2.25, (0.0, 0.5, 1.0, 1.5, 2.0), "Density"),
    ),
)
CHART_WIDTH, CHART_HEIGHT = 880, 360
PLOT_LEFT, PLOT_RIGHT, PLOT_TOP, PLOT_BOTTOM = 70.0, 850.0, 30.0, 300.0


class Page(NamedTuple):
    path: str  # under the output root, with forward slashes
    title: str
    description: str
    section: str  # the primary navigation entry the page belongs to; "" for none
    main: str  # the page's main content, placeholders filled


def corner_curves(corner, radius):
    """The corner's three cubic segments; a point is ((x side, distance), (y side, distance))."""
    (x_side, x_measure), (y_side, y_measure) = CORNER_FRAMES[corner]

    def place(point):
        distance = {"along": point[0] * radius, "in": point[1] * radius}
        return (x_side, distance[x_measure]), (y_side, distance[y_measure])

    return [("curve", *(place(point) for point in segment)) for segment in CORNER_SEGMENTS]


def corner_outline(radius):
    """Clockwise outline of a box with four continuous corners, starting on the top edge."""
    near, far = ("near", CORNER_START * radius), ("far", CORNER_START * radius)
    return [
        ("from", (near, ("near", 0.0))),
        ("hline", far),
        *corner_curves("top-right", radius),
        ("vline", far),
        *corner_curves("bottom-right", radius),
        ("hline", near),
        *corner_curves("bottom-left", radius),
        ("vline", near),
        *corner_curves("top-left", radius),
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


def css_shape(radius):
    """The outline as a CSS shape() for clip-path, laid out as atq-graphics.com writes it."""
    commands = []
    for command, *points in corner_outline(radius):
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
    for name, radius in CORNER_TOKENS:
        lines.append(f"  --continuous-corner-{name}: {css_number(radius)}px;")
        lines.append(f"  --continuous-corner-{name}-clip: {css_shape(radius)};")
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


def chart_point(chart, x, y):
    """The pixel position of a stored sample, which load_stock has placed inside the axes."""
    return axis_position(chart.x, x, PLOT_LEFT, PLOT_RIGHT), axis_position(chart.y, y, PLOT_BOTTOM, PLOT_TOP)


def svg_number(value):
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def series_path(chart, xs, values):
    """Straight segments between stored samples only. A missing sample ends a line, a lone
    sample is a dot, and no line reaches past its first or last stored sample."""
    runs, run = [], []
    for x, value in zip(xs, values, strict=True):
        if value is None:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(chart_point(chart, x, value))
    if run:
        runs.append(run)
    return "".join(
        "M" + "L".join(f"{svg_number(px)} {svg_number(py)}" for px, py in run) + ("h0" if len(run) == 1 else "")
        for run in runs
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


def direct_labels(chart, xs, layers):
    """C, M and Y at each layer's stored peak, or past the last sample of each characteristic curve."""
    if chart.slug == "curves":
        ends = []
        for series in layers:
            last = [(x, value) for x, value in zip(xs, series.values, strict=True) if value is not None][-1]
            ends.append(chart_point(chart, *last)[1] + 5)
        return [
            (series.name, PLOT_RIGHT + 6, y, "start")
            for series, y in zip(layers, spread(ends, 15, 20, 305), strict=True)
        ]
    labels = []
    for series in layers:
        px, py = chart_point(chart, *peak(xs, series.values))
        labels.append((series.name, px, py - 9, "middle"))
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
        f"{chart.title} of {stock.name}: stored {chart.y.name.lower()} against {chart.x.name.lower()}, {x_range}. "
        f"{detail[0].upper()}{detail[1:]}."
    )
    missing = sum(value is None for one in series for value in one.values)
    if missing:
        text += f" The profile stores no value for {missing} samples, so those lines stop or break there."
    return text


def provenance(stock):
    return (
        f"Plotted unmodified from Resources/profiles/{stock.key}.json, profile {stock.version}, "
        f"SHA-256 {stock.digest}. Data: spektrafilm by Andrea Volpato, CC BY-SA 4.0."
    )


def chart_svg(chart, stock, xs, series):
    grid = "".join(
        f"M{svg_number(PLOT_LEFT)} {svg_number(axis_position(chart.y, tick, PLOT_BOTTOM, PLOT_TOP))}"
        f"H{svg_number(PLOT_RIGHT)}"
        for tick in chart.y.ticks
    ) + "".join(
        f"M{svg_number(axis_position(chart.x, tick, PLOT_LEFT, PLOT_RIGHT))} {svg_number(PLOT_TOP)}"
        f"V{svg_number(PLOT_BOTTOM)}"
        for tick in chart.x.ticks
    )
    ticks = "".join(
        f'<text x="{svg_number(PLOT_LEFT - 8)}" y="{svg_number(axis_position(chart.y, tick, PLOT_BOTTOM, PLOT_TOP) + 5)}" '
        f'text-anchor="end">{axis_number(tick)}</text>'
        for tick in chart.y.ticks
    ) + "".join(
        f'<text x="{svg_number(axis_position(chart.x, tick, PLOT_LEFT, PLOT_RIGHT))}" y="{svg_number(PLOT_BOTTOM + 22)}" '
        f'text-anchor="middle">{axis_number(tick)}</text>'
        for tick in chart.x.ticks
    )
    middle_x, middle_y = (PLOT_LEFT + PLOT_RIGHT) / 2, (PLOT_TOP + PLOT_BOTTOM) / 2
    layers = series[: len(LAYERS)]
    compare = "".join(f'<path class="series series-{one.slug}" data-series="{one.slug}" d=""/>' for one in layers)
    # Reference lines first, so the dye lines draw over them.
    lines = "".join(
        f'<path class="series series-{one.slug}" data-series="{one.slug}" d="{series_path(chart, xs, one.values)}"/>'
        for one in [*series[len(LAYERS) :], *layers]
    )
    labels = "".join(
        f'<text x="{svg_number(x)}" y="{svg_number(y)}" text-anchor="{anchor}">{name}</text>'
        for name, x, y, anchor in direct_labels(chart, xs, layers)
    )
    cursor = "".join(f'<circle class="cursor-{one.slug}" r="4" cx="0" cy="0"/>' for one in series)
    return (
        f'<svg class="chart-plot" viewBox="0 0 {CHART_WIDTH} {CHART_HEIGHT}" role="img" '
        f'aria-label="{html.escape(chart_summary(chart, stock, xs, series))}" data-profile="{stock.key}" '
        f'data-profile-version="{html.escape(stock.version)}" data-profile-digest="{stock.digest}">'
        f"<desc>{html.escape(provenance(stock))}</desc>"
        f'<path class="chart-grid" d="{grid}"/>'
        f'<path class="chart-axis" d="M{svg_number(PLOT_LEFT)} {svg_number(PLOT_BOTTOM)}H{svg_number(PLOT_RIGHT)}'
        f'M{svg_number(PLOT_LEFT)} {svg_number(PLOT_TOP)}V{svg_number(PLOT_BOTTOM)}"/>'
        f'<g class="chart-ticks">{ticks}</g>'
        f'<text class="chart-axis-title" x="{svg_number(middle_x)}" y="{CHART_HEIGHT - 8}" '
        f'text-anchor="middle">{chart.x.title}</text>'
        f'<text class="chart-axis-title" x="{svg_number(-middle_y)}" y="18" transform="rotate(-90)" '
        f'text-anchor="middle">{chart.y.title}</text>'
        f'<g class="chart-compare" data-compare-paths>{compare}</g>'
        f"<g>{lines}</g>"
        f'<g class="chart-labels">{labels}</g>'
        f'<g class="chart-cursor" data-chart-cursor display="none">'
        f'<path d="M0 {svg_number(PLOT_TOP)}V{svg_number(PLOT_BOTTOM)}"/>{cursor}</g>'
        "</svg>"
    )


def chart_table(chart, stock, xs, series):
    """Every stored sample of the chart; rows carry the pixel positions the readout uses."""
    head = "".join(f'<th scope="col" data-series="{one.slug}">{one.name}</th>' for one in series)
    rows = []
    for index, x in enumerate(xs):
        cells = []
        for one in series:
            value = one.values[index]
            if value is None:
                cells.append("<td>—</td>")
            else:
                cells.append(f'<td data-y="{svg_number(chart_point(chart, x, value)[1])}">{stored_text(value)}</td>')
        px = svg_number(axis_position(chart.x, x, PLOT_LEFT, PLOT_RIGHT))
        rows.append(f'<tr data-x="{px}"><th scope="row">{stored_text(x)}</th>{"".join(cells)}</tr>')
    return (
        '<details class="chart-table">'
        "<summary>Table of stored samples</summary>"
        f'<div class="table-scroll" tabindex="0" role="region" aria-label="{chart.title}, stored samples">'
        f"<table><caption>{chart.title} of {html.escape(stock.name)}, as stored in its profile. "
        "A dash marks a sample the profile does not store.</caption>"
        f'<thead><tr><th scope="col">{chart.x.title}</th>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div></details>"
    )


def chart_figure(chart, stock):
    xs, series = chart_series(chart, stock)
    legend = "".join(
        f'<li><span class="legend-key legend-{one.slug}" aria-hidden="true"></span>{one.legend}</li>' for one in series
    )
    return (
        f'<figure class="chart" id="chart-{chart.slug}" data-chart="{chart.slug}">\n'
        f'<figcaption><h2 class="chart-title">{chart.title}</h2></figcaption>\n'
        f'<ul class="chart-legend">{legend}<li data-compare-legend hidden>'
        '<span class="legend-key legend-compare" aria-hidden="true"></span>Dashed · <span data-compare-name></span></li></ul>\n'
        f'<div class="chart-frame">{chart_svg(chart, stock, xs, series)}</div>\n'
        # The readout follows the pointer; the live region speaks keyboard steps only.
        '<p class="chart-readout" data-chart-readout hidden></p>\n'
        '<p class="visually-hidden" data-chart-announce aria-live="polite"></p>\n'
        f"{chart_table(chart, stock, xs, series)}\n"
        "</figure>"
    )


def curve_data(stock):
    """The compare overlay for one stock: its dye-layer lines on the shared axes, and provenance."""
    paths = {}
    for chart in CHARTS:
        xs, series = chart_series(chart, stock)
        paths[chart.slug] = {one.slug: series_path(chart, xs, one.values) for one in series[: len(LAYERS)]}
    return {
        "name": stock.name,
        "file": f"Resources/profiles/{stock.key}.json",
        "version": stock.version,
        "digest": stock.digest,
        "paths": paths,
    }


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
    """Register filters, shown by stocks.js."""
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
        groups.append(
            f'<div class="facet" role="group" aria-label="Filter by {label.lower()}">'
            f'<span class="facet-label" aria-hidden="true">{label}</span>{"".join(buttons)}</div>'
        )
    return '<div class="facets" data-facets hidden>' + "".join(groups) + "</div>"


def register(stocks, current):
    items = []
    for stock in stocks:
        material = MATERIALS[stock.material]
        sub = USES[stock.use] + (" · default" if stock.default else "")
        mark = ' aria-current="page"' if stock.key == current else ""
        items.append(
            f'<li data-material="{stock.material}" data-use="{stock.use}"><a class="record" href="{stock.key}.html"{mark}>'
            f'<span class="record-code record-code-{stock.material}">{material.code}</span>'
            f'<span class="record-name">{html.escape(stock.name)}<span class="record-sub">{sub}</span></span></a></li>'
        )
    return (
        '<nav class="register" aria-label="Stock register">\n'
        '<ul class="register-list">\n' + "\n".join(items) + "\n</ul>\n"
        '<p class="register-empty" data-register-empty hidden>No stock matches both filters. '
        '<button type="button" class="facet-option" data-facet-reset>Show all stocks</button></p>\n'
        f'<p class="register-count" data-register-count>{len(stocks)} records</p>\n'
        "</nav>"
    )


def stock_link(stock):
    return f'<a href="{stock.key}.html">{html.escape(stock.name)}</a>'


def home_page():
    path = "index.html"
    return Page(
        path,
        "Film-Juicer",
        "Film-Juicer brings the exposure, development, printing and scanning of photographic film "
        "into DaVinci Resolve.",
        "",
        render(read_template("home.html"), {"root": root_of(path)}),
    )


def register_page(stocks):
    path = "stocks/index.html"
    film_default = next(stock for stock in stocks if stock.default and stock.material != "print")
    print_default = next(stock for stock in stocks if stock.default and stock.material == "print")
    versions = sorted({stock.version for stock in stocks})
    counts = "".join(f"<div><dt>{label}</dt><dd>{count}</dd></div>" for _, _, label, count in facet_counts(stocks))
    counts += f"<div><dt>Profile data</dt><dd>{html.escape(', '.join(versions))}</dd></div>"
    values = {
        "root": root_of(path),
        "register_counts": counts,
        "facets": facet_bar(stocks),
        "register": register(stocks, None),
        "film_default": stock_link(film_default),
        "print_default": stock_link(print_default),
        "spektrafilm_url": SPEKTRAFILM_URL,
        "author_url": AUTHOR_URL,
        "license_url": CC_BY_SA_URL,
    }
    return Page(
        path,
        "Stocks · Film-Juicer",
        f"The {len(stocks)} capture films and print media in Film-Juicer, each with a specimen sheet "
        "plotted from its profile.",
        "stocks",
        render(read_template("stocks.html"), values),
    )


def grain_aside(stock):
    if stock.grain_bank is None:
        return ""
    notice = f"{REPOSITORY_FILES}Resources/grain/{quote(stock.grain_bank)}/NOTICE.md"
    return (
        '<aside class="grain" aria-labelledby="grain-title">\n'
        '<h2 class="sheet-label" id="grain-title">Grain v2 / Calibration</h2>\n'
        f"<p>Bank <code>{html.escape(stock.grain_bank)}</code>. Its notice gives the calibration settings, "
        "their sources and the licences.</p>\n"
        f'<p><a href="{notice}">Calibration notice</a></p>\n'
        "</aside>"
    )


def sheet_page(stock, stocks):
    path = f"stocks/{stock.key}.html"
    by_key = {one.key: one for one in stocks}
    material = MATERIALS[stock.material]
    facts = [("Material", material.label), ("Use", USES[stock.use]), ("Scan routes", "<br>".join(material.routes))]
    if stock.target_print is not None:
        facts.append(("Target print", stock_link(by_key[stock.target_print])))
    tabs = "".join(
        f'<button type="button" class="facet-option" data-chart-tab="{chart.slug}" '
        f'aria-pressed="{"true" if index == 0 else "false"}">{chart.tab}</button>'
        for index, chart in enumerate(CHARTS)
    )
    options = '<option value="">None</option>' + "".join(
        f'<optgroup label="{label}">'
        + "".join(
            f'<option value="{one.key}">{html.escape(one.name)}</option>'
            for one in stocks
            if one.key != stock.key and (one.material == "print") == printing
        )
        + "</optgroup>"
        for label, printing in (("Capture film", False), ("Print media", True))
    )
    values = {
        "root": root_of(path),
        "facets": facet_bar(stocks),
        "register": register(stocks, stock.key),
        "role": material.role + (" / Default" if stock.default else ""),
        "name": html.escape(stock.name),
        "facts": "".join(f"<div><dt>{term}</dt><dd>{value}</dd></div>" for term, value in facts),
        "chart_tabs": tabs,
        "compare_options": options,
        "charts": "\n".join(chart_figure(chart, stock) for chart in CHARTS),
        "profile_url": f"{REPOSITORY_FILES}Resources/profiles/{stock.key}.json",
        "profile_file": f"Resources/profiles/{stock.key}.json",
        "version": html.escape(stock.version),
        "digest": stock.digest,
        "stock_count": str(len(stocks)),
        "spektrafilm_url": SPEKTRAFILM_URL,
        "author_url": AUTHOR_URL,
        "license_url": CC_BY_SA_URL,
        "grain": grain_aside(stock),
    }
    return Page(
        path,
        f"{stock.name} · Stocks · Film-Juicer",
        f"Specimen sheet for {stock.name}: spectral sensitivity, characteristic curves and spectral dye "
        "density, plotted from its profile.",
        "stocks",
        render(read_template("stock.html"), values),
    )


def site_pages(stocks):
    return [home_page(), register_page(stocks), *(sheet_page(stock, stocks) for stock in stocks)]


def render_page(page):
    root = root_of(page.path)
    if page.section != "stocks":
        stocks_current = ""
    else:
        stocks_current = ' aria-current="page"' if page.path == "stocks/index.html" else ' aria-current="true"'
    values = {
        "title": html.escape(page.title),
        "description": html.escape(page.description),
        "root": root,
        "stocks_current": stocks_current,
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
    stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
    files = {"assets/css/site.css": corner_tokens_css() + "\n" + stylesheet}
    for stock in stocks:
        data = json.dumps(curve_data(stock), ensure_ascii=False, separators=(",", ":"))
        files[f"assets/data/curves/{stock.key}.json"] = data + "\n"
    for page in site_pages(stocks):
        files[page.path] = render_page(page)
    prepare_output(output)
    shutil.copytree(SITE / "assets", output / "assets", copy_function=shutil.copyfile)
    for path, text in files.items():
        write_text(output / path, text)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="site directory (default: out/site)")
    print(f"wrote {build(parser.parse_args().output)}")


if __name__ == "__main__":
    main()
