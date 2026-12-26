"""Check the website generator: corner geometry, the site rules, the stock data, the built site and
the README assets."""

import ast
import base64
import collections
import datetime
import hashlib
import html
import itertools
import json
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
PROFILES = ROOT / "Resources" / "profiles"
BUILD_SITE = runpy.run_path(str(ROOT / "scripts/build-site.py"))
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

# Copied from https://atq-graphics.com/assets/css/site.css (read 2026-12-10),
# the published geometry the generator must reproduce.
ATQ_R12_CLIP = """shape(
    from 18.34398px 0,
    hline to calc(100% - 18.34398px),
    curve to calc(100% - 7.57792548px) 0.89893668px
      with calc(100% - 13.06191552px) 0 from origin
      / calc(100% - 10.42088328px) 0 from origin,
    curve to calc(100% - 0.89893668px) 7.57792548px
      with calc(100% - 4.47388596px) 2.02871472px from origin
      / calc(100% - 2.02871472px) 4.47388596px from origin,
    curve to 100% 18.34398px
      with 100% 10.42088328px from origin
      / 100% 13.06191552px from origin,
    vline to calc(100% - 18.34398px),
    curve to calc(100% - 0.89893668px) calc(100% - 7.57792548px)
      with 100% calc(100% - 13.06191552px) from origin
      / 100% calc(100% - 10.42088328px) from origin,
    curve to calc(100% - 7.57792548px) calc(100% - 0.89893668px)
      with calc(100% - 2.02871472px) calc(100% - 4.47388596px) from origin
      / calc(100% - 4.47388596px) calc(100% - 2.02871472px) from origin,
    curve to calc(100% - 18.34398px) 100%
      with calc(100% - 10.42088328px) 100% from origin
      / calc(100% - 13.06191552px) 100% from origin,
    hline to 18.34398px,
    curve to 7.57792548px calc(100% - 0.89893668px)
      with 13.06191552px 100% from origin
      / 10.42088328px 100% from origin,
    curve to 0.89893668px calc(100% - 7.57792548px)
      with 4.47388596px calc(100% - 2.02871472px) from origin
      / 2.02871472px calc(100% - 4.47388596px) from origin,
    curve to 0 calc(100% - 18.34398px)
      with 0 calc(100% - 10.42088328px) from origin
      / 0 calc(100% - 13.06191552px) from origin,
    vline to 18.34398px,
    curve to 0.89893668px 7.57792548px
      with 0 13.06191552px from origin
      / 0 10.42088328px from origin,
    curve to 7.57792548px 0.89893668px
      with 2.02871472px 4.47388596px from origin
      / 4.47388596px 2.02871472px from origin,
    curve to 18.34398px 0
      with 10.42088328px 0 from origin
      / 13.06191552px 0 from origin,
    close
  )"""
ATQ_R12_TOP_CLIP = """shape(
    from 18.34398px 0,
    hline to calc(100% - 18.34398px),
    curve to calc(100% - 7.57792548px) 0.89893668px
      with calc(100% - 13.06191552px) 0 from origin
      / calc(100% - 10.42088328px) 0 from origin,
    curve to calc(100% - 0.89893668px) 7.57792548px
      with calc(100% - 4.47388596px) 2.02871472px from origin
      / calc(100% - 2.02871472px) 4.47388596px from origin,
    curve to 100% 18.34398px
      with 100% 10.42088328px from origin
      / 100% 13.06191552px from origin,
    vline to 100%,
    hline to 0,
    vline to 18.34398px,
    curve to 0.89893668px 7.57792548px
      with 0 13.06191552px from origin
      / 0 10.42088328px from origin,
    curve to 7.57792548px 0.89893668px
      with 2.02871472px 4.47388596px from origin
      / 4.47388596px 2.02871472px from origin,
    curve to 18.34398px 0
      with 10.42088328px 0 from origin
      / 13.06191552px 0 from origin,
    close
  )"""
ATQ_R12_BOTTOM_CLIP = """shape(
    from 0 0,
    hline to 100%,
    vline to calc(100% - 18.34398px),
    curve to calc(100% - 0.89893668px) calc(100% - 7.57792548px)
      with 100% calc(100% - 13.06191552px) from origin
      / 100% calc(100% - 10.42088328px) from origin,
    curve to calc(100% - 7.57792548px) calc(100% - 0.89893668px)
      with calc(100% - 2.02871472px) calc(100% - 4.47388596px) from origin
      / calc(100% - 4.47388596px) calc(100% - 2.02871472px) from origin,
    curve to calc(100% - 18.34398px) 100%
      with calc(100% - 10.42088328px) 100% from origin
      / calc(100% - 13.06191552px) 100% from origin,
    hline to 18.34398px,
    curve to 7.57792548px calc(100% - 0.89893668px)
      with 13.06191552px 100% from origin
      / 10.42088328px 100% from origin,
    curve to 0.89893668px calc(100% - 7.57792548px)
      with 4.47388596px calc(100% - 2.02871472px) from origin
      / 2.02871472px calc(100% - 4.47388596px) from origin,
    curve to 0 calc(100% - 18.34398px)
      with 0 calc(100% - 10.42088328px) from origin
      / 0 calc(100% - 13.06191552px) from origin,
    vline to 0,
    close
  )"""
# Attributes that make the browser load something, by element.
LOADING_ATTRIBUTES = {
    "link": ("href",),
    "script": ("src",),
    "img": ("src", "srcset"),
    "source": ("src", "srcset"),
    "video": ("src", "poster"),
    "audio": ("src",),
    "track": ("src",),
    "iframe": ("src",),
    "embed": ("src",),
    "object": ("data",),
    "image": ("href", "xlink:href"),
    "use": ("href", "xlink:href"),
}
CSS_REFERENCE = re.compile(r"""url\(\s*['"]?([^'")]+)['"]?\s*\)|@import\s+['"]([^'"]+)['"]""")
RADIUS = re.compile(r"border(?:-[a-z]+)*-radius\s*:\s*([^;}\"]+)")
COMMENT = re.compile(r"/\*.*?\*/|<!--.*?-->", re.DOTALL)
# Generated chart markup, as build-site.py writes it.
FIGURE = re.compile(
    r'<figure class="chart" id="chart-([a-z]+)" data-chart="\1" data-reading="[^"]+">(.*?)</figure>', re.DOTALL
)
SVG_ATTRIBUTES = re.compile(r'<svg class="chart-plot"([^>]*)>')
ATTRIBUTE = re.compile(r'([a-z-]+)="([^"]*)"')
COMPARE_GROUP = re.compile(r'<g class="chart-compare" data-compare-paths>(.*?)</g>')
SERIES_PATH = re.compile(r'<path class="series series-([a-z]+)" data-series="\1" d="([^"]*)"/>')
TABLE_ROW = re.compile(r'<tr data-x="([^"]+)"><th scope="row">([^<]+)</th>(.*?)</tr>')
TABLE_CELL = re.compile(r'<td(?: data-y="([^"]+)")?>([^<]+)</td>')
CHART_TICKS = re.compile(r'<g class="chart-ticks">(.*?)</g>')
TICK = re.compile(r'<text x="([\d.]+)%?" y="([\d.]+)%"[^>]*>([^<]+)</text>')
CHART_LABELS = re.compile(r'<g class="chart-labels">(.*?)</g>')
CHART_LABEL = re.compile(r'<text x="([\d.]+)%" y="([\d.]+)%" dx="0" dy="(-?\d+)" text-anchor="middle">([CMY])</text>')
# A path of straight segments only: moves, lines and the zero-length dot of a lone sample.
STRAIGHT_PATH = re.compile(r"(?:M-?[\d.]+ -?[\d.]+(?:L-?[\d.]+ -?[\d.]+)*(?:h0)?)+")
# The plug-in's Scan route choices, as (key, label) pairs.
SCAN_ROUTE_CHOICES = re.compile(
    r'Descriptor::parameter\(ParamId::ScanRoute, c"Scan route", &\[\s*StringChoices\(&\[(.*?)\]\)', re.DOTALL
)
PIXEL_TOLERANCE = 0.01
# A reference render on a sheet: source, width, height and caption. The
# renders carry no description, by the owner's decision; the empty alt marks them as decorative.
SCENE_FIGURE = re.compile(
    r'<li><figure class="scene"><img src="([^"]+)" width="(\d+)" height="(\d+)" alt="" '
    r'loading="lazy" decoding="async"><figcaption>([^<]+)</figcaption></figure></li>'
)
# An exhibit's frame or crop: part, source, width and height.
EXHIBIT_IMAGE = re.compile(
    r'<img class="exhibit-(frame|crop)" src="([^"]+)" width="(\d+)" height="(\d+)" alt="" '
    r'loading="lazy" decoding="async">'
)
# A process photograph: source, width, height and label.
PROCESS_PHOTOGRAPH = re.compile(
    r'<li><img src="([^"]+)" width="(\d+)" height="(\d+)" alt="" loading="lazy" decoding="async">'
    r"<span>([^<]+)</span></li>"
)
# A stock picture on the landing page or the Stocks page: stock, source, width, height, name and line.
STOCK_PICTURE = re.compile(
    r'<li[^>]*><a class="stock-picture" href="(?:\.\./)?stocks/([a-z0-9_]+)\.html"><img src="([^"]+)" '
    r'width="(\d+)" height="(\d+)" '
    r'alt="" loading="lazy" decoding="async"><span class="stock-picture-name">([^<]+)</span> '
    r'<span class="stock-picture-material">([^<]+)</span></a></li>'
)
# One side of the landing comparison: side, source, width and height. Like the scenes, the sides
# carry no description.
COMPARISON_SIDE = re.compile(
    r'<img class="comparison-(before|after)" src="([^"]+)" width="(\d+)" height="(\d+)" alt="" '
    r'decoding="async" draggable="false">'
)
# The sRGB tone curve as an ICC parametric curve of type 3: g, a, b, c, d (IEC 61966-2-1).
SRGB_PARAMETERS = (2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)
README = ROOT / "README.md"
README_ASSETS = ROOT / "Resources" / "readme"
# README asset markup, as build-site.py writes it.
OUTLINED_LINE = re.compile(
    r'<g data-text="([^"]*)" data-size="([^"]+)" fill="[^"]+" transform="matrix\(([^)]*)\)">(.*?)</g>'
)
GLYPH_USE = re.compile(r'<use href="#([^"]+)"(?: x="-?[\d.]+")?/>')
GLYPH_DEFINITION = re.compile(r'<path id="(g\d+)" d="[^"]+"/>')
README_SERIES = re.compile(r'<path data-chart="([a-z]+)" data-series="([a-z]+)" [^>]*\bd="([^"]*)"/>')
README_AXES = re.compile(r'<path data-axes="([a-z]+)" [^>]*\bd="M([\d.]+) ([\d.]+)H([\d.]+)M[\d.]+ ([\d.]+)V[\d.]+"/>')
PICTURE = re.compile(
    r"<picture>\s*"
    r'(?:<source media="\(max-width: 960px\) and \(prefers-color-scheme: dark\)" srcset="([^"]+)">\s*'
    r'<source media="\(max-width: 960px\)" srcset="([^"]+)">\s*)?'
    r'<source media="\(prefers-color-scheme: dark\)" srcset="([^"]+)">\s*'
    r'<img width="100%" src="([^"]+)" alt="([^"]+)">\s*</picture>'
)
MARKDOWN_TARGET = re.compile(r'\]\(([^)\s]+)\)|\b(?:href|src|srcset)="([^"]+)"')
# The README panels round both the drawn axes and the drawn points to 0.01 px.
README_PIXEL_TOLERANCE = 0.02


def site_text_files(root):
    return sorted(path for path in root.rglob("*") if path.suffix in {".css", ".html", ".svg"})


def styles_and_markup(path):
    """A source file's text without CSS or HTML comments, which style nothing."""
    return COMMENT.sub("", path.read_text(encoding="utf-8"))


def split_shape(text):
    """A shape() as its words with numbers replaced, and the numbers in order."""
    words = " ".join(text.split())
    return NUMBER.sub("N", words), [float(value) for value in NUMBER.findall(words)]


class PageReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.loads = []
        self.links = []
        self.radius_attributes = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        for name in LOADING_ATTRIBUTES.get(tag, ()):
            if values.get(name):
                targets = values[name].split(",") if name == "srcset" else [values[name]]
                self.loads += [target.split()[0] for target in targets if target.strip()]
        if tag == "a" and values.get("href"):
            self.links.append(values["href"])
        self.radius_attributes += [name for name in ("rx", "ry") if name in values]


def read_page(path):
    page = PageReferences()
    page.feed(path.read_text(encoding="utf-8"))
    page.close()
    return page


def is_external(reference):
    parts = urlsplit(reference)
    return bool(parts.scheme or parts.netloc)


def stored_profile(key):
    return json.loads((PROFILES / f"{key}.json").read_text(encoding="utf-8"))


def stored_series(data, chart):
    """A chart's x samples and series straight from the profile JSON, independent of the generator."""
    table = {"sensitivity": "log_sensitivity", "curves": "density_curves", "density": "channel_density"}[chart]
    xs = data["log_exposure" if chart == "curves" else "wavelengths"]
    series = {slug: [row[column] for row in data[table]] for column, slug in enumerate("cmy")}
    if chart == "density":
        series |= {"min": data["base_density"], "mid": data["midscale_neutral_density"]}
    return xs, series


def exact_point(chart, x, y, plot=BUILD_SITE["SHEET_PLOT"]):
    """The unrounded axis transform of a stored sample into a plot area."""
    left, right, top, bottom = plot
    return (
        left + (x - chart.x.low) * (right - left) / (chart.x.high - chart.x.low),
        bottom - (y - chart.y.low) * (bottom - top) / (chart.y.high - chart.y.low),
    )


def stored_runs(chart, xs, values, plot=BUILD_SITE["SHEET_PLOT"]):
    """Each unbroken run of stored samples as exact pixel points."""
    runs, run = [], []
    for x, value in zip(xs, values, strict=True):
        if value is None:
            if run:
                runs.append(run)
            run = []
        else:
            run.append(exact_point(chart, x, value, plot))
    return [*runs, run] if run else runs


def path_runs(d):
    """Each subpath of a generated straight-line path as (x, y) points."""
    return [
        [tuple(float(number) for number in point.split()) for point in subpath.removesuffix("h0").split("L")]
        for subpath in d.split("M")[1:]
    ]


def luminance(colour):
    """WCAG relative luminance of a #rrggbb colour."""
    channels = [int(colour[start : start + 2], 16) / 255 for start in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(one, other):
    """WCAG contrast ratio of two #rrggbb colours."""
    darker, lighter = sorted((luminance(one), luminance(other)))
    return (lighter + 0.05) / (darker + 0.05)


def lines_near_letter(lines, x, baseline):
    """The names of the pixel polylines, by name, that enter a 14 px capital letter centred on x."""
    return {
        name
        for name, run in lines
        for (x0, y0), (x1, y1) in itertools.pairwise(run)
        for step in range(11)
        if abs(x0 + (x1 - x0) * step / 10 - x) <= 6 and baseline - 11 <= y0 + (y1 - y0) * step / 10 <= baseline
    }


def sheet_charts(text):
    """Per chart slug: the svg attributes, the plotted and compare paths, the table rows, the axis
    ticks and the letters above the peaks."""
    charts = {}
    for slug, body in FIGURE.findall(text):
        compare = COMPARE_GROUP.search(body)
        charts[slug] = {
            "attributes": dict(ATTRIBUTE.findall(SVG_ATTRIBUTES.search(body).group(1))),
            "compare": dict(SERIES_PATH.findall(compare.group(1))),
            "lines": dict(SERIES_PATH.findall(body[: compare.start()] + body[compare.end() :])),
            "rows": [(x, label, TABLE_CELL.findall(cells)) for x, label, cells in TABLE_ROW.findall(body)],
            "ticks": TICK.findall(CHART_TICKS.search(body).group(1)),
            "labels": CHART_LABEL.findall(CHART_LABELS.search(body).group(1)),
        }
    return charts


def heading_anchors(text):
    """GitHub's anchors for a Markdown file's headings."""
    return {
        re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        for heading in re.findall(r"^#+ (.+)$", text, re.MULTILINE)
    }


def synthetic_profiles(directory, change):
    """The two default profiles in directory, with change(key, profile) applied to each."""
    for key in ("kodak_portra_400", "kodak_portra_endura"):
        profile = stored_profile(key)
        change(key, profile)
        (Path(directory) / f"{key}.json").write_text(json.dumps(profile), encoding="utf-8")
    empty_banks = Path(directory) / "banks"
    empty_banks.mkdir()
    return BUILD_SITE["load_stocks"](Path(directory), empty_banks)


def jpeg_size(path):
    """A JPEG's width and height from its frame header, walking the segments before the image data."""
    data, position = path.read_bytes(), 2
    while data[position + 1] not in (0xC0, 0xC1, 0xC2):
        position += 2 + int.from_bytes(data[position + 2 : position + 4], "big")
    return int.from_bytes(data[position + 7 : position + 9], "big"), int.from_bytes(
        data[position + 5 : position + 7], "big"
    )


def icc_number(value):
    """An ICC s15Fixed16Number."""
    return round(value * 65536).to_bytes(4, "big", signed=True)


def parametric_curve(function, parameters):
    """An ICC parametric tone curve tag."""
    return b"para" + bytes(4) + function.to_bytes(2, "big") + bytes(2) + b"".join(map(icc_number, parameters))


def table_curve(values):
    """An ICC tone curve tag tabulating values in 0 to 1 as 16-bit entries."""
    entries = b"".join(round(value * 65535).to_bytes(2, "big") for value in values)
    return b"curv" + bytes(4) + len(values).to_bytes(4, "big") + entries


def srgb_decoded(value):
    """The sRGB tone curve (IEC 61966-2-1): an encoded value's linear value."""
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def icc_profile(curve):
    """An RGB profile with sRGB's colorants, adapted to D50, and the tone curve tag curve."""
    colorants = {
        b"rXYZ": (0.4361, 0.2225, 0.0139),
        b"gXYZ": (0.3851, 0.7169, 0.0971),
        b"bXYZ": (0.1431, 0.0606, 0.7141),
    }
    tags = [(name, b"XYZ " + bytes(4) + b"".join(map(icc_number, xyz))) for name, xyz in colorants.items()]
    tags += [(name, curve) for name in (b"rTRC", b"gTRC", b"bTRC")]
    table, body = b"", b""
    for name, data in tags:
        table += name + (132 + 12 * len(tags) + len(body)).to_bytes(4, "big") + len(data).to_bytes(4, "big")
        body += data
    return bytes(128) + len(tags).to_bytes(4, "big") + table + body


def jpeg_header(width, height, profile):
    """The segments of a JPEG up to its image data: an embedded ICC profile unless profile is
    None, and the frame header with the size. The render checks read no further."""
    data = b"\xff\xd8"
    if profile is not None:
        payload = b"ICC_PROFILE\x00\x01\x01" + profile
        data += b"\xff\xe2" + (len(payload) + 2).to_bytes(2, "big") + payload
    frame = bytes([8]) + height.to_bytes(2, "big") + width.to_bytes(2, "big") + bytes([1, 1, 0x11, 0])
    return data + b"\xff\xc0" + (len(frame) + 2).to_bytes(2, "big") + frame + b"\xff\xda\xff\xd9"


def synthetic_renders(directory, change):
    """The committed render manifest in directory, with an sRGB JPEG header at each path it lists,
    960 × 640 for the scenes, 2048 × 1152 for the comparison, 1456 × 819 for the process
    photographs, 840 × 630 for the banner, 512 × 528 for the social preview, and 1320 × 879 for exhibit frames and 1320 × 880 for their crops, after
    change(manifest, files) edits the manifest or the {path: bytes} files."""
    manifest = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))
    srgb = icc_profile(parametric_curve(3, SRGB_PARAMETERS))
    scene = jpeg_header(960, 640, srgb)
    files = {f"{entry['directory']}/{one['file']}": scene for entry in manifest["sets"] for one in manifest["scenes"]}
    for side in ("before", "after"):
        files[manifest["comparison"][side]] = jpeg_header(2048, 1152, srgb)
    for side in ("negative", "finished"):
        files[manifest["process"][side]] = jpeg_header(1456, 819, srgb)
    files[manifest["banner"]] = jpeg_header(840, 630, srgb)
    files[manifest["social_preview"]] = jpeg_header(512, 528, srgb)
    for exhibit in manifest["exhibits"]:
        for variant in exhibit["variants"]:
            files[variant["frame"]] = jpeg_header(1320, 879, srgb)
            files[variant["crop"]] = jpeg_header(1320, 880, srgb)
    change(manifest, files)
    directory = Path(directory)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for path, data in files.items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(data)
    return directory


def render_set(manifest, film, paper):
    """The manifest entry for film printed onto paper, or scanned directly when paper is None."""
    return next(entry for entry in manifest["sets"] if (entry["film"], entry["print"]) == (film, paper))


class ContinuousCornerTests(unittest.TestCase):
    def assert_matches_atq(self, generated, published):
        generated_words, generated_numbers = split_shape(generated)
        published_words, published_numbers = split_shape(published)
        self.assertEqual(generated_words, published_words)
        for ours, theirs in zip(generated_numbers, published_numbers, strict=True):
            self.assertAlmostEqual(ours, theirs, delta=1e-5)

    def test_r12_clip_matches_atq(self):
        self.assert_matches_atq(BUILD_SITE["css_shape"](12), ATQ_R12_CLIP)

    def test_top_and_bottom_clips_match_atq(self):
        self.assert_matches_atq(BUILD_SITE["css_shape"](12, "top"), ATQ_R12_TOP_CLIP)
        self.assert_matches_atq(BUILD_SITE["css_shape"](12, "bottom"), ATQ_R12_BOTTOM_CLIP)

    def test_tokens_define_every_corner_the_site_uses(self):
        tokens = BUILD_SITE["corner_tokens_css"]()
        defined = set(re.findall(r"(--continuous-corner-[a-z0-9-]+)\s*:", tokens))
        self.assertIn("--continuous-corner-r12-clip", defined)
        used = set()
        for path in site_text_files(SITE):
            used |= set(re.findall(r"var\((--continuous-corner-[a-z0-9-]+)\)", path.read_text(encoding="utf-8")))
        self.assertTrue(used)
        self.assertLessEqual(used, defined)


class SiteRuleTests(unittest.TestCase):
    def test_radii_are_corner_tokens_zero_or_circles(self):
        allowed = re.compile(r"var\(--continuous-corner-[a-z0-9]+\)|0|50%")
        for path in site_text_files(SITE):
            for value in RADIUS.findall(styles_and_markup(path)):
                for part in value.replace("/", " ").split():
                    self.assertTrue(allowed.fullmatch(part), f"{path.relative_to(ROOT)}: border-radius {value.strip()}")

    def test_rounded_rules_clip_with_the_same_token(self):
        """A rule's border-radius and clip-path name the same token, and round the same corners:
        all four, the top two (r r 0 0) or the bottom two (0 0 r r)."""
        stylesheet = styles_and_markup(SITE / "assets/css/site.css")
        rounded = collections.Counter()
        for body in re.findall(r"\{([^{}]*)\}", stylesheet):
            radius = re.search(r"border-radius\s*:\s*([^;]*var\(--continuous-corner-[a-z0-9]+\)[^;]*);", body)
            if radius is None:
                continue
            corners = radius.group(1).split()
            names = {
                re.fullmatch(r"var\(--continuous-corner-([a-z0-9]+)\)", part).group(1)
                for part in corners
                if part != "0"
            }
            self.assertEqual(len(names), 1, body)
            name = names.pop()
            variant = {1: "", 4: None}[len(corners)]
            if variant is None:
                variant = {"rr00": "-top", "00rr": "-bottom"}["".join("0" if part == "0" else "r" for part in corners)]
            clip = re.search(r"clip-path\s*:\s*var\((--continuous-corner-[a-z0-9-]+)\)", body)
            self.assertIsNotNone(clip, body)
            self.assertEqual(clip.group(1), f"--continuous-corner-{name}{variant}-clip", body)
            rounded[variant] += 1
        self.assertEqual(set(rounded), {"", "-top", "-bottom"})

    def test_no_text_is_smaller_than_a_label(self):
        """Labels are at least 12 px, 0.75rem."""
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        sizes = re.findall(r"(?:font-size|--text-[a-z]+): ([\d.]+)rem;", stylesheet)
        self.assertTrue(sizes)
        self.assertEqual([size for size in sizes if float(size) < 0.75], [])

    def test_drafting_paper_keeps_small_text_legible(self):
        """Text over a grid line keeps WCAG AA's 4.5:1. The lines are solid colours, so the
        heavier tone is the darkest the paper gets."""
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        tokens = dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-f]{6});", stylesheet))
        for line in ("grid-line", "grid-datum"):
            for text in ("ink", "muted", "rust-dark"):
                with self.subTest(line=line, text=text):
                    self.assertGreaterEqual(contrast(tokens[line], tokens[text]), 4.5)

    def test_drafting_paper_cells_fit_the_pixels_and_the_cards(self):
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        units = [int(size) for size in re.findall(r"--grid-unit:\s*(\d+)px;", stylesheet)]
        self.assertEqual(len(units), 2)
        desktop, compact = units
        self.assertLess(compact, desktop)
        for unit in units:
            self.assertEqual(unit % 4, 0)
        cards = re.search(r"\.landing-mosaic\s*\{[^}]*min\((\d+)rem,", stylesheet).group(1)
        self.assertEqual(9 * desktop, 16 * int(cards))
        drawn = (
            f"@media (width >= 1360px) {{\n  .landing-mosaic {{\n    grid-template-columns: minmax(0, 1fr) {cards}rem;"
        )
        self.assertEqual(stylesheet.count(drawn), 1)

    def test_full_size_drafting_paper_drawings_sit_on_the_grid(self):
        """Offsets and sizes are whole cells, give or take the pixel that holds the last line."""
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        unit = int(re.search(r"--grid-unit:\s*(\d+)px;", stylesheet).group(1))
        drawings = dict(
            re.findall(r'body:has\(([^)]+)\)\s*\{[^}]*--drawing: url\("\.\./(paper-[a-z]+\.svg)"\)', stylesheet)
        )
        placed = re.findall(
            r"body:has\(([^)]+)\)\s*\{[^}]*--wide-drawing: var\(--drawing\) right (-?\d+)px top (-?\d+)(?:px)?;",
            stylesheet,
        )
        self.assertEqual(set(drawings.values()), {path.name for path in (SITE / "assets").glob("paper-*.svg")})
        self.assertEqual({selector for selector, _, _ in placed}, set(drawings))
        for selector, right, top in placed:
            name = drawings[selector]
            with self.subTest(drawing=name):
                size = re.search(r'width="(\d+)" height="(\d+)"', (SITE / "assets" / name).read_text(encoding="utf-8"))
                width, height = map(int, size.groups())
                self.assertEqual([(int(right) + 1) % unit, int(top) % unit, width % unit, height % unit], [0, 0, 1, 1])

    def test_drafting_paper_is_for_screens_only(self):
        """Print and forced colours get plain paper at every width."""
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        guard = "@media screen and (forced-colors: none) {"
        self.assertEqual(stylesheet.count(guard), 1)
        before, _, rest = stylesheet.partition(guard)
        guarded, _, after = rest.partition("\n}")
        for layer in (
            "body::before",
            "body::after",
            ".kicker::after",
            ".landing-lead::before",
            ".register-hero::before",
            ".chapter-head::before",
            ".chapter-head-inner::before",
        ):
            self.assertIn(layer, guarded)
            self.assertNotIn(layer, before + after)
        self.assertIn("var(--wide-drawing, none)", guarded)

    def test_drafting_paper_flows_with_the_heading(self):
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        phone, tablet = stylesheet.split("@media (640px < width < 1440px) {")
        phone = phone.split("@media (width <= 640px) {")[1]
        self.assertRegex(phone, r"\.kicker::after\s*\{[^}]*flex:[^}]*background: var\(--drawing\)")
        self.assertRegex(tablet, r"\.chapter-head::before,[^{]*\{[^}]*background: var\(--drawing\)")
        self.assertRegex(tablet, r"\.register-hero::before\s*\{[^}]*flex:")

    def test_drafting_paper_uses_the_drawing_for_each_page(self):
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        for selector, drawing in (
            (".landing-hero", "landing"),
            (".register-hero", "stocks"),
            (".manual-index", "manual"),
            (".chapter-head-inner", "chapter"),
            ("[data-release-index]", "releases"),
        ):
            with self.subTest(selector=selector):
                rule = rf'body:has\({re.escape(selector)}\)\s*\{{[^}}]*--drawing: url\("\.\./paper-{drawing}\.svg"\)'
                self.assertRegex(stylesheet, rule)

    def test_sources_hold_no_corner_geometry(self):
        for path in sorted(SITE.rglob("*")):
            if path.suffix in {".css", ".html", ".svg", ".js"}:
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("shape(", text, path)
                self.assertNotRegex(text, r"\brx=|\bry=", path)

    def test_font_files_match_their_provenance(self):
        fonts = SITE / "assets/fonts"
        provenance = (fonts / "PROVENANCE.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| `([^`]+)` \| `[^`]+` \| (\d+) \| `([0-9a-f]{64})` \|$", provenance, re.MULTILINE)
        self.assertEqual({name for name, _, _ in rows}, {"Jost-Variable.ttf", "OFL.txt"})
        for name, size, digest in rows:
            data = (fonts / name).read_bytes()
            self.assertEqual(len(data), int(size), name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, name)


class TemplateTests(unittest.TestCase):
    def test_placeholders_are_filled_once(self):
        render = BUILD_SITE["render"]
        self.assertEqual(render("<p>{{a}}</p>", {"a": "{{b}}", "unused": "x"}), "<p>{{b}}</p>")

    def test_missing_value_stops_the_build(self):
        with self.assertRaisesRegex(ValueError, r"\['title'\]"):
            BUILD_SITE["render"]("<title>{{title}}</title>", {})

    def test_mistyped_placeholder_stops_the_build(self):
        for template in ('<a href="{{ root }}index.html">', "<title>{{Title}}</title>", "{{page-title}}", "<p>{{root"):
            with self.subTest(template=template), self.assertRaisesRegex(ValueError, "malformed template placeholders"):
                BUILD_SITE["render"](template, {"root": "", "title": "", "page_title": ""})


class StockDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stocks = BUILD_SITE["load_stocks"]()

    def test_every_profile_is_a_stock(self):
        self.assertEqual(
            sorted(stock.key for stock in self.stocks), sorted(path.stem for path in PROFILES.glob("*.json"))
        )
        self.assertEqual(len(self.stocks), 28)

    def test_facet_counts(self):
        self.assertEqual(
            collections.Counter(stock.material for stock in self.stocks), {"negative": 16, "reversal": 4, "print": 8}
        )
        self.assertEqual(collections.Counter(stock.use for stock in self.stocks), {"still": 21, "cine": 7})

    def test_material_comes_from_the_stage(self):
        by_key = {stock.key: stock for stock in self.stocks}
        for key in ("kodak_2383", "kodak_2393"):
            self.assertEqual(stored_profile(key)["info"]["support"], "film")
            self.assertEqual(by_key[key].material, "print")

    def test_defaults_are_portra_400_and_portra_endura(self):
        self.assertEqual(
            {stock.key for stock in self.stocks if stock.default}, {"kodak_portra_400", "kodak_portra_endura"}
        )
        self.assertEqual(
            BUILD_SITE["default_keys"](BUILD_SITE["PROFILE_SOURCE"]),
            {"DEFAULT_FILM_KEY": "kodak_portra_400", "DEFAULT_PRINT_KEY": "kodak_portra_endura"},
        )

    def test_default_constants_must_be_defined_exactly_once(self):
        defined = 'const DEFAULT_FILM_KEY: &str = "a";\nconst DEFAULT_PRINT_KEY: &str = "b";\n'
        for text in (
            defined + 'const DEFAULT_FILM_KEY: &str = "c";\n',
            defined.replace("const DEFAULT_PRINT", "pub const DEFAULT_PRINT"),
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "profile.rs"
                source.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(BUILD_SITE["ProfileError"], "expected one definition"):
                    BUILD_SITE["default_keys"](source)

    def test_target_prints_and_grain_banks(self):
        by_key = {stock.key: stock for stock in self.stocks}
        for stock in self.stocks:
            self.assertEqual(stock.target_print, stored_profile(stock.key)["info"]["target_print"])
            if stock.target_print is not None:
                self.assertEqual(by_key[stock.target_print].material, "print", stock.key)
        banked = [stock for stock in self.stocks if stock.grain_bank is not None]
        self.assertEqual(len(banked), 20)
        for stock in banked:
            self.assertNotEqual(stock.material, "print")
            manifest = json.loads(
                (ROOT / "Resources/grain" / stock.grain_bank / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["stock"], stock.key)

    def test_unclassifiable_or_unplottable_profiles_stop_the_build(self):
        changes = {
            "no material for stage": lambda profile: profile["info"].update(stage="developing"),
            "no use for": lambda profile: profile["info"].update(use="television"),
            "log_sensitivity column 1\\[3\\]: 'high' is not a finite number": lambda profile: profile["data"][
                "log_sensitivity"
            ][3].__setitem__(1, "high"),
            "not in cyan, magenta, yellow order": lambda profile: profile["data"].update(
                channel_density=[row[::-1] for row in profile["data"]["channel_density"]]
            ),
            "Spectral sensitivity, C: the sample \\(395, 3\\) lies outside the shared axis, -14 to 2": lambda profile: (
                profile["data"]["log_sensitivity"][3].__setitem__(0, 3.0)
            ),
            "Spectral dye density, Min: the profile stores no samples": lambda profile: profile["data"].update(
                base_density=[None] * len(profile["data"]["base_density"])
            ),
            "Spectral sensitivity: wavelength runs 380 to 790, outside the shared axis": lambda profile: profile[
                "data"
            ]["wavelengths"].__setitem__(-1, 790.0),
            "Spectral dye density, Mid: 80 samples for 81 x values": lambda profile: profile["data"][
                "midscale_neutral_density"
            ].pop(),
        }
        for message, change in changes.items():

            def change_portra_400(key, profile, change=change):
                if key == "kodak_portra_400":
                    change(profile)

            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(BUILD_SITE["ProfileError"], rf"^kodak_portra_400\.json: .*{message}"):
                    synthetic_profiles(directory, change_portra_400)

    def test_an_unreadable_profile_names_its_file(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "kodak_portra_400.json").write_text('{"info": ', encoding="utf-8")
            (Path(directory) / "banks").mkdir()
            with self.assertRaisesRegex(BUILD_SITE["ProfileError"], r"^kodak_portra_400\.json: JSONDecodeError"):
                BUILD_SITE["load_stocks"](Path(directory), Path(directory) / "banks")

    def test_profile_keys_are_plain_names_other_than_index(self):
        for key in ("index", "Kodak_Gold_200", "gold-200"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                profile = stored_profile("kodak_gold_200")
                profile["info"]["stock"] = key
                (Path(directory) / f"{key}.json").write_text(json.dumps(profile), encoding="utf-8")
                (Path(directory) / "banks").mkdir()
                with self.assertRaisesRegex(
                    BUILD_SITE["ProfileError"], rf"^{key}\.json: the file name is not a profile key"
                ):
                    BUILD_SITE["load_stocks"](Path(directory), Path(directory) / "banks")

    def test_grain_bank_names_are_escaped(self):
        stock = next(stock for stock in self.stocks if stock.key == "kodak_portra_400")
        aside = BUILD_SITE["grain_aside"](stock._replace(grain_bank='bank "a"&<b>'))
        self.assertIn('Resources/grain/bank%20%22a%22%26%3Cb%3E/NOTICE.md">Sources and licences</a>', aside)

    def test_scan_routes_use_the_plug_in_labels(self):
        source = (ROOT / "rust/film-juicer-plugin/src/ofx/params/color.rs").read_text(encoding="utf-8")
        labels = re.findall(r'\(c"[A-Za-z]+", c"([^"]+)"\)', SCAN_ROUTE_CHOICES.search(source).group(1))
        self.assertEqual(len(labels), 4)
        routes = [route for material in BUILD_SITE["MATERIALS"].values() for route in material.routes]
        self.assertEqual(set(routes), set(labels))

    def test_an_interior_missing_sample_splits_its_line(self):
        def remove_sample(key, profile):
            if key == "kodak_portra_400":
                profile["data"]["channel_density"][40][0] = None

        with tempfile.TemporaryDirectory() as directory:
            stock = next(one for one in synthetic_profiles(directory, remove_sample) if one.key == "kodak_portra_400")
        chart = next(chart for chart in BUILD_SITE["CHARTS"] if chart.slug == "density")
        xs, series = BUILD_SITE["chart_series"](chart, stock)
        runs = path_runs(BUILD_SITE["series_path"](chart, xs, series[0].values, BUILD_SITE["SHEET_PLOT"]))
        stored = [index for index, value in enumerate(series[0].values) if value is not None]
        self.assertEqual(len(runs), 2)
        self.assertEqual(sum(len(run) for run in runs), len(stored))
        self.assertAlmostEqual(runs[0][-1][0], exact_point(chart, xs[39], 0)[0], delta=PIXEL_TOLERANCE)
        self.assertAlmostEqual(runs[1][0][0], exact_point(chart, xs[41], 0)[0], delta=PIXEL_TOLERANCE)
        self.assertIn("<td>\u2014</td>", BUILD_SITE["chart_table"](chart, stock, xs, series))

    def test_lines_stop_at_the_first_and_last_stored_sample(self):
        chart = BUILD_SITE["CHARTS"][0]
        xs = [400.0, 450.0, 500.0, 550.0, 600.0, 650.0]
        d = BUILD_SITE["series_path"](chart, xs, [None, -2.0, -1.0, None, 0.5, None], BUILD_SITE["SHEET_PLOT"])
        runs = path_runs(d)
        self.assertEqual([len(run) for run in runs], [2, 1])
        self.assertTrue(d.endswith("h0"))
        self.assertAlmostEqual(runs[0][0][0], exact_point(chart, 450.0, 0)[0], delta=PIXEL_TOLERANCE)
        self.assertAlmostEqual(runs[-1][-1][0], exact_point(chart, 600.0, 0)[0], delta=PIXEL_TOLERANCE)

    def test_the_chart_code_has_no_smoothing_fitting_or_model_path(self):
        # Names and string literals in the generator, so comments and longer words never match.
        names = set()
        for node in ast.walk(ast.parse((ROOT / "scripts/build-site.py").read_text(encoding="utf-8"))):
            match node:
                case (
                    ast.Name(id=name) | ast.Attribute(attr=name) | ast.alias(name=name) | ast.Constant(value=str(name))
                ):
                    names.add(name)
                case ast.ImportFrom(module=str(name)):
                    names.add(name)
        forbidden = {
            "density_curves_model",
            "density_curves_layers",
            "hanatos",
            "erf",
            "erfc",
            "interp",
            "interpolate",
            "CubicSpline",
            "spline",
            "smooth",
            "polyfit",
            "numpy",
            "scipy",
        }
        self.assertIn("density_curves", names)
        self.assertEqual(names & forbidden, set())


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stocks = BUILD_SITE["load_stocks"]()

    def load(self, change=lambda manifest, files: None):
        with tempfile.TemporaryDirectory() as directory:
            return BUILD_SITE["load_renders"](self.stocks, synthetic_renders(directory, change))

    def test_every_sheet_shows_one_set(self):
        renders = self.load()
        self.assertEqual(set(renders.by_sheet), {stock.key for stock in self.stocks})
        shown = {key: (one.film.key, one.paper.key if one.paper else None) for key, one in renders.by_sheet.items()}
        self.assertEqual(shown["kodak_vision3_500t"], ("kodak_vision3_500t", "kodak_2383"))
        self.assertEqual(shown["kodak_2383"], ("kodak_portra_400", "kodak_2383"))
        self.assertEqual(shown["fujifilm_velvia_100"], ("fujifilm_velvia_100", None))
        # The default print's sheet shows the default film's own renders.
        self.assertIs(renders.by_sheet["kodak_portra_endura"], renders.by_sheet["kodak_portra_400"])
        self.assertEqual(renders.version, "2.0.0")
        self.assertEqual(
            [scene.title for scene in renders.scenes], ["Skin", "Foliage", "Saturated light", "Highlights"]
        )

    def test_the_comparison_names_what_rendered_its_after_side(self):
        comparison = self.load().comparison
        self.assertEqual((comparison.film.key, comparison.paper.key), ("kodak_portra_800", "kodak_2383"))
        self.assertEqual(comparison.development, "pulled one stop")
        self.assertEqual((comparison.before.width, comparison.before.height), (2048, 1152))
        self.assertNotEqual(comparison.before.path, comparison.after.path)

    def test_the_comparison_recipe_follows_the_manifest(self):
        cases = {
            ("pulled one stop", "kodak_2383"): "Kodak Portra 800, pulled one stop and printed onto Kodak Vision 2383",
            (None, "kodak_2383"): "Kodak Portra 800 printed onto Kodak Vision 2383",
            ("pulled one stop", None): "Kodak Portra 800, pulled one stop",
            (None, None): "Kodak Portra 800",
        }
        for (development, paper), after in cases.items():

            def change(manifest, files, development=development, paper=paper):
                route = "Negative print scan" if paper else "Negative direct scan"
                manifest["comparison"].update(development=development, print=paper, route=route)

            with self.subTest(development=development, paper=paper):
                self.assertEqual(BUILD_SITE["comparison_recipe"](self.load(change).comparison), after)

    def test_the_process_photographs_are_a_negative_and_its_print(self):
        renders = self.load()
        process, image = renders.process, BUILD_SITE["RenderImage"]
        self.assertEqual(process.negative, image("process/negative.jpg", 1456, 819))
        self.assertEqual(process.finished, image("process/print.jpg", 1456, 819))
        self.assertEqual((process.film.key, process.paper.key), ("kodak_portra_400", "kodak_endura_premier"))
        self.assertLessEqual({process.negative.path, process.finished.path}, BUILD_SITE["render_paths"](renders))

    def test_stock_pictures_say_how_each_film_is_printed(self):
        def change(manifest, files):
            manifest["landing_stocks"]["scene"] = "03-saturated-light.jpg"
            manifest["landing_stocks"]["films"][:3] = ["kodak_vision3_500t", "fujifilm_velvia_100", "fujifilm_c200"]

        pictures = STOCK_PICTURE.findall(BUILD_SITE["stock_pictures"](self.load(change), ""))
        self.assertEqual(
            [(source, material) for _, source, _, _, _, material in pictures[:3]],
            [
                (
                    "renders/scenes/kodak_vision3_500t/03-saturated-light.jpg",
                    "Motion picture negative, printed onto Vision 2383",
                ),
                ("renders/scenes/fujifilm_velvia_100/03-saturated-light.jpg", "Reversal"),
                (
                    "renders/scenes/fujifilm_c200/03-saturated-light.jpg",
                    "Negative, printed onto Crystal Archive Type II",
                ),
            ],
        )

    def test_readme_photographs_are_listed_but_on_no_page(self):
        renders = self.load()
        self.assertEqual(renders.banner, BUILD_SITE["RenderImage"]("hero/banner.jpg", 840, 630))
        self.assertEqual(renders.social_preview, BUILD_SITE["RenderImage"]("hero/social-preview.jpg", 512, 528))
        readme = {renders.banner.path, renders.social_preview.path}
        self.assertFalse(readme & BUILD_SITE["render_paths"](renders))

    def test_exhibits_name_their_variants_and_what_rendered_them(self):
        renders = self.load()
        exhibit = renders.exhibits["spectral-upsampling"]
        self.assertEqual(
            (exhibit.film.key, exhibit.paper.key),
            ("kodak_portra_400", "kodak_ektacolor_edge"),
        )
        self.assertEqual([variant.title for variant in exhibit.variants], ["Hanatos", "Arctic", "Athanor", "Mallett"])
        image = BUILD_SITE["RenderImage"]
        folder = "exhibits/spectral-upsampling"
        self.assertEqual(exhibit.variants[2].frame, image(f"{folder}/athanor-frame.jpg", 1320, 879))
        self.assertEqual(exhibit.variants[2].crop, image(f"{folder}/athanor-crop.jpg", 1320, 880))
        shown = {image.path for variant in exhibit.variants for image in (variant.frame, variant.crop)}
        self.assertLessEqual(shown, BUILD_SITE["render_paths"](renders))

    def test_every_exhibit_is_in_a_chapter(self):
        renders = self.load()
        unshown = renders._replace(exhibits={**renders.exhibits, "unshown": renders.exhibits["spectral-upsampling"]})
        with self.assertRaisesRegex(BUILD_SITE["RenderError"], r"^manifest\.json: exhibit 'unshown' is in no chapter$"):
            BUILD_SITE["site_pages"](self.stocks, unshown)

    def test_a_table_of_the_srgb_curve_is_srgb(self):
        # The common sRGB IEC61966-2.1 profile tabulates the curve in 1024 entries.
        table = icc_profile(table_curve([srgb_decoded(index / 1023) for index in range(1024)]))
        path = "scenes/kodak_gold_200/01-skin.jpg"
        renders = self.load(lambda manifest, files: files.update({path: jpeg_header(960, 640, table)}))
        self.assertEqual(renders.by_sheet["kodak_gold_200"].images[0].path, path)

    def test_incomplete_or_unfaithful_renders_stop_the_build(self):
        gold = "scenes/kodak_gold_200"
        srgb = icc_profile(parametric_curve(3, SRGB_PARAMETERS))

        def replace(path, data):
            return lambda manifest, files: files.update({path: data})

        def edit_set(film, paper, **fields):
            return lambda manifest, files: render_set(manifest, film, paper).update(fields)

        def edit_comparison(**fields):
            return lambda manifest, files: manifest["comparison"].update(fields)

        def drop_comparison(manifest, files):
            del manifest["comparison"]

        def edit_process(**fields):
            return lambda manifest, files: manifest["process"].update(fields)

        def drop_process(manifest, files):
            del manifest["process"]

        def drop_banner(manifest, files):
            del manifest["banner"]

        def drop_social_preview(manifest, files):
            del manifest["social_preview"]

        def move_banner(manifest, files):
            manifest["banner"] = "../outside.jpg"

        def edit_landing_stocks(**fields):
            return lambda manifest, files: manifest["landing_stocks"].update(fields)

        def swap_landing_film(key):
            def change(manifest, files):
                manifest["landing_stocks"]["films"][0] = key

            return change

        def drop_landing_stocks(manifest, files):
            del manifest["landing_stocks"]

        def edit_exhibit(**fields):
            return lambda manifest, files: manifest["exhibits"][0].update(fields)

        def edit_variant(index, **fields):
            return lambda manifest, files: manifest["exhibits"][0]["variants"][index].update(fields)

        def drop_exhibits(manifest, files):
            del manifest["exhibits"]

        def repeat_exhibit(manifest, files):
            manifest["exhibits"].append(manifest["exhibits"][0])

        def drop_2393(manifest, files):
            manifest["sets"].remove(render_set(manifest, "kodak_portra_400", "kodak_2393"))

        def add_unshown(manifest, files):
            folder = "scenes/gold_on_2383"
            manifest["sets"].append(
                {"directory": folder, "film": "kodak_gold_200", "print": "kodak_2383", "route": "Negative print scan"}
            )
            for scene in manifest["scenes"]:
                files[f"{folder}/{scene['file']}"] = jpeg_header(960, 640, srgb)

        def drop_version(manifest, files):
            del manifest["film_juicer_version"]

        def blank_title(manifest, files):
            manifest["scenes"][1]["title"] = " "

        def drop_file(manifest, files):
            del files[f"{gold}/03-saturated-light.jpg"]

        not_srgb = rf"^{gold}/01-skin\.jpg: the embedded colour profile is not sRGB: its rTRC tone curve"
        exhibit = r"manifest\.json: exhibit 'spectral-upsampling'"
        exhibit_folder = "exhibits/spectral-upsampling"
        gamma_24 = icc_profile(parametric_curve(0, (2.4,)))
        gamma_24_type_3 = icc_profile(parametric_curve(3, (2.4, 1, 0, 0, 0)))
        gamma_22_table = icc_profile(table_curve([(index / 1023) ** 2.2 for index in range(1024)]))
        gamma_22_entry = icc_profile(b"curv" + bytes(4) + (1).to_bytes(4, "big") + round(2.2 * 256).to_bytes(2, "big"))
        cases = [
            (rf"^{gold}/03-saturated-light\.jpg: missing$", drop_file),
            (r"^manifest\.json: scene 2 title: needs text$", blank_title),
            (r"^manifest\.json: KeyError\('film_juicer_version'\)$", drop_version),
            (
                r"^kodak_2393: no renders of Kodak Portra 400 printed onto Kodak Vision Premier 2393 for its sheet$",
                drop_2393,
            ),
            (r"^manifest\.json: set 'scenes/gold_on_2383' is on no sheet$", add_unshown),
            (r"^scenes/stray\.jpg: not in manifest\.json$", replace("scenes/stray.jpg", jpeg_header(960, 640, srgb))),
            (rf"^{gold}/01-skin\.jpg: not a JPEG file$", replace(f"{gold}/01-skin.jpg", b"GIF89a")),
            (
                rf"^{gold}/01-skin\.jpg: no embedded colour profile",
                replace(f"{gold}/01-skin.jpg", jpeg_header(960, 640, None)),
            ),
            # Gamma 2.4 as the delivered renders were first tagged, a type 0 curve, and as type 3.
            (not_srgb, replace(f"{gold}/01-skin.jpg", jpeg_header(960, 640, gamma_24))),
            (not_srgb, replace(f"{gold}/01-skin.jpg", jpeg_header(960, 640, gamma_24_type_3))),
            # Gamma 2.2, as a 1024-entry table and as a one-entry curve, which holds a gamma.
            (not_srgb, replace(f"{gold}/01-skin.jpg", jpeg_header(960, 640, gamma_22_table))),
            (not_srgb, replace(f"{gold}/01-skin.jpg", jpeg_header(960, 640, gamma_22_entry))),
            (
                r"^Foliage: the renders differ in size \(960 × 632, 960 × 640\)",
                replace(f"{gold}/02-foliage.jpg", jpeg_header(960, 632, srgb)),
            ),
            (
                rf"^manifest\.json: set '{gold}': a print route names its print, and a direct route none$",
                edit_set("kodak_gold_200", "kodak_portra_endura", print=None),
            ),
            (
                rf"^manifest\.json: set '{gold}': print 'kodak_gold_200' is not a print profile$",
                edit_set("kodak_gold_200", "kodak_portra_endura", print="kodak_gold_200"),
            ),
            (
                r"^manifest\.json: set 'scenes/fujifilm_velvia_100': 'Negative print scan' is not a scan route of "
                r"Fujifilm Velvia 100$",
                edit_set("fujifilm_velvia_100", None, route="Negative print scan"),
            ),
            (
                r"^manifest\.json: set '\.\./outside': needs a distinct directory",
                edit_set("kodak_gold_200", "kodak_portra_endura", directory="../outside"),
            ),
            (r"^manifest\.json: KeyError\('comparison'\)$", drop_comparison),
            (
                r"^manifest\.json: comparison: before is 2048 × 1152 and after 2048 × 1280; both sides show one "
                r"frame and crop$",
                replace("hero/comparison-after.jpg", jpeg_header(2048, 1280, srgb)),
            ),
            (
                r"^manifest\.json: comparison: before and after need distinct files$",
                edit_comparison(after="hero/comparison-before.jpg"),
            ),
            (
                r"^manifest\.json: comparison: '\.\./outside\.jpg' is not a path",
                edit_comparison(before="../outside.jpg"),
            ),
            (r"^manifest\.json: comparison development: needs text$", edit_comparison(development="")),
            (
                r"^manifest\.json: comparison: a print route names its print, and a direct route none$",
                edit_comparison(print=None),
            ),
            (
                r"^hero/comparison-after\.jpg: no embedded colour profile",
                replace("hero/comparison-after.jpg", jpeg_header(2048, 1280, None)),
            ),
            (r"^manifest\.json: KeyError\('process'\)$", drop_process),
            (
                r"^manifest\.json: process: negative and finished need distinct files$",
                edit_process(finished="process/negative.jpg"),
            ),
            (
                r"^manifest\.json: process: negative is 1456 × 819 and finished 1456 × 800; both sides show one "
                r"frame and crop$",
                replace("process/print.jpg", jpeg_header(1456, 800, srgb)),
            ),
            (
                r"^manifest\.json: process: shows a negative film and its print$",
                edit_process(print=None, route="Negative direct scan"),
            ),
            (
                r"^manifest\.json: process: shows a negative film and its print$",
                edit_process(film="fujifilm_velvia_100", route="Positive print scan"),
            ),
            (
                r"^process/negative\.jpg: no embedded colour profile",
                replace("process/negative.jpg", jpeg_header(1456, 819, None)),
            ),
            (r"^manifest\.json: KeyError\('banner'\)$", drop_banner),
            (r"^manifest\.json: banner: '\.\./outside\.jpg' is not a path", move_banner),
            (r"^hero/banner\.jpg: no embedded colour profile", replace("hero/banner.jpg", jpeg_header(840, 630, None))),
            (r"^manifest\.json: KeyError\('social_preview'\)$", drop_social_preview),
            (
                r"^hero/social-preview\.jpg: no embedded colour profile",
                replace("hero/social-preview.jpg", jpeg_header(512, 528, None)),
            ),
            (r"^manifest\.json: KeyError\('landing_stocks'\)$", drop_landing_stocks),
            (
                r"^manifest\.json: landing_stocks: '05-night\.jpg' is not the file of a scene$",
                edit_landing_stocks(scene="05-night.jpg"),
            ),
            (
                r"^manifest\.json: landing_stocks: needs six different films$",
                edit_landing_stocks(films=["kodak_portra_400", "kodak_gold_200"]),
            ),
            (r"^manifest\.json: landing_stocks: needs six different films$", swap_landing_film("fujifilm_c200")),
            (
                r"^manifest\.json: landing_stocks: film 'kodak_gold_100' is not a capture profile$",
                swap_landing_film("kodak_gold_100"),
            ),
            (
                r"^manifest\.json: landing_stocks: film 'kodak_2383' is not a capture profile$",
                swap_landing_film("kodak_2383"),
            ),
            (r"^manifest\.json: KeyError\('exhibits'\)$", drop_exhibits),
            (rf"^{exhibit} is listed twice$", repeat_exhibit),
            (rf"^{exhibit}: needs one or more variants with different titles$", edit_exhibit(variants=[])),
            (rf"^{exhibit}: needs one or more variants with different titles$", edit_variant(1, title="Hanatos")),
            (rf"^{exhibit} variant 2 title: needs text$", edit_variant(1, title=" ")),
            (
                rf"^{exhibit} variant 1 frame: '\.\./outside\.jpg' is not a path",
                edit_variant(0, frame="../outside.jpg"),
            ),
            (
                rf"^{exhibit}: every frame and crop needs a file of its own$",
                edit_variant(1, crop=f"{exhibit_folder}/hanatos-crop.jpg"),
            ),
            (
                rf"^{exhibit}: the frames differ in size \(1320 × 879, 1600 × 1066\); every variant shows the same "
                r"frame$",
                replace(f"{exhibit_folder}/athanor-frame.jpg", jpeg_header(1600, 1066, srgb)),
            ),
            (
                rf"^{exhibit}: a print route names its print, and a direct route none$",
                edit_exhibit(print=None),
            ),
            (
                rf"^{exhibit_folder}/mallett-crop\.jpg: no embedded colour profile",
                replace(f"{exhibit_folder}/mallett-crop.jpg", jpeg_header(1320, 880, None)),
            ),
        ]
        for message, change in cases:
            with self.subTest(message=message), self.assertRaisesRegex(BUILD_SITE["RenderError"], message):
                self.load(change)


class ContentTests(unittest.TestCase):
    """The content loader and the Markdown renderer, on small synthetic sources."""

    @classmethod
    def setUpClass(cls):
        cls.parser = BUILD_SITE["markdown_parser"]()
        cls.renders = BUILD_SITE["load_renders"](BUILD_SITE["load_stocks"]())

    def render(self, body, **options):
        page = BUILD_SITE["MarkdownPage"](self.parser, "site/content/manual/09-test.md", 4, {"main"}, **options)
        return page.render(body)

    def test_unsupported_markdown_stops_the_build(self):
        cases = {
            "Text\n\n<div>raw</div>\n": "html_block",
            "Text with <b>raw</b> inline.\n": "html_inline",
            "Text\n\n![frame](frame.png)\n": "image",
            "Text\n\n> quoted\n": "blockquote_open",
            "Text\n\n    indented code\n": "code_block",
            "Text\n\n---\n": "hr",
            "# Title\n": "sections here start at ##",
            "| A | B |\n| --- | --- |\n| 1 | 2 |\n": "a table needs a heading above it",
            "## Same\n\n## Same\n": "the id same is already used on this page",
            "## Main\n": "the id main is already used on this page",
            "## Part\n\n##### Too deep\n": "headings go no deeper than ####",
            "```python\nprint()\n```\n": "not 'python'",
        }
        for body, message in cases.items():
            with self.subTest(body=body), self.assertRaisesRegex(BUILD_SITE["ContentError"], re.escape(message)):
                self.render(body, chapter="09")

    def test_errors_name_the_file_and_line(self):
        with self.assertRaisesRegex(BUILD_SITE["ContentError"], r"^site/content/manual/09-test\.md:9: image "):
            self.render("Text\n\nMore\n\n![frame](frame.png)\n", chapter="09")

    def test_components_check_their_fields(self):
        cases = {
            '```note\ntitle = "T"\n```\n': "missing text",
            '```warning\ntitle = "T"\ntext = "X"\nextra = 1\n```\n': "unknown field extra",
            '```exhibit\ncaption = "C"\nrenders = "spectral-upsampling"\n```\n': "needs a switch label",
            '```exhibit\nrenders = "spectral-upsampling"\n```\n': "missing caption",
            '```exhibit\ncaption = "C"\nswitch = "S"\nrenders = "unlisted"\n```\n': (
                "exhibit renders 'unlisted' are not in site/renders/manifest.json"
            ),
            '```exhibit\ncaption = "C"\nswitch = "S"\nrenders = "spectral-upsampling"\nvariants = ["A"]\n```\n': (
                "unknown field variants"
            ),
            '```note\ntitle = "T"\ntext = "<b>raw</b>"\n```\n': "html_inline",
            '```note\ntitle = "T\n```\n': "note: ",
        }
        for body, message in cases.items():
            with self.subTest(body=body), self.assertRaisesRegex(BUILD_SITE["ContentError"], re.escape(message)):
                self.render(body, chapter="09", renders=self.renders)
        with self.assertRaisesRegex(BUILD_SITE["ContentError"], "belongs in a manual chapter"):
            self.render('```warning\ntitle = "T"\ntext = "X"\n```\n')

    def test_components_have_labels_and_ids_of_their_own(self):
        note = '```note\ntitle = "Range"\ntext = "Held at *one*."\n```\n\n'
        warning = '```warning\ntitle = "GPU"\ntext = "Set it first."\n```\n\n'
        exhibit = (
            '```exhibit\ncaption = "Held *all* controls."\nswitch = "Method"\nrenders = "spectral-upsampling"\n```\n\n'
        )
        rendered = self.render(
            f"## Section\n\n{note}{note}{warning}{exhibit}{exhibit}", chapter="09", renders=self.renders, root="../"
        )
        self.assertEqual(rendered.exhibits, ("spectral-upsampling", "spectral-upsampling"))
        rendered = rendered.html
        for label in ("note-09-1", "note-09-2"):
            self.assertIn(
                f'<aside class="note" aria-labelledby="{label}">\n<p class="note-label" id="{label}">Note / Range</p>\n'
                '<p class="note-text">Held at <em>one</em>.</p>\n</aside>',
                rendered,
            )
        self.assertIn('<p class="warning-label" id="warning-09-1">Warning / GPU</p>', rendered)
        self.assertIn('<p class="warning-text">Set it first.</p>', rendered)
        self.assertIn('<figure class="exhibit" id="exhibit-09-2" data-exhibit>', rendered)
        self.assertIn(
            "<figcaption><b>Exhibit 09-1</b> · Held <em>all</em> controls. Kodak Portra 400 printed", rendered
        )
        self.assertIn(
            '<div class="exhibit-switch" role="group" aria-label="Method" data-exhibit-switch hidden>', rendered
        )
        self.assertEqual(rendered.count('data-variant-button="exhibit-09-1-hanatos" aria-pressed="true"'), 1)
        variants = len(self.renders.exhibits["spectral-upsampling"].variants)
        self.assertEqual(
            rendered.count('<img class="exhibit-crop" src="../renders/exhibits/spectral-upsampling/'), 2 * variants
        )

    def test_tables_have_header_cells_and_a_named_region(self):
        rendered = self.render("## Controls\n\n| Control | Default |\n| --- | --- |\n| Gamma | `1.0` |\n").html
        self.assertIn('<div class="table-scroll" tabindex="0" role="region" aria-labelledby="controls">', rendered)
        self.assertIn('<th scope="col">Control</th>', rendered)
        # On a phone each cell stands beside its column's heading.
        self.assertIn(
            '<tr>\n<th scope="row">Gamma</th>\n<td data-label="Default"><code>1.0</code></td>\n</tr>', rendered
        )

    def test_sections_and_summary(self):
        rendered = self.render("Opening **line**.\n\n## First part\n\n### Detail\n\n## Second\n", id_prefix="v1-")
        self.assertEqual(rendered.summary, "Opening <strong>line</strong>.")
        self.assertEqual(rendered.sections, (("v1-first-part", "First part"), ("v1-second", "Second")))
        self.assertIsNone(self.render("## Heading first\n").summary)
        with self.assertRaisesRegex(BUILD_SITE["ContentError"], "sections here start at ###"):
            self.render("Text\n\n## Too high\n", top_heading="h3")

    def test_code_blocks_are_escaped(self):
        rendered = self.render("```sh\necho '<b>' && ls\n```\n").html
        self.assertIn("<pre class=\"code\"><code>echo '&lt;b&gt;' &amp;&amp; ls</code></pre>", rendered)

    def write(self, directory, name, text):
        path = Path(directory) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_front_matter_is_checked(self):
        required, optional = BUILD_SITE["RELEASE_FIELDS"], BUILD_SITE["RELEASE_OPTIONAL_FIELDS"]
        good = 'version = "2.0.0"\ntag = "v2.0.0"\ndate = 2027-01-02\ntitle = "T"\nkind = "K"\n'
        cases = {
            "no front matter\n": "expected TOML front matter",
            "+++\nversion = \n+++\nBody\n": "front matter: ",
            f"+++\n{good}colour = 1\n+++\nBody\n": "unknown field colour",
            f"+++\n{good.replace('2027-01-02', chr(34) + '2027' + chr(34))}+++\nBody\n": "date must be a date",
            f'+++\n{good}windows = "Setup 2.exe"\n+++\nBody\n': "windows 'Setup 2.exe' does not match",
            '+++\ntitle = "T"\n+++\nBody\n': "missing version",
        }
        with tempfile.TemporaryDirectory() as directory:
            for text, message in cases.items():
                path = self.write(directory, "2.0.0.md", text)
                with self.subTest(text=text), self.assertRaisesRegex(BUILD_SITE["ContentError"], re.escape(message)):
                    BUILD_SITE["read_content"](path, required, optional)
            fields, body, line = BUILD_SITE["read_content"](
                self.write(directory, "2.0.0.md", f"+++\n{good}+++\nBody\n"), required, optional
            )
        self.assertEqual((fields["date"], body, line), (datetime.date(2027, 1, 2), "Body\n", 7))

    def test_latest_release_gives_downloads_and_requirements(self):
        releases = BUILD_SITE["load_releases"]()
        self.assertEqual(
            [release.date for release in releases], sorted((release.date for release in releases), reverse=True)
        )
        latest = BUILD_SITE["latest_release"](releases)
        self.assertFalse(latest.prerelease)
        self.assertEqual(latest, next(release for release in releases if not release.prerelease))
        bare = latest._replace(requirements=None, linux=None)
        with self.assertRaisesRegex(BUILD_SITE["ContentError"], r"must give linux, requirements$"):
            BUILD_SITE["latest_release"]([bare])
        with self.assertRaisesRegex(BUILD_SITE["ContentError"], "no release that is not a pre-release"):
            BUILD_SITE["latest_release"]([latest._replace(prerelease=True)])

    def test_release_index_keeps_the_title_in_the_version_link(self):
        release = BUILD_SITE["latest_release"](BUILD_SITE["load_releases"]())._replace(title="Film & print")
        rendered = {release.version: self.render("Notes.")}
        page = BUILD_SITE["releases_page"]([release], rendered, release)
        version = f"v{release.version}"
        self.assertIn(f'<a href="#{version}"><b>{version}</b> <span>Film &amp; print</span></a>', page.main)
        self.assertIn(f'<article class="release" id="{version}"', page.main)
        self.assertIn('<script src="../assets/js/site.js" defer></script>', page.main)

    def test_releases_and_chapters_are_unique_and_numbered(self):
        release = '+++\nversion = "2.0.0"\ntag = "v2"\ndate = 2027-01-02\ntitle = "T"\nkind = "K"\n+++\nBody\n'
        chapter = '+++\ntitle = "T"\nlede = "L"\n+++\nBody\n'
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, "a.md", release)
            self.write(directory, "b.md", release.replace('tag = "v2"', 'tag = "v3"').replace("01-02", "01-03"))
            with self.assertRaisesRegex(BUILD_SITE["ContentError"], "more than one release has the version 2.0.0"):
                BUILD_SITE["load_releases"](Path(directory))
        with tempfile.TemporaryDirectory() as directory:
            self.write(directory, "01-one.md", chapter)
            self.write(directory, "03-three.md", chapter)
            with self.assertRaisesRegex(
                BUILD_SITE["ContentError"], r"numbered 01 upwards without gaps, not \['01', '03'\]"
            ):
                BUILD_SITE["load_chapters"](Path(directory))
            self.write(directory, "2-two.md", chapter)
            with self.assertRaisesRegex(BUILD_SITE["ContentError"], "<two-digit number>-<page name>.md"):
                BUILD_SITE["load_chapters"](Path(directory))

    def test_placeholders_name_the_file(self):
        with self.assertRaisesRegex(
            BUILD_SITE["ContentError"], r"^a\.md: no value for template placeholders: \['nothing'\]"
        ):
            BUILD_SITE["filled"]("a.md", "{{nothing}}", {})

    def test_missing_markdown_it_names_the_requirements(self):
        with unittest.mock.patch.dict(sys.modules, {"markdown_it": None}):
            with self.assertRaisesRegex(ModuleNotFoundError, "pip install -r scripts/site-requirements.txt"):
                BUILD_SITE["markdown_parser"]()


class PageControls(HTMLParser):
    """Each control's accessible name, and any div or span posing as a control."""

    INTERACTIVE_ROLES = {
        "button",
        "link",
        "checkbox",
        "radio",
        "switch",
        "tab",
        "slider",
        "menuitem",
        "option",
        "textbox",
    }

    def __init__(self):
        super().__init__()
        self.controls = []  # (tag, name)
        self.fake_controls = []
        self.handlers = []
        self.open = []  # [tag, attributes, text] for controls named by their content
        self.labels = 0

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        self.handlers += [f"{tag} {name}" for name in values if name.startswith("on")]
        if tag in ("div", "span") and values.get("role") in self.INTERACTIVE_ROLES:
            self.fake_controls.append(f"{tag} role={values['role']}")
        if tag == "label":
            self.labels += 1
        named = values.get("aria-label") or values.get("aria-labelledby")
        if tag in ("input", "select", "textarea"):
            self.controls.append((tag, named or ("label" if self.labels else "")))
        elif tag in ("a", "button") and (tag == "button" or "href" in values):
            self.open.append([tag, named, ""])

    def handle_endtag(self, tag):
        if tag == "label":
            self.labels -= 1
        if self.open and self.open[-1][0] == tag:
            control, named, text = self.open.pop()
            self.controls.append((control, named or " ".join(text.split())))

    def handle_data(self, data):
        for control in self.open:
            control[2] += data


class BuiltSiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.output = BUILD_SITE["build"](Path(cls.directory.name) / "site")

    def files(self, root):
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def test_every_page_is_built(self):
        stocks = BUILD_SITE["load_stocks"]()
        pages = BUILD_SITE["site_pages"](stocks, BUILD_SITE["load_renders"](stocks))
        # The landing page, the register, 28 sheets, the manual index, four chapters and the release notes.
        self.assertEqual(len(pages), 36)
        for page in pages:
            self.assertTrue((self.output / page.path).is_file(), page.path)
        self.assertTrue((self.output / "assets/fonts/OFL.txt").is_file())

    def test_build_is_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            again = BUILD_SITE["build"](Path(directory) / "site")
            self.assertEqual(self.files(again), self.files(self.output))

    def test_stylesheet_carries_the_corner_tokens(self):
        stylesheet = (self.output / "assets/css/site.css").read_text(encoding="utf-8")
        self.assertTrue(stylesheet.startswith(BUILD_SITE["corner_tokens_css"]()))
        self.assertIn("--continuous-corner-r12-clip: shape(", stylesheet)

    def test_nothing_loads_from_another_host(self):
        for path in site_text_files(self.output):
            text = path.read_text(encoding="utf-8")
            loads = read_page(path).loads if path.suffix == ".html" else []
            loads += [match[0] or match[1] for match in CSS_REFERENCE.findall(text)]
            for reference in loads:
                self.assertFalse(is_external(reference), f"{path.relative_to(self.output)} loads {reference}")
        scripts = sorted(self.output.rglob("*.js"))
        self.assertTrue(scripts)
        for path in scripts:
            # fetch() and every other request take addresses built from page attributes.
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"[a-z]+://|[\"'`]//", path.name)

    def test_internal_links_and_assets_resolve(self):
        pages = {path: read_page(path) for path in self.output.rglob("*.html")}
        checked = 0
        for path in site_text_files(self.output):
            text = path.read_text(encoding="utf-8")
            references = [match[0] or match[1] for match in CSS_REFERENCE.findall(text)]
            if path in pages:
                references += pages[path].loads + pages[path].links
            for reference in references:
                if is_external(reference):
                    continue
                parts = urlsplit(reference)
                target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
                self.assertTrue(target.is_relative_to(self.output), f"{path.name}: {reference} leaves the site")
                self.assertTrue(target.is_file(), f"{path.name}: {reference} is missing")
                if parts.fragment and target.suffix == ".html":
                    self.assertIn(parts.fragment, pages[target].ids, f"{path.name}: {reference}")
                checked += 1
        self.assertGreater(checked, 0)

    def stock_pages(self):
        return {path.stem: path.read_text(encoding="utf-8") for path in sorted((self.output / "stocks").glob("*.html"))}

    def test_plotted_points_are_the_stored_samples(self):
        charts = {chart.slug: chart for chart in BUILD_SITE["CHARTS"]}
        plotted = 0
        for key, text in self.stock_pages().items():
            if key == "index":
                continue
            data = stored_profile(key)["data"]
            sheet = sheet_charts(text)
            self.assertEqual(sheet.keys(), charts.keys(), key)
            for slug, chart in charts.items():
                xs, series = stored_series(data, slug)
                self.assertEqual(sheet[slug]["lines"].keys(), series.keys(), f"{key} {slug}")
                for name, values in series.items():
                    d = sheet[slug]["lines"][name]
                    self.assertTrue(STRAIGHT_PATH.fullmatch(d), f"{key} {slug} {name}: {d[:80]}")
                    expected, drawn = stored_runs(chart, xs, values), path_runs(d)
                    self.assertEqual(
                        [len(run) for run in drawn], [len(run) for run in expected], f"{key} {slug} {name}"
                    )
                    for drawn_run, expected_run in zip(drawn, expected, strict=True):
                        for (x, y), (exact_x, exact_y) in zip(drawn_run, expected_run, strict=True):
                            self.assertLessEqual(
                                max(abs(x - exact_x), abs(y - exact_y)), PIXEL_TOLERANCE, f"{key} {slug} {name}"
                            )
                            plotted += 1
        self.assertGreater(plotted, 28 * 81 * 6)

    def test_tables_list_every_stored_sample(self):
        charts = {chart.slug: chart for chart in BUILD_SITE["CHARTS"]}
        for key, text in self.stock_pages().items():
            if key == "index":
                continue
            data = stored_profile(key)["data"]
            for slug, chart in charts.items():
                xs, series = stored_series(data, slug)
                rows = sheet_charts(text)[slug]["rows"]
                self.assertEqual(len(rows), len(xs), f"{key} {slug}")
                for index, (pixel_x, label, cells) in enumerate(rows):
                    self.assertEqual(float(label), xs[index])
                    self.assertAlmostEqual(
                        float(pixel_x), exact_point(chart, xs[index], chart.y.low)[0], delta=PIXEL_TOLERANCE
                    )
                    for (pixel_y, shown), values in zip(cells, series.values(), strict=True):
                        value = values[index]
                        if value is None:
                            self.assertEqual((pixel_y, shown), ("", "\u2014"), f"{key} {slug} row {index}")
                        else:
                            self.assertEqual(float(shown), value, f"{key} {slug} row {index}")
                            self.assertAlmostEqual(
                                float(pixel_y), exact_point(chart, xs[index], value)[1], delta=PIXEL_TOLERANCE
                            )

    def test_every_chart_credits_its_profile_without_its_file_or_hash(self):
        for key, text in self.stock_pages().items():
            if key == "index":
                continue
            content = (PROFILES / f"{key}.json").read_bytes()
            digest, version = hashlib.sha256(content).hexdigest(), json.loads(content)["metadata"]["version"]
            for slug, chart in sheet_charts(text).items():
                attributes = chart["attributes"]
                self.assertEqual(
                    (attributes["data-profile"], attributes["data-profile-version"], attributes["data-profile-digest"]),
                    (key, version, digest),
                    f"{key} {slug}",
                )
            credit = f"spektrafilm profile {version} by Andrea Volpato, CC BY-SA 4.0."
            self.assertEqual(text.count(f"<desc>Data: {credit}</desc>"), 3, key)
            provenance = re.search(r'id="profile-title">Profile data</h2>\n<p>(.*?)</p>', text).group(1)
            self.assertTrue(re.sub(r"<[^>]+>", "", provenance).startswith(credit), key)
            for address in ("SPEKTRAFILM_URL", "AUTHOR_URL", "CC_BY_SA_URL"):
                self.assertIn(f'href="{BUILD_SITE[address]}"', provenance, key)
            self.assertEqual(text.count(digest), 3, key)  # the charts' data attributes only
            self.assertNotIn("Resources/profiles", text, key)

    def test_every_chart_shows_the_whole_of_both_axes(self):
        for key, text in self.stock_pages().items():
            if key == "index":
                continue
            for slug, chart in sheet_charts(text).items():
                axes = next(one for one in BUILD_SITE["CHARTS"] if one.slug == slug)
                expected = [
                    (0.0, exact_point(axes, axes.x.low, tick)[1] / 10, BUILD_SITE["axis_number"](tick))
                    for tick in axes.y.ticks
                ] + [
                    (exact_point(axes, tick, axes.y.low)[0] / 10, 100.0, BUILD_SITE["axis_number"](tick))
                    for tick in axes.x.ticks
                ]
                self.assertEqual([label for *_, label in chart["ticks"]], [label for *_, label in expected], slug)
                for (x, y, _), (exact_x, exact_y, _) in zip(chart["ticks"], expected, strict=True):
                    self.assertAlmostEqual(float(x), exact_x, delta=PIXEL_TOLERANCE)
                    self.assertAlmostEqual(float(y), exact_y, delta=PIXEL_TOLERANCE)

    def test_no_line_crosses_a_peak_letter_at_any_width(self):
        letters = 0
        for key, text in self.stock_pages().items():
            if key == "index":
                continue
            for slug, chart in sheet_charts(text).items():
                if slug == "curves":  # its letters follow the ends of the lines
                    continue
                self.assertEqual([name for *_, name in chart["labels"]], ["C", "M", "Y"], f"{key} {slug}")
                # The plot area the style sheet gives a window from 320 px wide to the page's limit.
                for width in range(178, 960, 60):
                    across, down = width / 1000, max(200.0, width * 9 / 26) / 1000
                    lines = [
                        (name, [(x * across, y * down) for x, y in run])
                        for name, d in chart["lines"].items()
                        for run in path_runs(d)
                    ]
                    for x, y, dy, name in chart["labels"]:
                        crossed = lines_near_letter(lines, float(x) * 10 * across, float(y) * 10 * down + int(dy))
                        self.assertEqual(crossed, set(), f"{key} {slug} {name} at {width} px")
                        letters += 1
        self.assertGreater(letters, 28 * 2 * 3)

    def test_compare_data_matches_the_other_sheet(self):
        pages = self.stock_pages()
        files = sorted((self.output / "assets/data/compare").glob("*.json"))
        self.assertEqual({path.stem for path in files}, pages.keys() - {"index"})
        for path in files:
            other = json.loads(path.read_text(encoding="utf-8"))
            text = pages[path.stem]
            sheet = sheet_charts(text)
            self.assertEqual(other["name"], stored_profile(path.stem)["info"]["name"])
            for slug, paths in other["paths"].items():
                self.assertEqual(paths, {name: sheet[slug]["lines"][name] for name in "cmy"}, f"{path.name} {slug}")
                self.assertEqual(set(sheet[slug]["compare"].values()), {""})
            # The same pictures as its own sheet, and the same credit with every stock linked.
            self.assertEqual(other["scenes"]["images"], [source for source, *_ in SCENE_FIGURE.findall(text)])
            own = re.search(r'<p class="scene-credit">(.*?)</p>', text).group(1)
            credit = other["scenes"]["credit"]
            self.assertEqual(re.sub(r"<[^>]+>", "", credit), re.sub(r"<[^>]+>", "", own), path.name)
            linked = re.findall(r'<a href="([^"]+)\.html">', credit)
            self.assertEqual(len(linked), 1 if credit.endswith(", scanned without a print") else 2, path.name)
            self.assertIn(path.stem, linked)
            self.assertLessEqual(set(linked), pages.keys())
            self.assertEqual(set(re.findall(r'<a href="([^"]+)\.html">', own)), set(linked) - {path.stem})

    def test_a_sheet_offers_every_other_stock_in_the_scenes_and_on_the_charts(self):
        pages = self.stock_pages()
        names = {key: stored_profile(key)["info"]["name"] for key in pages if key != "index"}
        for key in names:
            selects = re.findall(r'<select data-compare="([a-z]+)">(.*?)</select>', pages[key])
            self.assertEqual([part for part, _ in selects], ["scenes", "charts"], key)
            self.assertEqual(selects[0][1], selects[1][1], key)
            options = re.findall(r'<option value="([^"]+)" data-switch-name="([^"]+)">([^<]+)</option>', selects[0][1])
            self.assertEqual({value: name for value, _, name in options}, {k: v for k, v in names.items() if k != key})
            own = re.search(r'aria-hidden="true">A</span><span>([^<]+)</span>', pages[key]).group(1)
            switch_names = [own, *(name for _, name, _ in options)]
            self.assertEqual(len(set(switch_names)), len(names), key)
            for name, full in zip(switch_names, [names[key], *(full for *_, full in options)], strict=True):
                self.assertTrue(full.endswith(f" {name}"), f"{full}: {name}")
            # The values beside the charts always belong to the sheet's own stock.
            self.assertEqual(pages[key].count(f'data-reading="{names[key]} at '), 3)
            self.assertEqual(pages[key].count(f"Solid · {names[key]}, with its values below"), 3)

    def test_pages_work_without_javascript(self):
        for key, text in self.stock_pages().items():
            # Only the Stocks page has filters.
            self.assertEqual(text.count('<div class="facets" data-facets hidden>'), int(key == "index"), key)
            if key == "index":
                continue
            self.assertEqual(text.count('<label class="compare" data-compare-control hidden>'), 2, key)
            self.assertRegex(text, r'<div class="scene-switch" [^>]*data-scene-switch hidden>')
            self.assertRegex(text, r'<div class="chart-tabs" [^>]*data-chart-tabs hidden>')
            self.assertEqual(text.count(" data-compare-legend hidden>"), 3, key)
            # The way back to the full list, and to the charts, where the list is not beside the sheet.
            self.assertRegex(
                text, r'<nav class="sheet-nav" [^>]*>\n<a href="index\.html">[^<]+</a>\n<a href="#charts">[^<]+</a>'
            )
            self.assertEqual(text.count('<p class="chart-readout" data-chart-readout hidden>'), 3, key)
            self.assertEqual(text.count('<p class="visually-hidden" data-chart-announce aria-live="polite">'), 3, key)
            self.assertEqual(text.count('<figcaption><h3 class="chart-title">'), 3, key)
            self.assertLess(text.index('<ul class="scene-grid">'), text.index('<figure class="chart"'), key)
            self.assertEqual(text.count('<p class="chart-cue">'), 3, key)
            self.assertEqual(len(FIGURE.findall(text)), 3, key)

    def test_register_lists_every_stock_by_material(self):
        stocks = BUILD_SITE["load_stocks"]()
        expected = [
            (heading, str(len(listed)), [(stock.key, stock.name) for stock in listed])
            for heading, material in (
                ("Negative film", "negative"),
                ("Reversal film", "reversal"),
                ("Print material", "print"),
            )
            for listed in [[stock for stock in stocks if stock.material == material]]
        ]
        notes = {stock.key: "Motion picture" for stock in stocks if stock.use == "cine"}
        notes |= {"kodak_portra_400": "Default", "kodak_portra_endura": "Default"}
        for key, text in self.stock_pages().items():
            groups = re.findall(
                r'<p class="register-material" id="(register-[a-z]+)"><span>([^<]+)</span> '
                r'<span class="register-material-count">(\d+)</span></p>\n<ul aria-labelledby="\1">(.*?)</ul>',
                text,
                re.DOTALL,
            )
            if key == "index":
                self.assertEqual(groups, [])
                continue
            records = [
                re.findall(
                    r'<a class="record" href="([a-z0-9_]+)\.html"( aria-current="page")?><span>([^<]+)</span>'
                    r'(?: <span class="record-note">([^<]+)</span>)?</a>',
                    group,
                )
                for *_, group in groups
            ]
            shown = [
                (heading, count, [(href, name) for href, _, name, _ in listed])
                for (_, heading, count, _), listed in zip(groups, records, strict=True)
            ]
            self.assertEqual(shown, expected, key)
            every = [record for listed in records for record in listed]
            self.assertEqual([href for href, current, *_ in every if current], [key])
            self.assertEqual({href: note for href, _, _, note in every if note}, notes, key)

    def test_sheet_heads_and_links(self):
        stocks = BUILD_SITE["load_stocks"]()
        roles = {}
        for stock in stocks:
            text = (self.output / f"stocks/{stock.key}.html").read_text(encoding="utf-8")
            notice = f"Resources/grain/{stock.grain_bank}/NOTICE.md"
            if stock.grain_bank is None:
                self.assertNotIn('id="grain-title"', text)
            else:
                self.assertIn(f'href="{BUILD_SITE["REPOSITORY_FILES"]}{notice}"', text)
                self.assertTrue((ROOT / notice).is_file())
            credit = re.search(r'<p class="scene-credit">(.*?)</p>', text).group(1)
            if stock.target_print is not None:
                self.assertIn(f' printed onto <a href="{stock.target_print}.html">', credit)
            roles[stock.key] = re.search(r'<p class="sheet-role">([^<]+)</p>', text).group(1)
        self.assertEqual(roles["kodak_vision3_500t"], "Specimen sheet / Negative film / Motion picture")
        self.assertEqual(roles["kodak_portra_endura"], "Specimen sheet / Print material / Stills / Default")
        index = (self.output / "stocks/index.html").read_text(encoding="utf-8")
        for label, count in (("Negative", 16), ("Reversal", 4), ("Print", 8), ("Stills", 21), ("Motion picture", 7)):
            self.assertIn(f'aria-pressed="false">{label} <span class="facet-count">{count}</span>', index)
        self.assertIn("</span>20 films / 8 print materials</p>", index)

    def test_stocks_page_shows_every_stock_by_material(self):
        scene = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))["landing_stocks"]["scene"]
        stocks = BUILD_SITE["load_stocks"]()
        index = (self.output / "stocks/index.html").read_text(encoding="utf-8")
        groups = re.findall(
            r'<section aria-labelledby="([a-z]+)-title" data-stock-group>\n(.*?)</section>', index, re.DOTALL
        )
        self.assertEqual([key for key, _ in groups], ["negative", "reversal", "print"])
        lines = {}
        for material, group in groups:
            listed = [stock for stock in stocks if stock.material == material]
            pictures = STOCK_PICTURE.findall(group)
            self.assertEqual([(key, name) for key, *_, name, _ in pictures], [(s.key, s.name) for s in listed])
            # The filters read these, and the count follows them.
            self.assertEqual(
                re.findall(r'<li data-material="([a-z]+)" data-use="([a-z]+)">', group),
                [(material, stock.use) for stock in listed],
            )
            self.assertIn(f"data-group-count>{len(listed)} stocks</p>", group)
            for key, source, width, height, _, line in pictures:
                # The picture is the one on the sheet it opens.
                sheet = (self.output / f"stocks/{key}.html").read_text(encoding="utf-8")
                self.assertTrue(source.endswith(f"/{scene}"), source)
                self.assertIn(source, [figure[0] for figure in SCENE_FIGURE.findall(sheet)])
                self.assertEqual((int(width), int(height)), jpeg_size(SITE / source.removeprefix("../")))
                lines[key] = line
        self.assertEqual(lines["kodak_portra_400"], "Stills, printed onto Portra Endura · default")
        self.assertEqual(lines["kodak_vision3_500t"], "Motion picture, printed onto Vision 2383")
        self.assertEqual(lines["fujifilm_velvia_100"], "Stills, scanned without a print")
        self.assertEqual(lines["kodak_2383"], "Motion picture, printed from Portra 400")

    def manual_pages(self):
        return {
            path.relative_to(self.output).as_posix(): path.read_text(encoding="utf-8")
            for path in sorted((self.output / "manual").glob("*.html"))
        }

    def test_every_manual_page_has_one_h1_and_a_chapter_index(self):
        chapters = BUILD_SITE["load_chapters"]()
        pages = self.manual_pages()
        self.assertEqual(
            sorted(pages), sorted(["manual/index.html", *(f"manual/{chapter.name}.html" for chapter in chapters)])
        )
        for path, text in pages.items():
            self.assertEqual(len(re.findall(r"<h1[ >]", text)), 1, path)
            index = '<nav class="manual-index"' if path == "manual/index.html" else '<nav class="chapter-index"'
            self.assertEqual(text.count(index), 1, path)
        for chapter in chapters:
            text = pages[f"manual/{chapter.name}.html"]
            sections = re.findall(r'<h2 id="([a-z0-9-]+)">', text)
            listed = re.findall(r'<li><a href="#([a-z0-9-]+)"><b>\d{2}</b> ', text)
            self.assertTrue(sections, chapter.name)
            self.assertEqual(listed, sections, chapter.name)

    def test_ids_are_unique_on_every_page(self):
        for path in sorted(self.output.rglob("*.html")):
            ids = collections.Counter(re.findall(r'\sid="([^"]+)"', path.read_text(encoding="utf-8")))
            self.assertEqual([name for name, count in ids.items() if count > 1], [], path.relative_to(self.output))

    def test_template_ids_come_from_the_page_and_base_templates(self):
        self.assertEqual(BUILD_SITE["template_ids"]("chapter.html"), {"main", "page-title", "chapter-index-title"})

    def test_every_exhibit_has_a_caption(self):
        exhibits = 0
        for path, text in self.manual_pages().items():
            for number, body in re.findall(
                r'<figure class="exhibit" id="exhibit-(\d{2}-\d+)" data-exhibit>(.*?)</figure>', text, re.DOTALL
            ):
                exhibits += 1
                caption = re.search(rf"<figcaption><b>Exhibit {number}</b> · (.+?)</figcaption>", body)
                self.assertIsNotNone(caption, f"{path}: exhibit {number}")
                self.assertTrue(caption.group(1).strip(), f"{path}: exhibit {number}")
        self.assertGreater(exhibits, 0)

    def test_controls_are_real_and_named(self):
        checked = 0
        for path in sorted(self.output.rglob("*.html")):
            page = PageControls()
            page.feed(path.read_text(encoding="utf-8"))
            page.close()
            name = path.relative_to(self.output).as_posix()
            self.assertEqual(page.fake_controls, [], name)
            self.assertEqual(page.handlers, [], name)
            for tag, label in page.controls:
                self.assertTrue(label, f"{name}: a {tag} without a name")
                checked += 1
        self.assertGreater(checked, 0)

    def test_scripted_controls_start_hidden(self):
        home = (self.output / "index.html").read_text(encoding="utf-8")
        self.assertRegex(
            home,
            r'<input class="comparison-range" type="range" [^>]*aria-valuetext="50% before, 50% after" data-comparison-range hidden>',
        )
        self.assertIn('<div class="comparison-grip" aria-hidden="true" data-comparison-grip hidden>', home)
        process = (self.output / "manual/process.html").read_text(encoding="utf-8")
        self.assertIn("data-exhibit-switch hidden>", process)
        panels = re.findall(r'<div class="exhibit-panel" id="[a-z0-9-]+" data-variant="[a-z0-9-]+"( hidden)?>', process)
        manifest = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(panels, [""] * sum(len(exhibit["variants"]) for exhibit in manifest["exhibits"]))

    def test_downloads_name_github_release_assets(self):
        releases = BUILD_SITE["load_releases"]()
        latest = BUILD_SITE["latest_release"](releases)
        base = BUILD_SITE["RELEASES_URL"]
        notes = (self.output / "releases/index.html").read_text(encoding="utf-8")
        for release in releases:
            self.assertIn(f'<article class="release" id="v{release.version}"', notes)
            self.assertIn(f'<a href="{base}/tag/{release.tag}">All files on GitHub</a>', notes)
            for asset in (release.windows, release.linux):
                if asset is not None:
                    self.assertIn(f'href="{base}/download/{release.tag}/{asset}"', notes)
        home = (self.output / "index.html").read_text(encoding="utf-8")
        # Only the latest release has the buttons, on the landing page and in its own notes.
        latest_notes = notes[notes.index(f'id="v{latest.version}"') :].partition("</article>")[0]
        for page in (home, notes, latest_notes):
            self.assertEqual(
                re.findall(r'<a class="download-button(?: download-button-filled)?" href="([^"]+)">', page),
                [f"{base}/download/{latest.tag}/{asset}" for asset in (latest.windows, latest.linux)],
            )
        # What it costs and needs stand with the downloads, and so does the way to a first grade.
        module = home[home.index('id="download"') : home.index('aria-labelledby="foundation-title"')]
        self.assertIn(f'<p class="module-meta">Free · v{latest.version}</p>', module)
        # The card names the first Turing cards in place of the architecture.
        self.assertEqual(latest.requirements["gpu"], "Turing")
        self.assertEqual(
            re.findall(r"<dt>([^<]+)</dt><dd>([^<]+)</dd>", module),
            [
                ("Host", "DaVinci Resolve"),
                ("GPU", "NVIDIA GeForce GTX 16, RTX 20 or newer"),
                ("Driver", f"With support for CUDA {latest.requirements['cuda']}"),
            ],
        )
        self.assertIn('<p class="module-note">Does not run on macOS, or on AMD or Intel GPUs.</p>', module)
        self.assertIn('href="manual/install.html">Install and first grade</a>', module)
        self.assertIn(f"glibc {latest.requirements['glibc']}+", module)
        install = (self.output / "manual/install.html").read_text(encoding="utf-8")
        self.assertIn(f"<code>tar -xzf {latest.linux}", install)
        notes_links = re.findall(r'<h3 class="release-card-title"><a href="releases/index.html#(v[^"]+)">', home)
        self.assertEqual(notes_links, [f"v{release.version}" for release in releases[:3]])

    def test_repository_links_name_existing_files(self):
        prefix = BUILD_SITE["REPOSITORY_FILES"]
        checked = 0
        for path in sorted(self.output.rglob("*.html")):
            for link in read_page(path).links:
                if not link.startswith(prefix):
                    continue
                target, _, fragment = unquote(link.removeprefix(prefix)).partition("#")
                self.assertTrue((ROOT / target).is_file(), f"{path.name}: {link}")
                if fragment:
                    self.assertIn(fragment, heading_anchors((ROOT / target).read_text(encoding="utf-8")), link)
                checked += 1
        self.assertGreater(checked, 5)

    def test_landing_page_shows_the_process(self):
        home = (self.output / "index.html").read_text(encoding="utf-8")
        stages = BUILD_SITE["PROCESS_STAGES"]
        self.assertEqual(
            re.findall(r'<h3 class="stage-title">([A-Za-z]+)</h3>', home), [stage.title for stage in stages]
        )
        # The process explains the headline, so it comes before the stocks.
        self.assertEqual(
            re.findall(r'<h2 class="section-title" id="([a-z]+)-title">', home), ["chain", "stocks", "notes"]
        )
        manifest = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))
        process = manifest["process"]
        photographs = PROCESS_PHOTOGRAPH.findall(home)
        self.assertEqual(
            [(source, label) for source, *_, label in photographs],
            [(f"renders/{process['negative']}", "Negative"), (f"renders/{process['finished']}", "Finished print")],
        )
        for source, width, height, _ in photographs:
            self.assertEqual((int(width), int(height)), jpeg_size(SITE / source))
            self.assertEqual((self.output / source).read_bytes(), (SITE / source).read_bytes())
        film, paper = (stored_profile(process[key])["info"]["name"] for key in ("film", "print"))
        self.assertIn(
            f'<p class="chain-credit">{film} printed onto {paper} in Film-Juicer {manifest["film_juicer_version"]}.</p>',
            home,
        )
        self.assertIn("</span><span>780 nm</span></div>", home)

    def test_landing_page_shows_one_scene_through_the_manifest_films(self):
        manifest = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))
        landing = manifest["landing_stocks"]
        home = (self.output / "index.html").read_text(encoding="utf-8")
        pictures = STOCK_PICTURE.findall(home)
        self.assertEqual([key for key, *_ in pictures], landing["films"])
        for key, source, width, height, name, _ in pictures:
            with self.subTest(film=key):
                self.assertEqual(name, stored_profile(key)["info"]["name"])
                self.assertEqual((int(width), int(height)), jpeg_size(SITE / source))
                # The picture is the one on the sheet it opens.
                sheet = (self.output / f"stocks/{key}.html").read_text(encoding="utf-8")
                self.assertTrue(source.endswith(f"/{landing['scene']}"), source)
                self.assertIn(f"../{source}", [source for source, *_ in SCENE_FIGURE.findall(sheet)])
        self.assertIn(f"One frame through six of the {len(list(PROFILES.glob('*.json')))} stocks", home)

    def test_sheets_show_the_manifest_renders(self):
        manifest = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))
        sets = {(entry["film"], entry["print"]): entry for entry in manifest["sets"]}
        names = {path.stem: stored_profile(path.stem)["info"]["name"] for path in PROFILES.glob("*.json")}
        for key in names:
            with self.subTest(stock=key):
                info = stored_profile(key)["info"]
                # A capture film on its target print, and a print medium under the default capture film.
                if info["stage"] == "printing":
                    pair = ("kodak_portra_400", key)
                else:
                    pair = (key, info.get("target_print"))
                entry = sets[pair]
                text = (self.output / f"stocks/{key}.html").read_text(encoding="utf-8")
                figures = SCENE_FIGURE.findall(text)
                self.assertEqual(len(figures), len(manifest["scenes"]))
                for number, (scene, figure) in enumerate(zip(manifest["scenes"], figures, strict=True), 1):
                    source, width, height, label = figure
                    path = f"{entry['directory']}/{scene['file']}"
                    self.assertEqual(source, f"../renders/{path}")
                    self.assertEqual((int(width), int(height)), jpeg_size(SITE / "renders" / path))
                    self.assertEqual(label, f"Scene {number:02d} · {scene['title']}")
                    self.assertEqual(
                        (self.output / "renders" / path).read_bytes(), (SITE / "renders" / path).read_bytes()
                    )
                stocks = names[pair[0]] + (f" printed onto {names[pair[1]]}" if pair[1] else "")
                version = manifest["film_juicer_version"]
                defaults = f"in Film-Juicer {version}, with all other settings at their defaults."
                if pair[1] is None:
                    stocks += ", scanned without a print"
                credit = re.search(r'<p class="scene-credit">(.*?)</p>', text).group(1)
                self.assertEqual(re.sub(r"<[^>]+>", "", credit), stocks)
                self.assertIn(f'<p class="scenes-note">Rendered {defaults}', text)

    def test_landing_comparison_shows_the_manifest_pair(self):
        manifest = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))
        comparison = manifest["comparison"]
        home = (self.output / "index.html").read_text(encoding="utf-8")
        sides = COMPARISON_SIDE.findall(home)
        self.assertEqual([side for side, *_ in sides], ["before", "after"])
        for side, source, width, height in sides:
            path = comparison[side]
            self.assertEqual(source, f"renders/{path}")
            self.assertEqual((int(width), int(height)), jpeg_size(SITE / "renders" / path))
            self.assertEqual((self.output / "renders" / path).read_bytes(), (SITE / "renders" / path).read_bytes())
        film, paper = (stored_profile(comparison[key])["info"]["name"] for key in ("film", "print"))
        caption = re.search(r'<figcaption id="comparison-caption">(.*?)</figcaption>', home, re.DOTALL).group(1)
        self.assertEqual(
            re.findall(r"<dt>([^<]+)</dt><dd>([^<]+)</dd>", caption),
            [
                ("Before", "The frame converted for display with Resolve’s Color Space Transform"),
                (
                    f"After / Film-Juicer {manifest['film_juicer_version']}",
                    f"{film}, {comparison['development']} and printed onto {paper}",
                ),
            ],
        )

    def test_manual_exhibit_shows_the_manifest_renders(self):
        manifest = json.loads((SITE / "renders/manifest.json").read_text(encoding="utf-8"))
        (exhibit,) = manifest["exhibits"]
        process = (self.output / "manual/process.html").read_text(encoding="utf-8")
        buttons = re.findall(
            r'data-variant-button="exhibit-02-1-[a-z0-9-]+" aria-pressed="(?:true|false)">([^<]+)<', process
        )
        self.assertEqual(buttons, [variant["title"] for variant in exhibit["variants"]])
        images = EXHIBIT_IMAGE.findall(process)
        expected = [(part, variant[part]) for variant in exhibit["variants"] for part in ("frame", "crop")]
        self.assertEqual(
            [(part, source) for part, source, *_ in images], [(part, f"../renders/{path}") for part, path in expected]
        )
        for (_, path), (_, _, width, height) in zip(expected, images, strict=True):
            self.assertEqual((int(width), int(height)), jpeg_size(SITE / "renders" / path))
            self.assertEqual((self.output / "renders" / path).read_bytes(), (SITE / "renders" / path).read_bytes())
        film, paper = (stored_profile(exhibit[key])["info"]["name"] for key in ("film", "print"))
        credit = (
            f"{film} printed onto {paper} in Film-Juicer {manifest['film_juicer_version']}, "
            "with all other settings at their defaults.</figcaption>"
        )
        self.assertIn(credit, process)

    def test_navigation_marks_the_current_section(self):
        expected = {
            "index.html": [],
            "manual/index.html": [("Manual", "page")],
            "manual/process.html": [("Manual", "true")],
            "stocks/index.html": [("Stocks", "page")],
            "stocks/kodak_portra_400.html": [("Stocks", "true")],
            "releases/index.html": [("Releases", "page")],
        }
        for path, marks in expected.items():
            text = (self.output / path).read_text(encoding="utf-8")
            for part in ("header", "footer"):
                with self.subTest(page=path, part=part):
                    links = re.search(rf"<{part} .*?</{part}>", text, re.DOTALL).group()
                    current = re.findall(
                        r'<a class="site-nav-link" href="[^"]+" aria-current="([a-z]+)">([A-Za-z]+)</a>', links
                    )
                    self.assertEqual([(label, mark) for mark, label in current], marks)

    def test_every_page_ends_with_a_way_on(self):
        for path in sorted(self.output.rglob("*.html")):
            root = "../" * (len(path.relative_to(self.output).parts) - 1)
            footer = re.search(r"<footer .*?</footer>", path.read_text(encoding="utf-8"), re.DOTALL).group()
            self.assertEqual(
                re.findall(r'<a class="site-nav-link" href="([^"]+)"[^>]*>([^<]+)</a>', footer),
                [
                    (f"{root}manual/index.html", "Manual"),
                    (f"{root}stocks/index.html", "Stocks"),
                    (f"{root}releases/index.html", "Releases"),
                    (BUILD_SITE["REPOSITORY_URL"], "Source code"),
                    (f"{root}index.html#download", "Download"),
                ],
                path.name,
            )
            self.assertEqual(
                re.findall(r"<p>(.*?)</p>", footer),
                [
                    "Software GPL-3.0-only · Profiles CC BY-SA 4.0 · "
                    f'<a href="{root}manual/status.html#name-and-artwork">Name and artwork</a>'
                ],
                path.name,
            )

    def test_every_title_names_film_juicer(self):
        titles = {
            path.relative_to(self.output).as_posix(): re.search(
                r"<title>([^<]+)</title>", path.read_text(encoding="utf-8")
            ).group(1)
            for path in self.output.rglob("*.html")
        }
        self.assertEqual(len(set(titles.values())), len(titles))
        self.assertEqual(titles.pop("index.html"), "Film-Juicer · Film emulation for DaVinci Resolve")
        for path, title in titles.items():
            self.assertTrue(title.endswith(" · Film-Juicer"), f"{path}: {title}")

    def test_generated_svg_uses_no_rx_or_ry(self):
        for path in [*self.output.rglob("*.html"), *self.output.rglob("*.svg")]:
            self.assertEqual(read_page(path).radius_attributes, [], path)

    def test_rebuild_replaces_only_its_own_output(self):
        with tempfile.TemporaryDirectory() as directory:
            foreign = Path(directory) / "notes"
            foreign.mkdir()
            (foreign / "keep.txt").write_text("not a site build\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "not written by build-site.py"):
                BUILD_SITE["build"](foreign)
            self.assertTrue((foreign / "keep.txt").is_file())
            site = BUILD_SITE["build"](Path(directory) / "site")
            (site / "stale.html").write_text("old\n", encoding="utf-8")
            BUILD_SITE["build"](site)
            self.assertFalse((site / "stale.html").exists())

    def test_a_failed_build_leaves_the_earlier_build(self):
        with tempfile.TemporaryDirectory() as directory:
            site = BUILD_SITE["build"](Path(directory) / "site")
            before = self.files(site)
            failing = unittest.mock.Mock(side_effect=ValueError("no value for template placeholders"))
            with unittest.mock.patch.dict(BUILD_SITE["build"].__globals__, {"render_page": failing}):
                with self.assertRaisesRegex(ValueError, "no value for template placeholders"):
                    BUILD_SITE["build"](site)
            self.assertTrue(failing.called)
            self.assertEqual(self.files(site), before)

    def test_output_inside_the_source_is_refused(self):
        inside = SITE / "assets" / "preview"
        try:
            with self.assertRaisesRegex(RuntimeError, "cannot be built into its own source"):
                BUILD_SITE["prepare_output"](inside)
            self.assertFalse(inside.exists())
        finally:
            if inside.exists():
                shutil.rmtree(inside)


class ReadmeAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stocks = BUILD_SITE["load_stocks"]()
        cls.faces = BUILD_SITE["jost_faces"]()
        cls.renders = BUILD_SITE["load_renders"](cls.stocks)
        cls.assets = BUILD_SITE["readme_assets"](cls.stocks, cls.faces, cls.renders)

    def test_committed_assets_match_a_fresh_render(self):
        self.assertEqual(BUILD_SITE["check_readme"](), [])
        command = [sys.executable, str(ROOT / "scripts/build-site.py"), "--check"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_check_reports_each_kind_of_drift(self):
        digest = hashlib.sha256((PROFILES / "kodak_portra_800.json").read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            readme, assets = Path(directory) / "README.md", Path(directory) / "readme"
            shutil.copyfile(README, readme)
            shutil.copytree(README_ASSETS, assets)

            def change(path, old, new):
                text = path.read_text(encoding="utf-8")
                self.assertIn(old, text, path.name)
                path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")

            change(assets / "banner-light.svg", "#c44b2b", "#c44b2c")
            change(
                assets / "kodak_portra_800-dark.svg",
                f'data-profile-digest="{digest}"',
                f'data-profile-digest="{"0" * 64}"',
            )
            (assets / "process-dark.svg").unlink()
            (assets / "photographic_pipeline.svg").write_text("<svg/>\n", encoding="utf-8")
            png = bytearray((assets / "social-preview.png").read_bytes())
            png[16:20] = (640).to_bytes(4)
            (assets / "social-preview.png").write_bytes(bytes(png))
            change(readme, "| Print&nbsp;·&nbsp;8 |", "| Print&nbsp;·&nbsp;9 |")
            change(readme, "glibc 2.38 or newer", "glibc 2.39 or newer")
            problems = BUILD_SITE["check_readme"](readme, assets)
        self.assertEqual(
            problems,
            [
                f"{assets / 'banner-light.svg'}: differs from a fresh render",
                f"{assets / 'process-dark.svg'}: missing",
                f"{assets / 'kodak_portra_800-dark.svg'}: embeds SHA-256 {'0' * 64}, "
                f"but Resources/profiles/kodak_portra_800.json is {digest}",
                f"{assets / 'social-preview.png'}: 640 × 640 instead of 1280 × 640",
                f"{assets / 'photographic_pipeline.svg'}: not a generated README asset",
                f"{readme}: the stock-table section differs from its source",
                f"{readme}: the install section differs from its source",
            ],
        )

    def test_a_marked_section_needs_a_source_and_both_markers(self):
        sections = {"install": "text"}
        start, end = BUILD_SITE["readme_markers"]("install")
        with self.assertRaisesRegex(ValueError, "no source for the generated sections badges"):
            BUILD_SITE["replace_readme_sections"](
                f"{start}\nold\n{end}\n{BUILD_SITE['readme_markers']('badges')[0]}\n", sections
            )
        with self.assertRaisesRegex(ValueError, "expected one install section"):
            BUILD_SITE["replace_readme_sections"](f"{end}\nold\n{start}\n", sections)
        self.assertEqual(
            BUILD_SITE["replace_readme_sections"](f"before\n{start}\nold\n{end}\nafter\n", sections),
            f"before\n{start}\ntext\n{end}\nafter\n",
        )

    def test_readme_names_the_latest_release(self):
        latest = BUILD_SITE["latest_release"](BUILD_SITE["load_releases"]())
        needs = latest.requirements
        text = README.read_text(encoding="utf-8")
        for asset in (latest.windows, latest.linux):
            self.assertIn(f"]({BUILD_SITE['RELEASES_URL']}/download/{latest.tag}/{asset})", text)
        self.assertIn(f"tar -xzf {latest.linux}", text)
        self.assertIn(f"glibc {needs['glibc']} or newer", text)
        install = text.split("## Install\n", 1)[1].split("## Getting started\n", 1)[0]
        self.assertIn(f"[Film-Juicer {latest.version}]({BUILD_SITE['RELEASES_URL']}/tag/{latest.tag})", install)
        self.assertIn(f"NVIDIA {needs['gpu']} GPU or newer", install)
        self.assertIn(f"driver supporting CUDA {needs['cuda']}", install)
        windows, linux = install.split("### Windows 10/11 x64\n", 1)[1].split("### Linux x86-64\n")
        self.assertIn(latest.windows, windows)
        self.assertIn(latest.linux, linux)

    def test_readme_compares_the_landing_page_frames(self):
        text = README.read_text(encoding="utf-8")
        start, end = BUILD_SITE["readme_markers"]("comparison")
        example = text.split(start)[1].split(end)[0]
        pair = self.renders.comparison
        self.assertEqual(
            re.findall(r'<img width="49%" src="site/renders/([^"]+)" alt="([^,]+),', example),
            [(pair.before.path, "Before"), (pair.after.path, "After")],
        )
        self.assertIn(f"Film-Juicer {self.renders.version}", example)
        self.assertIn(BUILD_SITE["comparison_recipe"](pair), example)

    def test_profile_figures_plot_the_stored_samples(self):
        charts = {chart.slug: chart for chart in BUILD_SITE["CHARTS"]}
        plotted = 0
        for key in BUILD_SITE["README_PROFILES"]:
            profile = stored_profile(key)
            digest = hashlib.sha256((PROFILES / f"{key}.json").read_bytes()).hexdigest()
            for theme in ("light", "dark"):
                name = f"{key}-{theme}.svg"
                text = self.assets[name]
                self.assertIn(f'data-profile="{key}"', text)
                self.assertIn(f'data-profile-digest="{digest}"', text)
                version = profile["metadata"]["version"]
                self.assertIn(f'data-text="Data: spektrafilm profile {version} by Andrea Volpato, CC BY-SA 4.0."', text)
                self.assertEqual(text.count(digest), 1, name)  # the data attribute only
                axes = {
                    slug: BUILD_SITE["Plot"](float(left), float(right), float(top), float(bottom))
                    for slug, left, bottom, right, top in README_AXES.findall(text)
                }
                lines = collections.defaultdict(dict)
                for slug, series, d in README_SERIES.findall(text):
                    lines[slug][series] = d
                self.assertEqual(axes.keys(), charts.keys(), name)
                self.assertEqual(lines.keys(), charts.keys(), name)
                for slug, chart in charts.items():
                    xs, series = stored_series(profile["data"], slug)
                    self.assertEqual(lines[slug].keys(), series.keys(), f"{name} {slug}")
                    for one, values in series.items():
                        d = lines[slug][one]
                        self.assertTrue(STRAIGHT_PATH.fullmatch(d), f"{name} {slug} {one}: {d[:80]}")
                        expected, drawn = stored_runs(chart, xs, values, axes[slug]), path_runs(d)
                        self.assertEqual([len(run) for run in drawn], [len(run) for run in expected], f"{name} {slug}")
                        for drawn_run, expected_run in zip(drawn, expected, strict=True):
                            for (x, y), (exact_x, exact_y) in zip(drawn_run, expected_run, strict=True):
                                self.assertLessEqual(
                                    max(abs(x - exact_x), abs(y - exact_y)),
                                    README_PIXEL_TOLERANCE,
                                    f"{name} {slug} {one}",
                                )
                                plotted += 1
        self.assertGreater(plotted, 2 * 2 * 81 * 6)

    def test_no_line_crosses_a_peak_letter(self):
        for key in BUILD_SITE["README_PROFILES"]:
            text = self.assets[f"{key}-light.svg"]
            lines = [(f"{slug} {one}", run) for slug, one, d in README_SERIES.findall(text) for run in path_runs(d)]
            letters = 0
            for name, _, matrix, _ in OUTLINED_LINE.findall(text):
                if name not in {"C", "M", "Y"}:
                    continue
                left, baseline = (float(number) for number in matrix.split()[4:])
                self.assertEqual(lines_near_letter(lines, left + 6, baseline), set(), f"{key} {name}")
                letters += 1
            self.assertEqual(letters, 9, key)

    def test_text_is_outlined_complete_and_large_enough(self):
        units = self.faces[400].units
        for name, text in self.assets.items():
            minimum = 28 if name.startswith(("banner-", "social-preview")) else 14
            self.assertNotRegex(text, r"<text\b|font-family|@font-face", name)
            # The only pictures are the photographs that test_photographs_fill_their_frames checks.
            self.assertEqual(text.count("<image"), int(name.startswith(("banner-", "social-preview"))), name)
            lines = OUTLINED_LINE.findall(text)
            self.assertTrue(lines, name)
            used = set()
            for words, size, matrix, uses in lines:
                self.assertGreaterEqual(float(size), minimum, f"{name}: {words}")
                self.assertAlmostEqual(float(matrix.split()[0]) * units, float(size), places=3, msg=f"{name}: {words}")
                glyphs = GLYPH_USE.findall(uses)
                self.assertEqual(len(glyphs), len(html.unescape(words).replace(" ", "")), f"{name}: {words}")
                used |= set(glyphs)
            self.assertEqual(set(GLYPH_DEFINITION.findall(text)), used, name)

    def test_no_figure_text_starts_left_of_the_drawing(self):
        for name, text in self.assets.items():
            if name.startswith("banner-"):
                continue  # its title starts a side bearing outside, so that the F's stem meets the edge
            for words, _, matrix, _ in OUTLINED_LINE.findall(text):
                self.assertGreaterEqual(float(matrix.split()[4]), 0, f"{name}: {words}")

    def test_photographs_fill_their_frames(self):
        banner, preview = self.renders.banner, self.renders.social_preview
        frames = {
            "banner-light.svg": (banner, (700, 0, 468, 351)),
            "banner-dark.svg": (banner, (700, 0, 468, 351)),
            "banner-compact-light.svg": (banner, (324, 0, 276, 300)),
            "banner-compact-dark.svg": (banner, (324, 0, 276, 300)),
            "social-preview.svg": (preview, (712, 56, 512, 528)),
        }
        for name, (image, (x, y, width, height)) in frames.items():
            text = self.assets[name]
            frame = BUILD_SITE["corner_rect"](x, y, width, height, 12)
            self.assertIn(f'<clipPath id="photo-frame"><path d="{frame}"/></clipPath>', text)
            embedded = re.findall(
                rf'<image href="data:image/jpeg;base64,([A-Za-z0-9+/]+=*)" x="{x}" y="{y}" width="{width}" '
                rf'height="{height}" preserveAspectRatio="xMidYMid slice" clip-path="url\(#photo-frame\)"/>',
                text,
            )
            photo = (SITE / "renders" / image.path).read_bytes()
            self.assertEqual([base64.b64decode(one) for one in embedded], [photo], name)

    def test_assets_use_continuous_corners(self):
        for name, text in self.assets.items():
            self.assertNotRegex(text, r"\brx=|\bry=", name)
        d = BUILD_SITE["corner_rect"](0, 0, 200, 100, 12)
        # The top edge, then the top-right corner's three curves, from atq-graphics.com's r12 offsets.
        published = [
            *(18.34398, 0, 200 - 18.34398),
            *(200 - 13.06191552, 0, 200 - 10.42088328, 0, 200 - 7.57792548, 0.89893668),
            *(200 - 4.47388596, 2.02871472, 200 - 2.02871472, 4.47388596, 200 - 0.89893668, 7.57792548),
            *(200, 10.42088328, 200, 13.06191552, 200, 18.34398),
        ]
        drawn = [float(number) for number in NUMBER.findall(d)][: len(published)]
        for ours, theirs in zip(drawn, published, strict=True):
            self.assertAlmostEqual(ours, theirs, delta=0.006)
        # A box too small for r12 shrinks the radius to min(w, h) / (2 × 1.52866483): its top edge vanishes.
        self.assertTrue(BUILD_SITE["corner_rect"](0, 0, 20, 30, 12).startswith("M10 0H10C"))

    def test_readme_shows_every_figure_in_light_and_dark(self):
        text = README.read_text(encoding="utf-8")
        pictures = PICTURE.findall(text)
        shown = set()
        for compact_dark, compact_light, dark, light, alt in pictures:
            self.assertRegex(light, r"^Resources/readme/[a-z0-9_]+-light\.svg$")
            self.assertEqual(dark, light.removesuffix("-light.svg") + "-dark.svg")
            shown |= {Path(dark).name, Path(light).name}
            if Path(light).name in ("banner-light.svg", "process-light.svg"):
                self.assertEqual(compact_dark, dark.replace("-dark.svg", "-compact-dark.svg"))
                self.assertEqual(compact_light, light.replace("-light.svg", "-compact-light.svg"))
                shown |= {Path(compact_dark).name, Path(compact_light).name}
            else:
                self.assertEqual((compact_dark, compact_light), ("", ""))
            if Path(light).name == "process-light.svg":
                self.assertEqual(alt, BUILD_SITE["process_description"]())
        self.assertEqual(shown, set(self.assets) - {"social-preview.svg"})
        # Each stock's charts link to their light artwork at full size. The dark artwork has no
        # ground, so its light text cannot be read when it opens by itself.
        full_size = re.findall(r"\]\((Resources/readme/[^)]+)\?raw=true\)", text)
        charts = [f"Resources/readme/{key}-light.svg" for key in BUILD_SITE["README_PROFILES"]]
        self.assertEqual(full_size, charts)
        self.assertEqual(text.count("Resources/readme/"), len(shown) + len(charts))

    def test_readme_opens_with_what_it_is_and_what_it_needs(self):
        text = README.read_text(encoding="utf-8")
        opening = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text.split("> [!NOTE]")[0])).split())
        for words in (
            "Free, open-source",
            "film-emulation plug-in for DaVinci Resolve",
            "Windows and Linux",
            "NVIDIA GPU required",
        ):
            self.assertIn(words, opening)
        self.assertNotIn("img.shields.io", text)

    def test_the_process_figure_shows_each_stage(self):
        for theme in ("light", "dark", "compact-light", "compact-dark"):
            text = self.assets[f"process-{theme}.svg"]
            for number, stage in enumerate(BUILD_SITE["PROCESS_STAGES"], 1):
                self.assertIn(f'data-text="{number:02d}"', text, theme)
                self.assertIn(f'data-text="{stage.title.upper()}"', text, theme)

    def test_readme_links_resolve(self):
        text = README.read_text(encoding="utf-8")
        anchors = heading_anchors(text)
        checked = 0
        for markdown, attribute in MARKDOWN_TARGET.findall(text):
            target = markdown or attribute
            if is_external(target):
                continue
            path, _, fragment = target.removesuffix("?raw=true").partition("#")
            if path:
                self.assertTrue((ROOT / unquote(path)).exists(), target)
            if fragment:
                linked = (ROOT / path).read_text(encoding="utf-8") if path else text
                self.assertIn(fragment, heading_anchors(linked) if path else anchors, target)
            checked += 1
        self.assertGreater(checked, 10)

    def test_stock_table_lists_every_profile_once(self):
        text = README.read_text(encoding="utf-8")
        start, end = BUILD_SITE["readme_markers"]("stock-table")
        table = text[text.index(start) : text.index(end)]
        rows = re.findall(r"^\| ([A-Za-z]+)&nbsp;·&nbsp;(\d+) \| (.+) \|$", table, re.MULTILINE)
        materials = BUILD_SITE["MATERIALS"]
        self.assertEqual([label for label, _, _ in rows], [material.label for material in materials.values()])
        listed = {}
        for label, count, cell in rows:
            names = []
            for group in cell.split(" · "):
                maker, _, models = group.partition(" ")
                names += [f"{maker} {model}" for model in models.split(", ")]
            self.assertEqual(len(names), int(count), label)
            listed[label] = sorted(names)
        expected = collections.defaultdict(list)
        for stock in self.stocks:
            expected[materials[stock.material].label].append(stored_profile(stock.key)["info"]["name"])
        self.assertEqual(listed, {label: sorted(names) for label, names in expected.items()})

    def test_text_is_kerned_and_tracked(self):
        face = self.faces[400]
        self.assertLess(face.width("AV", 100), face.width("A", 100) + face.width("V", 100))
        self.assertAlmostEqual(face.width("AV", 100, 0.1), face.width("AV", 100) + 2 * 0.1 * 100)

    def test_a_missing_glyph_or_unhandled_kerning_stops_the_render(self):
        with self.assertRaisesRegex(ValueError, r"^Jost-Variable\.ttf has no glyph for '一' in 'Film 一'$"):
            self.faces[400].width("Film 一", 14)
        lookup = SimpleNamespace(LookupType=2, SubTable=[SimpleNamespace(Format=1)])
        feature = SimpleNamespace(FeatureTag="kern", Feature=SimpleNamespace(LookupListIndex=[0]))
        table = SimpleNamespace(
            FeatureList=SimpleNamespace(FeatureRecord=[feature]), LookupList=SimpleNamespace(Lookup=[lookup])
        )
        with self.assertRaisesRegex(ValueError, r"^Jost-Variable\.ttf kern lookup 0: type 2 format 1 is not handled$"):
            BUILD_SITE["kerning_lookups"]({"GPOS": SimpleNamespace(table=table)})
        lookup.SubTable = [SimpleNamespace(Format=2, ValueFormat1=0x0005, ValueFormat2=0)]
        with self.assertRaisesRegex(
            ValueError, r"^Jost-Variable\.ttf kern lookup 0: value formats 5 and 0 adjust more"
        ):
            BUILD_SITE["kerning_lookups"]({"GPOS": SimpleNamespace(table=table)})

    def test_readme_figures_name_existing_profiles(self):
        with unittest.mock.patch.dict(
            BUILD_SITE["readme_assets"].__globals__, {"README_PROFILES": ("kodak_gold_100",)}
        ):
            with self.assertRaisesRegex(ValueError, "^README_PROFILES names kodak_gold_100, which Resources/profiles"):
                BUILD_SITE["readme_assets"](self.stocks, self.faces, self.renders)

    def test_missing_fonttools_names_the_requirements(self):
        with unittest.mock.patch.dict(sys.modules, {"fontTools.ttLib": None}):
            with self.assertRaisesRegex(ModuleNotFoundError, "pip install -r scripts/site-requirements.txt"):
                BUILD_SITE["jost_faces"]()

    def test_only_the_pinned_fonttools_draws_the_assets(self):
        requirements = (ROOT / "scripts/site-requirements.txt").read_text(encoding="utf-8")
        pin = re.search(r"^fonttools==(\S+)$", requirements, re.MULTILINE).group(1)
        with unittest.mock.patch.object(sys.modules["fontTools"], "version", "4.0.0"):
            with self.assertRaisesRegex(
                RuntimeError,
                rf"^the README assets are drawn with fonttools {re.escape(pin)}, pinned in site-requirements\.txt, "
                r"but this environment has 4\.0\.0: python -m pip install -r scripts/site-requirements\.txt$",
            ):
                BUILD_SITE["jost_faces"]()

    def test_only_light_assets_have_a_ground(self):
        for name, text in self.assets.items():
            width, height = re.search(r'viewBox="0 0 (\d+) (\d+)"', text).groups()
            grounds = re.findall(rf'<path fill="([^"]+)" d="M0 0h{width}v{height}h-{width}Z"/>', text)
            if name == "social-preview.svg":
                self.assertEqual(grounds, [BUILD_SITE["PAPER"].ground], name)
            else:
                self.assertEqual(grounds, ["#ffffff"] if name.endswith("-light.svg") else [], name)

    def test_readme_colours_stand_out_on_every_github_page(self):
        pages = {"light": ("#ffffff",), "dark": ("#0d1117", "#212830", "#010409")}
        self.assertEqual([theme.name for theme in BUILD_SITE["THEMES"]], list(pages))
        for theme in BUILD_SITE["THEMES"]:
            for page in pages[theme.name]:
                for colour in (theme.ink, theme.muted, theme.label):
                    self.assertGreaterEqual(contrast(colour, page), 4.5, f"{theme.name} {colour} on {page}")
                for colour in (theme.rust, *theme.dyes):
                    self.assertGreaterEqual(contrast(colour, page), 3, f"{theme.name} {colour} on {page}")

    def test_social_preview_and_light_theme_use_the_site_palette(self):
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        root = re.search(r":root\s*\{(.*?)\}", stylesheet, re.DOTALL).group(1)
        tokens = dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-f]{6});", root))
        paper, light = BUILD_SITE["PAPER"], BUILD_SITE["THEMES"][0]
        self.assertEqual(light.name, "light")
        self.assertEqual({paper.rust, light.rust}, {BUILD_SITE["RUST"]})
        drawn = {
            "paper": paper.ground,
            "ink": paper.ink,
            "muted": paper.muted,
            "line": paper.line,
            "rust": BUILD_SITE["RUST"],
            "dye-c": light.dyes[0],
            "dye-m": light.dyes[1],
            "dye-y": light.dyes[2],
        }
        self.assertEqual(drawn, {token: tokens.get(token) for token in drawn})


if __name__ == "__main__":
    unittest.main()
