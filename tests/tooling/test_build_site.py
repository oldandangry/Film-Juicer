"""Check the website generator: corner geometry, the site rules, the stock data, the built site and
the README assets."""

import ast
import collections
import hashlib
import html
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
FIGURE = re.compile(r'<figure class="chart" id="chart-([a-z]+)" data-chart="\1">(.*?)</figure>', re.DOTALL)
SVG_ATTRIBUTES = re.compile(r'<svg class="chart-plot"([^>]*)>')
ATTRIBUTE = re.compile(r'([a-z-]+)="([^"]*)"')
COMPARE_GROUP = re.compile(r'<g class="chart-compare" data-compare-paths>(.*?)</g>')
SERIES_PATH = re.compile(r'<path class="series series-([a-z]+)" data-series="\1" d="([^"]*)"/>')
TABLE_ROW = re.compile(r'<tr data-x="([^"]+)"><th scope="row">([^<]+)</th>(.*?)</tr>')
TABLE_CELL = re.compile(r'<td(?: data-y="([^"]+)")?>([^<]+)</td>')
# A path of straight segments only: moves, lines and the zero-length dot of a lone sample.
STRAIGHT_PATH = re.compile(r"(?:M-?[\d.]+ -?[\d.]+(?:L-?[\d.]+ -?[\d.]+)*(?:h0)?)+")
# The plug-in's Scan route choices, as (key, label) pairs.
SCAN_ROUTE_CHOICES = re.compile(
    r'Descriptor::parameter\(ParamId::ScanRoute, c"Scan route", &\[\s*StringChoices\(&\[(.*?)\]\)', re.DOTALL
)
PIXEL_TOLERANCE = 0.01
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
    r'<picture>\s*<source media="\(prefers-color-scheme: dark\)" srcset="([^"]+)">\s*'
    r'<img src="([^"]+)" alt="([^"]+)">\s*</picture>'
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


def sheet_charts(text):
    """Per chart slug: the svg attributes, the plotted and compare paths, and the table rows."""
    charts = {}
    for slug, body in FIGURE.findall(text):
        compare = COMPARE_GROUP.search(body)
        charts[slug] = {
            "attributes": dict(ATTRIBUTE.findall(SVG_ATTRIBUTES.search(body).group(1))),
            "compare": dict(SERIES_PATH.findall(compare.group(1))),
            "lines": dict(SERIES_PATH.findall(body[: compare.start()] + body[compare.end() :])),
            "rows": [(x, label, TABLE_CELL.findall(cells)) for x, label, cells in TABLE_ROW.findall(body)],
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


class ContinuousCornerTests(unittest.TestCase):
    def assert_matches_atq(self, generated, published):
        generated_words, generated_numbers = split_shape(generated)
        published_words, published_numbers = split_shape(published)
        self.assertEqual(generated_words, published_words)
        for ours, theirs in zip(generated_numbers, published_numbers, strict=True):
            self.assertAlmostEqual(ours, theirs, delta=1e-5)

    def test_r12_clip_matches_atq(self):
        self.assert_matches_atq(BUILD_SITE["css_shape"](12), ATQ_R12_CLIP)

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
        stylesheet = styles_and_markup(SITE / "assets/css/site.css")
        rounded = 0
        for body in re.findall(r"\{([^{}]*)\}", stylesheet):
            radii = set(re.findall(r"border(?:-[a-z]+)*-radius\s*:[^;]*var\(--continuous-corner-([a-z0-9]+)\)", body))
            if radii:
                rounded += 1
                clips = set(re.findall(r"clip-path\s*:\s*var\(--continuous-corner-([a-z0-9]+)-clip\)", body))
                self.assertEqual(clips, radii, body)
        self.assertGreater(rounded, 0)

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
        self.assertIn("<code>bank &quot;a&quot;&amp;&lt;b&gt;</code>", aside)
        self.assertIn("Resources/grain/bank%20%22a%22%26%3Cb%3E/NOTICE.md", aside)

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


class BuiltSiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.output = BUILD_SITE["build"](Path(cls.directory.name) / "site")

    def files(self, root):
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def test_every_page_is_built(self):
        pages = BUILD_SITE["site_pages"](BUILD_SITE["load_stocks"]())
        self.assertEqual(len(pages), 30)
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

    def test_every_chart_names_its_profile_file(self):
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
            self.assertEqual(
                text.count(f"SHA-256 {digest}. Data: spektrafilm by Andrea Volpato, CC BY-SA 4.0."), 3, key
            )
            self.assertIn(f"<code>{digest}</code>", text)
            self.assertIn("plotted unmodified", text)
            curves = json.loads((self.output / f"assets/data/curves/{key}.json").read_text(encoding="utf-8"))
            self.assertEqual(
                (curves["file"], curves["version"], curves["digest"]),
                (f"Resources/profiles/{key}.json", version, digest),
            )

    def test_compare_data_draws_the_same_lines(self):
        pages = self.stock_pages()
        for path in sorted((self.output / "assets/data/curves").glob("*.json")):
            curves = json.loads(path.read_text(encoding="utf-8"))
            sheet = sheet_charts(pages[path.stem])
            for slug, paths in curves["paths"].items():
                self.assertEqual(paths, {name: sheet[slug]["lines"][name] for name in "cmy"}, f"{path.name} {slug}")
                self.assertEqual(set(sheet[slug]["compare"].values()), {""})
        self.assertEqual(len(pages) - 1, len(list((self.output / "assets/data/curves").glob("*.json"))))

    def test_pages_work_without_javascript(self):
        for key, text in self.stock_pages().items():
            self.assertIn('<div class="facets" data-facets hidden>', text, key)
            if key == "index":
                continue
            self.assertIn('<div class="sheet-controls" data-sheet-controls hidden>', text, key)
            self.assertEqual(text.count('<p class="chart-readout" data-chart-readout hidden>'), 3, key)
            self.assertEqual(text.count('<p class="visually-hidden" data-chart-announce aria-live="polite">'), 3, key)
            self.assertEqual(text.count('<figcaption><h2 class="chart-title">'), 3, key)
            self.assertEqual(
                len(re.findall(r'<figure class="chart" id="chart-[a-z]+" data-chart="[a-z]+">', text)), 3, key
            )

    def test_register_and_sheet_links(self):
        stocks = BUILD_SITE["load_stocks"]()
        for key, text in self.stock_pages().items():
            records = re.findall(r'<a class="record" href="([a-z0-9_]+)\.html"( aria-current="page")?>', text)
            self.assertEqual([href for href, _ in records], [stock.key for stock in stocks], key)
            self.assertEqual([href for href, current in records if current], [] if key == "index" else [key])
        for stock in stocks:
            text = (self.output / f"stocks/{stock.key}.html").read_text(encoding="utf-8")
            notice = f"Resources/grain/{stock.grain_bank}/NOTICE.md"
            if stock.grain_bank is None:
                self.assertNotIn("Grain v2 / Calibration", text)
            else:
                self.assertIn(f'href="{BUILD_SITE["REPOSITORY_FILES"]}{notice}"', text)
                self.assertTrue((ROOT / notice).is_file())
            if stock.target_print is not None:
                self.assertIn(f'<a href="{stock.target_print}.html">', text)
        index = (self.output / "stocks/index.html").read_text(encoding="utf-8")
        for label, count in (("Negative", 16), ("Reversal", 4), ("Print", 8), ("Stills", 21), ("Motion picture", 7)):
            self.assertIn(f"<dt>{label}</dt><dd>{count}</dd>", index)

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
        cls.assets = BUILD_SITE["readme_assets"](cls.stocks, cls.faces)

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
                f"{readme}: the stock table does not match the profiles",
            ],
        )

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
                self.assertIn(
                    f'data-text="Plotted unmodified from Resources/profiles/{key}.json · profile {version}"', text
                )
                self.assertIn(f'data-text="SHA-256 {digest}"', text)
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

    def test_text_is_outlined_complete_and_large_enough(self):
        units = self.faces[400].units
        for name, text in self.assets.items():
            minimum = 28 if name.startswith(("banner-", "social-preview")) else 14
            self.assertNotRegex(text, r"<text\b|font-family|@font-face|<image\b", name)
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
        for dark, light, alt in pictures:
            self.assertRegex(light, r"^Resources/readme/[a-z0-9_]+-light\.svg$")
            self.assertEqual(dark, light.removesuffix("-light.svg") + "-dark.svg")
            shown |= {Path(dark).name, Path(light).name}
            if Path(light).name == "process-light.svg":
                self.assertEqual(alt, BUILD_SITE["process_description"]())
        self.assertEqual(shown, set(self.assets) - {"social-preview.svg"})
        self.assertEqual(text.count("Resources/readme/"), 2 * len(pictures))

    def test_direct_routes_skip_the_print_stage(self):
        stages = BUILD_SITE["PROCESS_STAGES"]
        print_stages = [number for number, stage in enumerate(stages, 1) if stage.print_only]
        self.assertEqual([stage.title for stage in stages if stage.print_only], ["Print"])
        for theme in ("light", "dark"):
            name = f"process-{theme}.svg"
            text = self.assets[name]
            tracks = collections.defaultdict(list)
            for centre, middle in re.findall(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="17"', text):
                tracks[float(middle)].append(float(centre))
            direct, printed = (tracks[middle] for middle in sorted(tracks))
            self.assertEqual(len(printed), len(stages), name)
            self.assertEqual(direct, [x for number, x in enumerate(printed, 1) if number not in print_stages], name)
            self.assertEqual(text.count('data-text="NO PRINT"'), len(print_stages), name)
            self.assertIn('data-text="03 · PRINT ROUTES"', text, name)

    def test_readme_links_resolve(self):
        text = README.read_text(encoding="utf-8")
        anchors = heading_anchors(text)
        checked = 0
        for markdown, attribute in MARKDOWN_TARGET.findall(text):
            target = markdown or attribute
            if is_external(target):
                continue
            path, _, fragment = target.partition("#")
            if path:
                self.assertTrue((ROOT / unquote(path)).exists(), target)
            if fragment:
                linked = (ROOT / path).read_text(encoding="utf-8") if path else text
                self.assertIn(fragment, heading_anchors(linked) if path else anchors, target)
            checked += 1
        self.assertGreater(checked, 10)

    def test_stock_table_lists_every_profile_once(self):
        text = README.read_text(encoding="utf-8")
        table = text[text.index(BUILD_SITE["STOCK_TABLE_START"]) : text.index(BUILD_SITE["STOCK_TABLE_END"])]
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
                BUILD_SITE["readme_assets"](self.stocks, self.faces)

    def test_missing_fonttools_names_the_requirements(self):
        with unittest.mock.patch.dict(sys.modules, {"fontTools.ttLib": None}):
            with self.assertRaisesRegex(ModuleNotFoundError, "pip install -r scripts/site-requirements.txt"):
                BUILD_SITE["jost_faces"]()

    def test_only_the_pinned_fonttools_draws_the_assets(self):
        pin = (ROOT / "scripts/site-requirements.txt").read_text(encoding="utf-8").strip().removeprefix("fonttools==")
        with unittest.mock.patch.object(sys.modules["fontTools"], "version", "4.0.0"):
            with self.assertRaisesRegex(
                RuntimeError,
                rf"^the README assets are drawn with fonttools {re.escape(pin)}, pinned in site-requirements\.txt, "
                r"but this environment has 4\.0\.0: python -m pip install -r scripts/site-requirements\.txt$",
            ):
                BUILD_SITE["jost_faces"]()

    def test_light_theme_uses_the_site_palette(self):
        stylesheet = (SITE / "assets/css/site.css").read_text(encoding="utf-8")
        root = re.search(r":root\s*\{(.*?)\}", stylesheet, re.DOTALL).group(1)
        tokens = dict(re.findall(r"--([a-z-]+):\s*(#[0-9a-f]{6});", root))
        light = BUILD_SITE["THEMES"][0]
        self.assertEqual(light.name, "light")
        drawn = {
            "paper": light.ground,
            "ink": light.ink,
            "muted": light.muted,
            "line": light.line,
            "rust": BUILD_SITE["RUST"],
            "rust-dark": light.label,
            "dye-c": light.dyes[0],
            "dye-m": light.dyes[1],
            "dye-y": light.dyes[2],
            "chart-surface": light.chart_surface,
            "chart-grid": light.chart_grid,
            "chart-axis": light.chart_axis,
        }
        self.assertEqual(drawn, {token: tokens.get(token) for token in drawn})


if __name__ == "__main__":
    unittest.main()
