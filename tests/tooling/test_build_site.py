"""Check the website generator: corner geometry, the site rules and the built site."""

import hashlib
import re
import runpy
import shutil
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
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


class BuiltSiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.output = BUILD_SITE["build"](Path(cls.directory.name) / "site")

    def files(self, root):
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}

    def test_every_page_is_built(self):
        for page in BUILD_SITE["PAGES"]:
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

    def test_output_inside_the_source_is_refused(self):
        inside = SITE / "assets" / "preview"
        try:
            with self.assertRaisesRegex(RuntimeError, "cannot be built into its own source"):
                BUILD_SITE["prepare_output"](inside)
            self.assertFalse(inside.exists())
        finally:
            if inside.exists():
                shutil.rmtree(inside)


if __name__ == "__main__":
    unittest.main()
