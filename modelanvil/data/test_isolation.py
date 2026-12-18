"""Tests for document rendering and media decoding isolation (WP-04)."""
from django.test import SimpleTestCase, TestCase

from modelanvil.data.isolation import (
    isolate_decode_media,
    isolate_render_document,
    sanitize_svg_for_rendering,
)


class IsolationTests(TestCase):
    def test_isolate_render_document_sanitizes_scripts_and_events(self):
        dangerous_html = """
        <html>
            <head><script>alert('xss');</script></head>
            <body>
                <h1 onclick="malicious()">Title</h1>
                <p>Safe paragraph text.</p>
                <a href="javascript:doEvil()">Bad link</a>
                <iframe src="http://evil.com"></iframe>
            </body>
        </html>
        """
        res = isolate_render_document(dangerous_html)
        self.assertTrue(res.is_safe)
        self.assertNotIn("alert('xss')", res.clean_text)
        self.assertNotIn("onclick", res.clean_text)
        self.assertNotIn("javascript:", res.clean_text)
        self.assertIn("Safe paragraph text", res.clean_text)
        self.assertTrue(len(res.warnings) > 0)
        self.assertTrue(len(res.elements) > 0)

    def test_isolate_render_document_neutralizes_xxe_entities(self):
        xxe_svg = """<?xml version="1.0"?>
        <!DOCTYPE foo [
          <!ENTITY xxe SYSTEM "file:///etc/passwd">
        ]>
        <svg><text>&xxe;</text></svg>
        """
        res = isolate_render_document(xxe_svg, media_type="image/svg+xml")
        self.assertTrue(res.is_safe)
        self.assertIn("Detected potential XXE", "; ".join(res.warnings))

    def test_isolate_decode_media_png(self):
        # 1x1 valid PNG bytes
        png_1x1 = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4"
            b"\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4"
            b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        res = isolate_decode_media(png_1x1, "image/png")
        self.assertTrue(res.is_valid)
        self.assertEqual(res.width, 1)
        self.assertEqual(res.height, 1)

    def test_isolate_decode_media_rejects_huge_dimensions(self):
        # Header with 20000x20000 dimensions (bomb)
        fake_huge_png = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x4e\x20\x00\x00\x4e\x20\x08\x06\x00\x00\x00"
        )
        res = isolate_decode_media(fake_huge_png, "image/png", max_dimension=16384)
        self.assertFalse(res.is_valid)
        self.assertIn("dimensions 20000x20000 exceed limit", res.error)


class SvgSanitizationTests(SimpleTestCase):
    def assertNeutralized(self, markup):
        cleaned = sanitize_svg_for_rendering(markup)
        for marker in (
            "<script",
            "javascript:",
            "vbscript:",
            "data:text/html",
            "foreignobject",
            "onload=",
            "onerror=",
        ):
            self.assertNotIn(marker, cleaned.lower())
        return cleaned

    def test_script_closing_tag_variants_are_removed(self):
        for markup in (
            "<svg><script>alert(1)</script ></svg>",
            "<svg><script>alert(1)</script\n></svg>",
            "<svg><SCRIPT>alert(1)</SCRIPT></svg>",
            "<svg><script /></svg>",
        ):
            self.assertNeutralized(markup)

    def test_pseudo_protocols_are_neutralized_in_every_attribute_form(self):
        for markup in (
            "<svg><a href=javascript:alert(1)>x</a></svg>",
            '<svg><a href="javascript:alert(1)">x</a></svg>',
            '<svg><a href="&#106;avascript:alert(1)">x</a></svg>',
            '<svg><a href="java&#115;cript:alert(1)">x</a></svg>',
            "<svg><use href=javascript:alert(1) /></svg>",
        ):
            cleaned = self.assertNeutralized(markup)
            self.assertNotIn("alert", cleaned)

    def test_data_uris_and_foreign_content_are_rejected(self):
        cleaned = self.assertNeutralized(
            '<svg><image href="data:text/html;base64,'
            'PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg=="/></svg>'
        )
        self.assertNotIn("data:", cleaned)
        cleaned = self.assertNeutralized(
            '<svg><foreignObject><body xmlns="http://www.w3.org/1999/xhtml">'
            "<script>alert(1)</script></body></foreignObject></svg>"
        )
        self.assertNotIn("alert", cleaned)

    def test_safe_geometry_text_and_local_paint_references_are_preserved(self):
        markup = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" onload="alert(1)">'
            '<defs><linearGradient id="g"><stop offset="0" stop-color="red"/>'
            "</linearGradient></defs>"
            '<path d="M5 12h14" stroke="currentColor" onclick="alert(2)"/>'
            '<rect width="5" height="5" fill="url(#g)"/>'
            '<text x="1" y="2">Label</text>'
            "</svg>"
        )
        cleaned = sanitize_svg_for_rendering(markup)
        self.assertIn('viewBox="0 0 24 24"', cleaned)
        self.assertIn('<path d="M5 12h14"', cleaned)
        self.assertIn('stroke="currentColor"', cleaned)
        self.assertIn('fill="url(#g)"', cleaned)
        self.assertIn("Label", cleaned)
        self.assertNotIn("onload", cleaned.lower())
        self.assertNotIn("onclick", cleaned.lower())

    def test_external_paint_references_and_unparseable_markup_fail_closed(self):
        cleaned = sanitize_svg_for_rendering(
            '<svg><rect fill="url(https://evil.example/paint.svg#x)"/></svg>'
        )
        self.assertNotIn("evil.example", cleaned)
        self.assertNotIn("fill=", cleaned)
        unparseable = sanitize_svg_for_rendering(
            '<svg><path d="M0 0"><script>alert(1)</script>'
        )
        self.assertNotIn("<script", unparseable.lower())
        self.assertNotIn("alert", unparseable)


class SvgSanitizerPreservesSafeMarkupTests(SimpleTestCase):
    PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

    def test_tail_text_is_kept(self):
        cleaned = sanitize_svg_for_rendering(
            "<svg><text>Hello <tspan>big</tspan> world</text></svg>"
        )
        self.assertIn("<tspan>big</tspan> world</text>", cleaned)
        self.assertIn("<text>Hello ", cleaned)

    def test_tail_text_after_a_dropped_child_is_kept(self):
        cleaned = sanitize_svg_for_rendering(
            "<svg><text>Hello <script>alert(1)</script>world</text></svg>"
        )
        self.assertNotIn("alert", cleaned)
        self.assertIn("Hello world", cleaned)

    def test_class_attribute_is_kept(self):
        cleaned = sanitize_svg_for_rendering('<svg><path class="icon stroke" d="M0 0"/></svg>')
        self.assertIn('class="icon stroke"', cleaned)

    def test_safe_style_declarations_are_kept(self):
        cleaned = sanitize_svg_for_rendering(
            '<svg><rect style="fill: red; stroke-width: 2; filter: url(#blur)"/></svg>'
        )
        self.assertIn('style="fill: red; stroke-width: 2; filter: url(#blur)"', cleaned)

    def test_unsafe_style_declarations_are_removed(self):
        for unsafe in (
            "background: url(https://evil.example/x.png)",
            "background: url(//evil.example/x.png)",
            "background:url( evil.png )",
            "width: expression(alert(1))",
            "background: javascript:alert(1)",
            "@import 'https://evil.example/x.css'",
            "background: u\\72l(https://evil.example/x)",
            "background: image-set('https://evil.example/x.png' 1x)",
            "background: url(#ok",
        ):
            cleaned = sanitize_svg_for_rendering(
                f'<svg><rect style="fill: blue; {unsafe}"/></svg>'
            )
            self.assertIn('style="fill: blue"', cleaned, unsafe)
            self.assertNotIn("evil", cleaned)
            self.assertNotIn("alert", cleaned)
            self.assertNotIn("import", cleaned)
        cleaned = sanitize_svg_for_rendering(
            '<svg><rect style="width: expression(alert(1))"/></svg>'
        )
        self.assertNotIn("style=", cleaned)

    def test_pattern_marker_and_filter_survive(self):
        markup = (
            "<svg><defs>"
            '<pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse">'
            '<circle cx="2" cy="2" r="1"/></pattern>'
            '<marker id="m" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">'
            '<path d="M0 0L6 3L0 6z"/></marker>'
            '<filter id="f"><feGaussianBlur in="SourceGraphic" stdDeviation="2" result="b"/>'
            '<feOffset dx="1" dy="1"/><feMerge><feMergeNode in="b"/></feMerge></filter>'
            "</defs>"
            '<line x1="0" y1="0" x2="5" y2="5" marker-end="url(#m)" filter="url(#f)"/>'
            '<rect width="4" height="4" fill="url(#p)"/>'
            "</svg>"
        )
        cleaned = sanitize_svg_for_rendering(markup)
        for fragment in (
            '<pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse">',
            '<marker id="m" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto">',
            '<filter id="f">',
            '<feGaussianBlur in="SourceGraphic" stdDeviation="2" result="b" />',
            '<feOffset dx="1" dy="1" />',
            '<feMergeNode in="b" />',
            'marker-end="url(#m)"',
            'filter="url(#f)"',
            'fill="url(#p)"',
        ):
            self.assertIn(fragment, cleaned)

    def test_fe_image_is_still_dropped(self):
        cleaned = sanitize_svg_for_rendering(
            '<svg><filter id="f"><feImage href="https://evil.example/x.png"/></filter></svg>'
        )
        self.assertNotIn("feImage", cleaned)
        self.assertNotIn("evil", cleaned)

    def test_links_keep_local_fragments_and_drop_other_targets(self):
        cleaned = sanitize_svg_for_rendering(
            '<svg xmlns:xlink="http://www.w3.org/1999/xlink">'
            '<a href="#section"><text>Go</text></a>'
            '<a xlink:href="#other"><rect width="1" height="1"/></a>'
            '<a href="https://evil.example/"><text>Out</text></a>'
            '<a href="javascript:alert(1)"><text>Bad</text></a>'
            "</svg>"
        )
        self.assertIn('<a href="#section"><text>Go</text></a>', cleaned)
        self.assertIn('<a href="#other">', cleaned)
        self.assertNotIn("evil", cleaned)
        self.assertNotIn("javascript", cleaned)
        # The unsafe links keep their content but lose the target.
        self.assertIn("<a><text>Out</text></a>", cleaned)
        self.assertIn("<a><text>Bad</text></a>", cleaned)

    def test_images_keep_inline_rasters_only(self):
        cleaned = sanitize_svg_for_rendering(
            f'<svg><image width="1" height="1" href="{self.PNG}"/></svg>'
        )
        self.assertIn(f'href="{self.PNG}"', cleaned)
        cleaned = sanitize_svg_for_rendering(
            '<svg xmlns:xlink="http://www.w3.org/1999/xlink">'
            '<image xlink:href="data:image/jpeg;base64,/9j/4AAQ"/></svg>'
        )
        self.assertIn('href="data:image/jpeg;base64,/9j/4AAQ"', cleaned)
        for href in (
            "https://evil.example/x.png",
            "//evil.example/x.png",
            "javascript:alert(1)",
            "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
            "data:text/html;base64,PHNjcmlwdD4=",
            "data:image/png,notbase64",
            "x.png",
        ):
            cleaned = sanitize_svg_for_rendering(f'<svg><image href="{href}"/></svg>')
            self.assertNotIn("<image", cleaned, href)
            self.assertNotIn("evil", cleaned)
            self.assertNotIn("alert", cleaned)

    def test_use_still_refuses_inline_data(self):
        cleaned = sanitize_svg_for_rendering(f'<svg><use href="{self.PNG}"/></svg>')
        self.assertNotIn("data:", cleaned)
