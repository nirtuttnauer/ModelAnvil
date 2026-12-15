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
