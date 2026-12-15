"""Sandboxed document rendering and media decoding isolation (WP-04 / TECH-006)."""
from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass, field
from typing import Any, Optional
from xml.etree import ElementTree


@dataclass
class IsolatedRenderResult:
    """Safe extracted content preserving raw asset and location spans."""

    clean_text: str
    elements: list[dict[str, Any]] = field(default_factory=list)
    spans: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    raw_asset_bytes: bytes = b""
    raw_sha256: str = ""
    is_safe: bool = True


@dataclass
class IsolatedMediaResult:
    """Decoded media metadata validated within safe bounds."""

    media_type: str
    byte_size: int
    width: Optional[int] = None
    height: Optional[int] = None
    duration_seconds: Optional[float] = None
    channels: Optional[int] = None
    is_valid: bool = True
    error: Optional[str] = None
    raw_sha256: str = ""


class DocumentIsolationError(Exception):
    """Raised when an unrecoverable security violation is detected."""


def isolate_render_document(
    raw_content: str | bytes,
    media_type: str = "text/html",
) -> IsolatedRenderResult:
    """Safely sanitize and extract text/structure from HTML, SVG, or plain text.

    Enforces XXE protection, strips executable scripts and event handlers,
    and records extraction locations.
    """
    if isinstance(raw_content, str):
        raw_bytes = raw_content.encode("utf-8")
        text = raw_content
    else:
        raw_bytes = raw_content
        text = raw_content.decode("utf-8", errors="replace")

    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    warnings: list[str] = []
    elements: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []

    # 1. XXE / Entity expansion check (Billion Laughs protection)
    if "<!ENTITY" in text or ("<!DOCTYPE" in text and "SYSTEM" in text):
        warnings.append("Detected potential XXE/entity expansion; entity declarations neutralized.")
        text = re.sub(r"<!ENTITY[^>]*>", "", text, flags=re.IGNORECASE)
        text = re.sub(r"<!DOCTYPE[^>]*>", "", text, flags=re.IGNORECASE)

    # 2. Strip scripts and iframe execution tags
    script_pattern = re.compile(
        r"<(script|iframe|object|embed|applet)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE
    )
    if script_pattern.search(text):
        warnings.append("Executable script/embedded tags removed.")
        text = script_pattern.sub(" ", text)

    # 3. Strip self-closing script tags and event handlers (onload, onerror, onclick, etc.)
    text = re.sub(r"<script[^>]*/>", " ", text, flags=re.IGNORECASE)
    event_handler_pattern = re.compile(
        r'\s+on[a-z]+\s*=\s*(?:"[^"]*"|\'[^\']*\'|[^\s>]+)', re.IGNORECASE
    )
    if event_handler_pattern.search(text):
        warnings.append("Inline DOM event handlers removed.")
        text = event_handler_pattern.sub("", text)

    # 4. Strip javascript: and data: text/html pseudo-protocols
    text = re.sub(r'href\s*=\s*["\']\s*javascript:[^"\']*["\']', 'href="#"', text, flags=re.IGNORECASE)
    text = re.sub(r'src\s*=\s*["\']\s*javascript:[^"\']*["\']', 'src="#"', text, flags=re.IGNORECASE)

    # 5. Extract structured text spans
    tag_pattern = re.compile(
        r"<(p|h[1-6]|li|td|th|span|text|div)\b[^>]*>(.*?)</\1>",
        re.DOTALL | re.IGNORECASE,
    )
    for match in tag_pattern.finditer(text):
        tag_name = match.group(1).lower()
        inner_content = match.group(2).strip()
        clean_inner = re.sub(r"<[^>]+>", " ", inner_content).strip()
        if clean_inner:
            elements.append({"tag": tag_name, "content": clean_inner})
            spans.append({
                "start": match.start(),
                "end": match.end(),
                "content": clean_inner,
            })

    clean_text = re.sub(r"<[^>]+>", " ", text)
    clean_text = " ".join(clean_text.split())

    return IsolatedRenderResult(
        clean_text=clean_text,
        elements=elements,
        spans=spans,
        warnings=warnings,
        raw_asset_bytes=raw_bytes,
        raw_sha256=raw_sha256,
        is_safe=True,
    )


def isolate_decode_media(
    raw_content: str | bytes,
    media_type: str,
    *,
    max_dimension: int = 16384,
) -> IsolatedMediaResult:
    """Decode and inspect media assets safely, validating dimensional limits."""
    if isinstance(raw_content, str):
        raw_bytes = raw_content.encode("utf-8")
    else:
        raw_bytes = raw_content

    byte_size = len(raw_bytes)
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # PNG verification: \x89PNG\r\n\x1a\n
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(raw_bytes) >= 24:
        width, height = struct.unpack(">II", raw_bytes[16:24])
        if width > max_dimension or height > max_dimension:
            return IsolatedMediaResult(
                media_type="image/png",
                byte_size=byte_size,
                width=width,
                height=height,
                is_valid=False,
                error=f"PNG dimensions {width}x{height} exceed limit {max_dimension}",
                raw_sha256=raw_sha256,
            )
        return IsolatedMediaResult(
            media_type="image/png",
            byte_size=byte_size,
            width=width,
            height=height,
            is_valid=True,
            raw_sha256=raw_sha256,
        )

    # JPEG verification: \xff\xd8
    if raw_bytes.startswith(b"\xff\xd8"):
        idx = 2
        width, height = None, None
        while idx < len(raw_bytes) - 9:
            if raw_bytes[idx] == 0xFF:
                marker = raw_bytes[idx + 1]
                if marker in (0xC0, 0xC1, 0xC2):
                    height, width = struct.unpack(">HH", raw_bytes[idx + 5 : idx + 9])
                    break
                length = struct.unpack(">H", raw_bytes[idx + 2 : idx + 4])[0]
                idx += 2 + length
            else:
                idx += 1

        if width is not None and (width > max_dimension or height > max_dimension):
            return IsolatedMediaResult(
                media_type="image/jpeg",
                byte_size=byte_size,
                width=width,
                height=height,
                is_valid=False,
                error=f"JPEG dimensions {width}x{height} exceed limit {max_dimension}",
                raw_sha256=raw_sha256,
            )
        return IsolatedMediaResult(
            media_type="image/jpeg",
            byte_size=byte_size,
            width=width,
            height=height,
            is_valid=True,
            raw_sha256=raw_sha256,
        )

    # GIF verification: GIF87a or GIF89a
    if raw_bytes.startswith(b"GIF87a") or raw_bytes.startswith(b"GIF89a"):
        width, height = struct.unpack("<HH", raw_bytes[6:10])
        return IsolatedMediaResult(
            media_type="image/gif",
            byte_size=byte_size,
            width=width,
            height=height,
            is_valid=True,
            raw_sha256=raw_sha256,
        )

    # WAV audio verification: RIFF....WAVEfmt
    if raw_bytes.startswith(b"RIFF") and b"WAVE" in raw_bytes[:16]:
        channels = None
        if len(raw_bytes) >= 24:
            channels = struct.unpack("<H", raw_bytes[22:24])[0]
        return IsolatedMediaResult(
            media_type="audio/wav",
            byte_size=byte_size,
            channels=channels,
            is_valid=True,
            raw_sha256=raw_sha256,
        )

    # SVG text media
    if "svg" in media_type.lower() or b"<svg" in raw_bytes[:512]:
        render_res = isolate_render_document(raw_bytes, media_type="image/svg+xml")
        return IsolatedMediaResult(
            media_type="image/svg+xml",
            byte_size=byte_size,
            is_valid=render_res.is_safe,
            error="; ".join(render_res.warnings) if render_res.warnings else None,
            raw_sha256=raw_sha256,
        )

    # Fallback generic media
    return IsolatedMediaResult(
        media_type=media_type,
        byte_size=byte_size,
        is_valid=True,
        raw_sha256=raw_sha256,
    )


_SVG_NAMESPACE = "http://www.w3.org/2000/svg"
_MAX_SVG_DEPTH = 64
_MAX_SVG_ELEMENTS = 10000

#: Allowlisted SVG elements (lowercase local name -> canonical SVG name).
#: Anything else (script, foreignObject, image, style, animation, ...) is
#: dropped together with its subtree.
_SAFE_SVG_ELEMENTS = {
    "svg": "svg",
    "g": "g",
    "defs": "defs",
    "symbol": "symbol",
    "use": "use",
    "path": "path",
    "circle": "circle",
    "ellipse": "ellipse",
    "rect": "rect",
    "line": "line",
    "polyline": "polyline",
    "polygon": "polygon",
    "text": "text",
    "tspan": "tspan",
    "textpath": "textPath",
    "title": "title",
    "desc": "desc",
    "clippath": "clipPath",
    "mask": "mask",
    "lineargradient": "linearGradient",
    "radialgradient": "radialGradient",
    "stop": "stop",
}

#: Allowlisted attributes (lowercase local name -> canonical SVG name).
#: Event handlers, ``style``, ``xml:base`` and unknown attributes are dropped.
_SAFE_SVG_ATTRIBUTES = {
    "d": "d",
    "points": "points",
    "x": "x",
    "y": "y",
    "x1": "x1",
    "y1": "y1",
    "x2": "x2",
    "y2": "y2",
    "cx": "cx",
    "cy": "cy",
    "r": "r",
    "rx": "rx",
    "ry": "ry",
    "width": "width",
    "height": "height",
    "viewbox": "viewBox",
    "preserveaspectratio": "preserveAspectRatio",
    "fill": "fill",
    "fill-rule": "fill-rule",
    "fill-opacity": "fill-opacity",
    "stroke": "stroke",
    "stroke-width": "stroke-width",
    "stroke-linecap": "stroke-linecap",
    "stroke-linejoin": "stroke-linejoin",
    "stroke-opacity": "stroke-opacity",
    "stroke-dasharray": "stroke-dasharray",
    "stroke-dashoffset": "stroke-dashoffset",
    "stroke-miterlimit": "stroke-miterlimit",
    "opacity": "opacity",
    "transform": "transform",
    "id": "id",
    "href": "href",
    "clip-path": "clip-path",
    "clip-rule": "clip-rule",
    "clippathunits": "clipPathUnits",
    "mask": "mask",
    "maskunits": "maskUnits",
    "maskcontentunits": "maskContentUnits",
    "font-family": "font-family",
    "font-size": "font-size",
    "font-weight": "font-weight",
    "font-style": "font-style",
    "text-anchor": "text-anchor",
    "dominant-baseline": "dominant-baseline",
    "letter-spacing": "letter-spacing",
    "text-decoration": "text-decoration",
    "offset": "offset",
    "stop-color": "stop-color",
    "stop-opacity": "stop-opacity",
    "gradientunits": "gradientUnits",
    "gradienttransform": "gradientTransform",
    "spreadmethod": "spreadMethod",
    "patternunits": "patternUnits",
    "patterncontentunits": "patternContentUnits",
    "patterntransform": "patternTransform",
    "vector-effect": "vector-effect",
}

_SVG_TEXT_ELEMENTS = frozenset({"text", "tspan", "textpath", "title", "desc"})
_SVG_EXTERNAL_SCHEME = re.compile(
    r"(?:javascript|vbscript|data|file|https?|ftp)\s*:", re.IGNORECASE
)
_SVG_URL_REFERENCE = re.compile(r"url\([^)]*\)", re.IGNORECASE)
_SVG_LOCAL_URL_REFERENCE = re.compile(r"url\(\s*#[-A-Za-z0-9_.:]+\s*\)", re.IGNORECASE)
_SVG_LOCAL_FRAGMENT = re.compile(r"#[A-Za-z0-9_.:-]+")


def _strip_doctype(text: str) -> str:
    """Remove DOCTYPE declarations, including an internal subset, before parsing."""
    lowered = text.lower()
    while (start := lowered.find("<!doctype")) != -1:
        index = start + len("<!doctype")
        depth = 0
        quote = ""
        while index < len(text):
            char = text[index]
            if quote:
                if char == quote:
                    quote = ""
            elif char in "\"'":
                quote = char
            elif char == "[":
                depth += 1
            elif char == "]":
                depth = max(0, depth - 1)
            elif char == ">" and depth == 0:
                index += 1
                break
            index += 1
        text = text[:start] + text[index:]
        lowered = text.lower()
    return text


def _svg_local_name(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _empty_svg() -> str:
    return f'<svg xmlns="{_SVG_NAMESPACE}"></svg>'


def _safe_svg_attribute_value(name: str, value: str) -> Optional[str]:
    if name == "href":
        # Only same-document references; external and data: targets are refused.
        return value if _SVG_LOCAL_FRAGMENT.fullmatch(value) else None
    if _SVG_EXTERNAL_SCHEME.search(value):
        return None
    for reference in _SVG_URL_REFERENCE.findall(value):
        if not _SVG_LOCAL_URL_REFERENCE.fullmatch(reference):
            return None
    return value


def _rebuild_safe_svg(element, depth: int, budget: list[int]):
    if depth > _MAX_SVG_DEPTH or budget[0] <= 0:
        return None
    tag = _svg_local_name(element.tag).lower()
    name = _SAFE_SVG_ELEMENTS.get(tag)
    if name is None:
        return None
    budget[0] -= 1
    clean = ElementTree.Element(name)
    for attribute, value in element.attrib.items():
        key = _svg_local_name(attribute).lower()
        target = _SAFE_SVG_ATTRIBUTES.get(key)
        if target is None or not isinstance(value, str):
            continue
        safe = _safe_svg_attribute_value(key, value)
        if safe is not None:
            clean.set(target, safe)
    if tag in _SVG_TEXT_ELEMENTS and element.text:
        clean.text = element.text
    for child in element:
        rebuilt = _rebuild_safe_svg(child, depth + 1, budget)
        if rebuilt is not None:
            clean.append(rebuilt)
    return clean


def sanitize_svg_for_rendering(svg_content: str | bytes) -> str:
    """Sanitize SVG markup for safe rendering, neutralizing scripts, XXE, and pseudo-protocols.

    The markup is parsed without resolving external entities and rebuilt from a
    small allowlist of SVG geometry, text, paint and gradient elements and
    attributes. Entity-encoded values are decoded by the parser before they are
    checked, so ``&#106;avascript:`` is evaluated as ``javascript:``. Anything
    that does not parse is replaced by an empty SVG document.
    """
    if isinstance(svg_content, bytes):
        text = svg_content.decode("utf-8", errors="replace")
    else:
        text = str(svg_content)

    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text, flags=re.IGNORECASE)
    text = _strip_doctype(text)
    text = re.sub(r"<!ENTITY[^>]*>", "", text, flags=re.IGNORECASE)
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return _empty_svg()
    if _svg_local_name(root.tag).lower() != "svg":
        return _empty_svg()
    clean = _rebuild_safe_svg(root, 0, [_MAX_SVG_ELEMENTS])
    if clean is None:
        return _empty_svg()
    clean.set("xmlns", _SVG_NAMESPACE)
    return ElementTree.tostring(clean, encoding="unicode").strip()
