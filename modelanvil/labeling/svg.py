"""Turn an uploaded SVG into one that is safe to show inside the app, with a number on every part a person can mark.

An SVG is a document: it can hold scripts, load outside addresses and declare entities that grow without end. This keeps
only drawing elements and harmless attributes. Every shape and group gets ``data-part="n"`` in drawing order, so a mark
names a real part of the drawing and not a rectangle around it.
"""
from __future__ import annotations

import re
from xml.parsers import expat
from xml.sax.saxutils import escape, quoteattr

SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "image", "use"}
KEPT = SHAPES | {
    "svg", "g", "defs", "symbol", "title", "desc", "tspan", "textPath", "marker", "clipPath", "mask", "pattern",
    "linearGradient", "radialGradient", "stop", "style", "filter", "feGaussianBlur", "feOffset", "feBlend", "feColorMatrix",
    "feComposite", "feFlood", "feMerge", "feMergeNode", "feDropShadow", "feMorphology", "feTurbulence", "feDisplacementMap",
    "feComponentTransfer", "feFuncR", "feFuncG", "feFuncB", "feFuncA", "feTile"}
HIDDEN = {"defs", "symbol", "marker", "clipPath", "mask", "pattern"}  # shapes in here are ingredients, not parts of the picture
ATTRIBUTE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
PICTURE = re.compile(r"^data:image/(?:png|jpeg|gif|webp);base64,[A-Za-z0-9+/=\s]+$")
OUTSIDE = re.compile(r"url\(\s*['\"]?\s*(?!#)", re.IGNORECASE)
CSS_REFUSED = re.compile(r"@import|@font-face|expression|javascript:|behavior|:host|\\", re.IGNORECASE)
MAX_ELEMENTS = 50_000


class SvgRefused(ValueError):
    """The file is not an SVG this can show."""


def _css(value: str) -> bool:
    return not (CSS_REFUSED.search(value) or OUTSIDE.search(value))


def clean(raw: bytes) -> tuple[str, int]:
    """The safe SVG and how many parts can be marked in it."""
    out: list[str] = []
    skipping = 0  # depth inside an element that is dropped with everything in it
    stack: list[str] = []
    style: list[str] | None = None
    parts = elements = 0

    def start(tag, attributes):
        nonlocal skipping, parts, elements, style
        name = tag.rsplit(" ", 1)[-1]
        name = "g" if name in ("a", "switch") else name  # a link goes nowhere here, but what is drawn in it stays
        elements += 1
        if elements > MAX_ELEMENTS:
            raise SvgRefused("This drawing has too many parts.")
        if not stack and not skipping and name != "svg":
            raise SvgRefused("This file is not an SVG drawing.")
        if skipping or name not in KEPT:
            skipping += 1
            return
        kept = []
        for key, value in attributes.items():
            space, _, plain = key.rpartition(" ")
            low = plain.lower()
            if low.startswith(("on", "data-")) or not ATTRIBUTE.match(plain) or (space and low != "href"):
                continue
            if low == "href":
                if value.startswith("#") or (name == "image" and PICTURE.match(value)):
                    kept.append(("href", value))
            elif _css(value):
                kept.append((plain, value))
        if name in SHAPES | {"g"} and not HIDDEN.intersection(stack):
            parts += 1
            kept.append(("data-part", str(parts)))
        if not stack:
            kept.append(("xmlns", "http://www.w3.org/2000/svg"))
        stack.append(name)
        out.append(f"<{name}{''.join(f' {key}={quoteattr(value)}' for key, value in kept)}>")
        if name == "style":
            style = []

    def end(tag):
        nonlocal skipping, style
        if skipping:
            skipping -= 1
            return
        name = stack.pop()
        if name == "style" and style is not None:
            css = "".join(style)
            out.append(escape(css) if _css(css) else "")
            style = None
        out.append(f"</{name}>")

    def text(value):
        if skipping or not stack:
            return
        if style is not None:
            style.append(value)
        else:
            out.append(escape(value))

    def refuse(*_):
        raise SvgRefused("This drawing declares entities, which are not allowed. Export it again as a plain SVG.")

    parser = expat.ParserCreate(namespace_separator=" ")
    parser.StartElementHandler, parser.EndElementHandler, parser.CharacterDataHandler = start, end, text
    parser.EntityDeclHandler = refuse
    try:
        parser.Parse(raw, True)
    except expat.ExpatError:
        raise SvgRefused("This SVG file is damaged and can't be read.") from None
    if not parts:
        raise SvgRefused("There is nothing drawn in this SVG file.")
    return "".join(out), parts
