#!/usr/bin/env python3
"""Measure the pinned local OCR and layout models on authored document fixtures (#290).

Run with the isolated specialist runtime::

    .venv-specialists/bin/python scripts/qualify_documents.py --output <new directory>

Downloads only the snapshots pinned in ``modelanvil/runners/specialist_pins.json``,
verifies every SHA-256, renders deterministic fixtures with ground truth, runs the
same bounded runtime the API uses, and writes measured accuracy/latency/memory
evidence. It never claims qualification for a model it could not run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

PINS = json.loads((ROOT / "modelanvil/runners/specialist_pins.json").read_text())
MAX_TOKENS = 512


def _font(size: int):
    from PIL import ImageFont
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size)


def _block_box(draw, position, lines, font) -> list[int]:
    """Exact rendered extent of a text block."""
    left, top = position
    boxes = [draw.textbbox((left, top + index * 32), line, font=font) for index, line in enumerate(lines)]
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]


def fixtures(directory: Path) -> list[dict]:
    """Deterministic authored pages with exact text and region ground truth."""
    from PIL import Image, ImageDraw

    directory.mkdir(parents=True, exist_ok=True)
    body, heading = _font(22), _font(34)
    pages = []

    # 1. A two-column article page.
    page = Image.new("RGB", (1240, 1600), "white")
    draw = ImageDraw.Draw(page)
    title_box = draw.textbbox((60, 40), "Quarterly Field Notes", font=heading)
    draw.text((60, 40), "Quarterly Field Notes", fill="black", font=heading)
    left = ["The river rose two metres after", "the storm and closed the north", "crossing for a full day.", "Crews reopened it at dawn."]
    right = ["Sensor readings are stored", "locally and reviewed weekly.", "No reading left the site", "without an operator's consent."]
    for index, line in enumerate(left):
        draw.text((60, 130 + index * 32), line, fill="black", font=body)
    for index, line in enumerate(right):
        draw.text((650, 130 + index * 32), line, fill="black", font=body)
    path = directory / "two-column.png"
    page.save(path)
    pages.append({"name": "two-column", "image": path, "kind": "layout",
                  "text": "Quarterly Field Notes\n" + "\n".join(left) + "\n" + "\n".join(right),
                  "regions": [
                      {"label": "title", "box": list(title_box)},
                      {"label": "text", "box": _block_box(draw, (60, 130), left, body)},
                      {"label": "text", "box": _block_box(draw, (650, 130), right, body)},
                  ]})

    # 2. A table page.
    page = Image.new("RGB", (1240, 1000), "white")
    draw = ImageDraw.Draw(page)
    title_box = draw.textbbox((60, 40), "Parts inventory", font=heading)
    draw.text((60, 40), "Parts inventory", fill="black", font=heading)
    rows = [("Part", "Quantity", "Price"), ("Bearing", "12", "18.50"), ("Seal", "40", "3.25"), ("Bolt", "250", "0.10")]
    grid = [55, 125, 300 + 2 * 260, 170 + 3 * 60]
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            draw.text((60 + column * 260, 130 + row * 60), value, fill="black", font=body)
            draw.rectangle([55 + column * 260, 125 + row * 60, 300 + column * 260, 170 + row * 60], outline="black")
    path = directory / "table.png"
    page.save(path)
    pages.append({"name": "table", "image": path, "kind": "layout",
                  "text": "Parts inventory\n" + "\n".join(" ".join(row) for row in rows),
                  "regions": [
                      {"label": "title", "box": list(title_box)},
                      {"label": "table", "box": grid},
                  ]})

    # 3. Rotated and noisy text.
    from PIL import ImageFilter
    clean = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(clean)
    lines = ["Handle with care: fragile", "glass inside the crate."]
    box = _block_box(draw, (50, 120), lines, body)
    for index, line in enumerate(lines):
        draw.text((50, 120 + index * 50), line, fill="black", font=body)
    rotated = clean.rotate(3, expand=False, fillcolor="white").filter(ImageFilter.GaussianBlur(0.6))
    path = directory / "rotated-noisy.png"
    rotated.save(path)
    pages.append({"name": "rotated-noisy", "image": path, "kind": "layout",
                  "text": "\n".join(lines),
                  "regions": [{"label": "text", "box": box}]})

    # 4. OCR-only clean receipt.
    page = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(page)
    lines = ["Corner Bakery", "Two loaves of rye  9.00", "Total  9.00", "Thank you"]
    for index, line in enumerate(lines):
        draw.text((50, 60 + index * 70), line, fill="black", font=heading if index == 0 else body)
    path = directory / "receipt.png"
    page.save(path)
    pages.append({"name": "receipt", "image": path, "kind": "ocr",
                  "text": "\n".join(lines), "regions": []})
    return pages


def verify_snapshot(kind: str, cache: Path) -> Path:
    """Download only the pinned files and verify every byte against the pins."""
    from huggingface_hub import hf_hub_download

    pin = PINS[kind]
    root = cache / kind
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in pin["files"].items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            hf_hub_download(pin["repo_id"], name, revision=pin["revision"], local_dir=str(root), token=False)
        blob = target.read_bytes()
        if len(blob) != expected["byte_size"] or hashlib.sha256(blob).hexdigest() != expected["sha256"]:
            raise SystemExit(f"{kind} snapshot file changed: {name}")
    return root


def _box_iou(first, second) -> float:
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    width, height = max(0, min(x2, a2) - max(x1, a1)), max(0, min(y2, b2) - max(y1, b1))
    intersection = width * height
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0.0


def _covers(expected: dict, detected: list[dict]) -> float:
    """Share of the expected region covered by detected content boxes."""
    x1, y1, x2, y2 = expected["box"]
    area = max(1, (x2 - x1) * (y2 - y1))
    covered = 0
    for item in detected:
        if item["label"].lower() in {"image", "chart", "seal"} and expected["label"] != "image":
            continue
        a1, b1, a2, b2 = item["box"]
        covered += max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return min(1.0, covered / area)


def _typed(expected: dict, detected: list[dict]) -> bool:
    wanted = expected["label"]
    labels = {item["label"].lower() for item in detected}
    if wanted == "table":
        return any("table" in label for label in labels)
    if wanted == "title":
        return any("title" in label for label in labels)
    return bool(labels - {"image", "chart", "seal"})


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _peak_memory() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2 if sys.platform != "darwin" else 1024 ** 3), 3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "specialists")
    parser.add_argument("--skip-ocr", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Choose a new or empty output directory.")
    args.output.mkdir(parents=True, exist_ok=True)

    import specialist_runtime as runtime
    pages = fixtures(args.output / "fixtures")
    report = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "platform": {"system": platform.system(), "machine": platform.machine(),
                           "python": platform.python_version(), "macos": platform.mac_ver()[0]},
              "pins_verified": True, "max_tokens": MAX_TOKENS, "pages": [], "scope":
              "Authored synthetic pages only. Not representative OCR/layout quality, domain calibration or production qualification."}

    layout_dir = verify_snapshot("layout", args.cache)
    layout = []
    for page in pages:
        if page["kind"] != "layout":
            continue
        started = time.perf_counter()
        try:
            result = runtime.detect_layout(str(layout_dir), "cpu", {"max_tokens": MAX_TOKENS}, str(page["image"]))
            detected = [{"label": region["label"], "box": region["box"], "confidence": region["confidence"]}
                        for section in result["pages"] for region in section["regions"]]
            coverage = [_covers(expected, detected) for expected in page["regions"]]
            matched = [value >= 0.5 for value in coverage]
            typed = [_typed(expected, detected) for expected in page["regions"]]
            layout.append({"name": page["name"], "latency_seconds": round(time.perf_counter() - started, 3),
                           "cold_start": not layout, "expected_regions": len(page["regions"]),
                           "detected_regions": len(detected), "coverage": [round(value, 4) for value in coverage],
                           "matched_regions": sum(matched), "region_recall": round(sum(matched) / len(page["regions"]), 4),
                           "type_matches": sum(typed), "type_accuracy": round(sum(typed) / len(page["regions"]), 4),
                           "detected": detected, "error": None})
        except Exception as error:  # Record the exact bounded failure, never a fabricated pass.
            layout.append({"name": page["name"], "latency_seconds": round(time.perf_counter() - started, 3),
                           "expected_regions": len(page["regions"]), "detected_regions": 0,
                           "matched_regions": 0, "region_recall": 0.0, "detected": [],
                           "error": f"{type(error).__name__}: {error}"[:500]})
    warm = [item for item in layout if not item["cold_start"]] or layout
    report["layout"] = {"model": PINS["layout"]["repo_id"], "revision": PINS["layout"]["revision"],
                        "pages": layout,
                        "mean_region_recall": round(statistics.mean(item["region_recall"] for item in layout), 4) if layout else None,
                        "mean_type_accuracy": round(statistics.mean(item["type_accuracy"] for item in layout), 4) if layout else None,
                        "cold_start_seconds": layout[0]["latency_seconds"] if layout else None,
                        "mean_warm_latency_seconds": round(statistics.mean(item["latency_seconds"] for item in warm), 3) if warm else None,
                        "peak_memory_gb": _peak_memory()}

    if not args.skip_ocr:
        ocr_dir = verify_snapshot("ocr", args.cache)
        ocr = []
        for page in (item for item in pages if item["kind"] == "ocr"):
            started = time.perf_counter()
            try:
                result = runtime.recognize(Path(ocr_dir), "mlx:0", {"max_tokens": MAX_TOKENS}, str(page["image"]))
                text = result["text"].strip()
                distance = _edit_distance(text, page["text"])
                ocr.append({"name": page["name"], "latency_seconds": round(time.perf_counter() - started, 3),
                            "character_error_rate": round(distance / max(1, len(page["text"])), 4),
                            "exact_match": text == page["text"], "output": text, "error": None,
                            "usage": result.get("usage")})
            except Exception as error:
                ocr.append({"name": page["name"], "latency_seconds": round(time.perf_counter() - started, 3),
                            "character_error_rate": None, "exact_match": False, "output": "",
                            "error": f"{type(error).__name__}: {error}"[:500]})
        report["ocr"] = {"model": PINS["ocr"]["repo_id"], "revision": PINS["ocr"]["revision"], "pages": ocr,
                         "mean_character_error_rate": round(statistics.mean(item["character_error_rate"] for item in ocr if item["character_error_rate"] is not None), 4) if any(item["character_error_rate"] is not None for item in ocr) else None,
                         "peak_memory_gb": _peak_memory()}

    (args.output / "actual-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    lines = ["# Document specialist qualification", "",
             f"Platform: {report['platform']['system']} {report['platform']['machine']}, Python {report['platform']['python']}", ""]
    if layout:
        lines += [f"## Layout ({PINS['layout']['repo_id']})", "",
                  f"Mean region recall: {report['layout']['mean_region_recall']}; mean type accuracy: {report['layout']['mean_type_accuracy']}; cold start: {report['layout']['cold_start_seconds']}s; warm latency: {report['layout']['mean_warm_latency_seconds']}s", "",
                  "| Fixture | Recall | Type acc. | Detected | Latency (s) | Error |", "| --- | ---: | ---: | ---: | ---: | --- |"]
        lines += [f"| {item['name']} | {item['region_recall']} | {item['type_accuracy']} | {item['detected_regions']} | {item['latency_seconds']} | {item['error'] or ''} |" for item in layout]
    if report.get("ocr"):
        lines += ["", f"## OCR ({PINS['ocr']['repo_id']})", "",
                  f"Mean character error rate: {report['ocr']['mean_character_error_rate']}", "",
                  "| Fixture | CER | Exact | Latency (s) | Error |", "| --- | ---: | --- | ---: | --- |"]
        lines += [f"| {item['name']} | {item['character_error_rate']} | {item['exact_match']} | {item['latency_seconds']} | {item['error'] or ''} |" for item in report["ocr"]["pages"]]
    lines += ["", "## Scope", "", report["scope"], ""]
    (args.output / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
