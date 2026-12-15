# Issue #290: pinned OCR and layout pilot

14 December 2026 · One bounded run on a MacBook Pro (Apple M5 Pro, 48 GiB), macOS 27.2.1, Python 3.12.15, with the exact packages in `requirements.specialists.txt`.

## What ran

`scripts/qualify_documents.py` downloaded only the snapshots pinned in `modelanvil/runners/specialist_pins.json`, verified every SHA-256 and byte size, rendered deterministic authored fixtures, and called the same bounded child runtime the API uses (`scripts/specialist_runtime.py`). Raw measurements: [actual-report.json](actual-report.json).

| Model | Pinned revision | Device |
| --- | --- | --- |
| PP-DocLayoutV3 | `e4f489dc536556fc1be02b973ba06756e0d4a2ac` | `cpu` |
| GLM-OCR | `24f15402e83baa0a80eeeaecf5480e172abc6f2e` | `mlx:0` |

## Measured results

**Layout** (mean region recall 0.8333, mean type accuracy 0.8333, cold start 2.754 s, warm latency 0.586 s):

| Fixture | Region recall | Type accuracy | Detected regions |
| --- | ---: | ---: | ---: |
| Two-column article | 1.0 | 1.0 | 3 |
| Table | 0.5 | 0.5 | 11 |
| Rotated and blurred text | 1.0 | 1.0 | 2 |

Region recall counts an expected region as found when detected content boxes cover at least half of it; type accuracy additionally requires the right semantic label. The article and noisy-text pages were localized correctly. The table page was **not** recognized as a table: the detector emitted eleven small text boxes over the cells instead of a table region, so the table region failed both the coverage and type checks. This is a real negative result for table layout, not a metric artifact (the cells' glyphs cover less than half of the table area).

**OCR** (one authored receipt, 3.556 s, 538 input and 29 output tokens, peak model memory 3.23 GB):

| Fixture | Raw CER | Exact match |
| --- | ---: | --- |
| Receipt | 0.0508 | No |

The raw character error rate is 5.08%, but every line was transcribed correctly:

```text
Corner Bakery

Two loaves of rye  9.00

Total  9.00

Thank you
```

The only difference from the authored text is inserted blank lines between lines, so the whitespace-normalized CER is 0. The raw number stays in the report.

## What this does and does not establish

It establishes that the pinned layout and OCR models load and execute inside the bounded runtime on this machine, that layout localizes ordinary text and rotated text well, and that OCR reads a clean synthetic receipt accurately. It does **not** establish representative accuracy: there is one OCR page, no multilingual text, no scanned PDF, no formulas, and the table typing failed. Domain calibration and production qualification remain open. The capability registry keeps the document entry at integrated execution and now cites this pilot as bounded evidence.
