# Labeling UX benchmark protocol (#291)

Goal: measure ModelAnvil against dedicated annotation tools on one fixed dataset
before making any superiority claim. The protocol is committed and reproducible;
the numbers below must be recorded from real sessions.

## Fixed dataset

`python scripts/labeling_benchmark.py fixtures <directory>` writes:

- `classification.jsonl`: 500 authored classification samples across three
  classes, grouped into 50 source groups.
- `preference.jsonl`: 200 authored pairwise preference samples.
- `manifest.json`: version, provenance (`authored:modelanvil-labeling-benchmark-v1`)
  and the SHA-256 of the canonical dataset.

The data is authored in `modelanvil/labeling_benchmark.py`, requires no network,
GPU or user data, and is identical on every run. The SHA-256 makes accidental
dataset drift visible in every recorded report.

## Tools and participants

- ModelAnvil (record the exact version and commit).
- Two leading dedicated annotation tools, selected at benchmark time from the
  private comparison and recorded with exact versions.
- Three annotators per tool, rotating the tool order to reduce learning effects.
- The same gold set is hidden from annotators; a facilitator compares afterwards.

## Recorded session format

One JSON file per tool session:

```json
{
  "tool": "ModelAnvil",
  "version": "0.2.1",
  "started_at_seconds": 120,
  "first_label_seconds": 30,
  "review_seconds": 600,
  "labels": 20,
  "export_steps": 2,
  "friction_fixes": ["Make the next sample button reachable from the keyboard."],
  "rows": [
    {"prediction": "positive", "label": "positive", "gold_label": "positive"},
    {"prediction": "negative", "label": "neutral", "gold_label": "neutral"}
  ]
}
```

`started_at_seconds` is installation-to-ready time; `first_label_seconds` starts
when the dataset is loaded. `rows` carries the tool's draft, the final human
label and the notional gold label for correction-effort and agreement metrics.

## Metrics

`python scripts/labeling_benchmark.py report runs/*.json --output report.json`
computes per tool:

- **Time to first label**: install/ready time plus time to the first submitted label.
- **Labels/hour at matched quality**: submitted labels over review seconds, reported
  next to gold agreement so speed is never read without quality.
- **Correction effort**: accepted-without-edit rate and mean Levenshtein distance on
  corrected predictions.
- **Steps to export a trainable dataset**: counted UI actions from finished review
  to a downloaded file.

It also reports min/max/median across tools and collects the friction fixes named
by operators.

## Procedure

1. Generate the fixtures once and record their SHA-256.
2. For each tool/annotator, start from a clean profile with no prior labels.
3. Label the fixed batch using only pointer and keyboard interactions the tool
   documents. Do not skip a sample; use the tool's skip control where needed.
4. Export a trainable dataset and record the number of UI actions.
5. Write the session JSON immediately, then run the report command.
6. For every confirmed friction point, file a follow-up issue and link it from
   the report.

## Acceptance status

- [x] Protocol committed and reproducible.
- [x] Tooling for deterministic fixtures, metrics and report generation.
- [ ] Numbers recorded for all tools on the same dataset (needs annotators and
      installed third-party tools).
- [ ] At least one follow-up issue per confirmed friction point (after the
      sessions).

## Limitations

Human times vary by person and hardware. This protocol records them instead of
estimating them, and it makes no claim of superiority until every tool has
recorded numbers on the same dataset.
