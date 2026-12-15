# ModelAnvil iterative labeling workflow

Product specification | 8 October 2026 | Proposed R1 scope in PRD 0.7

We will support a repeated labeling loop: label a seed batch manually or review an existing model's drafts, train a labeling model from approved data, use it to draft the next batch, review and correct the predictions, and repeat. This document expands ANN04–ANN07 and acceptance scenario 17. The complete automatic loop remains planned. The current Annotation workspace implements manual/imported-draft campaign setup, review, pause/resume, batch closure, and cumulative approved snapshot export. See [frontend coverage](engineering/frontend-workspace.md) for supported actions and remaining gaps.

## Review workspace

The Annotation workspace supports classification, text responses, and pairwise preferences. Create a campaign with review guidelines and either a pinned published source revision or manually supplied samples. Manual-source batches can import a JSON array or JSONL file (up to 1 MB and 500 samples); files append to the current draft. Imports validate sample IDs, usable source text, preference candidates, prediction labels and pinned model IDs before opening the batch. Explicit audit, validation and test split metadata is excluded, including `assigned_split` values from inspected datasets. Published-source batches supply manual labels; selecting a drafting model does not run inference.

The review queue searches IDs and source text across the entire batch, including all API pages, and filters awaiting, reviewed, skipped and escalated samples. Saving a review advances to the next unreviewed sample by default (a sticky organization-scoped browser preference that can be turned off in the review bar); Previous/Next retain unfinished drafts. With the review panel focused, 1–9 select labels, Ctrl/Command+Enter saves, and Alt+Left/Right navigates. Conflicting reviews keep the local draft and require an explicit decision against the latest revision. Escalated samples need manager adjudication before closure.

The automated keyboard-flow regression runs 50 samples through `corrected`, `accepted_without_edit`, `rejected`, and `skipped` outcomes and verifies that every sample is visited exactly once without pointer navigation (`cd web && node --test tests/annotation.test.mjs`). A human before/after timing study on the same batch remains the acceptance measurement for #297; the automated test proves traversal and persistence behavior, not human speed.

Independent review hides predictions and earlier labels in task, history and mutation responses; original evidence remains stored for lineage. Enabling it cannot undo evidence already seen. The preference is retained in this tab, and independent and assisted edits use separate local drafts. Batch closure creates an immutable cumulative approved snapshot and a published training revision for classification/text campaigns when approved items exist. Preference snapshots support JSON export; direct publication as preference training revisions remains unavailable. Automatic drafting, retraining and qualification remain outside this review release.

## Campaign setup

Choose a versioned source pool, label schema, rubric, task, compatible drafting/training backend, batch size, review roles, and budget/cycle limits. Reserve source-group-aware validation/audit and final test sets before training. Select a manual or model-assisted seed. Starting the labels from scratch means manual annotation; it does not require training a foundation model from random weights.

The drafting model can be a registered existing model, a fine-tuned model, or a qualified task-specific classifier. The labeling model need not be the final model being built. R1 qualifies at least one text task through both seed paths. Additional label types and modalities need their own correction UI, trainer, and evaluator.

## Repeated cycle

1. **Select a batch.** Pick unused, eligible examples manually or with a reproducible random policy. Record membership, selection policy, source groups, and schema/rubric revisions. Advanced uncertainty, disagreement, and diversity selection are Targets; they are not prerequisites for the basic loop.
2. **Create drafts or label manually.** A manual seed begins with empty labels. A model-assisted batch records the exact model, prompt/context recipe where applicable, generation settings, and label mapping. Invalid or failed predictions remain explicit and can fall back to manual labeling.
3. **Review and correct.** Reviewers accept without editing, correct, reject, skip, or escalate each prediction. Resolve disagreements and concurrent edits. Preserve the original prediction, correction diff, reviewer identity, and decision. Approval never erases model origin.
4. **Close the batch.** Check review completeness and schema validity, then commit an immutable approved-data snapshot. Skipped examples can be deferred; rejected or unresolved annotations do not become training labels. Record counts and exclusions rather than requiring every source example to have an approved label.
5. **Train a candidate.** Use the accumulated approved dataset, including earlier cycles, with a declared training recipe. Choose a fresh run from the pinned base or continue a prior labeling checkpoint where the recipe supports it. Record weighting/replay rules and avoid counting previous data twice unintentionally. Preflight checks data sufficiency and required label classes.
6. **Qualify and choose.** Evaluate against independent human-labeled validation/audit evidence and task-specific gates. Compare with the current drafting model. Promote the candidate if the configured decision permits it; otherwise keep the previous model or continue manually. A failed candidate never replaces a qualified version silently.
7. **Draft the next batch.** Assign a fixed model revision to the new batch and repeat review, correction, training, and qualification. Existing batches retain their assigned revision. Explicit re-drafting creates a new prediction revision without overwriting human work.

```mermaid
flowchart TD
    A[Create campaign and reserve audit sets] --> B{Starting mode}
    B -->|Manual| C[Label seed batch]
    B -->|Existing model| D[Draft seed labels]
    C --> E[Human review and correction]
    D --> E
    E --> F[Approved cumulative dataset snapshot]
    F --> G[Train labeling model candidate]
    G --> H{Independent quality gate}
    H -->|Pass| I[Assign qualified candidate]
    H -->|Fail| J[Keep prior model or label manually]
    I --> K[Select and draft next batch]
    J --> K
    K --> E
    E --> L[Pause or stop at configured limits]
```

For example, a team could manually review 100 seed examples, train model version 1, review its next 200 drafts, train version 2 from the accumulated 300 approved examples, and continue with another batch. These numbers illustrate the flow; useful batch size and minimum training data depend on the task. A model version may fail qualification, and quality need not improve every round.

## Approval and automation

Human approval is required for labels entering the default campaign training snapshot. Manual advance is the default. An authorized owner can configure automatic training after batch closure and automatic next-batch drafting after a candidate passes named gates, within explicit budgets, maximum cycles, and source scope. This automates orchestration while retaining label review.

Support pauses during selection, drafting, review, training, and qualification. Pause prevents future stages and requests cancellation of active jobs through the shared lifecycle; distinguish requested cancellation from confirmed stop. Preserve saved reviews, committed snapshots, and verified checkpoints. Stop on exhausted sources, budget/cycle limits, regressions, or inadequate data, and show how to proceed manually or revise the campaign.

## Review quality and measurements

Track held-out task metrics alongside accepted-without-edit, corrected, rejected, skipped, and adjudicated counts. Measure reviewed throughput, time per approved label, review agreement, class/source/language coverage, training/prediction usage, and human effort. Record how review time is measured and exclude idle time under a declared policy. Acceptance rates and model confidence alone do not establish correctness.

Use a representative audit set labeled without draft visibility or independently adjudicated. Keep audit cases out of training; use validation for cycle selection and reserve the final test for final qualification. When uncertainty sampling is introduced, targeted review batches must not substitute for a representative quality audit. Report error examples and slices to expose systematic mistakes and reviewer anchoring.

Task metrics depend on labels: classification can use accuracy and per-class precision/recall/F1; span tasks need an explicit matching rule; generated labels need schema checks and a task rubric. Candidate integrations must declare which scores they provide. Distinguish calibrated probabilities, backend scores, and self-reported model confidence. Expose missing scores and sample counts. A higher model score or fewer edits cannot independently promote a candidate.

Maintain separate states for predicted, human-authored, model-origin accepted, human-corrected, rejected, skipped, and adjudicated records. Review state and provenance are separate fields. Export filters can choose approved human-only origins or approved model-assisted labels while retaining lineage. Unreviewed pseudo-label training is outside the default loop.

### Interchange exports (Label Studio JSON & Hugging Face `datasets`)

Approved snapshots can be exported via `GET /api/v1/annotation-snapshots/<snapshot_id>/export/` with `export_format=modelanvil` (default), `label_studio`, `hf_datasets`, or `hf_jsonl`:

- **Maps cleanly:** sample text/prompt/preference candidates, approved labels (choices, text responses, NER spans, chosen/rejected preference pairs), model draft predictions (`predictions` in Label Studio), and per-item provenance (`modelanvil_provenance` / `provenance`).
- **ModelAnvil-only (not represented natively in external tools):** campaign qualification gates, protected audit splits, cycle rollback history, and budget accounting remain in ModelAnvil's native snapshot and campaign records.

`hf_datasets` returns a JSON metadata wrapper containing `rows` and `jsonl`; it is not itself a Hugging Face dataset file. The **HF datasets** workspace action downloads `hf_jsonl` instead: raw UTF-8 NDJSON with one approved row per line and a `.jsonl` filename. Load the downloaded file directly:

```python
from datasets import load_dataset

dataset = load_dataset("json", data_files="labels-cycle-1-hf_datasets.jsonl", split="train")
```

Every row includes `id`, `provenance`, and integer `cycle_approved`. Classification rows add `text` and string `label`; text-generation rows add `prompt` and string `response`; preference rows add `prompt`, `candidate_a`, `candidate_b`, `preference`, `chosen`, and `rejected`. The automated interchange tests assert these exact JSONL schemas for all three kinds. When the optional `datasets` package is installed, they also load each exported file through `load_dataset("json", ...)` and compare every row. `datasets` is not a ModelAnvil dependency, so environments without it run the exact-schema tests and skip only the loader integration test.

### Label forecast

A campaign that trains and scores real cycles shows how many more reviewed labels it probably needs to reach its cycle accuracy goal (`min_accuracy`, 70% by default). It also comes back as `label_forecast` on the campaign in the API.

- **How:** each closed cycle that recorded a finite accuracy on the protected suite gives one point (cumulative labels, accuracy). The error is fitted as a power of the label count, `error = a * labels ** -b`, a straight line in log-log space, and solved for the goal.
- **Range:** the fit is redone leaving out each cycle in turn. The answer shows the lowest and highest of those, rounded up to two significant figures.
- **When it says no number:** fewer than three scored cycles with different label counts (`needs_cycles`), accuracy not rising (`not_improving`), a trend that flips when one cycle is left out (`unsteady`), or an answer more than 20 times the labels so far (`out_of_reach`). `reached` means the latest cycle already met the goal.
- **Limit:** each cycle also trains for more steps and may start from the previous candidate, so the curve mixes more data with more training. Read the number as a guide for planning review effort, not as a promise.

## Versions and recovery

The lineage chain is campaign → cycle → batch/source IDs → original draft revision → human review revisions → approved dataset snapshot → training run → labeling model version → qualification report → next-batch assignment. Include schema, rubric, prompt/context recipe, model, tokenizer/processor, environment, and recipe versions. Model training and prediction remain separately metered jobs.

Schema or rubric changes create new revisions and require compatibility review or migration before mixing old labels into training. Concurrent reviewers must not silently overwrite one another. Duplicate completion callbacks cannot close a batch twice, create a second training trigger, or publish conflicting models. Reviewed labels remain immutable history; corrections create new revisions.

Rollback changes the drafting-model assignment for future work and preserves approved corrections. Explicitly re-draft selected unfinished items if desired, showing the changed model and prediction diff. Retention, permission revocation, and source deletion rules remain current across prior model assignments and exported data. Previously trained weights retain lineage for any deletion-impact decision.

## Implementation boundaries

PostgreSQL owns campaign states, review records, batch closure, and model assignments. RabbitMQ dispatches draft prediction, preparation, training, and evaluation work through the existing durable claims/leases protocol. S3-compatible storage holds source assets, manifests, approved snapshots, and checkpoints. Compatible CPU/GPU workers execute the stages; label submission does not train a model inside a Django request.

Label Studio's prediction import and ML backend interfaces are candidates for reuse. Its documentation distinguishes community workflows from enterprise automated active learning, so ModelAnvil must qualify the exact edition, schema mapping, identity/access behavior, and prediction/review round trip. We own the loop rather than assuming a frontend supplies it. No integration is selected as implemented. [Label Studio ML integration](https://labelstud.io/guide/ml.html), [prediction import](https://labelstud.io/guide/predictions.html).

## Acceptance evidence

Both entry modes must complete a reviewed seed and two train-and-next-batch cycles on one named text task. Show that training uses the approved cumulative snapshots, preserves original model predictions and human revisions, excludes held-out groups, pins the model per batch, handles invalid drafts and insufficient data, rejects a failing candidate, and supports pause/resume and rollback. Inject duplicate completion and worker interruption fixtures. Enforce cycle/budget limits and tenant isolation. Record task metrics, review effort, hardware/backend versions, and known limitations.


## Current bounded CPU cycle — 23 October 2026

TASK-10 now connects approved text-label snapshots to actual CPU training and independent protected evaluation. Enable the optional cycle in campaign setup, select its source and quantity budgets, close reviewed batches, then use **Check cycle and advance** after each worker stage. Draft predictions remain imported with pinned provenance. Quantity caps do not establish a dollar-cost ceiling. See the [current implementation and negative-control execution evidence](engineering/verification/task10-labeling-2026-10-23/report.md) for scope, cancellation/rollback behavior and limits. Earlier roadmap sections describe the broader target workflow.
