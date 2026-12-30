# Model passport

A model passport is a signed JSON card (`schema: modelanvil.passport/v2`) for one finished training run. It is built only from records ModelAnvil already keeps; nothing is typed in by hand.

## What it holds

| Field | Source |
|---|---|
| `model`, `base_model` | The run's output and base model versions (name, version, parameters, architecture, license, Hub repo) |
| `lineage` | This model and every model it was trained from, newest first, until an imported or registered model (at most 12 steps) |
| `data` | The dataset revision, its source snapshots or mixed revisions, and any license recorded on them. `licenses_declared` is false when any source has none. `row_sources` says who wrote the rows, see below |
| `training` | Method, runtime, device backend and name, steps, learning rate, verdict, best step, losses, duration, cost |
| `evaluations` | Up to 10 completed evaluation runs of the output model, with baseline metrics when frozen together |
| `build_test` | The blind test of the build that made the model: metric, cases, both scores with 95% ranges, wins, losses, p-value, outcome, who wrote the test, a digest of the frozen cases and the instructions the base model was given. `null` means no build tested this model |
| `device_benchmarks` | Measured only: training throughput on the device that trained it, and p50/p95 latency and tokens/s from completed chat requests served here |
| `known_failures` | Up to 5 failed cases of the latest evaluation. Prompts and answers only with `?examples=1` |

Host keys, device UUIDs and worker ids are never included.

`build_test.outcome` is `better`, `worse`, `no_clear_difference` or `too_few_cases`, from the rule every comparison uses (`core/decision_report.py`: at least 30 paired cases and an exact two-sided McNemar p-value below 0.05). A result that was too small to judge is shown as such, never left out. The case texts and answers are included only with `?examples=1`.

## Who wrote the rows

`data.row_sources` is the record kept with the dataset version the model learned from (`metadata.row_sources`, `modelanvil/data/row_sources.py`):

```json
{"version": 1,
 "rows": {"teacher": 88, "person": 0, "uploaded": 0, "corrected": 4, "not_recorded": 0},
 "teachers": [{"id": "opencode.ai/opencode/kimi-k3", "where": "outside", "name": "Kimi K3 (OpenCode)", "provider": "OpenCode",
               "model": "opencode/kimi-k3", "rows": 88, "corrected": 4,
               "terms": {"reviewed": true, "license": "Kimi K3 License", "license_link": "https://…", "link": "https://…", "checked_on": "2026-12-27",
                         "open": "yes", "learns_from_prompts": "no", "limits_training": "yes"}}]}
```

| Row kind | Meaning |
|---|---|
| `teacher` | A teacher model wrote it. `teachers` names each one with its provider, exact model, terms and number of rows |
| `person` | A person wrote it, and the program that saved the row knows that |
| `corrected` | A person changed the answer of a row that existed. When a teacher wrote that row, the teacher stays listed with its terms, and `teachers[].corrected` counts such rows |
| `uploaded` | It came in a file. Who wrote it was not recorded, so it could be a person or another model |
| `not_recorded` | It came from a dataset version published before this record existed |

- The counts add up to `data.rows`. They are counted from the published rows, after duplicates were removed, and include the validation rows.
- Only a build can say that a row is a teacher's or a person's. A mark inside an uploaded file is ignored, and its rows count as `uploaded`.
- A row from a labeling room whose person had seen a model's suggestion first also carries `saw_suggestion`. It counts as `person`, and a build keeps it out of the blind test.
- The mark stays on each row (`metadata.row_source`), so a mixture of datasets keeps the counts and the teachers' terms.
- `terms` is what was known when the build started: `yes`, `no` or `unknown` ([how terms are reviewed](model-terms.md)). `unknown` means nobody checked. It never means that there are no restrictions.
- `row_sources` is `null` when the dataset version does not say. The model page (Models, a trained model) shows the same record.
- A connected provider is named by its web address inside your organization. Copies for others (a Hugging Face upload, a model you make public) leave that address out, because it can be a private one, and keep the model's name and terms. OpenCode is named everywhere.

## Versions

`data.row_sources` was added within version 2: a version 2 passport without it, like every version 1 passport, does not say who wrote the rows, and still verifies.

Version 2 added `build_test`. Version 1 passports still verify; they have no `build_test`, which means the passport does not say, not that the model failed a test.

## Signing

The body (everything except `digest` and `signature`) is serialised as canonical JSON (sorted keys, no spaces, UTF-8), hashed with SHA-256 and signed with Ed25519. The key comes from `MODELANVIL_PASSPORT_SIGNING_KEY` (base64 of a 32-byte seed) or, when unset, is derived from `DJANGO_SECRET_KEY` with HKDF, so it is stable without a database row. [Changing the main secret](changing-keys.md#model-passports) keeps this key. Changing the signing key on purpose changes the key id: old passports still verify as unchanged, and show that they were signed here with an earlier key.

## API

- `GET /api/v1/training-runs/{run_id}/passport/` returns the passport. `?as=markdown` returns a README-style model card, `?download=1` adds a file name, `?examples=1` adds failed prompts and answers. Unfinished runs answer 409 with a reason. Downloads and exports with examples are audited (`model.passport_export`).
- `POST /api/v1/passports/verify/` takes a passport (or `{"passport": ...}`) and answers `valid`, `digest_matches`, `signature_valid`, `issued_here` and a reason.
- `GET /api/v1/passports/issuer/` returns this installation's public key so others can pin it.

Publishing to the Hugging Face Hub adds `modelanvil-passport.json` next to the model card, without the instructions the base model was given or the address of a private provider.

## Private exchange (experimental)

Off unless `MODELANVIL_EXPERIMENTAL_EXCHANGE=1`. Projects in one organization share trained models with each other instead of retraining.

- **Share**: on a finished run's passport, "Share with your organization" (engineer role, from the project that trained it) creates an `ExchangeListing` with the passport frozen at that moment. Sharing again replaces the listing with a fresh passport; projects already using the model keep using it.
- **Browse**: Models > Organization lists every active listing in the organization with its signature check, headline score against the base model, measured speed, base model, dataset, generations, license warning and how many other projects use it.
- **Use**: "Use in this project" creates read-only `ProjectGrant`s on everything the model is made of, plus an `ExchangeAdoption` that records which grants it created (`grants`). That is the model version, its logical model and tokenizer, and, walking back through every model it was trained from (`exchange.model_files`, at most 12 generations): each committed manifest and every artifact it names (weights, adapters, the base weights an adapter sits on), each source training run and its selected checkpoint's files. The model then appears in that project's model list, chat and evaluation, and the project can train on top of it: the new run, its checkpoints and its model belong to the adopting project, and its passport's family tree runs back through the shared model.
- **Stop using** removes only the grants that adoption created and that no other adoption in the project still needs (two models trained from the same base share its files). Grants an admin made by hand are never touched. Models already trained on top keep their own weights, but can no longer load the shared base where they need it.
- **Borrowed parts**: a project can only pass on what it owns. A model built on files from a third project (for example, trained on top of a model this project adopted) cannot be shared from here; `share` refuses with a reason. Organization-wide parts need no grant.
- **Stop sharing**: only the owning project can withdraw a listing. Projects that already use the model keep their access.
- Every share, withdraw, use and stop is audited (`exchange.*`).

API: `GET /api/v1/exchange/` (`{enabled, listings}`; `?q=` filters by name or summary), `POST /api/v1/exchange/listings/` `{training_run, summary?}`, `GET /api/v1/exchange/listings/{id}/` (with the full passport), `POST /api/v1/exchange/listings/{id}/{adopt|release|withdraw}/`.

Tests: `modelanvil/api/test_exchange.py` (grants, release bookkeeping) and `modelanvil/runners/training/test_exchange_training.py` (real CPU training in one project, then chat and training on top of it in another, then release).

## Public models with re-checked scores (experimental)

Off unless `MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=1` together with `MODELANVIL_EXPERIMENTAL_EXCHANGE=1`. A model shared in the organization can also be published to anyone who can reach this server, and every score it claims is re-run by ModelAnvil before it counts.

- **Publish**: on the shared model's card under Models > Organization, "Publish publicly" (manager role, from the project that shared it) explains what becomes visible, then stores a public copy of the frozen passport (`passport.public_copy`): failure cases, examples, cost and the instructions and case texts of the build test are left out, and so is the address of a private provider of a teacher model (`known_failure_count` says how many failure cases the private passport lists), `audience` is `public`, and it is signed again. Project and organization names are never shown.
- **Re-checked scores**: publishing creates one `ScoreCheck` per evaluation in the passport and re-runs it: a new `EvaluationRun` on the same frozen suite version, candidate and baseline (`protocol_ref.score_check_of` names the original). Queued evaluations go back to the pool and evaluation budget the original used; small CPU models that were scored in-process are scored again in-process at once. When the re-run finishes, each claimed metric is compared with the re-run's: equal within 0.01 (scores between 0 and 1) or 1% counts as reproduced, otherwise the check says the score differs. A score whose evaluation is gone, has no numbers, ran outside a queued evaluation, or whose pool, budget or worker is unavailable is marked as one that cannot be re-run here, with the reason.
- **Freshness**: a reproduced score counts for 30 days (`public_models.FRESH_DAYS`), then shows as needing a new check. `manage.py recheck_public_scores` (daily from cron) settles finished re-runs and re-runs stale ones. "Check scores again" re-runs them on demand.
- **Verdict** per model: `checked` (every score reproduced and fresh), `partly_checked`, `checking`, `differs` (any score did not reproduce) or `unchecked`.
- Sharing again replaces the listing; a public model stays public with the fresh passport and new checks. Stopping sharing or "Make private" takes it off the public list.
- Public reads need no sign-in: `GET /api/v1/public/models/` (newest first, at most 100, with this server's signing key) and `GET /api/v1/public/models/{id}/` (with the public passport; `?as=markdown` gives the model card with a "Score checks" table). Owner actions: `POST /api/v1/exchange/public/{id}/{publish|unpublish|recheck}/`. Publish and unpublish are audited (`exchange.publish`, `exchange.unpublish`).

Tests: `modelanvil/runners/training/test_public_models.py` (really trained CPU model: reproduced, a passport that claims too much, stale checks and the daily command, roles, re-share, withdraw, flag off).

