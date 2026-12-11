# Model passport

A model passport is a signed JSON card (`schema: modelanvil.passport/v1`) for one finished training run. It is built only from records ModelAnvil already keeps; nothing is typed in by hand.

## What it holds

| Field | Source |
|---|---|
| `model`, `base_model` | The run's output and base model versions (name, version, parameters, architecture, license, Hub repo) |
| `lineage` | This model and every model it was trained from, newest first, until an imported or registered model (at most 12 steps) |
| `data` | The dataset revision, its source snapshots or mixed revisions, and any license recorded on them. `licenses_declared` is false when any source has none |
| `training` | Method, runtime, device backend and name, steps, learning rate, verdict, best step, losses, duration, cost |
| `evaluations` | Up to 10 completed evaluation runs of the output model, with baseline metrics when frozen together |
| `device_benchmarks` | Measured only: training throughput on the device that trained it, and p50/p95 latency and tokens/s from completed chat requests served here |
| `known_failures` | Up to 5 failed cases of the latest evaluation. Prompts and answers only with `?examples=1` |

Host keys, device UUIDs and worker ids are never included.

## Signing

The body (everything except `digest` and `signature`) is serialised as canonical JSON (sorted keys, no spaces, UTF-8), hashed with SHA-256 and signed with Ed25519. The key comes from `MODELANVIL_PASSPORT_SIGNING_KEY` (base64 of a 32-byte seed) or, when unset, is derived from `DJANGO_SECRET_KEY` with HKDF, so it is stable without a database row. Rotating either changes the key id; old passports still verify as unchanged but no longer count as issued here.

## API

- `GET /api/v1/training-runs/{run_id}/passport/` returns the passport. `?as=markdown` returns a README-style model card, `?download=1` adds a file name, `?examples=1` adds failed prompts and answers. Unfinished runs answer 409 with a reason. Downloads and exports with examples are audited (`model.passport_export`).
- `POST /api/v1/passports/verify/` takes a passport (or `{"passport": ...}`) and answers `valid`, `digest_matches`, `signature_valid`, `issued_here` and a reason.
- `GET /api/v1/passports/issuer/` returns this installation's public key so others can pin it.

Publishing to the Hugging Face Hub adds `modelanvil-passport.json` next to the model card.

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
