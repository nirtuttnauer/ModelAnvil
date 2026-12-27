# ModelAnvil

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/public/brand/modelanvil-logo-reversed.svg">
  <source media="(prefers-color-scheme: light)" srcset="web/public/brand/modelanvil-logo.svg">
  <img src="web/public/brand/modelanvil-logo.svg" alt="ModelAnvil logo" width="420">
</picture>

[![CI](https://github.com/nirtuttnauer/ModelAnvil/actions/workflows/ci.yml/badge.svg)](https://github.com/nirtuttnauer/ModelAnvil/actions/workflows/ci.yml) [![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

A self-hosted workspace for dataset preparation, team labeling, and bounded model post-training and evaluation. A Django API records the data, runs, permissions and artifacts; a React app lets you inspect and operate those workflows.

ModelAnvil is a work in progress. Several local execution paths run real computations, while other screens and domain tests use explicit fixtures. Execution evidence, model quality, hardware support and production readiness are separate questions. The [capability ledger](docs/engineering/capability-ledger.md) is the human-readable support page. Capability levels and their evidence come from [supported-capabilities.json](docs/engineering/supported-capabilities.json). The [capability audit](docs/engineering/capability-evidence.md) and [status ledger](docs/engineering/status.md) keep their historical reviews.

See the [supported capability baseline](docs/engineering/supported-capabilities.md) for operation-specific notes and limits. Overview exposes local workflow measurements; Evaluation records explicit accept/reject decisions after verified candidate/baseline comparisons. These measurements stay in the installation and exclude prompts and credentials.

The [main integration inventory](docs/engineering/integration-inventory.md) maps all local/remote refs, retained checkouts, original uncommitted scopes and their merged deliveries or remaining holds. Current [MPS FP32 full-SFT/LoRA evidence](docs/engineering/verification/task40-current-mps-2026-10-23/report.md) covers a bounded three-step correctness/recovery check. Other GPU/runtime profiles retain separate qualification gates.

[Try it](#who-it-is-for-and-how-to-try-it) · [Start locally](#local-development) · [Current capabilities](#current-capabilities) · [Architecture](#architecture) · [Checks](#checks) · [Limits and work in progress](#limits-and-work-in-progress) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## Who it is for and how to try it

ModelAnvil is built for a small team that wants to fine-tune and evaluate a small open-weight model on its own computer, and keep a record of what ran. On one machine, with no cloud account, it can:

- prepare a versioned dataset from your own files (integrated execution);
- train SmolLM2-135M for a few steps on CPU, or with the pinned profiles on an Apple GPU, which has three-step checks on one Mac (integrated execution);
- evaluate a candidate against its base model and record an accept or reject decision (integrated execution);
- export the trained weights and load them in a separate process (integrated execution).

NVIDIA CUDA, AMD ROCm and Intel XPU training profiles are configuration only: the code paths exist, but no training run on those devices is recorded. The level in each [Current capabilities](#current-capabilities) row links its evidence. The retrieval numbers below are small correctness checks shown next to a random-vector baseline, not a benchmark.

To try it, follow [Bounded CPU SmolLM2 checkout](#bounded-cpu-smollm2-checkout). `scripts/golden_path.sh <sha>` clones a pinned commit, runs only the README install commands, trains 3 CPU steps and loads the export in two separate processes. It needs Python 3.12, about 2 GB of free memory and a network connection for the pinned model download. If you run it, please tell us how it went with the [golden path feedback form](https://github.com/nirtuttnauer/ModelAnvil/issues/new?template=golden-path-feedback.md).

### Use it from Claude or a terminal

Claude Code, Claude desktop and other AI agents can run the whole loop through ModelAnvil's MCP server, and the `anvil` CLI (`pip install ./cli`) offers the same actions from a terminal. See [Use ModelAnvil from Claude](docs/claude.md).

### Desktop app

ModelAnvil also runs as a native app for macOS (Apple Silicon), Windows and Linux, with a tray icon, start at login and a private single-user workspace. The installer carries its own Python runtime, so nothing else needs installing. CI builds the installers; see [desktop/README.md](desktop/README.md) for how it works, how to build one, and what is not done yet (signing, updates, background training workers).

## Measured RAG reference

<!-- rag-results:start -->
Every number in this table is a **small correctness check** on a closed or authored CPU fixture, shown next to its baseline. MiniLM relevance sits next to the seeded random-vector control on the same 20 queries. Each answer-format result sits next to the unchanged `04916ee` result. Not a long-context, entailment, leaderboard or general quality result.

| Small correctness check | Baseline `04916ee` | `a6a7ab6` under `rag-answer-format-v1` | Scope |
| --- | --- | --- | --- |
| MiniLM relevance nDCG@5 | 1.0000 | 1.0000 | 20 judged queries; closed 200-document SciFact subset |
| Seeded random-vector nDCG@5 | 0.0215 | 0.0215 | 20 judged queries; closed 200-document SciFact subset |
| Strict SQL full-text AND nDCG@5 | 0.0000 | 0.0000 | 20 judged queries; closed 200-document SciFact subset |
| Generation conditions with accepted citations | 1/3 | 3/3 | No evidence / retrieved / human evidence; membership validation only |
| Known-unanswerable outcomes | 0 model abstentions, 1 policy abstentions, 1 format refusals | 0 model abstentions, 1 policy abstentions, 1 format refusals | 2 authored cases; separate from retrieval relevance |
| Known-unanswerable delivered false answers | 0 | 0 | Same 2 authored cases; an accepted citation on an unanswerable question |
| Start position code-only exact match | 0.0000 (0/6) | 0.0000 (0/6) | Code-only format required; descriptive middle-dip rule (middle below the start/end mean) not met at baseline, met now |
| Middle position code-only exact match | 0.0000 (0/6) | 0.0000 (0/6) | Code-only format required; descriptive middle-dip rule (middle below the start/end mean) not met at baseline, met now |
| End position code-only exact match | 0.0000 (0/6) | 1.0000 (6/6) | Code-only format required; descriptive middle-dip rule (middle below the start/end mean) not met at baseline, met now |

Baseline measurement: `04916ee723f894ab0b3cec50b2ccc43596bceae0` ([report](docs/engineering/verification/task73-end-to-end-2026-10-23/report.md)). Answer-format measurement: `a6a7ab64b82b250583d4b4cd5a1285e08d043441` under [rag-answer-format-v1](scripts/rag-answer-format-policy.json) ([report](docs/engineering/verification/anvil-019-2026-11-12/report.md)). Scoring, the v1 reproduction policy and every test are unchanged. This table is generated only from the two saved JSON reports.
<!-- rag-results:end -->

Read the new column with its [limits](docs/engineering/verification/anvil-019-2026-11-12/report.md#what-the-new-numbers-do-not-show). The 3/3 is source-membership validation of the citation format, not answer correctness: the accepted no-evidence answer gives an invented code. The 6/6 is only at the end position, where the fact is the last evidence item before the question. Start and middle stay at 0/6, so the middle-dip rule is met only because the end score rose.

<!-- rag-expanded-results:start -->
| Small correctness check (ANVIL-020), nDCG@5 | Development, 531 queries | Held-out, 300 BEIR SciFact test queries |
| --- | --- | --- |
| MiniLM relevance | 0.6507 | 0.6243 |
| Seeded random-vector baseline | 0.0000 | 0.0062 |
| SQL full-text baseline | 0.0132 | 0.0154 |

Full 5,183-document SciFact corpus in five production-limit shards; a small correctness check, not a benchmark. Thresholds were frozen from development in `44e7a9e` before the held-out run. The size awaits QA sign-off. [Report and limits](docs/engineering/verification/anvil-020-2026-11-12/report.md).
<!-- rag-expanded-results:end -->

## Current capabilities

<!-- capability-evidence:start -->
| Area | Implemented scope | Guide | Evidence |
| --- | --- | --- | --- |
| Dataset preparation | Source snapshots, canonical sample validation, verified artifacts, protected source groups, and versioned dataset publication | [Source import](docs/engineering/source-import.md), [Dataset Bank](docs/open-dataset-bank.md) | Integrated execution: [1](docs/engineering/verification/modelanvil-source-import-2026-10-12.json), [2](docs/engineering/verification/modelanvil-pdf-import-2026-10-12.json) |
| Team labeling | Reviewed snapshots plus an opt-in bounded CPU retraining/evaluation cycle, explicit advance/rollback and protected-suite gates; draft predictions remain imported | [Labeling workflow](docs/iterative-labeling.md), [actual cycle evidence](docs/engineering/verification/task10-labeling-2026-10-23/report.md) | Integrated execution: [1](docs/engineering/verification/task10-labeling-2026-10-23/execution.json), [2](docs/engineering/verification/task10-labeling-2026-10-23/browser-setup.json) |
| Post-training on CPU | Bounded CPU reference runtimes; committed checkpoints and candidate weight exports | [CPU runtime](docs/engineering/qualification-reports/text-finetuning-runtime.md) | Integrated execution: [1](docs/engineering/qualification-reports/task4-browser-run.json), [2](docs/engineering/verification/task15-cpu-pretrained-2026-10-23/actual-report.json), [3](docs/engineering/verification/task27-cpu-exports-2026-10-23/consumer-report.json) |
| Post-training on Apple GPU | Pinned SmolLM2 GPU training profiles on Apple MPS and MLX, checked for three steps on one Mac; committed checkpoints and candidate weight exports | [GPU setup](docs/engineering/smollm2-gpu-training.md), [Apple adapters](docs/engineering/native-apple-adapter-training.md) | Integrated execution: [1](docs/engineering/verification/task40-current-mps-2026-10-23/actual-report.json), [2](docs/engineering/verification/task77-gpu-recipes-2026-10-23/actual-report.json) |
| Post-training on CUDA, ROCm and XPU | Pinned SmolLM2 GPU training profiles; no training run on these devices is recorded | [GPU setup](docs/engineering/smollm2-gpu-training.md) | Configuration only |
| Evaluation and alignment | Versioned suites, actual bounded CPU character-model evaluation, and bounded character-model DPO, reward training, PPO and verifier-RL paths | [Backend/frontend support](docs/engineering/backend-frontend-support.md), [CPU alignment](docs/engineering/cpu-character-alignment.md) | Integrated execution: [1](docs/engineering/verification/anvil-021-cpu-character-eval/repeat-1.json), [2](docs/engineering/verification/task6-evaluation-2026-10-23/browser-checks.json), [3](docs/engineering/verification/task22-blind-preferences-2026-10-23/alignment-report.json), [4](modelanvil/runners/alignment/test_alignment_execution.py) |
| Document and recipe jobs | Actual text/PDF/DOCX/CSV parsers and durable recipe/specialist control-plane jobs; current OCR/layout model qualification remains open | [Specialists](docs/engineering/local-specialists.md), [Recipes and recovery](docs/engineering/resumable-pages-and-data-recipes.md) | Integrated execution: [1](docs/engineering/verification/modelanvil-source-import-2026-10-12.json), [2](docs/engineering/verification/task62-documents-2026-10-23/fixtures.json), [3](docs/engineering/verification/task21-cpu-recipes-2026-10-23/execution-report.json), [4](docs/engineering/verification/task62-current-documents-2026-10-23/actual-report.json), [5](docs/engineering/verification/issue-290-documents-2026-12-14/actual-report.json) |
| RAG, embeddings and context | Token-aware source chunks, actual pinned CPU embedding serving/builds/fine-tuning, SQL retrieval, local cited generation and measured context protocols | [Embedding indexes](docs/engineering/embedding-indexes.md), [SQL retrieval](docs/engineering/sql-retrieval.md), [grounded generation](docs/engineering/grounded-generation.md), [reproducible report](docs/engineering/verification/task73-end-to-end-2026-10-23/report.md) | Integrated execution: [1](docs/engineering/verification/task73-end-to-end-2026-10-23/actual-report.json), [2](docs/engineering/verification/task66-token-chunks-2026-10-23/browser.json), [3](docs/engineering/verification/task30-embedding-foundation-2026-10-23/browser-report.json), [4](docs/engineering/verification/task30-embedding-finetuning-2026-10-23/actual-runtime.json) |
| Control plane | Tenant identity/roles, private-team invitations, current project access, worker leases/fencing, artifact integrity and budget accounting | [Worker and artifact operations](docs/engineering/worker-operations.md) | Integrated execution: [1](docs/engineering/verification/task49-team-access-2026-10-23/browser.json), [2](docs/engineering/verification/p0-local/budget-browser.json), [3](docs/engineering/verification/p0-local/compute-browser.json), [4](docs/engineering/verification/p0-local/restore-drill.json) |

Each Evidence cell is generated from [supported-capabilities.json](docs/engineering/supported-capabilities.json), which pins every linked record by SHA-256. `python scripts/capability_labels.py --check-readme` fails when a row, level, record or cell disagrees.
<!-- capability-evidence:end -->

A labeling campaign can use the opt-in bounded reviewed-label CPU training/evaluation cycle. Closing a reviewed batch queues training; **Check cycle and advance** explicitly evaluates and records promotion/rejection before the next batch. Draft predictions remain imported. The broader [iterative-labeling specification](docs/iterative-labeling.md) retains its separate general-model goals and acceptance criteria.

The [developer and execution reference](docs/engineering/development-and-evidence.md) retains the detailed control-plane contracts, runtime evidence, Storybook coverage and integration-test procedures.

GPU detection does not establish that a device can run a particular recipe. The checked-in SmolLM2 pilot covers one Apple MPS environment; CUDA, ROCm, Intel XPU and other configurations need their own qualification. The native Apple adapter report also records a bounded candidate's quality failure. Training completion alone does not authorize production promotion.

## Guided fine-tuning

New users can create an account and use **Fine-tune → Model → Data Lab → Review → Train**. The guided path prepares pretrained SmolLM2-135M and its local execution resources automatically, accepts ordinary chat JSONL and prompt/response CSV, and provides progress, a trained-model download and a chat link.

The guided classification path adds **Evaluate against base** after training. It prepares the supported SmolLM2-1.7B Apple adapter, and provides a protected comparison, an explicit decision and a reviewed export. Its classification starter explains source groups and separate train/validation/test splits. The bounded 135M and CPU profiles remain available through their supported paths.

For the installation owner, start the API, managed training service and overnight build runner together with `.venv-gpu/bin/python manage.py run_local` in the installed GPU environment, then start the existing web development server. Users need only the browser. See the [guided local fine-tuning guide](docs/engineering/guided-fine-tuning.md) for setup, account behavior, supported input limits and verification.

## Local development

Use Python 3.12, Node.js 24 and npm to match CI. `.nvmrc` pins Node 24, so `nvm use` picks it up; Node 22's npm rejects the lockfile. `make setup` checks both versions before installing anything and reports an actionable error if either is wrong. It also finds an existing uv-managed Python 3.12 installation; `.python-version` lets uv and pyenv select the same interpreter automatically. Docker with Compose is optional for the local SQLite setup and required for the multi-service reference and container integration checks. Model execution needs the optional dependencies and hardware described by its runtime guide; installing the control plane does not provision a training worker or download model weights.

From a new checkout:

```sh
git clone https://github.com/nirtuttnauer/ModelAnvil.git
cd ModelAnvil
make setup
```

`make setup` runs these steps, which you can also run by hand:

```sh
make doctor
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements.dev.txt
make migrate
.venv/bin/python manage.py bootstrap_dev
make check
npm --prefix web ci
```

`bootstrap_dev` creates a local tenant, an admin user (`admin@modelanvil.local`, password `admin12345`), an empty project and a development API key for optional API-key connections. The guided browser flow starts with account creation instead. Run bootstrap only against a local development database; its shared defaults are deliberately insecure for public hosting. It does not create datasets, trained models or execution evidence. Use Storybook for populated demo screens.

Start the API in one terminal, from the repository root:

```sh
make run-api
```

In another terminal, also from the repository root:

```sh
make run-web
```

Open [localhost:5173](http://localhost:5173) and create an account, or sign in as the bootstrap admin. Vite proxies `/api` to the local Django server. The unauthenticated health endpoint is available while the API is running:

```sh
curl --fail http://127.0.0.1:8000/api/v1/health/
```

### Troubleshooting

- **Python 3.12 is missing**: run `uv python install 3.12` when uv is available, or install it with `brew install python@3.12` / `apt install python3.12-venv`. `make setup` discovers uv-managed interpreters; an explicit path also works with `make setup PYTHON3=/path/to/python3.12`.
- **Node.js 24 is missing**: run `nvm use` from the repository root, or install Node.js 24. `make setup` stops before dependency installation when the major version is wrong.
- **`npm ci` says the lockfile is out of sync, or warns `EBADENGINE`**: run `make doctor` to confirm both runtime versions, then retry `make setup`.
- **Port 8000 or 5173 is busy**: pass another port to `runserver`. Vite picks the next free port and prints it. The Vite proxy sends `/api` to `http://127.0.0.1:8000` unless you set `VITE_API_URL` to the API's address.
- **Start over with an empty database**: stop the API, delete `modelanvil.db` and `storage/artifacts/`, then run `make migrate` and `bootstrap_dev` again.

### Faster local GGUF inference

The GGUF engine from PyPI (`xllamacpp` in `requirements.inference.txt`) is a portable build. On x86 it uses AVX2 only, so on a CPU with AVX-512 or AMX it leaves about half the decode speed unused. `make engine-native` rebuilds it from source for the machine it runs on. It needs cmake and a C++ compiler, and takes about 10 minutes. `manage.py engine_check` tells you whether a rebuild would help, and the API logs the same advice the first time it loads a GGUF model. On a 4-core Xeon, SmolLM2-135M-Instruct Q8_0 streamed chat replies about 1.6x faster after the rebuild (about 106 to 175 tokens per second), and SmolLM2-360M about 2.1x faster (34 to 72). Prompt processing is also about 2x faster. The rebuilt engine rounds differently, so greedy replies can differ in wording. Quality is unchanged within noise: perplexity on the repo docs went from 47.16 to 47.29 and from 34.75 to 34.80 (KL divergence 0.003, the size of normal quantization noise).

### GGUF chat on the GPU

On a Mac, the GGUF engine from PyPI already includes Metal. Chat now runs GGUF models on the Apple GPU (`mps:0`) by default, with every layer and the KV cache on the GPU, and you can still pick `cpu` in the device menu. It shares the Apple GPU lease with MPS and MLX work, and it stays loaded between turns like a CPU model. On an Apple M5 Pro with SmolLM2 Instruct Q8_0:

| Model | Device | Prompt (t/s) | Time to first token, 1,375-token prompt | Streamed decode (t/s) |
|---|---|---|---|---|
| 135M | CPU (6 threads, the default) | 3,218 | 545 ms | 543 |
| 135M | Apple GPU | 22,426 | 56 ms | 274 |
| 360M | CPU (6 threads, the default) | 1,043 | 1,143 ms | 280 |
| 360M | Apple GPU | 9,813 | 108 ms | 186 |

The GPU reads prompts 7-10x faster, so replies start 7-10x sooner. For models this small it generates more slowly than the CPU, because each step is too small to keep the GPU busy, but still far faster than anyone reads. A 1B Q4_K_M model is also faster to generate on the GPU (about 300 vs 256 t/s). On the CPU, the default 6 threads (the performance cores) give the fastest decode; 12 threads read prompts about 1.5x faster but generate more slowly, and 16 or more are slower at everything.

On NVIDIA GPUs, build the engine with CUDA (`XLLAMACPP_BUILD_CUDA=1 make engine-native`) and set `MODELANVIL_EXPERIMENTAL_GGUF_GPU=1` to offer `cuda:N` for GGUF chat. This path is experimental until it has been benchmarked on real hardware. `manage.py engine_check` lists the GPUs the engine can use. The Apple GPU through Vulkan (`vulkan:0`) keeps its separate qualified server.

### Bounded CPU SmolLM2 checkout

`scripts/golden_path.sh <sha>` clones that 40-character commit into a temporary directory, runs only the install commands below, and trains 3 CPU LoRA steps on the pinned SmolLM2-135M base (`--steps` may be 1–10). The Apple MPS path is separate. This is a small execution check of a few optimizer updates, not a quality measurement. A failed or tampered model download exits non-zero and does not skip the training. The public snapshot is fetched only when `MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1`, with no Hub token.

<!-- golden-path-install:start -->
```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt -r requirements.gpu.txt
make migrate
.venv/bin/python manage.py bootstrap_dev
make check
```
<!-- golden-path-install:end -->

<!-- golden-path-train:start -->
```sh
MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false .venv/bin/python scripts/golden_path.py --train --steps 3
```
<!-- golden-path-train:end -->

### Development-only container

The root [Dockerfile](Dockerfile) is a development-only image. It installs the base requirements, applies migrations, runs `bootstrap_dev`, and serves the API with Django's `runserver` on `0.0.0.0`. Those defaults are for local development and are not a production deployment. Production uses [deploy/production/Dockerfile](deploy/production/Dockerfile). Self-hosting uses [deploy/selfhost/Dockerfile](deploy/selfhost/Dockerfile). Both of those stacks require real secrets.

SQLite is the local default. `DATABASE_ENGINE`, `DATABASE_NAME`, `DATABASE_USER`, `DATABASE_PASSWORD`, `DATABASE_HOST` and `DATABASE_PORT` select a PostgreSQL connection; `MODELANVIL_ARTIFACT_ROOT` selects local artifact storage. Configuration is read in [settings.py](modelanvil/settings.py). Keep credentials and private data out of source control.

### Explore the UI with fixtures

```sh
npm --prefix web run storybook
```

Open [localhost:6006](http://localhost:6006). Storybook uses the real components with synthetic API fixtures, including populated, empty, error, dark and mobile states. Its mock API resets between stories and is separate from the application backend. Story assertions verify UI behavior; their charts and outcomes are demo data. `npm --prefix web run build-storybook` builds the standalone demo.

For the Screens/States groups, action-story coverage, MSW behavior, axe checks and viewport tools, see [Storybook and browser verification](docs/engineering/development-and-evidence.md#storybook-and-browser-verification). For API-backed interactions and their current limits, see the [frontend workspace guide](docs/engineering/frontend-workspace.md).

## Architecture

The control plane includes tenant identity/RBAC, worker job protocol with lease fencing and reconciliation, a tenant-scoped RabbitMQ worker consumer, tenant-aware artifact and dataset metadata, source snapshots with canonical sample-envelope validation, runner/adapter registries, budget reservations/usage events, a React/Vite browser shell, and a local Compose reference.

```mermaid
flowchart LR
    Browser[React workspace] --> API[Django and DRF API]
    API --> DB[(SQLite locally / PostgreSQL in Compose)]
    API --> Artifacts[Filesystem or S3-compatible artifacts]
    DB --> Outbox[Transactional outbox publisher]
    Outbox --> Broker[RabbitMQ dispatch]
    Broker --> Worker[Trusted compatible worker]
    Worker -->|Claim, heartbeat, fenced result| API
    Worker -->|Verified inputs and outputs| Artifacts
```

The database owns workflow state. Broker notifications can be delivered more than once; workers still need a valid durable claim to publish results. A separate reconciler handles expired leases. Direct database polling and an outbound HTTP worker are also implemented; their credential, cancellation and transfer boundaries are documented in [worker operations](docs/engineering/worker-operations.md).

| Location | Responsibility |
| --- | --- |
| `modelanvil/api/` | REST contracts and workspace actions |
| `modelanvil/data/`, `modelanvil/annotation/` | Source preparation, recipes and human review |
| `modelanvil/runners/` | Runtime contracts, training, evaluation and inference |
| `modelanvil/jobs/`, `modelanvil/artifacts/`, `modelanvil/budgets/` | Durable execution, stored artifacts and accounting |
| `web/` | React app, API clients, Storybook and frontend tests |
| `web/src/components/` | UI components grouped by product area (see [component layout](web/src/components/README.md)); `shared/`, `shell/` and `primitives/` hold cross-feature building blocks |
| `web/src/pages/` | Route pages, page-local subcomponents (`chat/`) and page stylesheets (`styles/`) |
| `contracts/`, `docs/engineering/` | Schemas, implementation guides and dated evidence |

The [HTTP API reference](docs/api.md) covers authentication, pagination, the error envelope and an index of every route.

### Compose reference

```sh
docker compose -f compose.yaml up --build
```

This starts the development browser at `http://localhost:5173`, the API at `http://localhost:8000` and the SeaweedFS S3 endpoint at `http://localhost:8333`, alongside PostgreSQL, RabbitMQ, the outbox publisher and the lease reconciler. The database and object store use named volumes. `docker compose -f compose.yaml down` stops the stack; adding `-v` deletes its persisted volumes.

The first start makes private secrets for the database, the message broker, the file store and saved connections, and keeps them in a volume. An older stack gets them on its next start: saved connections are re-encrypted and nothing has to be entered again. The stack still uses a development sign-in and Django's development server. Keep it local. Its ports listen on `127.0.0.1` only. Setting `MODELANVIL_BIND_ADDRESS=0.0.0.0` exposes the stack to your network, together with its development sign-in and debug mode. With no email delivery configured, password reset never returns the code in the response. To get the code back in a local debug run, set `MODELANVIL_SHOW_RESET_CODE=1`. TLS, production secrets, backups and availability need an operator's deployment design. Managed S3 behavior and broader operational readiness remain unqualified.

### Worker and transfer reference

<a id="controlled-local-executor"></a>
<a id="worker-credentials"></a>
<a id="outbound-http-worker"></a>
<a id="result-egress-boundary"></a>
<a id="attempt-scoped-input-artifact-downloads"></a>
<a id="resumable-artifact-uploads"></a>

Read the preserved contracts for [local executors](docs/engineering/worker-operations.md#controlled-local-executor), [worker credentials](docs/engineering/worker-operations.md#worker-credentials), [outbound HTTP workers](docs/engineering/worker-operations.md#outbound-http-worker), [result-egress restrictions](docs/engineering/worker-operations.md#result-egress-boundary), [attempt-scoped downloads](docs/engineering/worker-operations.md#attempt-scoped-input-artifact-downloads), and [resumable uploads](docs/engineering/worker-operations.md#resumable-artifact-uploads).

## External compute and custom plugins

The [Runpod and custom plugin guide](docs/engineering/runpod-and-custom-plugins.md) covers REST v2 GPU discovery, tenant-scoped allocation/worker bootstrap, verified release, expiry reconciliation, and trusted operator-installed compute and task plugins. Configure provider accounts outside the browser and run `manage.py reconcile_compute --loop` for automatic expiry cleanup. The [provider TODO](docs/engineering/provider-integration-todo.md) tracks the remaining integrations and live qualification. Remote training runtimes and managed artifact transfer require their own qualification.


## Checks

From the repository root, with the Python environment installed:

```sh
make premerge
make check migration-check smoke
make test
npm --prefix web ci
npm --prefix web test
npm --prefix web run build
npm --prefix web run build-storybook
```

`make premerge` is the local pre-merge command. It requires Python 3.12 and Node.js 24 (`.nvmrc` and `web/package.json` `engines`). On any other Node version, including Node.js 20, it exits immediately and names the version it found. It then runs the backend suite with `--exclude-tag=pg`, `npm test`, the production build, the Storybook build, and `manage.py test --tag=pg` against Docker images `pgvector/pgvector:pg16` and `rabbitmq:4.1-alpine` (the same images as `.github/workflows/ci.yml`). A failure, skip, expected failure, or timeout exits non-zero. A clean run from an empty `git status` writes one ANVIL-002 record labeled `local`. The three jobs in `.github/workflows/ci.yml` stay as they are. Branch protection remains the repository owner's optional setting.

CI uses Python 3.12 and Node.js 24. It also checks fresh migrations/bootstrap and runs the backend suite against file-backed SQLite. To use a file-backed test database locally, set `DATABASE_TEST_NAME` to a separate temporary SQLite path before `make test`; Django manages that test database independently of your development data.

The optional `make test-broker-integration`, `make test-accounting-integration`, `make test-worker-integration` and `make test-dataset-integration` targets start isolated Docker projects and remove their test stacks and volumes. They check specific PostgreSQL, broker or HTTP paths. The [test-target reference](docs/engineering/development-and-evidence.md#automated-checks-and-integration-boundaries) preserves each target's precise coverage, including broker callbacks, worker HTTP paths and concurrent accounting. None substitutes for model-quality evaluation, managed-storage qualification or production operations testing. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Production deployment

The [production deployment runbook](deploy/production/README.md) covers the separate
Gunicorn, PostgreSQL and Caddy stack, explicit migrations, HTTPS verification,
backups and rollback. Run `make test-production` to build and exercise an isolated
HTTPS deployment, including authentication and restart persistence. The test
removes only its own containers and volumes. Hosted worker execution, account
invitations, billing and recovery qualification remain separate SaaS milestones.

## Limits and work in progress

- Runtime contracts impose model, input, sequence, step and memory limits. The supported local profiles and their measured envelopes are narrower than the full product plan.
- Some domain workflows, quantization paths and evaluation fallbacks use simulation. Read the recorded execution origin before interpreting a result.
- Automatic label-review/retraining cycles, broad GPU qualification, distributed allocation, managed-S3 qualification and a complete private-worker gateway remain open work.
- Production qualification and live promotion remain unavailable through unverified execution paths. Operator-installed executor code is trusted code; the worker protocol does not sandbox it.

The [catalog additions (#10)](https://github.com/nirtuttnauer/ModelAnvil/pull/10), [guided training and reviewed releases (#11)](https://github.com/nirtuttnauer/ModelAnvil/pull/11), and [production packaging (#12)](https://github.com/nirtuttnauer/ModelAnvil/pull/12) were integrated into `main` on 21 October 2026. Their guides record the supported paths and remaining qualification limits.

<a id="planning-documents"></a>

The [engineering planning pack](docs/engineering/README.md) and [implementation plan](docs/engineering/implementation-plan.md) describe proposed scope. Use the capability guides and dated evidence for implemented behavior. [Open issues](https://github.com/nirtuttnauer/ModelAnvil/issues) and [pull requests](https://github.com/nirtuttnauer/ModelAnvil/pulls) track ongoing work.

## License and contributions

ModelAnvil is released under the [Apache License 2.0](LICENSE); see [NOTICE](NOTICE). Model weights, datasets and third-party packages retain their own licenses. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks, pull request guidance and how releases are cut, and [CHANGELOG.md](CHANGELOG.md) for what changed in each version.

Found a security problem? [Report it privately](SECURITY.md).
