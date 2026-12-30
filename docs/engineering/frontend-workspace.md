# Current evidence notice

11 October 2026: the frontend supports real pinned worker training, bounded CPU character evaluation, document ingestion/retrieval, saved context compilation, durable data/annotation/job workflows and artifact-backed SPDX/export. Alignment optimization and production promotion remain unavailable. See the [backend support report](backend-frontend-support.md) and [capability evidence audit](capability-evidence.md).

# Frontend workspace

The React workspace runs through the existing Compose `web` service at
`http://localhost:5173`. Vite proxies `/api/v1/` to the API container.

Navigation uses hash routes such as `#workflows` and `#context-lab`, so reload
and browser back/forward retain the selected area. The header's Connect action
applies the edited key; Refresh reloads the current area's data and the health
probe without discarding form drafts. Changing the applied key resets the area's
state. The existing local development key behavior is retained.

## Everyday tasks and where every page lives

The menu holds six pages. Each everyday task starts within two choices from Home.

| Task | From Home |
|---|---|
| Build a model | "Build a model" |
| Add examples | "Add examples" or Data |
| Label with the team | Label |
| Try a model | "Try a model" or Playground |
| Fix mistakes | "Fix mistakes" or Inbox |
| See how a build went | the next step, or Models |
| Use a model in an app | Models, then the model: "Use it in an app" |
| Go back to an earlier version | Models, then the model: "Change the live version" |

Every page kept its address when the menu became short, so an old link opens
the same page as before.

| Page | Address | Place |
|---|---|---|
| Home (was Overview) | `#overview` | Main menu |
| Models | `#models` | Main menu |
| Data (was Data Lab) | `#datasets` | Main menu |
| Label | `#label`, `#label/{room}/{item number}` | Main menu |
| Playground | `#chat` | Main menu |
| Inbox (was Failure inbox) | `#inbox` | Main menu |
| Get started | `#get-started` | Home and search |
| Fine-tune | `#training` | Advanced, Train and compare |
| Evaluate | `#evaluation` | Advanced, Train and compare |
| Release gate | `#releases` | Advanced, Train and compare |
| Alignment, Audio, Specialists | `#alignment`, `#audio`, `#specialists` | Advanced, Train and compare |
| Annotation, Dataset Bank, Recipes | `#annotation`, `#dataset-bank`, `#recipes` | Advanced, Data tools |
| RAG, Context Lab | `#rag`, `#context-lab` | Advanced, Context |
| Workflows, Logs & metrics, Infrastructure, Budgets, Audit log, Plugins | `#workflows`, `#observability`, `#infrastructure`, `#budgets`, `#audit`, `#plugins` | Advanced, Operations |
| Run details | `#runs/{kind}/{id}` | Linked; marks Fine-tune, Evaluate or Workflows, or Models while those are hidden |
| Resource details | `#resources/{kind}/{id}` | Linked; marks Models or Data |

A reviewer's menu is Home, Models, Label and Annotation, with Evaluate and Release gate
under Advanced. A viewer's is Home, Models and Label, with Evaluate, Release gate and
Annotation under Advanced. `web/src/app/navigation.ts` is the one list, and
`web/e2e/navigation.spec.ts` opens every address as every role.

### One word for each idea

Home, Models, Data, Label, Playground, Inbox, the model page and the guide use the words
below, in every language. Exact technical terms stay on the Advanced pages and in
closed "Technical details", where the person who needs them looks for them.

| Idea | English | Hebrew | Spanish | German | Not on the main pages |
|---|---|---|---|---|---|
| What someone makes and uses | model | מודל | modelo | Modell | artifact, checkpoint, adapter |
| One finished try at that model | version | גרסה | versión | Version | candidate, revision |
| What a model learns from | examples, example set | דוגמאות, אוסף דוגמאות | ejemplos, conjunto de ejemplos | Beispiele, Beispielsammlung | dataset, corpus, record |
| How we know if it is good | test | מבחן | prueba | Test | evaluation, suite, benchmark run |
| Apps get this version now | live | פעיל | en uso | live | deployed, serving, released |
| All the work from a request to a tested version | build | בנייה | construcción | Build | pipeline, job |
| The part of a build where a model learns | training | אימון | entrenamiento | Training | fine-tuning, training run |

Two pairs are easy to mix up:

- A **build** writes or splits the examples, trains, tests and can put the version
  live. **Training** is one step of it. A *training run* is the record of that step,
  and belongs to the Advanced Fine-tune page.
- A **test** is the set of questions a model has not seen, with the right answers. An
  *evaluation* is the record of one model answering one, and belongs to the Advanced
  Evaluate page.

A main page never asks for a worker pool, a tokenizer, a budget, a suite or an ID.
ModelAnvil uses the prepared one, and "Technical details" shows or changes it.

The words change on screen only. API fields, saved links and message keys keep their
names, so `data.datasets` reads "Your examples" and `#datasets` still opens Data.

`web/tests/main-page-words.test.mjs` follows the imports of the main pages and fails
on an avoided word in any of the four languages. When a word is right after all, add
its key to `ALLOWED` with the reason. A key that no longer needs its exception fails
too.

### The guide to a first model

`#get-started` is the one guide, and Home shows its current step as the one main
action until a build has started. Both read `useGuide`
(`web/src/components/overview/useGuide.ts`), which asks the server for the
computer, the chat models and the builds, so a refresh, a restart or another
browser shows the same step. This browser keeps one thing: that someone hid the
guide on Home. `guideState` in `web/src/api/first-run.ts` holds the rules.

| State | Known from | Main action | Another way |
|---|---|---|---|
| No runtime | training is not available here | start the service (web) or install training (app) | write the plan meanwhile, or skip |
| No model | no chat model here and none connected | set up the recommended model | go on without it with your own examples, another model, or skip |
| No build | nothing was built yet | choose an example, a file or a description, then start the build | skip |
| Waiting | a build needs its test checked | check the test | build another model, or close |
| Running | a build is queued or running | follow the build; the guide says when to come back | build another model, chat, or close |
| Stopped | the last build failed | see what happened | build another model, or close |
| Finished | a build is done | see the result | build another model, or close |

The guide ends when a build has started. Cancelled builds do not count. With
several builds, one that waits for a person comes first, then one that runs, then
the one that ended last. `#get-started?new=1` opens the start of another
build whatever was built before, and every "Build a model" button leads there.
The three ways to start share one form (`DescribeModel` with `onStarted`), one
plan and one start button. A chat with a model is offered but never required.

### Advanced tools

`GET` and `PATCH /api/v1/accounts/preferences/` keep the choice on the account.
An API key belongs to a program, so there the browser keeps it. The field is
empty for accounts from before the choice; the app settles it once, on the first
visit: shown when the audit log has a change made with an Advanced tool (a
training run of a build does not count) or this browser remembers opening one,
otherwise hidden. While hidden, the tools are absent from the menu, search and
Home. Search names the hidden pages it matched and offers to show them. A direct
link opens the page with a notice and does not change the choice.

## Data that several parts of the app show

Something that more than one part of the app shows has one copy in the browser,
so it is asked for once. `web/src/api/shared-reads.ts` lists what is shared, and
`web/src/api/shared-data.ts` holds the rules. The store is TanStack Query.

```tsx
const { data: builds = [], error, isPending } = useShared(buildsRead(token));
```

- **Add a read** to `shared-reads.ts` when a second part needs the same thing. Do
  not write another effect with a timer.
- **Pace:** pass `refetchInterval`. The fastest part on screen sets the pace for
  all of them, and it stops while the browser tab is hidden. Return `false` when
  there is nothing to wait for.
- **Projects and sign-ins** never share a copy. The project is part of the key,
  and signing out forgets everything.
- **After a save** through `apiRequest`, what opens next reads again. What is on
  screen stays until its next reading, so a part that must change at once calls
  `refetch()` or `sharedData.setQueryData()`.
- **Refresh, another project and a teammate's change** read everything on screen
  again. A part that uses shared reads needs no `refreshKey`.
- **Tests:** stories start with an empty store (`.storybook/preview.tsx`).
  `web/e2e/shared-data.spec.ts` fails when Home asks for the same thing twice.

Home looks at the setup of the computer every 15 seconds and Get started every 3.
The header's figures of the computer refresh every 15 seconds, and every 5 while
their panel is open.

## Available interactions

- Home (`#overview`) shows one next step, four everyday actions, and active work
  and results when there are any.
- Workflows creates durable jobs with a discovered tenant worker pool, JSON payload, slots,
  accelerator, priority, and an enabled budget policy when required. Creation
  uses a stable idempotency key for retries of the same submission. Search and
  state filters operate on loaded rows and are written to the address, so a
  reload or browser back/forward restores them. Load more follows cursor
  parameters on the fixed local endpoint. Inline details show observed and
  desired state separately, payload, requirements, and attempts in the loaded
  history page. Cancellation submits the existing API action and displays its
  returned state.
- Every job, training run and evaluation row links to a durable run URL of the
  form `#runs/{job|training|evaluation}/{id}`, rendered by one run-detail view.
  That view reads the read-only `/api/v1/run-details/{kind}/{id}/` projection
  and its cursor-paged `/attempts/` history, which joins the durable job,
  worker attempts, pinned inputs, checkpoints, recorded metrics, budget
  reservations/usage, linked dataset/model/evaluation records and the recorded
  evidence level. The projection is built from stored rows only; it does not
  execute, resume or replay work. Polling is bounded (5s, backing off to 30s on
  failure, paused in background tabs, stopped on terminal state) and shows the
  time of the last successful update and any interrupted connection while
  keeping the selected run and the private recovery-note draft. Observed state,
  desired action, worker acknowledgement and job ownership (`held`, `released`,
  `lost`, `unknown`) are reported separately. Cancellation stays visibly
  requested until the backend acknowledges it, and uses the existing
  cancel actions. The view reports why a resume or retry is blocked —
  caller role, checkpoint validity against the pinned runtime contract and the
  training cursor, and budget reservation state — but offers no retry control:
  no API re-reserves budget and re-queues a job, and the accounting ledger
  refuses a second charge per job, so recovery remains the operator path
  (lease reconciliation, then a new run from the same pinned inputs).
- Annotation supports campaign setup (classification, text responses, preferences,
  and structured JSON labels), immutable schema and guidelines per campaign,
  declared protected audit IDs, bounded JSON source-batch imports, manual labels
  and imported model predictions pinned to a registered version, accept/correct/
  reject/skip decisions, review history, optimistic revision conflicts, pause/
  resume, complete-review closure, and immutable cumulative snapshot JSON export.
  Review identity comes from the authenticated principal. Closed batches cannot
  be changed through the API. Rejected/skipped labels are excluded. Identical
  imported input fields and previously used IDs cannot enter another cycle.
  Sample IDs declared as audit and samples explicitly marked protected or with
  recognized evaluation splits are rejected. This is not a source-group-aware
  reservation of all external protected datasets.
- Evaluation supports pinned-suite/candidate/baseline configuration, recorded
  slice metrics and uncertainty, case-level outputs/failures, and cursor loading.
  Suite registration saves validated immutable cases. Creating an evaluation leaves it
  pending; Execute CPU evaluation performs actual bounded character inference against
  committed, checksum-verified candidate and optional baseline artifacts.
- Alignment supports pending DPO/reward-model/PPO-RLHF/verifier-RL configurations,
  tenant-scoped model selections, separate training/validation manifest digests,
  hyperparameters, verifier specification, and recorded progress/metrics. This
  does not dispatch an executor or prove disjointness from digests alone.
- Infrastructure exposes tenant pool IDs, worker status/heartbeat/capabilities,
  and runner manifests. It never exposes worker credentials. Inventory is
  read-only; registration status alone is not a live health guarantee.
- Models supports registration, search, cursor loading, and completed evaluation
  metrics from the loaded run page, including recorded slices and uncertainty.
- Training selects tokenizer and model versions explicitly, preserves seed zero,
  configures total steps, and creates a pending run. Registry responses expose
  read-only integer `id` fields for these foreign keys; business UUIDs still
  identify resource URLs. The API validates training inputs in tenant scope.
  Existing runs show progress, loss, pinned inputs, and checkpoints.
- RAG imports pasted/local text into source revisions and builds immutable lexical
  index snapshots. Queries return real scores, spans, source IDs and content hashes.
  No external URI fetches, generated answers or embedding projections are added.
- Context Lab saves a recipe and ordered blocks atomically, then compiles immutable
  versions. JSON properties override saved block content; output includes exact prompt
  text, wrapper-inclusive token estimates, per-block allocations, omissions and
  content-cap truncation. Compilation does not execute model inference.
- Releases reads SPDX inventory, saves a protected SPDX artifact, and exports actual
  committed CPU weight bundles when available. Metadata-only candidates retain an
  explicitly unverified preview. Endpoint badges distinguish a recorded deployment from an empty
  endpoint. Creating an endpoint does not deploy a model.
- Audit lists tenant events, filters loaded rows, loads cursor pages, and expands
  recorded details.
- Dataset Bank admits budget before upstream access, downloads qualified source
  bytes through registered workers, verifies hashes, prepares and publishes revisions.
  Cancellation/resume retain consumed-record accounting and project scope. Datasets
  also retains its upload/preparation flow. Budget summaries separate units/currencies
  and preserve unpriced costs as unknown.

Training, RAG indexes, context recipes, and releases currently load the first
registry page. Worker registration/execution retains its operator entry point.
Document indexing and recipe block creation have browser authoring controls;
production deployment promotion and rollback remain gated.

## Planned surfaces still missing

Backend fixture tests and domain methods are not proof of a completed UI journey.
The following planned features remain incomplete:

- Automatic labeling inference, retraining, held-out qualification, promotion,
  rollback, source-pool selection, source-group reservations, review escalation,
  and adjudication. The UI explicitly identifies the executor gap. It does not
  call the heuristic drafter or registry-only candidate creator as real ML.
- Dedicated graphical span/rubric editors and blind randomized preference review.
  Structured JSON and explicit A/B/tie/abstain review are available.
- Organization/team/project/permission administration, storage and integration
  setup, extension installation, and full artifact/lineage navigation.
- Synthetic generation, sweep orchestration, embedding projection, model-driven
  context experiments, and production release gate/promotion/rollback flows.
- A resume/retry control in the run-detail view. The view evaluates the
  recorded blockers (role, verified checkpoint compatibility, budget state) and
  reports them, but no write path re-reserves budget and re-queues a job, so
  recovery is still an operator action. Prior attempts, checkpoints and usage
  events are append-only and stay readable in every case.

The campaign budget ceiling records configuration intent. Manual review does not
reserve executor spend; automated execution must integrate real budget policy
reservations before it is exposed as an actionable stage.

## Verification

From `web`, run `npm test` for the shared API client, dataset client, shell, and
OpenAPI checks. These tests need the repository's `contracts` directory, which
the current web-only Compose bind mount does not include. Run them from the host
checkout. `docker compose exec -T web npm run build` checks TypeScript and builds
the Docker-served frontend.

Targeted backend regression checks:

```sh
.venv/bin/python manage.py test \
  modelanvil.api.test_annotation \
  modelanvil.api.test_expanded_apis \
  modelanvil.api.test_registries \
  modelanvil.api.test_run_detail \
  modelanvil.api.test_workers \
  modelanvil.context_lab --noinput
```

Codex browser checks cover navigation/reload, job creation, model metrics,
training selectors, empty retrieval indexes, saved context compilation, live
SPDX reports, audit filtering, and the responsive shell. Queued cancellation and accepted running cancellation are covered by isolated
API tests, including release of budget reservations and worker acknowledgement.
The run-detail view is covered by `modelanvil.api.test_run_detail` (tenant
isolation, observed/desired separation, unknown and lost ownership, blocked
resume reasons, and cursor paging of long attempt histories) and by
`web/tests/run-detail.test.mjs` (deep-link round-trip, shell mounting, bounded
polling, no invented resume endpoint, narrow-width layout). These are fixture
and seam checks; no browser pilot has confirmed the run-detail journey.


Labeling browser verification uses a separate temporary SQLite database and local
API/Vite servers for sample creation, review, closure and download, so it does not
create campaigns in the Docker tenant. The Docker-served navigation, campaign
setup, evaluation details, alignment setup, and worker inventory are verified in
Codex browser. Annotation/API tests also run in the Docker API's separate
PostgreSQL test database to exercise transactional locking.

## Workspace design

The browser applies the [design brief](design-brief.md) through
`web/src/design-system/`: `tokens.css` is generated from
`design/figcraft/variables.json` (`npm run tokens:sync`; the build fails when it
is stale), `semantic.css` derives the aliases pages use, `base.css` resets
elements, and `primitives.css` styles every shared component through `data-ui`
attributes. `web/src/app.css` holds the shell. The sheets are cascade layers
(`tokens, base, primitives, shell, pages`), so import order never changes a
result. Page stylesheets contain layout only; `web/tests/css-policy.test.mjs`
rejects element selectors, primitive overrides, `!important` and color literals
in them. Light is the default theme; Light, Dark and System persist locally. The
`web/src/design-system/README.md` lists the primitives and the type, spacing and
nesting rules.

The rail is a light surface 240 px wide. The Workspace group (Overview, Datasets,
Models, Training, Evaluation, Chat) is always visible; Data, Develop, Context &
release and Operations sit behind an "Advanced workspace" disclosure that opens on
its own pages. The header carries four controls: the organization name with the
project select, "Go to…" page search, Active jobs, and a settings menu holding
appearance, organization switching (verified connections from this browser
session, plus "Connect organization…"), refresh, connection or sign-out, API
status and build identity. The shell renders the single page title; pages render
sections, not titles. Under 1024 px the rail becomes a menu and inspectors become
drawers; under 768 px forms are one column and controls grow to 44 px.

Pages follow three patterns. List pages (Workflows, Audit, Infrastructure,
Budgets, Releases, Models, Dataset Bank) are a searchable table with one primary
action that opens a dialog, an inspector for the selected row, and charts folded
into an "Insights" disclosure. Form-first pages (Datasets, Recipes, Context Lab,
RAG, Specialists, Evaluation, Alignment) open with the form that is the page's
job and fold execution settings and raw records away. Detail pages (Run Detail,
Resource Detail) show a status header, a fact list and folded sections for
attempts, checkpoints, metrics, evidence and links. Overview leads with the next
step in the fine-tuning journey, then setup gaps, active work, latest results and
usage. Training is wizard-first with an advanced form behind one toggle. Chat
shows a toolbar, two settings disclosures and a sticky composer.

Vocabulary is one term per concept in sentence case: training run, job, model,
model version, dataset version, examples, training method, training plan,
compute, budget and preflight. Status badges carry an icon and a humanized label
from `web/src/api/status.ts`. Identifiers stay out of tables and live in the
inspector as copyable values.

Validation covers the TypeScript and production builds, the node test suite, the
Storybook build and the browser suite (every screen and action story checks its
heading, demo requests, alerts and axe at error level). `npm run screenshots`
captures every screen story at 1440 and 768 px in both themes for review.
Advanced builders, full lineage, project switching and release gates retain the
limitations documented above.

## Storybook data comes from real runs

The Storybook workspace (and the page gallery rendered from it) shows recorded
data, not invented numbers. `web/src/stories/recorded-data.ts` is generated by
`scripts/capture_story_fixtures.py`, which runs a real install in a temporary
`MODELANVIL_HOME` through the API: it publishes two library datasets, trains a
240-step CPU character model on a real worker, cancels a second launch, scores
held-out questions, drafts a release, sends five chat completions, installs three
bundled plugins and then records every response the screens read, including the
in-app logs and inference metrics. It also extracts measured results from the
reports in `docs/engineering/verification` (SmolLM2 and Qwen3 runs on a Mac:
library policy answers, MLX benchmark, DPO steps, guided classification, the
tool trace and the blind vote) and stores a SHA-256 of each source report, which
`web/tests/storybook-ml.test.mjs` checks against the files.

Regenerate it after an API or schema change with
`.venv/bin/python scripts/capture_story_fixtures.py` (about 10 seconds). Storybook
actions that would start real work (launching training, executing an alignment
run) replay recorded steps and are labelled as previews. Component stories that
show one specific UI state, such as a failed request or a retry, still build
that state in the story itself.
