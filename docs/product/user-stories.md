# ModelAnvil user stories

ModelAnvil helps a person or a small team train a small language model (SLM) on their own examples, on their own computer, and test honestly whether it got better before they ship it. This file lists what the product does today as user stories, grouped by area, each with acceptance criteria that can be checked in the running app.

**Scope.** Every story describes behaviour on `main` (last reviewed at `3406b90`, 8 December 2026). Stories marked **Experimental** sit behind an environment flag that is off by default. Stories marked **Limit** call out a deliberate boundary. When a feature lands, changes or is removed, update its story in the same pull request.

**Where.** Each story names the page where it lives, as the app's hash route (for example `#training`). A screenshot gallery or an end-to-end test can link to a story by its ID, such as `FT-04`.

## Roles

| Role | Who they are |
| --- | --- |
| Newcomer | Someone opening ModelAnvil for the first time, often without ML experience |
| Model builder | The main user: picks a base model, prepares examples, fine-tunes and iterates |
| Data curator | Prepares, cleans, mixes and labels datasets |
| Reviewer | Inspects evidence, labels samples and records accept or reject decisions, without setup rights |
| Release owner | Decides which model ships and produces the release bundle |
| App developer | Calls a trained model from their own application |
| Workspace admin | Owns the installation or organization: people, privacy, plugins, budgets, compute |
| Operator | Keeps workers, queues and logs healthy |
| Plugin author | Extends ModelAnvil with tools, recipes, metrics, presets and panels |
| Agent user | Lets an AI agent drive ModelAnvil, or gives chat models outside tools |

## Contents

1. [First run](#1-first-run)
2. [Workspace and navigation](#2-workspace-and-navigation)
3. [Data](#3-data)
4. [Fine-tune](#4-fine-tune)
5. [Run report](#5-run-report)
6. [Evaluate](#6-evaluate)
7. [Release gate](#7-release-gate)
8. [Models and hub](#8-models-and-hub)
9. [Playground](#9-playground)
10. [Deploy and connect apps](#10-deploy-and-connect-apps)
11. [Labeling and alignment](#11-labeling-and-alignment)
12. [Retrieval and context](#12-retrieval-and-context)
13. [Plugins](#13-plugins)
14. [MCP and agent access](#14-mcp-and-agent-access)
15. [Observability](#15-observability)
16. [Operations: workers, budgets and audit](#16-operations-workers-budgets-and-audit)
17. [Desktop app](#17-desktop-app)
18. [Settings and privacy](#18-settings-and-privacy)
19. [Accessibility and languages](#19-accessibility-and-languages)

---

## 1. First run

### FR-01 Create a workspace
**As a** newcomer, **I want** to create an account in one form **so that** I can start a fine-tune without any setup steps.
- Where: sign-in screen (shown before any page).
- The screen opens with the promise, "Your examples, your test, your model.", and one sentence on what ModelAnvil does, both from the [claims page](claims.md).
- The form asks for name, email and a password of at least 10 characters.
- A new account comes with a project ready for the first model.
- Returning users can sign in; failed sign-in says to check email and password.
- When the installation disables sign-up, the form says to ask the installation owner for an account.
- An existing workspace can be connected with an organization API key instead.

### FR-02 Check my computer
**As a** newcomer, **I want** ModelAnvil to check my hardware for me **so that** I know what I can run before I download anything.
- Where: `#get-started`, the first of four steps. A new account starts here.
- The guide says that the model runs on this computer once it is downloaded, and that Privacy and data in Settings shows what else can use the network.
- The step reports the accelerator (or "CPU only") and memory.
- In the desktop app, only a Mac with Apple silicon is offered the training install. With an NVIDIA GPU the step says training is being tested and is not ready yet; with an AMD or Intel GPU, or none, it says training is not supported here. Both say what still works, and neither shows an install button.
- A step has a tick only when it is done. When a build started before this computer was ready, the step says that training waits for it.
- If the starter model that training needs is not on this computer, the step says which one it is and how big, and that none of my data is sent. As the owner I allow the download once, and the step finishes by itself. On a shared server it shows the command for whoever runs it.
- If the local service is not running, the step shows the exact command to start it and finishes by itself once the service is up. I can write the plan meanwhile.

### FR-03 Get a model that writes examples
**As a** newcomer, **I want** a recommended model for my computer **so that** I don't have to judge model sizes myself.
- Where: `#get-started`.
- The step says what the model is for: it writes practice examples and a test from my description.
- One model is marked "Recommended for this computer", with parameter count, licence and the device and memory it fits.
- "Set up this model" downloads and registers it; "Choose a different model" lists the others.
- With my own examples I can go on without it. A connected model also counts.

### FR-04 Start my first build
**As a** newcomer, **I want** one place to say what my model should do **so that** I reach a model of my own, with or without a file.
- Where: `#get-started`, "Say what your model should do".
- I choose an example, a file of mine or a description. All three lead to the same plan, the same test choices and the same start button.
- I never have to pass through a sample or a chat to use my own file. A chat with a model is offered but not required.
- Nothing starts before I have seen the plan and the test.

### FR-05 Know when to come back
**As a** newcomer, **I want** the guide to end with a time and a link **so that** I can leave the computer without worrying.
- Where: `#get-started`, "Follow the build", and Home.
- Once a build has started, the guide says around when to come back, for the test or for the result, and links to the build.
- When the test waits for me, the build stopped or it is done, the guide says that instead, with one button to the right place.
- "Build another model" opens the start again.

### FR-06 Find my place again
**As a** newcomer, **I want** the guide to remember where I was **so that** a refresh, a restart or another browser does not start me over.
- The step comes from what is saved on the server: this computer, the models and the builds.
- Home shows the same step as its one main action until a build has started, and the build after that. With several builds it is the one that waits for you, then one that runs, then the one that ended last.
- "Skip for now" hides the guide on Home in this browser only. It stays in search, and "Show this guide on Home again" brings it back.

---

## 2. Workspace and navigation

### WS-01 Know my next step
**As a** model builder, **I want** Home to tell me what to do next **so that** I never wonder where I left off.
- Where: `#overview`, "Home" in the menu.
- A next-step card names one thing. For a build: check its test, follow it, see why it stopped, or see its result, always on the build's own page. For a run I started myself: training in progress, continue after an interrupted run, find out whether the model improved, or a comparison ready for a decision.
- Four quick actions are always there: build a model, add examples, try a model, fix mistakes. Every everyday task starts within two choices from Home.
- If the latest run cannot be verified, Home says so and asks me to retry before continuing.

### WS-02 See active work and latest results
**As a** model builder, **I want** to see what is running and what finished **so that** I can follow work without opening every page.
- Where: `#overview`.
- Active work lists queued and running training, evaluations and jobs with progress, and lets me open them.
- Latest results lists recent comparisons with candidate version, sample count and accepted or review state.
- Both appear only when there is something in them. With the Advanced tools shown they are always there, and an empty one explains what will appear.

### WS-03 Check setup prerequisites
**As a** model builder who configures training myself, **I want** a checklist of what training needs **so that** I can fix a missing piece before I launch.
- Where: `#overview`, Setup, with the Advanced tools shown.
- The checklist covers connection, project, dataset, model, compute and budget, with "N of M ready".
- Each missing item names the next action; when all pass it offers "Start training".

### WS-04 Switch projects
**As a** model builder, **I want** to switch or create projects from the top bar **so that** separate efforts stay separate.
- A project switcher in the top bar lists projects in the organization with a search box and "New project".
- Switching reloads every page in the chosen project's scope.

### WS-05 Jump anywhere from the keyboard
**As a** model builder, **I want** a command palette **so that** I can reach any page or common action quickly.
- ⌘K or Ctrl+K opens "Go to…", with Recent, Actions and Pages groups.
- Actions include: build a model, add examples, chat with a model, fix mistakes, switch theme and density. With the Advanced tools shown also: start a fine-tune, compare two models, review a release.
- A search that matches a hidden Advanced tool names it and offers to turn the Advanced tools on. The search stays open and finds it.
- No match shows a hint to try a page or action name.

### WS-06 Reviewer workspace
**As a** reviewer, **I want** a workspace that shows only what my role allows **so that** I can review without seeing setup and training controls.
- Reviewers see a "Review workspace" notice; setup and training actions are hidden.
- The reviewer navigation shows Home, Annotation, Evaluate and Release gate.
- Blind tests that wait for approval are on the reviewer's Home (see WS-11).

### WS-07 Celebrate milestones quietly
**As a** model builder, **I want** small moments of delight when something goes well **so that** the work feels rewarding without becoming a game.
- A finished run that beat its starting point gets a one-time "smarter" reveal on the run.
- After the first training run, Home shows a forge record of milestones, including a "giant slayer" milestone when a fine-tuned small model keeps up with a big one.
- Empty states use playful titles ("The anvil is quiet").
- Settings > Appearance can turn fun touches off (on by default) and sounds on (off by default). Reduced motion stops all animation.

### WS-08 Join my team with an invitation
**As a** teammate, **I want** to join a workspace with the code I was given **so that** I can start working without the admin creating my account.
- Where: the sign-in screen, "Have an invitation code? Join your team".
- I enter my name, email, the code and a new password, and land in the workspace with the role I was invited to.

### WS-09 Roles are enforced everywhere
**As a** workspace admin, **I want** read-only teammates to stay read-only **so that** a viewer can never change data, models or settings by accident.
- Viewers are refused on every API write. Reviewers can only add labels, answer and settle items in labeling rooms, accept or reject decisions, and check and approve a blind test. A test walks every API route to keep this true.
- Everyone sees their own role, the team's roles and what each role can do under Team access. A browser test signs in as each role and checks 16 actions against these rules.
- When one project shares something with another, the share has a role too. A viewer share lets the other project see and use it (for example, train from a shared model) but not change or delete it. Changing it needs a share of at least the action's role, and never more than the person's own role.

### WS-10 Work live with my team
**As a** teammate, **I want** to see who else is in the project, where they are and what they change, as it happens **so that** we can work on the same model together without stepping on each other.
- Where: every page. The avatars at the top right show who is in this project now; open them to see each person's role and page, and jump to their page.
- On a page you share, you see each teammate's cursor with their name, a ripple where they click, and an outline with "<name> is editing" on the field they are typing in.
- When a teammate's change lands (a new dataset, a run, a renamed source), your open page refreshes itself and a short note says who changed what. If you are typing, it waits until you finish.
- Viewers are seen and can watch, but stay read-only: the live channel carries no changes, and the API still refuses their writes. A browser test runs two separate browsers (owner and viewer) to check all of this.
- Off in the single-user desktop app. Self-hosted installs run it as the `live` service.

---

### WS-11 Let a teammate check the blind test
**As a** reviewer, **I want** to correct and approve the blind test of a teammate's build **so that** the person who knows the right answers decides what the model is measured by.
- Where: Home, "Overnight builds", "Open" on a build that waits for approval. It opens the page of its model (`#model/<id>?version=<n>`).
- I can keep, correct, remove and add cases, then approve. I do not see buttons to start, cancel, carry on or deploy a build, and the server refuses them for my role.
- Viewers see the same test without anything to change.
- The build page and the scorecard name who approved the test and when. An approval a person made through a connected agent names both. A build that was started without a check says that nobody checked its test. When nobody looked at more than half of the teacher's cases, the page says so next to "Approve and train", which stays possible, and the scorecard says how many cases a person checked.

### WS-12 A short menu
**As a** model builder, **I want** a menu with only the everyday pages **so that** I find what I need without learning the whole app.
- The menu is Home, Models, Data, Label, Playground and Inbox, and marks where I am. A page that is not in the menu marks the everyday page about the same thing.
- Every page keeps its address, so old links open. The map from each page to its place is in `docs/engineering/frontend-workspace.md`.
- A browser test opens every page address as every role.

### WS-13 Advanced tools when I want them
**As an** experienced user, **I want** to choose whether the other tools are in my menu **so that** they are close for me and out of the way for others.
- Where: Settings, Appearance, "Advanced tools": Hidden or Shown. It takes effect at once.
- The choice is saved with my account and follows me to another browser. With an API key it is saved in that browser.
- New accounts start with the tools hidden. An account from before this choice keeps them if it already used one: a run of its own, labels, a release, a budget or another Advanced record.
- A link to a hidden tool opens it and says that it is an Advanced tool, with "Show Advanced tools" and "Back to Home". It never changes my choice.

### WS-14 Delete a project
**As a** workspace owner, **I want** to delete a project with everything in it **so that** a finished or sensitive effort leaves nothing behind.
- Where: Settings > Workspace settings > "Delete this project". Only owners see it.
- The list shows how many items of each kind go, the size of the files, the models apps use now and the keys that stop working. I type the project's name to confirm.
- My only project can't be deleted, and neither can one that another project still uses something from: the window names what and where.
- Keys stop working at once, running work is stopped, and other projects stay as they are. The next project opens afterwards.

## 3. Data

### DL-01 Upload examples in a familiar format
**As a** model builder, **I want** to upload the examples I already have **so that** I can train without converting files by hand.
- Where: `#datasets`, "Add examples from a file".
- Accepted: chat, prompt/response or text records in JSONL, JSON or CSV; sample-envelope JSONL with provenance; DOCX body text; text PDFs up to 100 pages and 8 MiB.
- Uploads are limited to 16 MiB and 10,000 examples; "Use an example file" loads a sample.
- An optional group field keeps related rows in the same split. Without it, each row of a CSV or JSON file is split on its own, and rows with the same text stay together; the preview says so.

### DL-02 Preview before I publish
**As a** data curator, **I want** to see parsed examples before a dataset is saved **so that** mistakes are caught early.
- "Preview examples" shows the parsed rows; publishing is blocked until I preview.
- A raw preview shows the source as it was read.
- When columns are not standard, I can map them to training fields.

### DL-03 Clean and split automatically
**As a** data curator, **I want** duplicates removed and held-out splits made for me **so that** evaluation stays honest.
- I choose validation and test percentages (whole numbers, total under 100) and a split seed.
- Options detect privacy issues and low-quality text, and remove exact and near duplicates.
- Source groups stay together in one split. A DOCX or PDF is one group, and a source that is too small to divide goes to training as a whole. If a held-out split would be empty, I am told to add groups or lower the percentages.

### DL-04 Reproducible dataset versions
**As a** model builder, **I want** every preparation to produce an immutable version **so that** I can always reproduce a result.
- Each preparation publishes a new version with schema, counts per split, manifest digest, recipe digest and source references.
- Training records the exact version it used.
- "Your examples" and "Versions" searchable, paged tables, and a version opens an inspector. Its IDs and fingerprints are in closed "Technical details".
- A published version offers "Train with these examples".

### DL-05 See dataset health and fix it in one click
**As a** model builder, **I want** ModelAnvil to flag examples that will hurt training **so that** I fix them before I spend compute.
- Where: guided fine-tune "Review prepared examples", and the training dataset preview.
- The health report counts missing values, duplicates, formatting errors, conflicting replies to the same prompt, near-copies, echo replies, label balance and length.
- When the answers are labels, a message that repeats another one with a different greeting or ending counts as a near-copy, as it does in a build.
- Examples too long for the model are flagged.
- Each fixable issue has a one-click fix that drops the affected rows and republishes.

### DL-06 Mix datasets
**As a** data curator, **I want** to blend datasets by weight **so that** the model learns my task without forgetting how to converse.
- Where: `#datasets`, "Mix example sets". Needs at least two published datasets.
- I set a weight per dataset, an optional total row count, whether small datasets may repeat (never, or up to N times), and order (shuffled, short to long, or in source order).
- The preview shows wanted, used and repeated rows per dataset, and notes shortfalls, duplicates removed across datasets, and training rows removed because they also appear in a held-out split.
- Each dataset keeps its own held-out rows. Publishing creates a new dataset version with "Train with this mixture".

### DL-07 Import a dataset from Hugging Face
**As a** model builder, **I want** to bring in a public, private or gated Hugging Face dataset **so that** I can start from existing data.
- I paste a dataset link or `owner/name`; ModelAnvil pins the current commit.
- I pick a JSONL, JSON, CSV or Parquet file within the import limits; it fills the normal upload form to preview and prepare.
- Private and gated datasets need a connected Hugging Face account (see MH-06).

### DL-08 Let a bigger model write my examples
**As a** model builder with little data, **I want** a stronger teacher model to write training examples **so that** I can fine-tune a small model without hand-writing hundreds of rows.
- Where: guided fine-tune, "Let a bigger model write your examples".
- I describe what the small model should learn, start from a template (answer questions, check a policy) and choose a teacher model and example count.
- The teacher plans the variety first; I can weight values I care about, including rare cases.
- I can include requests the model should decline (about a quarter of examples).
- For guardrails, I can teach a one-line reason with each label.
- Two reviewers check every example; near-copies of earlier examples are skipped. I see verified, fixed-after-review and skipped counts, then review the examples before using them.

### DL-09 Learn from my app's real traffic
**As an** app developer, **I want** to record replies my app gets from a hosted model **so that** real requests become training examples.
- Where: `#datasets`, "Learn from your app's traffic".
- I copy a base URL, point my app at it, and choose which models to record.
- New replies appear in a review queue; I keep them as training examples or dismiss them.
- Requests sent with `X-ModelAnvil-Capture: off` are never recorded.

### DL-10 Use the Dataset Bank
**As a** data curator, **I want** a catalog of curated open datasets **so that** I can add vetted data for training and evaluation.
- Where: `#dataset-bank`.
- I can search and filter sources, see licence and readiness, and confirm an acquisition that freezes source revision, subset, destination and budget.
- A worker downloads, verifies and publishes the samples; progress and history are shown. Sources without a qualified connector say so.

### DL-11 Build data with recipes
**As a** data curator, **I want** to compose source, transform and generation steps **so that** I can turn raw documents into training data repeatably.
- Where: `#recipes`.
- Steps include passage splitting at paragraph, sentence or word boundaries, and question/answer pairs turned into chat conversations.
- I preview a sample, then publish through a worker job; preview and full runs keep checkpoints.
- Recipes from installed plugins load under "From plugins". Protected evaluation groups are excluded.

---

### DL-12 Delete a dataset
**As a** person whose data has to go, **I want** to delete a dataset with its files **so that** it is really gone and not only off the list.
- Where: Data, the delete button at the end of a dataset's row. Reviewers and viewers are refused.
- First I see how many versions, rows and files go. When something still needs the data, the window names it and nothing can be deleted yet.
- When models learned from it, the window lists them and says a model does not forget. I choose: keep them and delete only the data, or cancel and delete the model or build first.
- The deletion goes on in the background when I close the window.

## 4. Fine-tune

### FT-01 Guided fine-tune in three steps
**As a** newcomer, **I want** a guided path from model to trained model **so that** I can fine-tune without knowing ML settings.
- Where: `#training`, Configure. Steps: Choose model, Add examples, Review plan.
- A small pretrained model that fits this computer is recommended; tokenizer, settings and compute are set up for me.
- I can use examples saved from the Playground or the Evaluate page as a ready-made file.
- Chat examples train on assistant replies only. Examples over the model's token limit are refused with a repair message.
- **Limit:** guided training uses pinned SmolLM2-135M (and a 1.7B LoRA path), up to 1,000 examples and 16 MiB per file.

### FT-02 Recommended setup for my model and machine
**As a** model builder, **I want** ModelAnvil to pick method, learning rate, batch size and sequence length **so that** I start from settings that fit.
- I choose a goal (fast, balanced, best quality) and task (chat, classify, complete text).
- The card shows method, passes, batch, sequence length, estimated time and a memory breakdown with a fit verdict (fits, tight, too large).
- "All settings and why" explains adapter, precision, schedule, optimizer and trainable weights.
- "Use these settings" applies them; preflight still checks the real run.

### FT-03 Pick a training plan
**As a** model builder, **I want** to choose how long to train **so that** I balance speed and quality.
- Plans: recommended (N passes over my examples), a 3-step quick check, or a custom step count.
- The plan shows how many validation and test examples are held out.

### FT-04 Stop early at the best point
**As a** model builder, **I want** training to stop when it stops improving **so that** I don't waste compute or overfit.
- "Stop early when it stops improving" checks validation loss on a schedule and keeps the best checkpoint; skipped steps are not charged.
- I choose patience (after 1, 2 or N checks without improvement).
- The option explains when it is unavailable: synthetic runs, runtimes with their own validation interval, 3-step checks, no validation examples, or too few steps.
- After stopping, the run says at which step it stopped, the share of steps saved and the kept step.

### FT-05 Preflight before launch
**As a** model builder, **I want** every launch checked first **so that** a run never fails for a reason that could be known up front.
- Preflight checks compatibility, worker slots, host memory, projected storage, GPU devices and budget.
- It shows the estimate and budget (requested, remaining, already committed) and its assumptions.
- It shows encoded training samples as exact token IDs, with learned (assistant reply) tokens highlighted.
- Blocking checks are named with a next step; a launch approval expires and can be refreshed.

### FT-06 Follow live progress
**As a** model builder, **I want** live progress while training runs **so that** I know it's working and when it will finish.
- Where: `#training`, Current run.
- Progress refreshes every 3 seconds: percent complete, steps saved in checkpoints, elapsed time, estimated time remaining, latest training and validation loss, and estimated cost when done.
- A loss and checkpoint chart updates as checkpoints are saved.
- On GPU runs, measured steps show tokens per second, memory and utilization.
- I can cancel; the run shows when cancellation is requested and when the worker acknowledges it.

### FT-07 Know the time and cost
**As a** model builder, **I want** to see what a run costs **so that** I can compare runs and budget.
- The run shows wall-clock time, engine time, throughput and cost (or cost so far).
- An admin can set a price per hour for a worker pool; it also prices that pool's earlier runs.

### FT-08 Choose a training method
**As a** model builder, **I want** to choose full fine-tuning or an adapter **so that** I can trade quality for memory.
- Methods, where the model and runtime support them: full fine-tuning, LoRA adapter, QLoRA 4-bit (including Apple GPU), continued pretraining, and training from scratch.
- Unsupported methods for a model are explained in the form.
- Chat fine-tuning runs on Apple GPUs through the MLX runtime.

### FT-09 Try several settings at once
**As a** model builder, **I want** a sweep over learning rates, steps and seeds **so that** I find the setting that learns best.
- Where: `#training`, Advanced settings, then the Sweeps tab.
- Each combination becomes its own run, up to a fixed maximum; nothing starts until every run passes its check.
- The Sweeps tab shows each sweep's runs with best validation loss and the best run marked.

### FT-10 Start from a preset
**As a** model builder, **I want** ready-made training presets **so that** I can start from proven settings for SLMs or LLMs.
- Presets come from installed plugins and fill in the form; nothing starts until I launch.
- If a preset's method isn't available for the chosen execution mode, the method is left as it was and I'm told why.

### FT-11 Learn from a bigger model (Experimental)
**As a** model builder, **I want** a larger model to guide my small model's training **so that** it learns more from the same examples.
- Flag: `MODELANVIL_EXPERIMENTAL_DISTILLATION`.
- The 1.7B Instruct model teaches the 135M model; I set temperature (sharp to soft) and the blend between teacher and my examples.
- The form explains that each step runs the teacher (about five times slower) and needs a GPU worker with 16 GiB.
- The saved model is still the small one.

### FT-23 Look inside the model while it trains
**As a** model builder, **I want** to see the gradient and what each layer learns during training **so that** I understand whether it is getting anywhere.
- Where: the current run on `#training` and the page of a run, live and after it ended.
- One sentence says whether the error on held-out examples fell by more than chance.
- A landscape shows the error around the model with the gradient as an arrow. I turn it, read its measured places and play it from the first look to the newest.
- A chart shows whether a step down the gradient also helps on examples the model does not train on.
- A map shows the gradient, the movement and the weights of each layer.
- Another map shows my examples as the model sees them: alike ones close and linked, colored by how much of the answer it still gets wrong. I read any of them, play how the map changed, and see which group of alike examples is harder than chance would explain.
- Measuring never changes the model. Runs of other runtimes do not measure this yet and show nothing.

### FT-12 Compare runs
**As a** model builder, **I want** to overlay loss curves of two runs **so that** I can see which setting learned better.
- Where: `#training`, History.
- I tick two runs; overlays require the same method, runtime, tokenizer, dataset and validation protocol.

### FT-13 Run history at a glance
**As a** model builder, **I want** a history of every run with its outcome **so that** I can find my best model quickly.
- History shows what each run trained on, a verdict badge, time, and "Best on this data" for the lowest validation loss among finished runs on the same dataset revision.
- I search the history by name, model, dataset, method or status; the evaluation and alignment histories have the same search.

### FT-14 Recover an interrupted run
**As a** model builder, **I want** to resume from the last verified checkpoint **so that** an interruption doesn't waste finished work.
- Where: `#runs` (run detail).
- Recovery review shows the step to resume from and reserves only the remaining steps.
- Attempts are append-only, so every failure stays visible.

### FT-15 Build a continued-pretraining corpus
**As a** model builder, **I want** to assemble a text corpus for continued pretraining **so that** the model learns my domain's language.
- The training form links to a corpus builder with name, selection seed and training rows; the corpus has a manifest digest.

---

### FT-16 Describe the model I want
**As a** model builder, **I want** to describe the model in a sentence **so that** I get a spec and a build plan without knowing training settings.
- Where: `#training?tab=configure`, "Describe the model you want" above the guided steps.
- I type what it should do (or pick an example); it reads the job (sort, check a policy, extract, chat), labels or fields and the language. If the job is unclear, it asks me one question instead of guessing.
- Anything it had to guess is marked Guessed. I can edit every field, and the plan updates. Every field changes the build or its test; the model size and the place it runs are shown as facts, because this computer decides them.
- The plan names the model it will really train, how many examples the teacher writes for training and how many for the blind test, about how long writing and training take on this computer, and each step.
- If I asked for a size or a place the build will not use, "This build will differ from what you asked" shows each request beside what will happen, and I confirm once before I can start. A speed I asked for is marked as not promised, and is timed on the blind test.
- The plan says how much evidence there is for the language: tested, little evidence or not tested yet. For the languages we counted, it also says how long one message can be. I can still build in an untested language.
- Sorting and checks are supported jobs. Replies and pulling out fields are marked as previews.
- The three examples can be built exactly as written, in every app language.
- "Use this plan" fills in the examples brief for the teacher on the Examples step. Nothing runs until I start it.

### FT-17 Build my model overnight
**As a** model builder, **I want** to start the whole build from my spec and walk away **so that** I come back to a tested, deployed model.
- Where: `#training?tab=configure`, "Build it overnight" under the plan in "Describe the model you want".
- The teacher model writes the blind test first (30 cases unless I choose 60 or 100), spread over the labels, and then the training examples. Two reviewers check each one and near-copies are dropped, also copies of a test case. A dropped test case is replaced.
- If I tick "Let me approve the test cases first", the start says "Stay for about N minutes, then you can leave", and the build shows when the test should be ready. Then it waits for me and shows every case with "Approve and train". Otherwise it keeps going.
- While the test waits, the build already writes its training examples, but it never trains before I approve. After I approve, nothing needs me until the result is in. A training example that repeats a test case I changed or added is left out, with a count.
- When I start a second build, its test goes before the first one's training examples. A build started on an older version carries on in its old order.
- While it waits, the test is mine: I keep, correct or remove each case and add my own. Every change is saved as I make it, keeps the first text and who changed it, and a removed case can be put back. A case that copies a training example is refused with that reason, and the screen warns when fewer than 30 cases are left. The whole list works with the keyboard.
- When I approve the test, it is saved as a fixed version that never changes. Under "Blind test" I can choose it for a later build, so two models answer the same questions; only tests with the same job and labels are offered. If I edit it before approving, it becomes the next version. No later build of that model trains on a question from any of its tests, and the build says how many it left out.
- The scorecard names the test version and how many models it has scored. From five on, it asks me to add fresh cases. A new version starts its own count.
- Before the start button, "Who writes the examples?" asks me to pick a model on this computer or one outside it. It appears even when there is only one. For an outside model it names the provider and its address, lists what is sent (the description, its rules and labels, and every example, never uploaded data), and says whether the provider may keep or learn from it, or that this is not known.
- Next to each teacher, here or outside, a short label sums up its terms (Terms limit training, No training limits found, Terms not checked), with its license, what the terms say and links to the pages they were read on. A model nobody checked is never shown as free of limits.
- When my own examples already fill every label, nobody writes anything, so the question does not appear.
- The build keeps that choice through a restart and "Carry on from here". If the chosen model is gone, the build stops and says so; it never uses another provider, and a build on this computer never goes outside. Builds from before this was saved say "not recorded".
- "What left this computer" on the build lists each outside model that received text: its address, how many requests wrote and checked examples, how many failed or were asked again, what they included and when. It never shows the text, counts failed requests, and says that nobody here can check what the provider does with the text afterwards. A build on this computer says "Nothing". A build from before this was recorded says so. Model files are listed separately.
- On this computer the largest chat model writes unless I pick one; the step says so when it had to use the model being trained. Messages must be a user's own words: ones that describe themselves or name their label are rewritten.
- If a build stops on a problem, "Carry on from here" continues at that step with the examples already written.
- The build shows how long it worked and, apart from that, how long it waited: asleep, stopped, busy with something else or waiting for me. A build stopped for an hour shows the same working time as one that was not. Builds from before this was counted show the time from start to finish.
- While a build works, the computer is kept awake (the screen may turn off), and the build says so and what closing a laptop's lid does: the computer sleeps, and the build carries on when it wakes. Where the computer cannot be kept awake, it says that instead. A build that waits for me, or for a busy computer for over half an hour, lets the computer sleep.
- With OpenCode on this computer, models from it (DeepSeek, Qwen, Kimi and others, and the free ones) are there once an administrator allows them under "Privacy and data" in Settings.
- Every label ends up in both training and the blind test. A label that few examples pass review for gets more attempts; if it is still too short, the build stops before training and says which labels and how many.
- It trains, then scores my model and its base model on the blind test. The base model is told the job (for sorting: the labels, answer with the label only); mine gets the bare message. A sorting answer counts only when it is the label. It does not go live by itself: after a result that is better than the base model, its page says that better is not always good enough, shows the score and asks me. It goes live without asking only when I ticked "Put it live without asking me when it is better than the base model, whatever its score" before the start, which is off.
- For a preview (replies, pulling out fields) I see both models' answers side by side, with no pass marks, score or verdict, and the build never deploys it, whoever asks.
- When I asked for a speed, the result shows the middle answer time, how many answers were timed and on which computer. A slow model is not a failed one.
- The result is one of four, by the same rule everywhere: better than the base model, worse than the base model, no clear difference, or too few cases to tell. Better or worse needs at least 30 cases and a difference too large to be chance.
- The scorecard says which one, what it means and what to do next. It shows both scores with the range each is likely in, who wrote the test (the teacher, a person, both, or not recorded for older builds), and "How this was tested". A test only the teacher wrote says it measures agreement with the teacher.
- When a sorting build was held back, "Use it anyway" says why, names the result before I confirm, and the deployment history shows that a person chose it.
- It also shows where apps can call the model, and each case with Pass or Miss. Starting a build opens the page of its model (MH-09), and recent builds on the card link to theirs; I can cancel a running build. At most 3 builds run at once.
- If this computer is busy with a chat or another training run, the build waits and carries on by itself. After a restart it keeps the examples and answers it already has.
- Builds run in the desktop app and with `manage.py run_local`. If nothing is working on a build, it says so and how to start it.
- Before it starts, the build checks this computer. With too little free disk it is refused, with how much it needs, how much is free and what to do. A connected teacher must answer one short message, and the files of a teacher on this computer must all be there. When disk space is tight, or memory is low for the teacher, the build starts and says so. Carrying on checks again, for the steps that are left.
- If the disk fills up before training or the blind test, the build waits and says how much room it needs. It carries on by itself when there is room.

### FT-18 See last night's builds first thing
**As a** model builder, **I want** Home to open with what my builds did overnight **so that** I know in one glance what worked and what needs me.
- Where: top of Home, "Overnight builds". It only appears when a build is running or ended in the last day (cancelled builds are left out).
- Builds that need me come first: waiting for the blind test approval, or stopped (with the reason). Then the newest.
- The desktop app sends one system notification when a build finishes, stops or waits for me. It names the build and how it went, never an example or a label, and a click opens that build. Settings > Appearance > Build notifications turns them off.
- In a browser there are no notifications. The tab's title starts with the number of builds that wait for me or stopped, until I look at them.
- A finished build says the result in the same words as its scorecard, how many blind test cases each model got right, and where it stands now: live and under which name, being tried on a part of the requests, waiting for my choice, live earlier, or not live. Only the version my apps get now is called live. A running one says its step. Both say how long the build worked and how long it waited.
- "Open" takes me to that build on Fine-tune. Reviewers and viewers open it on Home instead (see WS-11).

### FT-19 Build from my own examples
**As a** person with answered messages from my work, **I want** to build a model from them **so that** it learns my answers and is tested on them.
- Where: `#training?tab=configure`, "Use my examples" under the description in "Describe the model you want". I choose a CSV, JSON or JSONL file (up to 16 MB and 1,000 rows), or a saved dataset. For a file I check the columns first; a message column beside a label column is recognized.
- The job and the labels come from my answers, with how many rows each label has. When the answers do not show the job, I am asked. When my description names other labels than my file, I see both and must choose before I can start.
- "Check before you start" lists rows that are too long, copies, the same message with different answers (side by side), rows with several turns, answers that are not a label, labels spelled two ways, labels with too few rows, and likely private details. Each has a count, example rows and one next step. No answers at all, more than 12 labels, a label over 40 characters, or fewer than 8 usable rows stops the start, and the button says why.
- Removing rows or joining labels saves a new version of the dataset; the earlier one stays, and Undo goes back to it.
- Rows for the blind test are set aside first: at least 30 when there are enough, spread over the labels. Rows of one group stay on one side, and no copy of a test row is trained on. With too few rows the result is "Too few cases to tell".
- I can check those test cases like in any build: correct, remove or add. A row of mine that repeats a case I added, or a case from an earlier test of this model, is left out of training and counted. When a model with the same job and labels already has an approved test, I can choose it under "Blind test": no rows are set aside then, and rows that repeat one of its cases are left out of training and counted.
- A teacher model is used only when a label has fewer than 8 rows left to train on. It writes training rows only, never test cases, and is never shown my rows. When nothing is missing, no chat model is needed.
- The build shows the dataset and version it used, and counts every row: trained on, blind test, left out and why, and added by a teacher model. A later version of the dataset does not change it.
- "Build without them" goes back to a build from the description alone.
- **Limit:** a message and its answer must fit in 128 tokens, about 410 characters in English and less in other languages. Longer rows are left out and listed.

### FT-20 Build the next version from corrections
**As a** person whose model is in use, **I want** to turn its mistakes into a better version **so that** I improve it without starting over.
- Where: the model's page, "Learn from mistakes". It lists the model's corrections: in the next version, left out for now, in a build, or already learned from, each with a link to its report. Examples saved before corrections belonged to a model can be given to it, after I confirm.
- "Plan the next version" shows what is new, what stays the same (job, labels, earlier rows, blind test, base model) and how long it takes. Nothing starts yet.
- A correction that contradicts an earlier row waits for me: my correction, the earlier answer, or both when the messages differ. Rows that repeat a blind test case are left out and listed.
- With fewer than ten corrections I am told that the result may not change. I can ask a teacher model for extra rows; otherwise none is used.
- The new version trains from the original base model. If the build fails or I cancel it, its corrections are free again.
- The scorecard compares it with the version that was live, on the same blind test, and opens the cases that became wrong beside those that are now right. How many corrections it learned is shown apart, because those are training examples.
- While it waits for my choice, the model's page says so at the top. It never goes live by itself, and a connected agent can't make it live. I use it or keep the current version; a version that did worse asks for a clear yes. If another version went live in the meantime, the two are compared again first.
- Before the switch the new version must load and answer a test case. If it can't, nothing changes. My app keeps the same name, key and settings, and I can roll back (DP-01).

## 5. Run report

### RR-01 Get a plain-language verdict
**As a** model builder, **I want** each finished run to tell me how it went **so that** I don't have to read loss curves.
- Where: `#runs` run detail, "How this run went".
- Verdicts: learned and levelled off, still improving when it stopped, started memorising after step N, stopped early at its best point, barely learned, training became unstable, plus still training, not enough measurements and run failed.
- Each verdict explains what happened and what to try. It is about the training, and the report says so: whether the model is better comes from a test.

### RR-02 See the key numbers
**As a** model builder, **I want** the headline numbers of a run **so that** I can compare it with others.
- The report shows best validation loss and how much lower it is than before training, training loss change, best checkpoint step, training time and tokens per second.
- A chart overlays training and validation loss and marks the best step, with a hint on reading memorisation.

### RR-03 Know exactly what was trained
**As a** release owner, **I want** the recipe of every run **so that** results are reproducible.
- The report lists base model, examples (dataset and revision, train and held-out counts), method (with LoRA rank), settings, extras (early stopping, distillation), seed and the trained model version.
- Run records hold operations, attempts, checkpoints with digests, raw metrics and pinned inputs for audits.

### RR-04 Train again with the suggested fix
**As a** model builder, **I want** a one-click retrain that applies the verdict's advice **so that** my next run is better without guesswork.
- "Train again with the suggested fix" opens Configure with the same model and examples and a notice of what changed:
  - still improving: steps doubled (capped);
  - memorising: early stopping on;
  - barely learned: switch to LoRA, or more steps;
  - unstable: learning rate halved;
  - healthy: same settings, with advice to add more varied examples.

### RR-05 Go to the next step
**As a** model builder, **I want** next steps from the report **so that** I keep moving.
- Next steps: chat with it next to the base model, measure it on test cases, deploy or export, train again.

### RR-06 Export a signed model passport
**As a** model builder, **I want** one signed card that describes my finished model and its evidence **so that** someone else can trust and reuse it without asking me.
- A finished run that produced a model shows a Model passport card: base model, data (rows, sources, licenses, a warning when a source declares none), headline score against the base model, measured speed, family tree back to the imported model, and how many known failure cases are listed. It says who wrote the rows, with a count for each kind, and names each teacher with its license, limits on training, and the pages and day they were read. A teacher stays named after a person corrects its rows, and a published copy leaves out the address of a private provider. Unknown terms are shown as unknown. The model's details under Models show the same record. A model made by a build also shows its build's blind test: the result, cases, both scores with ranges and who wrote the test.
- "Download passport" saves the signed JSON; "Download model card" saves a Markdown card. Failed prompts and answers are left out unless "Include failed examples" is ticked.
- "Check a passport someone sent you" says whether a .passport.json is genuine and unchanged, and whether this ModelAnvil signed it.
- Hugging Face uploads include `modelanvil-passport.json`.
- Where: `#runs/training/<run id>`

### RR-07 Reuse a model another project trained (experimental)
**As a** model builder, **I want** to share finished models inside my organization and use the ones other projects shared **so that** teams stop retraining the same model.
- Off unless `MODELANVIL_EXPERIMENTAL_EXCHANGE=1`; nothing appears when it is off.
- The passport card has "Share with your organization" (one optional line for others), then shows how many other projects use it, "Share the latest passport" and "Stop sharing".
- Models > Organization lists shared models with signature check, score against the base model, speed, base model, dataset, generations, license warning and "Used by N other projects".
- "Use in this project" makes the model appear, read-only, in this project's models, chat and evaluation; "Stop using" takes it away again.
- An adopted model shows "Chat" and "Train on it". Training on top of it works like any base model: the new run and model belong to this project, and the passport's family tree runs back through the shared model.
- A model built on another project's files can't be shared again from here; the share is refused with a reason.
- Where: `#models?tab=organization`, `#runs/training/<run id>`

### RR-08 Publish a model with scores ModelAnvil checked itself (experimental)
**As a** model builder, **I want** to publish a shared model with scores that anyone can trust **so that** people outside my organization can pick it without taking my word for its numbers.
- Off unless `MODELANVIL_EXPERIMENTAL_PUBLIC_MODELS=1` and `MODELANVIL_EXPERIMENTAL_EXCHANGE=1`; nothing appears when it is off.
- A manager of the project that shared the model sees "Publish publicly", which first says what becomes visible (name, base model, data names and licenses, scores, speeds, family tree) and what stays private (failure cases, examples, cost).
- After publishing, the card shows "Public" with a verdict (Scores checked, Some scores checked, Checking scores, A score did not hold up, Scores not checked) and one line per claimed score: claimed value, re-run value and Reproduced, Did not reproduce, Re-run in progress, or Cannot be re-run here with the reason.
- A reproduced score counts for 30 days, then asks to be checked again; "Check scores again" and the daily `recheck_public_scores` job re-run it.
- "Public card" opens the public model card (no sign-in) with a Score checks table; "Make private" takes it down. Other projects see the verdict and checks too.
- Where: `#models?tab=organization`, `/api/v1/public/models/`

### FT-22 Delete a build with everything it made
**As a** person who tried a sensitive job, **I want** to delete a build together with what it made **so that** its text, files and key are really gone.
- Where: at the end of an open build, "Delete this build". Reviewers and viewers do not see it, and the server refuses them.
- First I see a list: what is deleted (the build, its examples, training, model, blind test, saved answers and access key, with counts and size), and what stays with the reason, such as examples another training still uses. It says that this cannot be undone. If the list changes before I press "Delete for good", nothing is deleted and I see the new list.
- A model that apps use is never deleted. I make another version live, or take it out of use from the same window. A version on trial has to end its trial first.
- My own dataset stays unless I tick "Also delete my dataset", and even then when something else uses it. The base model always stays.
- The build's access key stops working at once, and a working build is stopped first. I can close the window: the deletion goes on in the background, after a restart too. When it stops halfway it tries again by itself, or I press "Try again".
- Rolling a deployment back can no longer choose the deleted version. When the last version is deleted, its model goes too.
- The window says what a deletion cannot reach: earlier backups, exported or uploaded copies, copies teammates took, text a connected model already received, and names in activity history from before 0.5.

---

## 6. Evaluate

### EV-01 Compare a fine-tuned model with its starting model
**As a** model builder, **I want** to score my model and its base on the same held-out cases **so that** I know if training helped.
- Where: `#evaluation`, or "Compare and decide" from a run.
- The comparison uses the exact selected checkpoint, its base model, the same chat template and decoding.
- Cases come from the dataset's held-out test split or a protected suite; if there are none, I confirm 1–8 questions with expected answers.
- Managed local compute runs it; no manual worker setup is needed.

### EV-02 See before and after
**As a** model builder, **I want** a clear before-and-after report **so that** I can see where the model got better or worse.
- The report shows the scorer and case count, the main score for both models, and counts of better, worse and same cases.
- Scorers: exact match, contains the answer, number within tolerance, classification labels, JSON fields, word overlap (F1) and pattern.
- Classification adds per-label precision and recall and a confusion matrix.
- The headline is the same four results a build gives, for the whole test and for each group of cases, decided by the server. A comparison without a base model says there is nothing to compare with.
- Case results can be filtered to failures; metrics are shown by slice.

### EV-03 Record an accept or reject decision
**As a** reviewer, **I want** to record a decision with its evidence **so that** promotion is a deliberate, auditable choice.
- After a complete comparison I can record accept or reject; recording does not deploy the model.
- The decision appears on Home and feeds the Release gate.

### EV-04 Pin a protected evaluation suite
**As a** data curator, **I want** to pin held-out cases as a versioned suite **so that** every model is judged on the same test.
- I write 1–64 cases with prompt, expected response, source group and slice, and choose a scoring method (including plugin metrics).
- A suite is protected (held out from training) or development (corrections can go to training data).
- New versions never rewrite earlier ones; plugin metrics are stored as frozen copies.

### EV-05 Stress-test with simulated users
**As a** model builder, **I want** a teacher model to play many users against my small model **so that** I find failures before real users do.
- Where: `#evaluation`, "Stress-test with simulated users".
- I set the model to test, a teacher, number of conversations and turns, the model's job and rules.
- About a third of simulated users push for things the model should refuse.
- A strict and a lenient reviewer judge every conversation; splits are flagged for a human look.
- Results break down by kind of request and by what varied; for each failure I can write a better reply and save it as a training example.

### EV-06 Catch regressions
**As a** model builder, **I want** to replay saved conversations against each new version **so that** a fix never breaks something that worked.
- Where: `#evaluation`, "Regression tests".
- I save a stress test as a regression set, then replay it with a chosen reviewer model.
- Runs are listed newest first with pass rate over time; it names conversations that got worse or better.

### EV-07 Small model versus big model
**As a** model builder, **I want** to see how my small model compares with the big model I use today **so that** I can justify switching.
- Where: `#evaluation`, "Small model vs big model".
- I enter questions (or use saved chats or my app's captured questions) and the big model's prices.
- Results show time to first token, tokens per second, quality kept (big model judges each small answer) and estimated monthly cost.
- "Teach the small model what it missed" saves the big model's answers as training examples.

### EV-08 Chat leaderboard from blind votes
**As a** model builder, **I want** my blind Playground votes turned into ratings **so that** I see which model people prefer.
- Where: `#evaluation`, "Chat leaderboard".
- Each vote moves an Elo rating; ties count half. The table shows rank, rating, win rate, record and votes, with provisional marks for few votes.
- An upset callout appears when a fine-tuned small model beats a stock model.

### EV-09 Blind head-to-head on a public task (developer tool)
**As a** model builder, **I want** a reproducible, blind benchmark of a small trained specialist against a large prompted model **so that** any claim that small beats big can be checked by anyone.
- Where: command line only, `python -m modelanvil.head_to_head` from a checkout. It is not part of the app and the UI makes no claims from it.
- The test set is pinned by sha256 and sealed: contestants get texts only, and every prediction file is hashed before labels are read.
- Prompts and epochs are chosen on a dev split of the training data; each round looks at test once.
- The report gives accuracy with a 95% interval, macro F1, an exact paired test, latency, cost per 1,000 answers, offline and size. Protocol and rounds: `docs/engineering/head-to-head-benchmark.md`.

---

## 7. Release gate

### RG-01 Freeze a candidate review
**As a** release owner, **I want** to freeze a trained candidate with its evaluation and criteria **so that** the release decision rests on fixed evidence.
- Where: `#releases`, "New candidate release".
- I choose the candidate model, its exact evaluation, a minimum held-out accuracy, a release name and licence evidence.
- The review shows a checklist of each criterion before download.

### RG-02 Download a release bundle
**As a** release owner, **I want** a bundle with weights and evidence **so that** I can ship or archive the model.
- The bundle includes reviewed weights, tokenizer, configuration, hashes, notices and a standalone CPU loader, and records local loading verification.
- A candidate without committed weights downloads metadata only, and says so.

### RG-03 Software bill of materials
**As a** release owner, **I want** an SPDX document for a release **so that** I can meet supply-chain requirements.
- I can view, download as JSON or save as an artifact an SPDX 2.3 SBOM; it says whether model bytes were verified against the bundle.

### RG-04 Serving endpoints with rollback
**As a** release owner, **I want** to deploy a reviewed candidate to a local endpoint and roll back **so that** I can test serving safely.
- I create an endpoint, deploy a candidate, check live health, test inference and roll back; deployment history is kept.
- **Limit:** endpoints are local CPU records; they do not certify production readiness.

---

## 8. Models and hub

### MH-01 Find a model that runs on my machine
**As a** model builder, **I want** to search open models with a hardware fit badge **so that** I only download what will run.
- Where: `#models`, Discover.
- Staff picks show first; search covers Hugging Face, or I paste a model link.
- Filters: task, size, format and quantization, licence, sort; "Fits my hardware" hides models that don't fit.
- Each result shows fit (fits, tight, too big, unknown), size, context and downloads.

### MH-02 Read a model card before downloading
**As a** model builder, **I want** model details in the app **so that** I can choose with confidence.
- The details view shows a version picker with quality notes per quantization, memory to run, benchmarks from structured results, languages, training data and the README.
- Gated models explain how to accept the author's terms; models that the guided recipe can fine-tune say so.

### MH-03 Download reliably
**As a** model builder, **I want** downloads that resume and verify **so that** big files don't fail halfway.
- Where: `#models`, Downloads.
- Files download in parallel, pause and resume from the last byte, and are checked against their pinned hash.
- Disk space and partial downloads are shown; partial files can be cleared.
- Finished downloads offer Chat and Fine-tune.

### MH-04 Manage my models
**As a** model builder, **I want** a library of my models and versions **so that** I can train, evaluate or chat with any of them.
- Where: `#models`, My models.
- Each model shows versions, architecture, parameters, licence and compatibility, with Train, Evaluate and Chat actions.
- The empty state offers to set up the recommended model.

### MH-05 Import local or Hub files
**As a** model builder, **I want** to import GGUF or Safetensors files **so that** I can use models I already have.
- I import local files (up to 64 files, 8 GiB each) or a Hub repository at a pinned commit, after accepting the licence.
- Advanced: register metadata by hand or initialize an untrained CPU base for experiments.

### MH-06 Connect my Hugging Face account
**As a** model builder, **I want** to connect my Hugging Face token **so that** I can use private and gated models and my organizations' models.
- I paste a Read token; it is checked once and stored encrypted per project, never shown again.
- A "Your models" list shows my and my organizations' models, private ones included.
- An admin-set environment token takes precedence and is labelled.

### MH-07 Publish to Hugging Face
**As a** model builder, **I want** to publish a trained model **so that** others can load it with Transformers.
- From a finished run, an admin uploads model files, tokenizer, licence and a generated model card.
- Repositories are created private unless the installation allows public; earlier publications are listed.

### MH-08 Export a trained model
**As a** model builder, **I want** to download my trained weights **so that** I can use them anywhere.
- The run offers "Export your trained model".
- **Limit:** GGUF conversion and merging adapter weights are not available here.

### MH-09 See one model on one page
**As a** model builder, **I want** one page for each model I built **so that** I see how good it is, whether my apps use it and what to do next without looking through runs.
- Where: `#models`, "Models you built", or `#model/<id>?version=<n>`. Older links to a build open the same page.
- My built models are listed apart from downloaded and other models, and one search looks through both.
- "Current model" says in a sentence which version is live and the name apps call. A newer version that stopped, waits or is being built never hides the live one.
- The page opens on the version that needs me, else the live one, else the newest that finished. Each state has one main action: approve the test, carry on, use the model or try it.
- "Versions" lists every version with its result and the test it was scored on. The address keeps the model and the version, so a reload and Back stay there.
- "Technical details" links to the training run, the model files, the dataset version, the test's fingerprint and the passport, so I never search by ID.
- Everywhere else the model appears as its name and version, such as "support-sorter, version 2": Home, Playground, Evaluate, Inbox, comparisons, passports and connected agents. If two models share a name, the date is shown too. A model from a plain training run keeps its technical name.
- "Rename" changes that name everywhere. It says before I save that apps keep calling the old one, so a connected app keeps working.
- When I describe a model with the name and job of one I have, I choose whether it is a new model or its next version; a new model is the default. Two models with one name are put together only when I ask on the page.

---
- "What changed" tells the model's history, newest first: what each version learned (in counts), its score, and who changed the live version, from which one and why. When a reason or a person was not recorded, it says so. An earlier score appears beside a new one only when both answered the same frozen test; a changed test is a marked line. A new model shows when it was started.

## 9. Playground

### PG-01 Chat with a model
**As a** model builder, **I want** to chat with any model version **so that** I can feel how it behaves.
- Where: `#chat`.
- I pick a model; replies stream, can be stopped and regenerated. Enter sends, Shift+Enter adds a line.
- Replies render Markdown, with sandboxed previews for HTML and SVG.
- Each reply shows generation speed and time to first token.

### PG-02 Compare base and trained side by side
**As a** model builder, **I want** to ask two models the same question **so that** I see what fine-tuning changed.
- "Compare with" sends one prompt to both; a blind mode hides names so I can vote for the better answer.
- Votes feed the chat leaderboard (EV-08).

### PG-03 Edit and branch
**As a** model builder, **I want** to edit a message and resend **so that** I can explore alternatives without losing earlier ones.
- "Edit and resend" keeps the earlier version; arrows switch between versions.

### PG-04 Attach a document
**As a** model builder, **I want** to ask about a file **so that** I can test the model on my own content.
- I attach or drop a PDF, DOCX or text file up to 1 MiB.

### PG-05 Save conversations and presets
**As a** model builder, **I want** to keep conversations and settings **so that** I can come back to them.
- Conversations are saved, renamed, exported and deleted. Deleting one also deletes its comparisons and its pictures; a comparison that is part of a review stays, and the page says so.
- If this installation cannot open pictures yet, adding one or saving a chat that has one says what to install.
- Presets save system prompt, temperature, output tokens, seed and prompt formatting for everyone in the project; starter presets can be added.
- I search saved conversations by title or by anything said in them, sort them, mark favorites (kept in this browser) and export one as JSON or Markdown.
- I rate a reply with thumbs up or down. The rating is saved with the conversation; thumbs down also offers to send the reply to the Inbox.

### PG-06 Save a reply as a training example
**As a** model builder, **I want** to fix a reply and save it **so that** the next fine-tune learns the answer I want.
- "Save as example" lets me edit the ideal reply first.
- Fine-tune offers every saved example as a ready-made file.

### PG-07 Chat with tools
**As a** model builder, **I want** a local model to call tools I choose **so that** I can test agent-style behaviour safely.
- The tools chat runs selected tools (offline Python sandbox, connected MCP servers, plugin tools) and continues from real results.
- I approve, always approve or deny every call; unanswered requests are denied after 10 minutes.
- **Limit:** three model turns, two tool calls and 1,536 context tokens per run.

### PG-08 Research with documents and web pages
**As a** model builder, **I want** to ask a local model about documents and reviewed web pages **so that** I see grounded answers with their evidence.
- The research session attaches documents or code, searches the web with an approved provider, fetches explicit HTTPS pages from approved origins, and shows the exact evidence and memory used.

---

## 10. Deploy and connect apps

### DP-01 Deploy under a stable name
**As an** app developer, **I want** to give a model a name my app calls **so that** I can swap models without changing my app.
- Where: the page of a built model (MH-09), "Use it in an app", or for any other run its details, "Use it from your apps".
- I set a deployment name, optional system prompt and reply length; deploying a newer model under the same name changes what answers.
- On a built model's page I type a message and get one answer, asked the same way as the blind test; a sorting model shows just its label, and the page names the version that answered.
- From the list of models it takes at most three clicks and one copy to get a working request in Python or curl. The key is made in its own step, shown once and never kept in the browser.
- "Change the live version" goes back to the version before after I confirm; the last 20 changes are kept. When there is no earlier version, the button is off and says why.
- The page says who can reach the address: in the desktop app only this computer, and only while ModelAnvil is open; on a server, every computer that can reach it while it runs.
- Responses carry `X-ModelAnvil-Deployment` so logs show which model answered.
- A built model keeps its name for apps when I rename it, and another model with the same name gets a name of its own, so nothing takes over my apps by accident.

### DP-02 OpenAI-compatible API
**As an** app developer, **I want** an OpenAI-compatible endpoint **so that** any OpenAI client works.
- Where: Settings > Connect apps.
- I copy the base URL, create a project API key (shown once, chat only, revocable) and copy code samples.
- Deployment names are listed first by the models endpoint.

### DP-03 Learn from the mistakes my app sees
**As an** app developer, **I want** wrong answers from my app to reach the model that gave them **so that** its next version gets them right.
- My app reports a wrong answer with the completion id, or a person marks it in Chat. It shows up in the Inbox beside the message and the answer.
- For a model that sorts, I pick the right label from its own labels. For a model that writes, I write the right answer.
- The correction belongs to the model that gave the answer and is listed on that model's page. A correction that repeats a blind test case is refused, with the case named.
- Nothing is trained until I ask for it (see FT-20). Retraining at night without a person is a separate, experimental feature (`MODELANVIL_EXPERIMENTAL_SELF_TRAINING`), off by default.
- Recording ordinary traffic as examples is DL-09.

### DP-04 Try a new version on a little traffic first (Experimental)
**As an** app developer, **I want** a new version to answer a small share of real requests before it replaces the live one **so that** a bad version never reaches all my users.
- Flag: `MODELANVIL_EXPERIMENTAL_CANARY`. Where: run detail, "Use it from your apps" ("Try on 5% of traffic first"), and Inbox, Live models.
- The new version answers 5% of requests (1–50%); the same `user` always gets the same side. The card shows bad answers on each side next to each other.
- It goes live after 20 answers and 30 minutes with no drop, and is rolled back as soon as it answers clearly worse. I can promote or roll back by hand at any time.
- Self-improving deployments use it too: a retrained version that passes the test goes live only after its canary.

### DP-05 See what each version learned
**As a** model owner, **I want** a record of every version my deployment served **so that** I can explain why version 14 beats version 13.
- Where: Inbox, Live deployments.
- A headline gives the live version number, mistakes fixed in total and accuracy from the first base model to now.
- Each version lists how it went live, the fixes it learned from (with the questions, bad answers and corrected ones), its test scores and how it did on live traffic.
- A deployment that was live before ModelAnvil kept this record starts with the version it served then.
- Question and answer text is hidden and removed after the project's retention period; counts stay.

---

## 11. Labeling and alignment

### LA-01 Run a labeling campaign
**As a** data curator, **I want** a campaign with a label schema and guidelines **so that** a team can label consistently.
- Where: `#annotation`.
- I create a schema and guidelines, import samples (JSON or JSONL up to 1 MB and 500 samples) and open cycles of batches.
- Protected source groups and already reviewed samples are excluded.
- New here, I open a sample campaign in Annotation, label its 12 requests and export the result without a model or a GPU.

### LA-02 Review and adjudicate
**As a** reviewer, **I want** to accept, correct, reject or escalate each item **so that** only approved labels reach training.
- Reviews save per item; disagreements go to a manager.
- Offline edits stay in the tab and can't be saved until I reconnect.
- Closing a cycle freezes an immutable cumulative snapshot of approved items.

### LA-03 Retrain a labeling model between cycles (opt-in)
**As a** campaign owner, **I want** each closed batch to train and check a model **so that** drafts get better with every cycle.
- Closing a reviewed batch can queue bounded CPU training; "Check cycle and advance" evaluates and records promotion or rejection before the next batch.

### LA-04 Align with preferences
**As a** model builder, **I want** to train from preferred and rejected responses **so that** the model prefers the answers people like.
- Where: `#alignment`.
- I write or import preference pairs (JSON up to 256 KiB) and plan a run: DPO, a Bradley–Terry reward model, PPO, or RL with a verifier rule.
- History shows configuration, state and stop reasons.

### LA-05 Open runs from the removed checked-answer method
**As a** model builder, **I want** runs I made with learning from checked answers to stay readable **so that** removing the method in version 0.3 doesn't lose my history.
- Where: `#alignment`.
- An old run opens with its steps, rollouts and output model. It can't be started or resumed, and the method is no longer offered.

### LA-06 Invite teammates with a role
**As a** workspace admin, **I want** to invite as many teammates as I need, each with a role, **so that** the whole team works in one workspace and only the right people can change things.
- Where: Home, Team access. Owners and admins can invite.
- I enter an email, pick a role (viewer, reviewer, engineer, manager or admin) and read what that role can do. I can never grant a role above my own, and nobody is invited as owner.
- I share a one-time code that expires in 72 hours. If the server has email set up (`MODELANVIL_SEND_INVITE_EMAIL=1`), the code is also emailed.
- Many invitations can be pending at once. Inviting the same email again replaces its code. Members and pending invitations are listed with their roles.
- I can change a member's role or remove them. I cannot change or remove someone above my own role, and the last owner always stays.
- **Limit:** a workspace holds at most 50 members plus pending invitations by default (`MODELANVIL_WORKSPACE_MEMBER_LIMIT`, 0 for no limit). An email that already has an account elsewhere cannot be invited yet.

### LA-07 Open a labeling room for any kind of file
**As a** team member, **I want** to drop files and ask one question about them **so that** the team can start labeling in a minute.
- Where: Label (`#label`), in the main menu. I drop, choose or paste images, SVG drawings, video, audio, or text in CSV, JSON, JSONL and TXT files. Kinds can be mixed in one room.
- I write the question, pick how to answer (choose a label, mark parts, or write) and add labels. Everything else has a default.
- The room says how many items came in, which were already there, and which files were left out and why.
- An SVG is cleaned of scripts and outside addresses before anyone sees it.

### LA-08 Label fast, on my own part
**As a** team member, **I want** each item to come to me with my hands on the keyboard **so that** labeling is quick and nobody does the same item twice by accident.
- Number keys answer, 0 is "Can't tell", Enter finishes and the arrows skip and go back. In Hebrew the arrows follow the reading direction.
- An image takes boxes, a drawing takes its own shapes and groups, video and audio take a start and an end, video also takes a box on a frame, and text takes a selection. Marks can be made and changed without a mouse, except for choosing words in a text.
- When a room asks for more than one answer for each item, I do not see what teammates answered until I have answered. The same answers settle the item, and different ones wait under "to talk about".

### LA-09 Label together
**As a** team, **we want** to look at the same item at the same moment **so that** we agree on what the labels mean.
- "Label together" brings everyone who joins to the same item. We see who has answered, and the answers open when all of us are done, or when one of us presses "Show answers now".
- The same answer settles the item. When we differ, we see who said what, change our answers, or use one of them.
- A remark can become a rule for the whole room, and every screen shows it at once.
- A browser test runs three separate browsers through this.

### LA-10 See where we disagree, and use the labels
**As a** data curator, **I want** results and a file **so that** the labels are useful outside the room.
- Results show how often two people gave the same first answer, which labels the team mixes up, and each person's answers.
- Settled items download as JSONL or CSV, and boxes on images as COCO.
- A room of texts with one label each becomes an example set that a build can start from. Other rooms say that models built here can't learn from them yet.
- With a model's suggestions, results also show how often the model was right where nobody had seen its suggestion, and which labels it takes for another.
- Viewers can look at everything and change nothing. Reviewers can answer, settle and comment. Opening, changing and deleting a room needs an engineer or above.

### LA-11 Let a model suggest, and stay the one who decides
**As a** team, **we want** a model to suggest labels by our rules **so that** we spend our time on the hard items.
- In a room with texts, an engineer or above presses "Let a model suggest labels" and picks a model. The window says whether it runs on this computer or what its provider receives. Nothing outside is chosen for us.
- A suggestion is marked as one. Enter accepts it and a number key answers something else. Items the model is not sure of come first.
- "Answer alike items at once" shows texts the model gave the same label. Those unlike the rest are set apart and not ticked. What I leave ticked is saved as my answers.
- On about one item in eight I answer before I see the suggestion, so the results can say how good the model is. In a round together nobody sees it before the answers open.
- The model learns from our answers and rules as we go. Where it keeps taking one label for another, it can write a rule, which I change and add for the whole room.
- Answers given after seeing a suggestion can train a model, but a build never puts them in its blind test.
- **Limit:** suggestions read text only, for choosing labels and marking words. They are made while somebody who may change the room has it open.

---

## 12. Retrieval and context

### RC-01 Build a searchable knowledge base
**As a** model builder, **I want** to import documents and build an index **so that** a model can answer from my sources.
- Where: `#rag`.
- I import documents, build an index with source-linked chunks, and run lexical, semantic or hybrid queries to see ranked chunks.
- A local embedding index can be built from a pinned embedding model.
- A knowledge folder can sync and re-index automatically when files change.

### RC-02 Compare answers with and without evidence
**As a** model builder, **I want** the same question answered with no evidence, retrieved sources or chosen evidence **so that** I see what retrieval adds.
- I choose retrieval mode, overflow policy and output reserve; answers show their citations.

### RC-03 Design and test context recipes
**As a** model builder, **I want** to compose instructions, examples and evidence as typed blocks **so that** I control exactly what the model sees.
- Where: `#context-lab`.
- The compiler shows the exact compiled input, estimated tokens, and which blocks were kept or omitted.
- Paired experiments compare two recipes on the same frozen cases with the same model and decoding seed.

### RC-04 Document text and decisions
**As a** model builder, **I want** to read scanned documents and ask structured questions **so that** I can turn documents into data.
- Where: `#specialists`.
- OCR reads PNG, JPEG or scanned PDFs (up to 5 pages); structured decisions answer choice, score or yes/no questions as suggestions for review.
- **Limit:** OCR needs Apple Metal.

### RC-05 Speech generation
**As a** model builder, **I want** to generate short English speech **so that** I can try a speech model locally.
- Where: `#audio`. Up to 96 characters and 6 seconds with a pinned model; I can play the verified output and see its provenance.

---

## 13. Plugins

### PL-01 Install bundled plugins
**As a** workspace admin, **I want** ready-made plugins **so that** I can add data hygiene, metrics, tools, presets and planners without writing code.
- Where: `#plugins`.
- Bundled plugins can be installed one by one or all at once, updated, turned off and uninstalled. Only admins can change plugins.

### PL-02 Review what a plugin can do
**As a** workspace admin, **I want** to see a plugin's contributions and permissions before using it **so that** nothing surprises me.
- Review lists tools, recipe templates, evaluation metrics, training presets and panels, and where each appears.
- Permissions name sandboxed tool code and sandboxed panels; data-only plugins say "Nothing runs".
- Each plugin shows a content digest; runs pin it and stop if the plugin changes.

### PL-03 Use plugin contributions
**As a** model builder, **I want** plugin features where I work **so that** they feel built in.
- Tools appear next to MCP tools in the tools chat (need code execution turned on in Workspace settings).
- Recipes appear under Recipes; metrics in evaluation suites (stored frozen); presets under Fine-tune advanced settings; panels on Home, Evaluate, Recipes or Fine-tune.

### PL-04 Build my own plugin
**As a** plugin author, **I want** a starter and a check tool **so that** I can make a plugin quickly.
- I download a starter .zip with one of each contribution type, edit the manifest with editor completion from its schema, check and pack it from a checkout, and upload it.
- ModelAnvil validates it again on upload and shows what it can do.

---

## 14. MCP and agent access

### AG-01 Let an agent drive ModelAnvil
**As an** agent user, **I want** my AI agent to use ModelAnvil's tools **so that** it can find models and data, train, evaluate and deploy for me.
- Where: Settings > Connect agents.
- I copy the MCP server address and setup snippet into my agent.
- The first tool call opens a sign-in page in ModelAnvil (OAuth with PKCE).

### AG-02 Approve what an agent can do
**As an** agent user, **I want** to choose an agent's permissions **so that** it never does more than I allow.
- The consent page lists permissions (read; write models, datasets, training, evaluations; deploy) and warns when an app is self-registered.
- An agent never gets more than my own role.
- Connected agents are listed with their recent changes and can be disconnected.

### AG-04 Let an agent build a model from a sentence
**As an** agent user, **I want** my agent to describe and build a model for me **so that** "make me a ticket sorter" turns into a tested model without me clicking through the app.
- Tools: `describe_model` (sentence to spec, with guesses listed), `start_model_build`, `get_model_build` (waits up to 55 s, stops early when the build needs someone), `list_model_builds`, `change_build_test_case` (passes on my corrections to the blind test), `approve_model_build`, `cancel_model_build`. It has to ask the person who writes the examples and pass the answer; without it the start is refused with the options.
- By default an agent's build waits for the blind test to be approved and does not deploy. Deploying when the result is "Better than the base model" needs the deploy permission on that connection.
- The agent sees each step, the verdict, the scores, up to 20 test cases and where the model is served.

### AG-03 Give chat models outside tools
**As a** workspace admin, **I want** to connect remote MCP servers **so that** the tools chat can use them.
- Where: Settings > Connect agents, "MCP servers for chat".
- I add a server address (optionally with client ID and secret, or an API key); servers that need sign-in go through OAuth.
- I choose which tools chat can use; write tools always ask for approval.

---

## 15. Observability

### OB-01 Live logs
**As an** operator, **I want** a live log stream **so that** I can see what's happening as it happens.
- Where: `#observability`, Live logs.
- Logs cover requests, inference, training, evaluation, jobs and system events, with level, source and text filters, pause, clear and download.
- Prompts and message text are never logged.

### OB-02 Inference metrics
**As an** operator, **I want** latency and throughput for chat requests **so that** I can spot slow or failing models.
- Inference metrics show requests, error rate, p50 and p95 latency, tokens per second and tokens over the last hour, day or week, with charts and a per-model table.

### OB-03 Job timeline
**As an** operator, **I want** a timeline of every job and run **so that** I can see queue waits and long runs.
- The timeline shows each job from queued to finished, with queue wait as a dashed lead-in and progress for running work.

### OB-04 Prometheus metrics
**As an** operator, **I want** to scrape metrics **so that** ModelAnvil fits my existing monitoring.
- With `MODELANVIL_PROMETHEUS_TOKEN` set, `/metrics` serves HTTP, inference, run and training-step metrics behind a bearer token; otherwise it answers 404.

### OB-05 System monitor
**As a** model builder, **I want** a compact system monitor in the shell **so that** I can see machine load while training.
- The top bar has a system monitor and an active jobs drawer.

---

## 16. Operations: workers, budgets and audit

### OP-01 Register a local worker
**As a** workspace admin, **I want** to register compute on this computer **so that** jobs can run.
- Where: `#infrastructure`.
- I name a worker and pool, pick an installed runtime, and get a one-time credential and the command to run; the page waits for the first heartbeat.

### OP-02 Manage workers and pools
**As an** operator, **I want** to drain, enable and revoke workers **so that** maintenance doesn't break running jobs.
- Workers show pool, slots, last heartbeat, capabilities and observed capacity.
- Drain stops new claims while active jobs finish; pools can be drained or enabled; credentials can be revoked.
- Queued jobs show how long they waited and why.

### OP-03 Rent external compute
**As a** workspace admin, **I want** to rent GPU capacity or run a custom task plugin **so that** I can train beyond my own machine.
- Configured providers and task plugins appear on Infrastructure; charges and release are explained before allocation.

### OP-07 Train on my Kubernetes or Slurm cluster (Experimental)
**As a** workspace admin, **I want** to send training to my own GPU cluster **so that** big runs use the hardware my team already has.
- Flag: `MODELANVIL_EXPERIMENTAL_CLUSTER_CONNECTORS`. The operator installs a Kubernetes or Slurm connector in the server's plugin settings.
- Where: Infrastructure, External compute. I pick the connector, a worker pool, the number of GPUs and how long the worker may run.
- Kubernetes: each allocation is a Job running one ModelAnvil worker with the requested GPUs. Slurm: each allocation is an sbatch job, reached through slurmrestd or SSH with a checked host key.
- I can refresh the status, read the worker's latest output with credentials removed, and cancel it, which deletes the Job or runs scancel.
- Training workers reach the database and storage through settings the operator keeps on the cluster (a Kubernetes Secret or a Slurm env file).
- **Limit:** tested against simulated cluster APIs only. Each allocation runs one worker; a multi-node run is not split across nodes.

### OP-04 Queue and follow jobs
**As an** operator, **I want** a list of durable jobs **so that** I can create, follow and cancel work.
- Where: `#workflows`.
- Jobs show status, attempts and updates; I can create a job on a pool with a budget policy, and cancel jobs.

### OP-05 Set budgets
**As a** workspace admin, **I want** quantity budgets **so that** training and evaluation can't run away.
- Where: `#budgets`.
- Policies limit training steps, Dataset Bank records or evaluation cases per lifetime, month or day.
- Usage and recorded cost are shown by unit with currencies kept separate; the reservations ledger exports with filters.
- Low allowances (20% or less) are flagged.

### OP-06 Audit every action
**As a** workspace admin, **I want** an audit log **so that** I know who did what.
- Where: `#audit`.
- Events show time, action, resource, who did it and outcome, with filters and a scoped export; each event opens its resource and input snapshot.
- Who did it is the person's name, the key with the person who created it, the connected agent with the person who connected it, or the worker. Work nobody asked for at that moment says ModelAnvil and why. Names stay after a key is renamed or removed.
- Events from before names were kept say "Not recorded" when nobody was stored. Email addresses show only to administrators.
- Events hold IDs, counts and choices, not the names or text of builds, deployments, datasets or examples.
- Starting, approving, resuming, cancelling and using a build each leave one event, with the teacher and who receives the text.
- Events cannot be changed or removed, also after their workspace is deleted. Only a retention command removes old ones, and it leaves an event. `manage.py check_audit_history` checks the history; [Audit history](../engineering/audit-history.md) says what it cannot prove.

---

## 17. Desktop app

### DT-01 Install like any app
**As a** newcomer, **I want** a native installer **so that** I can run ModelAnvil without installing Python or Node.
- Installers exist for macOS (Apple Silicon), Windows and Linux (deb, rpm), built by CI.
- The installer carries its own Python runtime.

### DT-02 Live in the tray
**As a** model builder, **I want** ModelAnvil in the tray with start at login **so that** it's always ready.
- A tray icon and start at login are available; the workspace is private to one user.
- A splash screen shows while the backend starts; a startup error screen explains failures.

### DT-03 Train on my GPU from the desktop app
**As a** model builder, **I want** the desktop app to set up the training runtime **so that** I can train on my GPU without a terminal.
- The app installs the training runtime on demand and supervises the training service, including on Windows GPUs.

### DT-04 Update automatically
**As a** model builder, **I want** updates to arrive by themselves **so that** I always have the latest version.
- When the release is signed for updates, the app shows "update ready" and installs it.
- **Limit:** code signing and update signing need the owner's certificates before public releases.

### DT-05 Train on another computer at home (Experimental)
**As a** model builder with more than one computer, **I want** to send a fine-tune from my laptop to the desktop with the bigger GPU **so that** I train faster without uploading my data anywhere.
- Turning on helper mode on one computer shows a pairing code; the other computer finds it on the network and pairs by typing the code.
- A paired computer is a pool (`Home computer · name`) in Fine-tune, Advanced. Runs placed there train on it while datasets, checkpoints and the finished model stay on the computer that launched them, and give the same weights as a local run.
- Only computers on the home network can connect, over an encrypted connection pinned at pairing. Admins pair and remove computers; members can see them.
- Where: `#infrastructure`, Home computers.
- **Limit:** experimental (`MODELANVIL_EXPERIMENTAL_HOME_TRAINING` with `MODELANVIL_EXPERIMENTAL_SCALE_TRAINING`); one computer per run; not yet measured between two physical computers.

### DT-07 Back up my workspace and get it back
**As a** person who builds models on one computer, **I want** a full backup on another disk and a safe restore **so that** nothing I made is lost with the computer.
- Settings, **Back up and restore**, **Back up now**: the computer's own window asks for a folder once, then models, builds, data and settings are copied there and every file is checked.
- ModelAnvil can be used meanwhile. A later backup copies only new files.
- A password encrypts the whole backup. Without one, the screen says that anyone who can open the folder can read it and that saved sign-ins are left out.
- **Back up every week** waits while a build or training is running, and a missed week runs at the next quiet moment. A backup that failed or is late is shown at the top of the workspace with the reason.
- After the first finished build there is one reminder. It never returns once dismissed.
- **Check this backup** reads all of it and says what it holds, or why it can't be restored.
- **Restore…** names the workspace it will replace and asks first. ModelAnvil builds the restored workspace beside the current one and switches at a restart. The earlier workspace is kept until I remove it, and comes back by itself if the restored one doesn't start.
- Builds that were running when the backup was made are stopped and can be carried on from their page. The result lists sign-ins to set up again.
- Only the workspace's owner and administrators can use it. Only an owner can restore, or remove a replaced workspace. Every action is in the audit log.
- **Limits:** training software, downloaded starter models, logs and pairings with other computers and phones are not in a backup. A backup on the computer's own disk does not help when the computer is lost, and the screen says so. Servers use [their own backup command](../self-host-install.md).

### DT-08 Change the key that protects my saved connections
**As a** person whose computer or backup may have been copied, **I want** to give my saved connections a new key **so that** the old one opens nothing here and I don't have to connect everything again.
- Settings, **Key for saved connections** names every saved connection. **Change the key** moves them and says for each whether it moved.
- If ModelAnvil stops halfway, connections keep working and **Finish the change** carries on.
- Earlier backups with a password still restore. Earlier model passports still show as issued here.
- I can also sign passports with a new key. Earlier ones then show that they were signed here before the change, and the history records it.
- Only an owner can use it. Servers use [their own command](../engineering/changing-keys.md).
- **Limit:** a copy that someone already has still opens with the old key, so the sign-ins must also be replaced at the services, and the screen says so.

### DT-06 Run evaluations on a phone while it charges (Experimental)
**As a** model builder, **I want** my phone to answer evaluation cases overnight while it charges **so that** a spare device checks my small model without tying up my computer.
- Infrastructure > Phones > Add a phone shows an address and a one-time code; the phone opens the address in its browser, the code is filled in, and it pairs. Nothing is installed on the phone.
- The phone gets a pool (`Phone · name`). An evaluation queued there is answered on the phone and scored on the computer, with the same answers as on the computer.
- It works only while charging and at 30% battery or more; unplugged, it stops and hands its case back. It rests when it slows from heat or the battery falls while plugged in. Where the browser can't read the battery, I confirm it is plugged in.
- The phone's row shows its state, battery, speed, cases done and why it is resting. Admins add and remove phones; members can see them.
- Where: `#infrastructure`, Phones.
- **Limit:** experimental (`MODELANVIL_EXPERIMENTAL_PHONE_HELPER`); Llama, Mistral and Qwen2 models up to 400M parameters, greedy decoding; a few tokens a second; not yet tried on a physical phone.

---

## 18. Settings and privacy

### ST-01 Appearance
**As a** model builder, **I want** to choose theme and density **so that** the app suits my eyes and screen.
- Settings > Appearance offers light and dark themes, comfortable and compact density, fun touches and sounds.

### ST-02 Privacy and offline mode
**As a** workspace admin, **I want** to control what leaves the computer **so that** private data stays private.
- Where: Settings > Workspace settings.
- A connected model does nothing until an administrator ticks it. Then it can answer in chat, write training examples and judge them, and the page says it receives that text over the internet.
- "Run this project offline" stops connected models, connected tool servers, downloads and publishing for the project; allowed destinations may read models and datasets but never receive examples.
- "What is stored, and for how long" lists every kind of text and record in the project: where it is, how long it stays, how many there are, when it was last cleaned, and where to delete it. What is past its limit is hidden at once and removed within a day while ModelAnvil runs, and the page names what it could not remove.
- I set one limit for reported failures, model memory text, app feedback and measurements. A shorter limit first shows how many items it removes, and nothing changes until I agree.
- I can let ModelAnvil delete builds nobody has used for 30 to 365 days. It is off until I tick it. Home names the builds seven days before, with "Keep" on each, and a model that is live, on trial or that I can go back to is never deleted.
- The page says what deleting here does not reach: earlier backups, exports, published models and copies others took.
- "Download safe diagnostics" exports build identity, policy and job counts only.
- I can save my own OpenCode API key to use its paid open models without the OpenCode app. It is checked, stored encrypted for this project, never shown again (only its last four characters), and "Remove key" deletes it.

### ST-03 Local measurements
**As a** workspace admin, **I want** local workflow measurements **so that** I can see time to first decision without sending telemetry anywhere.
- Where: Settings > Workspace settings.
- Measurements show completed decisions, accepted candidates and first-visit-to-first-decision time; no prompts, content or credentials are recorded.

### ST-04 Connections and sign-out
**As a** model builder, **I want** to manage organization connections **so that** I can work across workspaces.
- Settings lets me connect an organization by API key, refresh the workspace, disconnect this browser, see build information and sign out.
- I stay signed in after an update and after closing the browser. The page itself keeps no key: the browser holds it in a cookie that scripts cannot read.
- Two tabs can show two workspaces at the same time.

---

## 19. Accessibility and languages

### AX-01 Work entirely from the keyboard
**As a** keyboard user, **I want** every feature to work without a mouse **so that** I can use ModelAnvil fully.
- "Skip to content" is the first control; `?` opens the keyboard shortcuts dialog.
- Tabs move with arrow keys (right-to-left aware), Home and End; Escape closes dialogs, menus and panels.
- Focus returns to the control that opened a drawer or dialog.

### AX-02 Screen reader support
**As a** screen reader user, **I want** clear announcements **so that** I know what changed.
- Page changes and streamed chat replies are announced; the chat transcript is a log region.
- The composer is marked busy while a reply streams.
- Every page passes automated WCAG 2.2 AA checks in light and dark themes, checked in CI.

### AX-03 Readable contrast
**As a** user with low vision, **I want** sufficient contrast **so that** text and controls are easy to see.
- Colour tokens are checked by a contrast test in CI, including button gradients and control borders.

### AX-04 Use ModelAnvil in my language
**As a** non-English speaker, **I want** the interface in my language **so that** I can work comfortably.
- English, Hebrew, Spanish and German cover every screen; the language choice is remembered.
- Hebrew uses a full right-to-left layout.
- Status names, recommended models, what the check of a file of examples found, and a build's plan, steps and notes follow the chosen language too.
- **Limit:** error messages from the server and text from models stay in their original language.

### AX-05 Phone-friendly layout
**As a** model builder on a phone, **I want** a usable small-screen layout **so that** I can check runs on the go.
- The navigation collapses into a menu; content behind the open menu is inert.

---

## Keeping this file current

- Add or update a story in the same pull request that adds, changes or removes a feature.
- Keep story IDs stable; retire an ID rather than reuse it.
- Write stories in the user's words, describe behaviour that can be checked in the app, and mark experimental features and limits.
