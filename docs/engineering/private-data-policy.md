# Private data policy

First written 23 October 2026 (TASK-48) · Checked against the code 27 December 2026 (MA-18)

Your examples, conversations and models stay on the computer that runs ModelAnvil, or on the servers its operator chose. Training, evaluation, retrieval and chat with a local model make no outside connection. Text leaves only when somebody turns one of the connections below on.

The most important one is a **connected model**: a model on another company's computers. An administrator has to tick it first under Settings > Privacy and data. A ticked model can then answer in chat, write training examples for a build, and review those examples. It receives the text of those requests over the internet. Nothing is ticked at the start.

This policy covers the connections ModelAnvil itself makes. It is not an operating-system firewall, and it does not limit Python plugins or custom code an operator installs.

## Every outside connection

"Stop it" names the setting or the action. `MODELANVIL_OFFLINE=1` is the installation's offline mode. "Project offline" is **Run this project offline** under Settings > Privacy and data. A test (`modelanvil/core/test_offline.py`) fails when a module that can open a connection is missing from this table.

### Text you wrote, examples and models

| What leaves | When | Who receives it | Stop it | Code |
| --- | --- | --- | --- | --- |
| **Chat with a connected model:** the system prompt and the conversation | You choose a connected model in Chat and press Send, or an app or agent you gave access asks it a question | That model's provider | Untick the model, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/runners/external_inference.py`, `modelanvil/runners/opencode_key.py`, `modelanvil/runners/opencode.py` |
| **Writing examples for a build:** the job description, its rules and labels, and requests for new examples | A build whose starter chose that connected model, or the example writer in Fine-tune with one. A build does not start until somebody chose, and keeps to that choice | That model's provider | Choose a model on this computer, untick the model, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/builds/teachers.py`, `modelanvil/builds/teacher.py`, `modelanvil/builds/asking.py` (`chat_with`) |
| **Judging examples for a build:** each example that was written, with the job description. Some become the blind test | The same build. The teacher that writes also judges | That model's provider | The same | The same |
| **Suggesting labels in a labeling room:** the question, labels and rules, the room's texts, and the team's answers and remarks on them. Never images, drawings, video or audio | An engineer or above chose that connected model in the room and pressed Start suggesting. It goes on while somebody who may change the room has it open | That model's provider | Press Stop suggesting, choose a model on this computer, untick the model, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/labeling/suggesting.py`, `modelanvil/api/views/labeling.py` (`asking`) |
| **Publishing a model:** the files, name and model card you choose to publish | You press Publish on a finished run, or an operator runs `publish_cpu_export` | Hugging Face | Do not publish, untick `https://huggingface.co`, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/runners/hub_publish.py`, `modelanvil/runners/training/hub_publish_worker.py`, `modelanvil/runners/training/hub_export_worker.py` |
| **Connected tool servers:** the tool's name and the inputs the model fills in, which can contain words from the conversation | Chat or an agent uses a tool from a server an administrator connected | That server | Disconnect it, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/agent_access/remote.py`, `modelanvil/agent_access/safe_http.py` |
| **Web search:** the search text only | Somebody searches in a research session, after the operator set `MODELANVIL_WEB_SEARCH` | The search provider the operator chose | Untick its address, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/rag/web_search.py` |

### Downloads and sign-in, without your data

| What leaves | When | Who receives it | Stop it | Code |
| --- | --- | --- | --- | --- |
| **Models and datasets:** the search text, the repository or address, and your Hugging Face or source token if you saved one | You search for, open or import a model, dataset, repository or web page | Only the allowed destinations of the project | Untick destinations, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/core/privacy.py`, `modelanvil/runners/model_catalog.py`, `modelanvil/runners/hub_accounts.py`, `modelanvil/data/bank/acquisition.py`, `modelanvil/data/connectors/crawler.py`, `modelanvil/data/connectors/repository.py` |
| **Starter models:** only the file names | The model is missing and the installation's owner presses **Download the starter model** once on Get started, or the operator sets `MODELANVIL_PUBLIC_MODEL_DOWNLOADS=1` | Hugging Face | Do not press it, `MODELANVIL_PUBLIC_MODEL_DOWNLOADS=0` or `MODELANVIL_OFFLINE=1` | `modelanvil/runners/training/managed.py` |
| **Retrieval models and benchmark data:** only the file names | An operator runs the download command | Hugging Face or the benchmark's host | Do not run it or `MODELANVIL_OFFLINE=1` | `modelanvil/rag/embedding_model.py`, `modelanvil/rag/embedding_adapter.py`, `modelanvil/rag/decoder.py`, `modelanvil/rag/benchmark_corpus.py`, `modelanvil/rag/benchmark_expanded.py` |
| **Desktop training runtime:** only package names | The owner presses Install for the training runtime | The Python package index, and on Windows the PyTorch download site | Do not install it or `MODELANVIL_OFFLINE=1` | `modelanvil/desktop_runtime.py` |
| **Update check:** nothing about you or your work. GitHub sees the network address, as any website does | Somebody opens the version panel or runs `check_updates`. The desktop app also checks every few hours and downloads the update | GitHub | `MODELANVIL_UPDATE_CHECK=0` for the server's check, the tray's automatic check for the desktop app, or `MODELANVIL_OFFLINE=1` for both | `modelanvil/version.py`, `desktop/src-tauri/src/updater.rs` |
| **OpenCode key check and model list:** the API key | An administrator saves a key, and when the list of models is refreshed | OpenCode | Remove the key, project offline or `MODELANVIL_OFFLINE=1` | `modelanvil/runners/opencode_key.py` |
| **Another app signing in:** only the address of the app's own public description | Somebody connects an app that identifies itself by a web address | The host of that address | `MODELANVIL_OFFLINE=1` | `modelanvil/agent_access/client_metadata.py` |

### Services and computers you run or rent

ModelAnvil uses these because its operator or owner set them up. Your data goes to them by design, so choose and secure them yourself. Offline mode does not cut an installation off from its own database, file store or mail server.

| What leaves | When | Who receives it | Stop it | Code |
| --- | --- | --- | --- | --- |
| **Database, message broker and file store:** all stored work | Always, when the operator configured remote ones | The operator's servers | Use local ones (the desktop app does) | `modelanvil/settings.py`, `modelanvil/artifacts/storage.py` |
| **Invitation and password emails:** the address, the workspace's name, the role and a one-time code | Only with `MODELANVIL_SEND_INVITE_EMAIL=1` or `MODELANVIL_SEND_RESET_EMAIL=1` | The operator's mail server, then the person's mailbox | Leave them unset. The code is then shown on screen instead | `modelanvil/api/views/accounts.py` |
| **Rented and cluster computers:** what the job needs, such as the dataset and the model | Somebody starts a computer from a provider the operator installed | RunPod, or the operator's Kubernetes or Slurm cluster | Do not install a provider. `MODELANVIL_OFFLINE=1` refuses new computers, while checking and stopping one that is already running still works | `modelanvil/compute/service.py`, `modelanvil/compute/runpod.py`, `modelanvil/compute/cluster_http.py`, `modelanvil/compute/slurm.py` (over SSH), `modelanvil/compute/remote_gpu.py` |
| **Workers:** the jobs they claim | A worker is registered with this server | The computer that runs the worker | Remove the worker | `modelanvil/worker_agent.py` |
| **Home computers and phones** (experimental): the training or test job | Somebody paired one | That device, on the local network | Unpair it | `modelanvil/compute/home_client.py` |

`modelanvil/cli/client.py` is the `anvil` command, which talks to your own ModelAnvil server. `modelanvil/runners/gguf_runtime.py` and `modelanvil/runners/vulkan_runtime.py` talk to a model server they start on the same computer. `modelanvil/head_to_head/tasks.py` and `modelanvil/head_to_head/contestants.py` are a research command that is off by default. It sends a public benchmark to the model named on its command line, and never your data.

ModelAnvil has no analytics and no support upload. **Download safe diagnostics** saves a file in your browser with the build identity, the policy in force and job counts by status. It holds no prompt, answer, sample, upload, credential, raw log or free-form error (`modelanvil/api/views/privacy.py`).

## What a build sent, and the check that a local one sends nothing

Every build keeps a record of its calls to connected models: the provider and address, whether the call was for writing or checking examples, how many calls, how many failed or were asked again, which kinds of text they carried, and the first and last time. A call is written down before it is sent, so one that fails or is cut off still counts. The text itself is not in the record. Builds that started before this existed say "not recorded". The build's page shows it as **What left this computer**, and the API as `sent`. Published model files are listed apart, because downloading them sends none of the build's text. ModelAnvil cannot check what a provider does with text after it arrived.

`scripts/local_only_build.py` runs a complete build that stays on this computer, in the same processes a person's build uses, while every outside connection from them is refused and written down. It fails and names the address if anything tried. CI runs it with `--tiny`, a random model on the CPU with stand-in examples. On a computer that can train, `--model-dir` runs the real build and `--result` saves a dated record with the version. It watches Python processes; a program it cannot see into fails the check, except a few that only read hardware details. Code: `modelanvil/builds/sent.py`, `tests/local_only/`.

## Who can change it

Settings > **Privacy and data** shows the policy in force. Anyone who can view the project can read it and download diagnostics. An administrator can tick connected models, shorten the list of destinations, turn on project offline and change retention. A project can never allow more than the installation does. Policy changes are audited with flags and counts, without credentials or addresses.

`GET /api/v1/privacy/` reports the same (`project_policy()` in `modelanvil/core/privacy.py`). `external_generation` and `external_judges` are true only while at least one connected model is ticked and neither offline mode is on.

## Model and dataset destinations

The default installation acquisition list is `https://huggingface.co`, `https://us.aws.cdn.hf.co`, `https://us.gcp.cdn.hf.co`, `https://cdn-lfs.huggingface.co`, `https://cdn-lfs-us-1.hf.co`, `https://cas-bridge.xethub.hf.co`, `https://cdn-lfs.hf.co`, `https://api.github.com`, `https://raw.githubusercontent.com`, `https://github.com` and `https://archive.ics.uci.edu`. Projects without a saved policy inherit this list. Review and restrict it before private use. Only GET and HEAD requests without a body are allowed, so these destinations never receive your examples.

Set `MODELANVIL_ACQUISITION_ORIGINS` to a comma-separated exact-origin subset or an explicitly reviewed replacement. An empty value permits no source hosts. `MODELANVIL_OFFLINE=1` refuses every connection in the first two tables for every project. Project offline refuses the ones that belong to that project. Neither removes files that were already downloaded.

Every redirect is checked against the effective policy, and credentials are stripped on a change of origin. Ambient proxy/netrc credentials and SDK cookies are disabled. The pinned Hugging Face 1.x SDK uses a guarded HTTPX client with request and redirect checks; native Xet transfer and Hub telemetry are disabled. Shared SDK sessions recheck current scope and restrictions before each request and refuse lost scope. Already-started responses are not retroactively cancelled; updated restrictions apply to subsequent requests. HTTP is accepted only for loopback development with Django DEBUG enabled. Custom transports supplied by trusted code remain the operator's responsibility.

Code: `modelanvil/core/privacy.py`.

## What is stored, and how it is deleted

Every place that holds words of a person, an app or a model, and every name or address, belongs to one kind below. The first column is the name the API uses. Settings > Privacy and data shows the same list with the number of items and the last clean-up. The code list is `modelanvil/ops/stored_text.py`, and `modelanvil/ops/test_stored_text.py` fails when a table gets a text column that is not on it.

| Kind | What it is for | Where | How long | How it is deleted |
| --- | --- | --- | --- | --- |
| `builds` | A described model: its description, examples, blind test, answers and result | Database, and files for what it trained on | Until deleted. An administrator can add a limit for builds nobody uses, 30 to 365 days | "Delete this build" on the build's page, or that limit after a notice of seven days |
| `datasets` | Files people uploaded, prepared versions, their sources and recipe runs | Database and files | Until deleted | The delete button beside the dataset, a file through the API, or with the project |
| `conversations` | Chats, comparisons, ratings and presets | Database | Until deleted | "Delete" in Chat, or with the project |
| `examples` | Replies saved or corrected as training examples | Database | Until deleted | Through the API, or with the project |
| `captured` | Requests and replies of apps, recorded only while somebody turned that on for a model | Database | The newest 2,000 that nobody kept | Through the API, or with the project |
| `failures` | Answers somebody marked as bad | Database | The project's period | The clean-up service |
| `model_memory` | Questions and answers a live version learned from | Database | The project's period; counts and scores stay | The clean-up service |
| `feedback` | Feedback apps sent with text, and its labeling files | Database and files | Its own period, at most the project's | "Delete" on the event, or the clean-up service. A receipt without text stays |
| `measurements` | Fixed events and milliseconds, no text | Database | The project's period | The clean-up service |
| `replays` | Answers kept in case an app repeats a request | Database | 7 days | The clean-up service |
| `uploads` | Parts of files that were not uploaded completely | Files | 24 hours, then one day | The clean-up service |
| `knowledge` | Documents, their search index, questions, answers and research | Database and files | Until deleted | With the project |
| `tests` | Test questions, expected answers, a model's answers and scores | Database | Until deleted | With the build or the project |
| `labels` | Labeling rooms with their items, answers, calibration answers, a model's suggestions, comments and rules, and labeling tasks | Database and files | Until deleted | A room, with its files, on the Label page. The rest with the project |
| `models` | Names, settings, metrics and logs of models, training, deployments and releases. Saved scratch plans and custom runners include the creator and command settings | Database and files | Until deleted | Delete a saved plan or runner in Training. Other records go with the build or project |
| `work` | Instructions and results of background jobs, and requests answered by a model without their text | Database and files | Until deleted | With the build or the project |
| `people` | Names, email addresses, keys (hashed or encrypted), project goals, connected apps and computers | Database | Until an administrator removes them | On the page of the person, key, app or computer |
| `history` | Who did what and when, with ids, names of actors and counts | Database | Always. Only a retention command of the operator removes old events, see [Audit history](audit-history.md) | Not by the app |

Local log files under `logs/` in the data folder hold times, states and types of errors. Backups hold a copy of everything above and stay until you delete them.

## Collection, retention and deletion

Local interaction measurements contain only fixed event/session/project identities, event kind and approximate active milliseconds. There is no free-form metadata field or external analytics sink. The retention period is 1–365 days, default 30. 

A clean-up service keeps every time limit. Data past its limit is hidden at once from lists, details, exports, training and model memory, and removed from the database and the file store within 24 hours of running time:

| Data | Time limit | What is left |
| --- | --- | --- |
| Reported failures | The project's retention period, from the report. A shorter period also applies to stored ones, a longer one does not bring time back | Nothing. A fix or test made from one is your own data and stays |
| Model memory: questions and answers | The project's retention period, from the version going live | The counts, scores and reasons |
| Interaction measurements | The project's retention period | Nothing |
| Saved answers for repeated requests (`Idempotency-Key`) | 7 days | Nothing |
| App feedback with text | Its own period, at most the project's | A receipt without text |
| Unfinished uploads | 24 hours for the upload, then one day for its parts and for half-written files | The record that there was an upload. A dataset download that was paused for longer fetches its parts again |

The desktop app looks a minute after it starts and then every minute for what is due; each kind runs every 6 hours, and again after 30 minutes when something could not be removed. A computer that was off catches up at its next start. `run_local` does the same in its build runner. The Docker setups have a `cleanup` service. Any other server should keep `manage.py run_cleanup --loop` running beside the API, or run `manage.py run_cleanup` at least every 6 hours. Several may run at once: each run belongs to one process, and every removal checks the limit again.

`GET /api/v1/privacy/kept/` returns the list with its limits, counts and last clean-up. With `?period_days=7` it also says how many items of each kind a shorter period would remove, and the screen shows that before you can save. `PATCH` changes a limit: `period_days`, `unused_build_days` (or `null` for none), and `agreed`, the number of items you were told about; when more than that would go, nothing is saved and the new count comes back. Only an administrator can change a limit, and only an administrator sees counts that belong to the whole workspace.

**Unused builds** stay until somebody deletes them, unless an administrator sets a limit. A build is unused when it is not working, nothing was done with it, and its model answered nothing for that long. A model that is live, on trial, or that a deployment can go back to is never removed, and neither is one another training still needs. Home shows the builds that are due within a week, with **Keep** beside each. The seven days start when an administrator had that notice on screen, so an app nobody opened removes nothing. Changing the limit announces everything again. The removal itself is the one described under "Deleting a build", without the person's own dataset. Code: `modelanvil/builds/unused.py`.

`GET /api/v1/privacy/clean-up/` reports each kind with its state, time, counts and the type of an error, without text. A clean-up that removed something leaves one audit event with a count. Audit events are never removed by it. Older backups keep what they held until you remove the backup.

Code: `modelanvil/ops/cleanup.py`, `modelanvil/runners/failure_inbox.py`, `modelanvil/runners/model_memory.py`, `modelanvil/annotation/feedback.py`, `modelanvil/artifacts/transfers.py`.

The project administrator can also remove expired measurements by hand: POST exactly `{"confirm":"delete_expired_measurements"}` to `/api/v1/privacy/purge-measurements/` after reviewing the current period. The operator command below previews all eligible measurements. Adding `--apply` explicitly deletes them:

```sh
.venv/bin/python manage.py purge_expired_measurements
```

Code: `modelanvil/api/views/privacy.py`, `modelanvil/core/management/commands/purge_expired_measurements.py`.

### Deleting a build

An open build has **Delete this build** (`/api/v1/model-builds/{build_id}/deletion/`). GET lists what goes and what stays with the reason; POST with the digest of that list starts the deletion, and a list that changed is refused. It needs the engineer role.

| Goes | Stays |
| --- | --- |
| The build with its description, examples, test cases and answers | The base model |
| Datasets the build made, its training runs, jobs, checkpoints and model version | Anything another record still uses, with what uses it |
| Its blind test when no other build or model was scored on it | The person's own dataset, unless it is ticked and nothing else uses it |
| Its access keys, saved answers and evaluations of its model, copies in saved API replies | One audit event with who, when and the kinds of record, without text |

The key is switched off first, and running work is stopped and waited for. All records then go in one transaction that also writes down the files to remove, so a stop at any point is carried on by the clean-up service or by "Try again" without leaving a file behind. A table the deletion does not know counts as a use, so it keeps too much, never too little.

A build that something still needs, such as a next version that is being built from it, is refused as a whole: the list names what needs it, and nothing is deleted or reported as deleted. A blind test that later versions share stays with them and does not hold back the build that wrote it.

A next version of a model is trained on a copy of the rows of the version before it, so those rows stay with it. The list names those versions. A deletion does not reach backups made earlier, files that were exported or uploaded, copies teammates took from the exchange, or text a connected model already received. Audit events from before names were left out of them can still hold the name of a build or deployment. SQLite's pages are overwritten and its log is emptied; a disk or a server database may keep old blocks until they are reused.

Code: `modelanvil/ops/deletion.py`, `modelanvil/builds/removal.py`.

### Deleting data, chats and projects

Every deletion runs the same steps as a build's: list, stop the work, remove the records in one transaction, remove the files, and carry on after a stop. A file goes only when no other record names the same stored bytes, for the local store and for S3. `modelanvil/ops/test_leftovers.py` puts one unique word into each kind of item, deletes it, and searches every table and every stored file for it.

| What | What goes with it | What stops it, or stays |
| --- | --- | --- |
| A dataset (`/api/v1/datasets/{dataset_id}/deletion/`) | Its versions, uploaded and prepared files, and the records of preparing them | Anything still at work on it, or still needing it, stops the deletion and is named. Finished training, builds and models that learned from it are listed; it goes only when the person chooses that they stay without their data (`models_stay`) |
| A draft version | Its files | A published version goes with its dataset |
| One uploaded file | Its bytes and unfinished parts | A file that something uses is refused, with what uses it |
| A chat | Its messages, ratings, comparisons, and pictures no other chat shows | A comparison that is part of a review stays with the review, and the answer names it. An example saved from the chat is the person's own copy |
| A project (`/api/v1/projects/{id}/deletion/`) | Every record and file that belongs to it, its keys, live models and running work | Only an owner can, after the full list and typing the project's name. The only project of a workspace can't be deleted, and neither can one that another project still uses something from. Other projects, people and workspace settings never change |

A home computer that is unpaired removes the files only that ModelAnvil used, and while the helper runs it looks every hour for files nobody used for a long time.

Code: `modelanvil/artifacts/removal.py`, `modelanvil/runners/chat_removal.py`, `modelanvil/identity/removal.py`, `modelanvil/api/views/removals.py`, `modelanvil/compute/home_helper.py`.

Prompts, conversations, uploaded datasets, artifacts, annotations, comparisons and durable improvement decisions are intentional product records, separate from diagnostic collection. Existing authorized APIs govern their export, mutation and deletion. Records protected by lineage/integrity constraints can only be removed in the ways that kind of record allows. Saved decisions remain after interaction measurements expire. Backups and downloaded exports are under operator/recipient retention control. No diagnostic bundle is retained by the export endpoint, and responses use `Cache-Control: no-store`.

Default structured application and Django request/server logs omit message arguments, raw exception text, tracebacks, URLs and request bodies. They retain severity, logger, timestamps, validated identities, HTTP status and exception class. Inbound request IDs must be UUIDs. This deliberately reduces free-form debugging detail. Third-party process output, reverse-proxy access logs and custom operator handlers need their own configuration; they are excluded from the diagnostic export. Code: `modelanvil/core/logging.py`, `modelanvil/core/middleware.py`, `LOGGING` in `modelanvil/settings.py`.

## Project isolation and revocation

New knowledge bases inherit the selected project. Index APIs filter through current knowledge-base permissions. An existing retrieval engine rechecks the current index state, current knowledge-base grant, source revocation and deletion tombstones before retrieving chunks; cached engine construction cannot preserve a revoked permission. Saved comparisons also require current access to both model versions. Existing annotation, artifact-download and worker-grant isolation controls remain in effect.

The additive migration preserves existing knowledge bases with no project as tenant-shared. It does not guess their owner or silently transfer their content. Operators must review those legacy records before a private-project rollout. This compatibility boundary is material: legacy tenant-shared content is not newly isolated by this migration.

Code: `modelanvil/api/views/rag_views.py`, `modelanvil/rag/retrieval.py`, `modelanvil/rag/pipeline.py`, `modelanvil/rag/migrations/0003_private_data_policy.py`, `modelanvil/api/views/_workspace/comparisons.py`.

See the [verification report](verification/task48-privacy-2026-10-23/report.md) for executable offline evidence, permission checks and unqualified deployment boundaries.

## Optional compatible chat providers

The operator supplies `MODELANVIL_EXTERNAL_PROVIDERS` as a JSON object keyed by `tenant UUID:project UUID`, with up to 16 named targets per project. Each target contains exactly `name`, `endpoint`, `model` and `credential_id`. The separate `MODELANVIL_EXTERNAL_PROVIDER_KEYS` setting maps the same scope and credential ID to its Bearer secret; it is never returned by APIs, diagnostics or saved conversations. The setting name is recognized as secret by Django's error-reporting filter. No ambient environment proxy, netrc credential, cookie or cross-project credential fallback is used.

Example public target (substitute actual tenant/project UUIDs):

```json
{"TENANT_UUID:PROJECT_UUID":{"reference":{"name":"Team reference","endpoint":"https://provider.example/v1/chat/completions","model":"explicit-model-revision","credential_id":"team-reference"}}}
```

The corresponding secret mapping has the same scope and `team-reference` key. Provision it through the deployment's secret environment mechanism. HTTPS is required, with no embedded credential, query or fragment; literal loopback HTTP is permitted only with DEBUG for local qualification. Browser/API callers cannot supply arbitrary endpoints or keys. Configure another target to select a different endpoint/model/credential combination.

Settings > Privacy and data lists the public installed targets for this project. A project administrator explicitly enables target UUIDs; default approval is empty. Acquisition approval never enables external generation. Chat lists only enabled targets, shows endpoint/model/credential ID before Send, and uses the provider's native template. The operator and project restrictions are rechecked before connection and before each published event. Revoking the API key, role, project target, offline flag or credential/configuration stops subsequent publication and closes the upstream response; already sent content cannot be recalled from the provider.

Only bounded text completion is supported: at most 256 output tokens requested, 32,000 input/output characters, one response, a 256 KiB upstream stream envelope, 64 KiB per buffered event, 10-second socket timeout and a 30-second read-loop deadline. Redirects are refused, including same-host redirects. Unsupported tools, changed reported model identity, malformed usage and incomplete streams fail closed; upstream error bodies are withheld. Cancellation closes the response. Missing token usage remains unavailable; provider-reported counts and model names are recorded as reported, without independent token/weight verification or invented billing amounts. An upstream read can remain blocked for its socket timeout after the read-loop deadline.

External arena comparisons persist the exact public target snapshot, requested/reported model identifiers, inputs, settings, output digests, usage and latency. A provider selector or reported model name does not establish immutable upstream weights. Votes are informal product preferences. External pairs cannot enter the local model review workflow, independent held-out evaluation or release qualification through an arena vote. The actual Mac transport proof uses a self-hosted compatible endpoint on loopback; it makes no third-party provider, network residency or production claim.

Code: `modelanvil/runners/external_inference.py`, `modelanvil/api/views/_workspace/comparisons.py`, `modelanvil/settings.py`.

## Optional inference replay cache

`Idempotency-Key` opts a completion into a scoped durable replay cache containing its generated response, original request ID and measured usage. It stores no raw input prompt. Normal inference records continue to retain input/output digests and usage rather than text. Completed retries for seven days return the original output and usage after current access checks, without another generation or ledger charge. Incomplete/failed requests never become successful cached output. Expired completed bodies are removed by the clean-up service, on key reuse, or by `purge_expired_inference_replays --apply` (preview without the flag). Pending interrupted-key metadata and ordinary product/measurement history have their existing retention. Requests without a key do not opt into output caching. Code: `modelanvil/runners/inference_replay.py`, `modelanvil/core/management/commands/purge_expired_inference_replays.py`.

## Models through OpenCode

With `MODELANVIL_OPENCODE=1` (the desktop app's default; a server stays off, because everyone on it would use its owner's account) ModelAnvil lists models of the OpenCode program installed on the same computer: families such as DeepSeek, Qwen, Kimi, GLM and MiniMax, plus the free ones. A name does not make a model open: only models on a [reviewed list](model-terms.md) are described as having published weights, and the others are shown as unknown. OpenCode's own terms, read on 27 December 2026, do not allow using its answers to develop models that compete with it or with the models it offers, whatever the model's license says. The start screen shows this next to each teacher, with a link. `MODELANVIL_OPENCODE=0` turns it off, and so does offline mode.

- ModelAnvil starts the unmodified `opencode run` once per question and never reads its sign-in or keys. The free models only answer OpenCode itself, which is why it goes through the program.
- Every tool is denied, the working folder is an empty temporary one, project configuration is ignored, and `{file:...}` or `{env:...}` in a prompt is sent as plain text. Questions are not kept in the person's OpenCode history: version 1 runs without one, and with version 2, which needs its database for the sign-in, the session is deleted right after the answer. If the computer stops in between, an archived session named "ModelAnvil" stays.
- OpenCode normally adds the person's own instructions to every question (`~/.claude/CLAUDE.md`, the `AGENTS.md` and settings in its own folders). ModelAnvil gives it an empty settings folder instead, so those files, plugins and connected servers are left out, and a provider set up only in OpenCode's settings file is not used. OpenCode itself still adds the model's name, the temporary folder's path, the platform and the date.
- Nothing is sent until a project administrator ticks a model under Settings > Privacy and data. Some free models keep prompts and learn from them, so don't use those with private data.
- The program has no seed or answer-length setting, so `seed` and `max_tokens` are not applied. Each answer takes about two seconds longer than a direct call.

Code: `modelanvil/runners/opencode.py`.

### A project's own OpenCode API key

A project administrator can save an OpenCode API key under Settings > Privacy and data (`/api/v1/opencode-connection/`). Then ModelAnvil asks OpenCode's hosted models directly, without the program, also on a server where `MODELANVIL_OPENCODE` is off. Only paid models are listed that OpenCode says have open weights or that are on the reviewed list; the free ones refuse every client but OpenCode itself. A model that both ways offer keeps one id, and the key is used for it. Each model must still be ticked before anything is sent.

A server with production settings refuses keys until its operator sets `MODELANVIL_OPENCODE_KEYS=1`, because a saved key lets a project send its prompts and examples to OpenCode. The desktop app and a development install allow them; `MODELANVIL_OPENCODE_KEYS=0` turns that off, and saved keys then stay unused.

- The key is checked once with OpenCode's usage address before it is saved. It is encrypted with a key derived from this installation's [key for saved connections](changing-keys.md) and the project, so it opens for no other project. Someone who can read both the database and that key can read it.
- No API response, audit entry, log line or workspace archive holds the key; the page shows its last four characters. [Changing the installation's key](changing-keys.md) moves it to the new one.
- It is sent only to `https://opencode.ai/inference`, and never follows a redirect. Refusals name the reason by HTTP status, without the provider's own words.
- Offline mode stops both the models and the key check. Removing the key deletes it here; delete it in OpenCode to stop it working elsewhere.
- OpenCode describes its Go plan as meant for coding agents, so use pay-as-you-go models for builds that write many examples. Thinking models get up to 4,096 more output tokens than `max_tokens`, because thinking counts towards the limit.

Code: `modelanvil/runners/opencode_key.py`, `modelanvil/api/views/opencode_connection.py`.
