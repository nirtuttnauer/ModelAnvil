# Plugins

Plugins let a project add capabilities to ModelAnvil without changing its code:
tools that chat models can call, data-prep recipe templates, evaluation metrics
and small UI panels. This page is the design and the authoring reference.

## Goals

- **Useful on day one.** A plugin is a folder with a manifest and a few text files.
  No build step, no Python package, no restart.
- **Safe by construction.** Plugin code never runs inside the API process or the
  web app's origin. It runs in the boundaries ModelAnvil already ships: the
  offline Python sandbox for tools, a pure declarative interpreter for metrics,
  the recipe validator for recipes, and an opaque-origin iframe for panels.
- **Reviewable.** Installing shows exactly what a plugin adds and which
  boundary each part runs in. A plugin cannot ask for anything the manifest does
  not declare, and the declared permissions must match its contributions.
- **Reproducible.** Every run freezes the plugin's content digest. A tool run
  fails closed if the plugin changes mid-run; an evaluation suite stores the
  metric definition itself, so its scores never drift when a plugin is upgraded
  or removed.

Non-goals for v1: plugins that open network connections, plugins that read
project data from panels, plugins that add training back-ends (compute
providers already have their own operator-installed `compute-plugins`).

## Anatomy

```
text-toolkit/
  modelanvil-plugin.json     # the manifest
  tools/count_words.py       # a tool handler (runs in the sandbox)
  recipes/clean-notes.json   # a recipe template (modelanvil.recipe.v1)
  panels/guide.html          # a panel (runs in a sandboxed iframe)
```

Limits: at most 32 files, 64 KB per file, 256 KB per plugin, UTF-8 text only.
Uploaded `.zip` files are capped at 512 KB and may not contain links, absolute
paths or `..` segments.

## Manifest (`modelanvil.plugin.v1`)

```json
{
  "$schema": "https://raw.githubusercontent.com/nirtuttnauer/ModelAnvil/main/docs/plugin-manifest.schema.json",
  "schema": "modelanvil.plugin.v1",
  "id": "text-toolkit",
  "name": "Text toolkit",
  "version": "1.0.0",
  "description": "Word counts and pattern search for chat models, plus a clean-up recipe.",
  "author": "ModelAnvil examples",
  "license": "Apache-2.0",
  "permissions": ["sandbox"],
  "contributes": {
    "tools":   [{"name": "count_words", "description": "...", "parameters": {"type": "object", "...": "..."}, "handler": "tools/count_words.py"}],
    "recipes": [{"id": "clean-notes", "name": "Clean notes", "description": "...", "recipe": "recipes/clean-notes.json"}],
    "metrics": [{"id": "token_f1", "name": "Token F1", "description": "...", "kind": "token_f1", "options": {"threshold": 0.5}}],
    "training_presets": [{"id": "quick-lora", "name": "Quick LoRA", "description": "...", "recipe": "lora_adapter", "steps": 200, "learning_rate": 0.0002}],
    "panels":  [{"id": "guide", "title": "Metric guide", "placement": "evaluation", "entry": "panels/guide.html", "height": 360}]
  }
}
```

| Field | Rule |
| --- | --- |
| `id` | `[a-z][a-z0-9-]{1,47}`, unique per project |
| `version` | Semantic version `MAJOR.MINOR.PATCH` |
| `permissions` | Closed set. `sandbox` is required exactly when the plugin has tools; `ui_panel` exactly when it has panels |
| `contributes` | At least one contribution; at most 8 tools, 8 recipes, 8 metrics, 12 training presets, 4 panels |
| `$schema` | Optional. Points editors at [plugin-manifest.schema.json](plugin-manifest.schema.json) for completion and inline errors |

## Contribution types

### Tools (alongside MCP)

A tool has the same bounded JSON Schema subset as MCP tools
(`modelanvil/runners/tool_schema.py`) and a Python handler that defines
`run(args)` and returns JSON:

```python
def run(args):
    words = args["text"].split()
    return {"words": len(words)}
```

How it runs:

1. In the tool chat, a person picks plugin tools next to MCP targets and the
   built-in Python tool. Plugin tools need the project's **code execution**
   permission (Privacy settings), exactly like the Python tool.
2. The run freezes the plugin's id, version and content digest.
3. When the model calls the tool, the **approval prompt** from PR 144 applies
   unchanged: in *Ask* mode the person sees the call and chooses
   Approve, Always or Deny. "Always" rules are keyed by `plugin:<id>` and the
   tool name, so they show up and can be revoked under Tools like any other.
4. On approval, ModelAnvil wraps the handler with the arguments and runs it in
   the existing Docker sandbox: pinned image, `--network=none`, read-only root,
   128 MB memory, 1 CPU, 32 processes, 5 seconds, no host mounts, nobody user.
5. The run fails closed if the plugin was disabled, removed or changed since
   the run started. Results are recorded in the trace with the sandbox
   isolation evidence, and `validate_trace` checks that evidence like it does
   for the Python tool.

Handlers are capped at 4 KB so that handler plus arguments fit the sandbox's
8 KB source bound.

### Recipe templates

A recipe is a complete `modelanvil.recipe.v1` graph. It is validated with the
same `validate_recipe` that the Recipes page uses, at install time and again
when it is opened. Templates appear on the Recipes page under **From plugins**.
Recipes are data, so nothing new executes.

### Evaluation metrics

Metrics are declarative. A metric picks one of a closed set of kinds that
ModelAnvil interprets in pure Python, with bounded options:

| Kind | Score | Pass |
| --- | --- | --- |
| `normalized_match` | 1 or 0 after normalizing case, punctuation, articles and whitespace | equal |
| `token_f1` | SQuAD-style token F1 | score ≥ `threshold` |
| `keyword_coverage` | share of expected keywords (split on `separator`) found in the reply | score ≥ `threshold` |
| `json_match` | share of expected JSON keys whose values match | score ≥ `threshold` |
| `length_between` | 1 or 0 | word count in [`min_words`, `max_words`] |

When an evaluation suite selects a plugin metric, the suite version stores
`scorer_type: "plugin_metric"` and a frozen copy of the metric (plugin id,
version, digest and definition). Scoring reads only that frozen copy.

### Training presets

Named starting points for a fine-tune: `recipe` (one of `full_sft`,
`lora_adapter`, `qlora_adapter`, `continued_pretraining`,
`scratch_pretraining`), `steps` (1–3000), and optionally `learning_rate`
(0–0.2), `validation_interval` (0–1000), `seed`, `model_size` and `notes`.
They are data only and need no permission. In **Fine-tune → Advanced
settings**, *Start from a preset* fills those fields of the draft; nothing
launches until the person runs preflight and starts the run. A preset whose
method the chosen execution mode cannot run sets the steps and leaves the
method alone, and says so.

### UI panels

A panel is one HTML file shown in a card on a page (`overview`, `evaluation`,
`recipes` or `training`). It renders in `<iframe sandbox="allow-scripts">`, in the
server's own [page for such content](engineering/page-policy.md), with a
`Content-Security-Policy` of `default-src 'none'` plus inline script and style.
That means:

- an opaque origin: no access to the app's cookies, local storage or token;
- no network: `fetch`, images and fonts from URLs are blocked;
- no top navigation, popups, forms or downloads.

The host posts one message on load and on theme change:

```js
{ type: "modelanvil:context", theme: "light" | "dark", page: "overview", plugin: "qa-metrics", version: "1.0.0" }
```

A panel may post `{ type: "modelanvil:resize", height: 420 }` (clamped to
120–800 px). Any other message is ignored.

## Installing and managing

The **Plugins** page (Operations) lists installed plugins and the bundled
examples. Project admins can install a bundled plugin or upload a `.zip`,
review its contributions and permissions, enable or disable it, and uninstall
it. Viewers can browse. Every install, toggle and removal is audited.

API (all under `/api/v1/plugins/`, project-scoped by `X-Project-ID`):

| Method | Path | Role | Purpose |
| --- | --- | --- | --- |
| GET | `/plugins/` | viewer | Installed plugins and bundled catalog |
| POST | `/plugins/install/` | admin | `{"bundled": "<id>"}` or a multipart `file` (.zip) |
| POST | `/plugins/install-all/` | admin | Install or upgrade every bundled plugin |
| GET | `/plugins/starter/` | viewer | The starter plugin as a .zip |
| POST | `/plugins/<id>/enable/` · `/disable/` | admin | Toggle |
| POST | `/plugins/<id>/uninstall/` | admin | Remove |
| GET | `/plugins/contributions/` | viewer | Enabled tools, recipes, metrics, training presets and panels |
| GET | `/plugins/<id>/panels/<panel>/` | viewer | Panel HTML for the sandboxed frame |
| POST | `/plugins/<id>/tools/<name>/test/` | admin | Run one tool in the sandbox with sample arguments |

## Writing your own

1. Start from the starter: **Plugins → Build your own → Download starter .zip**,
   or `python manage.py plugin new my-plugin` (copies `plugins/_template`, which
   has one example of every contribution type).
2. Edit `modelanvil-plugin.json`. Keep the `$schema` line for editor help, and
   delete what you don't need. Permissions must match what is left.
3. Check it: `python manage.py plugin validate plugins/my-plugin` runs the same
   validation as the server and lists what the plugin adds.
4. Try a tool: `python manage.py plugin test-tool plugins/my-plugin reverse_text '{"text": "hi"}'`
   runs the handler in a local isolated Python (`-I -S -B`). It is a
   development aid, not the sandbox; use **Run in sandbox** on the Plugins page
   for the real boundary.
5. Pack it: `python manage.py plugin pack plugins/my-plugin` writes
   `my-plugin-<version>.zip`. Upload it under **Plugins → Installed**.

Tool handlers are plain Python with a `run(args)` function that returns
JSON-serializable data. They get the validated arguments, the standard library
only, no network and 5 seconds. Panels are one self-contained HTML file; read
the theme from the `modelanvil:context` message and post `modelanvil:resize`
from a `ResizeObserver` on `document.body`.

`python manage.py plugin schema -o docs/plugin-manifest.schema.json`
regenerates the JSON Schema from the validator; a test fails when they drift.

## Bundled examples

| Plugin | Adds |
| --- | --- |
| `text-toolkit` | Tools `count_words` and `find_pattern`; recipe *Clean support notes* |
| `qa-metrics` | Metrics *Lenient match*, *Token F1*, *Keyword coverage*, *JSON fields*; panel *Metric playground* on Evaluate |
| `prompt-workbench` | Panel *Context budget* on Home; recipe *Instruction pairs from notes* |
| `dataset-hygiene` | Tools `find_pii` (emails, phones, Luhn-checked cards, IPs, IBANs, with a redacted copy) and `find_duplicates`; recipe *Strip email boilerplate* |
| `calculator` | Tools `calculate` (safe arithmetic, no eval) and `convert_units` |
| `answer-style` | Metrics *Concise*, *One-liner*, *Mentions every term*, *Strict match*, *Has required JSON keys* |
| `slm-presets` | Training presets for models under 4B: *Tiny chat SFT*, *Quick LoRA adapter*, *Laptop QLoRA*, *Domain vocabulary* |
| `llm-presets` | Training presets for 7B–14B: *LoRA instruction tuning*, *QLoRA, 4-bit*, *Careful full SFT* |
| `training-planner` | Panels *Memory and time planner* on Fine-tune and *Chat template preview* on Recipes |

## Later

- A panel data bridge: panels that declare `read:runs` get a read-only summary
  posted by the host, never a token.
- Sandboxed metric handlers for scores that the declarative kinds cannot express.
- Signed plugins and a shared catalog.
