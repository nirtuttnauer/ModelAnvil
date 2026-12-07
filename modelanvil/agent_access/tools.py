"""The MCP tools ModelAnvil exposes to agents.

Each tool needs one scope and runs one or more steps against the REST API
through :class:`~modelanvil.agent_access.dispatch.Dispatcher`. Results are
trimmed so they fit comfortably in a model's context.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from modelanvil.agent_access.dispatch import Dispatcher, Result

API = "/api/v1"
MAX_FIELD_CHARS = 2000
MAX_DATASET_BYTES = 4 * 1024 * 1024


class ToolError(Exception):
    """A failure the agent can act on; reported as an isError tool result."""

    def __init__(self, message: str, details: Any = None):
        super().__init__(message)
        self.message, self.details = message, details


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    scope: str
    properties: dict
    handler: Callable[["Context", dict], Any]
    required: tuple[str, ...] = ()
    read_only: bool = False
    destructive: bool = False
    idempotent: bool = False
    open_world: bool = False
    project_arg: bool = True

    def input_schema(self) -> dict:
        properties = dict(self.properties)
        if self.project_arg:
            properties["project_id"] = {"type": "string", "format": "uuid",
                                        "description": "Project to work in. Optional when the connection is limited to one project. See list_projects."}
        return {"type": "object", "properties": properties, "required": list(self.required), "additionalProperties": False}

    def definition(self) -> dict:
        return {"name": self.name, "title": self.title, "description": self.description,
                "inputSchema": self.input_schema(),
                "annotations": {"title": self.title, "readOnlyHint": self.read_only, "destructiveHint": self.destructive,
                                "idempotentHint": self.idempotent, "openWorldHint": self.open_world}}


@dataclass
class Context:
    dispatcher: Dispatcher
    project_id: str | None = None
    notes: list[str] = field(default_factory=list)

    def call(self, method: str, path: str, **kwargs) -> Result:
        kwargs.setdefault("project", self.project_id)
        return self.dispatcher.call(method, API + path, **kwargs)

    def ok(self, method: str, path: str, step: str, **kwargs) -> Any:
        result = self.call(method, path, **kwargs)
        if not result.ok:
            raise ToolError(f"{step} failed (HTTP {result.status}): {error_message(result.data)}", result.data)
        return result.data


def error_message(data: Any) -> str:
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message") or ""
            details = error.get("details")
            return f"{message} {json.dumps(details)[:600]}".strip() if details else message or "Request refused."
        if isinstance(error, str):
            return error
        if "detail" in data:
            return str(data["detail"])
        return json.dumps(data)[:800]
    if isinstance(data, list):
        return "; ".join(str(item) for item in data)[:800]
    return "Request refused."


def compact(value: Any) -> Any:
    """Shorten oversized nested fields so one record never floods the context."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            text = json.dumps(item, default=str)
            if len(text) > MAX_FIELD_CHARS and isinstance(item, (dict, list)):
                if isinstance(item, list):
                    out[key] = {"truncated": True, "items": len(item), "last": [compact(x) for x in item[-3:]]}
                else:
                    out[key] = {"truncated": True, "keys": sorted(item)[:40]}
            elif isinstance(item, str) and len(item) > MAX_FIELD_CHARS:
                out[key] = item[:MAX_FIELD_CHARS] + "…"
            else:
                out[key] = item
        return out
    return value


def rows(data: Any) -> list:
    if isinstance(data, dict):
        for key in ("results", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    return data if isinstance(data, list) else []


def listing(ctx: Context, path: str, args: dict, step: str, query: dict | None = None) -> dict:
    data = ctx.ok("GET", path, step, query=query)
    items = rows(data)
    limit = args.get("limit", 20)
    more = len(items) > limit or (isinstance(data, dict) and bool(data.get("next")))
    return {"items": [compact(item) for item in items[:limit]], "returned": min(limit, len(items)), "more_available": more}


def uid(value: str, name: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError, AttributeError):
        raise ToolError(f"{name} must be a UUID.") from None


LIMIT = {"limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20, "description": "Maximum items to return."}}
UUID = {"type": "string", "format": "uuid"}
TOOLS: list[Tool] = []


def tool(name, title, scope, description, properties=None, required=(), **flags):
    def register(handler):
        TOOLS.append(Tool(name=name, title=title, scope=scope, description=description, properties=properties or {},
                          handler=handler, required=tuple(required), **flags))
        return handler
    return register


READ, MODELS, DATASETS, TRAINING, EVALS, DEPLOY = (
    "modelanvil:read", "models:write", "datasets:write", "training:write", "evals:write", "deploy:write")

# ---------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------
@tool("list_projects", "List projects", READ, "List the projects this connection can work in. Pass a project's id as project_id to other tools.",
      LIMIT, read_only=True, idempotent=True, project_arg=False)
def list_projects(ctx, args):
    return listing(ctx, "/projects/", args, "Listing projects")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
@tool("list_models", "List models", READ,
      "List model versions in the project: base models, imports and fine-tuned outputs, with their ids.",
      LIMIT, read_only=True, idempotent=True)
def list_models(ctx, args):
    return listing(ctx, "/model-versions/", args, "Listing models")


@tool("list_chat_models", "List chat-ready models", READ,
      "List models that can answer chat messages right now, with device and token limits. Use an id with chat_with_model or compare_models.",
      {}, read_only=True, idempotent=True)
def list_chat_models(ctx, args):
    data = ctx.ok("GET", "/inference/models/", "Listing chat models")
    return {"models": [{key: model.get(key) for key in ("id", "name", "format", "devices", "max_tokens", "context_limit",
                                                         "modalities", "training_run_id", "base_model_id")}
                       for model in rows(data)]}


@tool("search_model_hub", "Search the model hub", READ,
      "Search the public model hub for small models to download. Returns repository ids, licenses and sizes.",
      {"query": {"type": "string", "minLength": 1, "maxLength": 200, "description": "Search words, for example 'SmolLM2 instruct'."}},
      required=("query",), read_only=True, idempotent=True, open_world=True)
def search_model_hub(ctx, args):
    data = ctx.ok("GET", "/model-imports/search/", "Searching the model hub", query={"q": args["query"]})
    return {"results": [compact(item) for item in rows(data)[:25]]}


@tool("inspect_hub_model", "Inspect a hub model", READ,
      "Check a hub repository before downloading: exact revision, files, size, license, memory needs and whether it can be fine-tuned here.",
      {"repo_id": {"type": "string", "maxLength": 200}, "revision": {"type": "string", "pattern": "^[a-f0-9]{40}$"},
       "format": {"type": "string", "enum": ["safetensors", "gguf", "mlx"], "default": "safetensors"},
       "filename": {"type": "string", "maxLength": 180, "description": "GGUF file to pick, for gguf only."}},
      required=("repo_id",), read_only=True, idempotent=True, open_world=True)
def inspect_hub_model(ctx, args):
    body = {key: args[key] for key in ("repo_id", "revision", "format", "filename") if key in args}
    return compact(ctx.ok("POST", "/model-imports/inspect/", "Inspecting the model", body=body))


@tool("list_model_downloads", "List model downloads", READ, "List model downloads and imports with their status.",
      LIMIT, read_only=True, idempotent=True)
def list_model_downloads(ctx, args):
    return listing(ctx, "/model-imports/", args, "Listing downloads")


@tool("download_model", "Download a model", MODELS,
      "Download a hub model into the project as a verified snapshot. Call inspect_hub_model first to get the exact revision and license. "
      "accepted_license must repeat the model's license to confirm the person accepts it.",
      {"repo_id": {"type": "string", "maxLength": 200}, "revision": {"type": "string", "pattern": "^[a-f0-9]{40}$"},
       "name": {"type": "string", "minLength": 1, "maxLength": 180, "description": "Name for the model in ModelAnvil."},
       "accepted_license": {"type": "string", "minLength": 1, "maxLength": 200},
       "format": {"type": "string", "enum": ["safetensors", "gguf", "mlx"], "default": "safetensors"},
       "filename": {"type": "string", "maxLength": 180},
       "pool": {"type": "integer", "minimum": 1, "description": "Worker pool to download with. Defaults to the first connected pool that can import models."}},
      required=("repo_id", "revision", "name", "accepted_license"), open_world=True)
def download_model(ctx, args):
    pool = args.get("pool")
    if pool is None:
        workers = rows(ctx.ok("GET", "/worker-inventory/", "Finding a download worker"))
        ready = [w for w in workers if w.get("connection_state") == "connected" and (w.get("capabilities") or {}).get("model_import")
                 and w.get("status") in ("available", "busy")]
        if not ready:
            raise ToolError("No connected worker can download models. Start a ModelAnvil worker, then try again.")
        pool = ready[0]["pool"]
    key = hashlib.sha256(json.dumps([args["repo_id"], args["revision"], args.get("format"), args.get("filename"), args["name"]]).encode()).hexdigest()[:40]
    body = {"name": args["name"], "repo_id": args["repo_id"], "revision": args["revision"], "accepted_license": args["accepted_license"],
            "format": args.get("format", "safetensors"), "pool": pool, "idempotency_key": f"mcp-{key}"}
    if args.get("filename"):
        body["filename"] = args["filename"]
    return compact(ctx.ok("POST", "/model-imports/", "Starting the download", body=body))


@tool("cancel_model_download", "Cancel a model download", MODELS, "Cancel a model download that has not finished.",
      {"import_id": UUID}, required=("import_id",), destructive=True, idempotent=True)
def cancel_model_download(ctx, args):
    return compact(ctx.ok("POST", f"/model-imports/{uid(args['import_id'], 'import_id')}/cancel/", "Cancelling the download"))


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
@tool("list_datasets", "List datasets", READ, "List datasets in the project, with their current revision.",
      LIMIT, read_only=True, idempotent=True)
def list_datasets(ctx, args):
    return listing(ctx, "/datasets/", args, "Listing datasets")


@tool("get_dataset_revision", "Inspect a dataset revision", READ,
      "Show a published dataset revision: row count, splits and a few sample rows. Use its numeric id to train.",
      {"revision_id": UUID}, required=("revision_id",), read_only=True, idempotent=True)
def get_dataset_revision(ctx, args):
    revision_id = uid(args["revision_id"], "revision_id")
    revision = ctx.ok("GET", f"/dataset-revisions/{revision_id}/", "Reading the revision")
    sample = ctx.call("GET", f"/dataset-revisions/{revision_id}/inspect/")
    return {"revision": compact(revision), "sample": compact(sample.data) if sample.ok else None}


@tool("upload_dataset", "Upload a dataset", DATASETS,
      "Create a dataset from text you provide and publish a revision with train, validation and test splits. "
      "For fine-tuning use purpose 'training' with JSONL lines like {\"messages\":[{\"role\":\"user\",\"content\":\"…\"},{\"role\":\"assistant\",\"content\":\"…\"}]} "
      "or {\"prompt\":\"…\",\"response\":\"…\"}, or CSV with prompt and response columns. Up to 4 MiB.",
      {"name": {"type": "string", "minLength": 1, "maxLength": 200},
       "content": {"type": "string", "minLength": 1, "description": "The file content: JSONL, JSON or CSV text."},
       "format": {"type": "string", "enum": ["jsonl", "json", "csv"], "default": "jsonl"},
       "purpose": {"type": "string", "enum": ["training", "general"], "default": "training",
                   "description": "training validates chat or prompt/response examples for fine-tuning."},
       "validation_percent": {"type": "integer", "minimum": 0, "maximum": 50, "default": 10},
       "test_percent": {"type": "integer", "minimum": 0, "maximum": 50, "default": 10}},
      required=("name", "content"))
def upload_dataset(ctx, args):
    raw = args["content"].encode()
    if len(raw) > MAX_DATASET_BYTES:
        raise ToolError("Dataset content is over 4 MiB. Split it or upload it in the app.")
    fmt = args.get("format", "jsonl")
    sha = hashlib.sha256(raw).hexdigest()
    media = {"jsonl": "application/x-ndjson", "json": "application/json", "csv": "text/csv"}[fmt]
    artifact = ctx.ok("POST", "/artifacts/", "Registering the file", body={
        "storage_location_id": "local", "object_key": f"inputs/{uuid.uuid4()}.{fmt}", "sha256": sha, "byte_size": len(raw), "media_type": media})
    if artifact.get("state") != "committed":
        artifact = ctx.ok("POST", f"/artifacts/{artifact['artifact_id']}/upload/", "Uploading the file", upload=(f"dataset.{fmt}", raw, media))
    dataset = ctx.ok("POST", "/datasets/", "Creating the dataset", body={"name": args["name"]},
                     headers={"Idempotency-Key": f"mcp-dataset:{artifact['artifact_id']}"})
    preparation = {"input_artifact_id": artifact["artifact_id"], "split_seed": "0",
                   "validation_percent": args.get("validation_percent", 10), "test_percent": args.get("test_percent", 10)}
    if args.get("purpose", "training") == "training":
        preparation.update(source_format="training", dedup={"exact": True, "near": False})
        if fmt == "csv":
            preparation["source_mapping"] = {"prompt": "prompt", "response": "response"}
    elif fmt != "jsonl":
        preparation["source_format"] = fmt
    revision = ctx.ok("POST", f"/datasets/{dataset['dataset_id']}/prepare/", "Preparing the dataset", body=preparation,
                      headers={"Idempotency-Key": "mcp-prepare:" + hashlib.sha256(json.dumps(preparation, sort_keys=True).encode()).hexdigest()})
    return {"dataset_id": dataset["dataset_id"], "revision": compact(revision),
            "next": "Train on it with start_fine_tune(dataset_revision=revision.id)."}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@tool("get_fine_tune_options", "Check fine-tuning options", READ,
      "Show the recommended base model for this computer, compute availability, and example and token limits for fine-tuning.",
      {}, read_only=True, idempotent=True, project_arg=False)
def get_fine_tune_options(ctx, args):
    return compact(ctx.ok("GET", "/fine-tuning/options/", "Reading fine-tuning options"))


@tool("list_training_runs", "List training runs", READ, "List training runs with status, step and latest loss.",
      {**LIMIT, "status": {"type": "string", "enum": ["pending", "running", "completed", "failed", "cancelled"]}},
      read_only=True, idempotent=True)
def list_training_runs(ctx, args):
    result = listing(ctx, "/training-runs/", {**args, "limit": 100}, "Listing training runs")
    keep = ("run_id", "status", "recipe_type", "purpose", "current_step", "total_steps", "latest_loss", "dataset_revision",
            "base_model_version", "output_model_version_uuid", "created_at", "completed_at")
    items = [{key: run.get(key) for key in keep} for run in result["items"] if not args.get("status") or run.get("status") == args["status"]]
    limit = args.get("limit", 20)
    return {"items": items[:limit], "returned": min(limit, len(items)), "more_available": result["more_available"] or len(items) > limit}


@tool("get_training_run", "Check a training run", READ,
      "Show one training run end to end: status, progress, loss, attempts, evidence and recovery options. Poll this to monitor training.",
      {"run_id": UUID}, required=("run_id",), read_only=True, idempotent=True)
def get_training_run(ctx, args):
    run_id = uid(args["run_id"], "run_id")
    detail = ctx.call("GET", f"/run-details/training/{run_id}/")
    if detail.ok:
        return compact(detail.data)
    return compact(ctx.ok("GET", f"/training-runs/{run_id}/", "Reading the run"))


@tool("start_fine_tune", "Start a fine-tune", TRAINING,
      "Fine-tune the recommended small model on a published dataset revision. ModelAnvil prepares the model, tokenizer, compute and budget, "
      "runs the preflight check and queues the run. Returns the run; follow it with get_training_run.",
      {"dataset_revision": {"type": "integer", "minimum": 1, "description": "Numeric id of a published dataset revision (revision.id)."},
       "steps": {"type": "integer", "minimum": 1, "maximum": 3000, "description": "Optimizer steps. Defaults to 3 passes over the training split."},
       "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647, "default": 0}},
      required=("dataset_revision",))
def start_fine_tune(ctx, args):
    revision = next((r for r in rows(ctx.ok("GET", "/dataset-revisions/", "Finding the dataset revision")) if r.get("id") == args["dataset_revision"]), None)
    if revision is None:
        raise ToolError("Dataset revision not found in this project. Use list_datasets or upload_dataset.")
    if revision.get("state") != "published":
        raise ToolError("That dataset revision is not published yet.")
    options = ctx.ok("GET", "/fine-tuning/options/", "Reading fine-tuning options")
    if not (options.get("compute") or {}).get("available"):
        raise ToolError("Compute is not available for fine-tuning right now: " + str((options.get("compute") or {}).get("message", "")))
    inputs = ctx.ok("POST", "/fine-tuning/setup/", "Preparing the model", body={"model": options["model"]["id"]})["inputs"]
    steps = args.get("steps")
    if steps is None:
        train = ((revision.get("metadata") or {}).get("split_counts") or {}).get("train") or revision.get("row_count") or 1
        epochs = options.get("small_adapter_epochs", 6) if inputs.get("recipe_type") == "lora_adapter" and train < 100 else options.get("default_epochs", 3)
        steps = max(1, min(int(options.get("max_steps", 3000)), int(train) * int(epochs)))
    payload = {**inputs, "dataset_revision": args["dataset_revision"], "total_steps": steps, "initialization_seed": args.get("seed", inputs.get("initialization_seed", 0))}
    report = ctx.ok("POST", "/training-runs/preflight/", "Running the preflight check", body=payload)
    if report.get("status") != "approved" or not report.get("preflight_token"):
        raise ToolError("The preflight check did not approve this run.", compact(report))
    key = "mcp-train:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    run = ctx.ok("POST", "/training-runs/", "Starting training", body={**payload, "preflight_token": report["preflight_token"]},
                 headers={"Idempotency-Key": key})
    return {"run": compact(run), "steps": steps, "next": "Poll get_training_run until status is completed, then evaluate_training_run."}


@tool("start_training_run", "Start a custom training run", TRAINING,
      "Start a training run from an explicit configuration (recipe, base model, tokenizer, dataset revision, worker pool, budget). "
      "Use start_fine_tune for the guided path. A preflight check runs first and its token is attached automatically.",
      {"configuration": {"type": "object", "description": "Training run fields as the training API accepts them, for example "
                                                        "recipe_type, base_model_version, tokenizer_version, dataset_revision, total_steps, "
                                                        "execution_mode, pool, budget_policy_id, runner_manifest, hyperparameters."}},
      required=("configuration",))
def start_training_run(ctx, args):
    payload = dict(args["configuration"])
    payload.pop("preflight_token", None)
    if payload.get("execution_mode", "worker") == "worker":
        report = ctx.ok("POST", "/training-runs/preflight/", "Running the preflight check", body=payload)
        if report.get("status") != "approved" or not report.get("preflight_token"):
            raise ToolError("The preflight check did not approve this run.", compact(report))
        payload["preflight_token"] = report["preflight_token"]
    key = "mcp-train:" + hashlib.sha256(json.dumps(args["configuration"], sort_keys=True, default=str).encode()).hexdigest()
    return compact(ctx.ok("POST", "/training-runs/", "Starting training", body=payload, headers={"Idempotency-Key": key}))


@tool("cancel_training_run", "Cancel a training run", TRAINING, "Cancel a queued or running training run.",
      {"run_id": UUID}, required=("run_id",), destructive=True, idempotent=True)
def cancel_training_run(ctx, args):
    return compact(ctx.ok("POST", f"/training-runs/{uid(args['run_id'], 'run_id')}/cancel/", "Cancelling the run"))


# ---------------------------------------------------------------------------
# Evaluation and comparison
# ---------------------------------------------------------------------------
@tool("list_evaluations", "List evaluations", READ, "List evaluation runs with status and headline metrics.",
      LIMIT, read_only=True, idempotent=True)
def list_evaluations(ctx, args):
    return listing(ctx, "/evaluation-runs/", args, "Listing evaluations")


@tool("get_evaluation", "Check an evaluation", READ,
      "Show an evaluation run's status, metrics against the baseline, and per-case results.",
      {"run_id": UUID, "cases": {"type": "integer", "minimum": 0, "maximum": 50, "default": 10, "description": "Case results to include."}},
      required=("run_id",), read_only=True, idempotent=True)
def get_evaluation(ctx, args):
    run_id = uid(args["run_id"], "run_id")
    run = ctx.ok("GET", f"/evaluation-runs/{run_id}/", "Reading the evaluation")
    cases = ctx.call("GET", f"/evaluation-runs/{run_id}/cases/") if args.get("cases", 10) else None
    return {"evaluation": compact(run), "cases": [compact(c) for c in rows(cases.data)[:args.get("cases", 10)]] if cases and cases.ok else []}


@tool("evaluate_training_run", "Evaluate a trained model", EVALS,
      "Score a completed training run's model against its base model on a protected suite, then queue the evaluation. "
      "Follow it with get_evaluation.",
      {"run_id": UUID, "suite_version": {**UUID, "description": "Optional protected evaluation suite version."}},
      required=("run_id",))
def evaluate_training_run(ctx, args):
    body = {"suite_version": uid(args["suite_version"], "suite_version")} if args.get("suite_version") else {}
    prepared = ctx.ok("POST", f"/training-runs/{uid(args['run_id'], 'run_id')}/prepare-evaluation/", "Preparing the evaluation", body=body)
    queued = ctx.ok("POST", f"/evaluation-runs/{prepared['evaluation']['run_id']}/execute/", "Queueing the evaluation", body=prepared.get("launch") or {})
    return {"evaluation": compact(queued), "suite": compact(prepared.get("suite")), "cases": len(prepared.get("cases") or []),
            "warnings": prepared.get("warnings") or []}


@tool("preview_run_comparison", "Preview a before/after comparison", READ,
      "Show what a before/after comparison of a training run would ask, and whether it can run.",
      {"run_id": UUID}, required=("run_id",), read_only=True, idempotent=True)
def preview_run_comparison(ctx, args):
    return compact(ctx.ok("GET", f"/training-runs/{uid(args['run_id'], 'run_id')}/comparison/", "Previewing the comparison"))


@tool("compare_run_to_base", "Compare a fine-tune with its base model", EVALS,
      "Queue a before/after comparison: the same questions go to the base model and the fine-tuned model, and answers are scored side by side.",
      {"run_id": UUID, "questions": {"type": "array", "items": {"type": "string", "maxLength": 1000}, "maxItems": 20},
       "max_tokens": {"type": "integer", "minimum": 1, "maximum": 32, "default": 32}},
      required=("run_id",))
def compare_run_to_base(ctx, args):
    body = {"confirm": True, "max_tokens": args.get("max_tokens", 32)}
    if args.get("questions"):
        body["questions"] = args["questions"]
    return compact(ctx.ok("POST", f"/training-runs/{uid(args['run_id'], 'run_id')}/comparison/", "Queueing the comparison", body=body))


def _chat(ctx, model, messages, max_tokens, temperature):
    data = ctx.ok("POST", "/inference/chat/completions", "Chatting with the model", body={
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature})
    choice = (data.get("choices") or [{}])[0]
    return {"model": model, "reply": (choice.get("message") or {}).get("content"), "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage")}


MESSAGES = {"type": "array", "minItems": 1, "maxItems": 50, "items": {"type": "object", "properties": {
    "role": {"type": "string", "enum": ["system", "user", "assistant"]}, "content": {"type": "string", "maxLength": 32000}},
    "required": ["role", "content"], "additionalProperties": False}}


@tool("chat_with_model", "Chat with a model", EVALS,
      "Send chat messages to a model in the project and get its reply. Use list_chat_models for ids.",
      {"model": UUID, "messages": MESSAGES, "max_tokens": {"type": "integer", "minimum": 1, "maximum": 256, "default": 128},
       "temperature": {"type": "number", "minimum": 0, "maximum": 2, "default": 0}},
      required=("model", "messages"))
def chat_with_model(ctx, args):
    return _chat(ctx, uid(args["model"], "model"), args["messages"], args.get("max_tokens", 128), args.get("temperature", 0))


@tool("compare_models", "Compare models side by side", EVALS,
      "Ask two to four models the same question and return their answers side by side.",
      {"models": {"type": "array", "items": UUID, "minItems": 2, "maxItems": 4, "uniqueItems": True},
       "prompt": {"type": "string", "minLength": 1, "maxLength": 8000},
       "system": {"type": "string", "maxLength": 8000},
       "max_tokens": {"type": "integer", "minimum": 1, "maximum": 256, "default": 128}},
      required=("models", "prompt"))
def compare_models(ctx, args):
    messages = ([{"role": "system", "content": args["system"]}] if args.get("system") else []) + [{"role": "user", "content": args["prompt"]}]
    answers = []
    for model in args["models"]:
        try:
            answers.append(_chat(ctx, uid(model, "model"), messages, args.get("max_tokens", 128), 0))
        except ToolError as exc:
            answers.append({"model": model, "error": exc.message})
    return {"prompt": args["prompt"], "answers": answers}


@tool("try_training_run", "Try a trained checkpoint", EVALS,
      "Run a short completion on a training run's latest checkpoint to sanity-check it before evaluation.",
      {"run_id": UUID, "prompt": {"type": "string", "maxLength": 4096}, "max_tokens": {"type": "integer", "minimum": 1, "maximum": 32, "default": 16}},
      required=("run_id", "prompt"))
def try_training_run(ctx, args):
    return compact(ctx.ok("POST", f"/training-runs/{uid(args['run_id'], 'run_id')}/infer/", "Trying the checkpoint",
                          body={"prompt": args["prompt"], "max_tokens": args.get("max_tokens", 16)}))


# ---------------------------------------------------------------------------
# Export and deploy
# ---------------------------------------------------------------------------
@tool("list_releases", "List releases", READ, "List release candidates and their gate results.",
      LIMIT, read_only=True, idempotent=True)
def list_releases(ctx, args):
    return listing(ctx, "/release-versions/", args, "Listing releases")


@tool("list_endpoints", "List serving endpoints", READ, "List serving endpoints and what each one is serving.",
      LIMIT, read_only=True, idempotent=True)
def list_endpoints(ctx, args):
    return listing(ctx, "/serving-endpoints/", args, "Listing endpoints")


@tool("export_training_run", "Export a trained model", DEPLOY,
      "Export a completed training run as a verified model bundle and report the verification result.",
      {"run_id": UUID}, required=("run_id",), idempotent=True)
def export_training_run(ctx, args):
    return compact(ctx.ok("POST", f"/training-runs/{uid(args['run_id'], 'run_id')}/export/", "Exporting the model"))


@tool("create_release_candidate", "Create a release candidate", DEPLOY,
      "Create a release candidate from a model version and a finished evaluation. Gates check accuracy against min_accuracy.",
      {"name": {"type": "string", "minLength": 1, "maxLength": 200}, "model_version": UUID, "evaluation_run": UUID,
       "min_accuracy": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.8}},
      required=("name", "model_version", "evaluation_run"), idempotent=True)
def create_release_candidate(ctx, args):
    return compact(ctx.ok("POST", "/release-versions/create-candidate/", "Creating the release candidate", body={
        "name": args["name"], "candidate_model_version": uid(args["model_version"], "model_version"),
        "evaluation_run": uid(args["evaluation_run"], "evaluation_run"), "min_accuracy": args.get("min_accuracy", 0.8)}))


@tool("deploy_release", "Deploy a release", DEPLOY,
      "Deploy a release candidate to a serving endpoint on this computer. Needs the manager role.",
      {"endpoint_id": UUID, "release_version_id": UUID}, required=("endpoint_id", "release_version_id"), destructive=True)
def deploy_release(ctx, args):
    return compact(ctx.ok("POST", f"/serving-endpoints/{uid(args['endpoint_id'], 'endpoint_id')}/deploy-local/", "Deploying",
                          body={"release_version_id": uid(args["release_version_id"], "release_version_id")}))


@tool("rollback_endpoint", "Roll back an endpoint", DEPLOY, "Roll a serving endpoint back to its previous deployment.",
      {"endpoint_id": UUID}, required=("endpoint_id",), destructive=True)
def rollback_endpoint(ctx, args):
    return compact(ctx.ok("POST", f"/serving-endpoints/{uid(args['endpoint_id'], 'endpoint_id')}/rollback/", "Rolling back"))


TOOLS.sort(key=lambda item: item.name)
BY_NAME = {item.name: item for item in TOOLS}

INSTRUCTIONS = (
    "ModelAnvil trains and evaluates small language models. A typical loop: list_projects, then upload_dataset "
    "(purpose training) or list_datasets, start_fine_tune with the revision's numeric id, poll get_training_run until it "
    "completes, evaluate_training_run and get_evaluation, compare_run_to_base or compare_models, then export_training_run, "
    "create_release_candidate and deploy_release. Write tools change the workspace; tell the person what you are about to do."
)
