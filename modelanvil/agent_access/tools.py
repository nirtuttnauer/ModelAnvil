"""The MCP tools ModelAnvil exposes to agents.

Each tool needs one scope and runs one or more steps against the REST API
through :class:`~modelanvil.agent_access.dispatch.Dispatcher`. Results are
trimmed so they fit comfortably in a model's context.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from modelanvil.agent_access.dispatch import Dispatcher, Result

API = "/api/v1"
MAX_FIELD_CHARS = 2000
MAX_DATASET_BYTES = 4 * 1024 * 1024


class ToolError(Exception):
    """A failure the agent can act on; reported as an isError tool result."""

    def __init__(self, message: str, details: Any = None, status: int | None = None):
        super().__init__(message)
        self.message, self.details, self.status = message, details, status  # status: what the server answered, if it did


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
    # Scopes the connection was granted. Empty means "not an MCP connection" (in-process callers), which only
    # matters to tools whose effect reaches past their own scope, such as a build that may deploy.
    scopes: tuple[str, ...] = ()

    def call(self, method: str, path: str, **kwargs) -> Result:
        kwargs.setdefault("project", self.project_id)
        return self.dispatcher.call(method, API + path, **kwargs)

    def ok(self, method: str, path: str, step: str, **kwargs) -> Any:
        result = self.call(method, path, **kwargs)
        if not result.ok:
            raise ToolError(f"{step} failed (HTTP {result.status}): {error_message(result.data)}", result.data, result.status)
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


def refused_by_preflight(report: dict) -> ToolError:
    """The refusal with the reason of each check that blocked the run, so a person or an agent knows what to change."""
    from modelanvil.runners.training.preflight_report import STORAGE_UNKNOWN
    blocking = [c for c in report.get("checks") or [] if c.get("blocking") and c.get("reason")]
    # The storage check cannot run until the inputs are right, so beside another reason it adds nothing.
    reasons = [str(c["reason"]) for c in blocking if len(blocking) == 1 or c["reason"] != STORAGE_UNKNOWN]
    return ToolError(" ".join(["The preflight check did not approve this run.", *reasons]), compact(report))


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


MAX_PAGES = 20


def find_row(ctx: Context, path: str, match: Callable[[dict], bool], step: str, page_size: int = 200) -> dict | None:
    """Find one item in a cursor-paginated list, following pages up to a bounded limit."""
    query: dict[str, Any] = {"page_size": page_size}
    for _ in range(MAX_PAGES):
        data = ctx.ok("GET", path, step, query=query)
        found = next((item for item in rows(data) if isinstance(item, dict) and match(item)), None)
        if found is not None:
            return found
        following = data.get("next") if isinstance(data, dict) else None
        if not following:
            return None
        query = {key: values[-1] for key, values in parse_qs(urlsplit(following).query).items()}
    return None


def uid(value: str, name: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except (TypeError, ValueError, AttributeError):
        raise ToolError(f"{name} must be a UUID.") from None


TERMINAL = ("completed", "failed", "cancelled")
WAIT = {"wait_seconds": {"type": "integer", "minimum": 0, "maximum": 55, "default": 0,
                         "description": "Wait up to this many seconds for the run to finish before answering. Saves repeated polling."}}
POLL_SECONDS = 2.0


def waited(read: Callable[[], dict], status_of: Callable[[dict], Any], seconds: int) -> dict:
    """Re-read until the status is final or the wait runs out; reports whether it is still going."""
    deadline = time.monotonic() + max(0, int(seconds or 0))
    data = read()
    while status_of(data) not in TERMINAL and time.monotonic() + POLL_SECONDS <= deadline:
        time.sleep(POLL_SECONDS)
        data = read()
    return data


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
      "List models that can answer chat messages right now, with device and token limits. Use an id with chat_with_model or compare_models. "
      "Say display_name to people: name can be a technical one.",
      {}, read_only=True, idempotent=True)
def list_chat_models(ctx, args):
    data = ctx.ok("GET", "/inference/models/", "Listing chat models")
    return {"models": [{key: model.get(key) for key in ("id", "name", "display_name", "format", "devices", "max_tokens", "context_limit",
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
      "or {\"prompt\":\"…\",\"response\":\"…\"}, or CSV with prompt and response columns (or name yours in message_column and answer_column). Up to 4 MiB.",
      {"name": {"type": "string", "minLength": 1, "maxLength": 200},
       "content": {"type": "string", "minLength": 1, "description": "The file content: JSONL, JSON or CSV text."},
       "format": {"type": "string", "enum": ["jsonl", "json", "csv"], "default": "jsonl"},
       "purpose": {"type": "string", "enum": ["training", "general"], "default": "training",
                   "description": "training validates chat or prompt/response examples for fine-tuning."},
       "message_column": {"type": "string", "minLength": 1, "maxLength": 128, "description": "CSV column with the message. Default: prompt."},
       "answer_column": {"type": "string", "minLength": 1, "maxLength": 128, "description": "CSV column with the answer or label. Default: response."},
       "validation_percent": {"type": "integer", "minimum": 0, "maximum": 50, "default": 10},
       "test_percent": {"type": "integer", "minimum": 0, "maximum": 50, "default": 10}},
      required=("name", "content"))
def upload_dataset(ctx, args):
    raw = args["content"].encode()
    if len(raw) > MAX_DATASET_BYTES:
        raise ToolError("Dataset content is over 4 MiB. Split it or upload it in the app.")
    fmt = args.get("format", "jsonl")
    sha = hashlib.sha256(raw).hexdigest()
    training = args.get("purpose", "training") == "training"
    # The training importer reads all three formats itself, under one media type.
    media = "application/x-ndjson" if training else {"jsonl": "application/x-ndjson", "json": "application/json", "csv": "text/csv"}[fmt]
    artifact = ctx.ok("POST", "/artifacts/", "Registering the file", body={
        "storage_location_id": "local", "object_key": f"inputs/{uuid.uuid4()}.{fmt}", "sha256": sha, "byte_size": len(raw), "media_type": media})
    if artifact.get("state") != "committed":
        artifact = ctx.ok("POST", f"/artifacts/{artifact['artifact_id']}/upload/", "Uploading the file", upload=(f"dataset.{fmt}", raw, media))
    dataset = ctx.ok("POST", "/datasets/", "Creating the dataset", body={"name": args["name"]},
                     headers={"Idempotency-Key": f"mcp-dataset:{artifact['artifact_id']}"})
    preparation = {"input_artifact_id": artifact["artifact_id"], "split_seed": "0",
                   "validation_percent": args.get("validation_percent", 10), "test_percent": args.get("test_percent", 10)}
    if training:
        preparation.update(source_format="training", dedup={"exact": True, "near": False})
        if fmt == "csv":
            columns = {"prompt_field": args.get("message_column", "prompt"), "response_field": args.get("answer_column", "response")}
            preparation["source_mapping"] = {"mode": "prompt_response", **{key: name.strip().lower() for key, name in columns.items()}}
    elif fmt != "jsonl":
        preparation["source_format"] = fmt
    revision = ctx.ok("POST", f"/datasets/{dataset['dataset_id']}/prepare/", "Preparing the dataset", body=preparation,
                      headers={"Idempotency-Key": "mcp-prepare:" + hashlib.sha256(json.dumps(preparation, sort_keys=True).encode()).hexdigest()})
    metadata = revision.get("metadata") or {}
    summary = {key: revision.get(key) for key in ("id", "revision_id", "dataset_name", "revision_no", "row_count", "state",
                                                   "manifest_digest", "published_at")}
    summary.update({key: metadata[key] for key in ("split_counts", "dropped_count", "warnings", "quality") if key in metadata})
    return {"dataset_id": dataset["dataset_id"], "revision": summary,
            "next": "Train on it with start_fine_tune(dataset_revision=revision.id), or build, test and score a model from it with start_model_build(dataset_revision=revision.id). get_dataset_revision shows sample rows."}


@tool("mix_datasets", "Mix datasets", DATASETS,
      "Blend 2 or more published dataset revisions by weight into a new training revision. Held-out rows stay held out. "
      "Without confirm it only previews the mixture; with confirm true and a name it publishes it.",
      {"components": {"type": "array", "minItems": 2, "maxItems": 8, "items": {"type": "object", "properties": {
          "dataset_revision": {"type": "integer", "minimum": 1}, "weight": {"type": "number", "exclusiveMinimum": 0}},
          "required": ["dataset_revision", "weight"], "additionalProperties": False}},
       "name": {"type": "string", "minLength": 1, "maxLength": 200},
       "total_train": {"type": "integer", "minimum": 1, "description": "Training rows in the mixture. Defaults to what the weights allow."},
       "curriculum": {"type": "string", "enum": ["shuffle", "short_to_long", "staged"], "default": "shuffle"},
       "max_repeat": {"type": "integer", "minimum": 1, "maximum": 10, "default": 2},
       "confirm": {"type": "boolean", "default": False}},
      required=("components",))
def mix_datasets(ctx, args):
    if args.get("confirm") and not args.get("name"):
        raise ToolError("Give the mixture a name to publish it.")
    body = {key: args[key] for key in ("components", "name", "total_train", "curriculum", "max_repeat", "confirm") if key in args}
    return compact(ctx.ok("POST", "/dataset-revisions/mix/", "Mixing datasets", body=body))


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


def _training_detail(ctx, run_id: str) -> dict:
    detail = ctx.call("GET", f"/run-details/training/{run_id}/")
    if detail.ok:
        return detail.data
    return ctx.ok("GET", f"/training-runs/{run_id}/", "Reading the run")


def _run_status(data: dict) -> Any:
    if not isinstance(data, dict):
        return None
    return data.get("status") or (data.get("observed") or {}).get("state")


@tool("get_training_run", "Check a training run", READ,
      "Show one training run end to end: status, progress, loss, attempts, evidence and recovery options. "
      "Pass wait_seconds to wait for it to finish instead of polling; when it is done, read get_training_report.",
      {"run_id": UUID, **WAIT}, required=("run_id",), read_only=True, idempotent=True)
def get_training_run(ctx, args):
    run_id = uid(args["run_id"], "run_id")
    detail = waited(lambda: _training_detail(ctx, run_id), _run_status, args.get("wait_seconds", 0))
    observed = detail.get("observed") or {}
    summary = {"status": _run_status(detail), "current_step": observed.get("current_step", detail.get("current_step")),
               "total_steps": observed.get("total_steps", detail.get("total_steps")),
               "latest_loss": observed.get("latest_loss", detail.get("latest_loss"))}
    return {**summary, **compact(detail)}


VERDICT_MEANING = {
    "healthy": "Training went well: it learned and levelled off. This is about training, not about being better than the base model. More of the same steps are unlikely to help; evaluate it.",
    "still_improving": "Loss was still falling at the end. Training longer will probably help.",
    "overfitting": "Validation loss rose after its best point: it started memorising the training examples.",
    "stopped_early": "Early stopping ended it at the best checkpoint, which is the one kept.",
    "barely_learned": "Loss hardly moved. The method, data or step count needs to change.",
    "diverged": "Loss blew up. Lower the learning rate and train again.",
    "failed": "The run failed. Read its attempts and recovery options in get_training_run.",
    "in_progress": "The run has not finished yet.",
    "not_enough_data": "Too few loss points were recorded to judge the run.",
}
MAX_STEPS = 3000


def suggest_next(run: dict, verdict: str | None) -> dict:
    """One change for the next run, chosen from the verdict (the same rules the app's Train again uses)."""
    steps = int(run.get("total_steps") or 0)
    doubled = min(MAX_STEPS, max(2, steps * 2))
    hyper = run.get("hyperparameters") if isinstance(run.get("hyperparameters"), dict) else {}
    rate = hyper.get("learning_rate") if isinstance(hyper.get("learning_rate"), (int, float)) else None
    if verdict == "still_improving" and steps < MAX_STEPS:
        return {"fix": "more_steps", "changes": {"total_steps": doubled},
                "how": f"Train again with total_steps={doubled} (start_fine_tune steps={doubled} for a guided run)."}
    if verdict == "overfitting":
        return {"fix": "early_stopping", "changes": {"hyperparameters": {**hyper, "early_stopping": {"patience": 2}}},
                "how": "Train again with early stopping on so the best checkpoint is kept, or add more varied examples."}
    if verdict == "barely_learned":
        if run.get("recipe_type") == "full_sft" and run.get("base_model_version"):
            return {"fix": "lora", "changes": {"recipe_type": "lora_adapter"}, "how": "Train again as a LoRA adapter."}
        return {"fix": "more_steps", "changes": {"total_steps": doubled}, "how": f"Train again with total_steps={doubled}."}
    if verdict == "diverged" and rate:
        return {"fix": "lower_learning_rate", "changes": {"hyperparameters": {**hyper, "learning_rate": rate / 2}},
                "how": f"Train again with learning_rate={rate / 2}."}
    if verdict in ("healthy", "stopped_early"):
        return {"fix": "none", "changes": {}, "how": "Evaluate it with evaluate_training_run, then compare_run_to_base."}
    return {"fix": "none", "changes": {}, "how": "No change suggested."}


@tool("get_training_report", "Read a training report", READ,
      "Read a finished run's report: the verdict (healthy, still_improving, overfitting, stopped_early, barely_learned, diverged), "
      "which is about how training went and never says the model is better (get_evaluation says that), the loss numbers behind it, what was trained, the output model and the suggested next step.",
      {"run_id": UUID}, required=("run_id",), read_only=True, idempotent=True)
def get_training_report(ctx, args):
    run_id = uid(args["run_id"], "run_id")
    run = ctx.ok("GET", f"/training-runs/{run_id}/", "Reading the run")
    detail = ctx.call("GET", f"/run-details/training/{run_id}/")
    report = (detail.data or {}).get("report") if detail.ok and isinstance(detail.data, dict) else None
    if not isinstance(report, dict):
        report = dict(run.get("outcome") or {})
    verdict = report.get("verdict")
    keep = ("verdict", "best_step", "best_validation_loss", "final_validation_loss", "baseline_validation_loss",
            "validation_improvement", "training_loss_start", "training_loss_end", "training_improvement",
            "duration_seconds", "tokens_per_second", "recipe", "output_model", "evaluation")
    return {"run_id": run_id, "status": run.get("status"), "verdict": verdict, "meaning": VERDICT_MEANING.get(verdict, ""),
            "report": compact({key: report[key] for key in keep if key in report}),
            "suggested_next": suggest_next(run, verdict),
            "base_configuration": {key: run.get(key) for key in ("recipe_type", "base_model_version", "tokenizer_version",
                                                                  "dataset_revision", "total_steps", "hyperparameters")}}


@tool("get_training_advice", "Get training advice", TRAINING,
      "Recommend training settings (method, steps, learning rate, sequence length, memory fit) for a model, dataset and this computer. "
      "Changes nothing. Call it before start_training_run when choosing settings by hand.",
      {"dataset_revision": {"type": "integer", "minimum": 1, "description": "Numeric id of a published dataset revision."},
       "base_model_version": {"type": "integer", "minimum": 1, "description": "Numeric id of the base model version."},
       "parameters": {"type": "integer", "minimum": 1, "description": "Parameter count, when the model has not reported it."},
       "goal": {"type": "string", "enum": ["fast", "balanced", "quality"], "default": "balanced"},
       "task": {"type": "string", "enum": ["chat", "classification", "completion"], "default": "chat"}},
      read_only=True, idempotent=True)
def get_training_advice(ctx, args):
    body = {key: args[key] for key in ("dataset_revision", "base_model_version", "parameters", "goal", "task") if key in args}
    return compact(ctx.ok("POST", "/training-runs/advice/", "Getting training advice", body=body))


@tool("start_fine_tune", "Start a fine-tune", TRAINING,
      "Fine-tune the recommended small model on a published dataset revision. ModelAnvil prepares the model, tokenizer, compute and budget, "
      "runs the preflight check and queues the run. Returns the run; follow it with get_training_run.",
      {"dataset_revision": {"type": "integer", "minimum": 1, "description": "Numeric id of a published dataset revision (revision.id)."},
       "steps": {"type": "integer", "minimum": 1, "maximum": 3000, "description": "Optimizer steps. Defaults to 3 passes over the training split."},
       "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647, "default": 0}},
      required=("dataset_revision",))
def start_fine_tune(ctx, args):
    revision = find_row(ctx, "/dataset-revisions/", lambda r: r.get("id") == args["dataset_revision"], "Finding the dataset revision")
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
        raise refused_by_preflight(report)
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
            raise refused_by_preflight(report)
        payload["preflight_token"] = report["preflight_token"]
    key = "mcp-train:" + hashlib.sha256(json.dumps(args["configuration"], sort_keys=True, default=str).encode()).hexdigest()
    return compact(ctx.ok("POST", "/training-runs/", "Starting training", body=payload, headers={"Idempotency-Key": key}))


@tool("cancel_training_run", "Cancel a training run", TRAINING, "Cancel a queued or running training run.",
      {"run_id": UUID}, required=("run_id",), destructive=True, idempotent=True)
def cancel_training_run(ctx, args):
    return compact(ctx.ok("POST", f"/training-runs/{uid(args['run_id'], 'run_id')}/cancel/", "Cancelling the run"))


# ---------------------------------------------------------------------------
# Frontier model creation: size, plan and save models from an SLM to a frontier MoE
# ---------------------------------------------------------------------------
def _reject_unknown(args: dict, allowed: tuple[str, ...]) -> None:
    unknown = sorted(set(args) - set(allowed))
    if unknown:
        raise ToolError(f"Unknown arguments: {', '.join(unknown)}.")


@tool("size_language_model", "Size a language model", TRAINING,
      "Size a dense or mixture-of-experts decoder-only language model to a parameter target, from a small SLM (~135M) "
      "to a frontier MoE (~1T). Returns the closest valid architecture (layers, hidden size, heads, expert counts, widths), "
      "actual parameter counts, relative error and recommended tokens. Changes nothing: this is a planning architecture, not a trained model.",
      {"target_parameters": {"type": "integer", "minimum": 10_000_000, "maximum": 5_000_000_000_000,
                             "description": "Total parameter target, for example 135000000 or 7000000000."},
       "kind": {"type": "string", "enum": ["dense", "moe"], "default": "dense", "description": "Use moe for a mixture-of-experts model."},
       "vocab": {"type": "integer", "minimum": 256, "maximum": 2_000_000, "description": "Vocabulary size. Defaults by model size."},
       "context": {"type": "integer", "minimum": 512, "maximum": 10_000_000, "description": "Maximum context length in tokens."},
       "tied": {"type": "boolean", "description": "Tie input embeddings and the LM head."},
       "gated": {"type": "boolean", "description": "Use a gated MLP (default true)."},
       "head_dim": {"type": "integer", "enum": [64, 128, 256], "description": "Attention head dimension."},
       "experts": {"type": "integer", "minimum": 2, "maximum": 4096, "description": "Routed experts for kind moe."},
       "active_experts": {"type": "integer", "minimum": 1, "maximum": 4096,
                          "description": "Experts used per token for kind moe. Give active_experts or active_fraction."},
       "active_fraction": {"type": "number", "minimum": 0.005, "maximum": 1,
                           "description": "Fraction of experts active per token for kind moe."}},
      required=("target_parameters",), read_only=True, idempotent=True)
def size_language_model(ctx, args):
    _reject_unknown(args, ("target_parameters", "kind", "vocab", "context", "tied", "gated", "head_dim",
                           "experts", "active_experts", "active_fraction"))
    if "target_parameters" not in args:
        raise ToolError("Give target_parameters, the total parameter count to size to.")
    body = {key: args[key] for key in ("target_parameters", "kind", "vocab", "context", "tied", "gated", "head_dim",
                                       "experts", "active_experts", "active_fraction") if key in args}
    return compact(ctx.ok("POST", "/training-runs/frontier-size-model/", "Sizing the model", body=body))


PLAN_SUMMARY_KEYS = ("feasible", "execution", "model", "media", "parallel", "memory", "compute", "checkpoints", "warnings", "advice")
PLAN_INPUTS = ("flavor", "model", "training", "cluster", "runner_id")
FRONTIER_PLAN_PROPERTIES = {
    "flavor": {"type": "string", "minLength": 1, "description": "Named profile from frontier.toml, for example nebius-pilot-h100."},
    "model": {"type": ["object", "string"],
              "description": "Language-model tier id (pilot, lab, frontier-lite, frontier, mla-moe, hybrid-linear, interleaved-moe), a sized model's spec, an object with tier, preset or target_parameters, or a generative-media preset id (image-frontier, video-frontier, music-frontier) or media spec with family image/video/music."},
    "cluster": {"type": "object", "description": "Cluster fields: accelerator (required), nodes, gpus_per_node, runtime, hourly_rate_per_gpu, optional rack_nodes."},
    "training": {"type": "object", "description": "Language-model overrides: tokens, unique_tokens, sequence_length, precision, zero_stage, mfu, parallel and related planner fields. Media plans take samples instead of tokens and optional precision, zero_stage, micro_batch_size, gradient_accumulation_steps, mfu, parallel tensor/context and checkpoint fields."},
    "runner_id": {**UUID, "description": "Optional saved custom runner id; its kind selects the runtime."},
}


def _plan_inputs(args: dict) -> dict:
    body = {key: args[key] for key in PLAN_INPUTS if args.get(key) is not None}
    if body.get("runner_id") is not None:
        body["runner_id"] = uid(body["runner_id"], "runner_id")
    if not body.get("flavor") and (not body.get("model") or not body.get("cluster")):
        raise ToolError("Give a flavor, or both model and cluster.")
    return body


def _plan_summary(plan: Any) -> Any:
    """The actionable parts of a plan, without the full sized spec when it is too large."""
    if not isinstance(plan, dict):
        return compact(plan)
    summary = {}
    for key in PLAN_SUMMARY_KEYS:
        if key not in plan:
            continue
        value = plan[key]
        if key == "model" and isinstance(value, dict):
            summary[key] = compact(value)
        else:
            summary[key] = compact({key: value})[key]
    return summary


def _bundle_summary(bundle: Any, include_files: bool) -> Any:
    if not isinstance(bundle, dict):
        return compact(bundle)
    summary = {key: bundle.get(key) for key in ("schema_version", "job_name", "runtime", "execution", "notes") if key in bundle}
    files = bundle.get("files")
    if isinstance(files, dict):
        summary["files"] = files if include_files else sorted(files)
    elif files is not None:
        summary["files"] = compact(files)
    return summary


@tool("plan_from_scratch_model", "Plan a model from scratch", TRAINING,
      "Preview a distributed training plan and launch bundle template for a from-scratch model: dense/MoE language models "
      "(any size from an SLM to a frontier envelope, including MLA, linear-attention hybrids, interleaved MoE and sliding-window layers) "
      "or generative-media models (image, video, music presets). "
      "Give a flavor from frontier.toml, or model (a tier id, media preset id, sized model or spec object) and cluster; training overrides are optional. "
      "Changes nothing and starts no job. Returns a summary of the plan (feasible, execution, model, parallel, memory, compute, "
      "checkpoints, warnings, advice) and the bundle's file names and execution status. Pass include_files true for the full file contents. "
      "Use save_from_scratch_plan to keep the plan.",
      {**FRONTIER_PLAN_PROPERTIES,
       "job_name": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]{0,39}$",
                    "description": "Lowercase job slug for bundle files. Default frontier-run."},
       "include_files": {"type": "boolean", "default": False,
                         "description": "Include the full launch bundle file contents instead of only the file names."}},
      read_only=True, idempotent=True)
def plan_from_scratch_model(ctx, args):
    _reject_unknown(args, (*PLAN_INPUTS, "job_name", "include_files"))
    body = _plan_inputs(args)
    if args.get("job_name"):
        body["job_name"] = args["job_name"]
    body["include_bundle"] = True
    data = ctx.ok("POST", "/training-runs/frontier-plan/", "Planning the model", body=body)
    if not isinstance(data, dict):
        return compact(data)
    include_files = bool(args.get("include_files", False))
    view = {}
    if "plan" in data:
        view["plan"] = _plan_summary(data["plan"])
    if "bundle" in data:
        view["bundle"] = _bundle_summary(data["bundle"], include_files)
    return view if view else compact(data)


def _suggestion_view(suggestion: Any) -> Any:
    if not isinstance(suggestion, dict):
        return compact(suggestion)
    view = {key: suggestion.get(key) for key in
            ("kind", "target_parameters", "actual_parameters", "active_parameters", "limited_by") if key in suggestion}
    for key in ("model", "summary", "plan_request"):
        value = suggestion.get(key)
        view[key] = compact(value) if isinstance(value, dict) else value
    return view


@tool("suggest_largest_models", "Suggest the largest trainable models", TRAINING,
      "Suggest the largest dense and MoE models each cluster or flavor can train, with each plan's parallel layout, memory, "
      "compute, cost and checkpoint summary, what limits it (limited_by: memory, wall_time, cost or ceiling), an overall "
      "recommendation and the execution blockers. Give clusters, flavors or both. Changes nothing; numbers are planning estimates.",
      {"clusters": {"type": "array", "maxItems": 12, "items": {
          "type": "object", "description": "Cluster fields: accelerator (required), nodes, gpus_per_node, runtime, hourly_rate_per_gpu, optional label."}},
       "flavors": {"type": "array", "maxItems": 12, "items": {"type": "string", "minLength": 1},
                   "description": "Flavor ids from frontier.toml."},
       "constraints": {"type": "object",
                       "description": "Optional limits: max_wall_days, max_cost_usd, precision, tokens_per_active_param, sequence_length, zero_stage, mfu, activation_checkpointing, context, vocab, active_fraction."}},
      read_only=True, idempotent=True)
def suggest_largest_models(ctx, args):
    _reject_unknown(args, ("clusters", "flavors", "constraints"))
    if not args.get("clusters") and not args.get("flavors"):
        raise ToolError("Give at least one cluster or flavor.")
    body = {key: args[key] for key in ("clusters", "flavors", "constraints") if key in args}
    data = ctx.ok("POST", "/training-runs/frontier-capacity/", "Checking cluster capacity", body=body)
    if not isinstance(data, dict):
        return compact(data)
    clusters = []
    for row in data.get("clusters") or []:
        if not isinstance(row, dict):
            continue
        view = {key: row.get(key) for key in
                ("index", "label", "runtime", "accelerator", "nodes", "gpus_per_node", "world_size", "hourly_rate_per_gpu", "limited_by")
                if key in row}
        for key in ("largest_dense", "largest_moe", "memory_only_max_dense"):
            if key in row and row[key] is not None:
                view[key] = _suggestion_view(row[key])
        clusters.append(view)
    execution = data.get("execution") if isinstance(data.get("execution"), dict) else {}
    recommendation = data.get("recommendation")
    return {"schema_version": data.get("schema_version"),
            "constraints": compact(data.get("constraints") or {}),
            "clusters": clusters,
            "recommendation": compact(recommendation) if isinstance(recommendation, dict) else recommendation,
            "execution": compact(execution),
            "blockers": execution.get("blocking_gaps") or [],
            "notes": data.get("notes") or []}


@tool("list_from_scratch_plans", "List from-scratch plans", TRAINING,
      "List saved from-scratch frontier model plans in the project, newest first, with plan id, name, feasibility, model, accelerator, runtime and created time.",
      LIMIT, read_only=True, idempotent=True)
def list_from_scratch_plans(ctx, args):
    _reject_unknown(args, ("limit",))
    items = rows(ctx.ok("GET", "/training-runs/frontier-plans/", "Listing from-scratch plans"))
    limit = int(args.get("limit") or 20)
    return {"plans": [compact(item) for item in items[:limit]], "returned": min(limit, len(items)), "more_available": len(items) > limit}


def _saved_plan_view(data: Any) -> Any:
    if not isinstance(data, dict):
        return compact(data)
    keys = ("plan_id", "name", "plan_digest", "feasible", "model_name", "accelerator", "runtime", "created_by", "created_at")
    view = {key: data.get(key) for key in keys if key in data}
    if "request" in data:
        request = data["request"]
        view["request"] = compact(request) if isinstance(request, dict) else request
    if "plan" in data:
        view["plan"] = _plan_summary(data["plan"])
    return view


@tool("save_from_scratch_plan", "Save a from-scratch plan", TRAINING,
      "Compute and save a from-scratch frontier model plan under a name, without starting training. Give a flavor from frontier.toml, "
      "or model and cluster, with optional training overrides. Returns the saved plan with its plan_id, digest and summary.",
      {**FRONTIER_PLAN_PROPERTIES,
       "name": {"type": "string", "minLength": 1, "maxLength": 140, "description": "Name for the saved plan."},
       "job_name": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]{0,39}$",
                    "description": "Accepted for parity with plan_from_scratch_model; saved plans generate bundles later with any job name."},
       "include_files": {"type": "boolean", "default": False,
                         "description": "Accepted for parity with plan_from_scratch_model; saving returns the plan only."}},
      required=("name",))
def save_from_scratch_plan(ctx, args):
    _reject_unknown(args, (*PLAN_INPUTS, "name", "job_name", "include_files"))
    name = args.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ToolError("Name the plan with 1-140 characters.")
    body = _plan_inputs(args)
    body["name"] = name
    return _saved_plan_view(ctx.ok("POST", "/training-runs/frontier-plans/", "Saving the plan", body=body))


# ---------------------------------------------------------------------------
# Evaluation and comparison
# ---------------------------------------------------------------------------
@tool("list_evaluations", "List evaluations", READ, "List evaluation runs with status and headline metrics.",
      LIMIT, read_only=True, idempotent=True)
def list_evaluations(ctx, args):
    return listing(ctx, "/evaluation-runs/", args, "Listing evaluations")


@tool("get_evaluation", "Check an evaluation", READ,
      "Show an evaluation run's status, metrics against the baseline, and per-case results. result says whether the model is better: "
      "outcome is better, worse, no_clear_difference or too_few_cases (null when nothing can be compared yet), with the case count "
      "and the reason. Do not judge from the scores yourself. Pass wait_seconds to wait for it to finish.",
      {"run_id": UUID, "cases": {"type": "integer", "minimum": 0, "maximum": 50, "default": 10, "description": "Case results to include."},
       **WAIT},
      required=("run_id",), read_only=True, idempotent=True)
def get_evaluation(ctx, args):
    run_id = uid(args["run_id"], "run_id")
    run = waited(lambda: ctx.ok("GET", f"/evaluation-runs/{run_id}/", "Reading the evaluation"),
                 lambda data: data.get("status"), args.get("wait_seconds", 0))
    cases = ctx.call("GET", f"/evaluation-runs/{run_id}/cases/") if args.get("cases", 10) else None
    judged = ctx.call("GET", f"/evaluation-runs/{run_id}/decision-report/") if run.get("status") == "completed" else None
    return {"evaluation": compact(run), "result": comparison_result(judged.data) if judged and judged.ok else None, "cases": [compact(c) for c in rows(cases.data)[:args.get("cases", 10)]] if cases and cases.ok else []}


def comparison_result(report: dict) -> dict:
    """The app's own outcome for two models, in the same words everywhere."""
    return {"outcome": report.get("outcome"), "cases": report.get("sample_count"), "minimum_cases": report.get("minimum_decisive_cases"),
            "wins": report.get("wins"), "losses": report.get("losses"), "p_value": report.get("p_value"),
            "reason": (report.get("gate") or {}).get("reason")}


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


GATE_OUTCOMES = ("pass", "regression", "incomplete")


def regression_gate(evaluation: dict, report: dict) -> dict:
    """Turn an evaluation and its decision report into pass, regression or incomplete.

    Only a completed, decisive comparison with no regressed slice passes. A
    regression needs a decisive loss on the whole suite or on any slice.
    Everything else (still running, failed, cancelled, missing baseline, too
    few cases, a difference that could be chance) is incomplete, and incomplete never
    passes.
    """
    status = evaluation.get("status")
    gate = report.get("gate") if isinstance(report.get("gate"), dict) else {}
    regressed = list(report.get("regressed_slices") or [])
    if status != "completed":
        outcome = "incomplete"
        reason = {"failed": "The evaluation failed, so there is no result to gate on.",
                  "cancelled": "The evaluation was cancelled, so there is no result to gate on."}.get(
            status, "The evaluation has not finished yet.")
    elif not report.get("eligible"):
        outcome, reason = "incomplete", gate.get("reason") or "This evaluation cannot support a decision."
    elif report.get("recommended_outcome") == "reject" or regressed:
        outcome = "regression"
        reason = (gate.get("reason") if report.get("recommended_outcome") == "reject"
                  else "These slices regressed: " + ", ".join(regressed) + ".")
    elif gate.get("passed") is True and report.get("recommended_outcome") == "accept":
        outcome, reason = "pass", gate.get("reason") or "The candidate beats the baseline."
    else:
        outcome, reason = "incomplete", gate.get("reason") or "Not enough evidence to call this a pass or a regression."
    return {"outcome": outcome, "passed": outcome == "pass", "reason": reason,
            "evaluation_run_id": evaluation.get("run_id"), "status": status,
            "verdict": report.get("outcome"), "wins": report.get("wins"), "losses": report.get("losses"), "p_value": report.get("p_value"),
            "sample_count": report.get("sample_count"), "minimum_decisive_cases": report.get("minimum_decisive_cases"),
            "candidate_accuracy": report.get("candidate_accuracy"), "baseline_accuracy": report.get("baseline_accuracy"),
            "candidate_uncertainty": report.get("candidate_uncertainty"),
            "baseline_uncertainty": report.get("baseline_uncertainty"),
            "regressed_slices": regressed, "improved_slices": list(report.get("improved_slices") or []),
            "candidate_model_version": report.get("candidate_model_version") or evaluation.get("candidate_model_version"),
            "baseline_model_version": report.get("baseline_model_version") or evaluation.get("baseline_model_version"),
            "suite_version": report.get("suite_version") or evaluation.get("suite_version")}


@tool("check_regression_gate", "Check a regression gate", READ,
      "Read a finished evaluation as a CI gate: outcome is pass, regression or incomplete. Only a decisive win with no "
      "regressed slice passes; anything unfinished, failed or too small to call is incomplete, never a pass.",
      {"run_id": {**UUID, "description": "The evaluation run id (from evaluate_training_run or list_evaluations)."}},
      required=("run_id",), read_only=True, idempotent=True)
def check_regression_gate(ctx, args):
    run_id = uid(args["run_id"], "run_id")
    evaluation = ctx.ok("GET", f"/evaluation-runs/{run_id}/", "Reading the evaluation")
    report = ctx.ok("GET", f"/evaluation-runs/{run_id}/decision-report/", "Reading the decision report")
    return regression_gate(evaluation, report)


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


def _chat(ctx, model, messages, max_tokens, temperature, seed=None, device=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if seed is not None:
        body["seed"] = seed
    if device is not None:
        body["device"] = device
    data = ctx.ok("POST", "/inference/chat/completions", "Chatting with the model", body=body)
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


@tool("list_deployments", "List deployments", READ,
      "List named deployments: the stable model names apps call on the chat completions API, and the model each one serves.",
      {}, read_only=True, idempotent=True)
def list_deployments(ctx, args):
    return {"deployments": [compact(item) for item in rows(ctx.ok("GET", "/deployments/", "Listing deployments"))]}


@tool("deploy_model", "Deploy a model under a name", DEPLOY,
      "Serve a chat-ready model under a stable name, in one step. Apps then call POST /api/v1/inference/chat/completions with "
      "\"model\": \"<name>\". Deploying an existing name points it at the new model; rollback_deployment undoes that.",
      {"name": {"type": "string", "pattern": "^[a-z0-9-]{1,48}$", "description": "Lowercase name, for example 'support-bot'."},
       "model_version": {**UUID, "description": "The model to serve, usually a training run's output model id."},
       "system_prompt": {"type": "string", "maxLength": 8000},
       "temperature": {"type": "number", "minimum": 0, "maximum": 2},
       "max_tokens": {"type": "integer", "minimum": 1, "maximum": 4096}},
      required=("name", "model_version"), idempotent=True)
def deploy_model(ctx, args):
    body = {key: args[key] for key in ("name", "system_prompt", "temperature", "max_tokens") if key in args}
    body["model_version"] = uid(args["model_version"], "model_version")
    deployed = ctx.ok("POST", "/deployments/", "Deploying", body=body)
    return {"deployment": compact(deployed),
            "use_it": {"method": "POST", "path": "/api/v1/inference/chat/completions",
                       "body": {"model": args["name"], "messages": [{"role": "user", "content": "Hello"}]}}}


@tool("rollback_deployment", "Roll back a deployment", DEPLOY,
      "Point a named deployment back at the model it served before the last deploy.",
      {"name": {"type": "string", "pattern": "^[a-z0-9-]{1,48}$"}}, required=("name",), destructive=True)
def rollback_deployment(ctx, args):
    return compact(ctx.ok("POST", f"/deployments/{args['name']}/rollback/", "Rolling back"))


@tool("check_hub_publish", "Check publishing to the model hub", READ,
      "Check whether a finished training run can be published to the model hub, and what is missing (hub sign-in, output files).",
      {"run_id": UUID}, required=("run_id",), read_only=True, idempotent=True)
def check_hub_publish(ctx, args):
    return compact(ctx.ok("GET", f"/training-runs/{uid(args['run_id'], 'run_id')}/hub-publish/", "Checking publishing"))


@tool("publish_to_hub", "Publish to the model hub", DEPLOY,
      "Upload a finished run's model files and a model card to a model hub repository the person owns. Creates a private repository "
      "unless public publishing is allowed. Needs the admin role and a connected hub account. Confirm the repo_id with the person first.",
      {"run_id": UUID, "repo_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$", "maxLength": 200},
       "private": {"type": "boolean", "default": True}},
      required=("run_id", "repo_id"), open_world=True)
def publish_to_hub(ctx, args):
    return compact(ctx.ok("POST", f"/training-runs/{uid(args['run_id'], 'run_id')}/hub-publish/", "Publishing",
                          body={"repo_id": args["repo_id"], "private": args.get("private", True)}))


# ---------------------------------------------------------------------------
# Model builds: describe a model, and let ModelAnvil write examples, train, test and (optionally) deploy it
# ---------------------------------------------------------------------------
BUILD_DONE = ("completed", "failed", "cancelled", "waiting")
CASES_SHOWN = 20


BUILD_VERDICT = {
    "better": "The trained model is better than its base model on the blind test.",
    "worse": "The trained model is worse than its base model on the blind test.",
    "no_clear_difference": "The blind test found no clear difference; do not call the model improved.",
    "too_few_cases": "The blind test is too small to compare the two models; do not call the model improved.",
}


def _build_view(data: dict) -> dict:
    """The parts of a build an agent acts on; the full example list stays in the app."""
    keys = ("build_id", "name", "model", "status", "step", "review", "deploy_policy", "error", "verdict", "deployment",
            "written", "kept", "source", "split", "training_run", "dataset_revision", "created_at", "started_at", "finished_at")
    view = {key: data.get(key) for key in keys}
    view["steps"] = [{"id": step.get("id"), "state": step.get("state"), "note": step.get("note")} for step in data.get("steps") or []]
    if test := data.get("test_version"):
        view["test_version"] = {key: test.get(key) for key in ("id", "name", "version", "cases", "used", "add_fresh_cases")}
    result = data.get("result") or {}
    if result.get("evaluation"):
        view["evaluation"] = result["evaluation"]
        view["reason"] = result["evaluation"].get("reason")
        view["verdict_meaning"] = BUILD_VERDICT.get(data.get("verdict"), "")
        if result["evaluation"].get("against", "base") != "base":  # a next version is judged against an earlier version of the same model
            view["verdict_meaning"] = view["verdict_meaning"].replace("its base model", f'version {result["evaluation"]["against_version"]}')
        view["cases"] = [{key: case[key] for key in ("input", "expected", "base_answer", "compared_answer", "trained_answer",
                                                     "base_passed", "compared_passed", "trained_passed") if key in case}
                         for case in (result.get("cases") or [])[:CASES_SHOWN]]
    elif result.get("preview"):
        view["preview"] = result["preview"]
        view["cases"] = [{key: case.get(key) for key in ("input", "expected", "base_answer", "trained_answer")}
                         for case in (result.get("cases") or [])[:CASES_SHOWN]]
    if result.get("start_warnings") and data.get("status") in ("queued", "running", "waiting"):
        view["warnings"] = result["start_warnings"]
    if result.get("speed"):
        view["speed"] = result["speed"]
    view["sent"] = data.get("sent")
    if data.get("test_ready_at"):
        view["test_ready_at"] = data["test_ready_at"]
        if data.get("review") == "me":
            view["next"] = ("The blind test is written first. Tell the person about when it is ready (test_ready_at): it needs their approval, "
                            "and after that nothing does until the result is in.")
    if data.get("status") == "waiting" and data.get("step") == "approve":
        view["test_cases"] = [{key: case.get(key) for key in ("id", "input", "expected")} for case in data.get("test_cases") or []]
        view["next"] = ("Show the person all of these blind test cases. Pass on each correction they give with change_build_test_case. "
                        "When they agree, call approve_model_build.")
    elif data.get("status") == "completed":
        view["next"] = (f"Deployed as \"{data['deployment']}\": apps call POST /api/v1/inference/chat/completions with "
                        f"\"model\": \"{data['deployment']}\"." if data.get("deployment") else
                        "Not deployed. Tell the person the verdict and reason; use deploy_model only if they still want it served.")
    return view


@tool("describe_model", "Describe the model you want", TRAINING,
      "Turn one sentence (what the model should do, its labels, the language) into an editable model spec and a build plan. Changes "
      "nothing. Fields it had to guess are listed in assumptions. comparison says which requests (size, device, speed) the build "
      "will not meet or can only measure; check those with the person before start_model_build. Sorting and yes/no checks are "
      "supported; extraction and chat are previews without a verdict.",
      {"description": {"type": "string", "minLength": 12, "maxLength": 2000,
                       "description": "For example: 'Sort support tickets into billing, access and technical, in English.'"}},
      required=("description",), read_only=True, idempotent=True)
def describe_model(ctx, args):
    data = ctx.ok("POST", "/model-specs/draft/", "Reading the description", body={"description": args["description"], "deploy": "never"})
    plan = data.get("plan")
    if plan is None:
        return {"spec": data.get("spec"), "assumptions": data.get("assumptions"), "plan": None,
                "next": "The description does not say which job this is. Ask the person whether the model should sort messages into labels "
                        "(classification), check them against a policy (guardrail), pull out fields (extraction, a preview) or write replies "
                        "(chat, a preview). Then describe it again with that job named."}
    unmet = [row["text"] for row in plan.get("comparison") or [] if row.get("status") == "different"]
    keys = [f"{row['code']}:{row['actual']}" for row in plan.get("comparison") or [] if row.get("status") == "different"]
    choices = data.get("teachers") or []
    return {"spec": data.get("spec"), "assumptions": data.get("assumptions"),
            "plan": {key: plan.get(key) for key in ("base_model", "support", "comparison", "language", "steps", "warnings")},
            "teachers": choices,
            "next": ("This build will not do everything that was asked. Tell the person each difference: " + " ".join(unmet) + " Only if they "
                     "agree, pass spec to start_model_build with accept_differences " + json.dumps(keys) + ". " if unmet else
                     "Check the assumptions and the language note with the person, then pass spec to start_model_build. ")
                    + ("Ask the person who should write the examples: a model on this computer, which sends nothing outside, or one of the others in "
                       "teachers. For those, name the provider, what it receives and what its terms say: whether it learns from that, and whether they limit training other models on its answers. Unknown means nobody checked, so say so and give the link. Say it may charge. Pass "
                       "the id they pick as teacher_model." if len(choices) > 1 else
                       "Pass teacher_model \"this_computer\": a model on this computer writes the examples and nothing is sent outside.")}


@tool("start_model_build", "Build a model from a spec", TRAINING,
      "Start a build that runs in the background: a teacher model writes a blind test, then training examples, reviewing each one, "
      "the model trains, and it is scored against its base model. review 'me' (default) asks someone to approve the blind test, "
      "which is ready first, and never trains before that; 'skip' goes straight on. deploy 'if_better' serves it under the model's name for apps without asking anyone when the blind test shows it is better than its base model, "
      "whatever its score, so use it only when the person asked for that. It needs the deploy permission. With 'never' (default) the person sees the score and chooses. Follow it with get_model_build.",
      {"spec": {"type": "object", "description": "The spec from describe_model, edited if needed. Send this or description."},
       "description": {"type": "string", "minLength": 12, "maxLength": 2000,
                       "description": "What the model should do, in place of a spec. With dataset_revision the job and labels come from the examples."},
       "dataset_revision": {"type": "integer", "minimum": 1,
                            "description": "Build from the person's own examples: revision.id from upload_dataset or list_datasets. At least 30 rows are set "
                                           "aside as the blind test when there are enough, or none when test_version names an approved test; a teacher only fills "
                                           "labels with too few rows and never sees a row."},
       "review": {"type": "string", "enum": ["me", "skip"], "default": "me"},
       "deploy": {"type": "string", "enum": ["never", "if_better"], "default": "never",
                  "description": "if_better is refused for the next version of a model that already has one: a person compares it with the live version and chooses."},
       "accept_differences": {"type": "array", "items": {"type": "string", "maxLength": 128}, "maxItems": 10,
                              "description": "Only after the person agreed: each 'different' row of the plan's comparison as code:actual, "
                                             "as describe_model's next line gives them."},
       "test_version": {**UUID, "description": "Id of an approved blind test (test_version.id of an earlier build) to score this model on the same "
                                              "questions. Its labels must match the spec. With dataset_revision, rows that repeat its cases are left out of training. "
                                              "Leave out for a new test."},
       "model": {**UUID, "description": "Id of the model this is the next version of (model.id of an earlier build), when the person says so. "
                                       "It is then compared with the live version. Left out, the build starts a new model, also when the name is the same."},
       "teacher_model": {"type": "string", "maxLength": 128,
                         "description": "Who writes the examples, as the person chose: an id from describe_model's teachers. \"this_computer\" sends "
                                        "nothing outside. A build does not start without it, and never uses another teacher. Only a build from the person's own examples that needs no written rows can leave it out."}},
      required=())
def start_model_build(ctx, args):
    if ("spec" in args) == ("description" in args):
        raise ToolError("Send either spec or description.")
    deploy = args.get("deploy", "never")
    if deploy == "if_better" and ctx.scopes and DEPLOY not in ctx.scopes:
        raise ToolError("Deploying needs the 'Export and deploy' permission on this connection. "
                        "Start the build with deploy 'never', or reconnect and grant it.", {"required_scope": DEPLOY})
    body = {**{key: args[key] for key in ("spec", "description", "dataset_revision") if key in args}, "review": args.get("review", "me"), "deploy": deploy,
            "accept_differences": list(args.get("accept_differences") or [])}
    if args.get("teacher_model"):
        body["teacher_model"] = args["teacher_model"]
    if args.get("test_version"):
        body["test_version"] = uid(args["test_version"], "test_version")
    if args.get("model"):
        body["model"] = uid(args["model"], "model")
    return _build_view(ctx.ok("POST", "/model-builds/", "Starting the build", body=body))


@tool("list_model_builds", "List model builds", READ,
      "List recent model builds in the project with their status, verdict and deployment name.",
      LIMIT, read_only=True, idempotent=True)
def list_model_builds(ctx, args):
    items = rows(ctx.ok("GET", "/model-builds/", "Listing builds"))
    limit = args.get("limit", 20)
    return {"builds": [{key: item.get(key) for key in ("build_id", "name", "model", "status", "step", "verdict", "deployment", "error", "created_at", "finished_at", "test_version")}
                       for item in items[:limit]], "more_available": len(items) > limit}


@tool("get_model_build", "Check a model build", READ,
      "Show one build: each step, the blind-test verdict (better, worse, no_clear_difference or too_few_cases) with its reason and "
      "cases, where it is served, and in sent what left this computer (never the text; not_recorded is not the same as nothing). Pass wait_seconds to wait until it "
      "finishes or needs someone (status waiting) instead of polling. Builds take minutes to hours.",
      {"build_id": UUID, **WAIT}, required=("build_id",), read_only=True, idempotent=True)
def get_model_build(ctx, args):
    build_id = uid(args["build_id"], "build_id")
    read = lambda: ctx.ok("GET", f"/model-builds/{build_id}/", "Reading the build")  # noqa: E731
    deadline = time.monotonic() + max(0, int(args.get("wait_seconds") or 0))
    data = read()
    while data.get("status") not in BUILD_DONE and time.monotonic() + POLL_SECONDS <= deadline:
        time.sleep(POLL_SECONDS)
        data = read()
    return _build_view(data)


@tool("approve_model_build", "Approve a build's blind test", TRAINING,
      "Approve the blind test cases of a build that is waiting for review, so it trains. Show the cases to the person first.",
      {"build_id": UUID}, required=("build_id",))
def approve_model_build(ctx, args):
    return _build_view(ctx.ok("POST", f"/model-builds/{uid(args['build_id'], 'build_id')}/approve/", "Approving"))


@tool("change_build_test_case", "Correct a build's blind test", TRAINING,
      "Pass on a person's correction to the blind test of a build that is waiting for review: change a case's message or expected "
      "answer, remove a case, put a removed one back, or add one the person gave you. Only make changes the person asked for; the test "
      "is theirs. A message that copies a training example is refused. Afterwards call approve_model_build once the person agrees.",
      {"build_id": UUID,
       "action": {"type": "string", "enum": ["correct", "remove", "put_back", "add"]},
       "case_id": {"type": "string", "maxLength": 12, "description": "The case's id from get_model_build, such as c4. Not used by add."},
       "input": {"type": "string", "maxLength": 2000, "description": "The message. Needed to add; optional when correcting."},
       "expected": {"type": "string", "maxLength": 2000, "description": "The right answer; for a sorting job, one of its labels. Needed to add."}},
      required=("build_id", "action"))
def change_build_test_case(ctx, args):
    path = f"/model-builds/{uid(args['build_id'], 'build_id')}/test-cases/"
    action, fields = args["action"], {key: args[key] for key in ("input", "expected") if key in args}
    if action == "add":
        if len(fields) != 2:
            raise ToolError("Send input and expected for the new case.")
        return _build_view(ctx.ok("POST", path, "Adding the case", body=fields))
    if not re.fullmatch(r"c\d+", args.get("case_id") or ""):
        raise ToolError("Send the case_id shown by get_model_build, such as c4.")
    path += f"{args['case_id']}/"
    if action == "remove":
        return _build_view(ctx.ok("DELETE", path, "Removing the case"))
    if action == "correct" and not fields:
        raise ToolError("Send the corrected input, expected or both.")
    return _build_view(ctx.ok("PATCH", path, "Correcting the case", body=fields if action == "correct" else {"removed": False}))


@tool("cancel_model_build", "Cancel a model build", TRAINING,
      "Stop a build that is still running or waiting, and its training if that has started. A model it already finished stays; nothing more is deployed.",
      {"build_id": UUID}, required=("build_id",), destructive=True)
def cancel_model_build(ctx, args):
    return _build_view(ctx.ok("POST", f"/model-builds/{uid(args['build_id'], 'build_id')}/cancel/", "Cancelling"))


TOOLS.sort(key=lambda item: item.name)
BY_NAME = {item.name: item for item in TOOLS}

INSTRUCTIONS = (
    "ModelAnvil trains and evaluates small language models. The shortest path: describe_model with one sentence, "
    "start_model_build with its spec, then get_model_build with wait_seconds until it finishes or waits for approval. "
    "The step-by-step loop: list_projects, then upload_dataset "
    "(purpose training) or list_datasets, start_fine_tune with the revision's numeric id, get_training_run with wait_seconds "
    "until it completes, get_training_report for the verdict and suggested next step (train again if it says so), "
    "evaluate_training_run and get_evaluation, compare_run_to_base or compare_models, chat_with_model to try it, then "
    "deploy_model to serve it under a name (or export_training_run, create_release_candidate and deploy_release for a gated "
    "release) and publish_to_hub to share it. Write tools change the workspace; tell the person what you are about to do."
)
