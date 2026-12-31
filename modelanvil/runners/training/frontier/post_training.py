"""Instruction tuning and direct preference optimization on sharded scratch checkpoints.

Only one sharded model is live. Before any DPO updates, each rank scores its
partition with the frozen SFT weights. The resulting two numbers per pair can
spill to local disk. Resume reconstructs those scores from the same SFT parent.
"""
from __future__ import annotations

import json
import math
import sqlite3
import tempfile
from contextlib import closing, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from modelanvil.runners.alignment.torch_dpo import preference_loss
from modelanvil.runners.training.frontier.decoding import greedy
from modelanvil.runners.training.frontier.full_shard import build_sharded_model
from modelanvil.runners.training.frontier.planner import normalize_post_training
from modelanvil.runners.training.frontier.post_data import (
    CHAT_TEMPLATE, EOS, IGNORE, checkpoint_tokenizer, index_data, read_row, shifted,
)
from modelanvil.runners.training.frontier.shard_checkpoint import load_sharded, read_metadata, save_sharded


@contextmanager
def _dataset(inputs, output, tokenizer, limit):
    """Use the same immutable token index on all workers. Delete it when the workers finish."""
    root = dist.get_rank() == 0
    if root:
        output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".post-", dir=output) if root else nullcontext() as temp:
        info = [None]
        if root:
            info[0] = (Path(temp).name, index_data(inputs, Path(temp) / "rows.db", tokenizer, limit))
        dist.broadcast_object_list(info, src=0)
        name, summary = info[0]
        path = (output / name / "rows.db").resolve()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            yield db, summary
        dist.barrier()


def _batch(db, split, indices, device):
    # Empty ranks run one zero-weight example to join every FSDP collective.
    # Each pair is concatenated along the batch dimension for a single forward.
    examples = [read_row(db, split, i) for i in indices or [0]]
    sequences = [shifted(sequence) for row in examples for sequence in row["sequences"]]
    width = max(len(ids) for ids, _ in sequences)
    x = torch.tensor([ids + [0] * (width - len(ids)) for ids, _ in sequences], dtype=torch.long, device=device)
    y = torch.tensor([labels + [IGNORE] * (width - len(labels)) for _, labels in sequences],
                     dtype=torch.long, device=device)
    return x, y, [row["category"] for row in examples]


def _indices(count, batch, step, epoch=None, seed=0):
    """Each rank owns a fixed stride of records, so its reference cache is local."""
    rank, world = dist.get_rank(), dist.get_world_size()
    size = len(range(rank, count, world))
    positions = range(step * batch, min((step + 1) * batch, size))
    if epoch is None or not size:
        return [rank + world * i for i in positions]
    # Constant memory deterministic permutation, even after restarting mid-epoch.
    rng = np.random.default_rng([seed, epoch, rank])
    stride = int(rng.integers(1, size + 1))
    while math.gcd(stride, size) != 1:
        stride += 1
    offset = int(rng.integers(size))
    return [rank + world * ((offset + i * stride) % size) for i in positions]


def _logps(model, x, y):
    return model(x, y, sequence_logps=True)[0]


@torch.no_grad()
def _reference(model, db, count, batch, device, file):
    model.eval()
    local_size = math.ceil(count / dist.get_world_size())
    scores = np.memmap(file, mode="w+", dtype=np.float32, shape=(local_size, 2))
    for step in range(math.ceil(local_size / batch)):
        indices = _indices(count, batch, step)
        x, y, _ = _batch(db, "preferences", indices, device)
        values = _logps(model, x, y).view(-1, 2)
        scores[step * batch:step * batch + len(indices)] = values[:len(indices)].cpu().numpy()
    return scores


def _scores(row):
    pairs, wins, ties, margin, nll, tokens, *generated = row
    result = {"pairs": int(pairs), "preferred": int(wins), "ties": int(ties),
              "preference_accuracy": wins / pairs, "mean_logp_margin": margin / pairs,
              "chosen_nll_per_token": nll / tokens}
    if generated:
        exact, rejected, truncated = generated
        result.update(exact_matches=int(exact), rejected_matches=int(rejected),
                      exact_match_rate=exact / pairs, truncated=int(truncated))
    return result


def _generated(model, db, indices, limit, device):
    prompts, answers = [], []
    for i in indices or [0]:
        chosen, rejected = read_row(db, "evaluation", i)["sequences"]
        start = chosen[1][0][0]
        prompts.append(chosen[0][:start])
        answers.append((chosen[0][start:], rejected[0][start:]))
    completions = greedy(model, prompts, limit, device)
    return torch.tensor([[ids == good, ids == bad, ids[-1] != EOS]
                         for ids, (good, bad) in zip(completions, answers, strict=True)],
                        dtype=torch.float64, device=device)


@torch.no_grad()
def evaluate(model, db, data, batch, device, generate_tokens):
    """Keep held-out rows out of updates. Report raw policy likelihoods, never training reward."""
    model.eval()
    count, categories = data["counts"]["evaluation"], data["categories"]
    category_ids = {name: i for i, name in enumerate(categories)}
    totals = torch.zeros((len(categories), 9 if generate_tokens else 6), dtype=torch.float64, device=device)
    for step in range(math.ceil(count / (dist.get_world_size() * batch))):
        indices = _indices(count, batch, step)
        x, y, groups = _batch(db, "evaluation", indices, device)
        logps = _logps(model, x, y).view(-1, 2)
        margin = logps[:, 0] - logps[:, 1]
        rows = torch.stack((torch.ones_like(margin), margin > 0, margin == 0, margin, -logps[:, 0],
                            (y[::2] != IGNORE).sum(dim=1)), dim=1).double()
        if generate_tokens:
            rows = torch.cat((rows, _generated(model, db, indices, generate_tokens, device)), dim=1)
        if indices:
            ids = torch.tensor([category_ids[g] for g in groups], dtype=torch.long, device=device)
            totals.index_add_(0, ids, rows)
    dist.all_reduce(totals)
    if not torch.isfinite(totals).all() or int(totals[:, 0].sum()) != count:
        raise ValueError("Incomplete or nonfinite evaluation.")
    return {"overall": _scores(totals.sum(0).tolist()),
            "categories": {name: _scores(row) for name, row in zip(categories, totals.tolist(), strict=True)}}


def _update(model, db, indices, optimizer, reference, beta, device, auxiliary_coefficient):
    is_sft = reference is None
    x, y, _ = _batch(db, "sft" if is_sft else "preferences", indices, device)
    optimizer.zero_grad(set_to_none=True)
    logps, auxiliary = model(x, y, sequence_logps=True)
    if not indices:
        objective = logps.sum() * 0.0
        units = 0
    elif is_sft:
        objective = -logps.sum()
        units = (y != IGNORE).sum()
    else:
        local = [i // dist.get_world_size() for i in indices]
        before = torch.as_tensor(reference[local], device=device)
        units = len(indices)
        objective = preference_loss(logps[::2], logps[1::2], before[:, 0], before[:, 1], beta) * units
    if auxiliary_coefficient:
        # Keep routed experts balanced during post-training too, scaled with
        # the same normalization as the task loss below.
        objective = objective + auxiliary_coefficient * auxiliary.float() * units
    # FSDP averages gradients over ranks. Normalize by the actual global number
    # of answer tokens (SFT) or pairs (DPO), even on a short final batch.
    totals = torch.stack((objective.detach().double(), torch.as_tensor(units, device=device, dtype=torch.float64)))
    dist.all_reduce(totals)
    if not torch.isfinite(totals).all() or totals[1] <= 0:
        raise FloatingPointError("Invalid post-training loss or empty global batch.")
    (objective * (dist.get_world_size() / totals[1].float())).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not math.isfinite(float(norm)):
        raise FloatingPointError("Nonfinite post-training gradient.")
    optimizer.step()
    return float(totals[0] / totals[1])


def _metadata(folder):
    meta = read_metadata(folder)
    if meta["world_size"] != dist.get_world_size():
        raise ValueError(f"Launch {meta['world_size']} workers to match the parent checkpoint.")
    digests = [None] * dist.get_world_size()
    dist.all_gather_object(digests, meta["digest"])
    if len(set(digests)) != 1:
        raise ValueError("All workers must see the same checkpoint.")
    return meta


def _train_stage(stage, model, parent, tokenizer, db, data, folder, settings, device, *,
                 resume, budget, checkpoint_every, retention, max_length, activation_checkpointing):
    is_sft = stage == "sft"
    batch = settings["batch_size"]
    count = data["counts"]["sft" if is_sft else "preferences"]
    per_epoch = math.ceil(count / (batch * dist.get_world_size()))
    epochs, lr = settings[f"{stage}_epochs"], settings[f"{stage}_learning_rate"]
    steps = epochs * per_epoch
    auxiliary_coefficient = parent["recipe"].get("moe_aux_coef", 0.01)
    recipe = {
        "stage": stage, "steps": steps, "epochs": epochs, "learning_rate": lr, "batch_size": batch,
        "seed": parent["recipe"]["seed"], "precision": parent["recipe"]["precision"], "max_length": max_length,
        "parent_digest": parent["digest"], "data_digest": data["digest"], "chat_template": CHAT_TEMPLATE,
        "activation_checkpointing": activation_checkpointing, "sampler": "rank-stride-v1",
        "moe_aux_coef": auxiliary_coefficient,
    }
    if not is_sft:
        recipe.update(beta=settings["beta"], reference_digest=parent["digest"])
    previous = _metadata(folder) if (folder / "metadata.json").is_file() else None
    if previous is not None:
        if not resume or previous["recipe"] != recipe or previous["tokenizer"] != parent["tokenizer"]:
            raise ValueError(f"Existing {stage} checkpoint requires --resume and identical settings, data and parent.")
        if previous["step"] == steps:
            load_sharded(folder, model, previous)
            return previous
    start = previous["step"] if previous else 0
    stop = min(steps, budget) if budget is not None else steps
    if stop <= start:
        raise ValueError("stop_after must advance past the checkpoint step.")
    with tempfile.TemporaryFile() if not is_sft else nullcontext() as file:
        # Cache BEFORE restoring any partially trained DPO weights.
        reference = None if is_sft else _reference(model, db, count, batch, device, file)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
        if previous:
            load_sharded(folder, model, previous, optimizer=optimizer, recipe=recipe)
        model.train()
        for step in range(start, stop):
            epoch, offset = divmod(step, per_epoch)
            indices = _indices(count, batch, offset, epoch, recipe["seed"])
            loss = _update(model, db, indices, optimizer, reference, settings["beta"], device,
                           auxiliary_coefficient)
            completed = step + 1
            seen = epoch * count + min(count, (offset + 1) * batch * dist.get_world_size())
            if dist.get_rank() == 0:
                folder.parent.mkdir(parents=True, exist_ok=True)
                with (folder.parent / "history.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"step": completed, "epoch": epoch + 1, "loss": loss, "seen": seen}) + "\n")
            if completed == stop or checkpoint_every and completed % checkpoint_every == 0:
                save_sharded(folder, model, optimizer, step=completed, samples_seen=seen, recipe=recipe,
                             tokenizer_info=parent["tokenizer"], tokenizer=tokenizer, retention=retention)
        optimizer.zero_grad(set_to_none=True)
    return _metadata(folder)


def _report(output, report):
    if dist.get_rank() == 0:
        temp = output / ".report.json.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(output / "report.json")


def run_post_training(checkpoint, inputs, output, settings, device, *, max_length=None, activation_checkpointing=True,
                      checkpoint_every=100, retention=2, resume=False, stop_after=None, until="dpo", generate_tokens=0):
    """Load a pretrained model once, then SFT, DPO and score all three on the same held-out pairs."""
    settings = normalize_post_training(settings)
    if (type(checkpoint_every) is not int or not 0 <= checkpoint_every <= 10**9
            or type(retention) is not int or not 1 <= retention <= 20 or until not in ("sft", "dpo")):
        raise ValueError("Invalid checkpoint schedule, retention or training stage.")
    if type(generate_tokens) is not int or not 0 <= generate_tokens <= 4096:
        raise ValueError("eval_generate_tokens must be between 0 and 4096.")
    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError("stop_after must be a positive integer.")
    base = _metadata(checkpoint)
    if base["recipe"].get("stage") or base["step"] != base["recipe"]["steps"]:
        raise ValueError("Start from a completed pretraining checkpoint.")
    context = base["model_config"]["context"]
    limit = min(4096, context) if max_length is None else max_length
    if type(limit) is not int or not 2 <= limit <= context:
        raise ValueError("max_length must be an integer that fits the model context.")
    for stage in ("sft", "dpo"):
        target = output / stage / "checkpoint"
        if target.resolve() == checkpoint.resolve():
            raise ValueError("Post-training must use a separate output directory.")
        if not resume and (target / "metadata.json").exists():
            raise ValueError("Use --resume to continue post-training or choose a fresh output directory.")
    tokenizer = checkpoint_tokenizer(checkpoint, base)
    with _dataset(inputs, output, tokenizer, limit) as (db, data):
        model = build_sharded_model(base["model_config"], device, seed=base["recipe"]["seed"],
                                    precision=base["recipe"]["precision"], activation_checkpointing=activation_checkpointing,
                                    initialize=False)
        load_sharded(checkpoint, model, base)
        report = {
            "schema_version": "modelanvil.frontier-post-training.v1", "complete": False, "production_qualified": False,
            "world_size": dist.get_world_size(), "device": device.type, "data": data, "chat_template": CHAT_TEMPLATE,
            "eval_generate_tokens": generate_tokens,
            "stages": {"pretrain": {"digest": base["digest"], "step": base["step"],
                                     "evaluation": evaluate(model, db, data, settings["batch_size"], device, generate_tokens)}},
        }
        parent = base
        for stage in ("sft", "dpo"):
            parent = _train_stage(stage, model, parent, tokenizer, db, data, output / stage / "checkpoint",
                                  settings, device, resume=resume, budget=stop_after, checkpoint_every=checkpoint_every,
                                  retention=retention, max_length=limit, activation_checkpointing=activation_checkpointing)
            finished = parent["step"] == parent["recipe"]["steps"]
            stage_report = {"digest": parent["digest"], "step": parent["step"], "samples_seen": parent["samples_seen"],
                            "complete": finished, "recipe": parent["recipe"]}
            report["stages"][stage] = stage_report
            if finished:
                stage_report["evaluation"] = evaluate(model, db, data, settings["batch_size"], device, generate_tokens)
            if stop_after is not None:
                stop_after -= parent["step"]
            if stage == "dpo" and finished:
                report["complete"] = True
                before = report["stages"]["sft"]["evaluation"]["categories"]
                after = stage_report["evaluation"]["categories"]
                report["regressions_vs_sft"] = {
                    key: [name for name in ("preference_accuracy", "exact_match_rate", "chosen_nll_per_token")
                          if name in metrics and (metrics[name] > before[key][name] if name == "chosen_nll_per_token"
                                                  else metrics[name] < before[key][name])]
                    for key, metrics in after.items()
                }
            _report(output, report)
            if not finished or stage == until or stop_after == 0:
                break
        return report
