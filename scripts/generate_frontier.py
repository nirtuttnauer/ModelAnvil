#!/usr/bin/env python3
"""Generate greedily from a scratch FSDP2 checkpoint on its original number of ranks.

    torchrun --nproc-per-node=2 scripts/generate_frontier.py \
        --checkpoint /shared/run/checkpoint --prompt "Once upon a time"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def generate(folder: Path, prompt: str, max_new_tokens: int, device) -> dict:
    import torch
    import torch.distributed as dist

    from modelanvil.runners.training.frontier.corpus_shards import BYTE_TOKENIZER, byte_token_ids
    from modelanvil.runners.training.frontier.full_shard import build_sharded_model
    from modelanvil.runners.training.frontier.shard_checkpoint import load_sharded, read_metadata
    from modelanvil.runners.training.frontier.tokenizer_fast import load_corpus_tokenizer

    meta = read_metadata(folder)
    config = meta["model_config"]
    if dist.get_world_size() != meta["world_size"]:
        raise ValueError(f"Use torchrun with {meta['world_size']} total workers for this checkpoint.")
    if meta["tokenizer"] == BYTE_TOKENIZER and config["vocab"] == 260:
        tokenizer = None
        ids = byte_token_ids(prompt)
    else:
        tokenizer = load_corpus_tokenizer(folder / meta["generation"] / "tokenizer.json", expected=meta["tokenizer"])
        ids = tokenizer.encode(prompt)
    if not ids or len(ids) + max_new_tokens - 1 > config["context"]:
        raise ValueError("Provide a nonempty prompt and a completion that fits the model context.")
    model = build_sharded_model(config, device, seed=meta["recipe"]["seed"], precision=meta["recipe"]["precision"],
                                activation_checkpointing=False, initialize=False)
    load_sharded(folder, model, meta)
    model.eval()
    completion = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, _ = model(torch.tensor([ids], dtype=torch.long, device=device), last_only=True)
            scores = logits[0, -1].float()
            scores[[0, 1, 3]] = -torch.inf  # pad, beginning-of-sequence, unknown
            selected = scores.argmax()
            dist.broadcast(selected, src=0)
            token = selected.item()
            if token == BYTE_TOKENIZER["eos_id"]:
                break
            ids.append(token)
            completion.append(token)
    text = (tokenizer.decode(completion) if tokenizer else
            bytes(token - 4 for token in completion).decode("utf-8", errors="replace"))
    return {"text": text, "token_ids": completion, "step": meta["step"], "checkpoint_digest": meta["digest"]}


def main() -> None:
    import torch.distributed as dist

    from modelanvil.runners.training.frontier.distributed import init_process_group, resolve_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = resolve_device(args.device, rank=rank)
    with tempfile.TemporaryDirectory() as work:
        init_process_group(backend="nccl" if device.type == "cuda" else "gloo", rank=rank, world=world,
                           init_method=None if "RANK" in os.environ else (Path(work) / "store").as_uri())
        try:
            result = generate(args.checkpoint, args.prompt, args.max_new_tokens, device)
            if rank == 0:
                print(json.dumps(result, ensure_ascii=False))
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
