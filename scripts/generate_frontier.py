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


def generate(folder: Path, prompt: str, max_new_tokens: int, device, *, mode="auto", history=None, system=None) -> dict:
    import torch.distributed as dist

    from modelanvil.runners.training.frontier.corpus_shards import byte_token_ids
    from modelanvil.runners.training.frontier.decoding import greedy
    from modelanvil.runners.training.frontier.full_shard import build_sharded_model
    from modelanvil.runners.training.frontier.post_data import CHAT_TEMPLATE, EOS, chat_prompt, checkpoint_tokenizer
    from modelanvil.runners.training.frontier.shard_checkpoint import load_sharded, read_metadata

    meta = read_metadata(folder)
    config = meta["model_config"]
    if dist.get_world_size() != meta["world_size"]:
        raise ValueError(f"Use torchrun with {meta['world_size']} total workers for this checkpoint.")
    tokenizer = checkpoint_tokenizer(folder, meta)
    template = meta["recipe"].get("chat_template")
    if template not in (None, CHAT_TEMPLATE):
        raise ValueError("Unknown checkpoint chat template.")
    chat = mode == "chat" or (mode == "auto" and template is not None)
    if chat:
        if history is not None and not isinstance(history, list):
            raise ValueError("History must be a JSON array of prior turns.")
        messages = [{"role": "system", "content": system}] if system is not None else []
        messages.extend(history or [])
        messages.append({"role": "user", "content": prompt})
        ids = chat_prompt(tokenizer, messages)
    else:
        if history is not None or system is not None:
            raise ValueError("Use chat mode for system messages or prior turns.")
        ids = tokenizer.encode(prompt) if tokenizer else byte_token_ids(prompt)
    if not ids or len(ids) + max_new_tokens - 1 > config["context"]:
        raise ValueError("Provide a nonempty prompt and a completion that fits the model context.")
    model = build_sharded_model(config, device, seed=meta["recipe"]["seed"], precision=meta["recipe"]["precision"],
                                activation_checkpointing=False, initialize=False)
    load_sharded(folder, model, meta)
    model.eval()
    completion = greedy(model, [ids], max_new_tokens, device, same_prompt=True)[0]
    stopped = completion[-1] == EOS
    if stopped:
        completion.pop()
    text = (tokenizer.decode(completion) if tokenizer else
            bytes(token - 4 for token in completion).decode("utf-8", errors="replace"))
    return {"text": text, "token_ids": completion, "step": meta["step"], "checkpoint_digest": meta["digest"],
            "mode": "chat" if chat else "raw", "stage": meta["recipe"].get("stage", "pretrain"),
            "finish_reason": "eos" if stopped else "length"}


def main() -> None:
    import torch.distributed as dist

    from modelanvil.runners.training.frontier.distributed import init_process_group, resolve_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chat", dest="mode", action="store_const", const="chat")
    mode.add_argument("--raw", dest="mode", action="store_const", const="raw")
    parser.add_argument("--system")
    parser.add_argument("--history-file", type=Path, help="JSON array of previous role/content messages.")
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
            history = json.loads(args.history_file.read_text()) if args.history_file else None
            result = generate(args.checkpoint, args.prompt, args.max_new_tokens, device,
                              mode=args.mode or "auto", history=history, system=args.system)
            if rank == 0:
                print(json.dumps(result, ensure_ascii=False))
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
