"""Shared completion and chat decoding for FSDP2 inference and held-out evaluation."""
import torch
import torch.distributed as dist

from modelanvil.runners.training.frontier.post_data import EOS


@torch.no_grad()
def greedy(model, prompts, limit, device, *, same_prompt=False):
    """Return generated IDs including EOS. Every worker takes the same number of forwards."""
    context = model.config["context"]
    if not prompts or any(not p or len(p) > context for p in prompts):
        raise ValueError("Prompts must be nonempty and fit the model context.")
    rows = [list(ids) for ids in prompts]
    results = [[] for _ in rows]
    done = [False] * len(rows)
    for _ in range(limit):
        width = max(map(len, rows))
        inputs = torch.tensor([ids + [0] * (width - len(ids)) for ids in rows], dtype=torch.long, device=device)
        ends = torch.tensor([len(ids) - 1 for ids in rows], device=device)
        logits, _ = model(inputs, last_positions=ends)
        scores = logits[:, -1].float()
        scores[:, [0, 1, 3]] = -torch.inf  # pad, BOS, unknown
        selected = scores.argmax(dim=1)
        if same_prompt:
            dist.broadcast(selected, src=0)
        for i, token in enumerate(selected.tolist()):
            if not done[i]:
                results[i].append(token)
                done[i] = token == EOS or len(rows[i]) >= context
                if not done[i]:
                    rows[i].append(token)
        active = torch.tensor(int(not all(done)), device=device)
        dist.all_reduce(active, op=dist.ReduceOp.MAX)
        if not active.item():
            break
    return results
