"""The training examples as the model sees them: which ones look alike to it, and how much of each it still gets wrong.

For every example the model's own numbers are read from a layer two thirds of the way up, averaged over the places where
it writes the answer. Examples whose numbers point the same way are alike to the model. ``links`` joins those closest to
each other in the model itself. ``layout`` lays them all out on a flat picture, which can only be roughly right, so
``kept`` says how much of the closeness it kept.

Nothing here holds text. A map names examples by their identifier, and the page reads the text from the dataset.
"""
from __future__ import annotations

MOST, FEWEST = 400, 20  # examples in a map
MAPS = 6                # maps over a run, at most
CLOSE = 4               # two examples are linked when each is among the other's so many closest
AROUND = 8              # examples in one spot, for finding one the model has trouble with
SHUFFLES = 200
ROOM = 0.35             # space around a mark, against what each would have if all were spread evenly


def seconds(count, per_example):
    """About how long a map takes: reading every example, and laying them out."""
    return 1.3 * per_example * count + 0.2 + 5e-6 * count ** 2


def plan(available, per_example, purse):
    """How many examples, and how many maps, fit in ``purse`` seconds. Rather three maps than many examples."""
    most = min(MOST, available)
    for maps in (3, 2, 1):
        count = next((n for n in range(most, FEWEST - 1, -1) if maps * seconds(n, per_example) <= purse), 0)
        if count:
            return count, max(maps, min(MAPS, int(purse / seconds(count, per_example))))
    return 0, 0


def read(model, group):
    """For every example of the group: its error per token, the share of tokens guessed wrong, and the model's numbers."""
    import torch.nn.functional as F
    ids, mask, labels = group
    out = model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True)
    want = labels[:, 1:]
    counted = want != -100
    many = counted.sum(1).clamp_min(1)
    logits = out.logits[:, :-1].float()
    each = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), want.reshape(-1), ignore_index=-100, reduction='none').view(want.shape)
    missed = (logits.argmax(-1) != want) & counted
    layer = out.hidden_states[round(2 * (len(out.hidden_states) - 1) / 3)][:, :-1].float()
    seen = (layer * counted[..., None]).sum(1) / many[:, None]
    return (each.sum(1) / many).tolist(), (missed.sum(1) / many).tolist(), seen.cpu()


def alike(seen):
    """How alike every two examples are, -1 to 1, after taking away what they all have in common."""
    import torch
    apart = seen - seen.mean(0)
    apart = apart / apart.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return (apart @ apart.T).fill_diagonal_(-torch.inf)


def links(like):
    """Pairs that are among each other's closest."""
    closest = like.topk(min(CLOSE, len(like) - 1)).indices.tolist()
    return [[i, j] for i, row in enumerate(closest) for j in sorted(row) if i < j and i in closest[j]]


def layout(like, start=None):
    """Places on a flat picture, alike ones close together (t-SNE, worked out in full). The same input gives the same
    picture. ``start``, the places of the map before, keeps an example near where it was."""
    import torch
    n = len(like)
    away = (2 - 2 * like).clamp_min(0)  # infinite to itself
    off = ~torch.eye(n, dtype=torch.bool)
    goal = torch.tensor(min(15.0, (n - 1) / 3)).log()
    low, high, beta = torch.zeros(n, 1), torch.full((n, 1), torch.inf), torch.ones(n, 1)
    for _ in range(50):  # how far each example looks, so that all of them count about as many neighbours
        p = torch.softmax(-away * beta, 1)
        wide = -(p * p.clamp_min(1e-30).log()).sum(1, keepdim=True) > goal
        low, high = torch.where(wide, beta, low), torch.where(wide, high, beta)
        beta = torch.where(high.isinf(), beta * 2, (low + high) / 2)
    p = (p + p.T) / (2 * n)
    if start is None:
        flat = like.clone().fill_diagonal_(1.0)
        values, vectors = torch.linalg.eigh(flat - flat.mean(0) - flat.mean(1, keepdim=True) + flat.mean())
        place = vectors[:, -2:].flip(1) * values[-2:].flip(0).clamp_min(1e-9).sqrt()
        place = place * torch.where(place.gather(0, place.abs().argmax(0, keepdim=True)) < 0, -1.0, 1.0)  # a sign is free: pick one
        place = place / place.std(0).max().clamp_min(1e-9) * 1e-2
        place = place + 1e-4 * torch.randn(n, 2, generator=torch.Generator().manual_seed(0))  # equal examples must be able to part
        phases = ((200, 12.0, 0.5), (300, 1.0, 0.8))
    else:
        place, phases = start.clone(), ((200, 1.0, 0.8),)
    went, gain, rate = torch.zeros(n, 2), torch.ones(n, 2), max(n / 48, 20.0)
    for turns, pull, keep in phases:
        for _ in range(turns):
            gap = place[:, None] - place[None]
            near = off / (1 + (gap ** 2).sum(-1))
            slope = 4 * ((pull * p - near / near.sum())[..., None] * near[..., None] * gap).sum(1)
            gain = torch.where(slope * went < 0, gain + 0.2, gain * 0.8).clamp_min(0.01)
            went = keep * went - rate * gain * slope
            place = place + went
            place = place - place.mean(0)
    return place


def spaced(place):
    """The same picture with less empty ground between the groups and more room inside them, so that every mark can be
    seen: half way to even spacing along both sides, and then marks that would overlap move apart."""
    n = len(place)
    even = place.argsort(dim=0, stable=True).argsort(dim=0, stable=True).float() / (n - 1)
    low = place.min(0).values
    place = ((place - low) / (place.max(0).values - low).clamp_min(1e-9) + even) / 2
    room = ROOM / n ** 0.5
    for _ in range(60):
        gap = place[:, None] - place[None]
        away = gap.norm(dim=-1).clamp_min(1e-6)
        push = (room - away).clamp_min(0).fill_diagonal_(0)
        place = place + (gap / away[..., None] * push[..., None]).sum(1) / 4
    return place


def kept(like, place, count=10):
    """The share of each example's closest that are still its closest in the picture."""
    import torch
    count = min(count, len(like) - 1)
    near = (-torch.cdist(place, place)).fill_diagonal_(-torch.inf)
    a, b = like.topk(count).indices, near.topk(count).indices
    return float((a[:, :, None] == b[:, None]).any(-1).float().mean())


def hard_spot(like, wrong, joined=()):
    """The spot where the model gets the most wrong, if it is worse than chance would make the worst of all spots.

    Some spot is always the worst. Shuffling who got what wrong shows how bad the worst one is when places mean nothing.
    The spot then grows along the links to examples that are nearly as hard, so that it holds the whole group.
    """
    import torch
    n = len(like)
    if n < 3 * AROUND:
        return None
    spots = torch.cat([torch.arange(n)[:, None], like.topk(AROUND - 1).indices], 1)
    wrong = torch.tensor(wrong)
    means = wrong[spots].mean(1)
    made = torch.Generator().manual_seed(0)
    worst = torch.stack([wrong[torch.randperm(n, generator=made)][spots].mean(1).max() for _ in range(SHUFFLES)])
    if (1 + int((worst >= means.max()).sum())) / (SHUFFLES + 1) > 0.05:
        return None
    members, enough = set(spots[int(means.argmax())].tolist()), float(means.max() + wrong.mean()) / 2
    while more := {b for i, j in joined for a, b in ((i, j), (j, i)) if a in members and b not in members and wrong[b] >= enough}:
        members |= more
    inside = torch.zeros(n, dtype=torch.bool)
    inside[list(members)] = True
    if inside.all():
        return None
    return {'members': sorted(members), 'wrong': float(wrong[inside].mean()), 'rest': float(wrong[~inside].mean())}


def draw(seen, wrong, start=None):
    """-> what a map saves besides the errors, and the places to start the next one from."""
    like = alike(seen)
    place = layout(like, start)
    if not place.isfinite().all():
        raise ValueError('The examples could not be laid out.')
    joined, shown = links(like), spaced(place)
    return {'x': shown[:, 0].tolist(), 'y': shown[:, 1].tolist(), 'links': joined, 'kept': kept(like, shown),
            'hard': hard_spot(like, wrong, joined)}, place
