"""Merge LoRA adapters that were trained on different computers into one adapter (experimental).

Each computer trains an adapter on its own share of the data from the same starting adapter.
This module combines them, weighted by how much data each one saw:

- ``fedavg``: average the A and B matrices separately. Cheap, keeps the rank, but only
  approximates the average of the weight changes (B·A is not linear in A and B).
- ``exact``: the weighted average of the weight changes ΔW = scale·B·A, written exactly as one
  adapter of rank N·r by stacking the A matrices and the weighted B matrices.
- ``svd``: the exact average, cut back to the original rank with a truncated SVD. This keeps
  the rank fixed across rounds while staying closer to the true average than ``fedavg``.

Standalone (torch + safetensors only), so it can run on any computer that has the trainer.
"""
import json
import math
import shutil
import sys
from pathlib import Path

METHODS = ('fedavg', 'exact', 'svd')
ADAPTER_WEIGHTS = 'adapter_model.safetensors'
ADAPTER_CONFIG = 'adapter_config.json'


def _scale(config, rank):
    alpha = config.get('lora_alpha', rank)
    return alpha / math.sqrt(rank) if config.get('use_rslora') else alpha / rank


def _alpha_for(config, rank, scale):
    """The lora_alpha that gives ``scale`` at ``rank`` under the same scaling rule."""
    return scale * math.sqrt(rank) if config.get('use_rslora') else scale * rank


def load_adapter(directory):
    from safetensors.torch import load_file
    directory = Path(directory)
    config = json.loads((directory / ADAPTER_CONFIG).read_text())
    if config.get('use_dora'):
        raise ValueError('DoRA adapters cannot be merged yet.')
    if config.get('rank_pattern') or config.get('alpha_pattern'):
        raise ValueError('Adapters with per-layer ranks cannot be merged yet.')
    return config, load_file(str(directory / ADAPTER_WEIGHTS))


def _pairs(tensors):
    """{module prefix: (A key, B key)} for every LoRA module; anything else is returned separately."""
    pairs, other = {}, []
    for key in tensors:
        if '.lora_A.' in key:
            prefix = key.split('.lora_A.')[0]
            b = key.replace('.lora_A.', '.lora_B.')
            if b not in tensors:
                raise ValueError(f'Adapter is missing {b}.')
            pairs[prefix] = (key, b)
        elif '.lora_B.' not in key:
            other.append(key)
    return pairs, other


def merge(directories, weights, output, *, method='svd'):
    """Write one merged adapter to ``output`` and return a summary of what was merged."""
    import torch
    from safetensors.torch import save_file
    if method not in METHODS:
        raise ValueError(f'Unknown merge method {method!r}; use one of {", ".join(METHODS)}.')
    directories = [Path(d) for d in directories]
    if not directories or len(directories) != len(weights):
        raise ValueError('Give one weight per adapter.')
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError('Weights must be positive.')
    total = float(sum(weights))
    shares = [w / total for w in weights]
    loaded = [load_adapter(d) for d in directories]
    config = loaded[0][0]
    rank = int(config['r'])
    scale = _scale(config, rank)
    reference, other = _pairs(loaded[0][1])
    for extra_config, tensors in loaded[1:]:
        # base_model_name_or_path is a local path and differs between computers, so it is not compared.
        for field in ('r', 'lora_alpha', 'use_rslora', 'target_modules'):
            mine, theirs = config.get(field), extra_config.get(field)
            if isinstance(mine, list) and isinstance(theirs, list):
                mine, theirs = sorted(mine), sorted(theirs)
            if mine != theirs:
                raise ValueError(f'Adapters differ in {field}; train every share from the same settings.')
        if set(_pairs(tensors)[0]) != set(reference):
            raise ValueError('Adapters cover different modules.')
    merged, out_rank = {}, rank
    for _prefix, (a_key, b_key) in reference.items():
        a_list = [tensors[a_key].float() for _, tensors in loaded]
        b_list = [tensors[b_key].float() for _, tensors in loaded]
        dtype = loaded[0][1][a_key].dtype
        if method == 'fedavg':
            a = sum(s * x for s, x in zip(shares, a_list, strict=False))
            b = sum(s * x for s, x in zip(shares, b_list, strict=False))
        elif method == 'exact':
            a = torch.cat(a_list, dim=0)
            b = torch.cat([s * x for s, x in zip(shares, b_list, strict=False)], dim=1)
            out_rank = rank * len(loaded)
        else:
            # Exact average ΔW/scale = Σ s_i B_i A_i, cut to rank r. Computed through the small
            # stacked factors, so the full out×in matrix is never decomposed.
            a_cat = torch.cat(a_list, dim=0)
            b_cat = torch.cat([s * x for s, x in zip(shares, b_list, strict=False)], dim=1)
            qb, rb = torch.linalg.qr(b_cat)
            qa, ra = torch.linalg.qr(a_cat.T)
            u, sigma, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
            keep = min(rank, sigma.numel())
            root = sigma[:keep].sqrt()
            b = (qb @ u[:, :keep]) * root
            a = root[:, None] * (vh[:keep] @ qa.T)
            if keep < rank:  # pad so the merged adapter keeps the configured rank
                b = torch.cat([b, b.new_zeros(b.shape[0], rank - keep)], dim=1)
                a = torch.cat([a, a.new_zeros(rank - keep, a.shape[1])], dim=0)
        merged[a_key], merged[b_key] = a.contiguous().to(dtype), b.contiguous().to(dtype)
    for key in other:  # e.g. trainable embeddings saved with the adapter
        merged[key] = sum(s * tensors[key].float() for s, (_, tensors) in zip(shares, loaded, strict=False)).to(loaded[0][1][key].dtype)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    out_config = dict(config)
    if out_rank != rank:
        out_config['r'] = out_rank
        out_config['lora_alpha'] = _alpha_for(config, out_rank, scale)
    save_file(merged, str(output / ADAPTER_WEIGHTS), metadata={'format': 'pt'})
    (output / ADAPTER_CONFIG).write_text(json.dumps(out_config, indent=2))
    readme = directories[0] / 'README.md'
    if readme.exists():
        shutil.copyfile(readme, output / 'README.md')
    return {'method': method, 'adapters': len(loaded), 'shares': shares, 'rank': out_rank, 'modules': len(reference)}


def delta(directory, prefix):
    """ΔW for one module of an adapter (for checks): scale · B · A."""
    config, tensors = load_adapter(directory)
    rank = int(config['r'])
    return _scale(config, rank) * tensors[f'{prefix}.lora_B.weight'].float() @ tensors[f'{prefix}.lora_A.weight'].float()


def main(argv):
    """python federated.py <method> <output dir> <adapter dir>:<weight> [<adapter dir>:<weight> ...]"""
    method, output, *items = argv[1:]
    directories, weights = [], []
    for item in items:
        path, _, weight = item.rpartition(':')
        directories.append(path or weight)
        weights.append(float(weight) if path else 1.0)
    print(json.dumps(merge(directories, weights, output, method=method)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
