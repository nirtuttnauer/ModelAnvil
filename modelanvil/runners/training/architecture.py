"""Architecture block stacks: the general system capability behind the visual builder.

A decoder is a repeating cell of blocks (attention, feed-forward, n-gram tables,
residual lanes, loops, memory heads). This module turns such a stack into a
:mod:`~modelanvil.runners.training.scale.planner` shape, validates it, and can
export the dense subset as a Hugging Face snapshot. It knows nothing about any
particular model family or training loop.
"""
from __future__ import annotations

import collections
import json
from dataclasses import asdict
from pathlib import Path

from modelanvil.runners.training.scale import planner

BLOCK_CATALOG = {
    'attention': {'label': 'Attention', 'kinds': {
        'gqa': {'label': 'Dense attention (GQA)', 'fields': ('heads', 'kv_heads', 'head_dim')},
        'sparse': {'label': 'Sparse attention (QSA / CSA2)', 'fields': ('heads', 'kv_heads', 'head_dim', 'budget', 'indexer_heads', 'window')},
        'linear': {'label': 'Linear attention (Gated DeltaNet)', 'fields': ('heads', 'kv_heads', 'head_dim')},
    }},
    'mlp': {'label': 'Feed-forward', 'kinds': {
        'dense': {'label': 'Dense SwiGLU', 'fields': ('intermediate',)},
        'moe': {'label': 'Mixture of experts', 'fields': ('intermediate', 'experts', 'active_experts', 'shared_intermediate')},
    }},
    'ngram': {'label': 'N-gram embedding', 'kinds': {'ple': {'label': 'Per-layer n-gram table', 'fields': ('rows', 'dim', 'lookups')}}},
    'residual': {'label': 'Gated residual', 'kinds': {'gated': {'label': 'Multi-lane residual', 'fields': ('branches', 'rank')}}},
    'loop': {'label': 'Loop', 'kinds': {'repeat': {'label': 'Run this stack again (shared weights)', 'fields': ('times',)}}},
    'engram': {'label': 'Engram memory', 'kinds': {'memory': {'label': 'Sparse conditional memory', 'fields': ('parameters',)}}},
    'mtp': {'label': 'Multi-token prediction', 'kinds': {'head': {'label': 'MTP head', 'fields': ('parameters',)}}},
}


BLOCK_PRESETS = {
    'hammerhead-nano': {
        'name': 'Hammerhead nano', 'hidden': 256, 'repeat': 6, 'context': 256, 'tied': True, 'vocab': 256,
        'blocks': [{'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32},
                   {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]},
    'hammerhead-1b': {
        'name': 'Hammerhead 1B', 'hidden': 2048, 'repeat': 20, 'context': 8192,
        'blocks': [{'type': 'attention', 'kind': 'gqa', 'heads': 16, 'kv_heads': 4, 'head_dim': 128},
                   {'type': 'mlp', 'kind': 'dense', 'intermediate': 5376}]},
    'hammerhead-5b': {
        'name': 'Hammerhead 5B', 'hidden': 3072, 'repeat': 40, 'context': 16384,
        'blocks': [{'type': 'attention', 'kind': 'gqa', 'heads': 24, 'kv_heads': 8, 'head_dim': 128},
                   {'type': 'mlp', 'kind': 'dense', 'intermediate': 10240}]},
    'dense-decoder': {
        'name': 'Dense decoder', 'hidden': 4096, 'repeat': 32, 'context': 8192,
        'blocks': [{'type': 'attention', 'kind': 'gqa', 'heads': 32, 'kv_heads': 8, 'head_dim': 128},
                   {'type': 'mlp', 'kind': 'dense', 'intermediate': 14336}]},
    # A hybrid stack: linear-attention layers with sparse-attention layers every fourth
    # position, mixture-of-experts feed-forward, gated residual lanes, an n-gram table and
    # an MTP head. The numbers are a planning reference, not a reproduction of any product.
    'linear-sparse-moe': {
        'name': 'Hybrid linear + sparse attention (MoE)', 'hidden': 2048, 'repeat': 10, 'context': 1_048_576, 'vocab': 248_320,
        'blocks': [
            {'type': 'attention', 'kind': 'linear', 'heads': 32, 'kv_heads': 16, 'head_dim': 128},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 512, 'experts': 256, 'active_experts': 8, 'shared_intermediate': 512},
            {'type': 'attention', 'kind': 'linear', 'heads': 32, 'kv_heads': 16, 'head_dim': 128},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 512, 'experts': 256, 'active_experts': 8, 'shared_intermediate': 512},
            {'type': 'attention', 'kind': 'linear', 'heads': 32, 'kv_heads': 16, 'head_dim': 128},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 512, 'experts': 256, 'active_experts': 8, 'shared_intermediate': 512},
            {'type': 'attention', 'kind': 'sparse', 'heads': 16, 'kv_heads': 2, 'head_dim': 256, 'budget': 2048, 'indexer_heads': 4},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 512, 'experts': 256, 'active_experts': 8, 'shared_intermediate': 512},
            {'type': 'residual', 'kind': 'gated', 'branches': 4, 'rank': 256},
            {'type': 'ngram', 'kind': 'ple', 'rows': 160_003_584, 'dim': 128, 'lookups': 16},
            {'type': 'mtp', 'kind': 'head', 'parameters': 860_000_000},
        ]},
    # An MLA + Engram planning reference: a causal encoder/decoder sharing global KV, sparse
    # attention over MLA latents in a low-precision cache, sliding windows, mixture-of-experts
    # feed-forward and conditional memory. Illustrative numbers, not any product's config.
    'mla-engram-hybrid': {
        'name': 'MLA + Engram hybrid (MoE)', 'hidden': 7168, 'repeat': 40, 'context': 1_048_576,
        'encoder_layers': 20, 'kv_shared_layers': 20, 'kv_lora_rank': 512, 'qk_rope_dim': 64, 'kv_element_bytes': 0.5,
        'blocks': [
            {'type': 'attention', 'kind': 'sparse', 'heads': 128, 'kv_heads': 128, 'head_dim': 192, 'budget': 512,
             'window': 4096, 'indexer_heads': 32},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 2048, 'experts': 384, 'active_experts': 6, 'shared_intermediate': 2048},
            {'type': 'engram', 'kind': 'memory', 'parameters': 196_000_000_000},
        ]},
    # A looped transformer that reuses one stack for extra passes. The shapes here are a
    # plausible dense decoder, not any published config.
    'looped-dense': {
        'name': 'Looped decoder', 'hidden': 4096, 'repeat': 32, 'loops': 2,
        'context': 131_072,
        'blocks': [{'type': 'attention', 'kind': 'gqa', 'heads': 32, 'kv_heads': 8, 'head_dim': 128},
                   {'type': 'mlp', 'kind': 'dense', 'intermediate': 14336}]},
}


def _block_number(block, name, *, default=None, low=0):
    value = block.get(name, default)
    if type(value) is not int or value < low:
        raise ValueError(f'Block {block.get("type")!r}: {name} must be an integer >= {low}.')
    return value


def shape_from_blocks(spec, *, vocab=32000):
    """Turn a visual block stack into the planner shape it describes.

    ``spec`` is JSON-shaped: ``{'hidden': 256, 'repeat': 6, 'context': 256,
    'blocks': [{'type': 'attention', 'kind': 'gqa', ...}, ...]}``. The block list
    is one repeating cell and ``repeat`` says how many times it runs. Each
    attention block is one transformer layer, so the layer count is
    ``repeat * <attention blocks in the cell>``; feed-forward, n-gram and
    residual blocks attach to those layers.
    """
    if not isinstance(spec, dict):
        raise ValueError('Architecture must be a JSON object.')
    hidden = spec.get('hidden')
    repeat = spec.get('repeat')
    if type(hidden) is not int or hidden <= 0:
        raise ValueError('Set a positive hidden width.')
    if type(repeat) is not int or repeat <= 0:
        raise ValueError('Repeat the block stack at least once.')
    blocks = spec.get('blocks')
    if not isinstance(blocks, list) or not blocks:
        raise ValueError('Add at least one block to the stack.')
    groups = {kind: [] for kind in BLOCK_CATALOG}
    for block in blocks:
        if not isinstance(block, dict) or block.get('type') not in BLOCK_CATALOG:
            raise ValueError(f'Unknown block type {block.get("type") if isinstance(block, dict) else block!r}.')
        kind = block.get('kind')
        catalog = BLOCK_CATALOG[block['type']]['kinds']
        if kind not in catalog:
            raise ValueError(f'Block {block["type"]!r} needs one of these kinds: {", ".join(catalog)}.')
        groups[block['type']].append(block)
    attention, mlp, ngram, residual = groups['attention'], groups['mlp'], groups['ngram'], groups['residual']
    if not attention:
        raise ValueError('Add at least one attention block.')
    if not mlp:
        raise ValueError('Add at least one feed-forward block.')
    dense_attention = [block for block in attention if block['kind'] != 'linear']
    reference = dense_attention or attention
    heads = _block_number(reference[0], 'heads', low=1)
    kv_heads = _block_number(reference[0], 'kv_heads', low=1)
    head_dim = _block_number(reference[0], 'head_dim', low=1)
    if hidden % heads or heads % kv_heads:
        raise ValueError('Hidden width must divide by heads, and heads by KV heads.')
    for block in reference:
        if (_block_number(block, 'heads', low=1), _block_number(block, 'kv_heads', low=1),
                _block_number(block, 'head_dim', low=1)) != (heads, kv_heads, head_dim):
            raise ValueError('Every dense or sparse attention block in the stack must share heads, KV heads and head width.')
    # Linear-attention blocks (Gated DeltaNet) have their own head geometry.
    linear_reference = next((block for block in attention if block['kind'] == 'linear'), None)
    if linear_reference is not None:
        linear_geometry = (_block_number(linear_reference, 'heads', low=1),
                           _block_number(linear_reference, 'kv_heads', low=1),
                           _block_number(linear_reference, 'head_dim', low=1))
        for block in attention:
            if block['kind'] == 'linear' and (_block_number(block, 'heads', low=1), _block_number(block, 'kv_heads', low=1),
                                             _block_number(block, 'head_dim', low=1)) != linear_geometry:
                raise ValueError('Every linear-attention block must share heads, KV heads and head width.')
    if {block['kind'] for block in mlp} == {'dense', 'moe'}:
        raise ValueError('Use one feed-forward kind per stack: dense or mixture of experts.')
    dense_mlp, moe = next((b for b in mlp if b['kind'] == 'dense'), None), next((b for b in mlp if b['kind'] == 'moe'), None)
    intermediate = _block_number(dense_mlp or moe, 'intermediate', low=1)
    experts = _block_number(moe, 'experts', default=1, low=1) if moe else 1
    active = _block_number(moe, 'active_experts', default=1, low=1) if moe else 1
    shared = _block_number(moe, 'shared_intermediate', default=0) if moe else 0
    if active > experts:
        raise ValueError('Active experts cannot exceed the expert count.')
    sparse = [b for b in attention if b['kind'] == 'sparse']
    linear = [b for b in attention if b['kind'] == 'linear']
    layers = repeat * len(attention)  # one attention block is one transformer layer
    loops = spec.get('loops', 1)
    if type(loops) is not int or loops < 1:
        raise ValueError('Loops must be a positive integer.')
    for block in groups['loop']:
        loops *= _block_number(block, 'times', low=1)
    engram = sum(_block_number(b, 'parameters', default=0) for b in groups['engram'])
    mtp = sum(_block_number(b, 'parameters', default=0) for b in groups['mtp'])
    element = spec.get('kv_element_bytes', 2.0)
    if not isinstance(element, (int, float)) or element <= 0:
        raise ValueError('KV element bytes must be a positive number.')
    table = ngram[0] if ngram else None
    lanes = residual[0] if residual else None
    shape = planner.Shape(
        layers=layers, hidden=hidden, intermediate=intermediate, heads=heads, kv_heads=kv_heads,
        head_dim=head_dim, vocab=spec.get('vocab', vocab), tied=bool(spec.get('tied', False)),
        experts=experts, active_experts=active, expert_intermediate=intermediate if moe else 0,
        shared_intermediate=shared, max_positions=spec.get('context') or 4096,
        loops=loops,
        linear_layers=repeat * len(linear), sparse_layers=repeat * len(sparse),
        sparse_budget=_block_number(sparse[0], 'budget', default=0) if sparse else 0,
        sliding_window=_block_number(sparse[0], 'window', default=0) if sparse else 0,
        linear_heads=_block_number(linear[0], 'heads', low=1) if linear else 0,
        linear_key_heads=_block_number(linear[0], 'kv_heads', low=1) if linear else 0,
        linear_head_dim=_block_number(linear[0], 'head_dim', low=1) if linear else 0,
        indexer_heads=_block_number(sparse[0], 'indexer_heads', default=0) if sparse else 0,
        indexer_head_dim=head_dim if sparse else 0, indexer_block=4 if sparse else 0,
        residual_branches=_block_number(lanes, 'branches', default=1) if lanes else 1,
        residual_rank=_block_number(lanes, 'rank', default=0) if lanes else 0,
        ngram_rows=_block_number(table, 'rows', default=0) if table else 0,
        ngram_dim=_block_number(table, 'dim', default=0) if table else 0,
        ngram_lookups=_block_number(table, 'lookups', default=0) if table else 0,
        engram_parameters=engram, mtp_parameters=mtp,
        encoder_layers=_block_number(spec, 'encoder_layers', default=0),
        kv_shared_layers=_block_number(spec, 'kv_shared_layers', default=0),
        kv_lora_rank=_block_number(spec, 'kv_lora_rank', default=0),
        qk_rope_dim=_block_number(spec, 'qk_rope_dim', default=0),
        kv_element_bytes=float(element))
    return shape


def describe_blocks(spec, *, vocab=32000):
    """The shape a block stack describes plus its parameter and cache totals."""
    shape = shape_from_blocks(spec, vocab=vocab)
    counts = planner.parameter_counts(shape)
    return {'shape': asdict(shape), 'parameters': counts['total'], 'active_parameters': counts['active'],
            'layers': shape.layers, 'loops': shape.loops, 'applications': shape.layers * shape.loops,
            'blocks': len(spec['blocks']), 'repeat': spec['repeat'],
            'cache': planner.kv_cache(shape, min(shape.max_positions, 2048))}


def byte_tokenizer():
    """The project's byte vocabulary as a fast Hugging Face tokenizer: 4 specials + 256 bytes."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=len(specials) + 256, special_tokens=specials,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tokenizer.train_from_iterator(["Hammerhead"], trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<bos>",
                                   eos_token="<eos>", unk_token="<unk>")


def hf_config(shape, *, vocab=None, context=None):
    """A Hugging Face LlamaConfig with the given planner shape."""
    from transformers import LlamaConfig
    return LlamaConfig(vocab_size=vocab or shape.vocab, hidden_size=shape.hidden,
                       intermediate_size=shape.intermediate, num_hidden_layers=shape.layers,
                       num_attention_heads=shape.heads, num_key_value_heads=shape.kv_heads,
                       head_dim=shape.head_dim, max_position_embeddings=context or shape.max_positions,
                       tie_word_embeddings=shape.tied, rms_norm_eps=1e-6, rope_theta=10000.0,
                       bos_token_id=1, eos_token_id=2, pad_token_id=0)


def require_dense_bridge(shape):
    """Refuse shapes the Hugging Face Llama bridge cannot represent, instead of silently flattening them."""
    if (shape.loops > 1 or shape.linear_layers or shape.sparse_layers or shape.ngram_rows
            or shape.engram_parameters or shape.mtp_parameters or shape.experts > 1 or shape.residual_branches > 1):
        raise ValueError('The Hugging Face export bridge writes dense decoder stacks only; this stack has '
                         'hybrid, looped, mixture-of-experts or sparse-table blocks. Plan it with describe_blocks, '
                         'or export a dense preset.')


def export_hf(*, out, shape, context=None, seed=0, tokenizer=None):
    """Write a random-init Hugging Face snapshot for a planner shape.

    This is the bridge for scratch training: the deployment's existing training
    runtimes already train any imported decoder, so a from-scratch model only needs
    to become an importable snapshot with a tokenizer.
    """
    import torch
    from transformers import LlamaForCausalLM
    tokenizer = tokenizer or byte_tokenizer()
    vocab = tokenizer.vocab_size
    config = hf_config(shape, vocab=vocab, context=context or shape.max_positions)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    return {'path': str(out), 'vocab_size': vocab,
            'parameters': sum(parameter.numel() for parameter in model.parameters()),
            'context': config.max_position_embeddings,
            'files': sorted(path.name for path in out.iterdir())}
