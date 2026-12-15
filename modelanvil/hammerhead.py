"""Hammerhead: the model family this workspace builds from scratch.

One shape table feeds three consumers: the memory planner, the CLI and the
training loop. ``nano`` is the size this checkout can really pretrain on one
machine; ``1b`` and ``5b`` are the targets, and their plans state honestly what
hardware they need. The transformer is written here, in plain PyTorch, so a run
is random initialization -> next-token objective -> checkpoint -> sample, with
no pretrained weights anywhere in the path.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from modelanvil.runners.training.scale import planner

GIB = 1024 ** 3
DEFAULT_MEMORY = 48 * GIB
CORPUS_SUFFIXES = {'.md', '.markdown', '.txt', '.py', '.json', '.yaml', '.yml', '.sh', '.html', '.css', '.ts', '.tsx', '.toml'}
CORPUS_SKIP = {'.git', '.venv', 'node_modules', '__pycache__', '.mypy_cache', '.ruff_cache', 'dist', 'build', '.boostgraph'}
# Curation limits: data dumps, lockfiles and minified bundles teach a language model very little.
CURATION_MAX_BYTES = 512 * 1024
CURATION_MAX_LINE = 2000
CURATION_JSON_BYTES = 64 * 1024
CURATION_MIN_TEXT = 0.90


@dataclass(frozen=True)
class Family:
    """A named Hammerhead size: the planner shape, context and what it is for."""
    name: str
    shape: planner.Shape
    context: int
    purpose: str

    @property
    def parameters(self):
        return planner.parameter_counts(self.shape)['total']

    def to_dict(self):
        return {'name': self.name, 'purpose': self.purpose, 'context': self.context,
                'parameters': self.parameters, 'shape': asdict(self.shape)}


# Byte-level vocabulary for the local run: the corpus needs no tokenizer training.
NANO_VOCAB = 256

FAMILIES = {
    'nano': Family('nano', planner.Shape(layers=6, hidden=256, intermediate=1024, heads=8, kv_heads=2,
                                         head_dim=32, vocab=NANO_VOCAB, tied=True, max_positions=256),
                   256, 'The largest Hammerhead this checkout pretrains locally in minutes.'),
    '1b': Family('1b', planner.Shape(layers=20, hidden=2048, intermediate=5376, heads=16, kv_heads=4,
                                     head_dim=128, vocab=32768, tied=False, max_positions=8192),
                 8192, 'A 1B decoder: the first real Hammerhead.'),
    '5b': Family('5b', planner.Shape(layers=40, hidden=3072, intermediate=10240, heads=24, kv_heads=8,
                                     head_dim=128, vocab=32768, tied=False, max_positions=16384),
                 16384, 'A 5B decoder: Hammerhead scaled from the 1B recipe.'),
}


def family(name):
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(f'Unknown Hammerhead size {name!r}. Choose one of: {", ".join(FAMILIES)}.') from None


# --------------------------------------------------------------------------- visual block stacks

# The palette a block builder offers. Each block is one entry in a repeating cell:
# "attention + mlp, repeat 12" is a 12-layer decoder, exactly like Scratch repeating
# a stack. Kinds map to what the planner and the trainer can execute.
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
    'llama-dense': {
        'name': 'Dense decoder (Llama-style)', 'hidden': 4096, 'repeat': 32, 'context': 8192,
        'blocks': [{'type': 'attention', 'kind': 'gqa', 'heads': 32, 'kv_heads': 8, 'head_dim': 128},
                   {'type': 'mlp', 'kind': 'dense', 'intermediate': 14336}]},
    # Shapes from the Qwen4-35B-A3B card and the 2026 architecture write-ups: 30 Gated DeltaNet
    # layers, 10 Qwen Sparse Attention layers, 256 experts (8 routed + 1 shared), 4 gated
    # residual lanes, a 20.48B n-gram table and an MTP head.
    'qwen4-hybrid': {
        'name': 'Qwen4-style hybrid (MoE)', 'hidden': 2048, 'repeat': 10, 'context': 1_048_576, 'vocab': 248_320,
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
    # DeepSeek-V4.1-Flash (arXiv 2609.19969): 20-layer causal encoder + 20-layer decoder sharing
    # global KV, CSA2 sparse attention, MLA latents in an FP4 cache, sliding windows, DeepSeekMoE
    # and Engram conditional memory.
    'deepseek-v4-hybrid': {
        'name': 'DeepSeek-V4.1-style hybrid (MoE)', 'hidden': 7168, 'repeat': 40, 'context': 1_048_576,
        'encoder_layers': 20, 'kv_shared_layers': 20, 'kv_lora_rank': 512, 'qk_rope_dim': 64, 'kv_element_bytes': 0.5,
        'blocks': [
            {'type': 'attention', 'kind': 'sparse', 'heads': 128, 'kv_heads': 128, 'head_dim': 192, 'budget': 512,
             'window': 4096, 'indexer_heads': 32},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 2048, 'experts': 384, 'active_experts': 6, 'shared_intermediate': 2048},
            {'type': 'engram', 'kind': 'memory', 'parameters': 196_000_000_000},
        ]},
    # Reported (not confirmed) Astra design: a looped transformer that reuses one stack for
    # extra passes. The shapes here are a plausible dense decoder, not OpenAI's actual config.
    'astra-looped': {
        'name': 'Looped decoder (Astra-style, reported)', 'hidden': 4096, 'repeat': 32, 'loops': 2,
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


def plan(name, *, backend='mps', memory_bytes=DEFAULT_MEMORY, sequence=2048):
    """Parameters, inference cache and the fastest training plan that fits a device."""
    item = family(name)
    counts = planner.parameter_counts(item.shape)
    cache = planner.kv_cache(item.shape, min(sequence, item.shape.max_positions))
    fitted = planner.fit(item.shape, backend=backend, memory_bytes=memory_bytes, sequence=sequence)
    memory = fitted['memory']
    return {'family': item.to_dict(), 'parameters': counts['total'], 'active_parameters': counts['active'],
            'cache': cache, 'settings': fitted['settings'], 'memory': memory,
            'tokens_per_second': fitted['tokens_per_second'],
            'fits': memory['fit']['status'] != 'too_large',
            'backend': backend, 'device_bytes': memory_bytes}


def pretraining_cost(name, tokens=None):
    """Chinchilla-style estimate: ~20 tokens per parameter and ~6 FLOPs per parameter-token."""
    item = family(name)
    tokens = tokens or 20 * item.parameters
    return {'tokens': int(tokens), 'flops': 6 * item.parameters * tokens,
            'gpu_days_at_400_tflops': 6 * item.parameters * tokens / (400e12 * 86400)}


# --------------------------------------------------------------------------- corpus

def corpus_files(root):
    """Every text file that teaches the model this project, skipping generated trees."""
    root = Path(root)
    files = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in CORPUS_SUFFIXES:
            continue
        if any(part in CORPUS_SKIP or part.startswith('.') for part in path.relative_to(root).parts[:-1]):
            continue
        files.append(path)
    return files


def corpus_bytes(root):
    """The corpus as one UTF-8 byte stream, with file boundaries marked by a blank line."""
    chunks = []
    for path in corpus_files(root):
        chunks.append(path.read_bytes())
        chunks.append(b'\n\n')
    return b''.join(chunks)


UI_ROOTS = {'web', 'design', 'docs'}
# Queries that pull the UI half of UIBank into the corpus; each export is plain text.
UI_QUERIES = ('design system', 'dashboard', 'pricing page', 'settings page', 'onboarding',
              'form fields and buttons', 'modal and dialog', 'navigation and sidebar',
              'data table', 'empty states')


def curated_files(root, *, roots=None):
    """(kept files, drop reasons): UTF-8 text that is small, readable and not a duplicate."""
    root = Path(root)
    kept, dropped, seen = [], collections.Counter(), set()
    for path in corpus_files(root):
        if roots and path.relative_to(root).parts[0] not in roots:
            dropped['outside the focus'] += 1
            continue
        size = path.stat().st_size
        if size > CURATION_MAX_BYTES:
            dropped['too large'] += 1
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            dropped['duplicate'] += 1
            continue
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            dropped['not UTF-8'] += 1
            continue
        if not text.strip():
            dropped['empty'] += 1
            continue
        printable = sum(1 for char in text if char.isprintable() or char in '\n\r\t')
        if printable / len(text) < CURATION_MIN_TEXT:
            dropped['binary-ish'] += 1
            continue
        if path.suffix.lower() == '.json' and size > CURATION_JSON_BYTES:
            dropped['JSON data dump'] += 1
            continue
        if max((len(line) for line in text.splitlines()), default=0) > CURATION_MAX_LINE:
            dropped['minified'] += 1
            continue
        seen.add(digest)
        kept.append(path)
    return kept, dict(dropped)


def curated_corpus(root, *, roots=None):
    """(bytes, manifest) after dropping what teaches a language model very little."""
    files, dropped = curated_files(root, roots=roots)
    data = b''.join(path.read_bytes() + b'\n\n' for path in files)
    return data, {'files': len(files), 'bytes': len(data), 'dropped': dropped}


def uibank_text(queries=UI_QUERIES, *, timeout=120):
    """Export UIBank's UI references as text when the uibank CLI is on this machine."""
    if shutil.which('uibank') is None:
        return ''
    chunks = []
    for query in queries:
        try:
            done = subprocess.run(['uibank', 'export', '--query', query, '--goal', 'design-system'],
                                  capture_output=True, text=True, timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0 and done.stdout.strip():
            chunks.append(done.stdout)
    return '\n\n'.join(chunks)


def training_corpus(root, *, focus='general', use_uibank=False, uibank_queries=UI_QUERIES):
    """(bytes, manifest) for a curated run, optionally focused on UI and UIBank references."""
    roots = UI_ROOTS if focus == 'ui' and any((Path(root) / name).is_dir() for name in UI_ROOTS) else None
    data, manifest = curated_corpus(root, roots=roots)
    manifest['focus'] = focus
    if focus == 'ui' and use_uibank:
        extra = uibank_text(uibank_queries)
        manifest['uibank_bytes'] = len(extra)
        data += b'\n\n' + extra.encode('utf-8')
    return data, manifest


def train_tokenizer(text, *, vocab_size=8192, out=None):
    """A byte-level BPE tokenizer trained on the corpus itself (lossless round trip)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator(text.splitlines(keepends=True), trainer=trainer)
    if out:
        tokenizer.save(str(out))
    return tokenizer


# --------------------------------------------------------------------------- Hugging Face bridge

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


def hf_config(name, *, vocab=None, context=None, shape=None):
    """A Hugging Face LlamaConfig with the same shapes as the named Hammerhead family (or a given shape)."""
    from transformers import LlamaConfig
    item = family(name)
    shape = shape or item.shape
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


def export_hf(name='nano', *, out, context=None, seed=0, tokenizer=None, spec=None):
    """Write a random-init Hugging Face snapshot that ModelAnvil can import as a model version.

    This is the bridge for scratch training: the deployment's existing training
    runtimes already train any imported decoder, so a from-scratch model only needs
    to become an importable snapshot with a tokenizer. Pass ``spec`` (a block stack)
    for a custom dense architecture.
    """
    import torch
    from transformers import LlamaForCausalLM
    tokenizer = tokenizer or byte_tokenizer()
    vocab = tokenizer.vocab_size
    shape = None
    if spec is not None:
        shape = shape_from_blocks(spec, vocab=vocab)
        require_dense_bridge(shape)
    config = hf_config(name, vocab=vocab, context=context or (shape.max_positions if shape else None), shape=shape)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    return {'family': name, 'path': str(out), 'vocab_size': vocab,
            'parameters': sum(parameter.numel() for parameter in model.parameters()),
            'context': config.max_position_embeddings,
            'files': sorted(path.name for path in out.iterdir())}


# --------------------------------------------------------------------------- model

def build_model(name, *, context=None, device='cpu', seed=0, vocab=None):
    """A randomly initialized Hammerhead decoder in plain PyTorch."""
    import torch
    from torch import nn

    item = family(name)
    shape = item.shape
    context = context or item.context
    vocab = vocab or shape.vocab

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_norm = nn.RMSNorm(shape.hidden)
            self.q = nn.Linear(shape.hidden, shape.heads * shape.head_dim, bias=False)
            self.k = nn.Linear(shape.hidden, shape.kv_heads * shape.head_dim, bias=False)
            self.v = nn.Linear(shape.hidden, shape.kv_heads * shape.head_dim, bias=False)
            self.o = nn.Linear(shape.heads * shape.head_dim, shape.hidden, bias=False)
            self.mlp_norm = nn.RMSNorm(shape.hidden)
            self.gate = nn.Linear(shape.hidden, shape.intermediate, bias=False)
            self.up = nn.Linear(shape.hidden, shape.intermediate, bias=False)
            self.down = nn.Linear(shape.intermediate, shape.hidden, bias=False)

        def forward(self, x, cos, sin):
            import torch.nn.functional as F
            batch, tokens, _ = x.shape
            h = self.attn_norm(x)
            q = self.q(h).view(batch, tokens, shape.heads, shape.head_dim).transpose(1, 2)
            k = self.k(h).view(batch, tokens, shape.kv_heads, shape.head_dim).transpose(1, 2)
            v = self.v(h).view(batch, tokens, shape.kv_heads, shape.head_dim).transpose(1, 2)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
            repeat = shape.heads // shape.kv_heads
            k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(batch, tokens, shape.heads * shape.head_dim)
            x = x + self.o(a)
            h = self.mlp_norm(x)
            return x + self.down(F.silu(self.gate(h)) * self.up(h))

    def _rope(tensor, cos, sin):
        even, odd = tensor[..., 0::2], tensor[..., 1::2]
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
        return tensor * cos + rotated * sin

    class Hammerhead(nn.Module):
        def __init__(self):
            super().__init__()
            self.context = context
            self.embed = nn.Embedding(vocab, shape.hidden)
            self.blocks = nn.ModuleList(Block() for _ in range(shape.layers))
            self.norm = nn.RMSNorm(shape.hidden)
            self.head = nn.Linear(shape.hidden, vocab, bias=False)
            if shape.tied:
                self.head.weight = self.embed.weight
            inv = 1.0 / (shape.head_dim // 2) ** 0.5
            freq = torch.exp(torch.arange(0, shape.head_dim, 2, dtype=torch.float32) * -inv)
            positions = torch.arange(context, dtype=torch.float32)[:, None]
            angles = positions * freq[None, :]
            self.cos = angles.cos().repeat_interleave(2, dim=-1)[None, None]
            self.sin = angles.sin().repeat_interleave(2, dim=-1)[None, None]

        def forward(self, ids):
            cos, sin = self.cos[:, :, :ids.shape[1]].to(ids.device), self.sin[:, :, :ids.shape[1]].to(ids.device)
            x = self.embed(ids)
            for block in self.blocks:
                x = block(x, cos, sin)
            return self.head(self.norm(x))

    torch.manual_seed(seed)
    return Hammerhead().to(device)


# --------------------------------------------------------------------------- training

def backend_for(device):
    prefix = (device or 'cpu').split(':')[0]
    if prefix not in planner.BACKENDS:
        raise ValueError(f'Device must be one of: {", ".join(planner.BACKENDS)}.')
    return prefix


def device_memory_bytes(device):
    """Memory the planner may use on this device, observed rather than assumed."""
    import torch
    backend = backend_for(device)
    if backend in ('cuda', 'rocm', 'xpu'):
        index = int(device.split(':')[1]) if ':' in device else 0
        return int(torch.cuda.get_device_properties(index).total_memory)
    if backend == 'mps':
        recommended = getattr(torch.mps, 'recommended_max_memory', None)
        if recommended is not None:
            return int(recommended())
        return int(torch.mps.driver_allocated_memory())
    from modelanvil.runners.training.hardware import total_memory_bytes
    memory = total_memory_bytes()
    if not memory:
        raise ValueError('Host memory is unknown; pass memory_bytes explicitly.')
    return int(memory)


def admit_training_size(name, *, device, memory_bytes=None, sequence=2048, micro_batch=1):
    """Plan a full-parameter run on this device; refuse before any weights are built."""
    backend = backend_for(device)
    memory_bytes = memory_bytes or device_memory_bytes(device)
    settings = planner.Settings(method='full', precision='fp32' if backend == 'cpu' else 'bf16',
                                sequence=min(sequence, family(name).shape.max_positions), micro_batch=micro_batch,
                                gradient_checkpointing=True, optimizer='adamw', strategy='single', devices=1)
    result = planner.check(family(name).shape, settings, backend=backend, memory_bytes=memory_bytes)
    return {'fits': result['fit']['status'] != 'too_large', 'status': result['fit']['status'],
            'device': device, 'memory_bytes': memory_bytes, 'total_bytes': result['total_bytes'],
            'advice': result.get('advice', []), 'settings': asdict(settings)}


def train(name='nano', *, steps=600, context=None, batch=16, device=None, out=None, seed=0,
          corpus_root=None, learning_rate=3e-3, log_every=50, sample_after=True,
          tokenizer='byte', vocab_size=8192, focus='general', use_uibank=False, memory_bytes=None,
          resume=None, checkpoint_every=0):
    """Pretrain Hammerhead from random initialization, then write a checkpoint and a sample.

    ``tokenizer='bpe'`` trains a byte-level BPE on the corpus itself; ``focus='ui'``
    keeps the UI files and can add UIBank's exported references. No alignment stage
    follows: the result is a base model without refusal training. Any size runs on a
    device whose memory plan fits; the cost line says what a real pretrain takes.
    """
    import torch
    import torch.nn.functional as F

    item = family(name)
    device = device or ('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    admitted = admit_training_size(name, device=device, memory_bytes=memory_bytes, sequence=context or 2048,
                                   micro_batch=batch)
    if not admitted['fits']:
        cost = pretraining_cost(name)
        advice = ', then '.join(change['change'] for change in admitted['advice']) or 'choose a smaller size'
        raise ValueError(
            f'Hammerhead-{name} does not fit on {device} ({admitted["total_bytes"] / GIB:.1f} GiB needed). '
            f'To fit: {advice}. A full pretrain also needs about {cost["tokens"] / 1e9:.0f}B tokens '
            f'(~{cost["gpu_days_at_400_tflops"]:.0f} GPU-days at 400 TFLOP/s).')

    root = Path(corpus_root or Path(__file__).resolve().parents[1])
    raw, manifest = training_corpus(root, focus=focus, use_uibank=use_uibank)
    if len(raw) < 4096:
        raise ValueError('The corpus is too small to train on.')
    split = int(len(raw) * 0.95)
    tokenizer_object = None
    if tokenizer == 'bpe':
        fitted = train_tokenizer(raw[:split].decode('utf-8', errors='ignore'), vocab_size=vocab_size)
        tokenizer_object = fitted
        vocab = fitted.get_vocab_size()
        train_ids = fitted.encode(raw[:split].decode('utf-8', errors='ignore')).ids
        validation_ids = fitted.encode(raw[split:].decode('utf-8', errors='ignore')).ids
        train_data, validation = torch.tensor(train_ids), torch.tensor(validation_ids)
        tokenizer_info = {'kind': 'bpe', 'vocab_size': vocab,
                          'bytes_per_token': round(len(raw) / max(1, len(train_ids) + len(validation_ids)), 3)}
    else:
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
        train_data, validation = data[:split], data[split:]
        vocab = item.shape.vocab
        tokenizer_info = {'kind': 'byte', 'vocab_size': vocab, 'bytes_per_token': 1.0}
    if train_data.numel() < 4096 or validation.numel() < 2:
        raise ValueError('The corpus is too small to train on.')
    context = context or item.context
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    model = build_model(name, context=context, device=device, seed=seed, vocab=vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(1, steps // 20)
    generator = torch.Generator().manual_seed(seed)
    start = 0
    if resume:
        saved = torch.load(Path(resume), map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model'])
        if saved.get('optimizer'):
            optimizer.load_state_dict(saved['optimizer'])
        if saved.get('generator') is not None:
            generator.set_state(saved['generator'])
        start = int(saved.get('step', -1)) + 1
        if start >= steps:
            raise ValueError(f'The checkpoint is already at step {start - 1}; ask for more than {start} steps.')
    started = time.time()
    history = []
    model.train()

    def save_checkpoint(step_index, final_result=None):
        if not out:
            return
        directory = Path(out)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step_index,
                    'generator': generator.get_state(), 'family': asdict(item.shape), 'context': context,
                    'vocab': vocab, 'name': item.name, 'result': final_result,
                    'tokenizer': tokenizer_object.to_str() if tokenizer_object else None}, directory / 'hammerhead.pt')

    for step in range(start, steps):
        lr = learning_rate * (step + 1) / warmup if step < warmup else learning_rate * 0.5 * (
            1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        starts = torch.randint(0, train_data.numel() - context - 1, (batch,), generator=generator)
        window = torch.stack([train_data[s:s + context + 1] for s in starts]).to(device)
        logits = model(window[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), window[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if checkpoint_every and (step + 1) % checkpoint_every == 0:
            save_checkpoint(step)  # overwrite the latest so a crash resumes from here
        if step % log_every == 0 or step == steps - 1:
            history.append({'step': step, 'loss': loss.item(), 'lr': lr})
            print(f'step {step:5d}  loss {loss.item():.4f}  lr {lr:.2e}', flush=True)
    elapsed = time.time() - started
    model.eval()
    with torch.no_grad():
        losses = []
        if validation.numel() > context + 1:
            for index in range(min(8, (validation.numel() - 1) // context)):
                window = validation[index * context:(index + 1) * context + 1][None, :].to(device)
                logits = model(window[:, :-1])
                losses.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)), window[:, 1:].reshape(-1)).item())
        else:
            window = validation[:context + 1][None, :].to(device)
            losses.append(F.cross_entropy(model(window[:, :-1])[0, -1], window[0, -1]).item())
        held_out = sum(losses) / len(losses)
    parameters = sum(p.numel() for p in model.parameters())
    result = {'family': item.to_dict(), 'parameters': parameters, 'steps': steps, 'started_from': start, 'context': context,
              'batch': batch, 'device': device, 'seconds': round(elapsed, 2),
              'tokens': (steps - start) * batch * context,
              'tokens_per_second': round((steps - start) * batch * context / max(elapsed, 1e-9)),
              'final_loss': history[-1]['loss'] if history else None, 'validation_loss': held_out,
              'history': history, 'corpus': manifest, 'tokenizer': tokenizer_info,
              'alignment': 'none: base pretraining, no RLHF/DPO/refusal stage',
              'checkpoint': None, 'sample': None}
    if out:
        out = Path(out)
        save_checkpoint(steps - 1, result)
        result['checkpoint'] = str(out / 'hammerhead.pt')
        (out / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    if sample_after:
        result['sample'] = generate(model, 'ModelAnvil', tokens=160, context=context, device=device,
                                    tokenizer=tokenizer_object)
    return result


def load_checkpoint(path, device='cpu'):
    import torch
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    model = build_model(payload['name'], context=payload['context'], device=device,
                        vocab=payload.get('vocab'))
    if payload.get('tokenizer'):
        from tokenizers import Tokenizer
        payload['tokenizer_object'] = Tokenizer.from_str(payload['tokenizer'])
    model.load_state_dict(payload['model'])
    model.eval()
    return model, payload


def generate(model, prompt, *, tokens=160, context=256, device='cpu', temperature=0.8, seed=0, tokenizer=None):
    """Sample from a trained Hammerhead: bytes without a tokenizer, BPE ids with one."""
    import torch
    prompt_ids = tokenizer.encode(prompt).ids if tokenizer is not None else list(prompt.encode('utf-8'))
    out = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, :]
    generator = torch.Generator(device='cpu').manual_seed(seed)
    with torch.no_grad():
        for _ in range(tokens):
            logits = model(out[:, -context:])[0, -1].float()
            probs = torch.softmax(logits / temperature, dim=-1).cpu()
            next_id = torch.multinomial(probs, 1, generator=generator).item()
            out = torch.cat([out, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
    generated = [int(value) for value in out[0, len(prompt_ids):]]
    if tokenizer is not None:
        return tokenizer.decode(generated)
    return bytes(value % 256 for value in generated).decode('utf-8', errors='replace')
