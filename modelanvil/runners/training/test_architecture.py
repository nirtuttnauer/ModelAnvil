"""General block-architecture capability: specs, presets, planner shapes and the HF export bridge."""
from __future__ import annotations

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from django.test import SimpleTestCase

from modelanvil.runners.training import architecture
from modelanvil.runners.training.scale import planner

TORCH = bool(find_spec('torch'))
TRANSFORMERS = bool(find_spec('transformers'))

NANO = planner.Shape(layers=6, hidden=256, intermediate=1024, heads=8, kv_heads=2, head_dim=32,
                     vocab=256, tied=True, max_positions=256)


class BlockStackTests(SimpleTestCase):
    def test_attention_blocks_are_layers_and_mlp_blocks_attach(self):
        spec = {'hidden': 256, 'repeat': 6, 'context': 256, 'tied': True, 'vocab': 256, 'blocks': [
            {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32},
            {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]}
        self.assertEqual(architecture.shape_from_blocks(spec), NANO)

    def test_hybrid_blocks_count_their_layer_types(self):
        spec = {'hidden': 256, 'repeat': 10, 'blocks': [
            {'type': 'attention', 'kind': 'linear', 'heads': 8, 'kv_heads': 4, 'head_dim': 32},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 512, 'experts': 8, 'active_experts': 2},
            {'type': 'attention', 'kind': 'sparse', 'heads': 8, 'kv_heads': 2, 'head_dim': 32, 'budget': 512, 'indexer_heads': 2}]}
        shape = architecture.shape_from_blocks(spec)
        self.assertEqual((shape.layers, shape.linear_layers, shape.sparse_layers), (20, 10, 10))

    def test_loop_block_reuses_weights_but_deepens_compute(self):
        base = {'hidden': 256, 'repeat': 6, 'blocks': [
            {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32},
            {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]}
        plain = architecture.shape_from_blocks(base)
        looped = architecture.shape_from_blocks({**base, 'blocks': base['blocks'] + [{'type': 'loop', 'kind': 'repeat', 'times': 2}]})
        self.assertEqual((looped.layers, looped.loops), (6, 2))
        self.assertEqual(planner.parameter_counts(looped)['total'], planner.parameter_counts(plain)['total'])
        self.assertGreater(planner.kv_cache(looped, 256)['total'], planner.kv_cache(plain, 256)['total'])

    def test_presets_match_their_documented_sizes(self):
        self.assertEqual(architecture.shape_from_blocks(architecture.BLOCK_PRESETS['hammerhead-nano']), NANO)
        qwen = architecture.shape_from_blocks(architecture.BLOCK_PRESETS['linear-sparse-moe'])
        self.assertEqual((qwen.layers, qwen.linear_layers, qwen.sparse_layers), (40, 30, 10))
        self.assertAlmostEqual(planner.parameter_counts(qwen)['total'] / 56.8e9, 1, delta=0.02)
        deepseek = architecture.shape_from_blocks(architecture.BLOCK_PRESETS['mla-engram-hybrid'])
        self.assertEqual(deepseek.engram_parameters, 196_000_000_000)
        self.assertEqual((deepseek.encoder_layers, deepseek.kv_shared_layers, deepseek.kv_element_bytes), (20, 20, 0.5))
        astra = architecture.shape_from_blocks(architecture.BLOCK_PRESETS['looped-dense'])
        self.assertEqual((astra.layers, astra.loops), (32, 2))

    def test_a_stack_needs_attention_and_feed_forward(self):
        with self.assertRaises(ValueError):
            architecture.shape_from_blocks({'hidden': 256, 'repeat': 1, 'blocks': [
                {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]})
        with self.assertRaises(ValueError):
            architecture.shape_from_blocks({'hidden': 256, 'repeat': 1, 'blocks': [
                {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32}]})
        with self.assertRaises(ValueError):
            architecture.shape_from_blocks({'hidden': 250, 'repeat': 1, 'blocks': [
                {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32},
                {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]})

    @unittest.skipUnless(TORCH and TRANSFORMERS, 'torch or transformers is not installed')
    def test_exports_a_dense_block_stack_as_an_importable_snapshot(self):
        spec = {'hidden': 64, 'repeat': 2, 'context': 32, 'blocks': [
            {'type': 'attention', 'kind': 'gqa', 'heads': 4, 'kv_heads': 2, 'head_dim': 16},
            {'type': 'mlp', 'kind': 'dense', 'intermediate': 128}]}
        shape = architecture.shape_from_blocks(spec, vocab=260)
        with tempfile.TemporaryDirectory() as temp:
            result = architecture.export_hf(out=Path(temp) / 'hf', shape=shape)
            self.assertEqual(result['vocab_size'], 260)
            self.assertIn('config.json', result['files'])
            from transformers import AutoConfig, AutoTokenizer
            config = AutoConfig.from_pretrained(result['path'])
            self.assertEqual((config.num_hidden_layers, config.hidden_size, config.num_attention_heads), (2, 64, 4))
            tokenizer = AutoTokenizer.from_pretrained(result['path'])
            text = 'Hammerhead UI 123'
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_the_bridge_refuses_hybrid_stacks(self):
        hybrid = planner.Shape(layers=4, hidden=64, intermediate=128, heads=4, kv_heads=2, head_dim=16,
                               vocab=260, tied=False, linear_layers=2)
        with self.assertRaisesRegex(ValueError, 'dense decoder stacks'):
            architecture.require_dense_bridge(hybrid)
