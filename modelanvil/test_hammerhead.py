"""Hammerhead: the family table, the planner-backed sizes and a real from-scratch training step."""
from __future__ import annotations

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from django.test import SimpleTestCase

from modelanvil import hammerhead

TORCH = bool(find_spec('torch'))
TOKENIZERS = bool(find_spec('tokenizers'))
TRANSFORMERS = bool(find_spec('transformers'))
GIB = 1024 ** 3


class FamilyTests(SimpleTestCase):
    def test_sizes_hit_their_names(self):
        self.assertAlmostEqual(hammerhead.family('1b').parameters / 1e9, 1, delta=0.02)
        self.assertAlmostEqual(hammerhead.family('5b').parameters / 5e9, 1, delta=0.02)
        self.assertLess(hammerhead.family('nano').parameters, 10e6)

    def test_unknown_size_is_refused(self):
        with self.assertRaises(ValueError):
            hammerhead.family('900b')

    def test_plan_reports_the_device_honestly(self):
        local = hammerhead.plan('5b', backend='mps', memory_bytes=48 * GIB, sequence=2048)
        self.assertIn(local['memory']['fit']['status'], {'fits', 'tight'})
        small = hammerhead.plan('5b', backend='cpu', memory_bytes=8 * GIB, sequence=2048)
        self.assertEqual(small['memory']['fit']['status'], 'too_large')
        self.assertFalse(small['fits'])

    def test_sequence_is_clamped_to_the_family_context(self):
        self.assertEqual(hammerhead.plan('1b', sequence=100_000)['cache']['tokens'], 8192)

    def test_pretraining_cost_is_chinchilla(self):
        cost = hammerhead.pretraining_cost('1b')
        self.assertAlmostEqual(cost['tokens'] / (20 * hammerhead.family('1b').parameters), 1)
        self.assertGreater(cost['gpu_days_at_400_tflops'], 1)

    def test_corpus_skips_generated_trees(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'a.md').write_text('Hammerhead reads this.')
            (root / 'image.png').write_bytes(b'\x89PNG')
            (root / '.venv').mkdir()
            (root / '.venv' / 'b.py').write_text('skipped')
            self.assertEqual([path.name for path in hammerhead.corpus_files(root)], ['a.md'])
            self.assertIn(b'Hammerhead reads this.', hammerhead.corpus_bytes(root))

    def test_curation_drops_noise_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'good.md').write_text('# Real prose\n' * 100)
            (root / 'z-copy.md').write_text((root / 'good.md').read_text())
            (root / 'package-lock.json').write_text('{"lock": true}' + ' ' * 70_000)
            (root / 'huge.md').write_text('x' * (hammerhead.CURATION_MAX_BYTES + 1))
            (root / 'minified.ts').write_text('const a = 1;' * 5000)
            (root / 'empty.txt').write_text('   \n')
            files, dropped = hammerhead.curated_files(root)
            self.assertEqual([path.name for path in files], ['good.md'])
            self.assertEqual(dropped, {'duplicate': 1, 'JSON data dump': 1, 'too large': 1,
                                       'minified': 1, 'empty': 1})

    def test_ui_focus_keeps_ui_files_and_can_add_uibank(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'web').mkdir()
            (root / 'web' / 'button.tsx').write_text('export const Button = () => <button className="px-4" />;\n' * 40)
            (root / 'modelanvil').mkdir()
            (root / 'modelanvil' / 'models.py').write_text('class Run: pass\n' * 200)
            general, _ = hammerhead.training_corpus(root)
            with patch('modelanvil.hammerhead.uibank_text', return_value='UIBANK UI NOTES'):
                ui, manifest = hammerhead.training_corpus(root, focus='ui', use_uibank=True)
            self.assertIn(b'Button', general)
            self.assertNotIn(b'class Run', ui)
            self.assertIn(b'Button', ui)
            self.assertIn('uibank_bytes', manifest)

    def test_uibank_export_is_optional(self):
        with patch('modelanvil.hammerhead.shutil.which', return_value=None):
            self.assertEqual(hammerhead.uibank_text(('dashboard',)), '')
        with patch('modelanvil.hammerhead.shutil.which', return_value='/opt/homebrew/bin/uibank'), \
                patch('modelanvil.hammerhead.subprocess.run', return_value=Mock(returncode=0, stdout='UI text')) as run:
            self.assertEqual(hammerhead.uibank_text(('dashboard',)), 'UI text')
            self.assertEqual(run.call_args.args[0][:3], ['uibank', 'export', '--query'])

    def test_training_admission_follows_the_device(self):
        self.assertFalse(hammerhead.admit_training_size('5b', device='mps', memory_bytes=48 * GIB)['fits'])
        self.assertTrue(hammerhead.admit_training_size('1b', device='cuda', memory_bytes=80 * GIB)['fits'])
        self.assertFalse(hammerhead.admit_training_size('1b', device='cpu', memory_bytes=8 * GIB)['fits'])

    @unittest.skipUnless(TOKENIZERS, 'tokenizers is not installed')
    def test_bpe_tokenizer_round_trips_and_compresses(self):
        text = ('def button():\n    return "<button className=\'px-4 py-2\' />"\n' * 200)
        tokenizer = hammerhead.train_tokenizer(text, vocab_size=512)
        ids = tokenizer.encode(text).ids
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertGreater(len(text) / len(ids), 1.5)


class BlockStackTests(SimpleTestCase):
    def test_attention_blocks_are_layers_and_mlp_blocks_attach(self):
        spec = {'hidden': 256, 'repeat': 6, 'context': 256, 'tied': True, 'vocab': 256, 'blocks': [
            {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32},
            {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]}
        self.assertEqual(hammerhead.shape_from_blocks(spec), hammerhead.FAMILIES['nano'].shape)

    def test_hybrid_blocks_count_their_layer_types(self):
        spec = {'hidden': 256, 'repeat': 10, 'blocks': [
            {'type': 'attention', 'kind': 'linear', 'heads': 8, 'kv_heads': 4, 'head_dim': 32},
            {'type': 'mlp', 'kind': 'moe', 'intermediate': 512, 'experts': 8, 'active_experts': 2},
            {'type': 'attention', 'kind': 'sparse', 'heads': 8, 'kv_heads': 2, 'head_dim': 32, 'budget': 512, 'indexer_heads': 2}]}
        shape = hammerhead.shape_from_blocks(spec)
        self.assertEqual((shape.layers, shape.linear_layers, shape.sparse_layers), (20, 10, 10))

    def test_loop_block_reuses_weights_but_deepens_compute(self):
        base = {'hidden': 256, 'repeat': 6, 'blocks': [
            {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32},
            {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]}
        plain = hammerhead.shape_from_blocks(base)
        looped = hammerhead.shape_from_blocks({**base, 'blocks': base['blocks'] + [{'type': 'loop', 'kind': 'repeat', 'times': 2}]})
        self.assertEqual((looped.layers, looped.loops), (6, 2))
        self.assertEqual(hammerhead.planner.parameter_counts(looped)['total'],
                         hammerhead.planner.parameter_counts(plain)['total'])
        self.assertGreater(hammerhead.planner.kv_cache(looped, 256)['total'],
                           hammerhead.planner.kv_cache(plain, 256)['total'])

    def test_presets_match_their_documented_sizes(self):
        self.assertEqual(hammerhead.shape_from_blocks(hammerhead.BLOCK_PRESETS['hammerhead-nano']),
                         hammerhead.FAMILIES['nano'].shape)
        qwen = hammerhead.shape_from_blocks(hammerhead.BLOCK_PRESETS['qwen4-hybrid'])
        self.assertEqual((qwen.layers, qwen.linear_layers, qwen.sparse_layers), (40, 30, 10))
        self.assertAlmostEqual(hammerhead.planner.parameter_counts(qwen)['total'] / 56.8e9, 1, delta=0.02)
        deepseek = hammerhead.shape_from_blocks(hammerhead.BLOCK_PRESETS['deepseek-v4-hybrid'])
        self.assertEqual(deepseek.engram_parameters, 196_000_000_000)
        self.assertEqual((deepseek.encoder_layers, deepseek.kv_shared_layers, deepseek.kv_element_bytes), (20, 20, 0.5))
        astra = hammerhead.shape_from_blocks(hammerhead.BLOCK_PRESETS['astra-looped'])
        self.assertEqual((astra.layers, astra.loops), (32, 2))

    def test_a_stack_needs_attention_and_feed_forward(self):
        with self.assertRaises(ValueError):
            hammerhead.shape_from_blocks({'hidden': 256, 'repeat': 1, 'blocks': [
                {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]})
        with self.assertRaises(ValueError):
            hammerhead.shape_from_blocks({'hidden': 256, 'repeat': 1, 'blocks': [
                {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32}]})
        with self.assertRaises(ValueError):
            hammerhead.shape_from_blocks({'hidden': 250, 'repeat': 1, 'blocks': [
                {'type': 'attention', 'kind': 'gqa', 'heads': 8, 'kv_heads': 2, 'head_dim': 32},
                {'type': 'mlp', 'kind': 'dense', 'intermediate': 1024}]})

    @unittest.skipUnless(TORCH and TRANSFORMERS, 'torch or transformers is not installed')
    def test_exports_an_importable_hf_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            result = hammerhead.export_hf('nano', out=Path(temp) / 'hf', context=64)
            self.assertEqual(result['vocab_size'], 260)
            self.assertIn('config.json', result['files'])
            self.assertTrue(any(name.endswith('.safetensors') for name in result['files']))
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model = AutoModelForCausalLM.from_pretrained(result['path'])
            tokenizer = AutoTokenizer.from_pretrained(result['path'])
            self.assertEqual(model.config.vocab_size, tokenizer.vocab_size)
            text = 'Hammerhead UI 123'
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    @unittest.skipUnless(TORCH and TRANSFORMERS, 'torch or transformers is not installed')
    def test_export_accepts_a_dense_block_spec(self):
        spec = {'hidden': 64, 'repeat': 2, 'context': 32, 'blocks': [
            {'type': 'attention', 'kind': 'gqa', 'heads': 4, 'kv_heads': 2, 'head_dim': 16},
            {'type': 'mlp', 'kind': 'dense', 'intermediate': 128}]}
        with tempfile.TemporaryDirectory() as temp:
            result = hammerhead.export_hf('nano', out=Path(temp) / 'hf', spec=spec)
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(result['path'])
            self.assertEqual((config.num_hidden_layers, config.hidden_size, config.num_attention_heads), (2, 64, 4))
            self.assertEqual(config.max_position_embeddings, 32)

    @unittest.skipUnless(TORCH and TRANSFORMERS, 'torch or transformers is not installed')
    def test_export_refuses_a_hybrid_block_spec(self):
        spec = {'hidden': 64, 'repeat': 2, 'blocks': [
            {'type': 'attention', 'kind': 'linear', 'heads': 4, 'kv_heads': 2, 'head_dim': 16},
            {'type': 'mlp', 'kind': 'dense', 'intermediate': 128}]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'dense decoder stacks'):
                hammerhead.export_hf('nano', out=Path(temp) / 'hf', spec=spec)


@unittest.skipUnless(TORCH, 'torch is not installed')
class TrainingTests(SimpleTestCase):
    def test_trains_a_checkpoint_from_scratch_and_samples_it(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / 'corpus'
            corpus.mkdir()
            (corpus / 'a.md').write_text('ModelAnvil builds Hammerhead from scratch.\n' * 400)
            out = Path(temp) / 'run'
            result = hammerhead.train('nano', steps=6, context=32, batch=2, device='cpu', out=out,
                                      corpus_root=corpus, log_every=100)
            self.assertTrue((out / 'hammerhead.pt').exists())
            self.assertTrue((out / 'report.json').exists())
            self.assertEqual(json.loads((out / 'report.json').read_text())['steps'], 6)
            self.assertGreater(result['validation_loss'], 0)
            self.assertIsInstance(result['sample'], str)
            model, payload = hammerhead.load_checkpoint(out / 'hammerhead.pt')
            self.assertEqual(payload['name'], 'nano')
            self.assertEqual(model.context, 32)

    def test_resumes_from_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / 'corpus'
            corpus.mkdir()
            (corpus / 'a.md').write_text('ModelAnvil builds Hammerhead from scratch.\n' * 400)
            out = Path(temp) / 'run'
            hammerhead.train('nano', steps=2, context=16, batch=2, device='cpu', out=out,
                             corpus_root=corpus, log_every=100, sample_after=False)
            resumed = hammerhead.train('nano', steps=4, context=16, batch=2, device='cpu', out=out,
                                       corpus_root=corpus, log_every=1, sample_after=False,
                                       resume=out / 'hammerhead.pt')
            self.assertEqual(resumed['started_from'], 2)
            self.assertEqual([item['step'] for item in resumed['history']], [2, 3])
            self.assertEqual(resumed['tokens'], 2 * 2 * 16)

    def test_checkpoints_periodically(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / 'corpus'
            corpus.mkdir()
            (corpus / 'a.md').write_text('ModelAnvil builds Hammerhead from scratch.\n' * 400)
            out = Path(temp) / 'run'
            with patch('torch.save') as save:
                hammerhead.train('nano', steps=4, checkpoint_every=2, context=16, batch=2, device='cpu',
                                 out=out, corpus_root=corpus, log_every=100, sample_after=False)
            self.assertEqual([call.args[0]['step'] for call in save.call_args_list], [1, 3, 3])

    def test_big_sizes_are_refused_with_their_hardware_estimate(self):
        with self.assertRaisesRegex(ValueError, 'GPU-days'):
            hammerhead.train('5b', steps=1)

    @unittest.skipUnless(TOKENIZERS, 'tokenizers is not installed')
    def test_trains_with_a_bpe_tokenizer(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / 'corpus'
            corpus.mkdir()
            (corpus / 'ui.md').write_text('# Buttons\n\nUse a 44px target and a 2px focus ring.\n' * 1000)
            result = hammerhead.train('nano', steps=3, context=16, batch=2, device='cpu',
                                      corpus_root=corpus, log_every=100, tokenizer='bpe', vocab_size=512)
            self.assertEqual(result['tokenizer']['kind'], 'bpe')
            self.assertGreaterEqual(result['tokenizer']['vocab_size'], 256)
            self.assertGreater(result['tokenizer']['bytes_per_token'], 1.5)
            self.assertIn('no RLHF', result['alignment'])
