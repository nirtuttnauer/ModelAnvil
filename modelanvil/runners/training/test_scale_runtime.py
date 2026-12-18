"""Any-model training: memory planning, settings, the trainer process and a full durable run on a tiny model."""
from __future__ import annotations

import hashlib
import io
import json
import os
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid
from unittest.mock import patch

from django.conf import settings
from django.test import SimpleTestCase, TestCase, override_settings

from modelanvil.runners.training import registry, scale_runtime
from modelanvil.runners.training.scale import planner

GIB = 1024 ** 3
TORCH = all(find_spec(name) for name in ('torch', 'transformers', 'peft', 'safetensors', 'tokenizers'))
TRAINER = Path(scale_runtime.__file__).with_name('scale') / 'trainer.py'

LLAMA_8B = dict(model_type='llama', architectures=['LlamaForCausalLM'], num_hidden_layers=32, hidden_size=4096, intermediate_size=14336,
                num_attention_heads=32, num_key_value_heads=8, vocab_size=128256, tie_word_embeddings=False, max_position_embeddings=131072)
QWEN_05B = dict(model_type='qwen2', num_hidden_layers=24, hidden_size=896, intermediate_size=4864, num_attention_heads=14,
                num_key_value_heads=2, vocab_size=151936, tie_word_embeddings=True, max_position_embeddings=32768)
SMOL_135M = dict(model_type='llama', num_hidden_layers=30, hidden_size=576, intermediate_size=1536, num_attention_heads=9,
                 num_key_value_heads=3, vocab_size=49152, tie_word_embeddings=True, max_position_embeddings=8192)
GEMMA2_2B = dict(model_type='gemma2', num_hidden_layers=26, hidden_size=2304, intermediate_size=9216, num_attention_heads=8,
                 num_key_value_heads=4, head_dim=256, vocab_size=256000, max_position_embeddings=8192)
PHI3_MINI = dict(model_type='phi3', num_hidden_layers=32, hidden_size=3072, intermediate_size=8192, num_attention_heads=32,
                 num_key_value_heads=32, vocab_size=32064, tie_word_embeddings=False, max_position_embeddings=4096)
# A hybrid reference config: 40 layers, 30 linear-attention + 10 sparse-attention,
# 256 experts (8 routed + 1 shared), four gated residual lanes, a 20.48B n-gram table and an MTP head.
HYBRID_MOE_35B = dict(model_type='hybrid_moe', num_hidden_layers=40, hidden_size=2048, num_attention_heads=16,
                     num_key_value_heads=2, head_dim=256, vocab_size=248320, tie_word_embeddings=False,
                     max_position_embeddings=1_048_576, num_experts=256, num_experts_per_tok=8,
                     moe_intermediate_size=512, shared_expert_intermediate_size=512, full_attention_interval=4,
                     linear_num_value_heads=32, linear_num_key_heads=16, linear_value_head_dim=128,
                     linear_key_head_dim=128, attn_output_gate=True, index_n_heads=4, index_head_dim=128,
                     indexer_block_size=4, hc_count=4, hc_rank=256, ngram_embedding_rows=160_003_584,
                     ngram_embedding_dim=128, ngram_heads=16, mtp_parameters=860_000_000)
# An MLA + Engram reference config: 20-layer causal encoder + 20-layer decoder sharing its global KV,
# MLA latents in a low-precision cache, sliding windows, mixture-of-experts and conditional memory.
MLA_ENGRAM_REF = dict(model_type='mla_engram', num_hidden_layers=40, hidden_size=7168, num_attention_heads=128,
                    num_key_value_heads=128, head_dim=192, vocab_size=129280, tie_word_embeddings=False,
                    max_position_embeddings=1_048_576, n_routed_experts=384, num_experts_per_tok=6,
                    n_shared_experts=1, moe_intermediate_size=2048, kv_lora_rank=512, qk_rope_head_dim=64,
                    sliding_window=4096, encoder_layers=20, kv_shared_layers=20, kv_cache_dtype='fp4',
                    engram_parameters=196_000_000_000)


class PlannerTests(SimpleTestCase):
    def test_parameter_counts_match_published_model_sizes(self):
        for config, expected in ((LLAMA_8B, 8.03e9), (QWEN_05B, 0.494e9), (SMOL_135M, 0.1345e9), (GEMMA2_2B, 2.614e9), (PHI3_MINI, 3.821e9)):
            total = planner.parameter_counts(planner.shape_from_config(config))['total']
            self.assertAlmostEqual(total / expected, 1, delta=0.01, msg=config['model_type'])

    def test_lora_and_qlora_cut_memory_the_way_the_papers_say(self):
        full = planner.estimate(LLAMA_8B, planner.Settings(method='full', sequence=2048), 'cuda')
        lora = planner.estimate(LLAMA_8B, planner.Settings(method='lora', sequence=2048), 'cuda')
        qlora = planner.estimate(LLAMA_8B, planner.Settings(method='qlora', sequence=2048), 'cuda')
        self.assertGreater(full['total_bytes'], 110 * GIB)  # 16 bytes per parameter before activations
        self.assertTrue(15 * GIB < lora['total_bytes'] < 22 * GIB)
        self.assertTrue(7 * GIB < qlora['total_bytes'] < 11 * GIB)
        self.assertEqual(lora['trainable_parameters'], 41_943_040)  # rank 16 on all seven projections

    def test_checkpointing_chunked_loss_and_sharding_each_save_memory(self):
        base = planner.Settings(method='lora', sequence=4096, micro_batch=4, gradient_checkpointing=False, chunked_loss=False)
        plain = planner.estimate(LLAMA_8B, base, 'cuda')['parts']['activations']
        recompute = planner.estimate(LLAMA_8B, planner.Settings(**{**base.__dict__, 'gradient_checkpointing': True}), 'cuda')['parts']['activations']
        chunked = planner.estimate(LLAMA_8B, planner.Settings(**{**base.__dict__, 'chunked_loss': True}), 'cuda')['parts']['activations']
        self.assertLess(recompute, plain / 4)
        self.assertLess(chunked, plain)
        single = planner.estimate(LLAMA_8B, planner.Settings(method='full'), 'cuda')
        sharded = planner.estimate(LLAMA_8B, planner.Settings(method='full', strategy='fsdp', devices=8), 'cuda')
        self.assertLess(sharded['parts']['optimizer'] * 7, single['parts']['optimizer'])

    def test_fit_picks_the_method_each_machine_can_hold(self):
        self.assertEqual(planner.fit(SMOL_135M, backend='cuda', memory_bytes=24 * GIB)['settings']['method'], 'full')
        self.assertEqual(planner.fit(LLAMA_8B, backend='cuda', memory_bytes=16 * GIB)['settings']['method'], 'qlora')
        mac = planner.fit(LLAMA_8B, backend='mps', memory_bytes=48 * GIB)
        self.assertEqual(mac['settings']['method'], 'lora')
        self.assertEqual(mac['memory']['fit']['status'], 'fits')
        cluster = planner.fit(LLAMA_8B, backend='cuda', memory_bytes=80 * GIB, devices=8)
        self.assertEqual((cluster['settings']['method'], cluster['settings']['strategy']), ('full', 'fsdp'))
        self.assertEqual(cluster['settings']['effective_batch_size'] % 8, 0)
        hopeless = planner.fit(LLAMA_8B, backend='cpu', memory_bytes=8 * GIB)
        self.assertEqual(hopeless['memory']['fit']['status'], 'too_large')

    def test_check_refuses_and_suggests_the_smallest_change_that_fits(self):
        result = planner.check(LLAMA_8B, planner.Settings(method='lora', micro_batch=8, sequence=8192, gradient_checkpointing=False),
                               backend='cuda', memory_bytes=24 * GIB)
        self.assertEqual(result['fit']['status'], 'too_large')
        self.assertTrue(any('checkpointing' in a['change'] for a in result['advice']))

    def test_multimodal_configs_use_their_text_tower(self):
        shape = planner.shape_from_config({'model_type': 'gemma3', 'text_config': {**GEMMA2_2B, 'model_type': 'gemma3_text'}})
        self.assertEqual(shape.layers, 26)

    def test_hybrid_moe_counts_match_the_reference_shape(self):
        shape = planner.shape_from_config(HYBRID_MOE_35B)
        self.assertEqual((shape.linear_layers, shape.sparse_layers), (30, 10))  # full_attention_interval 4
        counts = planner.parameter_counts(shape)
        self.assertAlmostEqual(counts['total'] / 56.82e9, 1, delta=0.01)  # stored: n-gram table and MTP included
        self.assertAlmostEqual(counts['ngram'] / 20.48e9, 1, delta=0.01)
        # Per token, counting the embedding table the way the Hub does (~3.8B); the paper's 3.3B excludes it.
        self.assertAlmostEqual(counts['active'] / 3.8e9, 1, delta=0.03)

    def test_hybrid_moe_cache_is_sparse_attention_plus_recurrent_state(self):
        shape = planner.shape_from_config(HYBRID_MOE_35B)
        cache = planner.kv_cache(shape, 1_048_576)
        self.assertTrue(20 < cache['total'] / GIB < 21.5, cache)  # ~20 GiB QSA KV + 640 MiB indexer + 60 MiB state
        self.assertLess(cache['linear_state'], 100 * 1024 * 1024)  # fixed GDN state, whatever the context
        self.assertGreater(cache['indexer'], 500 * 1024 * 1024)
        with self.assertRaises(ValueError):
            planner.kv_cache(shape, 2_000_000)  # beyond the model's context

    def test_shared_decoder_kv_and_low_precision_cache_shrink_it(self):
        shape = planner.shape_from_config(MLA_ENGRAM_REF)
        self.assertEqual((shape.encoder_layers, shape.kv_shared_layers, shape.kv_element_bytes), (20, 20, 0.5))
        self.assertEqual(shape.cache_width, 512 + 64)  # MLA latent plus the RoPE part
        fp4 = planner.kv_cache(shape, 1_048_576)
        fp16 = planner.kv_cache(shape, 1_048_576, element_bytes=2.0)
        self.assertAlmostEqual(fp4['full_attention'] / fp16['full_attention'], 0.25, delta=1e-9)
        unshared = planner.Shape(**{**shape.__dict__, 'kv_shared_layers': 0})
        self.assertAlmostEqual(planner.kv_cache(unshared, 1_048_576)['full_attention'],
                               fp4['full_attention'] * 2, delta=1)  # 40 stores instead of 20
        self.assertGreater(fp4['sliding_window'], 0)  # the decoder keeps its local window

    def test_sparse_memory_counts_in_storage_not_per_token(self):
        shape = planner.shape_from_config(MLA_ENGRAM_REF)
        without = planner.Shape(**{**shape.__dict__, 'engram_parameters': 0})
        self.assertEqual(planner.parameter_counts(shape)['total'] - planner.parameter_counts(without)['total'], 196_000_000_000)
        self.assertEqual(planner.parameter_counts(shape)['active'], planner.parameter_counts(without)['active'])

    def test_hybrid_config_keys_are_parsed(self):
        shape = planner.shape_from_config({'model_type': 'qwen', 'num_hidden_layers': 8, 'hidden_size': 256, 'num_attention_heads': 8,
                                           'vocab_size': 1024, 'layer_types': ['linear_attention'] * 6 + ['sparse_attention'] * 2,
                                           'window_size': [2048, 0]})
        self.assertEqual((shape.linear_layers, shape.sparse_layers, shape.sliding_window), (6, 2, 2048))


@override_settings(MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=True)
class SettingsTests(SimpleTestCase):
    def test_defaults_follow_the_method(self):
        lora = scale_runtime.validate_settings({}, recipe_type='lora_adapter', steps=100, backend='cuda')
        self.assertEqual((lora['learning_rate'], lora['precision'], lora['lora']['target_modules']), (2e-4, 'bf16', 'all-linear'))
        full = scale_runtime.validate_settings({}, recipe_type='full_sft', steps=100, backend='cuda')
        self.assertEqual((full['learning_rate'], full['lora'], full['checkpoint_every']), (2e-5, None, 20))

    def test_scratch_defaults_use_a_pretraining_rate_scaled_to_model_size(self):
        small = {'model_type': 'llama', 'num_hidden_layers': 6, 'hidden_size': 256, 'intermediate_size': 1024,
                 'num_attention_heads': 8, 'num_key_value_heads': 2, 'vocab_size': 260, 'tie_word_embeddings': True,
                 'max_position_embeddings': 256}
        self.assertEqual(scale_runtime.validate_settings({'sequence_length': 128}, recipe_type='scratch_pretraining',
            steps=100, backend='mps', config=small)['learning_rate'], 3e-3)
        self.assertEqual(scale_runtime.validate_settings({}, recipe_type='scratch_pretraining', steps=100,
            backend='cuda', config=SMOL_135M)['learning_rate'], 3e-4)
        self.assertEqual(scale_runtime.validate_settings({}, recipe_type='scratch_pretraining', steps=100,
            backend='cuda', config=LLAMA_8B)['learning_rate'], 1e-4)
        self.assertEqual(scale_runtime.validate_settings({}, recipe_type='scratch_pretraining', steps=100,
            backend='cuda')['learning_rate'], 3e-4)

    def test_refuses_settings_the_device_cannot_run(self):
        cases = [({}, 'qlora_adapter', 'mps', 'QLoRA needs'), ({'precision': 'fp16'}, 'lora_adapter', 'mps', 'bf16'),
                 ({'optimizer': 'adamw_8bit'}, 'lora_adapter', 'mps', '8-bit'), ({'devices': 2, 'strategy': 'fsdp'}, 'qlora_adapter', 'cuda', 'fsdp'),
                 ({'devices': 2}, 'lora_adapter', 'cuda', 'strategy'), ({'nonsense': 1}, 'lora_adapter', 'cuda', 'Unknown'),
                 ({'sequence_length': 9000}, 'lora_adapter', 'cuda', '8192 tokens')]
        for raw, recipe, backend, message in cases:
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, message):
                scale_runtime.validate_settings(raw, recipe_type=recipe, steps=10, backend=backend, config=SMOL_135M)

    def test_registry_routes_imported_models_only_when_turned_on(self):
        self.assertIs(registry.runtime_for_architecture(scale_runtime.ARCHITECTURE), scale_runtime)
        with override_settings(MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=False):
            self.assertIsNone(registry.runtime_for_architecture(scale_runtime.ARCHITECTURE))
            with self.assertRaisesRegex(ValueError, 'MODELANVIL_EXPERIMENTAL_SCALE_TRAINING'):
                scale_runtime.validate_options(recipe_type='lora_adapter')

    def test_remote_code_and_non_text_models_are_refused(self):
        version = type('V', (), {'metadata': {'configuration': {**SMOL_135M, 'auto_map': {'AutoModel': 'x.Y'}}}})()
        with self.assertRaisesRegex(ValueError, 'remote code'):
            scale_runtime.model_config(version)
        version.metadata = {'configuration': {**SMOL_135M, 'architectures': ['BertForMaskedLM']}}
        with self.assertRaisesRegex(ValueError, 'causal'):
            scale_runtime.model_config(version)


@override_settings(MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=True)
class AdvisorShapeTests(SimpleTestCase):
    def test_real_config_drives_the_plan_and_every_setting_is_launchable(self):
        from modelanvil.runners.training import advisor
        mac = advisor.recommend(config=LLAMA_8B, backend='mps', memory_bytes=48 * GIB, examples=3000, mean_tokens=300, p95_tokens=900)
        self.assertEqual(mac['model']['shape_source'], 'config')
        self.assertAlmostEqual(mac['model']['parameters'] / 8.03e9, 1, delta=0.01)
        self.assertEqual((mac['plan']['method'], mac['plan']['precision']), ('lora', 'bf16'))
        self.assertEqual(mac['memory']['fit']['status'], 'fits')
        small_gpu = advisor.recommend(config=LLAMA_8B, backend='cuda', memory_bytes=16 * GIB, examples=3000, mean_tokens=300, p95_tokens=900)
        self.assertEqual(small_gpu['plan']['method'], 'qlora')
        cluster = advisor.recommend(config=LLAMA_8B, backend='cuda', memory_bytes=80 * GIB, devices=4, examples=20000, mean_tokens=300, p95_tokens=900)
        self.assertEqual((cluster['plan']['devices'], cluster['plan']['strategy']), (4, 'fsdp'))
        self.assertEqual(cluster['plan']['micro_batch_size'] * 4 * cluster['plan']['gradient_accumulation_steps'], cluster['plan']['effective_batch_size'])
        for advice in (mac, small_gpu, cluster):
            raw = advisor.training_settings(advice)
            recipe = {'full': 'full_sft', 'lora': 'lora_adapter', 'qlora': 'qlora_adapter'}[advice['plan']['method']]
            scale_runtime.validate_settings(raw, recipe_type=recipe, steps=advice['plan']['steps'], config=LLAMA_8B,
                                            backend=advice['hardware']['backend'])

    def test_estimated_shape_still_works_without_a_config(self):
        from modelanvil.runners.training import advisor
        result = advisor.recommend(parameters=1_700_000_000, backend='mps', memory_bytes=16 * GIB, examples=500)
        self.assertEqual(result['model']['shape_source'], 'estimated')


def tiny_model(root, *, vocab_texts=None):
    """A random 2-layer Llama with a real byte-level BPE tokenizer and a chat template."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    root = Path(root)
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(vocab_texts or ['the quick brown fox jumps over the lazy dog'] * 20,
                                  trainers.BpeTrainer(vocab_size=300, special_tokens=['<pad>', '<s>', '</s>'],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token='<s>', eos_token='</s>', pad_token='<pad>')
    fast.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    fast.save_pretrained(str(root))
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=len(fast), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True,
                         bos_token_id=fast.bos_token_id, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id)
    LlamaForCausalLM(config).save_pretrained(str(root))
    return root


def counting_rows(count=48, seed=0):
    import random
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        start = rng.randint(3, 200)
        ids = [3 + (start + k) % 250 for k in range(rng.randint(6, 30))]
        prompt = rng.randint(1, len(ids) // 2)
        rows.append({'token_ids': ids, 'labels': [-100] * prompt + ids[prompt:]})
    return rows


def run_trainer(spec, *, nproc=1):
    path = Path(spec['output_dir']).parent / f'spec-{uuid.uuid4().hex[:6]}.json'
    path.write_text(json.dumps(spec))
    command = ([sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={nproc}', str(TRAINER), str(path)]
               if nproc > 1 else [sys.executable, str(TRAINER), str(path)])
    result = subprocess.run(command, capture_output=True, text=True, timeout=600, env={**os.environ, 'HF_HUB_OFFLINE': '1'})
    events = [json.loads(line[len('@@modelanvil '):]) for line in result.stdout.splitlines() if line.startswith('@@modelanvil ')]
    if result.returncode:
        raise AssertionError(result.stderr[-3000:])
    return events


@unittest.skipUnless(TORCH, 'Needs torch, transformers, peft, safetensors and tokenizers (requirements.gpu.txt).')
class TrainerTests(SimpleTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        tiny_model(self.root / 'model')
        for name, rows in (('train', counting_rows(48)), ('validation', counting_rows(8, seed=1))):
            (self.root / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def spec(self, method='lora', steps=6, **changes):
        settings = {'method': method, 'precision': 'fp32', 'learning_rate': 3e-3, 'weight_decay': 0.0, 'optimizer': 'adamw',
                    'micro_batch_size': 2, 'gradient_accumulation_steps': 2, 'sequence_length': 64, 'packing': True,
                    'gradient_checkpointing': True, 'chunked_loss': True, 'warmup_steps': 1, 'scheduler': 'cosine',
                    'max_grad_norm': 1.0, 'strategy': 'single', 'devices': 1, 'attention': 'sdpa',
                    'lora': {'r': 8, 'alpha': 16, 'dropout': 0.0, 'target_modules': 'all-linear'}}
        settings.update(changes.pop('settings', {}))
        return {'model_dir': str(self.root / 'model'), 'train_path': str(self.root / 'train.jsonl'),
                'validation_path': str(self.root / 'validation.jsonl'), 'output_dir': str(self.root / f'out-{uuid.uuid4().hex[:6]}'),
                'backend': 'cpu', 'seed': 7, 'total_steps': steps, 'start_step': 0, 'checkpoint_every': 2, 'pad_token_id': 0,
                'settings': settings, **changes}

    def test_packed_rows_score_exactly_like_separate_examples(self):
        sys.path.insert(0, str(TRAINER.parent)); self.addCleanup(sys.path.remove, str(TRAINER.parent))
        import torch
        import trainer as T
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(str(self.root / 'model'), attn_implementation='sdpa')
        model.config.use_cache = False
        model.eval()
        rows = counting_rows(3)
        packed = T.pack_rows(rows, 200)
        self.assertEqual(len(packed), 1)
        separate = [{'input_ids': r['token_ids'], 'labels': [-100] + r['labels'][1:], 'position_ids': list(range(len(r['token_ids']))),
                     'examples': 1} for r in rows]
        with torch.no_grad():
            together = T.token_loss_sum(model, T.collate(packed, 0, torch.device('cpu')), chunked=True).item()
            apart = sum(T.token_loss_sum(model, T.collate([s], 0, torch.device('cpu')), chunked=False).item() for s in separate)
        self.assertAlmostEqual(together, apart, places=3)

    def test_lora_and_full_runs_learn_and_resume_bit_for_bit(self):
        for method in ('lora', 'full'):
            with self.subTest(method=method):
                spec = self.spec(method, steps=6)
                events = run_trainer(spec)
                steps = {e['step']: e for e in events if e['event'] == 'step'}
                self.assertEqual(sorted(steps), list(range(1, 7)))
                self.assertEqual([e['step'] for e in events if e['event'] == 'checkpoint'], [2, 4, 6])
                resumed = run_trainer({**self.spec(method, steps=6), 'resume_dir': f"{spec['output_dir']}/step-0000004", 'start_step': 4})
                again = {e['step']: e for e in resumed if e['event'] == 'step'}
                self.assertEqual(sorted(again), [5, 6])
                for step in (5, 6):
                    self.assertEqual(again[step]['loss'], steps[step]['loss'])
        long = run_trainer(self.spec('lora', steps=30, checkpoint_every=30))
        losses = [e['loss'] for e in long if e['event'] == 'step']
        self.assertLess(sum(losses[-5:]) / 5, sum(losses[:5]) / 5 - 0.3)

    def test_a_run_can_start_from_another_runs_adapter(self):
        first = self.spec('lora', steps=10, checkpoint_every=10)
        trained = [e for e in run_trainer(first) if e['event'] in ('validation', 'checkpoint')]
        after = trained[-1]['metrics']['validation_loss']
        self.assertLess(after, trained[0]['validation_loss'])
        follow = run_trainer(self.spec('lora', steps=2, init_adapter_dir=f"{first['output_dir']}/step-0000010"))
        # Starts exactly where the adapter left off (a fresh optimizer, not a resume).
        self.assertAlmostEqual([e for e in follow if e['event'] == 'validation'][0]['validation_loss'], after, places=5)
        self.assertEqual([e['step'] for e in follow if e['event'] == 'step'], [1, 2])

    def test_export_merges_the_adapter_into_a_standalone_model(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        spec = self.spec('lora', steps=2)
        run_trainer(spec)
        checkpoint = Path(spec['output_dir']) / 'step-0000002'
        out = self.root / 'merged'
        events = run_trainer({'mode': 'export', 'checkpoint_dir': str(checkpoint), 'model_dir': spec['model_dir'], 'output_dir': str(out),
                              'export_precision': 'fp32', 'copy_files': ['tokenizer.json', 'tokenizer_config.json']})
        self.assertIn('model.safetensors', events[-1]['files'])
        self.assertIn('tokenizer.json', events[-1]['files'])
        ids = torch.tensor([[3, 4, 5, 6, 7]])
        merged = AutoModelForCausalLM.from_pretrained(str(out)).eval()
        adapted = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(spec['model_dir']), str(checkpoint)).eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(merged(ids).logits, adapted(ids).logits, atol=1e-4))

    @unittest.skipUnless(os.environ.get('MODELANVIL_TEST_DISTRIBUTED') == '1', 'Set MODELANVIL_TEST_DISTRIBUTED=1 to start two CPU ranks.')
    def test_two_ranks_match_one_device_with_double_accumulation(self):
        single = [e for e in run_trainer(self.spec('lora', steps=2)) if e['event'] == 'step']
        for strategy in ('ddp', 'fsdp'):
            spec = self.spec('lora', steps=2, settings={'strategy': strategy, 'devices': 2, 'gradient_accumulation_steps': 1})
            ranks = [e for e in run_trainer(spec, nproc=2) if e['event'] == 'step']
            for a, b in zip(single, ranks):
                self.assertAlmostEqual(a['loss'], b['loss'], places=5)


@unittest.skipUnless(TORCH, 'Needs torch, transformers, peft, safetensors and tokenizers (requirements.gpu.txt).')
@override_settings(MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=True, ALLOWED_HOSTS=['testserver'])
class DurableRunTests(TestCase):
    """Import a real (tiny) Hugging Face model, launch through the API, train on a CPU worker, publish a model."""

    def setUp(self):
        from rest_framework.test import APIClient
        from modelanvil.artifacts.models import Dataset
        from modelanvil.budgets.models import BudgetPolicy
        from modelanvil.core.tenancy import set_active_tenant, set_active_project
        from modelanvil.data.publication import publish_prepared_dataset
        from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key
        from modelanvil.jobs.models import Worker, WorkerPool
        from modelanvil.runners.model_catalog import publish_files
        from modelanvil.runners.models import RunnerManifest
        root = tempfile.TemporaryDirectory(); self.addCleanup(root.cleanup)
        override = override_settings(MODELANVIL={**settings.MODELANVIL, 'artifact_backend': 'filesystem', 'artifact_root': root.name})
        override.enable(); self.addCleanup(override.disable)
        self.tenant = Tenant.objects.create(slug='scale-runtime', name='Scale runtime')
        set_active_tenant(self.tenant.pk); self.addCleanup(set_active_tenant, None)
        team = Team.objects.create(tenant_id=self.tenant.pk, name='Team', slug='scale')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='P', slug='p')
        set_active_project(self.project.pk); self.addCleanup(set_active_project, None)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, name='engineer', role=Role.ADMIN, secret_hash=hashed)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION=f'Bearer {secret}', HTTP_X_PROJECT_ID=str(self.project.pk))
        model_dir = tiny_model(Path(root.name) / 'tiny')
        files = {path.name: self.store(path.read_bytes()) for path in model_dir.iterdir() if path.is_file()}
        self.base = publish_files(files, tenant=self.tenant.pk, project=self.project.pk, name='tiny-llama',
                                  source={'repo_id': 'local/tiny-llama', 'revision': 'test'}, format='safetensors', license_expression='apache-2.0')
        rows = [self.conversation(i) for i in range(40)]
        source = self.store(b''.join(json.dumps(r).encode() + b'\n' for r in rows), raw_ref=False, media='application/x-ndjson')
        dataset = Dataset.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, name='chat')
        self.dataset = publish_prepared_dataset(dataset, source, validation_percent=20, test_percent=10)
        manifest = scale_runtime.runner_manifest()
        self.runner = RunnerManifest.objects.create(tenant_id=self.tenant.pk, name='any model', version='1', manifest=manifest,
            digest=scale_runtime.digest(manifest), compatibility={'contract_digest': scale_runtime.CONTRACT_DIGEST})
        self.pool = WorkerPool.objects.create(tenant_id=self.tenant.pk, name='trainer', queue_name='trainer', status='active')
        import importlib.metadata
        packages = {name: importlib.metadata.version(name).split('+')[0] for name in scale_runtime.PACKAGES}
        self.packages = patch.object(scale_runtime, 'PACKAGES', packages); self.packages.start(); self.addCleanup(self.packages.stop)
        self.worker = Worker.objects.create(tenant_id=self.tenant.pk, name='cpu', pool=self.pool, slots=1, status=Worker.Status.AVAILABLE,
            capabilities={'training_runtime': scale_runtime.CONTRACT_DIGEST, 'memory_bytes': 16 * GIB, 'gpu_backend': 'cpu',
                          'gpu_device': 'cpu', 'gpu_count': 1, 'gpu_packages': packages})
        self.policy = BudgetPolicy.objects.create(tenant_id=self.tenant.pk, name='steps', period='lifetime', unit='training_steps', limit_amount=100)

    def store(self, raw, raw_ref=True, media='application/octet-stream'):
        from modelanvil.artifacts.models import Artifact
        from modelanvil.artifacts.storage import artifact_storage_backend, upload_staged_artifact
        artifact = Artifact.objects.create(tenant_id=self.tenant.pk, project_id=self.project.pk, storage_location_id='local',
            object_key=f'test/{uuid.uuid4()}', sha256=hashlib.sha256(raw).hexdigest(), byte_size=len(raw), media_type=media)
        upload_staged_artifact(artifact, io.BytesIO(raw), backend=artifact_storage_backend())
        return {'artifact_id': str(artifact.artifact_id), 'sha256': artifact.sha256, 'byte_size': artifact.byte_size} if raw_ref else artifact

    def conversation(self, i):
        words = ['fox', 'dog', 'the', 'quick', 'lazy', 'brown']
        question, answer = f'say {words[i % 6]}', f'{words[i % 6]} {words[(i + 1) % 6]}'
        return {'schema_version': '1.0', 'sample_id': str(uuid.uuid4()), 'source_group_id': str(i),
                'blocks': [{'block_id': 'u', 'type': 'text', 'role': 'user', 'text': question},
                           {'block_id': 'a', 'type': 'text', 'role': 'assistant', 'text': answer}],
                'provenance': {'source_snapshot_ref': 'test', 'source_record_key': str(i),
                               'content_sha256': hashlib.sha256((question + answer).encode()).hexdigest()}}

    def payload(self, **training):
        return {'recipe_type': 'lora_adapter', 'tokenizer_version': self.base.tokenizer_id, 'base_model_version': self.base.pk,
                'dataset_revision': self.dataset.pk, 'runner_manifest': self.runner.pk, 'pool': self.pool.pk,
                'budget_policy_id': str(self.policy.policy_id), 'total_steps': 4, 'execution_mode': 'worker',
                'hyperparameters': {'training': {'precision': 'fp32', 'micro_batch_size': 2, 'gradient_accumulation_steps': 2,
                                                 'sequence_length': 64, 'packing': True, 'checkpoint_every': 2, 'learning_rate': 1e-3,
                                                 'lora': {'r': 4, 'alpha': 8, 'dropout': 0.0, 'target_modules': 'all-linear'}, **training}}}

    def test_preflight_plans_memory_and_refuses_runs_that_would_not_fit(self):
        response = self.client.post('/api/v1/training-runs/preflight/', self.payload(), format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertEqual(response.data['status'], 'approved', response.data['checks'])
        self.assertEqual(response.data['pins']['runtime'], scale_runtime.RUNTIME_ID)
        self.assertGreater(response.data['pins']['memory_plan']['total_bytes'], 0)
        self.assertTrue(response.data['pins']['chat_sft'])
        small = {'host_key': 'h', 'device': {'id': 'cpu', 'backend': 'cpu', 'torch_device': 'cpu'}, 'devices': ['cpu'], 'count': 1,
                 'capacity_bytes': 64 * 1024 ** 2, 'capacity_source': 'test'}
        with patch.object(scale_runtime, 'observed_device', return_value=small):
            refused = self.client.post('/api/v1/training-runs/preflight/', self.payload(micro_batch_size=64, gradient_checkpointing=False), format='json')
        check = next(c for c in refused.data['checks'] if c['check'] == 'pinned-inputs')
        self.assertEqual(check['status'], 'fail')
        self.assertIn('run out of memory', check['reason'])

    def test_memory_plan_reports_fit_and_the_changes_that_make_it_fit(self):
        body = {'base_model_version': self.base.pk, 'recipe_type': 'lora_adapter', 'total_steps': 10,
                'training': {'sequence_length': 64, 'micro_batch_size': 2}, 'hardware': {'backend': 'cpu', 'memory_bytes': 16 * GIB}}
        response = self.client.post('/api/v1/training-runs/memory-plan/', body, format='json')
        self.assertEqual(response.status_code, 200, response.data)
        self.assertNotEqual(response.data['fit']['status'], 'too_large')
        self.assertEqual(response.data['tokens_per_step'], 2 * 64 * response.data['settings']['gradient_accumulation_steps'])
        self.assertEqual(response.data['model']['layers'], 2)
        big = {**body, 'training': {'sequence_length': 64, 'micro_batch_size': 256, 'gradient_checkpointing': False}}
        needed = self.client.post('/api/v1/training-runs/memory-plan/', big, format='json').data
        small = {**body, 'training': {'sequence_length': 64, 'micro_batch_size': 1}}
        floor = self.client.post('/api/v1/training-runs/memory-plan/', small, format='json').data
        usable_share = needed['fit']['usable_bytes'] / (16 * GIB)
        device = int((needed['total_bytes'] * 0.98) / usable_share)
        self.assertGreater(device * usable_share * 0.9, floor['total_bytes'])
        tight = {**big, 'hardware': {'backend': 'cpu', 'memory_bytes': device}}
        refused = self.client.post('/api/v1/training-runs/memory-plan/', tight, format='json')
        self.assertEqual(refused.status_code, 200, refused.data)
        self.assertEqual(refused.data['fit']['status'], 'too_large')
        self.assertTrue(refused.data['advice'])
        self.assertTrue(all('settings' in item for item in refused.data['advice']))
        extra = self.client.post('/api/v1/training-runs/memory-plan/', {**body, 'surprise': 1}, format='json')
        self.assertEqual(extra.status_code, 400)

    def test_launch_trains_checkpoints_and_publishes_a_chat_ready_model(self):
        from modelanvil.jobs.executor import execute_claim
        from modelanvil.jobs.models import JobAttempt, claim_job
        from modelanvil.runners.models import TrainingRun
        from modelanvil.runners.inference import snapshot
        from modelanvil.runners.training.executor import training_worker_executor
        preflight = self.client.post('/api/v1/training-runs/preflight/', self.payload(), format='json')
        self.assertEqual(preflight.data['status'], 'approved', preflight.data['checks'])
        response = self.client.post('/api/v1/training-runs/', {**self.payload(), 'preflight_token': preflight.data['preflight_token']},
                                    format='json', HTTP_IDEMPOTENCY_KEY='scale-1')
        self.assertEqual(response.status_code, 201, response.data)
        run = TrainingRun.all_objects.get(run_id=response.data['run_id'])
        descriptor = claim_job(self.worker)
        outcome = execute_claim(self.worker, descriptor, training_worker_executor)
        self.assertEqual(outcome['status'], JobAttempt.Status.SUCCEEDED, JobAttempt.all_objects.last().error)
        run.refresh_from_db()
        self.assertEqual(run.status, 'completed')
        self.assertEqual(list(run.checkpoints.order_by('step').values_list('step', flat=True)), [2, 4])
        self.assertEqual([m['step'] for m in run.metrics_log], [1, 2, 3, 4])
        self.assertTrue(all(m['training_pairs'] > 0 for m in run.metrics_log))
        self.assertIsNotNone(run.checkpoints.get(step=4).metrics.get('validation_loss'))
        version = run.output_model_version
        self.assertEqual(version.architecture_ref, scale_runtime.ARCHITECTURE)
        self.assertTrue(version.metadata['trained'])
        catalog = self.client.get('/api/v1/inference/models/').data['data']
        entry = next(item for item in catalog if item['id'] == str(version.model_version_id))
        self.assertEqual(entry['training_run_id'], str(run.run_id))
        self.assertEqual(entry['base_model_id'], str(self.base.model_version_id))
        plan = snapshot(version, self.tenant.pk, self.project.pk)
        self.assertEqual(plan['format'], 'safetensors')
        self.assertIn('model.safetensors', plan['files'])
        self.assertIn('tokenizer.json', plan['files'])
        # The finished model is itself a base for the next run.
        again = self.client.post('/api/v1/training-runs/preflight/', {**self.payload(), 'base_model_version': version.pk}, format='json')
        self.assertEqual(again.data['status'], 'approved', again.data['checks'])
        # Scratch runs have no base version; their published model still belongs in the chat catalog.
        run.base_model_version = None; run.recipe_type = 'scratch_pretraining'; run.save(update_fields=['base_model_version', 'recipe_type'])
        catalog = self.client.get('/api/v1/inference/models/').data['data']
        entry = next(item for item in catalog if item['id'] == str(version.model_version_id))
        self.assertEqual(entry['training_run_id'], str(run.run_id))
        self.assertIsNone(entry['base_model_id'])
        # This runtime refuses per-checkpoint inference with guidance; the API reports that as a 400, not a 500.
        infer = self.client.post(f'/api/v1/training-runs/{run.run_id}/infer/', {'prompt': 'hello', 'max_tokens': 2}, format='json')
        self.assertEqual(infer.status_code, 400, infer.content)
        self.assertIn('Playground', str(infer.json()))

    def test_an_interrupted_any_model_run_resumes_exactly_and_charges_only_remaining_steps(self):
        from modelanvil.budgets.models import BudgetReservation
        from modelanvil.jobs.executor import execute_claim
        from modelanvil.jobs.models import Job, JobAttempt, claim_job
        from modelanvil.runners.models import TrainingCheckpoint, TrainingRun
        from modelanvil.runners.training.executor import training_worker_executor
        preflight = self.client.post('/api/v1/training-runs/preflight/', self.payload(), format='json')
        self.assertEqual(preflight.data['status'], 'approved', preflight.data['checks'])
        response = self.client.post('/api/v1/training-runs/', {**self.payload(), 'preflight_token': preflight.data['preflight_token']},
                                    format='json', HTTP_IDEMPOTENCY_KEY='scale-interrupt')
        self.assertEqual(response.status_code, 201, response.data)
        parent = TrainingRun.all_objects.get(run_id=response.data['run_id'])
        outcome = execute_claim(self.worker, claim_job(self.worker), training_worker_executor)
        self.assertEqual(outcome['status'], JobAttempt.Status.SUCCEEDED, JobAttempt.all_objects.last().error)
        parent.refresh_from_db()
        # Simulate an interruption after the step-2 checkpoint was committed.
        expected = [(m['step'], m['loss']) for m in parent.metrics_log[2:]]
        TrainingCheckpoint.all_objects.filter(training_run=parent, step=4).delete()
        parent.current_step, parent.status, parent.metrics_log = 2, 'failed', parent.metrics_log[:2]
        parent.latest_loss = parent.metrics_log[-1]['loss']
        parent.save(update_fields=['current_step', 'status', 'metrics_log', 'latest_loss', 'updated_at'])
        parent.job.status, parent.job.desired_action = Job.Status.INTERRUPTED, Job.DesiredAction.RUN
        parent.job.claimed_by = parent.job.lease_expires_at = None
        parent.job.fencing_token = ''
        parent.job.save(update_fields=['status', 'desired_action', 'claimed_by', 'lease_expires_at', 'fencing_token', 'updated_at'])
        report = self.client.get(f'/api/v1/training-runs/{parent.run_id}/resume/')
        self.assertTrue(report.data['available'], report.data['blocked_by'])
        self.assertEqual(report.data['remaining_steps'], 2)
        resumed = self.client.post(f'/api/v1/training-runs/{parent.run_id}/resume/', {
            'checkpoint_id': str(parent.checkpoints.get(step=2).checkpoint_id),
            'budget_policy_id': str(self.policy.policy_id)}, format='json')
        self.assertEqual(resumed.status_code, 201, resumed.data)
        child = TrainingRun.all_objects.get(run_id=resumed.data['run_id'])
        self.assertEqual(child.current_step, 2)
        # A one-shot worker command releases its slot when it exits; this test claimed jobs directly.
        self.worker.refresh_from_db(); self.worker.status, self.worker.slots = 'available', 1
        self.worker.save(update_fields=['status', 'slots', 'updated_at'])
        descriptor = claim_job(self.worker)
        self.assertIsNotNone(descriptor)
        outcome = execute_claim(self.worker, descriptor, training_worker_executor)
        self.assertEqual(outcome['status'], JobAttempt.Status.SUCCEEDED, JobAttempt.all_objects.last().error)
        child.refresh_from_db()
        self.assertEqual(child.status, 'completed')
        self.assertEqual([m['step'] for m in child.metrics_log], [3, 4])
        # Same data order and optimizer state: the resumed losses reproduce the original steps.
        for (step, loss), metric in zip(expected, child.metrics_log):
            self.assertEqual(metric['step'], step)
            self.assertAlmostEqual(metric['loss'], loss, places=3)
        reservation = BudgetReservation.all_objects.get(job_id=child.job.job_id)
        self.assertEqual((reservation.estimated_amount, reservation.settled_amount), (2, 2))
