"""Looking inside a model while it trains: it never changes the result, it keeps to its time, and it tells the truth."""
import importlib.util
import unittest
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase

from modelanvil.identity.models import Project, Team, Tenant
from modelanvil.core.tenancy import set_active_tenant
from modelanvil.runners.models import TokenizerVersion, TrainingInsight, TrainingRun
from modelanvil.runners.training import hf_runtime, inside
from modelanvil.runners.training.inside import Inside, WeightsMoved, layer_of, paired, verdict

HAS_TORCH = all(importlib.util.find_spec(n) for n in ('torch', 'transformers'))


class Words(SimpleTestCase):
    def row(self, step, held, train=None):
        return {'step': step, 'held': held, 'train': train or held}

    def test_layers_are_named_by_their_place_in_the_model(self):
        self.assertEqual(layer_of('base_model.model.model.layers.3.mlp.up_proj.lora_A.default.weight'), 'layers.3')
        self.assertEqual(layer_of('model.layers.12.self_attn.q_proj.weight'), 'layers.12')
        self.assertEqual(layer_of('model.embed_tokens.weight'), 'embed_tokens')
        self.assertEqual(layer_of('lm_head.weight'), 'lm_head')

    def test_a_difference_comes_with_what_chance_could_do(self):
        gain, chance = paired([2.0, 2.0, 2.0, 2.0], [1.0, 1.1, 0.9, 1.0])
        self.assertAlmostEqual(gain, 1.0)
        self.assertTrue(0 < chance < 0.2)
        self.assertEqual(paired([1.0], [0.5]), (0.5, None))

    def test_the_verdict_needs_more_than_chance(self):
        base = [2.0, 2.2, 1.8, 2.1, 1.9, 2.0]
        lower = lambda by, noise=0.02: [x - by + noise * (-1) ** i for i, x in enumerate(base)]
        self.assertEqual(verdict([])['code'], 'early')
        self.assertEqual(verdict([self.row(0, [], [1.0])])['code'], 'no_held_out')
        self.assertEqual(verdict([self.row(0, base)])['code'], 'early')
        found = verdict([self.row(0, base), self.row(9, lower(.5))])
        self.assertEqual((found['code'], found['since'], found['step'], found['examples']), ('learning', 0, 9, 6))
        self.assertEqual(verdict([self.row(0, base), self.row(9, lower(.01, .5))])['code'], 'unsure')
        self.assertEqual(verdict([self.row(0, base), self.row(9, lower(-.5))])['code'], 'worse')
        level = [self.row(0, base)] + [self.row(i, lower(.5, .02 * (-1) ** i)) for i in range(1, 9)]
        self.assertEqual(verdict(level)['code'], 'level')

    def test_memorizing_is_held_out_error_rising_while_trained_examples_get_easier(self):
        base = [2.0, 2.2, 1.8, 2.1, 1.9, 2.0]
        lower = lambda by: [x - by + 0.01 * (-1) ** i for i, x in enumerate(base)]
        rows = [self.row(0, base), self.row(5, lower(.6), lower(.6)), self.row(9, lower(.2), lower(1.2))]
        found = verdict(rows)
        self.assertEqual((found['code'], found['best_step']), ('memorizing', 5))
        rows[-1]['train'] = lower(.1)  # both got worse: that is not memorizing
        self.assertNotEqual(verdict(rows)['code'], 'memorizing')


@unittest.skipUnless(HAS_TORCH, 'Optional PyTorch runtime is not installed')
class Looking(TestCase):
    def setUp(self):
        self.tenant = Tenant.objects.create(slug='inside', name='Inside')
        set_active_tenant(self.tenant.pk)
        self.addCleanup(set_active_tenant, None)
        team = Team.objects.create(tenant_id=self.tenant.pk, name='Team', slug='inside')
        self.project = Project.objects.create(tenant_id=self.tenant.pk, team=team, name='A', slug='a')
        self.tokenizer = TokenizerVersion.objects.create(tenant_id=self.tenant.pk, name='t', vocabulary_size=16)

    def new_run(self, steps=12, at=0):
        return TrainingRun.objects.create(tenant_id=self.tenant.pk, project=self.project, recipe_type='lora_adapter',
                                          status='running', tokenizer_version=self.tokenizer, total_steps=steps, current_step=at)

    def model(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        with torch.random.fork_rng():
            torch.manual_seed(7)
            return LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                                num_attention_heads=2, num_key_value_heads=2)).train()

    def samples(self, count, first=0):
        rows = [[(first + i + k) % 15 + 1 for k in range(4 + i % 5)] for i in range(count)]
        return [{'sample_id': str(first + i), 'token_ids': r, 'labels': [-100, *r[1:]]} for i, r in enumerate(rows)]

    def train(self, run, share, held=8, **kwargs):
        """The real update step of the runtime, with and without somebody looking."""
        import torch
        device, model, samples = torch.device('cpu'), self.model(), self.samples(9)
        weights = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(weights, lr=0.01, weight_decay=0.0, foreach=False)
        with patch.object(inside, 'FIRST_SHARE', 1e9):
            looking = Inside(run, model, samples, self.samples(held, 3), device, share=share, **kwargs)
            random = torch.random.get_rng_state()
            for step in range(run.current_step + 1, run.total_steps + 1):
                hf_runtime._run_update_step(model, optimizer, weights, samples[(step - 1) % len(samples)], device, 'cpu',
                                            None, None, run, {}, step, looking)
                looking.after(step)
                run.current_step = step  # as a checkpoint after every step does
        self.assertTrue(torch.equal(random, torch.random.get_rng_state()))
        return looking, {n: p.detach().clone() for n, p in model.named_parameters()}

    def test_the_weights_end_the_same_with_and_without_looking(self):
        import torch
        run, plain = self.new_run(), self.new_run()
        _, seen = self.train(run, 0.3)
        _, unseen = self.train(plain, 0.0)
        self.assertTrue(all(torch.equal(seen[n], unseen[n]) for n in unseen))
        self.assertEqual(plain.insights.count(), 0)
        self.assertEqual(set(run.insights.values_list('kind', flat=True)), {'start', 'layers', 'trend', 'look'})

    def test_a_look_says_what_was_measured(self):
        run = self.new_run()
        self.train(run, 0.3)
        start = run.insights.get(kind='start').payload
        self.assertEqual(start['layers'], ['embed_tokens', 'layers.0', 'layers.1', 'norm', 'lm_head'])
        self.assertEqual((start['landscape'], start['heights'], start['height_examples']), ('measured', 'held_out', 6))
        look = run.insights.filter(kind='look').order_by('step').last().payload
        n = look['n']
        self.assertTrue(look['done'] and n % 2 and len(look['z']) == n * n and None not in look['z'] + look['err'])
        self.assertAlmostEqual(look['z'][n * n // 2], look['here'], places=5)
        # The gradient was checked: a small step gave what it promised, on both groups.
        self.assertAlmostEqual(look['checked']['trained'] / look['steep'], 1, delta=0.1)
        self.assertAlmostEqual(look['checked']['heights'], look['promised'], delta=0.1 * look['steep'])
        self.assertTrue(-1.001 <= look['agree'] <= 1.001)
        self.assertLess(min(look['own']), look['own_here'])
        layers = run.insights.filter(kind='layers').first().payload
        self.assertTrue(all(len(layers[k]) == 5 for k in ('gradient', 'weight', 'update')))

    def test_the_size_of_a_step_is_the_real_one(self):
        import torch
        run = self.new_run(steps=1)
        before = {n: p.detach().clone() for n, p in self.model().named_parameters()}
        _, after = self.train(run, 0.3)
        row = run.insights.get(kind='layers', step=1).payload
        for i, name in enumerate(run.insights.get(kind='start').payload['layers']):
            mine = [n for n in after if layer_of(n) == name]
            size = lambda rows: torch.stack([r.norm() for r in rows]).norm().item()
            self.assertAlmostEqual(row['update'][i], size([after[n] - before[n] for n in mine]) / size([after[n] for n in mine]), places=4)

    def test_without_held_out_examples_it_says_so(self):
        run = self.new_run()
        self.train(run, 0.3, held=0)
        self.assertEqual(run.insights.get(kind='start').payload['heights'], 'trained')
        look = run.insights.filter(kind='look').last().payload
        self.assertIsNone(look['agree'])
        self.assertEqual(run.insights.filter(kind='trend').last().payload['verdict'], {'code': 'no_held_out'})

    def test_a_failure_ends_the_looking_and_not_the_training(self):
        run = self.new_run()
        with patch.object(Inside, '_gradient', side_effect=RuntimeError('out of memory')):
            looking, seen = self.train(run, 0.3)
        self.assertTrue(looking.on)
        self.assertFalse(looking.landscape)
        self.assertEqual(run.insights.get(kind='start').payload['landscape'], 'failed')
        self.assertFalse(run.insights.filter(kind='look').exists())
        with patch.object(TrainingInsight.all_objects, 'update_or_create', side_effect=RuntimeError('disk full')):
            looking, _ = self.train(self.new_run(), 0.3)
        self.assertFalse(looking.on)
        with patch.object(inside, 'losses', side_effect=RuntimeError('out of memory')):
            looking, _ = self.train(self.new_run(), 0.3)
        self.assertFalse(looking.on)

    def test_a_cancelled_run_stops_the_look_and_keeps_its_weights(self):
        import torch
        run = self.new_run()
        with patch.object(inside, 'SAY_EVERY', 0):
            _, seen = self.train(run, 0.3, alive=lambda: False)
        _, unseen = self.train(self.new_run(), 0.0)
        self.assertTrue(all(torch.equal(seen[n], unseen[n]) for n in unseen))
        self.assertFalse(any(r.payload['done'] for r in run.insights.filter(kind='look')))

    def test_weights_that_cannot_be_put_back_stop_the_training(self):
        import torch
        run = self.new_run()
        with patch.object(torch, 'equal', return_value=False), self.assertRaises(WeightsMoved):
            self.train(run, 0.3)

    def test_it_keeps_to_its_share_of_the_time(self):
        run = self.new_run(steps=400)
        looking, _ = self.train(run, 0.05)
        whole = looking.clock() - looking.began
        # A run this short may use three times the share. One look or trend can end a little over.
        self.assertLess(looking.spent, 0.15 * whole + 1.5)
        self.assertLess(looking.trends, 0.15 * whole / 3 + 0.5)
        # And one that takes hours keeps to the share itself.
        looking.clock, looking.began, looking.made = (lambda: 7200.0), 0.0, 200
        self.assertAlmostEqual(looking._earned(), 0.05 * 7200)
        self.assertLessEqual(run.insights.filter(kind='layers').count(), 400 // (400 // inside.LAYER_ROWS) + 1)

    def test_a_resumed_run_forgets_steps_that_did_not_count(self):
        run = self.new_run(at=4)
        for step in (0, 3, 9):
            TrainingInsight.objects.create(tenant_id=self.tenant.pk, training_run=run, kind='trend', step=step,
                                           payload={'train': [1.0] * 9, 'held': [1.0] * 8})
        looking, _ = self.train(run, 0.3)
        self.assertEqual([r['step'] for r in looking.history][:3], [0, 3, 4])
