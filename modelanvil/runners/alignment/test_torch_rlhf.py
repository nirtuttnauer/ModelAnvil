"""Numerical invariants; these small models do not qualify pretrained model quality."""
import importlib.util
from types import SimpleNamespace
from unittest import skipUnless

from django.test import SimpleTestCase

from . import torch_rlhf as rl


@skipUnless(importlib.util.find_spec('torch'), 'Optional PyTorch is not installed')
class RLOOMathTests(SimpleTestCase):
    def test_leave_one_out_is_unstandardized_and_detached(self):
        import torch
        rewards = torch.tensor([1., 2., 6.], requires_grad=True)
        advantages = rl.leave_one_out_advantages(rewards)
        self.assertTrue(torch.equal(advantages, torch.tensor([-3., -1.5, 4.5])))
        self.assertFalse(advantages.requires_grad)
        for bad in ([1.], [1., float('nan')]):
            with self.assertRaises(ValueError): rl.leave_one_out_advantages(torch.tensor(bad))

    def test_fresh_sampling_and_update_preserve_frozen_reference(self):
        import copy
        import torch
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.embedding = torch.nn.Embedding(8, 4)
            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))
        class LM(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.model = Encoder(); self.lm_head = torch.nn.Linear(4, 8, bias=False)
            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))
        with torch.random.fork_rng():
            torch.manual_seed(42); policy = LM()
        reference = copy.deepcopy(policy).requires_grad_(False)
        head = rl.reward_head(4); adam_head = rl.optimizer(head, .01)
        original = {k: v.clone() for k, v in reference.state_dict().items()}
        metrics = rl.reward_update(reference, head, adam_head,
            {'chosen': [1, 3, 4, 2], 'rejected': [1, 3, 5, 2], 'prompt_tokens': 2}, 1.)
        self.assertGreater(metrics['changed_parameters'], 0)
        samples = rl.generate_rollouts(policy, [1, 3], count=4, max_new_tokens=4, eos_token_id=2,
            generator=torch.Generator().manual_seed(42))
        scored, logits = rl.score_rollouts(reference, head, samples, .1)
        result = rl.policy_update(policy, rl.optimizer(policy, .001), scored, logits, 1.)
        self.assertGreater(result['changed_parameters'], 0)
        self.assertGreaterEqual(result['sampled_context_categorical_kl'], 0)
        self.assertTrue(all(torch.equal(v, original[k]) for k, v in reference.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in reference.parameters()))
        with self.assertRaisesRegex(ValueError, 'on-policy'):
            rl.policy_update(policy, rl.optimizer(policy, .001), scored, logits, 1.)


@skipUnless(importlib.util.find_spec('torch'), 'Optional PyTorch is not installed')
class CheckedAnswerRLTests(SimpleTestCase):
    def test_group_normalized_advantages_center_and_scale_and_zero_variance_teaches_nothing(self):
        import torch
        advantages = rl.group_normalized_advantages(torch.tensor([1., 0., 0., 1.], requires_grad=True))
        self.assertTrue(torch.allclose(advantages, torch.tensor([1., -1., -1., 1.])))
        self.assertFalse(advantages.requires_grad)
        self.assertTrue(torch.equal(rl.group_normalized_advantages(torch.tensor([1., 1.])), torch.zeros(2)))
        for bad in ([1.], [1., float('inf')], [1.] * 5):
            with self.assertRaises(ValueError): rl.group_normalized_advantages(torch.tensor(bad))

    def test_verifier_rewards_replace_the_learned_head_and_drive_a_group_relative_update(self):
        import copy
        import torch
        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.embedding = torch.nn.Embedding(8, 4)
            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))
        class LM(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.model = Encoder(); self.lm_head = torch.nn.Linear(4, 8, bias=False)
            def forward(self, input_ids, **kwargs):
                return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))
        with torch.random.fork_rng():
            torch.manual_seed(7); policy = LM()
        reference = copy.deepcopy(policy).requires_grad_(False)
        samples = rl.generate_rollouts(policy, [1, 3], count=4, max_new_tokens=3, eos_token_id=2,
            generator=torch.Generator().manual_seed(1))
        with self.assertRaisesRegex(ValueError, 'either'):
            rl.score_rollouts(reference, None, samples, .1)
        with self.assertRaisesRegex(ValueError, 'one per rollout'):
            rl.score_rollouts(reference, None, samples, .1, rewards=[1., 0.])
        scored, logits = rl.score_rollouts(reference, None, samples, 0., rewards=[1., 0., 0., 1.])
        self.assertEqual([row['reward'] for row in scored], [1., 0., 0., 1.])
        self.assertEqual([row['shaped_reward'] for row in scored], [1., 0., 0., 1.])
        before = [row['old_log_probability'] for row in scored]
        result = rl.policy_update(policy, rl.optimizer(policy, .05), scored, logits, 1., advantage='group_normalized')
        self.assertEqual((result['advantage_min'], result['advantage_max']), (-1., 1.))
        self.assertGreater(result['changed_parameters'], 0)
        # The update raises the probability of the answers that passed and lowers the ones that failed.
        from .torch_dpo import response_log_probability
        after = [float(response_log_probability(policy, row['ids'], row['prompt_tokens'], 'cpu')) for row in scored]
        passed = [a - b for a, b, row in zip(after, before, scored) if row['reward'] == 1.]
        failed = [a - b for a, b, row in zip(after, before, scored) if row['reward'] == 0.]
        self.assertGreater(sum(passed) / len(passed), sum(failed) / len(failed))
        with self.assertRaisesRegex(ValueError, 'group_normalized'):
            rl.policy_update(policy, rl.optimizer(policy, .05), scored, logits, 1., advantage='mean')
