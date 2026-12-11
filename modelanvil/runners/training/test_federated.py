"""Merging LoRA adapters trained on different computers (experimental federated adapters)."""
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from django.test import SimpleTestCase

from modelanvil.runners.training.scale import federated

TORCH = all(find_spec(name) for name in ('torch', 'safetensors'))
MODULES = ('base_model.model.layers.0.q_proj', 'base_model.model.layers.1.v_proj')


def write_adapter(directory, seed, *, rank=4, alpha=8, rslora=False, modules=MODULES, targets=('q_proj', 'v_proj')):
    import torch
    from safetensors.torch import save_file
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for prefix in modules:
        tensors[f'{prefix}.lora_A.weight'] = torch.randn(rank, 24, generator=generator)
        tensors[f'{prefix}.lora_B.weight'] = torch.randn(16, rank, generator=generator)
    directory = Path(directory)
    directory.mkdir(parents=True)
    save_file(tensors, str(directory / federated.ADAPTER_WEIGHTS))
    (directory / federated.ADAPTER_CONFIG).write_text(json.dumps({
        'peft_type': 'LORA', 'r': rank, 'lora_alpha': alpha, 'use_rslora': rslora, 'target_modules': list(targets),
        'base_model_name_or_path': 'model'}))
    return directory


@unittest.skipUnless(TORCH, 'Needs torch and safetensors (requirements.gpu.txt).')
class MergeTests(SimpleTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def adapters(self, count=3, **options):
        return [write_adapter(self.root / f'in-{k}', seed=k, **options) for k in range(count)]

    def wanted(self, directories, weights, prefix):
        total = sum(weights)
        return sum(w / total * federated.delta(d, prefix) for d, w in zip(directories, weights))

    def test_exact_merge_is_the_weighted_average_of_the_weight_changes(self):
        import torch
        for rslora in (False, True):
            directories = [write_adapter(self.root / f'{rslora}-{k}', seed=k, rslora=rslora) for k in range(3)]
            weights = [100, 300, 50]
            out = self.root / f'exact-{rslora}'
            summary = federated.merge(directories, weights, out, method='exact')
            self.assertEqual(summary['rank'], 12)
            for prefix in MODULES:
                torch.testing.assert_close(federated.delta(out, prefix), self.wanted(directories, weights, prefix), rtol=1e-5, atol=1e-5)

    def test_svd_merge_keeps_the_rank_and_is_the_best_approximation_at_that_rank(self):
        import torch
        directories, weights = self.adapters(), [1, 2, 3]
        federated.merge(directories, weights, self.root / 'svd', method='svd')
        federated.merge(directories, weights, self.root / 'avg', method='fedavg')
        config = json.loads((self.root / 'svd' / federated.ADAPTER_CONFIG).read_text())
        self.assertEqual((config['r'], config['lora_alpha']), (4, 8))
        for prefix in MODULES:
            target = self.wanted(directories, weights, prefix)
            u, s, vh = torch.linalg.svd(target)
            best = (u[:, :4] * s[:4]) @ vh[:4]
            torch.testing.assert_close(federated.delta(self.root / 'svd', prefix), best, rtol=1e-4, atol=1e-4)
            svd_error = torch.linalg.norm(federated.delta(self.root / 'svd', prefix) - target)
            avg_error = torch.linalg.norm(federated.delta(self.root / 'avg', prefix) - target)
            self.assertLess(svd_error, avg_error)

    def test_merging_identical_adapters_changes_nothing(self):
        import torch
        same = [write_adapter(self.root / f'same-{k}', seed=5) for k in range(3)]
        for method in federated.METHODS:
            federated.merge(same, [1, 1, 1], self.root / method, method=method)
            for prefix in MODULES:
                torch.testing.assert_close(federated.delta(self.root / method, prefix), federated.delta(same[0], prefix), rtol=1e-4, atol=1e-4)

    def test_fedavg_averages_each_matrix_by_share_size(self):
        import torch
        from safetensors.torch import load_file
        directories = self.adapters(2)
        federated.merge(directories, [1, 3], self.root / 'avg', method='fedavg')
        merged = load_file(str(self.root / 'avg' / federated.ADAPTER_WEIGHTS))
        first, second = (load_file(str(d / federated.ADAPTER_WEIGHTS)) for d in directories)
        for key in merged:
            torch.testing.assert_close(merged[key], 0.25 * first[key] + 0.75 * second[key])

    def test_refuses_adapters_that_do_not_fit_together(self):
        base = write_adapter(self.root / 'base', seed=0)
        with self.assertRaisesMessage(ValueError, 'differ in r'):
            federated.merge([base, write_adapter(self.root / 'r8', seed=1, rank=8)], [1, 1], self.root / 'x')
        with self.assertRaisesMessage(ValueError, 'different modules'):
            federated.merge([base, write_adapter(self.root / 'few', seed=1, modules=MODULES[:1])], [1, 1], self.root / 'x')
        reordered = write_adapter(self.root / 'reordered', seed=1, targets=('v_proj', 'q_proj'))
        federated.merge([base, reordered], [1, 1], self.root / 'ok')  # target order does not matter
        with self.assertRaisesMessage(ValueError, 'Unknown merge method'):
            federated.merge([base], [1], self.root / 'x', method='median')
        with self.assertRaisesMessage(ValueError, 'positive'):
            federated.merge([base, reordered], [0, 0], self.root / 'x')
