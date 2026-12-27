"""The array transformer must compute what the scalar reference computes."""
import random

from django.test import SimpleTestCase
import numpy as np

from modelanvil.runners.training.array_transformer import ArrayAdamW, ArrayTransformer
from modelanvil.runners.training.engine import pack_safetensors, unpack_safetensors
from modelanvil.runners.training.general_transformer import AdamW, GeneralTransformer

SHAPES = (
    {'vocab_size': 20, 'n_layer': 1, 'n_head': 1, 'n_embd': 4, 'context_window': 8},
    {'vocab_size': 24, 'n_layer': 2, 'n_head': 2, 'n_embd': 8, 'context_window': 12},
    {'vocab_size': 16, 'n_layer': 3, 'n_head': 4, 'n_embd': 8, 'context_window': 9},
)


class ArrayTransformerTests(SimpleTestCase):
    def pair(self, shape, seed=5):
        """The same weights in both implementations, scaled up so every nonlinearity matters."""
        scalar, arrays = GeneralTransformer(**shape, seed=seed), ArrayTransformer(**shape)
        rng = random.Random(seed)
        for parameter in scalar.parameters():
            parameter.data += rng.gauss(0.0, 0.4)
        arrays.import_tensors(scalar.export_tensors())
        return scalar, arrays

    def tokens(self, shape, count):
        rng = random.Random(count)
        # Few distinct tokens, so repeated embeddings have to accumulate their gradients.
        return [rng.randrange(0, 6) for _ in range(count)]

    def test_logits_loss_and_every_gradient_match_the_scalar_reference(self):
        for shape in SHAPES:
            for count in (2, shape['context_window']):
                with self.subTest(shape=shape, tokens=count):
                    scalar, arrays = self.pair(shape)
                    tokens = self.tokens(shape, count)
                    expected = [[value.data for value in row] for row in scalar.forward_logits(tokens)]
                    np.testing.assert_allclose(arrays.logits(tokens), expected, rtol=1e-11, atol=1e-12)
                    reference = scalar.loss(tokens)
                    reference.backward()
                    loss, gradients = arrays.loss_and_gradients(tokens)
                    self.assertAlmostEqual(loss, reference.data, places=12)
                    self.assertEqual(loss, arrays.loss(tokens))
                    self.assertEqual(set(gradients), set(scalar.tensors))
                    for name, matrix in scalar.tensors.items():
                        np.testing.assert_allclose(gradients[name], [[value.grad for value in row] for row in matrix],
                                                   rtol=1e-9, atol=1e-12, err_msg=name)

    def test_training_steps_and_stored_optimizer_state_match_the_scalar_reference(self):
        shape = SHAPES[1]
        scalar, arrays = self.pair(shape)
        reference = AdamW(scalar.parameters(), learning_rate=0.01, weight_decay=0.1)
        optimizer = ArrayAdamW(arrays, learning_rate=0.01, weight_decay=0.1)
        for step in range(4):
            tokens = self.tokens(shape, 6 + step)
            reference.zero_grad()
            scalar.loss(tokens).backward()
            reference.step()
            optimizer.step(arrays.loss_and_gradients(tokens)[1])
            # The runtime stores float32 weights at every step.
            for model in (scalar, arrays):
                model.import_tensors(unpack_safetensors(pack_safetensors(model.export_tensors())[0]))
        for name, (dimensions, values) in scalar.export_tensors().items():
            self.assertEqual(arrays.export_tensors()[name][0], dimensions)
            np.testing.assert_allclose(arrays.export_tensors()[name][1], values, rtol=1e-6, atol=1e-7, err_msg=name)
        state = optimizer.state()
        # Flat order is part of the checkpoint format: moments written by either side must load in the other.
        np.testing.assert_allclose(state['m'], reference._m, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(state['v'], reference._v, rtol=1e-6, atol=1e-9)
        self.assertEqual(state['t'], reference._t)

    def test_restored_optimizer_continues_exactly_and_rejects_other_shapes(self):
        shape = SHAPES[0]
        tokens = self.tokens(shape, 8)
        full, resumed = self.pair(shape)[1], self.pair(shape)[1]
        whole, first = ArrayAdamW(full), ArrayAdamW(resumed)
        for _ in range(2):
            whole.step(full.loss_and_gradients(tokens)[1])
            first.step(resumed.loss_and_gradients(tokens)[1])
        second = ArrayAdamW(resumed)
        second.load_state(first.state())
        whole.step(full.loss_and_gradients(tokens)[1])
        second.step(resumed.loss_and_gradients(tokens)[1])
        self.assertEqual(full.export_tensors(), resumed.export_tensors())
        self.assertEqual(whole.state(), second.state())
        with self.assertRaisesRegex(ValueError, 'moments'):
            second.load_state({'m': [0.0], 'v': [0.0], 't': 1})

    def test_later_tokens_never_change_earlier_logits(self):
        _, arrays = self.pair(SHAPES[1])
        np.testing.assert_allclose(arrays.logits([1, 2, 3, 4, 5])[:3], arrays.logits([1, 2, 3, 9, 8])[:3], rtol=1e-12)

    def test_bad_lengths_tensors_and_non_finite_math_are_refused(self):
        shape = SHAPES[0]
        scalar, arrays = self.pair(shape)
        for tokens in ([], [1] * 9):
            with self.assertRaisesRegex(ValueError, 'Sequence length'):
                arrays.logits(tokens)
        with self.assertRaisesRegex(ValueError, 'at least two'):
            arrays.loss([1])
        exported = scalar.export_tensors()
        with self.assertRaisesRegex(ValueError, 'missing'):
            arrays.import_tensors({k: v for k, v in exported.items() if k != 'lm_head.weight'})
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            arrays.import_tensors({**exported, 'lm_head.weight': ([1, 1], [0.0])})
        arrays.tensors['lm_head.weight'][:] = 1e308
        with self.assertRaises(ArithmeticError):
            arrays.loss([1, 2, 3])
