"""NumPy execution of the general decoder-only transformer.

Same architecture, tensor names, float64 arithmetic and AdamW update as
:mod:`modelanvil.runners.training.general_transformer`, computed on whole arrays with a
hand-derived backward pass. The scalar module allocates several hundred thousand graph
nodes for each 32-token loss, and Python's cyclic garbage collector rescans them again and
again; it stays in the repository as the oracle that ``test_array_transformer`` checks
these gradients against.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

_GELU = math.sqrt(2.0 / math.pi)
_CUBIC = 0.044715
_NORM_EPS = 1e-5


def _checked():
    """Raise on overflow or invalid values, as scalar ``math`` does, instead of training on them."""
    return np.errstate(over='raise', divide='raise', invalid='raise')


def _softmax(scores):
    exps = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def _layer_norm(x, gamma, beta):
    centered = x - x.mean(axis=-1, keepdims=True)
    inverse = ((centered ** 2).mean(axis=-1, keepdims=True) + _NORM_EPS) ** -0.5
    return centered * inverse * gamma[:, 0] + beta[:, 0], (centered, inverse)


def _layer_norm_backward(grad, cache, gamma):
    """Return gradients for the input, gamma and beta."""
    centered, inverse = cache
    scaled = grad * gamma[:, 0]
    dx = (inverse * (scaled - scaled.mean(axis=-1, keepdims=True))
          - inverse ** 3 * centered * (scaled * centered).mean(axis=-1, keepdims=True))
    return dx, (grad * centered * inverse).sum(axis=0)[:, None], grad.sum(axis=0)[:, None]


class ArrayTransformer:
    """Trainable transformer whose tensors are float64 arrays keyed by checkpoint name."""

    def __init__(self, *, vocab_size: int, n_layer: int, n_head: int, n_embd: int, context_window: int) -> None:
        if n_embd % n_head != 0:
            raise ValueError('n_embd must be divisible by n_head.')
        self.vocab_size, self.n_layer, self.n_head = vocab_size, n_layer, n_head
        self.n_embd, self.context_window = n_embd, context_window
        # Insertion order is the flat parameter order of stored optimizer moments; it must not change.
        shapes = {'transformer.wte.weight': (vocab_size, n_embd), 'transformer.wpe.weight': (context_window, n_embd)}
        for layer in range(n_layer):
            prefix = f'transformer.layers.{layer}'
            shapes[f'{prefix}.attn_ln.weight'] = shapes[f'{prefix}.attn_ln.bias'] = (n_embd, 1)
            for projection in 'qkvo':
                shapes[f'{prefix}.attn.{projection}.weight'] = (n_embd, n_embd)
            shapes[f'{prefix}.mlp_ln.weight'] = shapes[f'{prefix}.mlp_ln.bias'] = (n_embd, 1)
            shapes[f'{prefix}.mlp.fc1.weight'] = (n_embd, 4 * n_embd)
            shapes[f'{prefix}.mlp.fc2.weight'] = (4 * n_embd, n_embd)
        shapes['transformer.ln_f.weight'] = shapes['transformer.ln_f.bias'] = (n_embd, 1)
        shapes['lm_head.weight'] = (n_embd, vocab_size)
        self.tensors = {name: np.zeros(shape) for name, shape in shapes.items()}

    # -- forward ------------------------------------------------------------
    def _forward(self, tokens: Sequence[int]):
        if not len(tokens) or len(tokens) > self.context_window:
            raise ValueError(f'Sequence length must be within 1 and {self.context_window} tokens.')
        t, count, head_size = self.tensors, len(tokens), self.n_embd // self.n_head
        split = lambda m: m.reshape(count, self.n_head, head_size).transpose(1, 0, 2)
        future = np.triu(np.ones((count, count), dtype=bool), 1)
        x, caches = t['transformer.wte.weight'][list(tokens)] + t['transformer.wpe.weight'][:count], []
        for layer in range(self.n_layer):
            p = f'transformer.layers.{layer}'
            normed, attn_norm = _layer_norm(x, t[f'{p}.attn_ln.weight'], t[f'{p}.attn_ln.bias'])
            q, k, v = (split(normed @ t[f'{p}.attn.{name}.weight']) for name in 'qkv')
            weights = _softmax(np.where(future, -np.inf, q @ k.transpose(0, 2, 1) * (1.0 / math.sqrt(head_size))))
            joined = (weights @ v).transpose(1, 0, 2).reshape(count, self.n_embd)
            x = x + joined @ t[f'{p}.attn.o.weight']
            normed2, mlp_norm = _layer_norm(x, t[f'{p}.mlp_ln.weight'], t[f'{p}.mlp_ln.bias'])
            hidden = normed2 @ t[f'{p}.mlp.fc1.weight']
            curve = np.tanh(_GELU * (hidden + _CUBIC * hidden ** 3))
            activated = 0.5 * hidden * (1.0 + curve)
            x = x + activated @ t[f'{p}.mlp.fc2.weight']
            caches.append((normed, attn_norm, q, k, v, weights, joined, normed2, mlp_norm, hidden, curve, activated))
        final, final_norm = _layer_norm(x, t['transformer.ln_f.weight'], t['transformer.ln_f.bias'])
        return final @ t['lm_head.weight'], (caches, final, final_norm)

    def logits(self, tokens: Sequence[int]) -> np.ndarray:
        """Return a (tokens, vocabulary) array."""
        with _checked():
            return self._forward(tokens)[0]

    @staticmethod
    def _cross_entropy(logits, tokens):
        probabilities = _softmax(logits[:-1])
        picked = probabilities[np.arange(len(tokens) - 1), list(tokens[1:])]
        return float(-np.log(picked).mean()), probabilities

    def loss(self, tokens: Sequence[int]) -> float:
        if len(tokens) < 2:
            raise ValueError('Training loss requires at least two tokens.')
        with _checked():
            return self._cross_entropy(self._forward(tokens)[0], tokens)[0]

    # -- backward -----------------------------------------------------------
    def loss_and_gradients(self, tokens: Sequence[int]) -> tuple[float, dict[str, np.ndarray]]:
        """Mean next-token loss and its exact gradient for every tensor."""
        if len(tokens) < 2:
            raise ValueError('Training loss requires at least two tokens.')
        with _checked():
            return self._loss_and_gradients(tokens)

    def _loss_and_gradients(self, tokens):
        t, count, head_size = self.tensors, len(tokens), self.n_embd // self.n_head
        logits, (caches, final, final_norm) = self._forward(tokens)
        loss, probabilities = self._cross_entropy(logits, tokens)
        grads: dict[str, np.ndarray] = {}
        join = lambda m: m.transpose(1, 0, 2).reshape(count, self.n_embd)

        def norm_backward(grad, cache, name):
            dx, grads[f'{name}.weight'], grads[f'{name}.bias'] = _layer_norm_backward(grad, cache, t[f'{name}.weight'])
            return dx

        d_logits = np.zeros_like(logits)
        d_logits[:-1] = probabilities
        d_logits[np.arange(count - 1), list(tokens[1:])] -= 1.0
        d_logits /= count - 1
        grads['lm_head.weight'] = final.T @ d_logits
        dx = norm_backward(d_logits @ t['lm_head.weight'].T, final_norm, 'transformer.ln_f')
        for layer in reversed(range(self.n_layer)):
            p = f'transformer.layers.{layer}'
            normed, attn_norm, q, k, v, weights, joined, normed2, mlp_norm, hidden, curve, activated = caches[layer]
            grads[f'{p}.mlp.fc2.weight'] = activated.T @ dx
            slope = 0.5 * (1.0 + curve) + 0.5 * hidden * (1.0 - curve ** 2) * _GELU * (1.0 + 3.0 * _CUBIC * hidden ** 2)
            d_hidden = (dx @ t[f'{p}.mlp.fc2.weight'].T) * slope
            grads[f'{p}.mlp.fc1.weight'] = normed2.T @ d_hidden
            dx = dx + norm_backward(d_hidden @ t[f'{p}.mlp.fc1.weight'].T, mlp_norm, f'{p}.mlp_ln')

            grads[f'{p}.attn.o.weight'] = joined.T @ dx
            d_heads = (dx @ t[f'{p}.attn.o.weight'].T).reshape(count, self.n_head, head_size).transpose(1, 0, 2)
            d_weights = d_heads @ v.transpose(0, 2, 1)
            d_scores = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True)) / math.sqrt(head_size)
            d_normed = np.zeros_like(normed)
            for name, grad in (('q', d_scores @ k), ('k', d_scores.transpose(0, 2, 1) @ q),
                               ('v', weights.transpose(0, 2, 1) @ d_heads)):
                grad = join(grad)
                grads[f'{p}.attn.{name}.weight'] = normed.T @ grad
                d_normed += grad @ t[f'{p}.attn.{name}.weight'].T
            dx = dx + norm_backward(d_normed, attn_norm, f'{p}.attn_ln')
        grads['transformer.wpe.weight'] = np.zeros_like(t['transformer.wpe.weight'])
        grads['transformer.wpe.weight'][:count] = dx
        grads['transformer.wte.weight'] = np.zeros_like(t['transformer.wte.weight'])
        np.add.at(grads['transformer.wte.weight'], list(tokens), dx)
        return loss, grads

    def parameter_count(self) -> int:
        return sum(value.size for value in self.tensors.values())

    # -- checkpoint codec ---------------------------------------------------
    def export_tensors(self) -> dict[str, tuple[list[int], list[float]]]:
        return {name: (list(value.shape), value.ravel().tolist()) for name, value in self.tensors.items()}

    def import_tensors(self, exported: dict[str, tuple[list[int], list[float]]]) -> None:
        missing = set(self.tensors) - set(exported)
        if missing:
            raise ValueError(f'Checkpoint is missing tensors: {sorted(missing)[:3]}.')
        for name, (shape, flat) in exported.items():
            if name not in self.tensors:
                raise ValueError(f'Checkpoint contains an unexpected tensor {name!r}.')
            expected = self.tensors[name].shape
            if tuple(shape) != expected or len(flat) != math.prod(expected):
                raise ValueError(f'Checkpoint shape mismatch for {name!r}.')
            self.tensors[name] = np.array(flat, dtype=np.float64).reshape(expected)


class ArrayAdamW:
    """Adam with decoupled weight decay; its moments are stored flat, in tensor order."""

    def __init__(self, model: ArrayTransformer, *, learning_rate: float = 1e-2, beta1: float = 0.9,
                 beta2: float = 0.999, epsilon: float = 1e-8, weight_decay: float = 0.0) -> None:
        self.model, self.learning_rate = model, learning_rate
        self.beta1, self.beta2, self.epsilon, self.weight_decay = beta1, beta2, epsilon, weight_decay
        size = model.parameter_count()
        self._m, self._v, self._t = np.zeros(size), np.zeros(size), 0

    def step(self, gradients: dict[str, np.ndarray]) -> None:
        self._t += 1
        tensors = self.model.tensors
        gradient = np.concatenate([gradients[name].ravel() for name in tensors])
        with _checked():
            self._m = self.beta1 * self._m + (1.0 - self.beta1) * gradient
            self._v = self.beta2 * self._v + (1.0 - self.beta2) * gradient * gradient
            update = (self._m / (1.0 - self.beta1 ** self._t)
                      / (np.sqrt(self._v / (1.0 - self.beta2 ** self._t)) + self.epsilon))
            if self.weight_decay:
                update = update + self.weight_decay * np.concatenate([value.ravel() for value in tensors.values()])
            offset = 0
            for name, value in tensors.items():
                tensors[name] = value - self.learning_rate * update[offset:offset + value.size].reshape(value.shape)
                offset += value.size

    def state(self) -> dict[str, Any]:
        """JSON-ready moments, in the layout every existing checkpoint uses."""
        return {'m': self._m.tolist(), 'v': self._v.tolist(), 't': self._t}

    def load_state(self, state: dict[str, Any]) -> None:
        m, v = np.array(state['m'], dtype=np.float64), np.array(state['v'], dtype=np.float64)
        if m.shape != self._m.shape or v.shape != self._v.shape:
            raise ValueError('Optimizer moments do not match the model parameters.')
        self._m, self._v, self._t = m, v, state['t']
