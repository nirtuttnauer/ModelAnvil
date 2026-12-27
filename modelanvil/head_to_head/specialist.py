"""The small side: a compact intent specialist trained from scratch on the task's training file.

Architecture: hashed word, word-pair and character n-gram features -> mean-pooled embedding bag ->
dropout -> linear layer over the labels. It trains in a few minutes on a laptop CPU and answers in
well under a millisecond. Model selection uses a dev split carved from the training file; the test
file is never read here.

Round 1 trains from scratch because the benchmark container cannot download pretrained weights.
A pretrained 100M-500M base fine-tuned in ModelAnvil is the next contestant (see the write-up).
Needs torch (requirements.gpu.txt or a CPU wheel).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class SpecialistConfig:
    buckets: int = 1 << 18
    dim: int = 96
    dropout: float = 0.3
    lr: float = 0.01
    batch_size: int = 32
    max_epochs: int = 40
    patience: int = 5
    label_smoothing: float = 0.1
    seed: int = 0
    refit_on_dev: bool = True


_WORD = re.compile(r"[a-z0-9']+|[^\sa-z0-9]")


def features(text, buckets):
    text = text.lower()
    words = _WORD.findall(text)
    grams = [f'w:{w}' for w in words] + [f'b:{a} {b}' for a, b in zip(words, words[1:], strict=False)]
    padded = f' {text} '
    for n in (3, 4, 5):
        grams += [f'c:{padded[i:i + n]}' for i in range(len(padded) - n + 1)]
    return [zlib.crc32(gram.encode()) % buckets for gram in grams] or [0]


def _torch():
    try:
        import torch
    except ImportError:  # pragma: no cover - exercised only without torch
        raise SystemExit('The specialist needs torch. Install a CPU wheel: pip install torch') from None
    return torch


def _network(torch, config, n_labels):
    nn = torch.nn

    class Bag(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.EmbeddingBag(config.buckets, config.dim, mode='mean', sparse=True)
            self.dropout = nn.Dropout(config.dropout)
            self.head = nn.Linear(config.dim, n_labels)
            nn.init.uniform_(self.embedding.weight, -0.05, 0.05)

        def forward(self, ids, offsets):
            return self.head(self.dropout(self.embedding(ids, offsets)))

    return Bag()


class Specialist:
    def __init__(self, labels, config, network, torch):
        self.labels = list(labels)
        self.config = config
        self.network = network
        self.torch = torch
        self.history = []

    @property
    def parameters(self):
        return sum(p.numel() for p in self.network.parameters())

    def _batch(self, texts):
        ids, offsets = [], []
        for text in texts:
            offsets.append(len(ids))
            ids += features(text, self.config.buckets)
        return self.torch.tensor(ids), self.torch.tensor(offsets)

    def predict(self, texts):
        self.network.eval()
        with self.torch.no_grad():
            return [self.labels[i] for i in self.network(*self._batch(texts)).argmax(1).tolist()]

    def predict_one(self, text):
        return self.predict([text])[0]

    def accuracy(self, examples):
        guesses = self.predict([e.text for e in examples])
        return sum(g == e.label for g, e in zip(guesses, examples, strict=False)) / len(examples)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.torch.save(self.network.state_dict(), directory / 'specialist.pt')
        meta = {'labels': self.labels, 'config': asdict(self.config), 'parameters': self.parameters,
                'history': self.history}
        (directory / 'specialist.json').write_text(json.dumps(meta, indent=2))
        digest = hashlib.sha256((directory / 'specialist.pt').read_bytes()).hexdigest()
        return {'path': str(directory / 'specialist.pt'), 'sha256': digest,
                'bytes': (directory / 'specialist.pt').stat().st_size}

    @classmethod
    def load(cls, directory):
        torch = _torch()
        directory = Path(directory)
        meta = json.loads((directory / 'specialist.json').read_text())
        config = SpecialistConfig(**meta['config'])
        network = _network(torch, config, len(meta['labels']))
        network.load_state_dict(torch.load(directory / 'specialist.pt', weights_only=True))
        model = cls(meta['labels'], config, network, torch)
        model.history = meta.get('history', [])
        return model


def _fit(torch, labels, train, config, epochs, dev=None, log=print):
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    index = {label: i for i, label in enumerate(labels)}
    network = _network(torch, config, len(labels))
    model = Specialist(labels, config, network, torch)
    sparse = torch.optim.SparseAdam(list(network.embedding.parameters()), lr=config.lr)
    dense = torch.optim.Adam(list(network.head.parameters()), lr=config.lr / 10)
    feats = [features(e.text, config.buckets) for e in train]
    targets = [index[e.label] for e in train]
    order = list(range(len(train)))
    best, best_state, best_epoch, stale = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        network.train()
        rng.shuffle(order)
        started = time.perf_counter()
        for start in range(0, len(order), config.batch_size):
            chunk = order[start:start + config.batch_size]
            ids, offsets = [], []
            for i in chunk:
                offsets.append(len(ids))
                ids += feats[i]
            logits = network(torch.tensor(ids), torch.tensor(offsets))
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([targets[i] for i in chunk]),
                                                     label_smoothing=config.label_smoothing)
            sparse.zero_grad(); dense.zero_grad()
            loss.backward()
            sparse.step(); dense.step()
        if dev is None:
            continue
        score = model.accuracy(dev)
        model.history.append({'epoch': epoch, 'dev_accuracy': round(score, 4),
                              'seconds': round(time.perf_counter() - started, 1)})
        log(f'  epoch {epoch}: dev accuracy {score:.4f}')
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            best_state = {k: v.clone() for k, v in network.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is not None:
        network.load_state_dict(best_state)
    return model, best_epoch, best


def train_specialist(task, config=None, log=print):
    """Train on the training file only: pick the epoch count on a dev split, then optionally refit."""
    torch = _torch()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    config = config or SpecialistConfig()
    train, dev = task.split_train(seed=config.seed)
    labels = task.labels
    log(f'Training the specialist on {len(train)} messages, choosing epochs on {len(dev)} dev messages.')
    model, best_epoch, best = _fit(torch, labels, train, config, config.max_epochs, dev=dev, log=log)
    history = model.history
    if config.refit_on_dev:
        log(f'Refitting on all {len(train) + len(dev)} training messages for {best_epoch} epochs.')
        model, _, _ = _fit(torch, labels, train + dev, config, best_epoch, log=log)
    model.history = history + [{'selected_epochs': best_epoch, 'dev_accuracy': round(best, 4),
                                'refit_on_dev': config.refit_on_dev}]
    return model
