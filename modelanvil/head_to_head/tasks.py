"""Benchmark tasks: pinned public data, a dev split carved from train, and a sealed test set.

A task never hands test labels to a contestant. ``test_items`` returns ids and texts only;
labels come out of ``answer_key`` and are read by the scorer alone.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_BANKING_BASE = 'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/'


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: str


@dataclass(frozen=True)
class TestItem:
    id: str
    text: str


@dataclass(frozen=True)
class TaskSpec:
    name: str
    title: str
    description: str
    license: str
    source: str
    files: dict  # role -> pinned https URL; sha256 pins live in pins.json

    def humanize(self, label):
        return label.replace('_', ' ')


BANKING77 = TaskSpec(
    name='banking77',
    title='Banking intent routing',
    description=('Route an online-banking customer message to exactly one of 77 intents. '
                 'Data: Banking77 (Casanueva et al., 2020), 10,003 training and 3,080 test messages.'),
    license='CC-BY-4.0',
    source='https://github.com/PolyAI-LDN/task-specific-datasets',
    files={
        'train': _BANKING_BASE + 'train.csv',
        'test': _BANKING_BASE + 'test.csv',
    },
)

TASKS = {BANKING77.name: BANKING77}


def _normal(text):
    return ' '.join(re.findall(r"[a-z0-9]+", text.lower()))


class Task:
    """A downloaded, verified task. ``cache`` holds the raw files so reruns are offline."""

    def __init__(self, spec: TaskSpec, cache: Path, pins: dict | None = None):
        self.spec = spec
        self.cache = Path(cache)
        self.pins = pins if pins is not None else load_pins().get(spec.name, {})
        self._rows = {role: self._load(role) for role in spec.files}

    def _fetch(self, role):
        url = self.spec.files[role]
        path = self.cache / self.spec.name / f'{role}.csv'
        if not path.exists():
            if os.environ.get('MODELANVIL_OFFLINE') == '1':
                raise SystemExit('This installation is offline (MODELANVIL_OFFLINE=1), so the test data cannot be downloaded.')
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - pinned https URL
                path.write_bytes(response.read())
        return path.read_bytes()

    def _load(self, role):
        raw = self._fetch(role)
        actual = hashlib.sha256(raw).hexdigest()
        expected = self.pins.get(role)
        if expected and expected != actual:
            raise ValueError(f'{self.spec.name} {role} data changed (sha256 {actual}, pinned {expected}).')
        rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
        return [Example(id=f'{role}-{i:05d}', text=row['text'].strip(), label=row['category'].strip())
                for i, row in enumerate(rows)]

    def fingerprints(self):
        return {role: hashlib.sha256(self._fetch(role)).hexdigest() for role in self.spec.files}

    @property
    def labels(self):
        return sorted({example.label for example in self._rows['train']})

    def split_train(self, dev_fraction=0.1, seed=0):
        """Stratified train/dev split of the training file. The test file is never used here."""
        rng = random.Random(seed)
        by_label = {}
        for example in self._rows['train']:
            by_label.setdefault(example.label, []).append(example)
        train, dev = [], []
        for label in sorted(by_label):
            group = by_label[label][:]
            rng.shuffle(group)
            cut = max(1, round(len(group) * dev_fraction))
            dev += group[:cut]
            train += group[cut:]
        rng.shuffle(train)
        return train, dev

    def train_examples(self):
        return list(self._rows['train'])

    def _split(self, split):
        if split == 'test':
            return self._rows['test']
        if split == 'dev':
            return self.split_train()[1]
        raise ValueError(f'Unknown split {split!r}.')

    def test_items(self, split='test'):
        """Sealed items (no labels). ``dev`` is the held-out part of the training file, for tuning prompts."""
        return [TestItem(id=example.id, text=example.text) for example in self._split(split)]

    def answer_key(self, split='test'):
        return {example.id: example.label for example in self._split(split)}

    def fingerprint(self, split):
        if split == 'test':
            return self.fingerprints()['test']
        return hashlib.sha256(json.dumps(sorted(self.answer_key('dev'))).encode()).hexdigest()

    def contamination(self):
        """Test messages whose normalized text also appears in the training file."""
        seen = {_normal(example.text) for example in self._rows['train']}
        return sorted(example.id for example in self._rows['test'] if _normal(example.text) in seen)


def load_pins():
    return json.loads(Path(__file__).with_name('pins.json').read_text())


def load_task(name, cache):
    if name not in TASKS:
        raise SystemExit(f'Unknown task {name!r}. Known tasks: {", ".join(sorted(TASKS))}.')
    return Task(TASKS[name], Path(cache))
