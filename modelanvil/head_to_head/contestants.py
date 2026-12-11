"""Contestants answer sealed test items. None of them ever sees a test label.

- ``SpecialistContestant``: a small model trained on the task's training file (see specialist.py).
- ``AnthropicContestant``: a large model behind the Anthropic Messages API, prompted with every label
  and worked examples from the training file (a fair, well-written prompt, with prompt caching).
- ``ChatCompletionsContestant``: any OpenAI-compatible ``/chat/completions`` endpoint, including a
  model served by ModelAnvil itself, with the same prompt.
- ``ClaudeCliContestant``: a large model through the Claude Code command line (``claude -p``), so a
  machine signed in to Claude Code can run the large side without an API key. Same prompt, no tools.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from modelanvil.runners.task_metrics import predicted_label


@dataclass
class Prediction:
    id: str
    label: str | None
    raw: str = ''
    latency_s: float = 0.0
    usage: dict = field(default_factory=dict)
    error: str | None = None


def few_shot_examples(task, per_label=2, seed=0):
    """``per_label`` training examples per label, fixed by seed. Never drawn from the test file."""
    rng = random.Random(seed)
    by_label = {}
    for example in task.train_examples():
        by_label.setdefault(example.label, []).append(example)
    chosen = []
    for label in sorted(by_label):
        chosen += rng.sample(by_label[label], min(per_label, len(by_label[label])))
    rng.shuffle(chosen)
    return chosen


def build_prompt(task, per_label=2, seed=0):
    labels = task.labels
    lines = [
        f'You are an expert classifier for this task: {task.spec.description}',
        '',
        f'There are {len(labels)} intents. Answer with exactly one intent name from this list, copied exactly, '
        'and nothing else:',
        *(f'- {label}' for label in labels),
        '',
        'Labelled examples from the training data:',
    ]
    for example in few_shot_examples(task, per_label=per_label, seed=seed):
        lines.append(f'Message: {example.text}\nIntent: {example.label}')
    lines += ['', 'Reply with the intent name only.']
    return '\n'.join(lines)


def parse_label(text, labels):
    """Map a model reply to a label: exact name first, then the shared free-text matcher."""
    reply = (text or '').strip().strip('`"\' .')
    first = reply.splitlines()[0].strip().strip('`"\' .') if reply else ''
    exact = {label.lower(): label for label in labels}
    for candidate in (reply, first, first.removeprefix('Intent:').strip()):
        if candidate.lower() in exact:
            return exact[candidate.lower()]
    human = {label.replace('_', ' '): label for label in labels}
    guess = predicted_label(re.sub(r'_', ' ', reply), list(human))
    return human.get(guess)


class _HttpContestant:
    max_attempts = 6

    def __init__(self, task, *, model, concurrency=8, per_label=2, seed=0, max_tokens=24):
        self.task = task
        self.model = model
        self.concurrency = concurrency
        self.max_tokens = max_tokens
        self.system = build_prompt(task, per_label=per_label, seed=seed)
        self.labels = task.labels

    def _post(self, url, headers, body):
        data = json.dumps(body).encode()
        for attempt in range(self.max_attempts):
            request = urllib.request.Request(url, data=data, headers={'content-type': 'application/json', **headers})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - configured endpoint
                    return json.loads(response.read())
            except urllib.error.HTTPError as exc:
                if exc.code not in (408, 409, 429, 500, 502, 503, 504, 529) or attempt == self.max_attempts - 1:
                    raise RuntimeError(f'HTTP {exc.code}: {exc.read()[:300]!r}') from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == self.max_attempts - 1:
                    raise
            time.sleep(min(60, 2 ** attempt + random.random()))
        raise RuntimeError('unreachable')

    def _one(self, item):
        started = time.perf_counter()
        try:
            text, usage = self._ask(item.text)
        except Exception as exc:  # noqa: BLE001 - a failed call counts as a wrong answer, and is reported
            return Prediction(id=item.id, label=None, latency_s=time.perf_counter() - started, error=str(exc)[:300])
        return Prediction(id=item.id, label=parse_label(text, self.labels), raw=text[:200],
                          latency_s=time.perf_counter() - started, usage=usage)

    def predict(self, items):
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(self._one, items))


class AnthropicContestant(_HttpContestant):
    kind = 'anthropic'
    url = 'https://api.anthropic.com/v1/messages'

    def __init__(self, task, *, api_key=None, **kwargs):
        super().__init__(task, **kwargs)
        self.api_key = api_key or os.environ.get('ANTHROPIC_API_KEY')
        if not self.api_key:
            raise SystemExit('Set ANTHROPIC_API_KEY to run the large-model side.')

    def _ask(self, text):
        body = {'model': self.model, 'max_tokens': self.max_tokens, 'temperature': 0,
                'system': [{'type': 'text', 'text': self.system, 'cache_control': {'type': 'ephemeral'}}],
                'messages': [{'role': 'user', 'content': f'Message: {text}\nIntent:'}]}
        out = self._post(self.url, {'x-api-key': self.api_key, 'anthropic-version': '2023-06-01'}, body)
        reply = ''.join(part.get('text', '') for part in out.get('content', []) if part.get('type') == 'text')
        usage = out.get('usage', {})
        return reply, {'input_tokens': usage.get('input_tokens', 0), 'output_tokens': usage.get('output_tokens', 0),
                       'cache_read_tokens': usage.get('cache_read_input_tokens', 0) or 0,
                       'cache_write_tokens': usage.get('cache_creation_input_tokens', 0) or 0}


class ChatCompletionsContestant(_HttpContestant):
    kind = 'chat-completions'

    def __init__(self, task, *, endpoint, api_key=None, **kwargs):
        super().__init__(task, **kwargs)
        if not endpoint.endswith('/chat/completions'):
            raise SystemExit('The endpoint must end with /chat/completions.')
        self.endpoint = endpoint
        self.api_key = api_key or os.environ.get('HEAD_TO_HEAD_API_KEY', '')

    def _ask(self, text):
        body = {'model': self.model, 'max_tokens': self.max_tokens, 'temperature': 0,
                'messages': [{'role': 'system', 'content': self.system},
                             {'role': 'user', 'content': f'Message: {text}\nIntent:'}]}
        headers = {'authorization': f'Bearer {self.api_key}'} if self.api_key else {}
        out = self._post(self.endpoint, headers, body)
        usage = out.get('usage') or {}
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
        return out['choices'][0]['message'].get('content') or '', {
            'input_tokens': usage.get('prompt_tokens', 0) - cached, 'output_tokens': usage.get('completion_tokens', 0),
            'cache_read_tokens': cached, 'cache_write_tokens': 0}


class ClaudeCliContestant(_HttpContestant):
    """Runs ``claude -p`` once per message with the shared system prompt and every tool turned off.

    The reply's JSON carries the token usage and the cost Claude Code reports, which the scorer keeps.
    Latency includes starting the command, so it overstates the model's own response time.
    """
    kind = 'claude-cli'

    def __init__(self, task, *, executable='claude', timeout=180, **kwargs):
        super().__init__(task, **kwargs)
        self.executable = shutil.which(executable) or executable
        self.timeout = timeout
        # An empty working folder, so no project instructions (CLAUDE.md) leak into the prompt.
        self.workdir = tempfile.mkdtemp(prefix='head-to-head-')

    def command(self):
        command = [self.executable, '-p', '--output-format', 'json', '--system-prompt', self.system,
                   '--tools', '', '--strict-mcp-config', '--no-session-persistence']
        if self.model:
            command += ['--model', self.model]
        return command

    def _ask(self, text):
        for attempt in range(3):
            done = subprocess.run(self.command(), input=f'Message: {text}\nIntent:', capture_output=True,  # noqa: S603
                                  cwd=self.workdir, text=True, timeout=self.timeout, check=False)
            try:
                out = json.loads(done.stdout)
            except ValueError:
                out = None
            if done.returncode == 0 and out and not out.get('is_error'):
                break
            if attempt == 2:
                detail = (out or {}).get('result') or done.stderr or done.stdout
                raise RuntimeError(f'claude exited {done.returncode}: {str(detail)[:300]}')
            time.sleep(5 * (attempt + 1))
        usage = out.get('usage') or {}
        return out.get('result') or '', {
            'input_tokens': usage.get('input_tokens', 0), 'output_tokens': usage.get('output_tokens', 0),
            'cache_read_tokens': usage.get('cache_read_input_tokens', 0) or 0,
            'cache_write_tokens': usage.get('cache_creation_input_tokens', 0) or 0,
            'reported_cost_usd': out.get('total_cost_usd')}


class SpecialistContestant:
    kind = 'specialist'

    def __init__(self, model):
        self.model = model

    def predict(self, items):
        predictions = []
        for item in items:
            started = time.perf_counter()
            label = self.model.predict_one(item.text)
            predictions.append(Prediction(id=item.id, label=label, raw=label, latency_s=time.perf_counter() - started))
        return predictions
