"""How a build calls the API and asks models: always with its own key, so roles, limits, budgets and audit all apply."""
from __future__ import annotations

import itertools
import math
import re
import time
import zlib
from datetime import timedelta

from django.utils import timezone

from modelanvil.builds import sent
from modelanvil.builds.progress import Paused, StepError

# A connected provider that times out or rate-limits is asked again after these waits before the build gives up.
RETRY_SECONDS = (2, 15, 60)
# The wall clock running this much ahead of the time a question took means the computer slept while it was asked.
SLEPT = timedelta(seconds=60)
# Refusals that say the GPU can't hold or run the model, so the CPU is worth trying. Anything else would fail there too.
GPU_REFUSED = re.compile(r'could not load or generate|memory|non-finite|\bGPU\b|\bMPS\b|\bCUDA\b|\bdevice\b', re.I)
ON_CPU = ' The GPU could not run it, so it runs on the CPU, which is slower.'


def is_busy(exc):
    """Whether a refused call only means the device or the model slot is taken right now (device_admission, inference)."""
    return 'is busy' in f'{exc.message} {exc.details or ""}'


def said(exc):
    """The server's own sentence from a refused call, without the codes around it."""
    error = exc.details.get('error') if isinstance(exc.details, dict) else None
    details = error.get('details') if isinstance(error, dict) else None
    sentences = [str(item['message']) for item in details if isinstance(item, dict) and item.get('message')] if isinstance(details, list) else []
    return ' '.join(sentences) or exc.message


class _Outer:
    """The pieces of a request the dispatcher copies onto each in-process call."""
    scheme = 'http'

    def __init__(self, host):
        self._host = host or 'localhost'
        self.META = {'REMOTE_ADDR': '127.0.0.1'}

    def get_host(self):
        return self._host


def context_for(build):
    from modelanvil.agent_access.dispatch import Dispatcher
    from modelanvil.agent_access.tools import Context
    if not build.agent_key_id:
        raise StepError('This build has no credentials. Start it again.')
    dispatcher = Dispatcher(_Outer(build.host), agent_key_id=build.agent_key_id, project_id=build.project_id)
    return Context(dispatcher=dispatcher, project_id=str(build.project_id))


def gpu_for(ctx, *models):
    """The GPU every one of these models can chat on, or None for the default device (CPU, or the provider's own)."""
    from modelanvil.agent_access.tools import rows
    devices = {str(m.get('id')): m.get('devices') or [] for m in rows(ctx.ok('GET', '/inference/models/', 'Listing chat models'))}
    shared = [d for d in devices.get(models[0], []) if d == 'mps:0' or d.startswith('cuda:')]
    return next((d for d in shared if all(d in devices.get(m, []) for m in models)), None)


def chat_with(ctx, model, seed=None, place=None, beat=lambda: None, timings=None):
    """A ``chat(messages, max_tokens, temperature)`` for the teacher and the blind test.

    Local models sample with a fixed seed unless told otherwise, so the same prompt at temperature 0.7 returns the
    same text every time and a rewrite repeats the rejected message. With ``seed`` set, every sampled call gets the
    next seed (still reproducible for a build); greedy calls (temperature 0) need none.

    ``place`` is ``{'device': ...}``. When the GPU refuses the model (usually memory) the call moves to the CPU, and
    so does every later call sharing that ``place``; ``place['moved']`` then says so. Other failures are tried once more.
    ``beat`` is called before each question to renew the build's claim. ``timings`` collects the seconds each answer took,
    without waits or failed tries.
    """
    from modelanvil.agent_access.tools import ToolError, _chat
    calls = itertools.count()
    place = {'device': None} if place is None else place

    def ask(messages, max_tokens, temperature, sample_seed):
        waits, again, asked = iter(RETRY_SECONDS), True, False
        while True:
            beat()
            started, asked_at = time.monotonic(), timezone.now()
            try:
                with sent.asking_again(asked):
                    asked = True
                    answer = _chat(ctx, model, messages, max_tokens, temperature, seed=sample_seed, device=place['device'])
                if timings is not None:
                    timings.append(time.monotonic() - started)
                return answer
            except ToolError as exc:
                if is_busy(exc):
                    raise Paused from None
                if timezone.now() - asked_at > timedelta(seconds=time.monotonic() - started) + SLEPT:
                    continue  # the computer slept in the middle of this question, which cuts connections and runs out every time limit
                if place['device']:
                    if GPU_REFUSED.search(f'{exc.message} {exc.details or ""}'):
                        place.update(device=None, moved=True)
                        continue
                    if again:
                        again = False
                        time.sleep(RETRY_SECONDS[0])
                        continue
                wait = next(waits, None) if 'External ' in exc.message else None
                if wait is None:
                    raise
                time.sleep(wait)

    def chat(messages, max_tokens, temperature):
        sample_seed = (seed + next(calls)) % 2147483647 if seed is not None and temperature > 0 else None
        return ask(messages, max_tokens, temperature, sample_seed).get('reply') or ''
    return chat


def answer_tokens(cases):
    """Room for the longest expected answer (about 3 characters a token, doubled), so JSON and chat replies are not cut off."""
    longest = max((len(str(case.get('expected') or '')) for case in cases), default=0)
    return min(256, max(64, 2 * math.ceil(longest / 3)))  # 256 is the most a chat call accepts


def request_settings(cases):
    """How the blind test asked the trained model: the bare message, no variation, room for the longest answer.
    The model's page and the code people copy into their apps ask the same way, so an answer there is the answer that was scored."""
    return {'temperature': 0.0, 'max_tokens': answer_tokens(cases)}


def build_seed(build):
    return zlib.crc32(str(build.build_id).encode())
