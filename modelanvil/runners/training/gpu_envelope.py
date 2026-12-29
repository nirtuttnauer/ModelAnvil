"""How long one guided training example may be, taken from a measurement on a real GPU.

``scripts/measure_guided_length.py`` trains, saves and reloads both guided models at several lengths and writes the
report this module reads. Without a report, or with one that no longer fits this code, every limit stays at 128 tokens.
A measurement counts only for the kind of GPU it ran on. Same idea as ``sequence_envelope`` for the CPU profile.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

UNMEASURED_TOKENS = 128
MAX_TOKENS = 2048
PROFILE = 'modelanvil.smollm2-gpu-sft.v1'
RECOVERY = 'saved_file_reload'
RUNS = 3  # every length has to finish this many times in a row
REPORT_PATH = Path(__file__).resolve().parents[3] / 'docs/engineering/verification/guided-length-2026-12-30/report.json'
logger = logging.getLogger(__name__)


def needed_bytes(peak):
    """The measured peak with a quarter on top, so a run that fits the check also fits in memory."""
    return peak + peak // 4


def admit(report, *, packages, weights):
    """``{model: [{'tokens', 'needed_bytes'}, ...]}`` for lengths above 128, shortest first. ``weights`` maps a model to its file hash.

    A length counts only when every shorter measured one passed too."""
    if not isinstance(report, dict) or report.get('profile') != PROFILE:
        raise ValueError('The report is not about guided GPU training.')
    if report.get('packages') != packages:
        raise ValueError('The report was made with other package versions. Measure again.')
    if report.get('backend') not in ('mps', 'cuda', 'rocm', 'xpu'):
        raise ValueError('The report does not name the kind of GPU it was measured on.')
    models = report.get('models')
    if not isinstance(models, dict) or not models or set(models) - set(weights):
        raise ValueError('The report names no known model.')
    admitted = {}
    for name, measured in models.items():
        if measured.get('weights_sha256') != weights[name]:
            raise ValueError(f'The report measured other weights for {name}.')
        lengths, steps = [], measured.get('lengths')
        if not isinstance(steps, list) or not steps:
            raise ValueError(f'The report has no lengths for {name}.')
        for row in sorted(steps, key=lambda row: row['tokens']):
            tokens, peak = row['tokens'], row.get('peak_bytes')
            if type(tokens) is not int or not UNMEASURED_TOKENS <= tokens <= MAX_TOKENS or type(peak) is not int or peak <= 0:
                raise ValueError(f'The report has an unusable length for {name}.')
            if row.get('runs', 0) < RUNS or row.get('failures') != 0 or row.get('recovery') != RECOVERY:
                break
            if tokens > UNMEASURED_TOKENS:
                lengths.append({'tokens': tokens, 'needed_bytes': needed_bytes(peak)})
        admitted[name] = lengths
    return admitted


@lru_cache(maxsize=1)
def _committed(path, packages, weights):
    """``(backend, admitted, reason)`` of the installed report. Cached: the file ships with the code."""
    try:
        report = json.loads(Path(path).read_text())
        return report['backend'], admit(report, packages=dict(packages), weights=dict(weights)), 'A measurement on this kind of GPU allows this length.'
    except FileNotFoundError:
        reason = 'No measurement of longer examples is installed.'
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        reason = f'The measurement of longer examples was not used: {exc}'
        logger.warning('Guided training stays at %s tokens. %s', UNMEASURED_TOKENS, reason)
    return None, {}, reason


def status():
    """``{'backend', 'lengths', 'reason'}``: what the installed measurement allows, or why there is none."""
    from modelanvil.runners.training import hf_runtime as hf
    weights = {'135m': hf.GUIDED_FILE_HASHES['model.safetensors'], '1.7b': hf.LARGE_GUIDED_FILE_HASHES['model.safetensors']}
    backend, lengths, reason = _committed(str(REPORT_PATH), tuple(sorted(hf.PACKAGES.items())), tuple(sorted(weights.items())))
    return {'backend': backend, 'lengths': lengths, 'reason': reason}


def _lengths(large, backend):
    found = status()
    return found['lengths'].get('1.7b' if large else '135m', []) if backend and found['backend'] == backend else []


def limit(*, large, backend, memory_bytes):
    """The longest example, in tokens, for this model on this computer. At most half of its memory may be needed."""
    return max([UNMEASURED_TOKENS, *(row['tokens'] for row in _lengths(large, backend) if row['needed_bytes'] * 2 <= (memory_bytes or 0))])


def memory_for(tokens, *, large, backend):
    """Free GPU memory a run whose longest example has ``tokens`` needs, or 0 when the profile's own minimum covers it."""
    if tokens <= UNMEASURED_TOKENS:
        return 0
    return next((row['needed_bytes'] for row in _lengths(large, backend) if row['tokens'] >= tokens), 0)
