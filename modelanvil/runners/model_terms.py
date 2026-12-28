"""What is known about the terms of the models that can write examples.

A small list a person can check: each entry was read on an official page, with its address and the day it was read. A model
that is not on it is unknown. Nothing is worked out from a model's name, and unknown never means "no limits".
This is not legal advice, and it only informs: nothing is refused because of it. How to review a model:
docs/engineering/model-terms.md.
"""
from __future__ import annotations

YES, NO, UNKNOWN = 'yes', 'no', 'unknown'

_HF = 'https://huggingface.co/'
_SERVICE = 'https://opencode.ai/legal/terms-of-service'
_ZEN = 'https://opencode.ai/docs/zen'
_CHECKED = '2026-12-27'


def _entry(license, link, *, open=YES):
    return {'license': license, 'license_link': link, 'open': open, 'checked_on': _CHECKED}


_DEEPSEEK_FLASH = _entry('MIT License', _HF + 'deepseek-ai/DeepSeek-V4.1-Flash')
_KIMI_K31 = _entry('Kimi K3.1-Pro License', _HF + 'moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE')
_GLM = _entry('GLM-5.3 License', _HF + 'zai-org/GLM-5.3/blob/main/LICENSE')
_HY = 'Tencent Hy License 1.0'
_OPENMDW = 'OpenMDW License Agreement 1.1'
#: Offered without saying whose model it is or under which license.
_UNNAMED = _entry('', _ZEN, open=UNKNOWN)

#: OpenCode's names for the models a build may be offered, as listed on its page that day. ``open`` says whether the maker
#: publishes the weights, not whether every use of them is free.
REVIEWED = {
    'deepseek-v4.1-flash': _DEEPSEEK_FLASH, 'deepseek-v4.1-flash-fast': _DEEPSEEK_FLASH, 'deepseek-v4.1-flash-ultra-fast': _DEEPSEEK_FLASH,
    'deepseek-v4.1-flash-free': _DEEPSEEK_FLASH,
    # The published weights are one dated version; which version is on offer is not said.
    'deepseek-v4-pro': _entry('MIT License', _HF + 'deepseek-ai/DeepSeek-V4-Pro-0813', open=UNKNOWN),
    'kimi-k3': _entry('Kimi K3 License', _HF + 'moonshotai/Kimi-K3/blob/main/LICENSE'),
    'kimi-k3.1-pro': _KIMI_K31, 'kimi-k3.1-pro-fast': _KIMI_K31,
    'kimi-k2.6': _entry('Modified MIT License', _HF + 'moonshotai/Kimi-K2.6/blob/main/LICENSE'),
    'glm-5.3': _GLM, 'glm-5.3-fast': _GLM,
    'glm-5.3-flash': _entry('MIT License', _HF + 'zai-org/GLM-5.3-Flash/blob/main/LICENSE'),
    'minimax-m3': _entry('MiniMax Community License', _HF + 'MiniMaxAI/MiniMax-M3/blob/main/LICENSE'),
    'minimax-m3.1-flash': _entry('MiniMax Community License', _HF + 'MiniMaxAI/MiniMax-M3.1-Flash/blob/main/LICENSE'),
    'minimax-m2.7': _entry('MiniMax M2.7 non-commercial license', _HF + 'MiniMaxAI/MiniMax-M2.7/blob/main/LICENSE'),
    'mistral-large-4': _entry('Mistral Ecosystem Open-Weight License', _HF + 'mistralai/Mistral-Large-4-1T-A52B/blob/main/LICENSE'),
    'nemotron-3.5-super-vl': _entry(_OPENMDW, 'https://openmdw.ai/license/1-1/'),
    'nemotron-3.5-super-vl-free': _entry(_OPENMDW, 'https://openmdw.ai/license/1-1/'),
    # Read on the page of a compressed copy; whether that copy is the one on offer is not said.
    'nemotron-3.5-lightning-free': _entry(_OPENMDW, _HF + 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4', open=UNKNOWN),
    'hy4': _entry(_HY, _HF + 'tencent/Hy4/blob/main/LICENSE'),
    # OpenCode's page calls this one "Hy4.1 flash Free", so the license is that model's.
    'hy4-flash-free': _entry(_HY, _HF + 'tencent/Hy4.1-flash/blob/main/LICENSE'),
    # The published weights are its "RL" version; whether that is the one on offer is not said.
    'mimo-v2.6-flash-free': _entry('MIT License', _HF + 'XiaomiMiMo/MiMo-V2.6-Flash-RL', open=UNKNOWN),
    # The published weights are the model this one is based on, not this one.
    'qwen3.8-max': _entry('Qwen3.8-Max License', _HF + 'Qwen/Qwen3.8-2.4T-A95B/blob/main/LICENSE', open=UNKNOWN),
    # Its maker says the weights are published; no page naming their license could be read.
    'qwen3.8-flash': _entry('', 'https://www.alibabacloud.com/blog/603503', open=UNKNOWN),
    'qwen3.8-omni-flash': _UNNAMED,
    'qwen3.6-plus': _entry('', 'https://www.alibabacloud.com/help/en/model-studio/qwen3-6-plus', open=UNKNOWN),
    'qwen3.5-plus': _entry('', 'https://www.alibabacloud.com/help/en/model-studio/qwen3-5-plus', open=UNKNOWN),
    'big-pickle': _UNNAMED, 'flint-v1.1-free': _UNNAMED, 'iceman-free': _UNNAMED, 'tidepool-alpha-free': _UNNAMED, 'muse-ember-1.1-free': _UNNAMED,
}

#: Licenses read in full, for models that run on this computer. Neither says anything about what a model writes.
LICENSES = {
    'apache-2.0': {'license': 'Apache License 2.0', 'license_link': 'https://www.apache.org/licenses/LICENSE-2.0', 'checked_on': _CHECKED},
    'mit': {'license': 'MIT License', 'license_link': 'https://opensource.org/license/mit', 'checked_on': _CHECKED},
}


def unknown(license=''):
    """Terms nobody has read. ``license`` is a name somebody declared, shown as it is."""
    return {'reviewed': False, 'license': license, 'license_link': '', 'open': UNKNOWN, 'learns_from_prompts': UNKNOWN, 'limits_training': UNKNOWN,
            'link': '', 'checked_on': None}


def opencode(model, *, free=False, says_open=None):
    """Terms of ``<plan>/<name>`` at OpenCode. ``says_open`` is what its public list says now, if it says anything."""
    plan, _, name = model.partition('/')
    entry = REVIEWED.get(name)
    # OpenCode's own terms cover every model it sells: they forbid using answers to develop models that compete with it or
    # with the models it offers, and let it learn from what unpaid accounts send.
    found = {**unknown(), 'limits_training': YES, 'link': _SERVICE, 'learns_from_prompts': YES if free else UNKNOWN}
    if entry is None:
        return found
    if not free and plan == 'opencode':  # said on its page about every paid model on this list; the Go plan's page does not
        found['learns_from_prompts'] = NO
    found |= {**entry, 'reviewed': True}
    if says_open is not None and entry['open'] in (YES, NO) and says_open != (entry['open'] == YES):
        # The service now says something else than the page that was read, so the review no longer counts.
        found |= {'reviewed': False, 'changed': True, 'open': UNKNOWN}
    return found


def connected(target):
    """Terms of a connected model (external_inference). Only OpenCode's have been read."""
    from modelanvil.runners.opencode import ENDPOINT
    if target['endpoint'] != ENDPOINT:
        return unknown()
    return opencode(target['model'], free=bool(target.get('free')), says_open=target.get('says_open'))


def declared_license(version):
    """The license recorded when a model was added here, or '' when nobody recorded one. The field's own default says nothing."""
    metadata = version.metadata if isinstance(version.metadata, dict) else {}
    if metadata.get('license_expression'):
        return str(metadata['license_expression'])
    return version.license_evidence if metadata.get('managed_local') else ''


def local(version):
    """Terms of a model on this computer: nothing it is asked leaves, so nobody learns from it. ``declared``: the license is the
    one recorded when the model was added; its text was read, but that it is this model's was not checked."""
    license = declared_license(version)
    read = LICENSES.get(license.lower())
    found = {**unknown(license), 'learns_from_prompts': NO, 'declared': bool(license)}
    return {**found, **read, 'reviewed': True, 'open': YES, 'limits_training': NO, 'link': read['license_link']} if read else found
