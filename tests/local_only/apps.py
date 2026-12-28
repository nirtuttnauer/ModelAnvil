"""Stand-ins for a complete build without a GPU or a 270 MB model. Everything else runs as it does for a person.

- The model that is trained, scored and served is a tiny Llama with random weights, made by ``make_model``.
- Training runs on the CPU, which the app does not offer to people.
- ``TINY_BUILD_REACHES=<host>`` makes the training service reach for that host and hide the failure, to show that the check notices.
- A tiny random model cannot write examples, so that step asks the stand-in teacher of ``modelanvil/builds/tests.py``.
"""
import hashlib
import json
import os
import socket
import sys
from contextlib import suppress
from pathlib import Path

from django.apps import AppConfig

FILES = ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')
TEMPLATE = ("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <eos> {% endfor %}"
            "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")


def make_model(folder):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    words = ['<unk>', '<bos>', '<eos>', '<|im_start|>', 'system', 'user', 'assistant', 'billing', 'bugs', 'other', '[', ']']
    raw = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token='<unk>'))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='<unk>', bos_token='<bos>', eos_token='<eos>',
                                        additional_special_tokens=['<|im_start|>'])
    tokenizer.chat_template = TEMPLATE
    tokenizer.save_pretrained(folder, save_jinja_files=False)
    (Path(folder) / 'special_tokens_map.json').write_text(json.dumps({'bos_token': '<bos>', 'eos_token': '<eos>', 'unk_token': '<unk>'}))
    torch.manual_seed(42)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                                 num_key_value_heads=2, max_position_embeddings=2048, bos_token_id=1, eos_token_id=2,
                                 tie_word_embeddings=True)).save_pretrained(folder, safe_serialization=True)


class TinyModel(AppConfig):
    name = 'tests.local_only'

    def ready(self):
        from django.conf import settings
        from modelanvil.builds import pipeline
        from modelanvil.device_admission import host_key
        from modelanvil.runners.training import hf_runtime
        folder = Path(settings.MODELANVIL_LOCAL_MODEL_DIR)
        hf_runtime.GUIDED_FILE_HASHES.update({name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in FILES})
        device = {'id': 'cpu', 'backend': 'cpu', 'torch_device': 'cpu', 'name': 'CPU', 'vendor': 'CPU'}
        hf_runtime.observed_device = lambda selector: {
            'host_key': host_key(), 'host': {}, 'device': dict(device), 'framework': {'name': 'torch', 'version': hf_runtime.PACKAGES['torch']},
            'packages': hf_runtime.PACKAGES, 'capacity_source': 'test'}
        hf_runtime.memory_observation = lambda selector: {'free_bytes': 8 * 1024**3, 'total_bytes': 8 * 1024**3}
        hf_runtime.capable_worker = lambda worker: worker.capabilities.get('training_runtime') == hf_runtime.CONTRACT_DIGEST

        if os.environ.get('TINY_BUILD_REACHES') and 'run_managed_training' in sys.argv:
            with suppress(OSError):
                socket.create_connection((os.environ['TINY_BUILD_REACHES'], 443), timeout=1)

        ask = pipeline.chat_with

        def chat_with(ctx, model, seed=None, **options):
            if seed is None:  # the blind test; only writing asks for a seed
                return ask(ctx, model, **options)
            from modelanvil.builds.tests import fake_chat
            return fake_chat()
        pipeline.chat_with = chat_with
