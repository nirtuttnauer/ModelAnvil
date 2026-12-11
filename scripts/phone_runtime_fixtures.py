"""Write the reference fixtures that check the phone runtime (modelanvil/compute/phone/llama.js) against PyTorch.

For a few tiny random models covering every layout the runtime supports (Llama with grouped-query
attention, Qwen2 with q/k/v biases, llama3 rotary scaling, untied output head, F32/BF16/F16
weights), saves the weights and config, and records with transformers: the last-position logits
after a prompt and after each greedy step, and the greedy tokens.

Usage (needs torch and transformers): python scripts/phone_runtime_fixtures.py [out dir]
Default out dir: web/tests/fixtures/phone-llama (checked by web/tests/phone-llama.test.mjs).
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'web' / 'tests' / 'fixtures' / 'phone-llama'

CASES = {
    'llama-gqa-f32': dict(arch='llama', dtype='float32', tie=True, extra={}),
    'llama-untied-bf16': dict(arch='llama', dtype='bfloat16', tie=False, extra={'rope_theta': 100000.0}),
    'llama3-rope-f16': dict(arch='llama', dtype='float16', tie=True, extra={
        'rope_scaling': {'rope_type': 'llama3', 'factor': 8.0, 'low_freq_factor': 1.0, 'high_freq_factor': 4.0,
                         'original_max_position_embeddings': 16}, 'rope_theta': 500000.0}),
    'qwen2-bias-f32': dict(arch='qwen2', dtype='float32', tie=True, extra={'rope_theta': 1000000.0}),
}
PROMPT = [1, 17, 5, 40, 9, 33, 2, 61, 12, 7, 50, 3]
FOLLOW = [8, 44, 19, 63, 0, 27, 36, 11, 55, 21, 6, 48]  # fed one at a time through the cache
STEPS = 12


def build(name, case):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    common = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=case['tie'], rms_norm_eps=1e-5,
                  **case['extra'])
    torch.manual_seed(len(name))
    if case['arch'] == 'qwen2':
        model = Qwen2ForCausalLM(Qwen2Config(**common, use_sliding_window=False))
    else:
        model = LlamaForCausalLM(LlamaConfig(**common))
    with torch.no_grad():  # random init is tiny; widen it so greedy tokens are not all ties
        for parameter in model.parameters():
            parameter.mul_(2.0 if parameter.dim() > 1 else 1.0).add_(0.01 * torch.randn_like(parameter) if parameter.dim() == 1 else 0)
    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)
    model.to(getattr(torch, case['dtype'])).save_pretrained(str(target), safe_serialization=True)
    # The reference runs in float32 from the saved (possibly 16-bit) weights, like the phone does.
    model = model.float().eval()
    logits, tokens = [], []
    with torch.no_grad():
        out = model(input_ids=torch.tensor([PROMPT]), use_cache=True)
        past, current = out.past_key_values, out.logits[0, -1]
        for token in FOLLOW:
            logits.append([round(float(v), 6) for v in current])
            out = model(input_ids=torch.tensor([[token]]), past_key_values=past, use_cache=True)
            past, current = out.past_key_values, out.logits[0, -1]
        logits.append([round(float(v), 6) for v in current])
        out = model(input_ids=torch.tensor([PROMPT]), use_cache=True)
        past, current = out.past_key_values, out.logits[0, -1]
        for _ in range(STEPS):
            token = int(torch.argmax(current))
            tokens.append(token)
            out = model(input_ids=torch.tensor([[token]]), past_key_values=past, use_cache=True)
            past, current = out.past_key_values, out.logits[0, -1]
    (target / 'expected.json').write_text(json.dumps({'prompt': PROMPT, 'follow': FOLLOW, 'tokens': tokens, 'logits': logits}))
    return tokens


if __name__ == '__main__':
    for name, case in CASES.items():
        print(name, build(name, case))
