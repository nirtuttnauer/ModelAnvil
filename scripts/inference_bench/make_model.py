"""Deterministic random-weight llama GGUF shaped like SmolLM2-135M, for speed benchmarks.

Speed depends on shapes and quantization, not on weight values, so this stands in for the real
checkpoint without a download. Outputs are meaningless text; the benchmark only compares them for
equality between engine settings. Usage: make_model.py OUT.gguf [f16|q8] [smol135|smol360|llama1b]
"""
import sys

import gguf
from gguf.quants import quantize
import numpy as np

out, qtype = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'f16'
SHAPES = {'smol135': (576, 30, 9, 3, 1536, 49152),   # SmolLM2-135M
          'smol360': (960, 32, 15, 5, 2560, 49152),   # SmolLM2-360M
          'llama1b': (2048, 16, 32, 8, 8192, 32000)}  # Llama-3.2-1B body, 32k vocab
E, L, H, KV, FF, V = SHAPES[sys.argv[3] if len(sys.argv) > 3 else 'smol135']
rng = np.random.default_rng(0)
SCALE = 0.06  # large enough that greedy output does not collapse into one repeated token
w = gguf.GGUFWriter(out, 'llama')
w.add_context_length(8192); w.add_embedding_length(E); w.add_block_count(L)
w.add_feed_forward_length(FF); w.add_head_count(H); w.add_head_count_kv(KV)
w.add_rope_dimension_count(E // H); w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0)
w.add_file_type(7 if qtype == 'q8' else 1)
toks = ['<unk>', '<s>', '</s>'] + [f'<0x{i:02X}>' for i in range(256)]
pieces = [chr(c) for c in range(0x21, 0x7f)] + ['▁' + chr(c) for c in range(0x61, 0x7b)]
toks += pieces
toks += [f'▁w{i}' for i in range(V - len(toks))]
w.add_tokenizer_model('llama'); w.add_token_list(toks)
w.add_token_scores([0.0] * 3 + [0.0] * 256 + [-float(i) for i in range(len(toks) - 259)])
w.add_token_types([2, 3, 3] + [6] * 256 + [1] * (len(toks) - 259))
w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_add_bos_token(True)
w.add_chat_template("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
def t(name, shape, norm=False):
    a = np.ones(shape, np.float32) if norm else (rng.standard_normal(shape, dtype=np.float32) * SCALE)
    if norm or qtype != 'q8':
        w.add_tensor(name, a if norm else a.astype(np.float16)); return
    q = quantize(a, gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
t('token_embd.weight', (V, E)); t('output_norm.weight', (E,), True)
D = E // H
for i in range(L):
    p = f'blk.{i}.'
    t(p+'attn_norm.weight', (E,), True); t(p+'ffn_norm.weight', (E,), True)
    t(p+'attn_q.weight', (E, E)); t(p+'attn_k.weight', (KV*D, E)); t(p+'attn_v.weight', (KV*D, E))
    t(p+'attn_output.weight', (E, E)); t(p+'ffn_gate.weight', (FF, E)); t(p+'ffn_up.weight', (FF, E)); t(p+'ffn_down.weight', (E, FF))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
