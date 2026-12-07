"""Export an slm.py checkpoint to a llama-architecture GGUF (F32) with its BPE tokenizer.
The effective weights are written (2:4 mask and QAT grid applied), in F32 so values
that already sit on the Q4_0 / ternary grid survive llama-quantize unchanged.
usage: export_gguf.py CKPT.pt OUT.gguf [TOK.json]"""
import sys, json
import numpy as np, torch, gguf
sys.path.insert(0, __import__("os").path.dirname(__file__))
from slm import load

ck_path, out = sys.argv[1], sys.argv[2]
tok_path = sys.argv[3] if len(sys.argv) > 3 else "/tmp/data/tok.json"
model, ck = load(ck_path)
c = ck["config"]
tj = json.load(open(tok_path))
vocab = sorted(tj["model"]["vocab"].items(), key=lambda kv: kv[1])
tokens = [t for t, _ in vocab]
assert len(tokens) == c["vocab"], (len(tokens), c["vocab"])
merges = [m if isinstance(m, str) else " ".join(m) for m in tj["model"]["merges"]]

w = gguf.GGUFWriter(out, "llama")
E, H, KV, Fd = c["dim"], c["heads"], c["kv"], c["ff"]
w.add_name("anvil-slm"); w.add_context_length(c["ctx"]); w.add_embedding_length(E)
w.add_block_count(c["layers"]); w.add_feed_forward_length(Fd)
w.add_head_count(H); w.add_head_count_kv(KV); w.add_rope_dimension_count(E // H)
w.add_rope_freq_base(10000.0)
w.add_layer_norm_rms_eps(1e-5); w.add_file_type(0); w.add_vocab_size(c["vocab"])
if c["act"] != "silu":
    w.add_string("llama.hidden_activation", c["act"])
w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("gpt-2")
w.add_token_list(tokens); w.add_token_types([gguf.TokenType.NORMAL] * len(tokens))
w.add_token_merges(merges)
eot = tj["model"]["vocab"]["<|endoftext|>"]
w.add_bos_token_id(eot); w.add_eos_token_id(eot); w.add_add_bos_token(False)

def T(name, t):
    w.add_tensor(name, t.detach().float().numpy().astype(np.float32))

with torch.no_grad():
    T("token_embd.weight", model.emb.weight)
    for i, b in enumerate(model.blocks):
        p = f"blk.{i}."
        T(p + "attn_norm.weight", b.attn_norm.w)
        T(p + "attn_q.weight", b.q.effective()); T(p + "attn_k.weight", b.k.effective())
        T(p + "attn_v.weight", b.v.effective()); T(p + "attn_output.weight", b.o.effective())
        T(p + "ffn_norm.weight", b.ffn_norm.w)
        T(p + "ffn_gate.weight", b.gate.effective()); T(p + "ffn_up.weight", b.up.effective())
        T(p + "ffn_down.weight", b.down.effective())
    T("output_norm.weight", model.norm.w)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out, c)
