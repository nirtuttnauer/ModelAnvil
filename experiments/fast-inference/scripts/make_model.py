"""Write a random-weight llama-architecture GGUF (F16) with real model shapes.
Speed of llama.cpp does not depend on weight values, so this is a faithful
stand-in for benchmarking when model downloads are unavailable."""
import sys, numpy as np, gguf
out, preset = sys.argv[1], sys.argv[2]
P = {
 "llama1b": dict(embd=2048, layers=16, heads=32, kv=8, ff=8192, vocab=32000),
 "smol135": dict(embd=576, layers=30, heads=9, kv=3, ff=1536, vocab=49152),
 "qwen05b": dict(embd=896, layers=24, heads=14, kv=2, ff=4864, vocab=32000),
 "qwen25_05b": dict(embd=896, layers=24, heads=14, kv=2, ff=4864, vocab=151936),
 "smol135": dict(embd=576, layers=30, heads=9, kv=3, ff=1536, vocab=49152),
 "smol360": dict(embd=960, layers=32, heads=15, kv=5, ff=2560, vocab=49152),
 "smol135m": dict(embd=576, layers=30, heads=9, kv=3, ff=1536, vocab=49152),
 # SmolLM2-135M body with the 32k vocab of the presets above, so it can draft for them
 "smol135v32": dict(embd=576, layers=30, heads=9, kv=3, ff=1536, vocab=32000),
}[preset]
# Optional overrides such as layers=15 or vocab=8192, used to measure the speed ceiling of
# early exit (fewer layers) and vocabulary pruning (smaller lm_head) on the same shapes.
P = {**P, **{k: int(v) for k, v in (a.split("=") for a in sys.argv[3:])}}
rng = np.random.default_rng(0)
w = gguf.GGUFWriter(out, "llama")
E, H, KV, F, V = P["embd"], P["heads"], P["kv"], P["ff"], P["vocab"]
hd = E // H
w.add_name(preset); w.add_context_length(4096); w.add_embedding_length(E)
w.add_block_count(P["layers"]); w.add_feed_forward_length(F)
w.add_head_count(H); w.add_head_count_kv(KV); w.add_rope_dimension_count(hd)
w.add_layer_norm_rms_eps(1e-5); w.add_file_type(1); w.add_vocab_size(V)
w.add_tokenizer_model("no_vocab")
def t(name, *shape, scale=0.02):
    w.add_tensor(name, (rng.standard_normal(shape, dtype=np.float32) * scale).astype(np.float16))
def norm(name, n):
    w.add_tensor(name, np.ones(n, dtype=np.float32))
t("token_embd.weight", V, E)
for i in range(P["layers"]):
    b = f"blk.{i}."
    norm(b+"attn_norm.weight", E)
    t(b+"attn_q.weight", E, E); t(b+"attn_k.weight", KV*hd, E); t(b+"attn_v.weight", KV*hd, E)
    t(b+"attn_output.weight", E, E)
    norm(b+"ffn_norm.weight", E)
    t(b+"ffn_gate.weight", F, E); t(b+"ffn_up.weight", F, E); t(b+"ffn_down.weight", E, F)
norm("output_norm.weight", E)
t("output.weight", V, E)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
