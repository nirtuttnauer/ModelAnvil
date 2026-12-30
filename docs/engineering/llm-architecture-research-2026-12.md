# LLM architectures as of December 2026

**A planning reference for the ModelAnvil frontier layer**

**Research date:** 30 December 2026  
**Scope:** shipped open-weight and production language-model architectures from the compact-model tier to the frontier, with emphasis on what the frontier planner in `modelanvil/runners/training/frontier/` and `docs/engineering/frontier-program.md` must count or refuse.  
**Companion code baseline:** `modelanvil/runners/training/frontier/spec.py` as of this date: `layers`, `hidden`, `heads`, `kv_heads`, `head_dim`, `intermediate`, `experts`, `active_experts`, `expert_intermediate`, `shared_intermediate`, `vocab`, `context`, `tied`, `gated`, `attention_bias`; FLOPs = `6*active + 12*layers*q_width*sequence_length`; KV cache = `2*layers*kv_width*element_bytes` per token.

---

## Evidence rules and caveats

- Most numbers below were read from **primary sources**: technical reports (arXiv), vendor announcements, official model cards, and Hugging Face `config.json` files. The Sources section gives URLs and dates. Config files were read on 30 December 2026.
- **"Shipped"** means weights were publicly available or a vendor API/product was live by 30 December 2026. Research models that were only announced are labelled *announced / not shipped* (for example Llama 4 Behemoth and Gemini Diffusion as a production API).
- **Closed models** (Gemini 3.x, GPT-5.x, Claude, Mercury 2, etc.) usually publish no parameter count, layer width, or attention layout. They are mentioned only as context where necessary; every quantitative table row below is from an open-weight checkpoint or a vendor-disclosed architecture.
- **Unverified claims** are flagged in place. In particular, claims of a "Llama 5" release circulating in secondary media are **not supported by Meta's official Llama pages or the `meta-llama`/`meta-models` Hugging Face organisations as of 30 December 2026**. Llama 4 remains the newest model carrying the Llama name; Meta's 2026 open-weight releases are under the **Muse** name: Muse Glimmer (10 August 2026) and Muse Spark Open (15 October 2026) [MuseGlimmer][MuseSpark][Llama4].
- **Parameter-count definitions differ by lab.** Some totals include MTP modules, vision/audio encoders, or Engram tables; some active counts exclude the input embedding lookup, include the output head, or include embeddings. The formulas below define one consistent convention and flag the differences that matter. Where a lab's published figure and a formula disagree, the discrepancy is stated rather than hidden.
- **Memory numbers are arithmetic lower bounds** for weights, KV cache, and recurrent state. Allocator fragmentation, tensor-parallel replication, page padding, CUDA graph buffers, and implementation state dtypes can be substantial. The existing planner already adds a 6% fragmentation factor and a workspace term; this report uses the same conservative spirit.

---

## Executive summary: ten findings that should drive the design

1. **The single uniform layer is no longer representative.** Most frontier open families in 2026 are heterogeneous by layer: 3:1 Gated DeltaNet or KDA to full attention (Qwen3.5, Kimi K3), compressed sparse plus local attention (DeepSeek-V4/V4.1), 3:1 local-to-global attention with NoPE global layers (Muse Glimmer), or DSA sparse MLA (GLM-5, Mistral Large 4) [Qwen3.5][KimiK3][DSV4][MuseGlimmer][GLM5][MistralLarge4]. Muse Spark Open is the notable 2026 counterexample: full GQA attention on all 62 layers, with sparsity only in its MoE FFNs [MuseSpark]. The current `ModelSpec` represents one layer type repeated `layers` times. Even Gemma 3/4, GPT-OSS, Llama 4, and Qwen3.5 cannot be represented exactly without per-layer or run-length layer inventories.
2. **MLA is now a P0 primitive, not an edge case.** DeepSeek-V2/V3/R1, Kimi K2/K2.5, GLM-5, and Mistral Large 3/4 all use Multi-head Latent Attention or a gated/sparse descendant [DSV2][DSV3][KimiK2][GLM5][Mistral3][MistralLarge4]. DeepSeek-V3 caches only **576 elements per layer per token** (`kv_lora_rank=512` plus a shared 64-dimensional RoPE key), or **70,272 bytes/token in BF16**, **8.58 GiB at 128K** [DSV3]. Applying the current GQA formula with `kv_heads=128, head_dim=128` would predict 3,997,696 bytes/token, a **57× overestimate**.
3. **KV-cache reduction now comes from per-layer structure, not one global ratio.** Gemma 4 31B caches 10 global layers with `K=V` and 512-dimensional heads plus 50 local layers capped at 1,024 tokens; at 256K that is **≈10.78 GiB** versus **≈240 GiB** if all 60 layers were dense full attention with the local head shape [Gemma4]. Llama 4 Scout's advertised 10M context still needs **480 GiB** for its 12 global NoPE layers at 10M, plus only 1.1 GiB for its 36 chunked layers [Llama4]; Meta evaluated it across hundreds of GPUs.
4. **MoE accounting is mostly right in the current spec, and the 2026 variants add three wrinkles.** The current formula reproduces DeepSeek-V3 at 671.0B total/37.6B active, Mixtral 8x7B at 46.7B/12.9B, Qwen3-30B-A3B at 30.5B/3.3B, and Gemma 2 27B at 27.2B. New wrinkles: hash-routed early layers and `sqrt(softplus)` gating (DeepSeek-V4), latent-width experts (Kimi K3, Muse Spark Open), and **Engram conditional-memory tables** (196B parameters in DeepSeek-V4.1-Flash) [DSV4][DSV4.1][KimiK3][MuseSpark]. Active parameters still do not determine weight memory; total parameters do.
5. **Linear-attention and SSM layers are production-grade, but their memory moves from per-token KV to per-request state.** Qwen3.5-397B-A17B uses 45 GDN layers and 15 full-attention layers; only the 15 full layers grow KV (30 KiB/token BF16, 7.5 GiB at 262K), while GDN state is a fixed **≈189 MB per sequence in FP32** plus conv state. Kimi K3 has 69 KDA layers and 24 MLA layers: 24 GiB MLA cache at 1M plus a fixed **≈434 MB KDA state** per sequence [Qwen3.5][KimiK3]. A planner that only sums KV cache will miss 0.2–0.5 GiB per concurrent long-context request, and a planner that ignores state will mis-size serving concurrency.
6. **Linear attention is not universally winning.** MiniMax's production line went from 7:1 Lightning Attention hybrid (MiniMax-Text-01/M1) back to **full attention** in MiniMax-M2 because efficient-attention variants showed deficits on complex multi-hop reasoning at scale, then adopted **sparse GQA** (MSA) in M3 [MiniMax01][MiniMaxM2][MiniMaxM3]. The right planner supports both and does not hard-code "hybrid linear is better."
7. **Sparse and compressed global attention is the 2026 frontier.** DeepSeek Sparse Attention (DSA) in GLM-5 and Mistral Large 4, MiniMax Sparse Attention (MSA) in M3, and Compressed Sparse/Heavily Compressed Attention (CSA/HCA) in DeepSeek-V4 are real shipped architectures. Their caches contain extra indexer keys and sometimes cross-layer KV sharing; DeepSeek-V4.1-Flash reports only **890 bytes/token of global KV** at 1M with FP4 caching and bounded SWA replay [DSV4.1]. These should follow MLA/window support, not precede it.
8. **Stability mechanisms mostly do not change inference arithmetic, but checkpointing changes training FLOPs.** RMSNorm, QK-norm, sandwich norms, logit soft-capping, z-loss, muP, QK-Clip, and SwiGLU clamping are either parameter-neutral or add only a few small vectors per layer. Activation checkpointing, however, is a compute-for-memory trade: full checkpointing adds about one extra forward pass, i.e. roughly **+33% training FLOPs** (8N versus 6N), which the current time/cost formula does not charge even though the memory formula already uses the checkpointing flag (`activation_checkpointing` in `frontier-program.md`). MTP also adds a real training branch and FLOPs.
9. **MTP and draft heads need explicit accounting, separate from the backbone.** DeepSeek-V3 ships a 671B main model plus a **14B MTP module** (11.5B unique parameters plus copies of the shared embedding/head); normal inference can discard it, speculative decoding uses it and reported 85–90% second-token acceptance and 1.8× tokens/s [DSV3]. Gemma 4 ships separate 4-layer drafters of **76M–500M parameters** that share target embeddings and cross-attend target KV [Gemma4][Gemma4-MTP]. GLM-5's 744B count **includes** MTP layers while excluding embeddings/output; DeepSeek-V4.1 omits MTP pretraining and trains a separate DSpark drafter [GLM5][DSV4.1]. A single scalar `total` cannot answer both "how much GPU memory" and "how fast will decoding be."
10. **Diffusion language models are commercially real but not yet a replacement for frontier autoregressive models.** Mercury 2 is a production diffusion reasoning API with undisclosed weights and size; LLaDA2.0 reaches 100B total parameters as an open block-diffusion MoE; DiffusionGemma is an open experimental 26B-A4B block-diffusion model built from Gemma 4; Gemini Diffusion remains an experimental demo [Mercury2][LLaDA2][DiffusionGemma][GeminiDiffusion]. None is a frontier-capability flagship, and none fits the standard per-token decoder formulas. Treat them as P2 with a separate denoising-step estimator.

---

## Baseline arithmetic: what the planner has today, and where it stops

The current layer implements the following arithmetic (see `docs/engineering/frontier-program.md` and `modelanvil/runners/training/frontier/spec.py`):

```text
attention_per_layer = 2*d*q_width + 2*d*kv_width
                    + (q_width + 2*kv_width if attention_bias else 0)
dense_mlp_per_layer = (3 if gated else 2) * d * intermediate
expert_each         = (3 if gated else 2) * d * expert_intermediate
router_per_layer    = d * experts
shared_per_layer    = (3 if gated else 2) * d * shared_intermediate
norms_per_layer     = 2*d
embedding           = V*d
lm_head             = 0 if tied else V*d
total               = L*layer_total + embedding + lm_head + d
active              = L*layer_active + embedding + lm_head + d

flops_per_token (training) = 6*active + 12*L*q_width*S
kv_bytes_per_token         = 2*L*kv_width*element_bytes
```

where `q_width = heads*head_dim`, `kv_width = kv_heads*head_dim`, `S` is sequence length, and `L` is layer count. The factor 12 in the attention term is three times the forward cost `4*S*q_width` per layer per token; the factor 6 is the usual forward-plus-backward approximation for all active weights.

### What the baseline gets right

The baseline is a good exact-shape calculator for dense GQA decoders and conventional MoE. Using the formulas above (plus per-layer norms and the standard QK-norm additions where applicable), the counts reconcile with published figures to within rounding:

| Model | Formula result (total / active) | Published | Source |
| --- | --- | --- | --- |
| Llama 3.1 8B | 8.030B / 8.030B | 8.03B dense | [Llama31] |
| Llama 3.1 405B | 405.85B / 405.85B | 405B dense | [Llama31] |
| Qwen3-32B | 32.76B / 32.76B | 32.8B dense | [Qwen3] |
| Qwen3-30B-A3B | 30.53B / 3.35B | 30.5B / 3.3B | [Qwen3] |
| Mixtral 8x7B | 46.70B / 12.88B | 46.7B / 12.9B | [Mixtral] |
| Gemma 2 27B | 27.23B / 27.23B | 27.2B dense | [Gemma2] |
| DeepSeek-V3 (no MTP) | 671.03B / 37.55B | 671B / 37B | [DSV3] |

The DeepSeek-V3 match uses its real layer inventory: 3 dense layers, 58 MoE layers, 256 routed experts, top-8, one shared expert of width 2,048, MLA projections (query LoRA 1,536; KV LoRA 512; decoupled RoPE 64; head dims 128/128), and untied embedding and output head. Adding the 14B MTP module explains the 685B checkpoint size [DSV3].

### Where the baseline fails

The baseline assumes every layer is a full-attention, uniform-width, single-mixer layer. It breaks in seven concrete ways:

1. **No MLA.** `kv_width` describes attention KV heads, not a latent vector. It over-predicts DeepSeek-V3 cache by 57×. Its attention term assumes 128-dimensional QK and value heads (256 dims total), whereas MLA has a 192-dimensional QK score and a 128-dimensional value (320 dims total), so the same `n_h` under-predicts attention FLOPs by 20%.
2. **No layer heterogeneity.** It cannot express 5:1 local/global Gemma 4, alternating dense/MoE Maverick, 3:1 GDN Qwen3.5, or 3:1 KDA Kimi K3.
3. **No caps or sharing.** Sliding-window caches stop growing at `w`; chunked-attention caches stop at the chunk; `K=V` halves a layer's cache; cross-layer KV sharing makes some layers free; attention sinks add scalars, not tokens.
4. **No recurrent state.** Mamba-2/GDN/KDA/lightning layers have per-request fixed state whose size is independent of sequence length, plus convolution state.
5. **No MTP/draft/multimodal/conditional-memory buckets.** Total parameters, inference weights, training parameters, and per-token compute no longer describe the same set.
6. **No training recompute cost.** The memory formula already divides activations when activation checkpointing is on, but the FLOPs/time formula is unchanged. Full checkpointing adds roughly a third more FLOPs.
7. **Bias and norm coverage is narrow.** `attention_bias` adds Q, K, V biases only. GPT-OSS also has output-projection and MLP biases [GPTOSS]; sandwich-norm models add two more RMSNorm vectors per layer; QK-norm adds `2*head_dim` per layer when learned; Qwen2.5's QKV bias and Qwen3's bias-free QK-norm are both real variants [Qwen2.5][Qwen3].

### Notation for the rest of this report

| Symbol | Meaning |
| --- | --- |
| `L`, `L_A`, `L_R` | Total layers; attention layers; recurrent/linear layers (`L = L_A + L_R`) |
| `d` | Hidden size |
| `n_h`, `n_kv`, `d_h` | Query heads; KV heads; head dimension; `q_w = n_h d_h`, `kv_w = n_kv d_h` |
| `d_qk`, `d_v` | Per-head query/key score dimension and value dimension (both equal `d_h` for standard attention) |
| `V`, `I`, `g` | Vocabulary; FFN intermediate width; `g=3` gated (SwiGLU/GeGLU), `g=2` non-gated (ReLU²/GELU) |
| `E`, `k`, `I_e`, `s`, `I_s` | Routed experts; active routed experts per token; routed-expert intermediate; number of shared experts; shared-expert intermediate |
| `S`, `w`, `c` | Sequence length; sliding window; chunk size |
| `b_w`, `b_kv`, `b_s` | Bytes per weight, cache element, recurrent state element |
| `S_eff(l)` | Effective attention span at layer `l`: `S` global, `min(S,w)` sliding, roughly the chunk for chunked, `k*block + local` for top-k sparse |
| `N_total`, `N_active` | Parameters stored; parameters participating in one token's compute under the defined convention |

All generalized formulas below keep the current spec's **backward-compatible convention** when the model is a uniform dense GQA/MHA full-attention decoder.

---

## Shipped-model summary table

This table covers the concrete models used throughout the report. It is deliberately redundant with the family sections so that the platform team can use it as a catalogue reference. Rows with "(+ encoder)" count the vision/audio/perception encoder separately from the language backbone. `MTP` and `Engram` are included in footnotes rather than in `total/active` unless stated. Sources are keyed in the Sources section.

| Model (date) | Total / active params | Attention and layer pattern | Max context | Vocab | Noteworthy architecture features | Source |
| --- | --- | --- | --- | --- | --- | --- |
| **Llama 3.1 8B / 405B** (Jul 2024) | 8.03B dense / 405.9B dense | 32 / 126 layers; GQA 32Q/8KV and 128Q/8KV; `d_h=128` | 128K | 128,256 | Dense decoder; RoPE θ=500k, 128K training; SwiGLU; RMSNorm pre-norm; untied head | [Llama31] |
| **Llama 3.2 / 3.3** (Sep–Dec 2024) | 1B, 3B dense; 70B dense | Same Llama 3 dense family; GQA | 128K | 128,256 | Small dense on-device models (1B/3B); Llama 3.3 70B is dense 70B | [Llama31] |
| **Llama 4 Scout** (5 Apr 2025) | 109B / 17B | 48 layers; GQA 40Q/8KV; MoE 16 routed, top-1, plus shared expert; iRoPE: 36 RoPE chunked (8,192) + 12 NoPE global | 10M | 202,048 | First Llama MoE; early-fusion ViT; QK L2 norm on RoPE layers; attention temperature tuning; all 48 layers use MoE in Scout | [Llama4][Llama4-config] |
| **Llama 4 Maverick** (5 Apr 2025) | ~400B / 17B | 48 layers; GQA 40Q/8KV; 24 dense FFN layers alternating with 24 MoE layers (128 routed, top-1, plus shared expert); same iRoPE | 1M | 202,048 | Interleaved dense/MoE (every other layer); co-distilled from Behemoth; early-fusion ViT | [Llama4][Llama4-config] |
| **Llama 4 Behemoth** | ~2T / 288B (announced) | 16 experts | — | — | **Announced teacher model; not shipped as of 30 Dec 2026** | [Llama4] |
| **Qwen2.5-7B / 72B** (Sep 2024) | 7.6B / 72.7B dense | 28 / 80 layers; GQA 28Q/4KV and 64Q/8KV; `d_h=128` | 32K native; 128K YaRN | 152,064 | Dense; SwiGLU; RoPE θ=1M; QKV bias; pre-RMSNorm | [Qwen2.5] |
| **Qwen3-8B / 32B** (Apr 2025) | 8.2B / 32.8B dense | 36 / 64 layers; GQA 32Q/8KV and 64Q/8KV; `d_h=128` | 32K native; 131K YaRN | 151,936 | Dense; QK-norm; no QKV bias; thinking/non-thinking modes; 119 languages | [Qwen3] |
| **Gemma 2 27B** (Jun 2024) | 27.2B dense | 46 layers; GQA 32Q/16KV; `d_h=128`; alternating 1:1 local SWA 4,096 and global 8K | 8K | 256k | GeGLU; sandwich RMSNorm (pre+post); attention logit softcap 50, final softcap 30; tied embeddings | [Gemma2] |
| **Gemma 3 27B** (Mar 2025) | 27.4B incl. 0.4B vision | 62 layers; 5 local (SWA 1,024) : 1 global; GQA 32Q/16KV; `d_h=128` | 128K | 262,208 | QK-norm; no logit softcaps; sandwich RMSNorm; SigLIP vision encoder; dual RoPE bases (10k local, 1M global) | [Gemma3] |
| **Gemma 4 31B** (Apr 2026) | 30.7B dense (+550M vision) | 60 layers; 50 local (SWA 1,024, 32Q/16KV, `d_h=256`) + 10 global (32Q/4KV, `d_h=512`, **K=V**); final layer global | 256K | 262,144 | p-RoPE 0.25 only on global layers; QK-norm; sandwich RMSNorm; GeGLU; final logit softcap 30; tied embeddings; vision only (no audio) | [Gemma4] |
| **Gemma 4 26B-A4B** (Apr 2026) | 25.2B / 3.8B | 30 layers; 5:1 local/global; 128 routed experts, top-8, plus 1 shared; expert width 704 | 256K | 262,144 | Same hybrid attention family at MoE scale; 550M vision encoder | [Gemma4] |
| **Gemma 4 12B Unified** (Jun 2026) | 11.95B dense | 48 layers; 5:1 local/global; encoder-free multimodal | 256K | 262,144 | No separate vision/audio encoders: raw patches and 40 ms audio chunks projected directly (35M vision projection) | [Gemma4] |
| **Phi-4 14B** (Dec 2024) | 14.7B dense | 40 layers; GQA 40Q/10KV; `d_h=128` | 16K | 100,352 | RoPE θ=250k; SwiGLU; RMSNorm; untied; dense | [Phi4] |
| **SmolLM3-3B** (Jul 2025) | 3.08B dense | 36 layers; GQA 16Q/4KV; `d_h=128`; **NoPE every 4th layer** (9 NoPE, 27 RoPE) | 64K trained; 128K YaRN | 128,256 | Tied embeddings; SwiGLU; 11T training tokens; RoPE θ=5M | [SmolLM3] |
| **Mistral 7B v0.1/v0.3** (2023–24) | 7.24B dense | 32 layers; GQA 32Q/8KV; v0.1 SWA 4,096, v0.3 config full attention | 8K (v0.1); 32K (v0.3) | 32k | Dense; SwiGLU; RMSNorm; RoPE; v0.3 widened vocab to 32,768 and dropped SWA | [Mistral7B] |
| **Mistral Small 3.2 24B** (Jun 2025) | 24B dense (incl. Pixtral) | 40 layers; GQA 32Q/8KV; `d_h=128` | 128K | 131,072 | Dense + 24-layer Pixtral vision encoder; RoPE θ=1e9; full attention | [MistralSmall3.2] |
| **Muse Glimmer 30B** (Aug 2026) | ~29.6B dense incl. 1.8B encoder | 52 layers; 39 local SWA 2,048 (RoPE) + 13 global (NoPE); GQA 32Q/2KV; `d_h=128` | 131K | 202,048 | Gated attention; weightless QK-norm; sandwich RMSNorm; final softcap 20; SwiGLU; vision; Apache 2.0 | [MuseGlimmer] |
| **Mixtral 8x7B** (Dec 2023) | 46.7B / 12.9B | 32 layers; GQA 32Q/8KV; 8 experts top-2, width 14,336 | 32K | 32,000 | First widely shipped open MoE; no shared experts; full attention | [Mixtral] |
| **Mixtral 8x22B** (Apr 2024) | ~141B / 39B | 56 layers; GQA 48Q/8KV; 8 experts top-2, width 16,384 | 64K | 32,000 | Scaled sparse MoE; same recipe | [Mixtral] |
| **OLMoE-1B-7B** (Sep 2024) | 6.9B / 1.3B | 16 layers; MHA 16Q/16KV; 64 experts top-8, width 1,024, no shared | 4K | 50,304 | Fully open data/code; QK-norm; router z-loss 0.001; load-balance loss 0.01 | [OLMoE] |
| **DeepSeek-V3 / R1** (Dec 2024/Jan 2025) | 671B / 37B main; +14B MTP weights in checkpoint | 61 layers: 3 dense + 58 MoE; 256 routed top-8 + 1 shared (width 2,048); MLA 128 heads, `kv_lora=512`, RoPE 64, nope 128, v 128 | 128K | 129,280 | Fine-grained MoE; sigmoid gating; aux-loss-free bias balancing; node-limited routing; FP8; MTP module with 1 extra MoE layer | [DSV3][DSR1] |
| **Qwen3-235B-A22B** (Apr 2025) | 235B / 22B | 94 layers; GQA 64Q/4KV; 128 experts top-8, width 1,536, **no shared expert** | 32K native; 128K YaRN | 151,936 | QK-norm; global-batch load balancing; dense attention; 94 layers | [Qwen3] |
| **Qwen3-30B-A3B** (Apr 2025) | 30.5B / 3.3B | 48 layers; GQA 32Q/4KV; 128 experts top-8, width 768, no shared | 32K native; 128K YaRN | 151,936 | Distilled small MoE; QK-norm; no shared expert | [Qwen3] |
| **Qwen3-Next-80B-A3B** (Sep 2025) | 80B / 3.0B | 48 layers = 36 GDN + 12 gated full attention in 3:1 pattern; full attention 16Q/2KV, `d_h=256`, partial RoPE 0.25 | 262K native; 1.01M YaRN | 151,936 | 512 experts top-10 + 1 shared (width 512); MTP; GDN with QK 16 / V 32 heads, `d_h=128` | [Qwen3-Next] |
| **Qwen3.5-397B-A17B** (Feb 2026) | 397B / 17B | 60 layers = 45 GDN + 15 gated full attention (3:1); full attention 32Q/2KV, `d_h=256`, partial RoPE 0.25 | 262K native; 1.01M YaRN | 248,320 | 512 experts top-10 + 1 shared (width 1,024); MTP; native text/image/video; GDN V 64 heads, QK 16, `d_h=128` | [Qwen3.5] |
| **Qwen3.5-122B-A10B / 35B-A3B / 9B / 4B** (Feb 2026) | 122B/10B; 35B/3B; 9B dense; 4B dense | 48 / 40 / 32 / 32 layers; all 3:1 GDN:full attention; full-attn head 256 | 262K | 248,320 | 122B: 256 experts top-8 + 1 shared (width 1,024); 35B: 256 experts top-8 + 1 shared (width 512); 9B/4B dense GDN hybrids; 4B ties embeddings | [Qwen3.5] |
| **Kimi K2** (Jul 2025) | 1.04T / 32.6B | 61 layers: 1 dense + 60 MoE; 384 routed top-8 + 1 shared (width 2,048); MLA 64 heads, `kv_lora=512` + 64 RoPE | 128K | 163,840 | MuonClip + QK-Clip (τ=100); 15.5T tokens; 8 of 384 experts; No MTP (`num_nextn_predict_layers=0`) | [KimiK2] |
| **Kimi K2.5** (27 Jan 2026) | ~1T / 32B | Same K2 61-layer MLA/MoE backbone; adds MoonViT-3D native vision | 256K | ~160K | Continual pretraining on ~15T mixed text/vision tokens; agent swarm | [KimiK2.5] |
| **Kimi Linear 48B-A3B** (Oct 2025) | 48B / 3B | 27 layers = 20 KDA + 7 MLA (3:1 plus final global); MLA NoPE, 32 heads | 1M | 163,840 | KDA with channel-wise decay; 256 routed top-8 + 1 shared (width 1,024); 3:1 hybrid proven at 48B | [KimiLinear] |
| **Kimi K3** (Jul 2026) | 2.78T / 104.2B | 93 layers = 69 KDA + 24 Gated MLA (3:1 plus final global); MLA `kv_lora=512`, NoPE all layers, 96 heads | 1M | 160K | Stable LatentMoE: 896 routed top-16 + 2 shared, latent width 3,584, expert width 3,072; SiTU-GLU; Attention Residuals; native vision | [KimiK3] |
| **GPT-OSS-120B / 20B** (Aug 2025) | 117B / 5.1B; 21B / 3.6B | 36 / 24 layers; alternating 1:1 local SWA 128 and global; GQA 64Q/8KV, `d_h=64`; 128 / 32 experts top-4 (width 2,880), **no shared** | 131K (YaRN from 4K) | 201,088 | Learned per-head attention sink; SwiGLU limit 7; biases on attention and MLP; MXFP4 checkpoint; 50% local/global | [GPTOSS] |
| **GLM-5** (Feb 2026) | 744B / 40B | 78 decoder layers (3 dense + 75 MoE) + 1 MTP module per config; 256 experts top-8 + 1 shared (width 2,048); DSA: MLA 64 heads, QK 192+64, V 256, `kv_lora=512`, indexer 32 heads × 128, top-2048 | ~200K | 154,880 | DeepSeek Sparse Attention; 3 shared-parameter MTP steps in training; 28.5T tokens; reported total includes MTP and excludes embeddings/head | [GLM5] |
| **MiniMax-Text-01 / M1** (Jan/Jun 2025) | 456B / 45.9B | 80 layers = 70 Lightning Attention + 10 softmax (7:1); 32 experts top-2, width 9,216; 64 heads × 128 | 1M train; 4M inference | — | Pure linear-attention hybrid at scale; ViT-L/14 for VL-01 | [MiniMax01] |
| **MiniMax-M2** (Oct 2025) | ~230B / ~10B | 62 layers; full GQA 48Q/8KV, `d_h=128`; 256 experts top-8; sigmoid gating; QK-norm; partial RoPE | 192K | 200,064 | Reverted from Lightning Attention to full attention; MTP module; agent-focused | [MiniMaxM2] |
| **MiniMax M3** (Jun 2026) | ~428B / ~23B | 60 layers: 3 dense full-attention + 57 MSA (block-sparse GQA over 128-token blocks); GQA 64Q/4KV, `d_h=128`; 4 index heads × 128; up to 16 blocks/group (incl. forced local block) | 1M | 200,064 | 128 experts top-4 + 1 shared (width 3,072); sigmoid routing with bias; QK-norm; partial RoPE 0.5; config has `num_nextn_predict_layers: 1` (MTP weight release not stated on the card; unverified) | [MiniMaxM3] |
| **DeepSeek-V4-Pro / Flash** (24 Apr 2026) | Pro 1.6T / 49B; Flash 284B / 13B | 61 / 43 layers; first 2 layers HCA (Pro) or SWA (Flash), then alternating CSA (m=4, top-k 1,024/512) and HCA (m'=128); shared K=V MQA, 128/64 heads, `d_h=512`; SWA 128 every layer | 1M | 129,280 | `sqrt(softplus)` gating; hash routing first 3 layers; 384/256 routed top-6 + 1 shared (width 3,072/2,048); mHC 4 streams; partial RoPE 64; MTP; FP4 experts | [DSV4] |
| **DeepSeek-V4.1-Flash** (Sep 2026) | 552B backbone + 196B Engram; 8B prefill / 16B decode | 40 layers = 20-layer causal encoder + 20-layer decoder; pure CSA2 (m=2 encoder, m=1 decoder, top-512) + SWA 128 every layer; 384 routed top-6 + 1 shared | 1M | 129,280 | Causal Encoder–Decoder (CED); FP4 global KV (890 B/token); SWA bounded replay; Engram at layers 1 and 14; DSpark 3-block semi-AR drafter; multimodal | [DSV4.1] |
| **Mistral Large 3** (Dec 2025) | 675B / 41B incl. 2.5B vision; 673B / 39B language | 61 layers (3 dense + 58 MoE); 128 routed top-4 + 1 shared (width 4,096); MLA 128 heads, `q_lora=1,536`, `kv_lora=512`, QK 128+64, V 128 | 256K (config max 294,912) | 131,072 | Granular MoE; MLA; YaRN + Llama-4-style attention scaling; Apache 2.0; 2.5B vision encoder | [Mistral3] |
| **Mistral Large 4** (Oct 2026) | ~1.0–1.05T / 49B excl. embed/head; 52B incl. | 72 layers; first layer dense, 71 MoE layers (128 routed top-4 + 1 shared, width 6,144); MLA (no Q LoRA, `kv_lora=512`, RoPE 64); DSA top-2,048 (44 indexer layers, 28 reuse); layers 39, 43, …, 71 reuse layer 35's KV latent; every 4th layer NoPE | 1M | 204,800 | LeRoPE (YaRN + learned per-frequency), SSMax length-dependent query scaling, softcap 30, 1.6B Pixtral vision | [MistralLarge4] |
| **Muse Spark Open** (15 Oct 2026) | 816B / 42B | 62 layers; GQA 128Q/16KV, `d_h=64`; gated attention + QK-norm; 256 experts top-8, width 4,096; full attention every layer | 1M | 202,048 | Native text/image/video/audio input, text output; 1.8B perception encoder + audio encoder; untied embeddings (1.66B each); 8 of 256 routed experts; ~250 KB/token KV BF16 | [MuseSpark] |
| **DiffusionGemma** (10 Jun 2026) | 25.2B / 3.85B | 30 layers; Gemma 4 26B-A4B backbone (5:1 local/global, 128 experts top-8 + 1 shared); block diffusion in 256-token canvases | 256K config | 262,144 | Causal encoder + bidirectional decoder share one set of weights; max 48 denoising steps, ~12 average; +7.8M self-conditioning MLP; Apache 2.0 experimental | [DiffusionGemma] |
| **LLaDA2.0-mini / flash** (Dec 2025) | 16B / 1.4B; 100B / 6.1B | 20 / 32 layers; 256 routed experts top-8 + 1 shared; MoE block diffusion, bidirectional attention; 32K config max | 32K config | 157,184 | Open diffusion MoE; 20 layers mini / 32 flash; converted from AR Ling 2.0; DPO/block-diffusion SFT | [LLaDA2] |

**Reading notes on the table.** (1) Llama 4 Scout/Maverick are MoE; there is no dense Llama 4. (2) Llama 4 Scout's "shared expert" and all-layer MoE layout follow Meta's fairseq2 config and the Hugging Face Llama 4 write-up [Llama4-config][Llama4]. (3) Qwen3.5 has a 397B MoE flagship and a 9B/4B dense-hybrid tier; the model card gives 397B for the language model, while HF safetensors metadata reports ~403B parameters for the checkpoint, so the two totals use different buckets. (4) "Mixtral 8x22B" has 141B total/39B active in Mistral's materials; the config-based arithmetic gives 140.6B/39B. (5) For GLM-5, the HF config has 78 decoder layers (3 dense + 75 MoE) and `num_nextn_predict_layers: 1`; the paper's text says layer count was "reduced to 80" in one place, while its hyperparameter table lists 3 dense, 75 MoE and 1 MTP layer. This report uses the config's 78 decoder layers plus the MTP module.

---

## 1. Dense decoder-only transformers

### 1.1 What "dense" means in 2026

A dense decoder uses the same active FFN path for every token: no routed experts, so total and active parameters are identical (apart from optional encoder/MTP parameters). Dense models remain the dominant choice below roughly 15B parameters and for on-device or single-GPU deployment, because they are simple to quantize, shard, and serve. At 24–31B, dense models are still competitive: Gemma 4 31B and Muse Glimmer 30B are 2026 releases, and Gemma 4 31B was reported by Google as the leading dense open model on Arena as of mid-2026 [Gemma4][MuseGlimmer].

### 1.2 The named families

- **Llama 3 family (Meta).** Llama 3.1 8B, 70B, and 405B are dense decoders with GQA, SwiGLU, RMSNorm, RoPE, no attention bias, and untied embeddings/head (8B and 405B verified; the 8B/405B formulas reproduce 8.03B and 405.9B) [Llama31]. Llama 3.2 added dense 1B and 3B models; Llama 3.3 70B is dense. **Llama 4 Scout and Maverick are MoE, not dense** [Llama4]. Llama 4 uses early-fusion vision, iRoPE, and image/video input, but its text backbone is a MoE Transformer.
- **Qwen2.5 (Alibaba).** Dense 0.5B–72B plus MoE variants. Representative dense shapes: 7B = 28 layers, `d=3584`, 28 Q/4 KV, `I=18,944`, vocab 152,064, 32K native with 128K YaRN; 72B = 80 layers, `d=8192`, 64 Q/8 KV, `I=29,568`. Qwen2.5 uses QKV bias, SwiGLU, pre-RMSNorm, and RoPE; no QK-norm [Qwen2.5].
- **Qwen3 (Alibaba).** Dense 0.6B, 1.7B, 4B, 8B, 14B, 32B plus MoE 30B-A3B/235B-A22B. Qwen3-8B: 36 layers, `d=4096`, 32 Q/8 KV, `I=12,288`; Qwen3-32B: 64 layers, `d=5120`, 64 Q/8 KV, `I=25,600`. Qwen3 removed Qwen2's QKV bias and added **QK-norm** (RMSNorm on per-head Q and K) to stabilize large learning rates; native context 32K, validated to 131K with YaRN plus dual chunk attention [Qwen3].
- **Qwen3.5 dense tier (2026).** Qwen3.5-9B and 4B are *not* plain attention decoders: they are 3:1 hybrids of Gated DeltaNet layers and gated full attention layers (24 GDN + 8 full for 32 layers) with dense SwiGLU FFNs. They matter here because they occupy the "dense SLM" tier and share the full-attention head shape (`d_h=256`, 16 Q / 4 KV, partial RoPE 0.25) of the MoE flagship [Qwen3.5].
- **Gemma 2 / 3 / 4 (Google DeepMind).** All three generations are dense-first (Gemma 4 adds a 26B-A4B MoE variant) and have distinctive interleaved attention:
  - Gemma 2 2B/9B/27B: 1:1 local SWA (4,096) and global (8K) layers, GeGLU [GLUVariants], sandwich RMSNorm, attention softcap 50, final softcap 30, GQA, tied embeddings [Gemma2].
  - Gemma 3 1B/4B/12B/27B: 5:1 local (1,024) to global layers, QK-norm, no softcaps, sandwich RMSNorm, SigLIP vision encoder, 128K context (1B is 32K) [Gemma3].
  - Gemma 4 E2B/E4B/12B/31B (dense) + 26B-A4B (MoE): 5:1 local/global (4:1 for E2B), sliding window 1,024 for larger models (512 for E2B/E4B), **K=V in global layers** (except E2B/E4B, which use cross-layer KV sharing at 20/35 and 18/42 ratios), p-RoPE 0.25 on global layers, QK-norm, sandwich RMSNorm, GeGLU, final softcap 30 [Gemma4]. E2B/E4B use per-layer embeddings (effective 2.3B/4.5B out of 5.1B/8B total). Gemma 4 12B Unified is encoder-free: raw image patches and 40 ms audio chunks are projected directly into the language backbone.
- **Phi-4 (Microsoft).** Phi-4 14B: 40 dense layers, `d=5120`, 40 Q/10 KV, `d_h=128`, `I=17,920`, vocab 100,352, 16K context, RoPE θ=250k, SwiGLU, RMSNorm, untied head, no attention bias [Phi4]. Phi-4-mini/multimodal variants exist in the family but are not detailed here.
- **SmolLM3 (Hugging Face).** SmolLM3-3B: 3.08B dense, 36 layers, `d=2048`, 16 Q/4 KV, `I=11,008`, vocab 128,256, tied embeddings; RoPE omitted on every fourth layer (9 NoPE layers), trained at 4K→32K→64K and extended to 128K with YaRN; pre-trained on ~11T tokens [SmolLM3]. This is the clearest SLM example of **RNoPE-style layer interleaving**.
- **Mistral.** Mistral 7B (Sep 2023) was 7.24B dense, 32 layers, `d=4096`, 32 Q/8 KV, `I=14,336`, vocab 32,000; **v0.1 used sliding-window attention 4,096, while v0.3's config sets `sliding_window: null` and supports 32K context** [Mistral7B]. Mistral Small 3.2 24B (Jun 2025) is dense: 40 layers, `d=5120`, 32 Q/8 KV, `I=32,768`, 128K context, plus a 24-layer Pixtral vision encoder; RoPE θ=1e9 [MistralSmall3.2]. Mistral's 2025–26 flagship MoE line is Mistral Large 3 (675B/41B) and Mistral Large 4 (~1T/49B) [Mistral3][MistralLarge4].
- **Muse Glimmer 30B (Meta, 2026).** After Llama 4, Meta's next open dense model is Muse Glimmer (10 Aug 2026, Apache 2.0): 52 layers, `d=6656`, 32 Q/2 KV (16:1 GQA), `d_h=128`, SwiGLU `I=19,968`, vocab 202,048, 128K+ context. Its attention pattern is 3 local SWA 2,048 (RoPE θ=500k) layers followed by 1 global NoPE layer, with gated attention, weightless QK-norm, sandwich norms, and final softcap 20 [MuseGlimmer]. It is the 2026 dense counterpart to the Llama 3 lineage.

### 1.3 Dense parameter and FLOP formulas

For one uniform dense layer:

```text
P_attn(l)  = 2*d*(n_h*d_h + n_kv*d_h) + bias_terms
P_ffn(l)   = g*d*I,  g=3 gated, 2 non-gated
P_norm(l)  = n_norm*d, n_norm=2 pre-norm, 4 sandwich
P_qk(l)    = 2*d_h if learned QK-norm, else 0
P_layer(l) = P_attn + P_ffn + P_norm + P_qk + small extras

N_total = N_active
        = V*d (embedding)
        + (0 if tied else V*d) (LM head)
        + L*P_layer + d (final norm)
        + (encoders, if any)
```

Important details that are easy to miss:

- **Gated FFN width.** Config values such as `intermediate_size=36864` (Gemma 2 27B) are *per gate/up projection*, not a fused width. The formula is `3*d*I`; Gemma 2's paper lists the fused gate+up width as 73,728. Using `2*d*I` for SwiGLU/GeGLU undercounts the MLP by one third.
- **GQA ratios are not all 8:1.** Llama 3.1 8B is 4:1 (32/8), Llama 3.1 70B is 8:1 (64/8), Llama 3.1 405B is 16:1 (128/8), Gemma 2/3 27B are 2:1 (32/16), Llama 4 is 5:1 (40/8), GPT-OSS is 8:1 (64/8), Gemma 4 31B local is 2:1 (32/16) and global is 8:1 (32/4), and Muse Glimmer is 16:1 (32/2). The formula handles all of them through `n_h`, `n_kv`, `d_h`.
- **Tied embeddings.** SmolLM3, Gemma 2/3, Gemma 4, and Muse Glimmer 30B tie input and output embeddings; Llama 3.1, Qwen2.5/3, Phi-4, and Mistral 7B are untied. Tying saves `V*d` (525M for Llama 3.1 8B's 128k×4096 vocabulary)—large for SLMs, under 1% for trillion-parameter models.
- **Attention bias.** Qwen2.5 uses QKV biases; Qwen3 removed them. GPT-OSS sets `attention_bias: true` and also has MLP biases; the current planner's `q_width + 2*kv_width` term captures the QKV case but not the output-projection or MLP biases [Qwen2.5][Qwen3][GPTOSS].
- **QK-norm.** When learned per head-dimension vector, QK-norm adds `2*d_h` per layer (e.g. 256 parameters for `d_h=128`), negligible for counts but important for exactness. Llama 4 Scout uses parameter-free L2 normalization on RoPE layers, which adds zero parameters [Llama4].
- **Per-layer embeddings.** Gemma 4 E2B/E4B add a second embedding table feeding every layer (the "Einsums" column in the Gemma 4 report): this is `V * d_ple` per layer or equivalent, and is why "effective 2.3B" models store 5.1B parameters. Do not model them as ordinary dense 2.3B models [Gemma4].
- **Output logit soft-capping** adds no parameters; it affects training/inference logits and stability, not the count.

For a uniform dense decoder, the current planner's `flops_per_token` and `kv_cache_bytes_per_token` are exact in structure. They stop being exact as soon as layers differ, attention is latent or windowed, or embeddings are tied differently per component.

### 1.4 Practical takeaway

Dense models should remain the **default, zero-flag path**, but the planner should stop assuming that "dense" implies "uniform full attention." A 31B Gemma 4 dense model already needs 10 global + 50 local layers with different head dimensions; a 9B Qwen3.5 dense model needs 24 GDN + 8 attention layers. Dense/MoE is a separate axis from uniform/heterogeneous attention.

---

## 2. Attention variants in production

### 2.1 MHA, GQA, and MQA

Let `n_h` be query heads and `n_kv` the number of key/value heads. `n_kv = n_h` is MHA, `n_kv = 1` is MQA, and `1 < n_kv < n_h` (with `n_kv` dividing `n_h`) is GQA [MQA][GQA].

```text
P_attn(GQA/MHA/MQA) = 2*d*(n_h + n_kv)*d_h
                      + q-bias(n_h*d_h) + k-bias(n_kv*d_h)
                      + v-bias(n_kv*d_h) + o-bias(d)
cache_elements_per_token_per_layer = 2*n_kv*d_h   (K and V)
```

- GQA is the default for nearly every 2024–26 dense model. It cuts KV cache by `n_h/n_kv` and reduces KV projection FLOPs/parameters, at some quality cost relative to MHA that is small at moderate group sizes. Llama 3.1 405B's 16:1 ratio is the aggressive end; Mistral/Llama 3.1 8B use 4:1; most 2025–26 models use 4:1–8:1.
- MQA still appears in older shipped models (Falcon-7B has 71 query heads and 1 KV head; PaLM used MQA) and in RecurrentGemma's local attention blocks [Falcon2][MQA][RecurrentGemma]. No 2026 frontier open model in this survey uses MQA for all layers. Treat MQA as the `kv_heads=1` endpoint of the same formula, not a separate architecture.

### 2.2 Multi-head Latent Attention (MLA)

MLA, introduced in DeepSeek-V2, compresses K and V into a low-rank latent vector `c_KV` and keeps a small decoupled RoPE key `k^R` shared across heads [DSV2][DSV3]. At inference, the KV up-projections are absorbed into the query and output projections; the cache stores only the latent and the RoPE key.

```text
Query path:
  c_Q = W_DQ h                       (d -> r_q)                if q_lora_rank > 0
  (q^C, q^R) = split(W_UQ c_Q)       (r_q -> n_h*(d_nope + d_rope))
  q^R = RoPE(q^R)
  # if q_lora_rank = 0: (q^C, q^R) = split(W_Q h)
KV path:
  [c_KV ; k^R] = W_DKV h              (d -> r_kv + d_rope)
  k^R = RoPE(k^R)                     (shared across heads)
  k^C = W_UK c_KV                     (r_kv -> n_h*d_nope)
  v   = W_UV c_KV                     (r_kv -> n_h*d_v)
Output:
  o   = W_O concat_h(heads)           (n_h*d_v -> d)

P_MLA = [d*r_q + r_q + r_q*n_h*(d_nope+d_rope)]   # if r_q>0; else d*n_h*(d_nope+d_rope)
      + d*(r_kv + d_rope) + r_kv
      + r_kv*n_h*(d_nope + d_v)
      + n_h*d_v*d
      + optional q/k norms, output gate, indexer

KV elements per token per layer = r_kv + (d_rope if RoPE is used else 0)
                                  + indexer-key dimension if a sparse indexer caches its own key
```

- **DeepSeek-V2/V3/R1 numbers:** `r_kv=512`, `d_rope=64`, `d_nope=128`, `d_v=128`, `r_q=1536`, `n_h=128` (V3). This gives **576 cache elements per layer per token** (equivalent to GQA with only 2.25 KV groups for the same 128-dimensional heads), versus 32,768 for MHA with 128 KV heads or 2,048 for GQA-8 [DSV2][DSV3].
- **DeepSeek-V3 cache:** 61 layers × 576 × 2 bytes = **70,272 bytes/token (68.625 KiB)**. At 128K that is **8.58 GiB**; at 1M, 68.6 GiB. A misconfigured GQA formula with 128 KV heads would be 57× larger.
- **Kimi K2:** 64 heads, same 512+64 cache shape, 61 layers; cache is 68.625 KiB/token in BF16 [KimiK2].
- **GLM-5:** MLA with 64 heads, `qk_head_dim=256` (192 nope + 64 rope), `v_head_dim=256`, `kv_lora=512`, plus DSA indexer (32 query heads, head dim 128, top-2048). Its MLA cache is 576 elements/layer/token before adding indexer K per layer [GLM5].
- **Mistral Large 4:** 72 MLA layers, no query LoRA (direct Q projection), `kv_lora=512`, 64 RoPE dimensions; 44 layers own a DSA indexer and 28 reuse indices; 9 layers (39, 43, …, 71) reuse layer 35's KV latent. Cache accounting must therefore count 63 owned KV caches plus 44 indexer caches, not 72 × 576 [MistralLarge4].
- **Kimi Linear/K3 NoPE MLA:** MLA with no RoPE at all (`mla_use_nope: true`). The cached width is just `kv_lora_rank=512`, with no 64-dimensional RoPE key; Kimi K3's 24 MLA layers therefore add 24 KiB/token in BF16 [KimiLinear][KimiK3].
- **DSA and other sparse MLA variants** keep the latent KV cache per token but add a small indexer key cache and reduce attention FLOPs via top-k selection (§2.6). Do not confuse the saved compute with the cache: DSA still stores the MLA cache unless compression is added.

**A note on the famous "93.3%" MLA number.** DeepSeek-V2's headline "93.3% KV cache reduction" is relative to DeepSeek 67B and includes both MLA/layer-count changes and the deployed 6-bit KV quantization; pure structural MLA at equal BF16 precision is about 82% smaller than DeepSeek 67B's GQA-8 cache and about 98.2% smaller than an equal-head MHA at the same layer count [DSV2]. For planning, use the element formula, not the headline.

### 2.3 Sliding-window, local/global, chunked, K=V, and KV sharing

These techniques reduce the cache of selected layers without changing how many heads exist.

| Pattern | What the layer sees | Cache per token for that layer | Examples |
| --- | --- | --- | --- |
| Global full attention | All previous tokens | `2 * n_kv * d_h * b_kv` (grows with `S`) | Every Llama 3 layer; all layers of Muse Spark Open |
| Sliding-window attention (SWA) | Previous `w` tokens | `2 * n_kv * d_h * b_kv` up to `w` tokens; constant thereafter | Gemma 2 (w=4096), Gemma 3/4 (w=1024; 512 for E2B/E4B), GPT-OSS (w=128), Muse Glimmer (w=2048) |
| Chunked attention | Tokens in the current non-overlapping chunk of size `c` | Capped at `c` tokens per layer for active generation | Llama 4 RoPE layers, `c=8192` |
| K=V global | As full attention, but the K tensor is reused as V | `n_kv * d_h * b_kv` (half) | Gemma 4 global layers (12B/26B-A4B/31B) |
| Cross-layer KV sharing | As full attention, reading a prior layer's K/V | 0 for recipient layers | Gemma 4 E2B/E4B (20/35 and 18/42 layers); Mistral Large 4 (layers 39, 43, …, 71 reuse layer 35) |

The general cache arithmetic is:

```text
B_kv(S) = sum_{l in attention layers} b_kv,l * c_l * span_l(S)

c_l = 2*n_kv,l*d_h,l for standard attention
      n_kv,l*d_h,l for K=V layers
      r_kv,l + (rope dim if any) + indexer key dims for MLA/DSA layers

span_l(S) = S                    global
          = min(S, w_l)          sliding window
          = min(S, chunk_l)      chunked attention (completed chunks are no longer visible)
```

Here `chunk_l` is the chunk size of layer `l`; it is separate from the cache width `c_l` above.

Parameters are unchanged by SWA/chunking; K=V and KV sharing remove projection parameters on recipient layers (or reduce K/V to one projection), and attention sinks add `n_h` scalars per layer. Compute changes as well as cache:

```text
training attention term per layer ≈ 6 * n_h * span_l(S) * (d_qk + d_v)
forward decode attention per token ≈ 2 * n_h * span_l(S) * (d_qk + d_v)
```

For chunked attention, prefill over a sequence of `S` tokens is `O(S*c)` rather than `O(S^2)` because only within-chunk pairs are computed; for sliding-window it is `O(S*w)` once `S>w`. This is why Gemma 3's 5:1 local/global pattern cuts both long-context attention FLOPs and KV cache by roughly the same ~6× factor (each is dominated by the global-layer share once `S>>w`), while adding a fixed local-cache term.

**The 2026 trend is not "all sliding window."** Gemma 4, Gemma 3, Gemma 2, GPT-OSS, Llama 4, and Muse Glimmer use local/global mixes. But **Muse Spark Open** uses full attention on all 62 layers and reports ~250 KB/token BF16, ~266 GB at 1M [MuseSpark]. Attention choice is a capability/efficiency trade, not a universal law.

### 2.4 QK-norm and attention logit stability

- **QK-norm** applies RMSNorm (or parameter-free L2 norm) to queries and keys per head before the dot product. Learned QK-norm adds `2*d_h` parameters per layer; parameter-free L2 norm adds none. It is used by Qwen3 (dense and MoE), Gemma 3 and Gemma 4, OLMoE, and Llama 4 Scout's RoPE layers; Qwen3 removed QKV bias at the same time [Qwen3][Gemma3][Gemma4][OLMoE][Llama4].
- **Why it matters for planning:** QK-norm changes no FLOPs of consequence and no KV cache width. It does mean a config that has `q_norm`/`k_norm` weights will not match a parameter count computed without the `2*d_h` per-layer term, and its presence usually correlates with bias-free attention.
- **Kimi K2's QK-Clip** is a different mechanism: training-time weight rescaling after the optimizer step, no inference effect (§5.3).

### 2.5 Attention sinks

Attention sinks let a head put excess probability mass on "no token." GPT-OSS uses a learned scalar sink logit per query head and layer: softmax is computed over real keys plus one extra sink logit, and the sink's contribution is discarded before multiplying by V [GPTOSS][StreamingLLM]. DeepSeek-V4 also uses learnable sink logits in its core CSA/HCA attention [DSV4].

- Parameters: `n_h` scalars per layer (GPT-OSS-120B: 64 per layer × 36 = 2,304 scalars; negligible).
- Cache: **none**—the sink is a scalar, not a stored K/V token. This is often confused with StreamingLLM-style sink *tokens*, which would add `n_sink * c_l` cache elements per layer.
- Compute: negligible, though the softmax denominator has one extra term and the implementation must handle it in fused kernels.
- Example: GPT-OSS pairs a 128-token sliding window with learned sink logits, which lets the local layers discard old tokens without forcing probability mass onto early tokens [GPTOSS].

### 2.6 Sparse and compressed global attention (2025–2026 production)

These architectures keep attention over the *full* context conceptually but attend to a selected or compressed subset. They need extra fields and cache terms that the current spec does not have.

- **DeepSeek Sparse Attention (DSA)** (GLM-5, Mistral Large 4; DSA was developed in DeepSeek's V3.2 line, which V4 uses as its efficiency baseline): a lightweight indexer scores preceding tokens (or blocks) with a few query heads and selects top-`k` positions; core MLA attention runs only over those positions. GLM-5 config: 32 index heads, index head dim 128, top-2048. Mistral Large 4: 32 index heads, top-2048, 44 indexer layers and 28 index-reuse layers [GLM5][MistralLarge4]. Cost model: main KV cache still `r_kv + rope` per token per owned layer; plus an indexer key cache per owning layer (typically `c_I` elements/token), plus indexer QK/top-k cost proportional to the visible context, while core attention cost is proportional to `top_k` (plus local window).
- **MiniMax Sparse Attention (MSA)** (MiniMax-M3): block-sparse GQA. KV is split into 128-token blocks; a 4-head indexer with head dim 128 scores blocks; up to 16 blocks of 128 tokens (2,048 tokens total, including a forced local block) are selected per GQA group; the first three layers are dense full attention [MiniMaxM3]. Cache = full GQA KV cache (all 60 layers) + small indexer key cache; decode attention cost is roughly constant in context, but indexer scoring still grows with context unless co-designed kernels prune it.
- **Compressed Sparse Attention / Heavily Compressed Attention (CSA/HCA)** (DeepSeek-V4): CSA compresses KV over every `m=4` tokens into one 512-dimensional entry and then applies DSA top-k selection (top-1024 for Pro, top-512 for Flash); HCA compresses every `m'=128` tokens into one entry with *dense* attention over compressed entries. Every layer also has a 128-token local sliding-window branch; core attention uses a single shared K=V head (MQA-style) with `d_h=512` [DSV4]. The V4 paper reports at 1M context: Pro uses 27% of V3.2's per-token inference FLOPs and 10% of its KV cache; Flash uses 10% of FLOPs and 7% of cache.
- **Compressed Sparse Attention 2 + Causal Encoder–Decoder (CSA2/CED)** (DeepSeek-V4.1-Flash): pure CSA2, cross-layer KV and index reuse, FP4 main KV, and a 20-layer causal encoder plus 20-layer decoder where decoder global KV is projected from the encoder's final hidden state. Reported global KV cache: **890 bytes/token**, about 1/4 of V4-Flash; SWA caches are reconstructed by replay and not persisted [DSV4.1].
- **Planning implication:** these models are not simple "FLOPS = 6N + 12LqS" systems. They are frontier-relevant but should be P1/P2 after MLA, local/global, and indexer-cache fields exist.

### 2.7 NoPE, partial RoPE, and RoPE scaling

- **RoPE** rotates query/key pairs by position-dependent angles [RoPE]. **NoPE** omits positional rotation in selected layers, relying on other layers and data to carry order [NoPE]; **partial RoPE** rotates only a fraction of each head's dimensions.
- **Shipped patterns:**
  - SmolLM3: RoPE removed on every 4th layer (9 of 36) [SmolLM3].
  - Llama 4 iRoPE: 3 RoPE layers with **chunked attention of 8,192** followed by 1 NoPE layer with full causal attention; attention temperature tuning on NoPE layers [Llama4].
  - Gemma 4: standard RoPE on local layers, **p-RoPE 0.25** on global layers (`d_h=512`; only 128 dims rotated), and 1M/10k bases on global/local [Gemma4].
  - Qwen3.5: partial RoPE 0.25 on full-attention layers (64 of 256 dims), multi-axis M-RoPE sections for text/image/video [Qwen3.5].
  - Kimi Linear/K3: MLA with NoPE everywhere; Kimi K3 relies on KDA layers and Attention Residuals for order and distance [KimiLinear][KimiK3].
  - Muse Glimmer: RoPE on local SWA layers only; global layers are NoPE [MuseGlimmer].
  - DeepSeek-V4: decoupled partial RoPE on 64 of 512 dimensions, with reverse rotation applied to attention outputs [DSV4].
  - Mistral Large 4: every 4th layer NoPE, "LeRoPE" (YaRN plus learned per-frequency multiplier) on the rest [MistralLarge4].
- **RoPE scaling methods:**
  - **Position interpolation (PI)** linearly compresses positions into the trained range [PI].
  - **NTK-aware scaling** raises the RoPE base (theta) so lower frequencies stretch more slowly, reducing phase extrapolation error without fine-tuning in many cases; YaRN formalizes this frequency-dependent scaling with a ramp.
  - **YaRN** combines frequency interpolation with an attention temperature scale and is the dominant 2024–26 extension: DeepSeek-V3 uses YaRN from original 4,096 to 128K (factor 40 in config, max positions 163,840); GPT-OSS uses YaRN factor 32 from 4,096 to 131,072; Qwen3 uses YaRN to 131K; Qwen3.5 uses YaRN factor 4 from 262,144 to ~1.01M; Muse Glimmer is validated to 131K without an inference-time YaRN claim [YaRN][DSV3][GPTOSS][Qwen3][Qwen3.5][MuseGlimmer].
- **Length-extrapolation practice (what planners should record):**
  1. `trained_context` and `extension_method` (none, PI, NTK, YaRN with factor and original max, dual-chunk attention, NoPE layers) are separate from the `context` field. A model's advertised 128K may be 32K trained plus YaRN; 1.01M may be 262K native plus YaRN.
  2. Static YaRN can hurt shorter prompts; Qwen3.5's own model card recommends changing the YaRN factor for the target length and only enabling it when long context is needed [Qwen3.5].
  3. NoPE/partial-RoPE layers often do the long-range work while RoPE layers stay local/chunked. The planner should not assert "RoPE base = context" or "NoPE = no context."
  4. Long-context quality is not implied by cache fit: Llama 4 Scout supports 10M structurally, but its global-layer cache alone is ~480 GiB at 10M.

---

## 3. Mixture-of-experts

### 3.1 Accounting formulas

For a layer with `E` routed experts, top-`k`, `s` shared experts, gated/ungated MLP factor `g` (3 or 2), and optional router bias:

```text
P_router  = d*E + (E if router_bias else 0)
P_expert  = g*d*I_e
P_shared  = s*g*d*I_s
P_moe_total  = P_router + E*P_expert + P_shared
P_moe_active = P_router + k*P_expert + P_shared
```

For a model with `L_d` dense FFN layers and `L_m` MoE FFN layers (`L_d + L_m = L`):

```text
N_total  = V*d + (0 if tied else V*d) + d
         + sum_attention/linear layers (mixer params + norms + QK-norm)
         + L_d*g*d*I + L_m*P_moe_total
N_active = same, with L_m*P_moe_active and all dense layers fully active
```

This is the current planner formula generalized to interleaved dense/MoE and heterogeneous attention. The properties and caveats below matter for exact counts.

**Useful properties**

- **Router parameters are always active.** Every token computes all `E` router logits, so `d*E` is in both total and active. It is tiny relative to experts at large `E` but should not be omitted for exact SLM counts.
- **Shared experts are always active.** They contribute to total and active on every token; DeepSeek-V3's shared expert has width equal to `moe_intermediate_size` (2,048), and Qwen3.5 has `shared_expert_intermediate_size=1024` [DSV3][Qwen3.5]. OLMoE and GPT-OSS use zero shared experts.
- **Dense/MoE interleaving is just `L_d` vs `L_m`.** Llama 4 Maverick alternates 24 dense layers and 24 MoE layers; MiniMax M3 has 3 dense layers then 57 MoE layers; DeepSeek-V3 has 3 dense then 58 MoE; Qwen3.5 has MoE in every block [Llama4][MiniMaxM3][DSV3][Qwen3.5].

**Caveats**

- **`intermediate_size` is overloaded across configs.** In Qwen3-30B-A3B, `intermediate_size=6144` is the dense fallback and `moe_intermediate_size=768` is the expert width; the actual model is MoE in every layer, so the dense width is unused. In GPT-OSS, `intermediate_size=2880` is the expert width and there is no dense width. In MiniMax M3, `intermediate_size=3072` is used as the dense width for the first 3 layers and also as the expert width for MoE layers. Parsers must follow the model's layer map, not the field name.
- **Active counts differ by lab.** GPT-OSS's model card counts the unembedding in active parameters but excludes the input embedding lookup: 5.13B/3.61B active and 116.83B/20.91B total. DeepSeek-V3's README gives 36.7B active "including embedding and output head" and 37B rounded. Qwen3-30B-A3B's card says 3.3B active, which includes the embedding/output in the platform-style formula. A planner should expose its convention (`active_includes_embedding`, `active_includes_lm_head`, `active_includes_mtp`) rather than silently matching one lab's rounding.
- **Latent MoE changes the expert formula.** Kimi K3's Stable LatentMoE routes in a smaller latent width (latent dim 3,584, expert width 3,072) with expert-specific norms. Muse Spark Open's HF write-up likewise describes experts that project 8,192→4,096→8,192 inside a latent MoE block (secondary analyses give latent width 4,096). Their parameter counts are not simply `g*d*I_e`; use the projection dimensions and expert widths from the technical report or measure the checkpoint. Muse Spark's HF write-up states its experts hold ~97% of total parameters [KimiK3][MuseSpark].
- **Engram is not MoE.** DeepSeek-V4.1-Flash adds 196B Engram parameters as conditional hash-lookup memory tables at layers 1 and 14; they are stored weights and are activated conditionally per token, but they are not a router-selected FFN. They need their own `memory_tables` bucket [DSV4.1].
- **Hash routing, bias balancing, and activation.** DeepSeek-V3's auxiliary-loss-free balance adds a per-expert bias `b_i` used only for top-k selection (parameters `E` per MoE layer), updates it by sign of load error, and keeps gate weights from the un-biased affinity; the sequence-wise balance loss has weight 0.0001. DeepSeek-V4 switches scoring to `sqrt(softplus(·))`, uses hash routing for the first 3 layers, and drops the node-limit constraint [DSV3][DSV4]. These affect training dynamics and router parameters, not the per-token FLOPs formula beyond changing how many experts run.

### 3.2 DeepSeek-V3 / R1: the reference fine-grained MoE

- **Shape:** 61 layers = 3 dense + 58 MoE; `d=7168`; 256 routed experts, top-8; 1 shared expert; expert width 2,048; dense intermediate 18,432; MLA attention; vocab 129,280; 128K context; 671B total, 37B active [DSV3].
- **Routing:** sigmoid affinity, top-8 selection among 256, node-limited routing (at most 4 of 8 nodes per token in V3), routed scaling factor 2.5, normalized selected weights, no token dropping; auxiliary-loss-free bias with update rate 0.001 for the first 14.3T tokens and 0 after; tiny sequence-wise loss weight 0.0001 [DSV3].
- **MTP:** one extra sequential MTP module (an additional MoE layer plus projections) trained with weight 0.3 then 0.1; see §6.
- **Why fine-grained:** 256 experts of width 2,048 (versus 8–16 large experts) give more routing combinations at the same active FLOPs; the shared expert captures common patterns and reduces redundancy among routed experts. The cost is a large total parameter count (671B) and expert-parallel communication.

### 3.3 Qwen3 MoE and Qwen3-Next / Qwen3.5

- **Qwen3-235B-A22B:** 235B total/22B active; 94 layers; 128 experts, top-8; expert width 1,536; **no shared expert**. There is no dense prefix: config has `mlp_only_layers: []` and `decoder_sparse_step: 1`, so all 94 layers use MoE; attention is 64 Q / 4 KV GQA with `d_h=128`. Qwen3-30B-A3B: 48 layers, 128 experts top-8, width 768, no shared [Qwen3].
- **Qwen3-Next-80B-A3B:** 80B/3B; 48 layers, 36 GDN + 12 gated attention (3:1); 512 experts, 10 routed + 1 shared, width 512; 262K native context. It is both an ultra-sparse MoE and a linear-attention hybrid [Qwen3-Next].
- **Qwen3.5-397B-A17B:** 397B/17B; 60 layers, 45 GDN + 15 full attention; 512 experts, 10 routed + 1 shared, width 1,024; 262K native / 1.01M YaRN. Qwen3.5-122B-A10B: 256 experts top-8 + 1 shared, width 1,024; 35B-A3B: 256 experts top-8 + 1 shared, width 512 [Qwen3.5].

Qwen3's MoE sparsity (22B active of 235B total, 9.4%) is moderate compared with 2026 models (Kimi K3 3.7%, DeepSeek-V4-Flash 4.6%, Qwen3.5 4.3%). The trend is clear: **more total capacity, not more active FLOPs per token**.

### 3.4 Llama 4: two different MoE recipes

- **Scout (109B total/17B active):** 48 layers, all MoE; 16 routed experts, top-1, plus a shared expert; attention GQA 40 Q/8 KV; iRoPE; 10M context. Shared-expert width is 16,384 in Meta's fairseq2 defaults, though Scout's exact shared width is not in the official Llama 4 blog [Llama4][Llama4-config].
- **Maverick (~400B/17B):** 48 layers, alternating **dense** FFN layers (24, width 16,384) and **MoE** layers (24, 128 routed experts top-1, width 8,192, plus a shared expert); attention GQA 40 Q/8 KV; iRoPE; 1M context [Llama4][Llama4-config].
- **What "interleaved MoE" means:** In Llama 4's launch coverage it refers both to dense/MoE layer interleaving (Maverick) and to MoE experts interleaved with routing. Only Maverick alternates dense and MoE; Scout is MoE in every layer. A planner must not apply "interleave step 2" to Scout or "all layers MoE" to Maverick.

### 3.5 Mixtral and OLMoE: the open baselines

- **Mixtral 8x7B:** 32 layers, 8 experts, top-2, expert width 14,336, no shared; 46.7B total/12.9B active; GQA 32Q/8KV; 32K context. The "8×7B" name overstates size because attention and embeddings are shared: total is 46.7B, not 56B [Mixtral].
- **Mixtral 8x22B:** 56 layers, 8 experts top-2, width 16,384; 141B total/39B active; GQA 48Q/8KV; 64K context [Mixtral].
- **OLMoE-1B-7B:** 16 layers, 64 experts top-8, width 1,024, no shared; 6.9B total/1.3B active; MHA 16 Q/16 KV; QK-norm; 4K context; router z-loss 0.001 and load-balance loss 0.01; fully open data, code, and logs [OLMoE]. It is the clearest evidence that fine-grained, high-top-k MoE works at small scale without shared experts.

### 3.6 Kimi K2 and GPT-OSS

- **Kimi K2:** 1.04T total/32.6B active; 61 layers (1 dense + 60 MoE); 384 routed experts, top-8, 1 shared, width 2,048; MLA 64 heads; 128K context; 15.5T pre-training tokens. MuonClip + QK-Clip (τ=100) stabilized the 1T-scale run; K2 has no MTP module (`num_nextn_predict_layers=0`) [KimiK2]. K2.5 keeps the backbone and adds MoonViT-3D for native vision, 256K context, ~1T/32B [KimiK2.5].
- **GPT-OSS-120B/20B:** 36/24 layers; 128/32 experts, top-4; expert width 2,880; **no shared experts**; 117B/5.1B active and 21B/3.6B active. Attention is 64 Q/8 KV with `d_h=64`; 1:1 alternating SWA(128)/global; learned sink logits; YaRN 131K; SwiGLU with `swiglu_limit=7`; biases on attention and MLP weights; MXFP4 checkpoint. Active counts include unembedding but exclude input embedding lookup [GPTOSS]. Its MoE is notable for *not* using shared experts or fine-grained 256+ experts; it gets efficiency from top-4 of 128 with width 2,880.

### 3.7 The 2026 MoE frontier

| Model | Total / active | Routed experts / top-k | Shared | Expert width | Routing / special features |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V4-Pro | 1.6T / 49B | 384 / 6 | 1 | 3,072 | `sqrt(softplus)` scoring; hash routing first 3 layers; first 2 layers HCA; no node-limit; MTP; mHC [DSV4] |
| DeepSeek-V4-Flash | 284B / 13B | 256 / 6 | 1 | 2,048 | same, smaller; first 2 layers SWA; index top-k 512 [DSV4] |
| DeepSeek-V4.1-Flash | 552B backbone + 196B Engram; 8B prefill / 16B decode | 384 / 6 | 1 | 2,304 | CED, CSA2, FP4 KV, Engram, DSpark; modality-specific router biases [DSV4.1] |
| Kimi K3 | 2.78T / 104.2B | 896 / 16 | 2 | 3,072 | Latent MoE (latent 3,584); SiTU-GLU; Quantile Balancing; Attention Residuals; 3:1 KDA:Gated MLA [KimiK3] |
| GLM-5 | 744B / 40B | 256 / 8 | 1 | 2,048 | DSA; 3 dense prefix layers; shared-parameter 3-step MTP; 28.5T tokens [GLM5] |
| MiniMax M3 | ~428B / ~23B | 128 / 4 | 1 | 3,072 | MSA; 3 dense prefix layers; sigmoid routing with bias; 1M context [MiniMaxM3] |
| Mistral Large 4 | ~1.0–1.05T / 49B (52B incl. embeddings/head) | 128 / 4 | 1 | 6,144 | First layer dense; DSA + MLA; NoPE every 4th; KV sharing; LeRoPE [MistralLarge4] |
| Muse Spark Open | 816B / 42B | 256 / 8 | not listed | 4,096 | Gated full attention; QK-norm; expert output norms; native audio/image/video [MuseSpark] |
| Gemma 4 26B-A4B | 25.2B / 3.8B | 128 / 8 | 1 | 704 | 5:1 local/global; K=V global; 550M vision [Gemma4] |
| Qwen3.5-397B-A17B | 397B / 17B | 512 / 10 | 1 | 1,024 | 3:1 GDN:Gated attention; MTP; early-fusion multimodal [Qwen3.5] |

**Planning lessons from 2026 MoE:** (1) sparse ratio is plunging—Kimi K3 activates 3.7% of parameters, DeepSeek-V4-Flash 4.6%, Qwen3.5 4.3%, Mistral Large 4 5.2%—so `total` is increasingly a memory/communication number and `active` a compute number. (2) Shared experts are common but not universal: DeepSeek-V3/V4, Qwen3.5, Kimi K2/K3, GLM-5, MiniMax M3 and Mistral Large 3/4 use them; Qwen3-MoE, OLMoE and GPT-OSS do not, and Muse Spark Open's HF write-up lists 256 routed experts top-8 without a shared expert. (3) Latent MoE and Engram break the simple `3*d*I_e` expert formula and need explicit structural fields. (4) Active FLOPs are no longer a good proxy for latency: expert-parallel all-to-all communication, router top-k, and load balance dominate at 384–896 experts [DSV4][KimiK3].

---

## 4. Linear-attention, SSM, and hybrid architectures

### 4.1 The general idea and the planning primitive

A recurrent/linear layer replaces the growing KV cache with a fixed-size state updated token by token. During prefill, modern implementations use chunkwise parallel forms (chunked matrix multiplies, scans) that are much faster than a naive recurrence; during decode, each token updates the state in `O(state size)` regardless of context length.

For planning, a hybrid model is a **layer inventory**:

```text
L = L_A + L_R
B_kv(S)   = sum_{l in attention layers} cached elements (formulas from §2)
B_state   = sum_{l in recurrent layers} state elements(l) * state_bytes(l)
B_req(S)  = B_kv(S) + B_state      # per sequence/request

N_total   = V*d + (0 if tied else V*d) + d
            + sum_{attention layers} (P_attn + P_ffn + P_norm + P_qk)
            + sum_{recurrent layers} (P_recurrent + P_ffn + P_norm)
            + P_mtp + P_encoders        # N_active replaces P_ffn by its top-k active part

F_train   = 6*N_active + attention_terms(only attention layers)
            + recurrent_terms(only recurrent layers) + MTP terms
F_decode  ≈ 2*N_active + attention_terms(only attention layers)
            + recurrent_terms(only recurrent layers)
```

The critical point for a planner that currently computes `B_kv = 2*L*kv_width*S` is that both the slope and the fixed term matter:

- KV slope = sum over **attention layers only**.
- Fixed state = sum over **recurrent layers only**.
- A model can have very small KV slope and very large fixed state (Kimi K3, RWKV-7), or moderate KV slope and no state (pure Transformer).
- Parallel hybrids (Falcon-H1) put both an attention and a Mamba mixer in *every* layer, so they do not reduce the number of KV-cached layers; they reduce the attention head width relative to hidden size.

### 4.2 Mamba-2 and pure SSMs

**Mamba-2** (state space duality) is the SSM used in Zamba2, Falcon-H1, Granite 4, Nemotron 3, and many hybrids; Jamba/Jamba-1.5 and Zamba1 use Mamba-1, with the same planning logic for fixed state [Mamba2]. A Mamba-2 mixer has:

```text
d_inner = expand * d
n_heads = d_inner / d_head
conv_dim = d_inner + 2*n_groups*d_state
in_proj: d -> d_inner (gate z) + conv_dim (x, B, C) + n_heads (dt)
conv1d: depthwise, kernel d_conv, channels conv_dim
out_proj: d_inner -> d
parameters ≈ d*(2*d_inner + 2*n_groups*d_state + n_heads)
              + conv_dim*d_conv + n_heads*3 + d_inner
state elements per layer = d_inner*d_state            # recurrent state
                         + (d_conv - 1)*conv_dim       # convolution state
```

- **Mamba-2 2.7B** (`state-spaces/mamba2-2.7b`): 64 layers, `d=2560`, `expand=2`, `d_inner=5120`, `d_state=128`, `d_head=64` (80 heads), `n_groups=1`, `d_conv=4`. State per layer = `5120*128 = 655,360` elements; 64 layers = 41.9M elements, **168 MB in FP32**; convolution state is ~1.4M elements (~5 MB). This is constant for any sequence length.
- **FLOPs:** the linear projections dominate and are already counted in `6*N_active`; the scan/update adds a few FLOPs per state element per token (roughly 4–6× state elements total across layers), small compared with `6*N_active` at 1B+ scale. During prefill, chunked SSD kernels add a term proportional to `S * chunk * n_heads * d_head`; for first-order planning, `6*N_active` is a reasonable approximation, but decode throughput and long-prefill latency need kernel calibration.
- **Pure Mamba models** (e.g. Mamba-2 1.3B/2.7B, Falcon-Mamba-7B) are not major text-only production flagships in 2026; pure SSMs lag on in-context retrieval/copying tasks. They matter as the primitive inside hybrids.

### 4.3 Jamba (AI21): 1:7 attention-to-Mamba, MoE every other layer

- **Jamba-v0.1 / Jamba-1.5 Mini:** 52B total/12B active; 32 layers built from blocks of 8 layers with **1 attention + 7 Mamba**; MoE applied every second layer: 16 experts, top-2; hidden 4,096; 256K effective context [Jamba][Jamba1.5].
- **Jamba-1.5 Large:** 398B total/94B active; 72 layers = 9 blocks × (1 attention + 7 Mamba), so 9 attention and 63 Mamba layers; hidden 8,192, 64 Q heads / 8 KV heads; expert width 24,576; 16 experts top-2; 256K context [Jamba1.5].
- **Cache:** only the 9 attention layers hold KV in Large: `2*9*8*128*2 = 36,864 bytes/token = 36 KiB/token` BF16, **9 GiB at 256K** instead of hundreds of GiB for an all-attention 72-layer model; plus fixed Mamba state across 63 layers [Jamba1.5].
- **No RoPE:** Jamba is a no-positional-embedding architecture; the Mamba layers provide order.

### 4.4 Zamba and Zamba2 (Zyphra): shared attention blocks

- **Zamba-7B** (2024): 76 layers, a Mamba backbone with a **shared global attention block** inserted every 6 Mamba blocks (13 invocations of one attention block with shared weights); 7.4B parameters; the shared block reads the current hidden state and the original token embedding [Zamba].
- **Zamba2** (Nov 2024): 1.2B / 2.7B / 7.4B. Zamba2-7B has 81 layers, 13 hybrid layers (roughly one per 6 Mamba-2 layers), **two alternating shared attention blocks** instead of one, and shared MLP blocks with per-layer LoRA adapters; the shared block attends over the concatenation of hidden state and input embedding. It uses Mamba-2 layers with state size 64 for 7B/2.7B and 128 for 1.2B [Zamba2].
- **Planning nuance:** Shared attention weights save parameters, but each invocation still needs its own KV cache (13 KV-cached layers for 7B, not one). Mamba state is carried on every layer. So parameter count and cache count decouple: `P` is smaller than a 13-attention-layer model would suggest, while KV is that of 13 attention layers, not of a single shared layer.

### 4.5 Falcon-H1 (TII): parallel attention + Mamba in every block

- **Falcon-H1** (May 2025; 0.5B–34B) is the exception to "hybrid means fewer attention layers": **attention and Mamba-2 run in parallel inside every block**, and their outputs are combined before the block output projection [FalconH1].
- **Falcon-H1-34B:** 72 layers, `d=5120`, GQA 20 Q/4 KV heads, `d_head=128`; Mamba-2 with 32 heads, `d_head=128`, `d_state=256`, 2 groups; MLP width 21,504; vocab 261,120; 256K context; 33.6B parameters; dense (no MoE) [FalconH1].
- **Cache/state:** all 72 layers have attention KV: `2*72*4*128*2 = 147,456 bytes/token = 144 KiB/token` BF16 (36 GiB at 256K) **plus** Mamba state on all 72 layers: `72*32*128*256 = 75.5M` elements, **~302 MB FP32** per sequence. Naively treating it as "1:7 hybrid" would be wrong in both directions.
- **Lesson:** the planner needs a `parallel_mixers` layer flag, not just a single mixer per layer.

### 4.6 Qwen3-Next, Qwen3.5, Kimi Linear/K3, and Gated DeltaNet / KDA

These are the most important 2025–26 linear hybrids. They share a **3:1 linear-to-full-attention** layer pattern and a gated delta-rule state.

#### Gated DeltaNet (GDN)

GDN extends Mamba-2-style gated linear attention with a delta rule (remove old key-value associations, write new ones); it is the linear layer in Qwen3-Next and Qwen3.5 [GatedDeltaNet][Qwen3-Next][Qwen3.5].

```text
Per layer state:
  S = H_v * d_k * d_v elements             (value heads; H_v >= H_qk)
  + conv state = (k_conv - 1) * (2*H_qk*d_k + H_v*d_v) elements (Q, K, V channels)

Approximate per-layer parameters (ignoring biases/optional decay terms):
  P_GDN ≈ d*(2*H_qk*d_k + 2*H_v*d_v + 2*H_v)     # qkv + output gate + beta/decay scalars
        + (H_v*d_v)*d                             # output projection
        + (2*H_qk*d_k + H_v*d_v)*k_conv           # depthwise short conv
        + H_v*d_v                                 # gated norm weights
  # KDA adds low-rank decay/gate projections; Kimi K3 adds a full-rank output gate.

Qwen3.5-397B-A17B: H_v=64, H_qk=16, d_k=d_v=128, k_conv=4
  per GDN layer: 64*128*128 = 1,048,576 state elements + 36,864 conv elements
  45 GDN layers: 47.19M state elements + 1.66M conv elements
  FP32 state: ~188.7 MB + 6.6 MB per sequence
Full-attention layers (15): 32 Q / 2 KV, d_h=256, partial RoPE 64 dims
  KV cache: 15 * 2 * 2 * 256 * 2 = 30,720 bytes/token = 30 KiB/token
            7.5 GiB at 262K; ~28.6 GiB at 1M
```

- **Qwen3-Next-80B-A3B:** 48 layers = 36 GDN + 12 full (3:1); GDN 32 V heads / 16 QK heads, `d=128`; full attention 16 Q/2 KV, `d_h=256`, partial RoPE 0.25; 512 experts top-10 + 1 shared; 262K native; MTP. Its KV only grows on 12 layers (24 KiB/token BF16; 6 GiB at 262K), plus ~75 MB FP32 GDN state [Qwen3-Next].
- **Qwen3.5-397B-A17B:** 60 layers = 45 GDN + 15 full attention; 397B/17B; 512 experts top-10 + 1 shared; native text/image/video; 262K native, 1.01M YaRN. 35B-A3B uses 40 layers = 30 GDN + 10 full; 9B/4B dense use 32 layers = 24 GDN + 8 full [Qwen3.5].
- **Design detail:** Qwen3.5's full-attention layers are *gated*: a sigmoid gate is applied to the attention output and an output norm is used, which helps with attention-sink/massive-activation issues; Qwen3-Next reports the same gating motivation [Qwen3-Next][Qwen3.5]. This adds negligible planner complexity (a few projections per full-attention layer) but should be counted in exact parameter checks.

#### Kimi Delta Attention (KDA)

KDA, introduced in Kimi Linear, is a Gated DeltaNet variant with a **channel-wise forget gate** (per-key-dimension decay) and lower-bounded decay in Kimi K3 [KimiLinear][KimiK3].

```text
KDA per-head state: S in R^{d_k x d_v}; d_k=d_v=128
Kimi Linear 48B-A3B: 27 layers = 20 KDA + 7 MLA (3:1 plus final); 32 KDA heads
  20 KDA layers: 20*32*128*128 = 10.49M state elements = 41.9 MB FP32
Kimi K3: 93 layers = 69 KDA + 24 Gated MLA; 96 KDA heads
  69 KDA layers: 69*96*128*128 = 108.5M state elements = 434 MB FP32
  + short-conv state (roughly 3*96*128 channels × (4-1)) ≈ 30.5 MB FP32
MLA layers: 24, NoPE, kv_lora=512
  KV cache: 24 * 512 * 2 = 24,576 bytes/token = 24 KiB/token
  24 GiB at 1M tokens (BF16)
```

- **Kimi Linear-48B-A3B:** 48B/3B; 27 layers = 20 KDA + 7 MLA including a final full-attention layer; 256 experts top-8 + 1 shared; MLA NoPE; 1M context. It was the first hybrid linear model reported to beat full attention under matched short/long/RL comparisons [KimiLinear].
- **Kimi K3:** 2.78T/104.2B; 93 layers = 69 KDA + 24 Gated MLA (3:1 plus a final Gated MLA); 896 experts top-16 + 2 shared; latent MoE width 3,584; 1M context; native vision. K3 adds lower-bounded KDA decay (so every retention factor exceeds `e^-5`, keeping chunked matrix math in BF16 range), a full-rank output gate, and Attention Residuals across depth [KimiK3].
- **Planning:** For Kimi K3, KV alone is 24 GiB at 1M, but the KDA state is ~434 MB plus ~30 MB of short-conv state per concurrent sequence in FP32 (~465 MB total). At batch 64 that is ~28 GB of state—material for HBM sizing—and the KDA state is overwritten in place rather than paged per token. State dtype matters: use FP32 for KDA/GDN unless the serving engine documents a lower-precision state.

#### Lightning Attention (MiniMax)

- **MiniMax-Text-01 / MiniMax-M1:** 456B total/45.9B active; 80 layers = 70 Lightning Attention (linear attention) + 10 softmax full-attention layers (7:1); 32 experts top-2, expert width 9,216; 64 heads × 128; 1M training context, evaluated to 4M on retrieval; DeepNorm; GQA in softmax layers [MiniMax01]. It proved linear attention could be trained at 456B scale.
- **MiniMax-M2:** returned to **full attention** on all 62 layers (GQA 48 Q/8 KV, 256 experts top-8, 230B/10B, 192K context, MTP) because the team found efficient-attention variants showed deficits in complex multi-hop reasoning at scale [MiniMaxM2].
- **MiniMax M3:** uses MSA sparse GQA, not Lightning Attention (see §2.6) [MiniMaxM3]. Do not assume MiniMax's hybrid linear line is continuous.

### 4.7 RWKV-7, xLSTM, Griffin/Hawk, Hyena

- **RWKV-7 "Goose" (Mar 2025):** pure attention-free RNN with generalized delta-rule state evolution, vector-valued state gating, and vector-valued in-context learning rate; channel-mixing uses dual ReLU² MLPs [RWKV7]. Released World 3 models: 0.1B/0.4B/1.5B/2.9B; the 2.9B model has 32 layers, `d=2560`, 40 heads of 64-dim state: **5,242,880 WKV state values + 163,840 shift values** total across layers, **~21.6 MB FP32 per sequence**, constant in sequence length. RWKV-7 is the purest example of "no KV cache at all."
- **xLSTM / xLSTM 7B (2025):** xLSTM introduces exponential gating and matrix memory (mLSTM) alongside scalar-memory sLSTM cells [xLSTM]. xLSTM 7B (Mar 2025) is a pure recurrent 7B model with 32 blocks, 8 heads, `d_hv=512`, `d_qk=256`, trained on 2.3T tokens with 8K context; state per sequence = `32*8*256*512*4 bytes = 134 MB` FP32 [xLSTM7B]. It is an inference-efficient research/niche model, not a mainstream serving target in 2026.
- **Griffin/Hawk (DeepMind, 2024):** Hawk is pure RG-LRU recurrent blocks; Griffin mixes 2 RG-LRU recurrent blocks with 1 local sliding-window MQA block (window 2,048), with no global attention [Griffin]. **RecurrentGemma** (2B/9B, 2024) is the open-weight implementation: 26/38 layers, 2 recurrent : 1 local-attention pattern, fixed state, 256k vocab [RecurrentGemma]. It is historically important as the first open Griffin model but is not a 2026 frontier target.
- **Hyena / StripedHyena:** implicit long convolutions interleaved with gating were an important 2023–24 alternative to attention, and StripedHyena was evaluated at 7B scale, but it did not become a mainstream shipped 2025–26 text backbone. It needs no dedicated P0 formula; a generic "long-convolution recurrent layer" custom estimator is enough if a user brings a custom model [Hyena].

### 4.8 Production hybrids beyond the named families

- **Granite 4.0 H (IBM, Oct 2025):** H-Small 32B total/9B active, H-Tiny 7B/1B, H-Micro dense 3B; Mamba-2 and Transformer layers in a **9:1** ratio; H-Small config has 40 layers = 36 Mamba + 4 attention (attention at indices 5, 15, 25, 35), 72 experts top-10 + shared, hidden 4,096; H-Tiny 64 experts top-6 + shared, hidden 1,536. No positional embeddings; 131K context config; Apache 2.0 [Granite4].
- **Nemotron 3 Nano 30B-A3B (NVIDIA, Dec 2025):** 31.6B total/3.2B active (3.6B incl. embeddings); 52 layers comprising **23 Mamba-2 layers, 23 MoE layers, and 6 GQA attention layers**; 128 routed experts, top-6 + 2 shared; squared ReLU (`relu2`) MLP; NoPE; 1M context after long-context extension. The layer pattern is not simply Mamba-vs-attention; some layers are MoE-only, some Mamba, some attention, so the planner needs an explicit layer list [Nemotron3].
- **Qwen3.5 / Kimi K3 / Mistral Large 4 / DeepSeek V4.1** are covered in their own sections; all four use different mixes of linear, sparse, compressed, and local attention.

### 4.9 What a linear/hybrid planning model must do

1. **Count layer types explicitly.** `L_A` and `L_R` are not enough when full attention, GDN/KDA, Mamba-2, and MoE-only layers are interleaved; store counts or a run-length list.
2. **Compute KV only on attention layers.** Use the per-layer cache width and span from §2.3/§2.6. Do not use `layers * kv_width`.
3. **Compute state only on recurrent layers.** Use the formulas above; track state dtype (FP32 for GDN/KDA/Mamba in most engines; some use BF16 with calibration). Include convolution state, which is small but nontrivial at 64–96 heads.
4. **Charge recurrent update FLOPs.** `6*N_active` covers projections; add roughly `4–6 × state_elements` FLOPs per token across recurrent layers, and, for training/prefill throughput, a chunked-scan term proportional to sequence length and chunk size. At current scales this is a few percent of training FLOPs, not zero; at decode, it is a meaningful fraction of the non-attention budget at very long context.
5. **Respect state semantics for concurrency.** KV is pageable and prefix-shareable; recurrent state is a per-request object that is overwritten in place. Prefix caching for hybrid linear layers needs state checkpoints, not just KV pages. The planner's memory model should treat `B_state * batch` as non-evictable working memory, unlike KV pages.
6. **Do not assume hybrid linear layers are cheaper to train per token.** Qwen3-Next claims comparable capability at lower training cost and >10× inference throughput over 32K versus Qwen3-32B, but those are end-to-end results with custom kernels [Qwen3-Next]. For planning, use measured throughput or an explicit linear-layer efficiency factor; do not multiply FLOPs by a magic discount.

---

## 5. Normalization, activations, and stability

### 5.1 Normalization

- **RMSNorm** is the standard for text decoders: it has one scale vector per normalized width, `d` parameters per norm, and no mean subtraction [RMSNorm]. **LayerNorm** (mean+variance, two vectors per width) survives mainly in vision/audio encoders and older architectures; Muse Spark Open's perception encoder, for example, uses LayerNorm+GELU [MuseSpark].
- **Pre-norm** (norm before attention and FFN) is the default for Llama, Qwen, Mistral, Phi, GPT-OSS, DeepSeek, Kimi, and most others: `2*d` parameters per layer plus final `d`.
- **Sandwich / pre+post norm:** Gemma 2, Gemma 3, and Gemma 4 apply RMSNorm both before and after each attention and FFN sublayer (four norms per layer), adding `2*d` parameters per layer relative to pre-norm. OLMo 2 uses a reordered pre+post norm variant; the planner should have a `norm_placement` field rather than a single `norms=2*d` assumption [Gemma2][Gemma3][Gemma4][OLMo2]. The extra residual additions and norm operations are small FLOPs but affect activation memory and kernel fusion.
- **QK-norm:** adds `2*d_h` per layer if learned, zero if parameter-free L2. It is independent of sandwich norm and can co-occur (Gemma 3/4, Qwen3, OLMoE).

```text
P_norms = L * (n_norm_per_layer * d) + d_final + L * (2*d_h if learned_qk_norm else 0)
n_norm_per_layer = 2 (pre-norm) or 4 (sandwich/pre+post)
```

### 5.2 Activations and gated FFNs

| Activation | Formula / shape | Parameters per token-FFN | Shipped examples |
| --- | --- | --- | --- |
| SwiGLU | `(W_g x ⊙ SiLU(W_u x))` then `W_d` | `3*d*I` | Llama 3/4, Qwen2.5/3/3.5, Mistral, DeepSeek, Kimi, GPT-OSS (with bias and `swiglu_limit`), Muse Glimmer |
| GeGLU | Same with GELU (often tanh approximation) | `3*d*I` | Gemma 2/3/4, Zamba shared block (gated GELU) |
| ReLU² | `ReLU(W_1 x)^2` then `W_2` | `2*d*I` | Nemotron 3 Nano MoE FFN; Primer-style models; RWKV-7 channel-mixing uses dual ReLU² MLP |
| Clamped SwiGLU variants | SwiGLU with bounds on pre-activations | `3*d*I` (+ biases) | GPT-OSS `swiglu_limit=7`; DeepSeek-V4 `swiglu_limit=10`; Kimi K3 SiTU-GLU (`β1=4`, `β2=25`, output ≤100); MiniMax M3 `swiglu_oai` with limit 7 [GPTOSS][DSV4][KimiK3][MiniMaxM3] |

- **Gated means three weight matrices**, not two [GLUVariants]. `g=3` is the default for modern LLMs; `g=2` only for ReLU²/GELU non-gated variants [Primer]. The current `gated` flag already captures this, but `hidden_act` strings like `gelu_pytorch_tanh`, `silu`, `swigluoai`, `situ`, `relu2` need normalization into `g` and optional clamping metadata.
- **Biases in MLPs:** GPT-OSS adds biases to expert gate/up/down projections (a few thousand scalars per expert; across 128 experts × 36 layers still small relative to billions, but exact counts require a flag). Most Llama/Qwen/Mistral models have no MLP bias.
- **Clamping/stability variants** do not change FLOPs or cache meaningfully; they add elementwise ops and are important for reproducing training behavior, not for planning memory.

### 5.3 Logit soft-capping, z-loss, muP, and QK-Clip

- **Logit soft-capping (Gemma 2):** scales attention logits by `50*tanh(z/50)` and final logits by `30*tanh(z/30)`, bounding logits without changing parameters or KV cache [Gemma2]. Gemma 3 removed both (`attn_logit_softcapping: null`, `final_logit_softcapping: null` in config); Gemma 4 config restores only final softcap 30; Muse Glimmer uses final softcap 20 [Gemma3][Gemma4][MuseGlimmer]. For planning, a `logit_softcap` metadata field is sufficient.
- **z-loss:** an auxiliary training loss penalizing the log-partition function, `c_z * (log Z)^2`, used in PaLM and ST-MoE and as router z-loss in MoE models (OLMoE uses router z-loss 0.001) [PaLM][STMoe][OLMoE]. It is training-only, adds no inference parameters or cache, and can be represented as a training flag. It is one of the cheapest stability tools and should not be confused with logit soft-capping.
- **muP (Maximal Update Parameterization):** a set of initialization, learning-rate, and attention-scaling rules that make hyperparameters transfer across width [MuP]. It is not an architecture and adds no parameters; it changes how widths and learning rates are planned. Llama 4 uses "MetaP," described by the Hugging Face Llama 4 write-up as a methodology likely inspired by MuP for per-layer learning rates and initialization scales [Llama4]. The planner may carry a `parameterization` tag, but it should not alter the arithmetic.
- **QK-Clip (Kimi K2):** after each optimizer step, for each head whose max attention logit `S_max^h` exceeds threshold `τ` (τ=100 in K2), compute `γ_h = min(1, τ/S_max^h)` and rescale the query/key weights after the update: for MLA, head-specific content `q^C`, `k^C` are scaled by `√γ_h`, the head-specific rotary query `q^R` by `γ_h`, and the shared rotary key `k^R` is left untouched; for standard attention, `W_q^h` and `W_k^h` are each scaled by `√γ_h` [KimiK2]. This is a training-time weight-space correction with **zero inference cost**, no extra parameters, and no cache effect. In K2, 12.7% of heads triggered it at least once in the first 70k steps and it self-deactivated once logits fell below 100.
- **mHC (DeepSeek-V4):** Manifold-Constrained Hyper-Connections replace a single residual stream with `n_hc=4` parallel streams; the residual mixing matrix is constrained to the Birkhoff polytope (doubly stochastic via Sinkhorn iterations), bounding its spectral norm. This adds small dynamic projection parameters and 4× residual-stream activation memory, not KV cache, and is a 2026 frontier stability technique [DSV4]. It is P2 for planning.
- **Other stability tools:** QK-norm, bias-free attention, logit soft-capping, SwiGLU clamping, normalized routers, router bias balancing (aux-loss-free), and weight decay on norm weights. None affects the KV-cache formula; QK-norm and sandwich norm affect parameter counts slightly.

### 5.4 Gradient checkpointing and activation-memory implications

The current planner already uses `activation_checkpointing` to divide activation storage by roughly `layers_per_stage` (keeping layer-boundary checkpoints; see `docs/engineering/frontier-program.md`). The missing piece is the compute cost:

```text
Training FLOPs without checkpointing: 6*N_active + attention_terms       (3× forward: 1F + 2F)
Full activation checkpointing:        6*N_active + 2*N_active + attention_terms  = 8*N_active + ...
                                      (one extra forward per step, ≈ +33% compute)
Selective checkpointing:              + (fraction of layers recomputed) * 2*N_active
```

For MoE, “one extra forward” includes re-running the router and selected experts, not all experts; the recompute surcharge scales with active parameters. For hybrid linear layers, checkpointed recomputation must rerun the chunked scan; for MLA, it must rerun the low-rank projections (cache is not stored during training). In practice, checkpointing is essential at 30B+ and is a deliberate trade of memory for ~15–33% more compute; the planner's time/cost estimate should multiply FLOPs by `1 + recompute_fraction/3` (or equivalent) when checkpointing is enabled.

Other activation implications:

- **MoE** activation memory scales with top-k experts, not all E, but expert-parallel all-to-all buffers and dispatch/combine tensors add memory proportional to tokens × top-k × hidden × bytes, plus capacity padding if used. DeepSeek-V3 uses no token dropping; many production stacks still pad to a capacity factor. Plan for both.
- **MLA** lowers activation memory slightly (compressed Q/KV latents) but does not eliminate attention-score storage if kernels materialize it; Flash-style kernels are needed for long context regardless.
- **Sandwich norm/QK-norm** add a few residual-width buffers per layer, negligible versus MLP activations.
- **MTP** adds one extra block-level branch for training (if trained jointly); with deep MTP it can be several extra blocks. DeepSeek-V3's MTP active parameters are 2.4B versus 37B main, about 6.5% extra active compute if the MTP branch is included in the forward/backward.

---

## 6. Multi-token prediction, speculative-decoding heads, and parameter counting

### 6.1 DeepSeek-V3-style sequential MTP

DeepSeek-V3 uses `D=1` sequential MTP module: after the main model's hidden state at position `t`, an MTP module combines it with the embedding of the next token (teacher-forced during training), projects from `2d` to `d`, passes through an RMSNorm and one full Transformer block (an MoE layer in V3), and predicts token `t+2` [DSV3][MTP]. Training loss is `L_main + λ*L_MTP`, with λ=0.3 for the first 10T tokens and 0.1 for the remaining 4.8T in V3.

**Parameter accounting for V3:**

- Main model: **671B** total, **37B** active (36.7B in the weights README, including embedding/output head).
- MTP module: **11.5B unique parameters** (a full MoE block plus `enorm`, `hnorm`, and the `2d→d` projection) plus stored copies of the shared 0.9B embedding and 0.9B output head, totaling **14B** in the HF repository. The total checkpoint therefore weighs **685B**, while DeepSeek's headline remains 671B main/37B active [DSV3].
- Active compute per MTP step: 2.4B active parameters including the shared embedding/head; the unique MoE/projection part is roughly 0.6B active. Standard next-token inference discards MTP entirely; speculative decoding uses it as a draft, reported 85–90% acceptance for the second token and 1.8× tokens/s [DSV3].

General formula for `D` sequential MTP modules:

```text
Unique MTP params = sum_{j=1..D} [ P_proj_j + P_block_j + P_norms_j ]
Checkpoint MTP size = unique params + (stored copies of shared embedding/head, if any)
Active MTP compute per draft step ≈ 6 * (active block_j + projection_j + shared embed/head terms)

Total model (deployment) = backbone_total + mtp_weights_loaded
Active main (standard inference) = backbone_active
Active draft (speculative) = backbone_active + mtp_active_per_step
```

### 6.2 2025–2026 MTP and drafter variants

| Model | MTP / drafter form | Parameter accounting | Inference role |
| --- | --- | --- | --- |
| DeepSeek-V3/R1 | 1 sequential MTP module (extra MoE block + projections), trained jointly | 671B main + 14B MTP = 685B checkpoint; MTP excluded from headline 671B | Discard for plain AR; use as one-token draft for speculative decoding (85–90% second-token acceptance; 1.8× TPS claimed) [DSV3] |
| Qwen3-Next / Qwen3.5 | Native MTP; config `mtp_num_hidden_layers: 1` for Qwen3.5 text configs; vLLM uses `qwen3_next_mtp`; SGLang NEXTN | Qwen3.5-397B card gives 397B for the language model; HF safetensors metadata reports ~403B parameters for the checkpoint (bucket boundary differs; vision and MTP components are the likely extras) | Optional draft; Qwen3.5 model card recommends MTP/speculative serving; `num_speculative_tokens=2` example [Qwen3.5] |
| Gemma 4 | Separate `-assistant` drafter checkpoints: 4-layer Transformer, separate embedder, shares target input embedding, **cross-attends target KV**; 76M/77M/400M/430M/500M parameters for E2B/E4B/12B/26B-A4B/31B | Excluded from base-model totals; adds 76–500M weights (roughly 0.6%–3.3% of base totals, depending on model and whether effective or total base parameters are used) | Optional external drafter for speculative decoding; no separate KV prefill (cross-attends target cache); up to 3× speedup claimed [Gemma4][Gemma4-MTP] |
| GLM-5 | MTP with 3 shared-parameter MTP layers during training (one MTP module in config) | 744B total / 40B active reported counts **include MTP layers but exclude word embeddings and output layer** | Draft for speculative decoding; shared-layer design keeps memory similar to V3's one-layer MTP while improving acceptance [GLM5] |
| DeepSeek-V4 | Same MTP strategy as V3 (one module, depth 1) | Included in V4 checkpoint/report scope alongside main model | MTP draft [DSV4] |
| DeepSeek-V4.1-Flash | **No MTP during backbone pretraining**; separate **DSpark** drafter: 3 Transformer blocks with 128-token SWA, base logits for 5 draft positions in parallel plus a lightweight Markov head and confidence head, trained after backbone with frozen backbone; config has `num_nextn_predict_layers: 3`, matching the three DSpark blocks | DSpark is separate from the 552B backbone + 196B Engram; not part of standard decode path | Confidence-scheduled verification length; accelerate online serving and RL rollouts [DSV4.1] |
| Kimi K2/K2.5 | No MTP (`num_nextn_predict_layers: 0`); K2 architecture has no native draft head | No MTP parameters | External speculator or plain AR |
| MiniMax M3 | HF config has `num_nextn_predict_layers: 1`; whether MTP weights are included in the release is **unverified** (not stated on the model card) | Treat as not present unless weights/loader confirm | Unverified/optional [MiniMaxM3] |

**Gemma 4 drafter details worth implementing:** the drafter shares the target's 262,144-token input embedding, feeds previous-step target hidden activations plus token embeddings into a 4-layer Transformer (3 local + 1 global) that cross-attends to the target's KV cache, and uses a separate embedder/clustered LM head. The E2B/E4B versions reduce the final projection from `d×262k` to a top-k over token clusters (d×4096) to keep decoding cheap [Gemma4][Gemma4-MTP]. The drafter's parameters are not included in the base Gemma 4 table, and its KV cache is shared with the target; this is exactly why "MTP params" need their own bucket.

### 6.3 Generic speculative heads (Medusa, EAGLE, DFlash, etc.)

Multi-token prediction as a training objective is not the same as speculative decoding. A platform may encounter:

- **Parallel prediction heads** (e.g., Medusa): extra linear/MLP heads on the frozen backbone, each predicting a different future offset, plus tree-attention verification [Medusa].
- **Feature-level autoregressive drafters** (e.g., EAGLE): a small model that autoregressively predicts the next feature/hidden state using the target's features and embeddings [EAGLE]. Verification and acceptance follow the speculative-decoding framework [SpecDecode].
- **Block/DFlash drafters:** Muse Glimmer 30B ships a companion drafter for "DFlash speculative decoding" that drafts a whole block per forward pass; GLM-5 uses shared-parameter MTP layers, and DeepSeek-V4.1 uses DSpark (semi-autoregressive drafting with confidence-scheduled verification) [MuseGlimmer][GLM5][DSV4.1].

**Accounting rule:** draft parameters are **extra weights** (total), **zero** for standard next-token active compute, and **extra** for draft/verification compute if speculative decoding is enabled. The target KV cache is reused for Gemma 4/Muse-style drafters; standalone draft models (Medusa/EAGLE-style) may need their own small KV cache or feature buffer. A planner sizing plain deployment should report `backbone_total`, `draft_total`, and `draft_kv_bytes` separately, and default to excluding drafters from the active path.

---

## 7. Diffusion language models and non-autoregressive frontier architectures

### 7.1 How they generate

Masked/discrete diffusion LMs corrupt a response by masking or replacing tokens and train a Transformer to denoise all positions simultaneously; generation starts from noise/masks and refines over `K` steps. **Block diffusion** (block-autoregressive diffusion) commits one block of tokens at a time and conditions later blocks on prior committed context. This allows parallel decoding and, in some variants, KV caching of committed blocks.

Planning cannot reuse the decoder formula. A rough block-diffusion forward-cost model is:

```text
For block size B, denoising steps K per block, output length S = N_blocks * B:
forward FLOPs per denoising step over a canvas ≈ 2*N_active*B
    + attention terms over (committed prefix + B) for the layers that attend to context
Total decode FLOPs ≈ N_blocks * K * (2*N_active*B + attention(prefix + B))
                     + prefill FLOPs
```

For fully bidirectional masked diffusion (LLaDA-style), there is no standard autoregressive KV cache; each denoising step re-runs attention over the response region, and cost scales with the number of steps and quadratic attention over the sequence. Some later variants add block diffusion, caching, or token editing; those are implementation-specific.

### 7.2 Shipped and production diffusion LMs

| System (date) | Availability / weights | Disclosed architecture | Maturity and planning status |
| --- | --- | --- | --- |
| **Mercury Coder Mini / Small** (Feb 2025; report 17 Jun 2025) | Proprietary production API (Inception Labs); weights and parameter counts undisclosed | Transformer-based diffusion LMs trained to predict multiple tokens in parallel; reported 1,109 tokens/s (Mini) and 737 tokens/s (Small) on H100 in latency-optimized settings; code-focused [Mercury] | Production speed-tier product; architecture not reproducible; custom estimator only |
| **Mercury 2** (24 Feb 2026) | Proprietary production API; 128K context; OpenAI-compatible; no weights or parameter count disclosed | "Diffusion reasoning" model; parallel refinement over token blocks; claimed ≥5× faster than speed-optimized AR reasoning models; supports tuning reasoning, tool use, JSON [Mercury2] | Commercial reasoning dLLM; results are vendor-reported; not a frontier open-weight target; custom estimator only |
| **Gemini Diffusion** (20 May 2025) | Experimental demo waitlist; **no public production API, no weights, no parameter count or technical paper** as of 30 Dec 2026 | Text diffusion model; Google reports 1,479 tokens/s sampling plus 0.84 s overhead in its demo evaluation [GeminiDiffusion] | Experimental; do not treat as a shipped production model; not a planner target |
| **DiffusionGemma** (10 Jun 2026; report 31 Jul 2026) | Apache 2.0 open weights; experimental; 25.2B total/3.85B active + 550M vision encoder; 30 layers, 128 experts top-8 + 1 shared; 256K vocab | Initialized from Gemma 4 26B-A4B; same weights act as causal encoder (writes KV) and bidirectional decoder (reads KV, denoises a 256-token canvas); +7.8M self-conditioning MLP; max 48 steps, ~12 average with adaptive stopping; trained with <10% of AR token budget [DiffusionGemma] | First open diffusion model from Google; vLLM day-0 support; experimental quality/speed trade-off; P2 custom block-diffusion model |
| **LLaDA 8B** (Feb 2025) | Open weights (base/instruct); 8B dense, 2.3T training tokens, 4K context | Masked diffusion LM with bidirectional attention; 8B matches LLaMA3-8B on many benchmarks in the paper's comparisons; no KV cache [LLaDA] | Research-grade; useful for non-AR exploration; not a production planner target |
| **LLaDA-MoE 7B-A1B** (Sep 2025) | Open weights; 7B total/1.4B active; 16 layers, 64 experts top-8, width 1,024; 20T tokens | First sparse MoE diffusion LM trained from scratch; bidirectional masked diffusion [LLaDAMoE] | Research-grade open MoE dLLM |
| **LLaDA2.0 mini / flash** (10 Dec 2025) | Open weights; 16B total/1.4B active (20 layers) and 100B total/6.1B active (32 layers); 256 experts top-8 + 1 shared; 32K config max; 157,184 vocab | Block-diffusion MoE converted from autoregressive Ling 2.0; SFT + DPO; LLaDA2.0-flash-CAP reports up to 535 tokens/s in vendor results [LLaDA2] | Largest open diffusion LM family as of 2025; still block-diffusion/experimental for agentic work; P2 |
| **LLaDA2.1 / 2.2** (Feb/Jul 2026) | Open weights (2.1 editing, 2.2 Levenshtein editing/agentic) | Incremental variants of LLaDA2.0 with token editing for faster/agentic diffusion; details in repo docs [LLaDA2] | 2026 incremental progress; not yet a standard serving target; P2 |
| **Dream 7B** (Apr 2025; report Aug 2025) | Open weights; 7B dense; 580B further training tokens | Discrete diffusion initialized from Qwen2.5 7B; context-adaptive noise rescheduling; 4K context [Dream] | Research-grade open dLLM |

### 7.3 How mature are they?

- **Commercially:** Mercury Coder/Mercury 2 show a real production market for diffusion LMs in latency-sensitive coding/agent loops, but weights, sizes, and architectures are not disclosed. That makes them unplannable from first principles.
- **Open weights:** DiffusionGemma (26B-A4B), LLaDA2.0 (16B/100B MoE), LLaDA-MoE, and Dream 7B are real and runnable. DiffusionGemma is the most directly comparable to a modern AR backbone because it is initialized from Gemma 4 26B-A4B and shares its weights; it is explicitly labelled **experimental** by Google, with speed (up to ~4× faster text generation on GPUs, per Google's announcement; the technical report discusses larger one-request speedups under specific FP8 settings) traded against compute per pass and quality on harder tasks [DiffusionGemma].
- **Frontier parity:** No diffusion LM is among the frontier-capability flagships in December 2026; all major frontier open/closed flagships remain autoregressive or AR-with-speculation (hybrid AR/diffusion block models are not yet the default). Tooling for dLLMs (batch scheduling, prefix caching, constrained decoding, RL rollout) is less mature than AR KV-cache serving.
- **Planner recommendation:** P2. Do not attempt to encode diffusion models in the current `ModelSpec`. Add a separate optional estimator later with fields `canvas_length`, `typical_denoising_steps`, `max_denoising_steps`, `attention_mode` (bidirectional/block-causal), `self_conditioning_params`, `vision_encoder_params`, and an explicit confidence label that quality/speed trade-offs are task-dependent.

---

## 8. Vision, audio, and any-to-any extensions (brief)

The text backbone formulas in this report remain the language-model plan; multimodal extensions add **encoder/projector/decoder parameters** (total, not active per text token), **media tokens** to the context (which increase KV cache and attention FLOPs), and sometimes **extra autoregressive heads/decoders** for audio output.

| Model | Text backbone | Modalities / encoders | Planning implication |
| --- | --- | --- | --- |
| Llama 4 Scout/Maverick | MoE 109B/17B or 400B/17B, iRoPE | Early-fusion ViT: 34 layers, hidden 1,408, patch 14; ~0.9B with projector (secondary count); text + image in, text out | Add encoder (~0.9B); image tokens extend `S` [Llama4] |
| Gemma 3 27B | Dense 27B, 5:1 local/global | SigLIP 417M vision encoder; text+image → text | Add ~0.4B; image tokens up to 256 per image via Pan&Scan [Gemma3] |
| Gemma 4 E2B/E4B | Dense + per-layer embeddings | 150M ViT + 305M USM audio encoder (12 Conformer layers); video via frames | Add 0.45B encoders + per-layer embedding tables; audio tokens add to `S` [Gemma4] |
| Gemma 4 12B Unified | Dense 11.95B | **Encoder-free**: 35M projection for 48×48 image patches; raw 40 ms audio chunks projected | Add only 35M projection; tokenizer/processor decides media token count [Gemma4] |
| Gemma 4 26B-A4B / 31B | MoE / dense | 550M ViT (16-layer, hidden 1,152); up to 1,120 visual tokens per image | Add 0.55B; image tokens extend KV [Gemma4] |
| Qwen2.5-VL / Qwen3-VL | Qwen2.5 dense / Qwen3 dense or MoE | ViT with dynamic resolution, M-RoPE; text+image/video → text | Encoder params + image/video tokens; text backbone unchanged [Qwen3] |
| Qwen3.5-397B-A17B | 3:1 GDN + full-attention MoE | 27-layer ViT (hidden 1,152, patch 16, 2×2 merge), early fusion text/image/video | Add vision tower; media tokens extend `S` and prefill cost; GDN state stays fixed per request; text-only serving can skip the vision encoder [Qwen3.5] |
| Qwen3-Omni-30B-A3B | Qwen3-MoE 30B-A3B backbone | Audio/vision encoders + talker (20-layer MoE) + code2wav decoder; text/audio out | Separate talker/code2wav params and KV; any-to-any planning needs output-modality heads [Qwen3-Omni] |
| Mistral Small 3.2 / Large 3 / Large 4 | Dense 24B / MoE 675B / MoE 1T | Pixtral vision encoder: 24-layer 0.4B (Small), 2.5B (Large 3), 1.6B (Large 4); text+image → text | Add encoder; Large 4 has 1.6B vision + 1M context [MistralSmall3.2][Mistral3][MistralLarge4] |
| Kimi K2.5 / K3 | K2 61-layer MLA MoE / K3 93-layer KDA+MLA MoE | MoonViT-3D / MoonViT-V2 native-resolution vision; text/image/video → text | Add ~0.4B class encoder; video frames compressed 4× temporally; text formulas unchanged [KimiK2.5][KimiK3] |
| DeepSeek-V4.1-Flash | 40-layer CED MoE + Engram | DeepSeek-ViT + MLP projector; 3×3 pixel-unshuffle cuts visual tokens 9×; text+image → text | Add ViT/projector; image prefill can be disaggregated (EPD); vision encoder not part of 552B backbone [DSV4.1] |
| Muse Spark Open | 816B/42B MoE | 1.8B perception encoder (50 layers, full every 4th), audio encoder (~12.5 tokens/s); text/image/video/audio → text | Add ~2B encoders; audio/video add tokens; BF16 KV ~250 KB/token at 1M [MuseSpark] |
| MiniMax M3 | 428B/23B MoE MSA | ~0.6–0.9B vision tower (image/video); text+image/video → text | Add encoder; visual tokens extend context [MiniMaxM3] |

**Planning rules for multimodal:** (1) report encoder/projector/decoder parameters as a separate total bucket; they are not part of active text compute. (2) Convert images/audio/video to token counts using the model's processor (e.g., Gemma 4 supports up to 1,120 visual tokens per image from a 70–1,120 range; Llama 4 is variable; Qwen3.5 video uses its processor defaults; audio is 12.5 tokens/s for Muse Spark). (3) Text-backbone KV/state formulas then apply with the total sequence length including media tokens. (4) Audio-output models add an autoregressive talker/decoder with its own parameters and KV; this is no longer a text-only decoder plan.

---

## 9. KV cache and inference-memory implications

### 9.1 Generalized cache formula

```text
B_kv(S) = sum_{l in attention layers} b_cache,l * width_l * span_l(S)
B_state = sum_{l in recurrent layers} b_state,l * state_elements_l
B_request(S) = B_kv(S) + B_state
```

`width_l` and `span_l(S)` are as defined in §2.3 and §2.6; for MLA `width_l` is the latent plus RoPE key (plus indexer key if separately cached). For a batch of `B` requests, multiply by `B` minus shared-prefix savings. For KV quantization, `b_cache,l` can differ by component and layer.

### 9.2 Worked cache examples (BF16 unless stated)

| Model | Cache arithmetic (BF16) | Result |
| --- | --- | --- |
| Llama 3.1 8B | `2*32*8*128*2 = 131,072 B/token = 128 KiB/token`; ×131,072 tokens | **16.0 GiB at 128K**; 128 KiB/token |
| Llama 3.1 405B | `2*126*8*128*2 = 516,096 B/token = 504 KiB/token`; ×131,072 | **63.0 GiB at 128K** |
| DeepSeek-V3 / R1 (MLA) | `61*576*2 = 70,272 B/token`; ×131,072 | **8.58 GiB at 128K** (68.6 GiB at 1M) |
| Gemma 3 27B (5:1 local/global) | 10 global layers: `10*2*16*128*2 = 81,920 B/token`; 52 local layers capped at 1,024: `52*2*16*128*2*1024 = 436,207,616 B` fixed | **10.41 GiB at 128K** (10.0 global + 0.406 fixed); all-global would be 62 GiB |
| Gemma 4 31B (5:1, K=V global) | 10 global layers: `10*1*4*512*2 = 40,960 B/token`; 50 local layers capped at 1,024: `50*2*16*256*2*1024 = 838,860,800 B` fixed | **10.78 GiB at 256K** (10.0 global + 0.800 fixed); naive all-global with local heads ≈240 GiB |
| GPT-OSS-120B (1:1 SWA 128/global) | 18 global: `18*2*8*64*2 = 36,864 B/token`; 18 local capped at 128: `18*2*8*64*2*128 = 4,718,592 B` fixed | **4.51 GiB at 131K** (4.5 global + 0.0045 fixed) |
| Llama 4 Scout (iRoPE, 10M claimed) | 12 global layers: `12*2*8*128*2 = 49,152 B/token`; 36 chunked layers capped at 8,192: `36*2*8*128*2*8192 = 1.208 GB` fixed | **48 GiB at 1M**; **480 GiB + 1.125 GiB at 10M**; 10M requires multi-GPU/offload |
| Qwen3.5-397B-A17B | 15 full-attention layers: `15*2*2*256*2 = 30,720 B/token`; GDN state ~47.19M elements FP32 + conv ~1.66M elements | **7.5 GiB KV at 262K** + **~195 MB state** per request (~7.7 GiB total) |
| Kimi K3 (KDA + NoPE MLA) | 24 MLA layers: `24*512*2 = 24,576 B/token`; KDA state ~108.5M elements FP32 + short-conv state | **24 GiB KV at 1M** + **~434 MB KDA state + ~30 MB conv state** per request |
| Jamba 1.5 Large | 9 attention layers: `2*9*8*128*2 = 36,864 B/token`; 63 Mamba layers state | **9 GiB KV at 256K** + fixed Mamba state [Jamba1.5] |
| Muse Spark Open | Full attention on all 62 layers: `62*2*16*64*2 = 253,952 B/token` (HF blog rounds to ~250 KB) | **266 GB (~248 GiB) at 1M** [MuseSpark] |
| DeepSeek-V4.1-Flash | Global KV 890 B/token (FP4 + CSA2 cross-layer reuse); SWA caches replayed, not persisted | **~0.89 GB at 1M** global; plus bounded SWA working set [DSV4.1] |
| RWKV-7 2.9B | No KV cache; 32 layers state = 5,242,880 + 163,840 values | **~21.6 MB FP32** per request, constant in `S` [RWKV7] |
| xLSTM 7B | 32 blocks × 8 heads × 256 × 512 elements × 4 bytes | **134 MB FP32** per request, constant in `S` [xLSTM7B] |

### 9.3 Inference compute and the memory wall

- **Decode FLOPs per token (forward only):**

```text
F_decode ≈ 2*N_active + 2 * sum_{l in attention layers} n_h,l * span_l(S) * (d_qk,l + d_v,l)
           + recurrent_update_terms + indexer_terms + MTP/draft terms
```

  For a uniform GQA model at short context, `2*N_active` dominates. At long context, the attention term grows linearly with `S` on global layers; for DeepSeek-V3 128 heads with 192+128 dims, the attention score term can become material at 128K, which is exactly why V4 moved to compressed/sparse attention.

- **Weights are read, not FLOPs-limited, during batch-1 decode.** For batch 1, each decoding step reads all active weights plus KV cache; memory bandwidth determines tokens/s. For MoE, all experts must be resident even though only `k` run per token; with batch >1, weight reads amortize and expert load imbalance/communication dominate. The planner should report weights (total) and active FLOPs separately, and ideally estimate decode step time as `max(FLOPs/peak, bytes/bandwidth)`.
- **Prefill is compute-bound** and scales with the attention term; for long prompts, prefill cost can dwarf decode. Hybrid linear and sparse attention reduce prefill more than decode in some regimes. DeepSeek-V4.1's CED specifically halves prefill by projecting decoder global KV from the encoder's last layer [DSV4.1].
- **KV cache precision and prefix reuse** are now first-class architecture choices: FP8 latent KV in Mistral Large 4, mixed BF16-RoPE/FP8-rest KV in DeepSeek-V4, FP4 global KV in V4.1, int8 KV in Gemma 4 report's memory table, and "SWA bounded replay" to avoid persisting local caches [MistralLarge4][DSV4][DSV4.1][Gemma4]. A single `element_bytes` scalar is insufficient for frontier models; allow per-layer/per-component cache precision.
- **Prefix caching and agentic workloads:** shared system prompts and long tool histories make persistent KV valuable, but prefix-cache hit rates depend on chunk boundaries, compression blocks, and window eviction. DeepSeek-V4's heterogeneous cache (compressed global + finite SWA state + tails) and V4.1's cross-layer reuse are early examples of cache-aware architecture design [DSV4][DSV4.1]. For planner output, distinguish **HBM-resident working KV** (global + current SWA/state) from **persistent/offloadable KV** (prefix cache on SSD/host).
- **Speculative decoding memory:** verification of `n` draft tokens needs temporary KV slots in target layers (or recomputation of rejected suffixes); Gemma 4's drafter cross-attends target KV, so target cache grows for the accepted prefix anyway. Budget `n_draft` extra token slots per active sequence and draft-model weights separately.

---

## 10. Final mapping: what each pattern changes in the decoder-only planning model

The table below is the implementation map. Priorities: **P0** = must be represented accurately now for the dominant shipped families and frontier planning; **P1** = next 1–2 delivery cycles, needed for 2026 frontier accuracy and serving realism; **P2** = later / custom estimator, not required for first-order sizing.

Formulas use `F_train = 6*N_active + 6*Σ_l n_h,l*span_l(S)*(d_qk,l+d_v,l) + extras`, which reduces to `6*active + 12*L*q_width*S` when all layers are uniform global attention with `d_qk=d_v=d_h`. `B_kv(S) = Σ b_l*width_l*span_l(S)` reduces to `2*L*kv_width*b_kv*S`.

| Pattern | Change to parameter count | Change to FLOPs per token | Memory / activation implication | KV cache or state | Shipped examples | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| **Dense MHA/GQA/MQA** | `2*d*(q_w+kv_w)`; bias terms optional; MQA is `kv=1` | Baseline `6N` for weights; attention `6*n_h*span*(qk+v)` (training) | Weights dominate; activation scales with active MLP width | `2*n_kv*d_h*b*S` per layer | Llama 3.1, Qwen2.5/3, Mistral 7B/Small, Phi-4, Gemma 2/3 dense, Falcon-7B MQA | **P0** (already) |
| **Per-matrix attention/MLP biases** | Add `q/k/v/o` bias flags (`q_w + 2*kv_w + o_w`) and MLP biases; current `attention_bias` only covers QKV | Negligible | Negligible | None | Qwen2.5 (QKV bias); GPT-OSS (attention + MLP biases) | **P0** (flags) |
| **Learned QK-norm + sandwich RMSNorm** | `+2*d_h` per layer (QK-norm); norms `4*d` instead of `2*d` per layer | Negligible | Slightly more residual buffers/norm kernels | None | Qwen3, Gemma 3/4, OLMoE, OLMo 2; Gemma 2/3/4 sandwich | **P0** |
| **Gated vs non-gated FFN; clamping** | `g=3` SwiGLU/GeGLU; `g=2` ReLU²/GELU; biases/clamps are metadata | `g*d*I` weight FLOPs; elementwise clamp ops | Clamp limits activations, can improve stability; minor memory | None | SwiGLU: Llama/Qwen/Mistral/DeepSeek/Kimi; GeGLU: Gemma 2/3/4; ReLU²: Nemotron 3, RWKV-7; clamped: GPT-OSS 7, V4 10, Kimi K3 SiTU, M3 SwiGLU-OAI | **P0** |
| **Logit soft-capping, z-loss, muP, QK-Clip** | Softcap: constants only; z-loss/muP/QK-Clip: no inference params; QK-Clip adds no params | No inference FLOPs; training loss/optimizer steps only | Training stability; QK-Clip runs after optimizer step; muP changes HPs | None | Gemma 2 (50/30), Gemma 4 (final 30), Muse Glimmer (20); PaLM/ST-MoE z-loss; Kimi K2 QK-Clip | **P1** (metadata/training flags) |
| **MLA** | `P_MLA` formula (query LoRA, KV LoRA, up-projections, output); output gates/indexers extra | `6*n_h*span*(d_nope+d_rope+d_v)` per layer (MLA QK dims often > `d_h`) | Lower training activation for compressed KV; weights count as formula | `r_kv + (d_rope if RoPE)` per owned layer; NoPE drops rope term; indexer key extra | DeepSeek-V2/V3/R1, Kimi K2/K2.5, GLM-5, Mistral Large 4, Kimi Linear/K3 (NoPE) | **P0** |
| **Sliding-window / local-global / chunked; K=V; KV sharing; sinks** | No change for SWA/chunking; remove one projection on K=V layers; less on KV-sharing recipients; `+n_h` scalars/layer for sinks | `span=min(S,w)` (SWA) or chunk; `K=V` no FLOP change; sinks negligible | Lower attention workspace for local layers | Local layers cap at `w`; chunked cap at `c`; K=V halves; shared layers zero; sink = no token cache | Gemma 2/3/4, GPT-OSS, Llama 4, Muse Glimmer, Mistral Large 4 KV share, DeepSeek V4/V4.1 SWA | **P0** |
| **NoPE / partial RoPE / YaRN / NTK / iRoPE** | None (RoPE dims only matter for MLA cache) | None (attention mechanics unchanged) | None | None; MLA `d_rope` enters cache only if used; NoPE MLA caches only latent | SmolLM3, Llama 4, Gemma 4, Qwen3.5, Kimi K3, Muse Glimmer, Mistral Large 4, DeepSeek V4 | **P0** (metadata) |
| **MoE routed + shared + router; dense/MoE interleave** | `E*P_expert + router + s*P_shared` total; `k*P_expert + router + shared` active per token; `L_d`/`L_m` layer counts | `6*active` includes router (all logits) and shared; expert FLOPs only top-k | Weights scale with total (all experts resident); activations scale with top-k plus all-to-all buffers; optimizer/grads on all total weights | None | DeepSeek-V3/R1, Qwen3 MoE, Qwen3.5, Llama 4, Mixtral, OLMoE, Kimi K2/K3, GPT-OSS, GLM-5, M3, Mistral Large 4, Muse Spark | **P0** |
| **Advanced MoE routing: aux-free bias, hash, sqrt(softplus), sigmoid, latent MoE, shared-expert counts** | Bias `+E`/layer; hash layers may remove router; latent MoE replaces `3*d*I_e` with projection/latent dims; shared `s*I_s` explicit | Negligible for router; latent projections add matmuls; `6*active` otherwise | Router logits `d*E`; hash routing deterministic; latent MoE/Engram need custom buckets | None (Engram tables are separate conditional memory, `196B` in V4.1) | DeepSeek V3/V4/V4.1, Kimi K3, GLM-5, M3, Qwen3.5 | **P1** (P0 for basic bias/shared fields) |
| **Sparse indexer attention (DSA, MSA)** | Indexer query/key/output weights per owning layer (small vs experts) | Core attention `span ≈ top_k*block + local`; indexer cost proportional to context/compressed context; layerwise | Indexer cache adds memory; kernels needed for block-sparse | Main KV still stored (DSA: MLA latent; MSA: full GQA KV) + indexer key cache per owning layer | GLM-5, Mistral Large 4, MiniMax M3 | **P1** |
| **Compressed sparse/global attention (CSA/HCA/CSA2), CED, FP4/mixed KV, cross-layer KV/index reuse** | Adds compressors, indexers, grouped output projections, mHC/Engram/DSpark extras; use per-config component sizes | Compressed entries `S/m`; sparse top-k over compressed entries; local SWA branch; encoder/decoder split can halve prefill | Heterogeneous cache; persistent vs working cache; mHC widens residual stream | `(c + c_I)/m` per CSA layer, `c/m'` per HCA layer, + finite SWA window; cross-layer sharing reduces; V4.1 890 B/token global | DeepSeek-V4-Pro/Flash, DeepSeek-V4.1-Flash | **P1** (coarse V4/V4.1 profile) / **P2** (full fidelity) |
| **Mamba-2 / SSM layers and sequential Mamba hybrids** | `P_mamba2` formula (in/out projections, conv, dt, norm); layers can be Mamba, attention, MoE, or combined | `6*active` + scan `O(d_inner*d_state)` per layer/token; chunked prefill extra | State add is fixed; activations for conv/scan buffers; kernel-dependent | No KV; state `d_inner*d_state + conv state` per Mamba layer | Mamba-2, Jamba 1.5, Zamba2, Granite 4, Nemotron 3, Falcon-H1 | **P0** (state formula) / **P1** (full layer + hybrids) |
| **Gated DeltaNet / KDA / Lightning linear layers + 3:1 hybrid** | Linear projections + gate/decay/conv params; full-attention layers standard GQA/MLA; MoE optional | `6*active` + state update/scan; attention only on full layers; chunked parallel form in prefill | Fixed per-request state FP32; prefix state snapshots; no paged per-token cache on linear layers | State `H_v*d_k*d_v + conv` (GDN/KDA), `~H*d_k*d_v` (lightning); full layers KV only | Qwen3-Next, Qwen3.5 (397B/122B/35B/9B/4B), Kimi Linear/K3, MiniMax-Text-01/M1 | **P0** (state/KV primitive); **P1** (throughput calibration) |
| **Parallel attention+Mamba per layer; shared attention blocks** | Both mixers in each layer (Falcon-H1); shared attention weights + LoRA/adapters (Zamba/Zamba2) | Sum attention + Mamba terms per layer; shared blocks reduce parameters not per-layer FLOPs | State and KV both grow with layer count; shared block still has KV per invocation | Falcon-H1: KV on all layers + Mamba state on all layers; Zamba2: KV on 13 invocations + Mamba state on all layers | Falcon-H1, Zamba/Zamba2 | **P1** |
| **MTP / speculative drafters (MTP, DSpark, assistant)** | Add unique MTP/draft params; checkpoint may duplicate shared embed/head; exclude from backbone total | Extra training branch: ~`6*MTP_active` per step if jointly trained; draft/verify compute only when speculative decoding | Extra weights/activations; MTP training impacts optimizer state; drafters share target embeddings/KV in Gemma 4 | No backbone KV change; draft tokens need temporary target slots; standalone drafts may need own small KV | DeepSeek-V3/R1 (14B MTP), Qwen3.5/Qwen3-Next MTP, Gemma 4 drafters (76–500M), GLM-5 MTP, V4.1 DSpark | **P0** (separate accounting); **P1** (speculative throughput) |
| **Multimodal encoders / projectors / talkers** | Add encoder/projector/talker totals; per-layer embeddings for Gemma 4 E2B/E4B; audio codec decoder params | Encoder compute once per media input; media tokens add to `S` and thus attention/KV/state | Encoders add weights; media tokens add KV and prefill; output audio adds talker KV | Media tokens use the same text KV/state; output audio has a separate autoregressive cache | Llama 4, Gemma 3/4, Qwen3.5, Qwen3-Omni, Mistral Large 3/4, Kimi K2.5/K3, DeepSeek V4.1, Muse Spark, MiniMax M3 | **P0** (encoder param bucket); **P1** (media-token budgeting) |
| **mHC / Engram / DSpark / Attention Residuals** | mHC adds dynamic projection params; Engram adds conditional-memory tables (`196B` V4.1); AttnRes adds small per-block queries; DSpark adds 3 blocks | Engram lookups/gathers; mHC mixing ops; DSpark draft passes; AttnRes adds per-block aggregation | mHC streams widen residual memory (`4×` in V4); Engram tables can live in host memory with prefetch; DSpark trained after backbone | Engram: no KV, but active parameter accounting changes prefill vs decode; mHC no cache; DSpark separate | DeepSeek V4/V4.1 (mHC, Engram, DSpark), Kimi K3 (Attention Residuals) | **P1** (DSpark draft, Engram bucket) / **P2** (mHC, AttnRes, full Engram) |
| **Diffusion / block-diffusion LMs** | Not a decoder; add canvas/block size, denoising steps, bidirectional attention, self-conditioning params, encoder params if multimodal | `N_blocks * K * forward(B)` plus attention over committed prefix; no simple `6N` per output token | No growing KV inside a canvas; prefix cache only for committed blocks in block diffusion; full bidirectional diffusion re-attends over response | Usually no standard KV; block diffusion may cache committed blocks; state varies by implementation | DiffusionGemma (26B-A4B), LLaDA2.0 (16B/100B), LLaDA-8B, Dream 7B; Mercury 2 (proprietary API); Gemini Diffusion (experimental) | **P2** |
| **Niche recurrent/convolutional architectures (RWKV-7, xLSTM, Griffin/RecurrentGemma, Hyena)** | Custom mixer formulas (no attention); do not force into MHA/MoE fields | `6*active` + state update; no attention term | Fixed state per request; no KV | RWKV-7 21.6 MB; xLSTM 7B 134 MB FP32; Griffin RG-LRU state; Hyena implicit filters | RWKV-7, xLSTM 7B, RecurrentGemma, research Hyena/StripedHyena | **P2** (custom estimator / unsupported) |

### 10.1 Recommended priority list

**P0 — must support now**

1. **Layer inventory (backward compatible).** Allow per-layer or run-length layer types: dense/MoE FFN, attention/SWA/chunked/MLA/linear/Mamba, with per-layer `n_heads`, `n_kv_heads`, `head_dim`, `qk_dim`, `v_dim`, `window`, `chunk`, `k_eq_v`, `kv_source`, and `rope` flags. Default to the existing uniform `ModelSpec` when absent.
2. **MLA** with exact parameter formula, latent KV cache (`r_kv + d_rope`, or `r_kv` for NoPE), and attention FLOPs using `d_qk` and `d_v` rather than a single `q_width`.
3. **Local/global/SWA/chunked attention, K=V, cross-layer KV sharing, attention sinks, NoPE/partial RoPE metadata, and per-layer KV cache summation.** This covers Gemma 2/3/4, GPT-OSS, Llama 4, Muse Glimmer, Qwen3.5, Kimi K3, and Mistral Large 4 without a 10–22× cache error.
4. **MoE with explicit `L_d`/`L_m`, shared expert count/width, router, top-k, bias flag, and latent-MoE metadata**, plus separate total vs active accounting and a documented active-parameter convention.
5. **Basic linear/hybrid layer primitive**: fixed recurrent state (`GDN/KDA`: `H_v*d_k*d_v + conv`; `lightning`: state; include the Mamba-2 `d_inner*d_state + conv` state formula) and KV only on full-attention layers. This is required now for Qwen3.5, Kimi K3, Kimi Linear, and Qwen3-Next; full Mamba-2 parameter/throughput modeling and the wider hybrid registry are P1.
6. **MTP/draft/encoder buckets**: exclude MTP and multimodal encoders from the backbone active path by default; report `backbone_total`, `active_main`, `mtp_total`, `draft_total`, `encoder_total`, and `engram_total` separately. Add bias flags (`q`, `k`, `v`, `o`, MLP), learned QK-norm, and sandwich-norm counts.
7. **Memory and compute consistency**: weights use total parameters; training optimizer/gradient memory uses total; active FLOPs use active; add the recomputation multiplier to time/cost when activation checkpointing is enabled; report KV slope (`B/token`) and fixed state/sequence separately.

**P1 — next**

1. **Sparse indexer attention (DSA/MSA)**: indexer parameter/cache fields, `top_k` and block size, indexer FLOPs scaling with visible/compressed context, core-attention FLOPs bounded by selected blocks, per-owner and index-reuse counts.
2. **Full hybrid/general SSM support**: Mamba-2 parameter formula and chunked prefill/scan cost, parallel attention+Mamba layers (Falcon-H1), shared-attention layers (Zamba2), 9:1 Mamba/attention hybrids (Granite 4), mixed Mamba/MoE/attention stacks (Nemotron 3), and model-specific state-dtype/prefix-cache notes.
3. **Advanced 2026 MoE**: hash routing (no learned router on hash layers), `sqrt(softplus)`/sigmoid scoring metadata, latent MoE projections, shared-expert counts, modality-specific router biases, and conditional-memory (Engram) tables with a lookup/host-memory model.
4. **KV precision heterogeneity and sharing**: per-layer/per-component cache bytes (BF16/F8/F4), K=V, KV-source layers, indexer cache, cross-layer KV/index reuse; distinguish HBM-resident working KV from persistent/offloaded prefix cache.
5. **Speculative and semi-autoregressive drafters**: MTP/DSpark/assistant weights and draft compute, verification-length scheduling, acceptance-rate assumptions, and target KV slot overhead.
6. **Multimodal token budgets and audio-output stacks**: encoder/projector totals, image/audio/video token counts, talker/codec decoder parameters and KV; text-only fallback that skips encoders.
7. **DeepSeek-V4/V4.1 profile**: CSA/HCA/CSA2 cache approximation, CED prefill/decode split, FP4 mixed cache, mHC/Engram/Attention-Residuals as extension hooks. (Full fidelity can stay P2; a coarse V4/V4.1 estimator is P1 because both models are open frontier references.)

**P2 — later / watch list**

1. **Full compressed/sparse frontier engine model**: exact CSA/HCA/CSA2/Lightning-indexer block caching, SWA bounded replay, hierarchical sparse indexer, CED, FP4 KV, mHC, Engram optimization/training accounting.
2. **Diffusion and block-diffusion language models**: separate denoising-step estimator for DiffusionGemma, LLaDA2.x, Mercury 2-class APIs, and future hybrid AR/diffusion models; quality/speed uncertainty is high.
3. **Custom recurrent/convolutional architectures**: RWKV-7, xLSTM, Griffin/RecurrentGemma, Hyena/StripedHyena, and future linear-attention variants outside the GDN/KDA/Mamba-2 primitives.
4. **Advanced throughput modeling**: roofline decode time (memory bandwidth vs FLOPs), expert-parallel all-to-all, prefix-cache hit-rate economics, batch-dependent MoE weight reads, speculative acceptance-rate curves, and RL rollout-specific caching.
5. **Longer-term 2026+ variants beyond the P1 hooks**: full Attention Residuals/mHC modeling, LeRoPE/SSMax and other custom positional schemes, modality-specific KV/caches, and architectures whose details are only in vendor reports without public weights.

### 10.2 Suggested schema shape for the planner

A compact extension that preserves existing API calls:

```text
ModelSpec v2 (defaults reproduce v1):
  ... existing fields ...
  layer_plan: [ {count, kind: dense|moe, attention: mha|gqa|mqa|mla|mamba2|gdn|kda|lightning|...,
                  heads, kv_heads, head_dim, qk_dim, v_dim, q_lora, kv_lora, rope_dim,
                  window, chunk, k_eq_v, kv_source, sinks, qk_norm, norm_placement,
                  bias_q, bias_k, bias_v, bias_o, mlp_bias,
                  experts, active_experts, expert_intermediate, shared_experts,
                  shared_intermediate, latent_dim, activation, gated,
                  state_heads, state_k_dim, state_v_dim, state_d_state, conv_kernel} ]
  mtp: {kind: none|mtp|assistant|dspark, modules, active_params, unique_params, checkpoint_params}
  encoders: {vision_params, audio_params, projector_params, talker_params, media_token_rules}
  conditional_memory: {engram_params, layers, lookup_cost}
  cache: {weight_bytes, kv_bytes_by_component, state_bytes, persistent_vs_working}
```

Outputs should include, at minimum: `total_params`, `active_params_main`, `active_params_train`, `mtp_params`, `encoder_params`, `train_flops_per_token` (with recompute factor), `decode_flops_per_token`, `kv_bytes_per_token_slope`, `kv_bytes_fixed_per_sequence`, `state_bytes_per_sequence`, `pretrained_weight_bytes` (by precision), and `activation_bytes_estimate`. All existing fields and responses can remain unchanged for models where `layer_plan` is omitted.

---

## Sources

All URLs were accessed on 30 December 2026. Dates are publication or release dates; where a page has no explicit publication date, the access date applies.

### 2026 frontier models and reports

- **[Qwen3.5]** Qwen Team, "Qwen3.5: Towards Native Multimodal Agents," 13 February 2026, https://qwen.ai/blog?id=qwen3.5. Model cards/configs: https://huggingface.co/Qwen/Qwen3.5-397B-A17B, https://huggingface.co/Qwen/Qwen3.5-122B-A10B, https://huggingface.co/Qwen/Qwen3.5-35B-A3B, https://huggingface.co/Qwen/Qwen3.5-9B, https://huggingface.co/Qwen/Qwen3.5-4B (accessed 30 Dec 2026).
- **[DSV4]** DeepSeek-AI, "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence," arXiv:2606.19348, 26 April 2026, https://arxiv.org/abs/2606.19348; "DeepSeek-V4 Preview: Entering the Era of Affordable Million-Token Context," 24 April 2026, https://www.deepseek.com/en/news/v4-preview; configs: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json and https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json (accessed 30 Dec 2026).
- **[DSV4.1]** DeepSeek-AI, "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression," arXiv:2609.19969, 17 September 2026, https://arxiv.org/abs/2609.19969; "Introducing DeepSeek-V4.1-Flash," 10 September 2026, https://www.deepseek.com/en/news/deepseek-v4-1-flash; config: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json (accessed 30 Dec 2026).
- **[KimiK3]** Kimi Team, "Kimi K3: Open Frontier Intelligence," arXiv:2607.24653, 16 July 2026 (v2 7 August 2026), https://arxiv.org/abs/2607.24653; blog, 16 July 2026, https://www.kimi.ai/blog/kimi-k3; config: https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json (accessed 30 Dec 2026).
- **[Gemma4]** Gemma Team (Google DeepMind), "Gemma 4 Technical Report," arXiv:2607.02770, 24 July 2026, https://arxiv.org/abs/2607.02770; Hugging Face blog, 2 April 2026, https://huggingface.co/blog/gemma4; model card, https://gemma.ai/models/gemma-4/model-card; release dates, https://gemma.ai/models/releases; config: https://huggingface.co/google/gemma-4-31B/blob/main/config.json and https://huggingface.co/google/gemma-4-26B-A4B/blob/main/config.json (accessed 30 Dec 2026).
- **[Gemma4-MTP]** Gemma documentation, "Speed-up Gemma 4 with Multi-Token Prediction," https://gemma.ai/get-started/capabilities/mtp; Google, "Multi-token-prediction in Gemma 4," 5 May 2026, https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4; Gemma 4 report §2.6 (accessed 30 Dec 2026).
- **[GLM5]** GLM-5 Team, "GLM-5: from Vibe Coding to Agentic Engineering," arXiv:2602.15763, 17 February 2026, https://arxiv.org/abs/2602.15763; Z.ai blog, 12 February 2026, https://z.ai/blog/glm-5; config: https://huggingface.co/zai-org/GLM-5/blob/main/config.json (accessed 30 Dec 2026).
- **[MiniMaxM3]** MiniMax, "MiniMax M3: Frontier Coding, 1M Context, Native Multimodality — All in One Model," 1 June 2026, https://www.minimax.io/blog/minimax-m3; "MiniMax Sparse Attention," arXiv:2606.13392, 11 June 2026, https://arxiv.org/abs/2606.13392; model card: https://huggingface.co/MiniMaxAI/MiniMax-M3 (accessed 30 Dec 2026).
- **[MistralLarge4]** Mistral AI, "Introducing Mistral Large 4," 6 October 2026, https://mistral.ai/news/mistral-large-4; model documentation, https://docs.mistral.ai/models/mistral-large-4; Hugging Face blog, 29 October 2026, https://huggingface.co/blog/mistral-large4; vLLM blog, 29 October 2026, https://vllm.ai/blog/2026-10-29-mistral-large-4; config: https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json (accessed 30 Dec 2026).
- **[MuseSpark]** Meta, "Muse Spark Open (816B-A42B)" model card, 15 October 2026, https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B; Hugging Face blog, 15 October 2026, https://huggingface.co/blog/meta-muse-spark-open (accessed 30 Dec 2026).
- **[MuseGlimmer]** Meta, "Muse Glimmer 30B" model card, https://huggingface.co/meta-models/Muse-Glimmer-30B; Hugging Face blog, 10 August 2026, https://huggingface.co/blog/muse-glimmer; "Muse Glimmer 30B: An On-Device Agentic Model," arXiv:2610.24628, 2026, https://arxiv.org/abs/2610.24628; config: https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/main/config.json; Meta Research blog, 10 August 2026, https://research.meta.ai/blog/introducing-muse-glimmer-open-agentic-model (accessed 30 Dec 2026).
- **[KimiK2.5]** Kimi Team, "Kimi K2.5: Visual Agentic Intelligence," arXiv:2602.02276, January 2026, https://arxiv.org/abs/2602.02276; blog, 27 January 2026, https://www.kimi.ai/blog/kimi-k2-5; repository, https://github.com/MoonshotAI/Kimi-K2.5.
- **[Qwen3-Omni]** Qwen Team, Qwen3-Omni-30B-A3B model config, https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct (accessed 30 Dec 2026).

### 2023–2025 shipped models

- **[Llama31]** Meta, "Introducing Llama 3.1: Our most capable models to date," 23 July 2024, https://ai.meta.com/blog/meta-llama-3-1/; "The Llama 3 Herd of Models," arXiv:2407.21783, https://arxiv.org/abs/2407.21783; configs: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct and https://huggingface.co/meta-llama/Llama-3.1-405B (accessed 30 Dec 2026).
- **[Llama4]** Meta, "The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation," 5 April 2025, https://ai.meta.com/blog/llama-4-multimodal-intelligence/; model card, https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md; Hugging Face blog, 5 April 2025, https://huggingface.co/blog/llama4-release.
- **[Llama4-config]** Meta fairseq2 Llama 4 configuration, https://github.com/facebookresearch/fairseq2/blob/main/src/fairseq2/models/llama4/config.py (accessed 30 Dec 2026).
- **[Qwen2.5]** Qwen Team, "Qwen2.5: A Party of Foundation Models," 18 September 2024, https://qwenlm.github.io/blog/qwen2.5/; "Qwen2.5 Technical Report," arXiv:2412.15115, https://arxiv.org/abs/2412.15115; configs: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct and https://huggingface.co/Qwen/Qwen2.5-72B-Instruct (accessed 30 Dec 2026).
- **[Qwen3]** Qwen Team, "Qwen3: Think Deeper, Act Faster," 28 April 2025, https://qwenlm.github.io/blog/qwen3/; "Qwen3 Technical Report," arXiv:2505.09388, 14 May 2025, https://arxiv.org/abs/2505.09388; configs: https://huggingface.co/Qwen/Qwen3-8B, https://huggingface.co/Qwen/Qwen3-32B, https://huggingface.co/Qwen/Qwen3-30B-A3B, https://huggingface.co/Qwen/Qwen3-235B-A22B (accessed 30 Dec 2026).
- **[Qwen3-Next]** Qwen Team, "Qwen3-Next: Towards Ultimate Training & Inference Efficiency," 10 September 2025, https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd; model card: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct; config: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json (accessed 30 Dec 2026).
- **[Gemma2]** Gemma Team, "Gemma 2: Improving Open Language Models at a Practical Size," arXiv:2408.00118, 27 June 2024, https://arxiv.org/abs/2408.00118.
- **[Gemma3]** Gemma Team, "Gemma 3 Technical Report," arXiv:2503.19786, 12 March 2025, https://arxiv.org/abs/2503.19786; config: https://huggingface.co/google/gemma-3-27b-it (accessed 30 Dec 2026).
- **[Phi4]** Microsoft Research, "Phi-4 Technical Report," arXiv:2412.08905, December 2024, https://arxiv.org/abs/2412.08905; config: https://huggingface.co/microsoft/phi-4/blob/main/config.json (accessed 30 Dec 2026).
- **[SmolLM3]** Hugging Face, "SmolLM3: smol, multilingual, long-context reasoner," 8 July 2025, https://huggingface.co/blog/smollm3; model card: https://huggingface.co/HuggingFaceTB/SmolLM3-3B; config: https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/config.json (accessed 30 Dec 2026).
- **[Mistral7B]** Mistral AI, "Mistral 7B," arXiv:2310.06825, September 2023, https://arxiv.org/abs/2310.06825; config: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/blob/main/config.json (accessed 30 Dec 2026).
- **[MistralSmall3.2]** Mistral AI, "Mistral Small 3.2 released," 20 June 2025, https://docs.mistral.ai/resources/release-notes/2025-06-20-mistral-small-3-2-release; config: https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/blob/main/config.json (accessed 30 Dec 2026).
- **[Mistral3]** Mistral AI, "Introducing Mistral 3," 2 December 2025, https://mistral.ai/news/mistral-3; model card: https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512; released configuration: https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/main/params.json (accessed 30 Dec 2026).
- **[Mixtral]** Mistral AI, "Mixtral of Experts," arXiv:2401.04088, January 2024, https://arxiv.org/abs/2401.04088; release blog, 11 December 2023, https://mistral.ai/news/mixtral-of-experts/; config: https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1 (accessed 30 Dec 2026).
- **[OLMoE]** Muennighoff et al., "OLMoE: Open Mixture-of-Experts Language Models," arXiv:2409.02060, September 2024, https://arxiv.org/abs/2409.02060; config: https://huggingface.co/allenai/OLMoE-1B-7B-0924/blob/main/config.json (accessed 30 Dec 2026).
- **[DSV2]** DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model," arXiv:2405.04434, May 2024, https://arxiv.org/abs/2405.04434.
- **[DSV3]** DeepSeek-AI, "DeepSeek-V3 Technical Report," arXiv:2412.19437, December 2024, https://arxiv.org/abs/2412.19437; weight documentation, https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md; config: https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json (accessed 30 Dec 2026).
- **[DSR1]** DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," arXiv:2501.12948, January 2025, https://arxiv.org/abs/2501.12948.
- **[KimiK2]** Kimi Team, "Kimi K2: Open Agentic Intelligence," arXiv:2507.20534, July 2025, https://arxiv.org/abs/2507.20534; config: https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json (accessed 30 Dec 2026).
- **[GPTOSS]** OpenAI, "gpt-oss-120b & gpt-oss-20b Model Card," arXiv:2508.10925, 5 August 2025, https://arxiv.org/abs/2508.10925; "Introducing gpt-oss," 5 August 2025, https://openai.com/index/introducing-gpt-oss/; configs: https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json and https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json (accessed 30 Dec 2026).
- **[KimiLinear]** Kimi Team, "Kimi Linear: An Expressive, Efficient Attention Architecture," arXiv:2510.26692, 30 October 2025, https://arxiv.org/abs/2510.26692; config: https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/config.json (accessed 30 Dec 2026).
- **[MiniMax01]** MiniMax, "MiniMax-01: Scaling Foundation Models with Lightning Attention," arXiv:2501.08313, 14 January 2025, https://arxiv.org/abs/2501.08313; repository: https://github.com/MiniMax-AI/MiniMax-01; release note, 15 January 2025, https://www.minimax.io/news/minimax-01-series-2.
- **[MiniMaxM2]** MiniMax, "MiniMax-M2" release, 27 October 2025, https://www.minimax.io/news/minimax-m2; "The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence," arXiv:2605.26494, https://arxiv.org/abs/2605.26494; config: https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/config.json (accessed 30 Dec 2026).
- **[Falcon2]** TII, "Falcon2-11B Technical Report," arXiv:2407.14885, July 2024, https://arxiv.org/abs/2407.14885 (includes Falcon-7B/40B architecture table used for MQA/GQA comparison).
- **[Qwen3-Omni]** Qwen Team, Qwen3-Omni-30B-A3B model card/config, https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct (accessed 30 Dec 2026).

### Linear-attention, SSM, and hybrid models

- **[Mamba2]** Dao and Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," arXiv:2405.21060, May 2024, https://arxiv.org/abs/2405.21060; Mamba-2 2.7B config: https://huggingface.co/state-spaces/mamba2-2.7b (accessed 30 Dec 2026).
- **[GatedDeltaNet]** Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule," arXiv:2412.06464, December 2024, https://arxiv.org/abs/2412.06464.
- **[Jamba]** Lieber et al., "Jamba: A Hybrid Transformer-Mamba Language Model," arXiv:2403.19887, March 2024, https://arxiv.org/abs/2403.19887.
- **[Jamba1.5]** Jamba Team, "Jamba-1.5: Hybrid Transformer-Mamba Models at Scale," arXiv:2408.12570, 22 August 2024, https://arxiv.org/abs/2408.12570; AI21 blog, 22 August 2024, https://www.ai21.com/blog/announcing-jamba-model-family.
- **[Zamba]** Glorioso et al., "Zamba: A Compact 7B SSM Hybrid Model," arXiv:2405.16712, May 2024, https://arxiv.org/abs/2405.16712.
- **[Zamba2]** Glorioso et al., "The Zamba2 Suite: Technical Report," arXiv:2411.15242, November 2024, https://arxiv.org/abs/2411.15242; model card: https://huggingface.co/Zyphra/Zamba2-7B.
- **[FalconH1]** TII, "Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance," arXiv:2507.22448, July 2025, https://arxiv.org/abs/2507.22448; blog, 20 May 2025, https://falcon-lm.github.io/blog/falcon-h1; config: https://huggingface.co/tiiuae/Falcon-H1-34B-Instruct/blob/main/config.json (accessed 30 Dec 2026).
- **[RWKV7]** Peng et al., "RWKV-7 'Goose' with Expressive Dynamic State Evolution," arXiv:2503.14456, 18 March 2025, https://arxiv.org/abs/2503.14456; RWKV-7 2.9B card: https://huggingface.co/RWKV/RWKV7-2.9B-20260805 (accessed 30 Dec 2026).
- **[Griffin]** De et al., "Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models," arXiv:2402.19427, February 2024, https://arxiv.org/abs/2402.19427.
- **[RecurrentGemma]** Botev et al., "RecurrentGemma: Moving Past Transformers for Efficient Open Language Models," arXiv:2404.07839, April 2024, https://arxiv.org/abs/2404.07839; model overview: https://deepmind.google/models/gemma/recurrentgemma.
- **[xLSTM]** Beck et al., "xLSTM: Extended Long Short-Term Memory," arXiv:2405.04517, May 2024, https://arxiv.org/abs/2405.04517.
- **[xLSTM7B]** Beck et al., "xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference," arXiv:2503.13427, 17 March 2025, https://arxiv.org/abs/2503.13427; config: https://huggingface.co/NX-AI/xLSTM-7b/blob/main/config.json (accessed 30 Dec 2026).
- **[Granite4]** IBM, "IBM Granite 4.0: Hyper-efficient, High Performance Hybrid Models for Enterprise," 2 October 2025, https://www.ibm.com/new/announcements/ibm-granite-4-0-hyper-efficient-high-performance-hybrid-models; configs: https://huggingface.co/ibm-granite/granite-4.0-h-small/blob/main/config.json and https://huggingface.co/ibm-granite/granite-4.0-h-tiny/blob/main/config.json (accessed 30 Dec 2026).
- **[Nemotron3]** NVIDIA, "Nemotron 3 Nano: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning," technical report, 23 December 2025, https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Nano-Technical-Report.pdf; Hugging Face blog, 15 December 2025, https://huggingface.co/blog/nvidia/nemotron-3-nano-efficient-open-intelligent-models; config: https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json (accessed 30 Dec 2026).
- **[Hyena]** Poli et al., "Hyena Hierarchy: Towards Larger Convolutional Language Models," arXiv:2302.10866, February 2023, https://arxiv.org/abs/2302.10866.

### Diffusion language models

- **[Mercury]** Inception Labs, "Mercury: Ultra-Fast Language Models Based on Diffusion," arXiv:2506.17298, 17 June 2025, https://arxiv.org/abs/2506.17298; launch blog, February 2025, https://www.inceptionlabs.ai/blog/introducing-mercury.
- **[Mercury2]** Inception Labs, "Introducing Mercury 2," 24 February 2026, https://www.inceptionlabs.ai/blog/introducing-mercury-2; Business Wire announcement, 24 February 2026, https://www.businesswire.com/news/home/20260224034496/en/Inception-Launches-Mercury-2-the-Fastest-Reasoning-LLM-5x-Faster-Than-Leading-Speed-Optimized-LLMs-with-Dramatically-Lower-Inference-Cost.
- **[GeminiDiffusion]** Google DeepMind, "Gemini Diffusion: a new frontier in text generation and editing," 20 May 2025, https://blog.google/technology/google-deepmind/gemini-diffusion; model page (still labelled experimental demo), https://deepmind.google/models/gemini-diffusion/ (accessed 30 Dec 2026).
- **[DiffusionGemma]** DiffusionGemma Team (Google DeepMind), "DiffusionGemma Technical Report," arXiv:2608.00146, 31 July 2026, https://arxiv.org/abs/2608.00146; Google blog, 10 June 2026, https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation; vLLM blog, 10 June 2026, https://vllm.ai/blog/2026-06-10-diffusion-gemma; model card, https://gemma.ai/models/diffusiongemma/model-card; config: https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/main/config.json (accessed 30 Dec 2026).
- **[LLaDA]** Nie et al., "Large Language Diffusion Models," arXiv:2502.09992, 14 February 2025, https://arxiv.org/abs/2502.09992; project page, https://ml-gsai.github.io/LLaDA-demo.
- **[LLaDAMoE]** Zhu et al., "LLaDA-MoE: A Sparse MoE Diffusion Language Model," arXiv:2509.24389, 29 September 2025, https://arxiv.org/abs/2509.24389.
- **[LLaDA2]** InclusionAI, "LLaDA2.0: Scaling Up Diffusion Language Models to 100B," arXiv:2512.15745, 10 December 2025, https://arxiv.org/abs/2512.15745; model card: https://huggingface.co/inclusionAI/LLaDA2.0-flash and https://huggingface.co/inclusionAI/LLaDA2.0-mini (accessed 30 Dec 2026); LLaDA2.X repository (2.1/2.2 notes), https://github.com/inclusionAI/LLaDA2.X.
- **[Dream]** Ye et al., "Dream 7B: Diffusion Large Language Models," arXiv:2508.15487, 21 August 2025, https://arxiv.org/abs/2508.15487; project page, https://hkunlp.github.io/blog/2025/dream.

### Methods and foundational references

- **[MQA]** Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need," arXiv:1911.02150, November 2019, https://arxiv.org/abs/1911.02150.
- **[GQA]** Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," arXiv:2305.13245, May 2023, https://arxiv.org/abs/2305.13245.
- **[RoPE]** Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding," arXiv:2104.09864, April 2021, https://arxiv.org/abs/2104.09864.
- **[YaRN]** Peng et al., "YaRN: Efficient Context Window Extension of Large Language Models," arXiv:2309.00071, September 2023, https://arxiv.org/abs/2309.00071.
- **[PI]** Chen et al., "Extending Context Window of Large Language Models via Positional Interpolation," arXiv:2306.15595, June 2023, https://arxiv.org/abs/2306.15595.
- **[NoPE]** Yang et al., "RoPE to NoRoPE and Back Again: A New Hybrid Attention Strategy," arXiv:2501.18795, January 2025, https://arxiv.org/abs/2501.18795.
- **[StreamingLLM]** Xiao et al., "Efficient Streaming Language Models with Attention Sinks," arXiv:2309.17453, September 2023, https://arxiv.org/abs/2309.17453.
- **[RMSNorm]** Zhang and Sennrich, "Root Mean Square Layer Normalization," arXiv:1910.07467, October 2019, https://arxiv.org/abs/1910.07467.
- **[GLUVariants]** Shazeer, "GLU Variants Improve Transformer," arXiv:2002.05202, February 2020, https://arxiv.org/abs/2002.05202.
- **[Primer]** So et al., "Primer: Searching for Efficient Transformers for Language Modeling," arXiv:2109.08668, September 2021, https://arxiv.org/abs/2109.08668.
- **[PaLM]** Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways," arXiv:2204.02311, April 2022, https://arxiv.org/abs/2204.02311.
- **[STMoe]** Zoph et al., "ST-MoE: Designing Stable and Transferable Sparse Expert Models," arXiv:2202.08906, February 2022, https://arxiv.org/abs/2202.08906.
- **[MuP]** Yang et al., "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer," arXiv:2203.03466, March 2022, https://arxiv.org/abs/2203.03466.
- **[MTP]** Gloeckle et al., "Better & Faster Large Language Models via Multi-token Prediction," arXiv:2404.19737, April 2024, https://arxiv.org/abs/2404.19737.
- **[SpecDecode]** Leviathan et al., "Fast Inference from Transformers via Speculative Decoding," arXiv:2211.17192, November 2022, https://arxiv.org/abs/2211.17192.
- **[Medusa]** Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads," arXiv:2401.10774, January 2024, https://arxiv.org/abs/2401.10774.
- **[EAGLE]** Li et al., "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty," arXiv:2406.16858, June 2024, https://arxiv.org/abs/2406.16858.
- **[OLMo2]** OLMo Team, "2 OLMo 2 Furious," arXiv:2501.00656, December 2024, https://arxiv.org/abs/2501.00656.

### Internal references consulted

- `docs/engineering/frontier-program.md` — model arithmetic, tiers, sizing, planner memory/time/cost, activation-checkpointing assumptions.
- `modelanvil/runners/training/frontier/spec.py` — current `ModelSpec`, `breakdown`, `flops_per_token`, `kv_cache_bytes_per_token`, and preset envelopes.
