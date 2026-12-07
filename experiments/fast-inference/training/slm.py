"""Tiny llama-architecture SLM trainer for the training-aware speed experiments
(board 2, ideas 37 to 42). CPU only, small enough to train in minutes.

The model matches llama.cpp's "llama" graph exactly (RMSNorm, RoPE on adjacent
pairs = LLAMA_ROPE_TYPE_NORM, gated FFN, tied embeddings), so export_gguf.py can
write it without any weight permutation and llama-perplexity scores the same model.

Training-aware options:
  --act silu|relu|relu2   FFN gate activation (relu/relu2 make FFN activations exactly sparse)
  --l1 C                  activation-sparsity regularizer: C * mean|h| on the FFN hidden state
  --qat q4_0              fake-quantize every linear weight to ggml's Q4_0 grid (straight-through)
  --qat ternary           BitNet b1.58 style {-1,0,1} * mean|W| weights (straight-through)
  --sparse24              2:4 structured sparsity: keep the 2 largest of every 4 inputs per row
  --kd TEACHER.pt         logit distillation from a teacher checkpoint (for draft models)
"""
import argparse, math, time, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- quantizers (straight-through) ----------------

def fake_q4_0(w):
    """ggml quantize_row_q4_0_ref, blocks of 32 along the input dim, fp16 scale."""
    shp = w.shape
    b = w.reshape(-1, 32)
    idx = b.abs().argmax(dim=1, keepdim=True)
    mx = torch.gather(b, 1, idx)                     # signed value with the largest magnitude
    d = (mx / -8.0).half().float()
    idv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.trunc(b * idv + 8.5), 0, 15)
    return ((q - 8.0) * d).reshape(shp)

def fake_ternary(w):
    s = w.abs().mean().clamp(min=1e-8).half().float()
    return torch.clamp(torch.round(w / s), -1, 1) * s

def mask24(w):
    """keep the 2 largest-magnitude weights in each group of 4 consecutive inputs"""
    g = w.detach().abs().reshape(-1, 4)
    keep = g.argsort(dim=1, descending=True)[:, :2]
    m = torch.zeros_like(g).scatter_(1, keep, 1.0)
    return m.reshape(w.shape)

class QLinear(nn.Linear):
    def __init__(self, i, o):
        super().__init__(i, o, bias=False)
        self.qat = None
        self.register_buffer("mask", None, persistent=True)
    def effective(self):
        w = self.weight
        if self.mask is not None:
            w = w * self.mask
        if self.qat == "q4_0":
            w = w + (fake_q4_0(w) - w).detach()
        elif self.qat == "ternary":
            w = w + (fake_ternary(w) - w).detach()
        return w
    def forward(self, x):
        return F.linear(x, self.effective())

# ---------------- model ----------------

class RMSNorm(nn.Module):
    def __init__(self, n, eps=1e-5):
        super().__init__(); self.w = nn.Parameter(torch.ones(n)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w

def rope(x, cos, sin):
    # x: B, H, T, D ; rotate adjacent pairs (llama.cpp LLAMA_ROPE_TYPE_NORM)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack([o1, o2], dim=-1).flatten(-2)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        E, H, KV, Fd = c["dim"], c["heads"], c["kv"], c["ff"]
        self.H, self.KV, self.hd = H, KV, E // H
        self.attn_norm = RMSNorm(E); self.ffn_norm = RMSNorm(E)
        self.q = QLinear(E, E); self.k = QLinear(E, KV * self.hd); self.v = QLinear(E, KV * self.hd)
        self.o = QLinear(E, E)
        self.gate = QLinear(E, Fd); self.up = QLinear(E, Fd); self.down = QLinear(Fd, E)
        self.act = c["act"]
    def ffn_hidden(self, x):
        g = self.gate(x)
        if self.act == "silu": a = F.silu(g)
        elif self.act == "relu": a = F.relu(g)
        elif self.act == "relu2": a = F.relu(g).square()
        else: raise ValueError(self.act)
        return a * self.up(x)
    def forward(self, x, cos, sin, stats):
        B, T, E = x.shape
        h = self.attn_norm(x)
        q = self.q(h).view(B, T, self.H, self.hd).transpose(1, 2)
        k = self.k(h).view(B, T, self.KV, self.hd).transpose(1, 2)
        v = self.v(h).view(B, T, self.KV, self.hd).transpose(1, 2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        if self.KV != self.H:
            k = k.repeat_interleave(self.H // self.KV, dim=1); v = v.repeat_interleave(self.H // self.KV, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, E))
        hid = self.ffn_hidden(self.ffn_norm(x))
        if stats is not None:
            stats.append(hid)
        return x + self.down(hid)

class SLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c["vocab"], c["dim"])
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c["layers"])])
        self.norm = RMSNorm(c["dim"])
        hd = c["dim"] // c["heads"]
        inv = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
        t = torch.arange(c["ctx"]).float()
        f = torch.outer(t, inv)
        self.register_buffer("cos", f.cos(), persistent=False)
        self.register_buffer("sin", f.sin(), persistent=False)
        for n, p in self.named_parameters():
            if p.dim() == 2 and "emb" not in n:
                nn.init.normal_(p, std=0.02 / (math.sqrt(2 * c["layers"]) if n.endswith(("o.weight", "down.weight")) else 1))
    def forward(self, idx, stats=None):
        T = idx.shape[1]
        x = self.emb(idx)
        cos, sin = self.cos[:T], self.sin[:T]
        for b in self.blocks:
            x = b(x, cos, sin, stats)
        return F.linear(self.norm(x), self.emb.weight)
    def linears(self):
        return [m for m in self.modules() if isinstance(m, QLinear)]

# ---------------- data / eval ----------------

def batches(data, bs, ctx, rng):
    while True:
        ix = rng.integers(0, len(data) - ctx - 1, bs)
        x = np.stack([data[i:i + ctx] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1:i + ctx + 1] for i in ix]).astype(np.int64)
        yield torch.from_numpy(x), torch.from_numpy(y)

@torch.no_grad()
def evaluate(model, data, ctx, max_tokens=120_000):
    """perplexity on non-overlapping ctx windows (second half of each window scored,
    like llama-perplexity) + FFN activation sparsity"""
    model.eval()
    n = min(len(data) - 1, max_tokens) // ctx
    nll, cnt, zeros, tot, small = 0.0, 0, 0, 0, 0
    for i in range(0, n, 16):
        rows = [data[j * ctx:(j + 1) * ctx + 1] for j in range(i, min(n, i + 16))]
        a = torch.from_numpy(np.stack(rows).astype(np.int64))
        stats = []
        lg = model(a[:, :-1], stats)
        h = ctx // 2
        nll += F.cross_entropy(lg[:, h:].reshape(-1, lg.shape[-1]), a[:, h + 1:].reshape(-1), reduction="sum").item()
        cnt += a[:, h + 1:].numel()
        for s in stats:
            zeros += (s == 0).sum().item(); tot += s.numel()
            small += (s.abs() < 1e-2 * s.abs().amax(-1, keepdim=True)).sum().item()
    model.train()
    return dict(ppl=math.exp(nll / cnt), ffn_zero=zeros / max(tot, 1), ffn_small=small / max(tot, 1))

def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = SLM(ck["config"])
    for l in m.linears():
        l.mask = None
    sd = ck["model"]
    # masks are buffers that may or may not exist
    for name, mod in m.named_modules():
        if isinstance(mod, QLinear) and f"{name}.mask" in sd and sd[f"{name}.mask"] is not None:
            mod.mask = sd[f"{name}.mask"]
    m.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".mask")}, strict=False)
    for l in m.linears():
        l.qat = ck["config"].get("qat")
    return m, ck

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--dim", type=int, default=256); ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4); ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--ff", type=int, default=768); ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--act", default=None); ap.add_argument("--l1", type=float, default=0.0)
    ap.add_argument("--qat", default=None); ap.add_argument("--sparse24", action="store_true")
    ap.add_argument("--kd"); ap.add_argument("--kd-alpha", type=float, default=0.9); ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval-every", type=int, default=500)
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(os.cpu_count())
    train = np.fromfile(f"{a.data}/train.bin", dtype=np.uint16)
    valid = np.fromfile(f"{a.data}/valid.bin", dtype=np.uint16)
    if a.init:
        model, ck = load(a.init)
        c = dict(ck["config"])
    else:
        c = dict(dim=a.dim, layers=a.layers, heads=a.heads, kv=a.kv, ff=a.ff, ctx=a.ctx, vocab=a.vocab, act=a.act or "silu")
        model = SLM(c)
    if a.act:
        c["act"] = a.act
        for b in model.blocks: b.act = a.act
    c["qat"] = a.qat
    for l in model.linears(): l.qat = a.qat
    if a.sparse24:
        for l in model.linears(): l.mask = mask24(l.weight)
        c["sparse24"] = True
    teacher = None
    if a.kd:
        teacher, _ = load(a.kd); teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    model.c = c
    print("config", json.dumps(c), "params", sum(p.numel() for p in model.parameters()))
    print("start", evaluate(model, valid, c["ctx"], 40_000), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(a.seed)
    it = batches(train, a.bs, c["ctx"], rng)
    t0 = time.time(); log = []
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1, step / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups: g["lr"] = lr
        x, y = next(it)
        stats = [] if a.l1 > 0 else None
        lg = model(x, stats)
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        if teacher is not None:
            with torch.no_grad():
                tl = teacher(x)
            T = a.kd_temp
            kd = F.kl_div(F.log_softmax(lg / T, -1), F.log_softmax(tl / T, -1), log_target=True, reduction="batchmean") * T * T / x.shape[1]
            loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd
        if stats:
            loss = loss + a.l1 * sum(s.abs().mean() for s in stats) / len(stats)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} lr {lr:.2e} {(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, valid, c["ctx"], 40_000 if step < a.steps else 120_000)
            ev["step"] = step; log.append(ev); print("eval", ev, flush=True)
    sd = model.state_dict()
    for name, mod in model.named_modules():
        if isinstance(mod, QLinear) and mod.mask is not None:
            sd[f"{name}.mask"] = mod.mask
    torch.save(dict(config=c, model=sd, log=log, args=vars(a)), a.out)
    print("saved", a.out, "final", log[-1])

if __name__ == "__main__":
    main()
