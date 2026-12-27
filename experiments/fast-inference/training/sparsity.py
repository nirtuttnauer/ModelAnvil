"""FFN activation sparsity as Sieve sees it, and a lossless neuron re-ordering that helps.

Sieve skips the weights of an ffn_down input *quad* (4 consecutive FFN neurons) only
when all 4 are zero. Neurons that rarely fire, grouped together, give more all-zero
quads, so we sort FFN neurons by firing rate (permute gate/up rows and down columns
the same way: the model's function is unchanged) and save a permuted checkpoint.

usage: sparsity.py CKPT.pt [--permute OUT.pt]"""
import sys, argparse
import numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__file__))
from slm import load

@torch.no_grad()
def stats(model, data, ctx=256, n_tok=60_000):
    model.eval()
    n = n_tok // ctx
    rows = torch.from_numpy(np.stack([data[j * ctx:(j + 1) * ctx] for j in range(n)]).astype(np.int64))
    acts = []
    for i in range(0, n, 16):
        st = []
        model(rows[i:i + 16], st)
        acts.append([s.reshape(-1, s.shape[-1]) for s in st])
    per_layer = [torch.cat([a[l] for a in acts]) for l in range(len(acts[0]))]
    return per_layer

def quad_density(h):
    """fraction of 4-neuron quads that are not all zero (what Sieve has to read)"""
    q = (h != 0).reshape(h.shape[0], -1, 4).any(-1)
    return q.float().mean().item()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--permute")
    ap.add_argument("--data", default="/tmp/data")
    a = ap.parse_args()
    model, ck = load(a.ckpt)
    valid = np.fromfile(f"{a.data}/valid.bin", dtype=np.uint16)
    train = np.fromfile(f"{a.data}/train.bin", dtype=np.uint16)
    H = stats(model, valid)
    zero = np.mean([(h == 0).float().mean().item() for h in H])
    qd = np.mean([quad_density(h) for h in H])
    print(f"{a.ckpt}: FFN zeros {zero:.3f}, neuron density {1-zero:.3f}, quad density {qd:.3f} "
          f"(per layer {' '.join(f'{quad_density(h):.2f}' for h in H)})")
    if a.permute:
        Ht = stats(model, train[:200_000])                   # firing rates from training text
        for blk, h in zip(model.blocks, Ht, strict=False):
            rate = (h != 0).float().mean(0)
            perm = torch.argsort(rate)                       # rare neurons first, grouped
            blk.gate.weight.data = blk.gate.weight.data[perm]
            blk.up.weight.data = blk.up.weight.data[perm]
            blk.down.weight.data = blk.down.weight.data[:, perm]
            for lin, dim in ((blk.gate, 0), (blk.up, 0), (blk.down, 1)):
                if lin.mask is not None:
                    lin.mask = lin.mask.index_select(dim, perm)
        H2 = stats(model, valid)
        qd2 = np.mean([quad_density(h) for h in H2])
        print(f"  after firing-rate sort: quad density {qd2:.3f} (per layer {' '.join(f'{quad_density(h):.2f}' for h in H2)})")
        sd = model.state_dict()
        torch.save(dict(config=ck["config"], model=sd, log=ck.get("log"), args=ck.get("args")), a.permute)
        print("  saved", a.permute)

if __name__ == "__main__":
    main()
