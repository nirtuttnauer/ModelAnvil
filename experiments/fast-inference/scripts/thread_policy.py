#!/usr/bin/env python3
"""Idea 60: thread count, SMT and spin policy per CPU.

Sweeps, for decode (tg64) and prompt (pp256) separately:
  * thread counts: 1, physical-1, physical cores, all logical CPUs (SMT siblings included)
  * placement:     OS default vs pinned one-thread-per-physical-core (--cpu-mask + --cpu-strict 1)
  * spin policy:   --poll 0 (sleep at barriers), 50 (default), 100 (always spin)
with MODELANVIL_EXPERIMENTAL_KERNELS as given in the environment (default 1).
Rounds alternate over all configs to cancel drift; medians are reported.

Usage: thread_policy.py MODEL.gguf [--bench llama-bench] [--rounds 3] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autotune import cpu_info  # noqa: E402


def physical_first_mask() -> str | None:
    """Hex mask with one logical CPU per physical core (Linux only)."""
    base = Path("/sys/devices/system/cpu")
    if not base.exists():
        return None
    seen, cpus = set(), []
    for d in sorted(base.glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
        sib = d / "topology" / "thread_siblings_list"
        if not sib.exists():
            continue
        key = sib.read_text().strip()
        if key not in seen:
            seen.add(key)
            cpus.append(int(d.name[3:]))
    if not cpus:
        return None
    return hex(sum(1 << c for c in cpus))


def run(bench: str, model: str, mode: str, threads: int, poll: int, mask: str | None) -> float:
    cmd = [bench, "-m", model, "-t", str(threads), "--poll", str(poll), "-r", "2", "-o", "csv"]
    cmd += ["-p", "0", "-n", "64"] if mode == "tg" else ["-p", "256", "-n", "0"]
    if mask:
        cmd += ["-C", mask, "--cpu-strict", "1"]
    env = {**os.environ}
    env.setdefault("MODELANVIL_EXPERIMENTAL_KERNELS", "1")
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900).stdout.strip().splitlines()
        return float(out[-1].split(",")[-2].strip('"'))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--bench", default=str(Path(os.environ.get("WORK", "/tmp/k")) / "llama.cpp/build/bin/llama-bench"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--json")
    args = ap.parse_args()
    cpu = cpu_info()
    phys, logical = cpu.get("physical", 1), cpu.get("logical", 1)
    threads = sorted({1, max(1, phys - 1), phys, logical})
    mask = physical_first_mask() if logical > phys else None
    configs = []
    for mode in ("tg", "pp"):
        for t in threads:
            for poll in (0, 50, 100):
                configs.append((mode, t, poll, None))
            if mask and t <= phys:
                configs.append((mode, t, 50, mask))
    res = {c: [] for c in configs}
    for _ in range(args.rounds):
        for c in configs:
            res[c].append(run(args.bench, args.model, *c))
    print(f"CPU: {cpu.get('model')} ({cpu['arch']}), {phys} physical / {logical} logical, kernels={os.environ.get('MODELANVIL_EXPERIMENTAL_KERNELS', '1')}")
    rows = []
    for mode in ("tg", "pp"):
        best = max(statistics.median(res[c]) for c in configs if c[0] == mode)
        print(f"\n{'decode tg64' if mode == 'tg' else 'prompt pp256'} (t/s, median of {args.rounds})")
        print(f"{'threads':>7} {'poll 0':>8} {'poll 50':>8} {'poll 100':>9} {'pinned':>8}")
        for t in threads:
            vals = [statistics.median(res[(mode, t, p, None)]) for p in (0, 50, 100)]
            pin = statistics.median(res[(mode, t, 50, mask)]) if mask and (mode, t, 50, mask) in res else None
            cells = [f"{v:8.1f}" + ("*" if v == best else " ") for v in vals]
            pin_s = (f"{pin:8.1f}" + ("*" if pin == best else " ")) if pin is not None else "       -"
            print(f"{t:>7} {cells[0]}{cells[1]}{cells[2]} {pin_s}")
            rows.append({"mode": mode, "threads": t, "poll0": vals[0], "poll50": vals[1], "poll100": vals[2], "pinned": pin})
    if args.json:
        Path(args.json).write_text(json.dumps({"cpu": cpu, "host": platform.node(), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
