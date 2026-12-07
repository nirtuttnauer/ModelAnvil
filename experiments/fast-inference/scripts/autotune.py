#!/usr/bin/env python3
"""First-run auto-tuner for local GGUF decode speed (experimental).

Finds the fastest CPU configuration for this machine and model, checks that the
experimental kernels give the same answers as stock ggml, and caches the choice
so later runs start instantly.

Knobs it searches:
  * build:   each llama-bench it finds (e.g. native = AMX path on Intel Xeon,
             zen4 = AVX-512 repack path), or the ones given with --bench
  * kernels: MODELANVIL_EXPERIMENTAL_KERNELS=0 (stock ggml) or 1 (anvil kernels)
  * variant: ANVIL_NEON_VARIANT=a|b on ARM; ANVIL_X86_WIDTH=256 (ymm kernel) on AVX-512 x86
  * threads: 1, performance cores, physical cores, all logical CPUs
  * sieve:   MODELANVIL_SIEVE_DENSITY, only with --sieve 0.5,0.3 (it's lossy)

Method (successive halving, alternating to cancel drift on noisy machines):
  1. every candidate gets a short decode run (tg16, 1 rep)
  2. the best few get longer alternating rounds (tg64), median wins
  3. a candidate with the flag on only wins if its logits match stock ggml of the
     same build: max abs difference within --max-logit-diff and the same top token
     on at least --min-argmax-agree of 32 decode steps (logits_check next to llama-bench)

Usage:
  autotune.py MODEL.gguf [--bench PATH ...] [--budget SECONDS]
              [--cache FILE] [--force] [--json]
Prints the chosen environment (and the cache entry with --json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

CACHE_VERSION = 1
DEFAULT_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "modelanvil" / "kernel-tune.json"


@dataclass(frozen=True)
class Candidate:
    bench: str
    build: str
    kernels: int
    threads: int
    variant: str = ""
    sieve: str = ""  # MODELANVIL_SIEVE_DENSITY, lossy: only searched with --sieve
    width: str = ""  # ANVIL_X86_WIDTH: "256" picks the ymm Q4_K kernel on AVX-512 builds

    def env(self) -> dict[str, str]:
        e = {"MODELANVIL_EXPERIMENTAL_KERNELS": str(self.kernels)}
        if self.variant:
            e["ANVIL_NEON_VARIANT"] = self.variant
        if self.sieve:
            e["MODELANVIL_SIEVE_DENSITY"] = self.sieve
        if self.width:
            e["ANVIL_X86_WIDTH"] = self.width
        return e

    def label(self) -> str:
        v = f" variant={self.variant}" if self.variant else ""
        sv = f" sieve={self.sieve}" if self.sieve else ""
        w = f" width={self.width}" if self.width else ""
        return f"{self.build} kernels={'anvil' if self.kernels else 'stock'} threads={self.threads}{v}{w}{sv}"


@dataclass
class Result:
    candidate: Candidate
    samples: list[float] = field(default_factory=list)

    @property
    def median(self) -> float:
        return statistics.median(self.samples) if self.samples else 0.0


# ----------------------------------------------------------------------------- machine facts
def _sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_info() -> dict:
    info: dict = {"arch": platform.machine(), "system": platform.system(), "logical": os.cpu_count() or 1}
    if info["system"] == "Darwin":
        info["model"] = _sysctl("machdep.cpu.brand_string")
        info["physical"] = int(_sysctl("hw.physicalcpu") or info["logical"])
        perf = _sysctl("hw.perflevel0.physicalcpu")
        info["performance"] = int(perf) if perf else info["physical"]
        second = _sysctl("hw.perflevel1.physicalcpu")
        info["second_level"] = int(second) if second else 0
        info["features"] = sorted(
            f for f in ("FEAT_DotProd", "FEAT_I8MM", "FEAT_SME", "FEAT_SME2", "FEAT_BF16")
            if _sysctl(f"hw.optional.arm.{f}") == "1"
        )
    else:
        model, flags, cores = "", set(), set()
        try:
            text = Path("/proc/cpuinfo").read_text()
        except OSError:
            text = ""
        phys_id = "0"
        for line in text.splitlines():
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            if key in ("model name", "Model") and not model:
                model = val
            elif key in ("flags", "Features") and not flags:
                flags = set(val.split())
            elif key == "physical id":
                phys_id = val
            elif key == "core id":
                cores.add((phys_id, val))
        info["model"] = model
        info["physical"] = len(cores) or info["logical"]
        info["performance"] = info["physical"]
        wanted = ("avx2", "avx512f", "avx512_vnni", "avx512vbmi", "avx_vnni", "amx_int8", "asimddp", "i8mm", "sve", "sve2")
        info["features"] = sorted(f for f in wanted if f in flags)
    return info


def fingerprint(cpu: dict, model: Path, benches: list[str]) -> str:
    st = model.stat()
    parts = [json.dumps(cpu, sort_keys=True), model.name, str(st.st_size)]
    for b in benches:
        try:
            parts.append(f"{b}:{int(Path(b).stat().st_mtime)}")
        except OSError:
            parts.append(b)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- measuring
def run_tg(c: Candidate, model: Path, n: int, reps: int, timeout: float = 600) -> float:
    env = {**os.environ, **c.env()}
    cmd = [c.bench, "-m", str(model), "-t", str(c.threads), "-p", "0", "-n", str(n), "-r", str(reps), "-o", "csv"]
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return 0.0
    lines = [l for l in out.strip().splitlines() if l and not l.startswith("build_commit")]
    if not lines:
        return 0.0
    try:
        return float(lines[-1].split(",")[-2].strip('"'))
    except (ValueError, IndexError):
        return 0.0


def logits_match(check: str, model: Path, c: Candidate, max_diff: float, min_agree: float) -> tuple[bool, str]:
    """Compare logits with the flag on vs off for the same build. Needs the logits_check tool."""
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        return False, "numpy missing: cannot verify, kernels stay off"
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for k in (0, 1):
            p = Path(d) / f"lg{k}.bin"
            ref = Candidate(c.bench, c.build, 0, c.threads)
            env = {**os.environ, **(c.env() if k else ref.env())}
            r = subprocess.run([check, str(model), str(p)], env=env, capture_output=True, timeout=600)
            if r.returncode != 0 or not p.exists():
                return False, "logits check failed to run"
            paths.append(p)
        a = np.fromfile(paths[0], dtype=np.float32)
        b = np.fromfile(paths[1], dtype=np.float32)
        steps = 32
        if a.size != b.size or a.size % steps:
            return False, "logits size mismatch"
        a, b = a.reshape(steps, -1), b.reshape(steps, -1)
        diff = float(abs(a - b).max())
        agree = float((a.argmax(1) == b.argmax(1)).mean())
        ok = agree >= min_agree and diff <= max_diff
        return ok, f"max abs diff {diff:.4f}, argmax agreement {agree:.2f}"


def thread_options(cpu: dict) -> list[int]:
    opts = {1, cpu.get("performance", 1), cpu.get("physical", 1), cpu.get("logical", 1)}
    # Apple M-series: using every core collapses decode (measured on an M5 Pro: 18 threads 3-7 t/s,
    # 12 threads 256 t/s), so also try the larger core cluster on its own and all cores but two.
    if cpu.get("second_level"):
        opts |= {cpu["second_level"], max(1, cpu.get("physical", 1) - 2)}
    return sorted(t for t in opts if t >= 1)


def find_benches(explicit: list[str]) -> list[tuple[str, str]]:
    if explicit:
        return [(b, Path(b).parent.parent.name) for b in explicit]
    work = Path(os.environ.get("WORK", "/tmp/k")) / "llama.cpp"
    found = []
    for build in ("build", "build-zen4"):
        p = work / build / "bin" / "llama-bench"
        if p.exists():
            found.append((str(p), "native" if build == "build" else build.removeprefix("build-")))
    if not found and shutil.which("llama-bench"):
        found.append((shutil.which("llama-bench"), "system"))
    return found


def tune(args) -> dict:
    model = Path(args.model).resolve()
    cpu = cpu_info()
    benches = find_benches(args.bench)
    if not benches:
        sys.exit("no llama-bench found (pass --bench)")
    key = fingerprint(cpu, model, [b for b, _ in benches])
    cache_path = Path(args.cache)
    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except (OSError, json.JSONDecodeError):
            cache = {}
    if not args.force and cache.get("version") == CACHE_VERSION and key in cache.get("entries", {}):
        entry = cache["entries"][key]
        entry["cached"] = True
        return entry

    t0 = time.time()
    is_arm = cpu["arch"] in ("arm64", "aarch64")
    has_avx512 = not is_arm and "avx512f" in cpu.get("features", [])
    cands = []
    for bench, build in benches:
        for th in thread_options(cpu):
            cands.append(Candidate(bench, build, 0, th))
            for v in (("a", "b") if is_arm else ("",)):
                cands.append(Candidate(bench, build, 1, th, v))
                if has_avx512:
                    # Zen 4 runs zmm as two ymm halves: let the machine pick the width.
                    cands.append(Candidate(bench, build, 1, th, v, width="256"))
                for d in args.sieve:
                    cands.append(Candidate(bench, build, 1, th, v, d))

    log = []
    # Round 1: short run for everyone.
    results = {c: Result(c) for c in cands}
    for c in cands:
        v = run_tg(c, model, 16, 1)
        results[c].samples.append(v)
        log.append(f"r1 {c.label()}: {v:.2f} t/s")
        if args.verbose:
            print(log[-1], file=sys.stderr)
    ranked = sorted(results.values(), key=lambda r: r.median, reverse=True)
    # Always keep the best stock config as the baseline.
    best_stock = next((r for r in ranked if r.candidate.kernels == 0), None)
    finalists = [r.candidate for r in ranked[: args.finalists]]
    if best_stock and best_stock.candidate not in finalists:
        finalists.append(best_stock.candidate)

    # Round 2: alternating longer runs within the time budget.
    final = {c: Result(c) for c in finalists}
    rounds = 0
    while rounds < args.rounds and (rounds < 2 or time.time() - t0 < args.budget):
        for c in finalists:
            final[c].samples.append(run_tg(c, model, 64, 1))
        rounds += 1
    ranked = sorted(final.values(), key=lambda r: r.median, reverse=True)
    for r in ranked:
        log.append(f"r2 {r.candidate.label()}: median {r.median:.2f} t/s over {len(r.samples)}")
        if args.verbose:
            print(log[-1], file=sys.stderr)

    # Correctness gate for the experimental kernels.
    baseline = next((r for r in ranked if r.candidate.kernels == 0), ranked[-1])
    chosen, verdict = baseline, "stock ggml"
    for r in ranked:
        if r.candidate.kernels == 0:
            chosen, verdict = r, "stock ggml"
            break
        check = args.logits_check or str(Path(r.candidate.bench).parent / "logits_check")
        if not Path(check).exists():
            log.append(f"skip {r.candidate.label()}: no logits_check tool, experimental kernels need verification")
            continue
        ok, why = logits_match(check, model, r.candidate, args.max_logit_diff, args.min_argmax_agree)
        log.append(f"verify {r.candidate.label()}: {'ok' if ok else 'REJECTED'} ({why})")
        if ok:
            chosen, verdict = r, f"anvil kernels, verified: {why}"
            break

    c = chosen.candidate
    entry = {
        "cpu": cpu,
        "model": model.name,
        "bench": c.bench,
        "build": c.build,
        "threads": c.threads,
        "env": c.env(),
        "decode_tps": round(chosen.median, 2),
        "baseline": {"label": baseline.candidate.label(), "decode_tps": round(baseline.median, 2)},
        "speedup_vs_best_stock": round(chosen.median / baseline.median, 3) if baseline.median else None,
        "verdict": verdict,
        "seconds": round(time.time() - t0, 1),
        "tuned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "log": log,
        "cached": False,
    }
    cache.setdefault("entries", {})[key] = entry
    cache["version"] = CACHE_VERSION
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2))
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--bench", action="append", default=[], help="llama-bench binary (repeatable)")
    ap.add_argument("--logits-check", help="logits_check binary (default: logits_check next to each llama-bench)")
    ap.add_argument("--max-logit-diff", type=float, default=0.5)
    ap.add_argument("--min-argmax-agree", type=float, default=0.9,
                    help="share of steps whose top token must match stock ggml (random-weight test models have near ties)")
    ap.add_argument("--sieve", type=lambda v: [d for d in v.split(",") if d], default=[],
                    help="also try Sieve at these densities, e.g. 0.5,0.3 (lossy: still gated by the logits check)")
    ap.add_argument("--budget", type=float, default=120, help="seconds for the longer rounds")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    entry = tune(args)
    if args.json:
        print(json.dumps(entry, indent=2))
    else:
        src = "cached" if entry["cached"] else f"tuned in {entry['seconds']}s"
        print(f"# {entry['build']}, {entry['threads']} threads, {entry['decode_tps']} t/s ({src}; {entry['verdict']})")
        print(f"# best stock: {entry['baseline']['label']} at {entry['baseline']['decode_tps']} t/s")
        for k, v in entry["env"].items():
            print(f"export {k}={v}")
        print(f"export ANVIL_THREADS={entry['threads']}")
        print(f"export ANVIL_LLAMA_BENCH={entry['bench']}")


if __name__ == "__main__":
    main()
