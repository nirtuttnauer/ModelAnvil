"""Train SmolLM2-135M for a few steps on every device this machine offers, and report time and memory.

    python scripts/machine_probe.py            # needs torch and transformers; prints one JSON line per device

It answers which free build machines can run the nightly build. It uses plain PyTorch, not ModelAnvil.
"""
import json
import os
import platform
import resource
import subprocess
import sys
import time

MODEL, REVISION = 'HuggingFaceTB/SmolLM2-135M-Instruct', '12fd25f77366fa6b3b4b768ec3050bf629380bac'
STEPS, TOKENS = 10, 256


def total_memory():
    if platform.system() == 'Darwin':
        return int(subprocess.check_output(['sysctl', '-n', 'hw.memsize']))
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')


def train(torch, device):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(7)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    tokens = torch.randint(0, 40000, (1, TOKENS), device=device)
    losses, began = [], time.perf_counter()
    for _ in range(STEPS):
        loss = model(input_ids=tokens, labels=tokens).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
    return {'seconds_per_step': round((time.perf_counter() - began) / STEPS, 2), 'first_loss': round(losses[0], 3), 'last_loss': round(losses[-1], 3)}


def main():
    import torch
    devices = ['cpu'] + (['mps'] if torch.backends.mps.is_available() else []) + (['cuda'] if torch.cuda.is_available() else [])
    machine = {'machine': f'{platform.system()} {platform.machine()}', 'processors': os.cpu_count(),
               'memory_gb': round(total_memory() / 1e9, 1), 'torch': torch.__version__}
    for device in devices:
        if len(sys.argv) < 2:  # a process per device, so one crash or memory peak doesn't hide the next
            done = subprocess.run([sys.executable, __file__, device], capture_output=True, text=True)
            print(done.stdout.strip() or json.dumps({**machine, 'device': device, 'error': done.stderr.strip().splitlines()[-1:]}), flush=True)
        elif sys.argv[1] == device:
            row = {**machine, 'device': device, **train(torch, device)}
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system() == 'Darwin' else 1024)
            print(json.dumps({**row, 'peak_memory_gb': round(peak / 1e9, 1),
                              **({'device_memory_gb': round(torch.mps.driver_allocated_memory() / 1e9, 1)} if device == 'mps' else {})}))


if __name__ == '__main__':
    main()
