# Two-computer training check (2026-12-11 03:07:27 UTC)

Model: a tiny random Llama (`home_training_check.py tiny`), 40 LoRA steps.

| | This computer | Helper |
|---|---|---|
| Device | CPU (cpu) | CPU (cpu) |
| Memory | 15.7 GiB | 15.7 GiB |
| Wall-clock | 12.6 s | 14.1 s |
| Status | completed | completed |

Sent to the helper: 1637 bytes in 0.776 s (files the helper already had from an earlier run are not sent again). Identical weights: True. Identical losses: True.
Speed-up from training on the helper: 0.89x.

## Split between both computers

Central (one computer, all data): 34.22% in 6.1 s.

- iid, same-work: 34.76% (+0.54 points against one computer), 48.6 s
- iid, same-time: 35.65% (+1.43 points against one computer), 65.8 s
- skewed, same-work: 34.76% (+0.54 points against one computer), 44.6 s
- skewed, same-time: 34.76% (+0.54 points against one computer), 55.3 s

## About this run

Both "computers" were processes on one 4-core cloud container (no GPU): helper mode ran as its own process with its own data folder, at 127.0.0.1:47895. So this run checks the plumbing (pairing, preflight, identical weights and losses, the federated split, the report), not a speed-up. The real test needs a second physical computer; see [Train on another computer at home](../../home-training.md#the-two-computer-test).
