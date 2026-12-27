# Federated adapters

Several computers can each train a LoRA adapter on their own share of the data, without seeing the other shares, and the adapters are merged into one. Rounds repeat this: every computer starts the next round from the merged adapter. It is an experiment outside the app: ModelAnvil neither ships nor starts it, and its trainer refuses to begin a run from another adapter.

- `federated.py` merges adapters, weighted by each share's size. Methods:
  - `fedavg` averages the A and B matrices separately (cheap, approximate).
  - `exact` writes the exact weighted average of the weight changes (scale · B · A) as one adapter of rank N·r. Good for a final merge only: training on from a stacked adapter is unstable.
  - `svd` takes the exact average and cuts it back to rank r with a truncated SVD, computed through the small factors so the full weight matrix is never decomposed. It is the best rank-r approximation of the true average.
  Adapters must share rank, alpha, rsLoRA and target modules. DoRA and per-layer ranks are refused.
- `trainer_from_adapter.py` runs the shipped trainer, starting from an existing adapter with a fresh optimizer.
- `check.py <model dir | tiny> <new work dir> [--steps S --devices N --rounds R]` is the fixed benchmark. The data never changes (seeded). It trains one central run for S steps on all the data, then federated runs for every split (`iid`: rows dealt at random; `skewed`: each computer only has one slice of the task) and budget (`same-work`: S/N steps per computer, the same total compute; `same-time`: S steps per computer, the same wall-clock as central), and scores answer-token accuracy and loss on held-out rows no computer trained on. Every computer is a process on this machine.

Recorded run (11 December 2026, [results](../../docs/engineering/verification/home-training-2026-12-11/federated-results.json)): tiny random Llama, a counting task (720 training rows, 120 held out), LoRA r=8, central run 240 steps, 3 computers, 16 rounds, CPU in a cloud container. One of the three computers was a paired helper in its own process (over the helper protocol); the other two were processes on the same machine. Accuracy is on answer tokens; the base model scores 0%, central training 99.6%.

| Split | Budget | fedavg | svd | exact |
|---|---|---|---|---|
| iid | same-work | 96.60 (−3.00) | 97.15 (−2.45) | 97.15 (−2.45) |
| iid | same-time | 99.68 (+0.08) | 99.84 (+0.24) | 99.84 (+0.24) |
| skewed | same-work | 88.77 (−10.83) | 89.25 (−10.35) | 89.17 (−10.43) |
| skewed | same-time | 99.45 (−0.15) | 99.45 (−0.15) | 99.45 (−0.15) |

What it shows:
- With the same wall-clock budget (each computer trains as many steps as the central run), the merged model is within 0.3 points of central training on both splits, which meets this phase's bar (within 1 point).
- With the same total compute, merging costs 2–3 points on evenly dealt data and about 10 points when each computer only has one slice of the task. Merging averages the computers' progress rather than adding it up.
- Skewed data needs many rounds: with 4 rounds instead of 16 the same-time gap was 13–18 points.
- `svd` was never worse than `fedavg` by more than 0.1 points and is the default to use. The same configurations run all-local gave the same scores as with the helper.
- No wall-clock gain is claimed: on a tiny model each round's process start and scoring dominate (about 100 s per federated configuration against 9 s central). The gain needs bigger models, where training time outweighs that overhead, on separate physical computers.

It was left out because it has shown no time saved between real computers. Tests: `cd experiments/federated-adapters && python -m unittest test_federated` (needs torch and safetensors).
