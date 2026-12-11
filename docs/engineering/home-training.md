# Train on another computer at home (experimental)

Send a fine-tune from one ModelAnvil to another computer on the same home network, for example from a laptop to a desktop with a bigger GPU. The run is still owned by the computer that launched it: its database, datasets, checkpoints and the finished model stay there. Only the trainer process runs on the other computer.

It is off by default. Turn it on with both flags, on both computers:

```
MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1
MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1
```

Home training uses the [imported-model runtime](scale-training.md) (`modelanvil.hf-causal-lm.v1`), so it trains any imported Hugging Face causal LM with LoRA, QLoRA or full fine-tuning.

## Using it

1. On the computer that will do the training (the **helper**), open Infrastructure > Home computers and turn on **Helper mode**. It shows a 16-character pairing code and the computer's address. Without the desktop app, run `python manage.py run_home_helper`.
2. On the computer you work on, choose **Find computers** (or **Pair by address**), pick the helper and type the code.
3. The helper appears as a worker in its own pool, `Home computer · <name>`. Choose that pool in Fine-tune > Advanced and launch as usual. Preflight asks the helper for its device and memory and plans memory against them.

The desktop app runs the service that feeds paired helpers (`--service home-training`) and restarts helper mode on launch if it was left on. Outside the desktop app, run `python manage.py run_home_training` next to the API.

## How it works

| Step | What happens |
| --- | --- |
| Pairing | The helper has a self-signed certificate. Its pairing code is 7 characters of the certificate's SHA-256 fingerprint plus a 5-character one-time secret. The main computer checks the fingerprint part before it sends the secret, so a machine in the middle cannot pair with its own certificate. The helper returns a bearer token; the main computer pins the full fingerprint and stores the token sealed with the installation's secrets key. |
| Placement | A paired helper is one worker. Its capabilities (backend, device, memory, package versions, trainer digest) come from the helper. Preflight, launch and the claim each ask the helper again; the run's pins record the helper's observed device, so a changed device refuses the run like a changed local GPU. |
| Training | `scale_runtime` stages the base model and tokenized examples exactly as for a local run, then `RemoteChild` uploads them (cached on the helper by SHA-256, so the base model is sent once) and starts `scale/trainer.py` there. Trainer events stream back by long polling; each checkpoint folder is downloaded before the checkpoint is committed, so resume, early stopping and the best-checkpoint export are unchanged. The merge-and-export step also runs on the helper. |
| Same code | Both computers must have the same `trainer.py` and `planner.py` (the trainer digest). Otherwise the helper is listed with "different ModelAnvil version" and takes no work. |

## Security rules

- The helper answers only loopback, private and link-local addresses, over TCP and UDP. It never opens a port on the router.
- Every request except `hello` and `pair` needs the token. Each code pairs one computer, expires after 10 minutes and is replaced after 5 wrong tries.
- Jobs read only files uploaded into their own folder (no absolute paths or `..`), and the trainer gets no ModelAnvil or database settings.
- One job at a time. A paired computer can replace its own job (after a restart) but not another computer's. A job nobody has asked about for 15 minutes is stopped.
- Pairing, removing and helper mode need an organization-scoped administrator key. Members can see paired computers.

## API

| Route | Who | What |
| --- | --- | --- |
| `GET /api/v1/home-computers/` | member | `{enabled, can_manage, computers, helper}`; `{enabled: false}` when the flag is off |
| `POST /api/v1/home-computers/discover/` | admin | broadcast on the network, list helpers that answer |
| `POST /api/v1/home-computers/pair/` | admin | `{address, port, code}` |
| `POST /api/v1/home-computers/{id}/` | member | check on it now |
| `DELETE /api/v1/home-computers/{id}/` | admin | unpair; the worker goes offline and its pool drains |
| `GET/POST /api/v1/home-computers/helper/` | admin | helper mode on this computer: `{enabled}` or `{new_code: true}` |

Helper protocol (HTTPS on port 47870, discovery on UDP 47871): `GET /v1/hello`, `POST /v1/pair`, `POST /v1/unpair`, `HEAD|PUT /v1/files/{sha256}`, `POST /v1/jobs`, `GET /v1/jobs/{id}/events?after=&wait=`, `GET /v1/jobs/{id}/files?dir=`, `GET /v1/jobs/{id}/file?path=`, `POST /v1/jobs/{id}/stop`, `DELETE /v1/jobs/{id}`.

## Checking it

`scripts/home_training_check.py <model dir | tiny> <new work dir> [steps]` starts helper mode as its own process with its own data folder, pairs a fresh installation with it through the API, and launches the same LoRA run twice: on this computer and on the helper. It writes both runs' losses, wall-clock time, bytes sent and whether the trained weights are identical. With `--helper <address>:<port> --code <code>` it uses helper mode on a real second computer instead.

Recorded run (11 December 2026, [results](verification/home-training-2026-12-11/cpu-results.json)): a tiny random Llama, 40 LoRA steps on CPU in a cloud container. The helper was a separate process with its own data folder on the same machine. Losses at every step and the published weights (`weights_sha256`) were identical to the local run; the helper run took 14.5 s against 12.0 s locally, including 1.2 s to send 0.65 MB.

`modelanvil/compute/test_home_training.py` covers pairing, the code and certificate checks, path rules, the job lifecycle, discovery, the API, `RemoteChild`, and (with torch installed) a tiny model trained through a paired helper with the same weights as a local run.

## The two-computer test

`scripts/two_computer_check.py` is the test that answers whether training on another computer at home saves time. It is ready to run between two physical computers; until it has been, no wall-clock gain is claimed.

On the helper (the same ModelAnvil commit):

```
MODELANVIL_EXPERIMENTAL_HOME_TRAINING=1 MODELANVIL_EXPERIMENTAL_SCALE_TRAINING=1 python manage.py run_home_helper
```

On the computer you work on:

```
python scripts/two_computer_check.py --helper <helper address>:47870 \
    --model hf:HuggingFaceTB/SmolLM2-135M-Instruct --work /tmp/two-computers --steps 200 --federated
```

It asks for the code the helper shows each time it pairs (each code works once). In order, it:

1. Checks both computers: device, memory and ModelAnvil version (a different trainer digest stops it).
2. Runs the same LoRA run on this computer and on the helper through the app's own API, and reports wall-clock time for each, bytes sent, and whether losses and weights are identical.
3. With `--federated`, splits the data between the two computers, merges their adapters (`svd`) and compares with one computer training on all of it.

It writes `report.md` and `results.json` to the work folder, ready to copy into `docs/engineering/verification/`. A gain needs a helper with a faster device than this computer (for example a desktop GPU helping a laptop). A dry run with both sides on one machine ([report](verification/two-computers-dry-run-2026-12-11/report.md)) shows the plumbing, not a speed-up.

## Limits

- Not yet run between two physical computers. The recorded runs used two processes on one machine, so they show correctness, not a wall-clock gain; a gain needs a helper with a faster device than the computer you work on.
- One helper per run. A run in the app is not split across computers yet; federated adapters (below) are the groundwork for that.
- Discovery uses a UDP broadcast, which some guest or mesh Wi-Fi networks block; pair by address there.
- Uploads are not resumable: a dropped connection during the first upload of a large base model starts that file again.

## Federated adapters (experimental, phase C)

Several computers can each train a LoRA adapter on their own share of the data, without seeing the other shares, and the adapters are merged into one. Rounds repeat this: every computer starts the next round from the merged adapter. This is not wired into runs in the app yet; it is a library, a trainer option and a fixed benchmark, behind `MODELANVIL_EXPERIMENTAL_FEDERATED_ADAPTERS=1`.

- `modelanvil/runners/training/scale/federated.py` merges adapters, weighted by each share's size. Methods:
  - `fedavg` averages the A and B matrices separately (cheap, approximate).
  - `exact` writes the exact weighted average of the weight changes (scale · B · A) as one adapter of rank N·r. Good for a final merge only: training on from a stacked adapter is unstable.
  - `svd` takes the exact average and cuts it back to rank r with a truncated SVD, computed through the small factors so the full weight matrix is never decomposed. It is the best rank-r approximation of the true average.
  Adapters must share rank, alpha, rsLoRA and target modules. DoRA and per-layer ranks are refused.
- The trainer accepts `init_adapter_dir`: the run starts from that adapter with a fresh optimizer (unlike `resume_dir`, which also restores the optimizer and step). It is one of the helper protocol's path fields, so a helper can train a round too.
- `scripts/federated_lora_check.py <model dir | tiny> <new work dir> [--steps S --devices N --rounds R --helper address:port:code]` is the fixed benchmark. The data never changes (seeded). It trains one central run for S steps on all the data, then federated runs for every split (`iid`: rows dealt at random; `skewed`: each computer only has one slice of the task) and budget (`same-work`: S/N steps per computer, the same total compute; `same-time`: S steps per computer, the same wall-clock as central), and scores answer-token accuracy and loss on held-out rows no computer trained on. Each `--helper` is a paired helper on another computer; the rest run as processes here.

Recorded run (11 December 2026, [results](verification/home-training-2026-12-11/federated-results.json)): tiny random Llama, a counting task (720 training rows, 120 held out), LoRA r=8, central run 240 steps, 3 computers, 16 rounds, CPU in a cloud container. One of the three computers was a paired helper in its own process (over the helper protocol); the other two were processes on the same machine. Accuracy is on answer tokens; the base model scores 0%, central training 99.6%.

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

