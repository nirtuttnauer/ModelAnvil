# The nightly build

Every night GitHub builds a small model for real, from a description to a deployed model that answers a question, and records how it went. A change that breaks that journey is found the next morning.

- **Results**: the open issue "Nightly builds: the last 30 nights" ([label `nightly-build`](https://github.com/nirtuttnauer/ModelAnvil/issues?q=label%3Anightly-build)) lists each night with its log, time, memory and answer.
- **Failures**: the first failure opens the issue "The nightly build is failing" with the step and the log link. Every further failure is a comment on it. The first night that passes closes it.

## What it does

`scripts/nightly_build.py` uses only the public API, like an app would:

1. Starts ModelAnvil with a fresh database in a temporary folder.
2. Imports a small open teacher model, Qwen2.5 1.5B Instruct (Apache 2.0, 4-bit GGUF).
3. Describes a model that sorts support messages, and starts a build with 24 examples and a fixed seed.
4. Waits while the build writes and reviews examples, holds out a blind test, trains SmolLM2-135M and scores it.
5. Deploys the trained model and asks it a question.

It checks that the journey works, not how good the model is. A build deploys only a model that clearly beats its base model. When the verdict is something else, the script deploys the trained model itself through the API, and the result says so (`deployed_by`).

It costs nothing: the repository is public, so the hosted machine is free, and no paid model or secret is used.

## Run it yourself

```
pip install -r requirements.txt -r requirements.inference.txt
python scripts/nightly_build.py
```

It needs 8 GB of memory and about 8 GB of disk, and removes everything it made when it ends. `--models <folder>` keeps the downloaded base model, `--result <file>` writes every step as JSON.

It trains on the processor: `manage.py run_local --device cpu` starts ModelAnvil's guided training without a GPU. That is slower than a GPU and meant for the 135M model.
