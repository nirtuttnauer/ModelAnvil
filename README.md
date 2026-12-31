# ModelAnvil

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/public/brand/modelanvil-logo-reversed.svg">
  <source media="(prefers-color-scheme: light)" srcset="web/public/brand/modelanvil-logo.svg">
  <img src="web/public/brand/modelanvil-logo.svg" alt="ModelAnvil logo" width="420">
</picture>

## Your examples, your test, your model.

ModelAnvil trains a small language model for one job on your own computer, then gives it an honest test of whether it got better.

It is for a person or a small team with a narrow job, such as sorting support messages, who wants a model they own.

**[Download ModelAnvil](https://github.com/nirtuttnauer/ModelAnvil/releases/latest)** for Mac, Windows or Linux · [Which file do I need?](#which-file-do-i-need) · [Run it from source](docs/engineering/developer-guide.md)

## How it works

1. **Give it examples.** Bring your own examples as a CSV, JSON or JSONL file. Some examples are kept out of training and used as the test.
2. **Train.** ModelAnvil picks a small open model that fits your computer and trains it there.
3. **Read the test.** The trained model and its base model answer the same questions, side by side. You decide whether to keep it.

No examples yet? Describe the job in a sentence, and a teacher model writes the examples, some of which become a blind test. A build puts a model to work without asking only when you chose that before the start, and only when it clearly beats its base model on that test. This path arrives with version 0.3; until then, [run it from source](docs/engineering/developer-guide.md).

For an experimental language model trained from random weights, open **Training → From scratch**.
To try the full workflow on two CPU workers, install `requirements.gpu.txt` in a Python environment
and run `python scripts/demo_frontier_scratch.py output/tiny-demo`.
Supported plans include a [PyTorch training script](docs/engineering/frontier-program.md#train-a-language-model-from-scratch)
for your own machines. Small CPU runs work end to end. GPU clusters and trillion-parameter training remain unverified.

### A real result

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/scorecard-top-dark.png">
  <img src="docs/images/scorecard-top-light.png" alt="Scorecard: too few cases to tell. Trained model 8 of 9 right, base model 5 of 9." width="912">
</picture>

An early run, as the app shows it. The trained model got 8 of 9 blind cases right and its base model 5 of 9. Nine cases are too few to tell, and the app says so. A teacher model wrote this test. See the [whole scorecard](docs/images/scorecard-light.png) and [every case](docs/images/scorecard.json).

## Will it work on my computer?

| Computer | What works today |
| --- | --- |
| Mac with Apple silicon | Chat and training. With 32 GB of memory or more it trains a 1.7B model, with less a 135M model |
| Windows or Linux with an NVIDIA card | The app installs. Training is being tested and is not ready yet |
| Windows or Linux without one | The app installs, but it cannot train there |
| Mac with an Intel processor | No installer |

Training works on Macs with Apple silicon. NVIDIA training is being tested and is not ready yet. The [capability table](docs/engineering/capability-table.md) has the evidence for every area.

### Which file do I need?

All files are on the [latest release](https://github.com/nirtuttnauer/ModelAnvil/releases/latest).

| Computer | File that ends with |
| --- | --- |
| Mac with Apple silicon | `aarch64.dmg` |
| Windows | `x64-setup.exe` |
| Ubuntu or Debian | `amd64.deb` |
| Fedora or openSUSE | `x86_64.rpm` |

The installers are not signed by Apple or Microsoft yet, so your computer asks you to confirm the first time. See [opening it the first time](desktop/README.md#opening-it-the-first-time). To train, the app also downloads a training runtime: about 300 MB on a Mac, about 3 GB on Windows or Linux.

## Known limits

- This is early software. Expect rough edges, and keep a copy of your data.
- A described build can sort messages into labels, or check them against a rule. Other jobs, such as free-text replies or pulling out fields, have no reliable test yet.
- Only runs with English examples are recorded so far.
- The guided path takes up to 1,000 examples of up to 128 tokens each, about 90 English words.
- A teacher model writes both the training and the test examples of a described build, so its test says less about real messages than your own examples do.
- Training, testing and local chat run on your computer. Downloading a model or choosing a connected teacher uses the network. The [private data policy](docs/engineering/private-data-policy.md) says what goes where.
- Some features are [experiments, off by default](docs/engineering/experiments.md).

## More

- **Agents and terminal.** Claude and other AI agents can run the same steps through the MCP server or the `anvil` command. See [Use ModelAnvil from Claude](docs/claude.md).
- **Model cards.** Every finished training run has a signed card that says what it was trained on and how it scored. See [model passports](docs/engineering/model-passport.md).
- **Your own server.** See [self-hosting](docs/self-host-install.md) and the [HTTP API](docs/api.md).
- **Every feature.** See the [user stories](docs/product/user-stories.md), the [guided training guide](docs/engineering/guided-fine-tuning.md) and the [changelog](CHANGELOG.md).
- **What we may claim.** Every sentence here has its proof on the [claims page](docs/product/claims.md).

## Help and contributing

[Tell us what broke, what confused you, or how your build went](https://github.com/nirtuttnauer/ModelAnvil/issues/new/choose). To change the code, start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [developer guide](docs/engineering/developer-guide.md).

Found a security problem? [Report it privately](SECURITY.md).

ModelAnvil is free and open source under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Models, datasets and third-party packages keep their own licenses.

<a id="who-it-is-for-and-how-to-try-it"></a><a id="local-development"></a><a id="bounded-cpu-smollm2-checkout"></a><a id="architecture"></a><a id="checks"></a><a id="production-deployment"></a><a id="current-capabilities"></a><a id="measured-rag-reference"></a><a id="limits-and-work-in-progress"></a><a id="planning-documents"></a><a id="use-it-from-claude-or-a-terminal"></a><a id="desktop-app"></a><a id="guided-fine-tuning"></a><a id="troubleshooting"></a><a id="faster-local-gguf-inference"></a><a id="gguf-chat-on-the-gpu"></a><a id="development-only-container"></a><a id="explore-the-ui-with-fixtures"></a><a id="compose-reference"></a><a id="worker-and-transfer-reference"></a><a id="external-compute-and-custom-plugins"></a><a id="license-and-contributions"></a>

**Looking for an older section?** Local development, architecture, checks and deployment are in the [developer guide](docs/engineering/developer-guide.md). Current capabilities and technical limits are in the [capability table](docs/engineering/capability-table.md). Retrieval results are on [their own page](docs/engineering/retrieval-results.md). Guided fine-tuning has [a guide](docs/engineering/guided-fine-tuning.md), and so do [Claude and the terminal](docs/claude.md) and the [desktop app](desktop/README.md).
