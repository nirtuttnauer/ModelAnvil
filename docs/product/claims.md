---
wording_status: approved
---
# What we say about ModelAnvil

This is the one list of public sentences about ModelAnvil, and what proves each of them. It covers the README, the release notes, the GitHub page and the text in the app. If a sentence is not here, add it with its proof before you publish it. People and coding agents follow the same rule.

Last checked: 27 December 2026.

## The promise

> **Your examples, your test, your model.**

Status: approved by the owner on 27 December 2026, with the sentence below, the list on this page and the GitHub description.

The sentence that follows it:

> ModelAnvil trains a small language model for one job on your own computer, then gives it an honest test of whether it got better.

On GitHub, the description is "Train a small language model for one job on your own computer, then test honestly whether it got better." The topics are small-language-models, fine-tuning, llm, local-llm, lora, llm-evaluation, apple-silicon, self-hosted, mcp and desktop-app.

## Sentences we use

"Where" says which public pages carry the sentence word for word.

| Sentence | Where | Proof | Checked |
| --- | --- | --- | --- |
| Your examples, your test, your model. | README | Examples you upload: [recorded run](../engineering/verification/defaults-fresh-account-2026-10-15/report.md). Test: [comparison with the base model](../../modelanvil/api/test_guided_evaluation.py). Model: [download it](../engineering/verification/useful-local-training-2026-10-14/download-evidence.json) | 2026-12-27 |
| ModelAnvil trains a small language model for one job on your own computer, then gives it an honest test of whether it got better. | README | [Recorded run](../engineering/verification/useful-local-training-2026-10-14/report.md), [comparison tests](../../modelanvil/api/test_guided_evaluation.py) | 2026-12-27 |
| Bring your own examples as a CSV, JSON or JSONL file. | README | [Guided training tests](../../modelanvil/api/test_guided_training.py), [accepted formats](../engineering/guided-fine-tuning.md#user-flow) | 2026-12-27 |
| Some examples are kept out of training and used as the test. | README | [Guided training tests](../../modelanvil/api/test_guided_training.py), [user flow](../engineering/guided-fine-tuning.md#user-flow) | 2026-12-27 |
| Describe the job in a sentence, and a teacher model writes the examples, some of which become a blind test. | README | [Build steps](../../modelanvil/builds/pipeline.py), [build tests](../../modelanvil/builds/tests.py) | 2026-12-27 |
| A build puts a model to work without asking only when you chose that before the start, and only when it clearly beats its base model on that test. | README | `step_deploy` in the [build steps](../../modelanvil/builds/pipeline.py), `test_no_deploy_without_a_clear_win` and `test_a_person_is_asked_before_a_model_goes_live_unless_they_chose_otherwise` in the [build tests](../../modelanvil/builds/tests.py) | 2026-12-27 |
| Training works on Macs with Apple silicon. | README | [Recorded run on one Mac](../engineering/verification/defaults-fresh-account-2026-10-15/report.md), [capability table](../engineering/capability-table.md) | 2026-12-27 |
| NVIDIA training is being tested and is not ready yet. | README | "Post-training on CUDA" in the [capability table](../engineering/capability-table.md) | 2026-12-27 |
| The installers are not signed by Apple or Microsoft yet, so your computer asks you to confirm the first time. | README | [Code signing](../../desktop/README.md#code-signing) | 2026-12-27 |
| ModelAnvil is free and open source under the Apache License 2.0. | README | [LICENSE](../../LICENSE) | 2026-12-27 |
| Claude and other AI agents can run the same steps through the MCP server or the `anvil` command. | README | [Agent tools](../../modelanvil/agent_access/tools.py), [end-to-end tests](../../modelanvil/agent_access/test_cli_end_to_end.py) | 2026-12-27 |
| Every finished training run has a signed card that says what it was trained on and how it scored. | README | [Model passport](../engineering/model-passport.md), [passport tests](../../modelanvil/api/test_passports.py) | 2026-12-27 |

**Hardware.** The [capability table](../engineering/capability-table.md) decides what we may say about a computer or a graphics card. Do not write a stronger sentence here or anywhere else.

**Privacy.** The [private data policy](../engineering/private-data-policy.md) decides what we may say about where data goes. Training, testing and chat with a local model run on the computer ModelAnvil is installed on. Downloading a model, choosing a connected teacher or chatting with a connected model uses the network.

## Results we may mention

Always give the number of cases, and say "early run" for anything under 30 blind cases.

| Result | How to say it | Proof |
| --- | --- | --- |
| Guided training, October 2026 | "In an early run, 60 examples trained in about three minutes on one Mac. The model then answered six reworded questions as expected. Six questions are too few to prove much." | [Report](../engineering/verification/defaults-fresh-account-2026-10-15/report.md) |
| First two full builds, December 2026 | "In the first early run the trained model lost, 1 of 4 blind cases against 2 of 4 for its base model. In the second it got 9 of 9 against 4 of 9." Say both, and say that the teacher wrote the test. | [Pull request 331](https://github.com/nirtuttnauer/ModelAnvil/pull/331) |
| Third full build, December 2026 | "In an early run, the trained model got 8 of 9 blind cases right and its base model 5 of 9. Nine cases are too few to tell." Say that a teacher model wrote the test. | [Every case](../images/scorecard.json), [scorecard](../images/scorecard-light.png) |

Why 9 of 9 is not proof: only five cases differ between the two models, and an exact paired test gives p = 0.0625. "Better" needs at least 30 blind cases and p below 0.05. The app follows the same rule, and says one of four things: "Better than the base model", "Worse than the base model", "No clear difference" or "Too few cases to tell". Use those words for a result.

The third build is still marked as in use on its scorecard, because it was made before that rule. A build made now with nine cases is not put to work by itself.

## Sentences we do not use

| Do not say | Why | Say instead |
| --- | --- | --- |
| "Better by morning" | No build has passed the test above | "An honest test of whether it got better" |
| "Proven better", "beats the base model" for a result with fewer than 30 blind cases | Too few cases to tell from luck | "Early run", with the counts |
| "Nothing leaves this machine" | A connected teacher or a model download uses the network | Say what runs here, and where the other choices are shown |
| "Works on any GPU" | Only Macs with Apple silicon have recorded runs | "Training works on Macs with Apple silicon" |
| "Works in any language" | Results are recorded only for English examples | "Tested with English examples" |
| "Pulls fields out of your documents" | Not yet tested on real documents | Leave it out |
| "Runs on your phone", "runs in the browser" | Builds are served from the computer that made them | "Runs on your computer" |
| "Production ready" | Not qualified for it | "Early software" |
| Any feature behind an experimental flag, as if it were on | It is off by default and may be removed | "Experiment, off by default" |

Do not name other products to compare ourselves with them.

## Changing public wording

1. Change the sentence here first, with its proof and today's date.
2. Change it everywhere "Where" names.
3. Run `.venv/bin/python manage.py test modelanvil.core.test_claims`. It checks that every proof exists, that the README carries the sentences word for word, and that no public page uses a phrase from the last table.

## Where each claim came from

Reviewed on 27 December 2026, before the README was rewritten.

| File | Claim | Status | Evidence |
| --- | --- | --- | --- |
| `README.md` | Self-hosted workspace for datasets, labeling, training and evaluation | Proven, but not the job people come for | [Capability table](../engineering/capability-table.md) |
| `README.md` | Trains on an Apple GPU | Proven on one Mac | [Report](../engineering/verification/useful-local-training-2026-10-14/report.md) |
| `README.md` | NVIDIA, AMD and Intel training profiles | Unproven, and said so | None |
| `README.md` | The desktop installer needs nothing else | Wrong for training: the app downloads a training runtime first | [Desktop guide](../../desktop/README.md) |
| `desktop/README.md` | Control-click, then Open, for the first start on a Mac | Wrong since macOS Sequoia | [Apple's steps](https://support.apple.com/en-us/102445) |
| `docs/claude.md` | An agent can run the whole loop | Proven by tests | [End-to-end tests](../../modelanvil/agent_access/test_cli_end_to_end.py) |
| `docs/claude.md` | The gate passes only on a decisive win with at least 30 cases | Proven by tests | [Gate tests](../../modelanvil/agent_access/test_regression_gate.py) |
| `cli/README.md` | Every command is one of the server's tools | Proven by tests | [End-to-end tests](../../modelanvil/agent_access/test_cli_end_to_end.py) |
| `setup.ts`, `start.lead` | "Nothing leaves this machine" | Wrong when a connected teacher is used | [Private data policy](../engineering/private-data-policy.md) |
| `setup.ts`, `start.title` | A first reply in a few minutes | Unproven on other computers | None |
| `describe.ts`, examples | Hebrew on a phone, and answers in the browser | Was wrong, now replaced: the three examples can be built as written | [Pull request 337](https://github.com/nirtuttnauer/ModelAnvil/pull/337) |
| `describe.ts`, `describe.today` | A build runs every step on its own | Proven in recorded runs | [Pull request 331](https://github.com/nirtuttnauer/ModelAnvil/pull/331) |
