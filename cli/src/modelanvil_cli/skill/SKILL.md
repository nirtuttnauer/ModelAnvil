---
name: modelanvil
description: Train, evaluate, chat with and deploy small language models in ModelAnvil. Use when the person asks to fine-tune a model on their examples, check how a training run went, compare a fine-tune with its base model, try a model, or serve or publish one.
---

# Driving ModelAnvil

ModelAnvil trains small language models (SLMs) on a person's examples. You can drive it two ways, with the same actions:

- **MCP tools** named `modelanvil` (for example `start_fine_tune`), if the server is connected (`claude mcp list`).
- **The `anvil` command**: every tool is a command with dashes (`anvil start-fine-tune`). Add `--json` for machine-readable output. Run `anvil status` first: exit code 3 means run `anvil login`, 4 means the server is not running.

## The loop

1. **Find the project.** `list_projects` (`anvil list-projects`). Pass `project_id` when there is more than one, or set a default with `anvil use <id>`.
2. **Data.** Upload examples with `upload_dataset` (`anvil upload-dataset --name support --content @examples.jsonl`). Training rows are JSONL like `{"messages":[{"role":"user","content":"…"},{"role":"assistant","content":"…"}]}` or `{"prompt":"…","response":"…"}`, or CSV with prompt and response columns, up to 4 MiB. Note the revision's numeric `id`. Check rows with `get_dataset_revision`. Blend sources with `mix_datasets` (preview first, then `confirm`).
3. **Train.** `get_fine_tune_options` says whether compute is ready. `start_fine_tune --dataset-revision <id>` runs the guided fine-tune of the recommended model; add `--wait` on the CLI (or call `get_training_run` with `wait_seconds`) to follow it. For hand-picked settings, call `get_training_advice` and then `start_training_run`.
4. **Read the verdict.** `get_training_report --run-id <run>` returns `verdict`, what it means, and `suggested_next`. If it says `still_improving`, `overfitting`, `barely_learned` or `diverged`, tell the person and offer to train again with the suggested change.
5. **Evaluate.** `evaluate_training_run --run-id <run> --wait`, then `get_evaluation`. Use `compare_run_to_base` for side-by-side answers from the base and the fine-tune, and `compare_models` to ask several models the same question.
6. **Try it.** `list_chat_models`, then `chat_with_model` (`anvil chat <model> "question"`).
7. **Ship it.** `deploy_model --name support-bot --model-version <output model>` serves it under a stable name on `/api/v1/inference/chat/completions`; `rollback_deployment` undoes it. For a gated release use `export_training_run`, `create_release_candidate`, `deploy_release`. `publish_to_hub` uploads it to the person's model hub account; check first with `check_hub_publish`.

## Ground rules

- Tell the person before any action that changes their workspace: uploads, training, deploys, publishing, cancelling.
- Confirm the repository name before `publish_to_hub`, and the license before `download_model`.
- Report failures as they come back; do not retry a refused action with different ids to get around a permission.
- Training is real work on their computer. Do not start several runs at once unless they ask.
