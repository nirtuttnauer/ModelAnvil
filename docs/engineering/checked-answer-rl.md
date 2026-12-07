# Reinforcement learning with checked answers (experimental)

Status: experimental, off by default. Turn it on with `MODELANVIL_EXPERIMENTAL_CHECKED_RL=1`.

## What it does

`grpo` runs on a CPU alignment worker pool (`hf_rlhf`, runtime `modelanvil.smollm2-cpu-rlhf.v1`) now train the real pinned SmolLM2-135M with LoRA adapters. The bounded categorical GRPO in `alignment/grpo.py` still serves runs without a worker pool.

Each update runs the same durable stages as RLOO:

1. **rollout**: sample 2–4 answers (1–8 new tokens) for one training question.
2. **score**: decode each answer, cap it at 32 characters, and send the group to the pinned data-only verifier (`scripts/alignment_verifier.py`, `exact_match` or `numeric_tolerance`). It compares each answer with the reviewed correct answer, which is the `chosen` text of the preference row. The reward is 1 for a pass and 0 for a fail. No learned reward model is used. The shaped reward subtracts `beta` times the sampled log-ratio against the frozen base, as in RLOO.
3. **policy_update**: group-relative advantages, (r − mean) / max(std, 1e-4) over the group (DeepSeekMath, arXiv:2402.03300, §4.1), and one on-policy gradient step. The categorical KL stop limit (`max_kl_divergence`) still applies.

After the last update, the same independent CPU scorer as RLOO checks the candidate on held-out and regression preferences. It confirms that preference accuracy and loss did not regress.

## Inputs

- A reviewed training, held-out and regression preference artifact. Every `chosen` answer must be 1–32 characters, and for `numeric_tolerance` it must be a finite number.
- `verifier_spec` `{"type": "exact_match"}` or `{"type": "numeric_tolerance", "tolerance": t}`.
- No `reward_model_version`.
- Budgets: `training_steps`, `generated_tokens` and `alignment_scores` (verifier checks count as scores).

## Metrics

Score stages record `pass_rate`, `distinct_answer_fraction` and the verifier's CPU and wall time. Rollout logs keep the decoded `answer`. The Alignment page shows an "Answers checked correct" card with the pass rate per update and the latest sampled answers.

## Limits and what is untested

- The answers are short: at most 8 new tokens, scored on 32 characters. This fits short exact or numeric answers, not reasoning traces.
- A group where every answer scores the same has zero advantage and teaches nothing. Pass rates near 0% or 100% stall learning.
- The torch math (advantages, verifier-reward scoring, update direction) is unit-tested on a tiny model. A full run on the pinned SmolLM2 has not been executed in CI, which has no model download, and its speed and quality are not benchmarked.
