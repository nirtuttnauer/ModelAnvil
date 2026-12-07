# Early stopping and best checkpoint

A GPU fine-tuning run can stop by itself once held-out validation loss stops improving.

```json
{"hyperparameters": {"early_stopping": {"evaluations": 8, "patience": 2, "min_delta": 0}}}
```

- `evaluations` (3–12, default 8): the run checkpoints and measures validation loss
  about this many times, evenly spaced, always including the last step.
- `patience` (1–5, default 2, smaller than `evaluations`): stop after this many
  evaluations in a row that do not beat the best loss by more than `min_delta` (0–1).
- It needs held-out validation examples, which the instruction-model and continued-pretraining
  profiles measure. Other profiles refuse it in preflight.
- The candidate model is the checkpoint with the lowest validation loss, which is the
  runtime's existing rule. The run records `hardware_config.early_stop`
  (`stopped_at_step`, `planned_steps`, `best_step`, `best_validation_loss`, `steps_saved`).
- The budget settles on committed steps, so the steps it skips are not charged.
- It's the only hyperparameter the pinned GPU profile accepts besides its fixed optimizer;
  the settings are part of the run's pins, so recovery resumes with the same rule.

On the Fine-tune page it's a checkbox under the training plan. A stopped run says
where it stopped and which step it kept.
