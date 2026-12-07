# Learning from a bigger model (distillation, experimental)

A fine-tuning run of the pinned SmolLM2 135M model can learn from the pinned
SmolLM2 1.7B Instruct model at the same time as it learns from your examples.
Both models share one tokenizer, so the teacher's full next-token distribution
lines up with the student's token by token.

It is off by default. Set `MODELANVIL_EXPERIMENTAL_DISTILLATION=1` on the server to turn it
on; until then the API refuses `hyperparameters.distillation`, model versions report
no distillation role, and the Fine-tune page hides the panel.

## Request

Send it with the run (and its preflight) as the only hyperparameter the GPU
profile accepts:

```json
{"hyperparameters": {"distillation": {"teacher_model_version": 12, "temperature": 2, "alpha": 0.5}}}
```

- `temperature` 1 to 8 (default 2) softens both distributions so the student
  also sees the teacher's second choices.
- `alpha` above 0 and at most 1 (default 0.5) is the teacher's share of the loss.

## Loss

On the same answer tokens the normal loss trains on (labels other than -100,
shifted by one position):

    loss = alpha * T^2 * KL(softmax(teacher / T) || softmax(student / T)) + (1 - alpha) * cross_entropy

`modelanvil/runners/training/distillation.py` has the torch version used on the
worker and a plain Python reference (`kd_loss_reference`) that the tests check.

## Rules

- Student: the pinned 135M base or 135M Instruct, full or LoRA fine-tuning.
- Teacher: the exact pinned 1.7B Instruct snapshot, verified byte for byte like a
  base model. It is loaded frozen in FP16 on the worker.
- Worker: a GPU worker with at least 16 GiB of memory. The CPU profile refuses it.
- The teacher, temperature, weight and method are recorded in the run's pins,
  so a resumed or recovered run must use the same teacher.

## Metrics

Checkpoint `loss` stays the plain next-token loss, so runs with and without a
teacher compare directly on the loss chart. Distilled runs also record
`distillation_loss` (the blended loss) and `distillation_kl`.

Each step also runs the 1.7B teacher forward pass, so steps take roughly five
times longer than plain fine-tuning (estimate from parameter counts, not yet
benchmarked).
