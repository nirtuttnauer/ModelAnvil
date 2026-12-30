# Inside a model while it trains

Guided fine-tuning runs (`hf_runtime`, and its processor-only form) measure what happens inside the model. The Fine-tune page and the page of a run show it live. Other runtimes do not measure it yet, and their pages show nothing.

![The landscape with the gradient, the way down it and the layers, measured on a very small model trained on a processor](../images/inside-training.png)

## What is measured

| Row (`TrainingInsight.kind`) | What it holds |
| --- | --- |
| `start` | The layers with trained weights, how many weights each has, how many examples are watched, and why there is no landscape if there is none |
| `layers` | For each layer: the size of the gradient before clipping, the size of the weights, and how far the optimizer moved them against that size |
| `trend` | The error on up to 12 trained and 24 held-out examples, always the same ones, and the verdict so far |
| `look` | The error on a grid of 5 to 13 places a side around the model, the line straight down the gradient, and a check of the gradient |

A look is a flat sheet through the point where the model is. One side is the gradient of 6 examples the model trains on. The other is the way the model moved since the look before, without the part that lies along the gradient. The heights are the error on 6 held-out examples. Without held-out examples the heights come from the trained ones, and the page says so.

The gradient is checked every time: a small step to both sides must change the error by what the gradient promised. Both numbers are on the page.

## What the page may say

The sentence at the top compares the held-out error now with the error at the start, on the same examples. It says that the model learned only if the difference is larger than its 95% margin. It says that the model memorizes only if the held-out error rose from its lowest point by more than the margin while the error on trained examples went down. This is about the error during training. Whether a model is better than another is decided only by the blind test and the comparison rule.

A landscape shows two directions out of millions, so a valley can be open to another side. The dots are measured. The ground between them is filled in.

## Rules for the code

- **The result never changes.** Weights are copied before a look, put back after it, and compared bit for bit. If they differ the training stops with an error. No random numbers are used. `test_inside.py` trains the same model with and without looking and compares every weight.
- **A failure ends the looking, never the training.** After a failed look there is no landscape. After three failures in a row nothing more is measured.
- **It keeps to its time.** `MODELANVIL_TRAINING_INSIDE_SHARE` (0.05) is the share of the run's time. A short run may use three times that, up to a minute in all. A third goes to the trend. The first look may borrow up to 30 seconds. 0 turns everything off.
- **It keeps to its memory.** A look needs room for five copies of the trained weights and leaves 1 GiB of a GPU free. If there is no room, there is no landscape.

`GET /api/v1/training-runs/{run_id}/inside/` returns the rows. Pass the `cursor` of the last answer as `since` to get only what changed. Rows are deleted with their run.
