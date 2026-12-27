# Checking a trained model no longer copies it (2026-12-27)

A computer with two trained 1.7B models ran low on disk. Every request for the model list checked both models, and each check wrote a full temporary copy (about 3.4 GB) and deleted it. Previewing a training run did the same for up to 20 earlier runs.

Measured in a Linux container with one 419 MB weights file, the same script on both versions:

| | Before (f82a6d7) | After |
|---|---|---|
| List a model: time | 0.475 s | 0.002 s |
| List a model: temporary files | 416 MB | 0 MB |
| Check every byte: time | 0.479 s | 0.336 s |
| Check every byte: temporary files | 417 MB | 0 MB |

A list now checks access, commit state, recorded checksums, presence and size. Loading, exporting and evaluating still read and check every byte.

Copies made to load a model are written one at a time per account, and only when they fit and leave as much again free, up to 2 GB. A copy whose process was stopped is removed before the next copy. `modelanvil/runners/test_model_copies.py` covers this, including a process that is killed while it holds a copy.

Before, when a trained model failed its check:

![Playground says no completed trained models are available](before.png)

After:

![Playground names the model and says why it cannot be used](after.png)

Not covered: this has not been run yet on the Mac where the problem was seen, and leftover copies are not cleaned up on Windows.
