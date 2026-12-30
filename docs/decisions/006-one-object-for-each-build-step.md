# 006 One object for each build step

- **Date:** 30 December 2026
- **Status:** Accepted, carried out in stages
- **Owner:** Engineering

## Problem

`modelanvil/builds/pipeline.py` has about 1,400 lines and holds eight kinds of steps together with everything they share: credentials, asking models, retries, pauses, working time, keeping the computer awake, choosing a teacher and judging the result. Almost every change to builds goes through it, 42 commits between 27 and 29 December 2026 alone, so work that has nothing in common collides there.

What is special about a step is also spread out. The loop that drives builds asks "is this the training step?" in five places: to count its time, to know that it waits in line, to forget a failed run before another try, and to stop the training after a cancel.

## Options

1. **Leave it.** Costs nothing now, and every new kind of step adds more special cases to the loop.
2. **Move functions to other files and change nothing else.** Smaller files, but the loop still has to know each step.
3. **One object for each step, behind one small interface.** The loop drives any step the same way.
4. **A general workflow engine.** It would replace claims, pauses and restarts that already work and are tested against killed processes, full disks and lost networks. No measured problem asks for it.

## Decision

Option 3. A step is a small class in `modelanvil/builds/steps/`, one file each:

| Part | What it says |
| --- | --- |
| `id`, `title` | What is saved with the build, and what a person reads. |
| `heavy` | Whether it asks models many questions. Only a runner does such a step, never a web request. |
| `run(build, ctx)` | One unit of work. It moves the build on, or raises `StepError` (the build stops and says why) or `Paused` (the build waits and carries on by itself). |
| `works_elsewhere(build)` | Whether work goes on between two passes, as training does. |
| `try_again(build)` | What to forget before a failed build carries on. |
| `cancel(build)` | What to stop that would outlive the build. |

A step keeps no state of its own. Everything stays in `ModelBuild`, so a build survives a restart, and another process can carry it on.

The code that steps share goes to files named after what they do, and imports point one way only: `pipeline.py` (driving builds) → `steps/` → the shared files. A step never imports `pipeline.py` or another step.

### Stages

1. Approve, train, evaluate, package and deploy move to `steps/`, with the shared files `progress`, `asking`, `keys`, `source_rows`, `needs` and `verdicts`. `pipeline.py` shrinks from about 1,390 lines to 630.
2. The steps that write (`test`, `write` and the older `hold_out`) already have the same interface, but stay in `pipeline.py` until the work on longer training messages, which changes them, is merged. Until then `steps/evaluate.py` takes `brief_for` from `pipeline.py`. That is the one exception to the import rule, and `test_steps.py` names it.

## What does not change

The order and names of steps, what is saved in the database, every text, the API, and calls made with the build's own key, so roles, limits, budgets and audit keep applying. There is no migration. Builds in progress carry on after an update, also those in the older order with a `hold_out` step.

## How it is checked

`modelanvil/builds/test_recorded_builds.py` runs 14 whole builds and compares everything they saved, asked, uploaded, trained and deployed with a recording made before any code moved. It replaces only what surrounds a build, so it does not know in which file the code is. `test_faults.py` breaks a real build at every step.

## When to look again

When steps should run side by side, or when a person can put together their own steps. Neither is planned.
