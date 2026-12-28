# 004 One home for fixed tests

- **Date:** 27 December 2026
- **Status:** Accepted for 0.4
- **Owner:** Product

## Problem

A person approves the blind test of a described build, and until now that test lived and ended with the build. A second model could not be scored on the same questions, an approved test left no fixed record, and a later build of the same model could train on a question from an earlier test.

ModelAnvil already stores tests in three places. A fourth would make "which test was this?" harder to answer.

| Where | What it holds | Limits |
| --- | --- | --- |
| Builds: `ModelBuild.test_cases` | The working copy that a teacher writes and people correct | Up to 200 cases, changes until approval, belongs to one build |
| Evaluate: `EvaluationSuite` and `EvaluationSuiteVersion` | Question lists with numbered versions, a scorer, and the runs that used them | 64 cases for each run on this computer |
| Inbox: `ConversationTestSet` | Failed chats that people corrected | 50 cases, one changing list, no versions |

## Options

1. **Make the build's own list the record.** It has no version number, is not shared between builds, and disappears with the build.
2. **Use the inbox test set.** It is made to grow every day, so it is the opposite of a fixed test, and it cannot hold 60 or 100 cases.
3. **Use evaluation suites.** They have versions, a scorer and a use history, are part of workspace archives, and their API only creates and reads versions.
4. **Add a table for blind tests.** It fits exactly, but it is a fourth kind of test.

## Decision

Option 3. Approving a blind test saves its cases as an `EvaluationSuiteVersion` with `schema_id` `blind_test_v1`, in one suite for each model.

- **The build's list stays the working copy.** It can change until approval. Approval saves the version, and the build points at it with `test_version`.
- **A version never changes.** It has a digest of every question and expected answer, the same digest that a model passport shows. The model refuses to save a change, and the evaluation API refuses to add a version to a blind test.
- **An edit makes the next version.** Approving a test that nobody changed gives the same version back. A new version starts its own count of models scored.
- **A build can ask for a version** with `test_version`. The job, the scoring and the labels must match, otherwise the server refuses and says why. This also works for a build from the person's own rows: no row is set aside, and rows that repeat a case are left out of training and counted.
- **Training never sees a fixed test.** A build leaves out examples that repeat a case from any version of its model's tests, and says how many. The model is recognised by its name in the project, or by the version it uses.
- **Inbox test sets stay as they are.** They collect questions. Cases from them can be added to a blind test, where a person approves them.

## The 64-case limit

`runners/guided_evaluation.py` and `runners/eval_executor.py` refuse a run with more than 64 cases, because each run keeps every answer in one job on this computer. The limit is on running, not on storing, so a version can hold 100 cases and builds use all of them: a build asks its questions one by one and saves after each. Evaluate lists these versions too, and still refuses to run one above 64 cases with its existing message. Raising that limit is separate work.

## Consequences

- A test that scores many models slowly stops being blind, because people keep the models that did well on it. From five models on, the scorecard asks for fresh cases.
- Renaming a model starts a new suite, unless its build uses an existing version.
- Builds that skip the review have no version, because nobody approved their test. Builds approved before this change have none either; approving a test again in a new build makes one.
- Archives carry the digest and the approval. An archive from before this change restores without them.

## Verification

`modelanvil/builds/test_fixed_tests.py` covers the digest, the refusal to change, two builds on one version, the next version after an edit, labels that do not match, a planted copy, and the count and advice after five models.

Look at this decision again when Evaluate can run more than 64 cases, or when tests are shared between projects.
