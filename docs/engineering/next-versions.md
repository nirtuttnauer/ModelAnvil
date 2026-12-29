# Next versions: from corrected answers to a better model

A model a build made can get a next version from the mistakes people corrected. The person
sees what the new version learns before it starts, how it compares with the live version
afterwards, and chooses whether apps get it. Nothing here runs or goes live by itself.

## Fixes

A corrected answer from the Inbox belongs to the model that gave it (`ModelFix`).
`GET /api/v1/built-models/<id>/fixes/` lists them with their state:

- `chosen`: the next version learns it. `waiting`: a person left it out
  (`PATCH .../fixes/<example id>/ {"chosen": false}`).
- `building`: a build is learning it now. `used`: a finished version learned it, with its number.

The state is worked out from the builds, not stored. A build that fails or is cancelled gives
its fixes back, and carrying it on adds none twice. Examples saved before fixes had a model
stay in `unassigned` until a person gives them to one: `POST .../fixes/ {"examples": [...]}`,
or `{"from": name}` for all that were saved under one name. What the model can't learn, because
the answer is not one of its labels or its blind test asks it, comes back in `refused`.

## The plan

`POST /api/v1/built-models/<id>/next-version/preview/` saves nothing and gives the same plan
until something changes. The next version starts from the live version, or from the newest
finished one when none is live, and keeps its job, labels, training rows and blind test. It is
trained from the original base model again, so results never depend on a chain of versions.

`builds/next_version.py` joins the rows (`combine`), and every row says where it came from:

- A fix that contradicts an earlier row is a conflict. `settled` answers it for each fix:
  `correction` replaces the earlier row, `earlier` keeps it, and `both` keeps both when the
  messages are only nearly the same. Nothing starts while one is open.
- A fix that the rows already hold is not added twice.
- Rows and fixes that repeat the blind test, conversations of several turns and texts that are
  too long to train on are left out, each with its reason.
- `more_rows` (12, 24 or 48) lets a teacher model write extra rows. Without it no teacher is used.

`POST .../next-version/` with the plan's `digest` starts that plan and no other. When a fix,
the live version or a row changed in between, it is refused and the person looks again. Two
clicks start one build. The rows are saved with the build, so later changes don't reach it.

## The comparison

The base model, the version that was live at the start and the new one answer the same blind
test on the same device. When that moves from the GPU to the CPU, all of them start over. The
outcome (`evaluation.outcome`, one rule for all of ModelAnvil) is the new version against the
live one; `against` and `against_version` say which, and `against_base` holds the result against
the base model. Each case has `compared_passed` and `trained_passed`, which gives the lists of
newly right and newly wrong answers.

The new version is also asked the fixes it learned. `result.learned` counts them. The model was
trained on them, so they never count in the outcome.

When another version went live since, `decision.compare_again` is true and
`POST /api/v1/model-builds/<id>/compare/` compares again. The earlier result stays until the new
one is there, also when the new comparison stops halfway.

## Choosing what goes live

`GET /api/v1/built-models/<id>/` has `waiting_version`: the newest finished version while nobody has chosen to use it or
to keep the live one. The model page shows it first.

In `GET /api/v1/model-builds/` every finished build has a `standing`: `live` (with the name apps call), `trying`
(with the `percent` of requests it answers in a trial), `waiting`, `kept_other`, `was_live` or `not_live`. Home reads it. `deployment` on a build only says that it went live once.

A next version never goes live by itself: `deploy: "if_better"` is refused for it, the deploy step
skips it, and an agent is told to ask a person.

- `POST /api/v1/model-builds/<id>/use/ {"outcome": ...}` first loads the version and lets it answer
  one test case. Only then the deployment changes. Its name, keys, system prompt and settings stay,
  so apps change nothing. If the version does not load, the live one keeps answering. `outcome`
  repeats the result, so the person has seen it, also when it is `worse`. The build and the
  deployment's history record who chose.
- `POST /api/v1/model-builds/<id>/keep/` records that the person stays with the live version. The
  new one can still be tried and used later.
- `POST /api/v1/deployments/<name>/rollback/` goes back, as for any deployment.
