# Deployments: one stable name for apps

A deployment gives a model a name, such as `support-triage`, that apps send as
`"model"` on the OpenAI-compatible route `POST /api/v1/inference/chat/completions`.
Deploying a newer model under the same name changes what answers without any
change in the app. Rolling back moves the name to the previous model.

- **Deploy** (one step, from a finished run or the API): `POST /api/v1/deployments/`
  `{name, model_version, system_prompt?, temperature?, max_tokens?}`. It creates the
  name, or points an existing name at this model. Needs the engineer role, and the
  model must be able to answer chat in this project.
- **Roll back**: `POST /api/v1/deployments/<name>/rollback/` returns to the model deployed
  before the current one. **Remove**: `DELETE /api/v1/deployments/<name>/`.
- **Call**: `"model": "<name>"`. The response carries
  `X-ModelAnvil-Deployment: <name>; model=<model version id>`, so logs show which model answered.
- **Defaults**: the deployment's system prompt is added only when the request has no
  system or developer message. Temperature and max_tokens apply only when the
  request leaves them out. Models that answer one plain prompt cannot have a system prompt.
- `GET /api/v1/inference/models` lists deployment names first, with a `deployment`
  object. The Playground keeps listing model versions only.
- Names are 1–48 lowercase letters, digits and dashes and are unique per project.
  The last 20 changes are kept in `history`.

## On the page of a built model

The page of a model that a build made (`#model/<id>`) has the same three things without a separate form:

- **Try it** sends one message the way the blind test did: the bare message, temperature 0 and room for the longest
  expected answer. A live version is asked by the name apps call, any other version by its ID. A model that sorts shows
  its label, and the page says which version answered (from `X-ModelAnvil-Deployment`).
- **Use it in an app** shows the address, the model name and a Python or curl request with those same settings. Creating
  a key is a separate step because its secret is shown once. The browser never stores it.
- **Change the live version** lists the last changes and goes back to the version before after one confirmation. When no
  earlier version was live under the name, the button is off and says so.

A build that puts its version live also saves those settings as the deployment's defaults, so an app that leaves them out
gets the tested behaviour. `GET /api/v1/built-models/<id>/` returns them as `versions[].request`.

## Inbox: bad answers become fixes or tests

Every bad answer a deployed model gives can go to the project's failure inbox
(`/api/v1/failures/`, the **Inbox** page). From there one click turns it into either
a training example or a regression test.

- **Report from your app** when a user marks a reply as bad:
  `POST /api/v1/failures/` `{deployment, messages, reply, completion_id?, reason?, note?}`.
  `messages` is the conversation the model answered, ending with the user message.
  `completion_id` is the `id` of the chat completion (`chatcmpl-…`). With it, ModelAnvil
  checks the text against the digests it logged for that call and marks the report
  **verified**. Reasons: `wrong`, `unhelpful`, `unsafe`, `off_topic`, `format`,
  `too_long`, `truncated`, `empty`, `repeating`, `other`. Reporting the same completion
  twice keeps one row. Needs the engineer role, like calling the model.
- **Report from Chat**: the thumbs-down on a reply does the same, with `source: "chat"`.
- **Catch obvious failures**: `POST /api/v1/deployments/<name>/catch-failures/ {enabled}`.
  Off by default. When on, replies that come back empty, cut off at the length limit or
  stuck repeating themselves are added automatically. Nothing is stored for other calls.
- **Fix it** (`POST /api/v1/failures/<id>/train/ {reply}`): the corrected reply is saved as
  a chat training example. It must differ from the bad one. For a model that a build made to
  sort messages, each report carries `answers` (`{labels, given}`), and `reply` must be one of
  those labels. `given` is null when the reply was none of them.
- **Test it** (`POST /api/v1/failures/<id>/test/ {test_set_id | new_set_name, kind}`): the
  user turns (the last three) become a case in a regression test set. `kind` is `help` or
  `decline`. A new set takes the deployment's system prompt as its job.
- **Never both.** A question that is already a test case cannot be trained on, and a
  question that is already a training example cannot become a test, so tests stay fair.
  The blind test of the build that made the model counts too, in all its versions: a message
  that repeats a case, in the same or nearly the same words, is refused with the case's number.
- **Dismiss** (`POST /api/v1/failures/<id>/dismiss/`). `GET /api/v1/failures/summary/` gives
  counts by status, reason and deployment.
- Reported failures expire after the project's measurement retention period (Privacy
  settings). At most 2,000 open failures are kept; the oldest go first.

## Self-improvement (experimental)

Off unless `MODELANVIL_EXPERIMENTAL_SELF_TRAINING=1`. A deployment can retrain itself on
the fixes from its failure inbox and go live only when the new model clearly wins.

- **Turn it on**: `POST /api/v1/deployments/<name>/self-improvement/ {enabled, cadence,
  hour_utc, min_fixes}` (engineer). `cadence` is `nightly` or `weekly`. Turning it on makes
  a project API key named "Self-improvement · <name>" with the engineer role; its secret is
  sealed at rest and turning it off revokes it. `GET` on the same route shows the policy,
  the next run, the waiting fixes and the last 10 cycles.
- **Schedule**: run `manage.py improve_deployments` from cron (every 15 minutes is fine).
  A cycle starts at the chosen hour once `min_fixes` new fixed failures are waiting.
  `POST .../self-improvement/run/` starts one now, regardless of the count.
- **A cycle**: new fixes become a dataset (mixed with the data the live model was trained
  on), the live model's recipe is retrained, the candidate is checked with the regression
  gate against the live model, and it is deployed only on a pass. Otherwise the current
  model stays and the cycle records why.
- **Limits**: only models trained in ModelAnvil have a recipe to repeat. The automatic
  gate needs the guided protected suite, which exists for classification runs today;
  other cycles stop at "held" with the candidate ready to try and deploy by hand.

## Canary rollouts (experimental)

Off unless `MODELANVIL_EXPERIMENTAL_CANARY=1`. Instead of switching a deployment to a new version at once, a
canary sends a share of its traffic to the new version and decides from what each side actually served.

- **Start**: `POST /api/v1/deployments/<name>/canary/ {model_version, percent, min_requests, minutes}` (engineer).
  Defaults: 5% of traffic, 20 answers, 30 minutes. `percent` is 1–50. One canary per deployment at a time.
  The Deploy card on a run offers "Try on 5% of traffic first" when the name already serves another version.
- **Routing**: each chat completion on the deployment name goes to the new version with that probability. When the
  request has an OpenAI `user` field, the same user always lands on the same side. The response header says which
  version answered: `X-ModelAnvil-Deployment: <name>; model=<id>; canary=1` for the new one.
- **What counts as bad**: a failed request, or a reply that is empty, cut off at the length limit or repeating
  itself; plus a verified failure report (thumbs-down or app report with `completion_id`), once per request.
  Answers are counted on the plain chat route; tool-calling requests are routed but not counted.
- **Decision** (after every answer and from `manage.py watch_canaries`, every few minutes):
  - roll back at once when 5+ answers from the new version are half or more bad and 25 points worse than the live
    version, or when it has `min_requests` answers, is 5 points worse and the two-proportion z score is 1.96 or more;
  - promote when it has `min_requests` answers and `minutes` have passed without that;
  - stop after 7 days without enough answers. The live version stays.
- **By hand**: `POST .../canary/promote/` and `.../canary/rollback/`. Deploying another version or rolling the
  deployment back ends a running canary (`cancelled`), so it never compares the wrong versions.
- **With self-improvement**: when both flags are on, a cycle that passes the gate starts a canary instead of
  deploying, and only a promoted canary counts as "went live". A rolled-back canary holds the cycle with the reason.
- A promoted canary is a normal deploy in the history (`action: canary`), so rollback stays one click away.

## Model memory

Every time a deployment starts serving another version
(deploy, canary promotion, self-improvement promotion, rollback), one entry is written:

- **learned**: for a self-improvement cycle, the number of inbox fixes it trained on by reason, with up to 12 of them
  (question, bad answer, corrected answer, each cut to 200 characters); for any other ModelAnvil training run, the
  dataset, steps, base model and the training report's verdict. Imported models record that nothing is known.
- **scores**: the regression gate the cycle passed (accuracy against the base model, improved and regressed slices).
- **canary**: how the version did on live traffic before promotion, next to the version it replaced.

`GET /api/v1/deployments/<name>/memory/` returns the entries newest first with a headline: the live version number
(distinct versions served; a rollback reuses the number), inbox fixes learned in total, and accuracy from the first
base model to the latest version. A deployment that was live before ModelAnvil kept this record starts with the version it served then
(`how: start`), with what its training run says about it. Entries are written at the moment of the change, so they stay true after failure
reports expire. Question and answer text older than the project's measurement retention period is hidden at once and
removed by the [clean-up service](private-data-policy.md#collection-retention-and-deletion); counts stay. At most 100 entries per deployment are kept, and they go with the deployment.
