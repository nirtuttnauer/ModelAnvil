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

## Failure inbox: bad answers become fixes or tests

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
  a chat training example. It must differ from the bad one.
- **Test it** (`POST /api/v1/failures/<id>/test/ {test_set_id | new_set_name, kind}`): the
  user turns (the last three) become a case in a regression test set. `kind` is `help` or
  `decline`. A new set takes the deployment's system prompt as its job.
- **Never both.** A question that is already a test case cannot be trained on, and a
  question that is already a training example cannot become a test, so tests stay fair.
- **Dismiss** (`POST /api/v1/failures/<id>/dismiss/`). `GET /api/v1/failures/summary/` gives
  counts by status, reason and deployment.
- Unresolved rows expire after the project's measurement retention period (Privacy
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
