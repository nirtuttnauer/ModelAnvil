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
