# 005 One home for each model

- **Date:** 29 December 2026
- **Status:** Accepted for 0.5
- **Owner:** Product

## Problem

A person builds "support-sorter" and later builds it again. ModelAnvil keeps two builds, two training runs, two registered models and one deployment, joined only by text: a build stores its training run as an id in a text field, and finds its deployment by having the same name. Nothing answers "which versions of my model are there, how good is each, and which one do my apps use?".

Joining by name is also unsafe. A second build that happens to have the same name moved the first one's deployment to itself.

## Options

1. **Group by name when reading.** No new table, but a rename splits a model, and two different models with one name become one without anyone agreeing.
2. **Use the registered model (`runners.Model`) as the parent.** It already has versions, but every training run makes its own, its name goes into files and signed passports, and imported models and plain runs use it too.
3. **Add a parent record for built models.** One more table, and existing records stay as they are.

## Decision

Option 3: `BuiltModel` in `modelanvil/builds/models.py`. It belongs to one project and links records that already exist. No passport, model file or training record is rewritten.

| Link | Where it is kept | Rule |
| --- | --- | --- |
| Versions | `ModelBuild.model` and `ModelBuild.version` | Every build has exactly one model and one number, from the moment it starts. |
| Trained model | `ModelBuild.output_version` | Set when training ends. Empty while there is none, or when its record is gone. |
| Test in use | `BuiltModel.test_version` | The fixed test (decision 004) approved or chosen last. Each version keeps the test it was scored on. |
| Main deployment | `BuiltModel.deployment` | At most one, and one deployment belongs to at most one model. Which version is live is read from it, never stored twice. |
| Name for people | `BuiltModel.name` | Can change, and two models may share one. |
| Name for apps | `BuiltModel.app_name` | Chosen when the model starts and unique in the project. A model first deployed by hand under another name takes that one. A rename never changes it. |

### Which model a build belongs to

- **Starting a build makes a new model**, unless the request names the model it is a version of (`model`). A shared name is never enough. If the name is taken, the new model gets another name for apps, such as `support-sorter-2`, so it can't take over the first one's apps.
- **A version has the same job as its model.** A sorter can't become a version of a chat model. Labels may change between versions, because people add labels.
- **Numbers count up from 1 and are never used twice**, also after a version is deleted. A counter on the model gives them out, so two builds started together get different numbers.

### Builds from before this decision

Each gets its own model as version 1. When several share a name, the build whose trained model is live keeps the deployment and its name; the others get another name for apps. Models with the same name and job are shown as a possible match. A person can join them, and nothing joins them by itself.

Joining puts all versions under one model, numbered by the time they were started. It is refused while one of them is building. If both are live under different names, both names keep answering, and the model that was joined into keeps its main one.

### Imported models and plain runs

A model that was imported, adopted from another project or trained outside a build has no `BuiltModel`. It stays under Models with the page it has. When a build trains on an imported base model, the base stays a separate record.

### Rename

Renaming changes `BuiltModel.name` only. Apps, the deployment, model files, passports and older builds keep the names they have.

### The name people see

A trained model is shown as its model's name and version, "support-sorter, version 2", in every list, picker, report and message. Training still gives each model its own technical name, which files and passports may refer to, so the API keeps that in `name` or `model_name` and adds two fields beside it (`modelanvil/builds/names.py`):

- `built_version`: `{"name", "version", "made_at"}`, or null for a model that no build made. The web app words it in the person's language (`web/src/api/model-names.ts`).
- `display_name`: the same in English, for agents, files and scripts.

It is looked up when it is shown, for a whole page of models at once, so a rename reaches every screen and nothing has to be rewritten. `made_at` is filled in only when two models of a project share a name; then the date is shown too. A passport records the name people used when it was issued.

### A failed or cancelled build

It keeps its number, so the list shows what was tried, and carrying it on keeps the same number. A failed first build is a model with one failed version: no trained model, no live version and possibly no test. A later failure changes neither the live version nor the main deployment.

### Going live and rolling back

A version goes live through the model's main deployment, under the name for apps. The first time any version is deployed, that deployment becomes the main one. Rolling back moves the same deployment to the version before; it changes no version number and no score. If someone points the deployment at a model that isn't one of the versions, the page says so instead of naming a version. Removing the deployment leaves the model and its versions, and going live again uses the same name.

### History

The page tells what happened to the model. `builds/timeline.py` puts it together when the page is read, from the builds and from the deployment's memory, so nothing is stored twice. It holds counts and never a question, an answer or an example. A version's score stands beside an earlier one only when their tests have the same digest. A person or a reason that wasn't recorded is said to be missing.

### Delete

- Deleting one version leaves every other version with its number, score, trained model and test. What several versions share, such as a test or a dataset, stays until the last one that uses it is gone.
- A live version can't be deleted. Make another version live or take the model out of use first.
- After a deletion, rolling back can't choose the deleted version.
- When the last version is deleted, the model goes too, unless it still has a deployment.
- Deleting a project deletes its models with their builds.

The steps that delete files and records are separate work. `builds/homes.py` has what they need to ask.

## Consequences

- Building again under the same name no longer replaces the live model unless the person says it is the next version.
- The registry still has one registered model for each training run. Screens show the built model's name and version beside the technical name.
- A backup or archive from an older version gets its models when it is upgraded.

## Verification

`modelanvil/builds/test_homes.py` covers numbering, old builds, names, joining, project separation, roles and the number of queries. `modelanvil/builds/test_timeline.py` covers the history.

Look at this decision again if models are shared between projects, or if one model needs several main deployments, such as a test one and a live one.
