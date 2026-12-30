# Audit history

The history says who did what, to what, and when. This page says what it holds, what protects it, how long it stays, and what it cannot prove.

## What an event holds

- The time, the action, the resource and the outcome.
- Who did it: a person, a key with the person who created it, a connected agent with the person who connected it, or a worker. Work nobody asked for at that moment says ModelAnvil and why.
- IDs, counts and choices. Never the names or the text of builds, datasets, deployments or examples, because an event cannot be edited afterwards.

Events from before names were kept say "Not recorded" when nobody was stored. Nobody is guessed.

### Builds

Each decision about a build is one event, also when the same request is sent twice:

| Decision | Action |
| --- | --- |
| Start | `model_build.start` |
| Approve the blind test | `model_build.approve_test` |
| Carry on after a problem | `model_build.resume` |
| Cancel | `model_build.cancel` |
| Keep the version that is live instead of a new one | `model_build.keep_current` |
| Compare a finished version again, after another one went live | `model_build.compare_again` |
| Delete | `model_build.delete`, with the kinds of record that went and stayed |
| Put into use, by a person or by the build itself | `deployment.deploy`, with `model_build` |

A new version that is tried on part of the traffic goes live with `deployment.canary_promote`. When ModelAnvil promotes it by itself, the event has no person and says why.

Adding data through the API is one event: `dataset.publish`, for an uploaded file, a mixture or a draft that becomes a version. It holds the version, the number of rows and the id of the file or of the versions it was mixed from, never the text. Correcting examples is `dataset.edit`, and saving a labeling room as examples is `labeling.examples`. Versions that come out of a recipe, the Dataset Bank or a reviewed annotation batch have no `dataset.publish` event yet.

Deleting something else is one event too, with ids and counts only: `dataset.delete`, `file.delete`, `chat.delete` and `project.delete`. The events of a deleted project stay, and administrators see its deletion from every other project.

Every event about a build holds `teacher` (which model writes the examples) and `destination`: `this_computer`, or the provider and address that receive the text, and which parts it receives. A build whose owner chose to skip the review has no approval event; its start event says `"review": "skip"`.

### Access

Each change to who may do what is one event. It holds roles and ids, never an address or the value of a key. Asking for the role someone already has records nothing.

| Change | Action |
| --- | --- |
| API key created, changed or deleted | `api_key.create`, `api_key.update`, `api_key.delete` |
| Role in the workspace, a team or a project given, changed or removed | `membership`, `team_membership` or `project_membership`, then `.create`, `.role_change` or `.delete` |
| Access from one project to another | `project_grant.create`, `project_grant.role_change`, `project_grant.delete` |
| Invitation sent, accepted or withdrawn | `invitation.create`, `invitation.accept`, `invitation.delete` |

### Who sees what

Events about a project's work are shown to everyone who can open the project. Events about the whole workspace are shown to its administrators and owners only: access, the installation's keys and passport identity, workspace backups and the history itself. A key that is limited to one project never sees them, whatever its role. They are saved without a project, also when one was open. The list is `WORKSPACE_EVENTS` in `modelanvil/core/models.py`; add a new kind of event there when it is about the workspace.

## What protects it

ModelAnvil adds events and reads them. Its own code refuses to change or remove one, and so does the database, on SQLite and on PostgreSQL, for statements written by hand too. `manage.py migrate` puts the database rules in place, and puts them back if they are missing. The desktop app does this at every start.

Deleting a workspace, a project, a person or a key does not touch the history. Events point to them by ID and carry the name of who acted.

## Retention

Nothing is removed by itself. One command removes old events:

```bash
python manage.py remove_old_audit_history --before 2027-01-01          # says how many, removes nothing
python manage.py remove_old_audit_history --before 2027-01-01 --apply
```

- `--workspace ID` limits it to one workspace, also one that was deleted.
- The last 30 days always stay.
- Each workspace that loses events gets an event, `audit_history.retention`, with how many, up to which day and the reason (`--reason`). Those events are never removed.

`manage.py flush` empties the whole database and is refused while the rules are in place.

## Export

Everyone who can open the Audit page can export the events that match its filters. Email addresses are included only for administrators. A [workspace backup](workspace-backup.md) holds the whole history. The smaller workspace archive (`export_workspace`) leaves it out.

## Checking it

```bash
python manage.py check_audit_history
```

It says how many events there are and since when, and fails when:

- the database does not refuse changes,
- an event was changed after it was written,
- on SQLite, events are missing and no retention event says why. PostgreSQL leaves gaps in its numbers in normal use, so there it does not count them.

`--json` prints the same for a script.

## What it does not prove

Somebody who controls the computer, its files or the database account can remove the rules, change events and put the rules back. They could also restore an older backup. The check finds a careless change, not a careful one, so it is a record for people who trust the computer's owner, not evidence against that owner.

To keep a copy that the owner of the computer cannot change, export the history regularly to a place they do not control.

## For contributors

- `record_audit` takes the caller from the request. Work without a caller uses `record_system_audit` with a reason. A test fails when an event names nobody.
- The rules live in `modelanvil/core/audit_protection.py`. A migration that must rewrite events calls `remove_rules` first; the rules come back when `migrate` ends.
- Tests that empty the database use `emptying_allowed()` from `modelanvil/core/test_runner.py`.
