# Changing the key for saved connections

ModelAnvil encrypts the sign-ins you save: Hugging Face, OpenCode, connected tool servers, home computers, a self-improvement schedule and the password of the weekly backup. This page says how to give them a new key without connecting anything again.

Change the key when someone may have copied the data folder, the server's settings or a backup without a password. A copy still opens with the old key, so also replace the sign-ins at the services they belong to.

## In the desktop app

Settings, **Key for saved connections**, **Change the key**. The page names each connection and says whether it moved. Then press **Restart now** and make a new backup. Only an owner of the workspace sees it.

## From source, on one computer

```bash
python manage.py change_secrets_key --dry-run    # lists the connections, changes nothing
python manage.py change_secrets_key
```

Restart ModelAnvil afterwards. Programs that still run keep working until then.

## On a self-hosted server

```bash
python3 ~/modelanvil/release/modelanvil.py change-key --directory ~/modelanvil --dry-run
python3 ~/modelanvil/release/modelanvil.py change-key --directory ~/modelanvil
```

The command restarts the server twice, so it stops while a job is queued or running. It needs release 0.5 or later.

## On a server with settings of your own

1. Set `MODELANVIL_SECRETS_KEY` to a new value, and `MODELANVIL_OLD_SECRETS_KEYS` to the one in use now: the old `MODELANVIL_SECRETS_KEY`, or `DJANGO_SECRET_KEY` when there was none. Several old keys are separated by commas.
2. Restart every service. Values are now saved with the new key and opened with either.
3. Run `python manage.py change_secrets_key`.
4. When it says the old key is no longer needed, remove `MODELANVIL_OLD_SECRETS_KEYS` and restart.

To replace `DJANGO_SECRET_KEY` as well, first set `MODELANVIL_PASSPORT_SIGNING_KEY` and `MODELANVIL_CHECKPOINT_SIGNING_KEY`. Without them those keys are made from it, and would change with it.

## What it reports

| Result | Meaning |
| --- | --- |
| Moved | Saved again with the new key |
| Uses the current key | Nothing to do |
| Failed | No key of this installation opens it. It is left as it is; connect it again in Settings |
| Failed for now | Saved under an example secret of an older setup. Run `python manage.py replace_example_secret`, before or after the key change, and it works again |
| In use | Somebody saved it at that moment. The old key stays until the next run has moved it |

Keys and saved values are never part of the output, the log or the audit history. `--json` prints the same for a script, and `finished` says whether the old key can go.

If the command is stopped, run it again. It carries on with the same new key, and connections work at every point in between. A backup and a key change never run at the same time.

## Backups

- A backup with a password holds the keys it was made with, so one from before the change restores and its connections work.
- A backup of a self-hosted server holds that server's settings, so the same is true there.
- A server with settings of your own needs the key from the day of the backup. Keep old keys with the backups that need them, or put them in `MODELANVIL_OLD_SECRETS_KEYS` after a restore.

## Model passports

A passport is signed with a key of its own. When the main secret changes, that key is written down first, so earlier passports still show as issued here and new ones carry the same signature key.

To sign with a new key on purpose, add `--new-passport-identity`, or tick **Also sign model passports with a new key** in the desktop app. Earlier passports still verify. They show that they were signed here with an earlier key, and when it was replaced. The change is an event in the [audit history](audit-history.md), `passport.identity_change`, in every workspace, and is never removed from it. People who pinned your old key need the new one.

On a server with settings of your own, set `MODELANVIL_PASSPORT_SIGNING_KEY` to the new key and `MODELANVIL_OLD_PASSPORT_SIGNING_KEY` to the old one, restart, and run `change_secrets_key` once to record it.

## Where the keys are

| Installation | Main secret | Key for connections, passports and checkpoints |
| --- | --- | --- |
| Desktop app, or from source | `secret-key` in the data folder | `installation-keys` beside it. A part that is missing is made from the main secret |
| Self-hosted server | `DJANGO_SECRET_KEY` in `.env` | `MODELANVIL_SECRETS_KEY`, `MODELANVIL_PASSPORT_SIGNING_KEY` and `MODELANVIL_CHECKPOINT_SIGNING_KEY` in `.env` |
| A server with settings of your own | `DJANGO_SECRET_KEY` | The same three settings, when you set them |

New installations get a key for connections from the start. Older ones get it with the first change. `installation-keys` is readable only by its owner; without it saved connections cannot be opened, so do not delete it.

## What changes for work in progress

Changing the main secret ends links that hold for minutes: an export of the audit history that is still loading, and a check before training that was not used yet. Start them again. A tool request that waits in the queue during the restart is refused and can be sent again. People and apps stay signed in.

## For contributors

`modelanvil/core/sealing.py` is the one place that seals and opens saved credentials. Give a new kind of credential its own purpose there, and add it to `_rows` in `modelanvil/core/change_key.py`, so that a key change moves it. Never change how an existing key is made.
