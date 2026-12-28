# Workspace backups

A workspace backup is a full copy of what a person made in one installation: the database, trained models, datasets and every other stored file. This page is the format, version 1. The code is in `modelanvil/ops/workspace_backup/`.

It covers installations that keep their data in SQLite: the desktop app and a local checkout. A self-host server uses PostgreSQL and has [its own backup](self-host-drills.md). `export_workspace` is something else: it moves labeling data between servers and leaves out models, builds and deployments.

## Make a backup

```sh
python manage.py backup_workspace /path/to/folder                 # no password
python manage.py backup_workspace /path/to/folder --password      # asks for a password, protects everything
```

`--password-stdin` reads the password from standard input, for scripts. A password is never an argument, because other programs on the computer can read those. `--json` prints the result as JSON.

Use the same folder every time. A later backup copies the database again and only the stored files that are new.

## Check and restore

```sh
python manage.py check_workspace_backup /path/to/folder                      # reads everything, changes nothing
python manage.py restore_workspace /path/to/folder --into /path/to/new-home  # the newest backup, or --backup NAME
```

A restore always builds a new workspace in a folder that does not exist yet. The one in use is never written to. To use the restored one, start ModelAnvil with `MODELANVIL_HOME` set to the new folder.

These commands use the same password options and exit codes as `backup_workspace`:

| Exit code | Meaning |
|---:|---|
| 0 | The backup is complete. |
| 1 | It stopped, and the message says why. There is no half backup in the folder. |
| 2 | A wrong or missing argument. |
| 3 | The password is wrong or missing. Nothing was written. |
| 130 | Stopped with Ctrl-C. Files that were already copied are used again next time. |

## What is in the folder

```
modelanvil-backups.json          what this folder is; for protected folders, how the password opens it
objects/ab/ab12…                 stored files, one copy each, shared by all backups in the folder
backups/20261227T183000Z-1a2b3c4d/
    manifest.json                the list of contents
    database.sqlite3             the database
```

In a protected folder every file inside `objects/` and `backups/` is encrypted, the names in a backup end in `.enc`, and a backup also has `secret-key.enc` and, where the installation has one, `installation-keys.enc`.

Every file is written under a `.partial-` name, flushed to the disk and then renamed. A backup folder gets its name last. So a backup that has its final name was finished.

### The list of contents

`manifest.json` is `{"sha256": …, "manifest": "…"}`. The inner text is JSON, and the hash is of that text. It holds:

| Field | Meaning |
|---|---|
| `format`, `version` | `modelanvil.workspace-backup` and `1`. A reader refuses a version it does not know. |
| `backup_id`, `created_at`, `app_version` | Which backup this is, when it was made and by which ModelAnvil. |
| `protected` | Whether a password protects it. |
| `database` | Size and SHA-256 of the database copy. |
| `migrations` | Every database migration that had run. One that the reader does not know means the backup is from a newer version. |
| `row_counts` | The number of rows in each table, to compare after a restore. |
| `files` | Path, size and SHA-256 of every stored file. |
| `summary` | How many models, datasets, builds and so on, to show to a person. |
| `secrets` | Which secrets are inside. Always empty without a password. |
| `connections`, `reconnect` | Saved sign-ins in the workspace, and the ones that need setting up again after a restore. |
| `not_included` | What was left out: the secret key, running jobs and builds, unfinished uploads, and the parts listed below. |

## How the copy stays correct while the app is in use

The database is copied with SQLite's own backup call, which gives one consistent state while other programs write. The copy, not the live database, then says which stored files belong to the backup. A stored file never changes after it is saved, so it can be read at any time.

Each stored file is hashed while it is copied and compared with the hash that was recorded when it was saved. If they differ, the backup stops and names the file, and the changed file does not get into the folder. A file that a person deleted during the backup makes it take a newer copy of the database.

A file that is already in the folder with the right size is used again without reading it, for a month. After that the next backup reads it back and compares its hash, because a disk or a synchronised folder can damage a file without changing its size. A damaged file is copied again from this computer, which also repairs the older backups that share it. The file's modification time says when it was last read or written. This monthly reading covers every file in the folder that this workspace still uses, so on a synchronised folder it downloads files that were kept online only.

The computer's own disk needs room for one copy of the database while the backup runs. That and the room in the backup folder are checked first.

## How a restore stays safe

`check.py` decides whether a backup can be restored, and trusts nothing in it. A backup is refused, with the reason, when:

- the list of contents is damaged, incomplete or does not match its hash
- it was made by a newer ModelAnvil, or has a database migration this version does not know
- a stored file or the database is missing, cut short, longer or altered. Everything is read and hashed again
- the database is not sound, or its rows, migrations or stored files differ from the list
- a file name could leave the workspace folder, on this or another kind of computer, or appears twice
- it has no password but brings a secret key, which ModelAnvil never writes

The restore then works in a hidden `.partial-` folder: it checks that the disk has room, copies and checks each file, upgrades the database to this version, and stops what was running. The folder gets its real name last. A restore that is stopped or killed leaves only the hidden folder, which the next restore removes.

A restored workspace may be on another computer, and nothing in it should start by itself. So in the copy:

- queued and running jobs and runs are marked as failed, and what they had reserved is released
- a build that was running is stopped at its step, with everything it had made. **Carry on from here** on its page continues it
- pairings with home computers and phones, worker sign-ins and claims on graphics cards are removed

The result lists all of these, the sign-ins that need setting up again, and rented computers that were still rented when the backup was made.

### The switch in the desktop app

The desktop app builds the restored workspace in `restore/ready/` in its data folder and switches to it at the next start, before it opens the database (`modelanvil/desktop_restore.py`). The switch is a list of renames on one disk. Each phase is written to `restore/pending.json` first, so a start that was killed half way is finished by the next one.

The old workspace moves to `previous-workspaces/` and stays there until the person removes it. If ModelAnvil can't start on the restored workspace, or was killed twice while starting, the next start puts the old one back and says so.

## What a backup leaves out

- Training software and downloaded starter models. They are installed again when needed.
- Logs.
- Pairings with other computers and phones, and the desktop app's own key.
- Uploads that had not finished.
- Settings given as environment variables, such as `MODELANVIL_SECRETS_KEY` or keys for outside providers.
- Without a password: the secret key.

Jobs and builds that are running stay in the database copy but are listed as not finished.

## Secrets

What the workspace holds, and what happens to it:

| Secret | Where it lives | Backup without a password | Backup with a password |
|---|---|---|---|
| Secret key (`secret-key`, `installation-keys`, and an older `storage/opencode-sealing-key`) | Files in the data folder | Left out, and the result says so | Included, encrypted |
| Saved sign-ins (Hugging Face, OpenCode, tool servers, home computers, self-improvement) | Database, encrypted with the installation's [key for connections](changing-keys.md) | Included but cannot be opened. Listed under `reconnect` | Included and work again |
| API keys and passwords of people | Database, as hashes | Hashes included | Hashes included |
| Default signing identity for model passports | `installation-keys`, or made from the secret key | Lost: models signed later have a new identity | Kept |
| The desktop app's own key (`desktop-key`) | File in the data folder | Never included. The app makes a new one | Never included |

A backup without a password is readable by anyone who can open the folder: datasets, conversations and models. The command and the app say so.

### Password protection

- The folder has one random 256-bit master key. It is stored in `modelanvil-backups.json`, encrypted with AES-256-GCM under a key made from the password with scrypt (N = 2^17, r = 8, p = 1, random 16-byte salt).
- Each file has its own key, made with HKDF-SHA256 from the master key, a random 16-byte salt in the file's header, and the file's purpose (`manifest`, `database`, `object`, `secret-key`).
- Files are encrypted in 1 MiB blocks with AES-256-GCM. The nonce holds the block number and a mark on the last block. A changed, moved, repeated, missing or added block is refused, and nothing from it is used.
- Names in `objects/` are an HMAC of the content hash, so the names don't show which public files a person has.
- A wrong password fails when the master key is opened, before anything is read or written.
- The password is not written to a file or a log. It needs at least 10 characters. Nobody can recover it.
- All cryptography comes from the `cryptography` package. The block format above is ModelAnvil's own use of it and follows the well-known STREAM construction.

What it does not hide: how many files there are, their sizes, and when backups were made. Someone who can write to the folder can delete a backup or put an older one back, but can't change one without being noticed.

Without a password, hashes find damage and accidental changes. They don't stop someone who changes a file and its hash on purpose, or who adds a backup of their own. Use a password when other people can write to the folder, such as a shared or synced one.

### Limits to know

- A folder is either protected or not, and has one password. To change it, start a new folder.
- Old backups stay until a person deletes the folder. There is no automatic clean-up.
- A backup on the same disk does not help when the computer is lost.
