# Where files are kept

Models take gigabytes. On your own computer you can keep them in a folder you choose, for example on an external drive. The code is `modelanvil/file_location.py`.

## Move them

**Desktop app:** open Settings, choose **Where files are kept**, then **Choose a folder and copy**. When the copy is ready, choose **Restart and switch**.

**Source checkout:**

```sh
python manage.py move_files /Volumes/MyDrive   # copy and check; ModelAnvil may keep running
python manage.py run_local                     # the next start uses the new folder and deletes the old files
python manage.py move_files                    # where the files are now
python manage.py move_files --back             # copy them back to this computer
python manage.py move_files --cancel           # drop a finished copy that is not in use yet
```

If you start ModelAnvil another way than with `run_local`, stop it and run `python manage.py move_files --finish` once.

Only an owner can move files. An installation that sets `MODELANVIL_ARTIFACT_ROOT`, uses S3 or keeps its data in PostgreSQL chooses its own storage, and is not moved from here.

## What moves and what stays

| Moves to the folder `ModelAnvil files` | Stays in the data folder on the computer |
| --- | --- |
| Models, checkpoints, uploads and other stored files (`artifacts/`) | The database, keys and settings |
| Downloaded starter models (`starter-models/`) | The training software (`runtime/`) and logs |
| The temporary copy made when a model loads (`temporary/`) | Small temporary files |

The database stays because unplugging a drive while a database writes can damage it.

Loading a model with an adapter gives one file two names (a hard link). exFAT can't do that, so with an exFAT drive the temporary copy is still made on the computer: up to the size of the model, for as long as it loads or trains. Settings says so. A drive formatted as APFS, NTFS or ext4 holds everything.

A model loads as fast as the drive reads. Backups on the same drive as the files don't help when that drive breaks, and Back up and restore warns about it.

## How a move works

1. The files are copied to the new folder and flushed. Each one is read back and compared by SHA-256. Nothing else changes, and stopping throws the copy away.
2. The next start copies what is new, drops from the copy what was deleted meanwhile, and only then records the new folder in `file-location.json`.
3. When ModelAnvil runs, the old files are deleted. On a Mac with Time Machine, local snapshots can hold deleted files for about a day, so the space is not free at once. The same goes for temporary copies of a model, which is why they are written to the chosen folder too (except on a drive without hard links, see above).

Each step is written down in `file-move.json`, so a start that was killed is finished by the next. If the drive is missing at that start, ModelAnvil keeps using the old place and the copy waits.

## When the drive is unplugged

The chosen folder holds a small file, `modelanvil-files.json`. Without it the drive counts as missing, and nothing is read, written or deleted in its place.

- ModelAnvil opens and shows a line that says which folder is missing.
- A build pauses with "Waiting for the drive with your model files" and carries on by itself. Training that failed because the drive went away is started again. Training you started yourself, without a build, may fail and has to be started again.
- Requests that need a stored file answer 503.

If the drive comes back under another name, open **Where files are kept**, choose **Show the folder** and pick the drive. In a checkout, run `move_files` with the new path.

If the drive is lost, [restore a backup](workspace-backup.md). A restored workspace keeps its files on the computer, and downloads starter models again when training needs them.
