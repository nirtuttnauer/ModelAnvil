# ModelAnvil desktop app

A native app for macOS, Windows and Linux. Install it and open it: no Python,
Node, Docker or terminal needed. To train, it downloads a training runtime. It runs the same Django API and React web app
as a server install, on your own computer, signed in to a private workspace.

| Starting | Signed in on first launch | If the backend can't start |
| --- | --- | --- |
| ![Splash window](docs/splash.png) | ![Workspace window](docs/workspace.png) | ![Startup error](docs/startup-error.png) |

## Opening it the first time

The installers are not signed by Apple or Microsoft yet, so your computer
asks you to confirm the first time. Download them only from the
[releases page](https://github.com/nirtuttnauer/ModelAnvil/releases).

**Mac**

1. Open the `.dmg` file and drag ModelAnvil to Applications.
2. Open ModelAnvil. The Mac says it can't check the app. Close that message.
3. Open System Settings, choose Privacy & Security, and scroll down to
   Security.
4. Next to the message about ModelAnvil, click **Open Anyway**. The button
   stays there for about an hour after step 2.
5. Confirm, and enter your password if asked. From now on it opens normally.

These are [Apple's own steps](https://support.apple.com/en-us/102445).
Control-click no longer skips them on macOS Sequoia (15) and later.

**Windows**

1. Open the `x64-setup.exe` file.
2. If a blue "Windows protected your PC" window appears, click **More info**,
   then **Run anyway**.

**Linux**

Install the file with your package manager: `sudo apt install ./ModelAnvil_*_amd64.deb`
or `sudo dnf install ./ModelAnvil-*.x86_64.rpm`.

## How it works

- **Shell**: [Tauri 2](https://v2.tauri.app/) (`src-tauri/`). It uses the
  system webview, so installers are tens of megabytes instead of the 150 MB or
  more an Electron app adds, and it has first-party tray, start-at-login and
  single-instance support.
- **Backend**: the shell starts `python -m modelanvil.desktop` as a child
  process with a private Python runtime that the installer carries
  (`build/backend/python`, from
  [python-build-standalone](https://github.com/astral-sh/python-build-standalone)).
  The backend serves the API and the built web app on one loopback port
  (`127.0.0.1:47860`, or the next free port), so the web app works exactly as it
  does behind the Vite proxy.
- **Data**: the SQLite database, artifacts, media and downloaded models live in
  the per-user data folder, not next to the read-only app:
  `~/Library/Application Support/com.modelanvil.desktop` on macOS,
  `%APPDATA%\com.modelanvil.desktop` on Windows and
  `~/.local/share/com.modelanvil.desktop` on Linux. Logs are in the app's log
  folder (tray menu > Show logs).
- **Another drive**: Settings > Where files are kept moves models, checkpoints, uploads
  and starter models to a folder you choose. See
  [Where files are kept](../docs/engineering/file-location.md).
- **Sign-in**: the first launch creates a single-user workspace and an owner API
  key. The key's secret stays in `desktop-key` (mode 0600) in the data folder,
  and the shell hands it to the window before the page loads. The backend only
  listens on loopback, and every API call still needs the key.
- **Lifetime**: closing the window keeps ModelAnvil in the tray so training
  keeps going. Quit from the tray. The backend exits when the shell does, even
  if the shell is killed, because it watches its stdin pipe.
- **Sleep**: while a model build works, the backend asks the system not to
  fall asleep (`modelanvil/stay_awake.py`: `caffeinate` on macOS,
  `SetThreadExecutionState` on Windows, `systemd-inhibit` on Linux). The screen
  may turn off and no power setting changes. The request ends within seconds of
  the last working build, and with the process if the app is killed. Closing a
  laptop's lid still puts it to sleep; the build carries on when it wakes.
- **Build notifications**: the backend writes one small file per notice in
  `<data folder>/notices/` when a build finishes, stops or waits for you
  (`modelanvil/builds/notices.py`). The shell removes the file and shows it
  (`src-tauri/src/notices.rs`); a click brings the window forward on that
  build. A notice holds the build's name and how it went, never examples,
  labels or error text, and it is not sent anywhere. On Windows a click counts
  only while the notification is on the screen. Turn them off under
  Settings > Appearance > Build notifications.
- **Start at login**: tray menu > Start at login. It starts straight to the
  tray.
- **Links** to other sites open in your default browser. The workspace window
  gets no Tauri APIs.
- **Recipe and specialist workers**: the backend creates the desktop recipe and
  specialist pools plus their lifetime attempt budgets, starts the recipe worker
  with the app, and starts CPU/Metal specialist workers when
  `MODELANVIL_SPECIALIST_PYTHON` points at an installed isolated runtime. The
  Recipes and Specialists screens show worker state, failures and log paths. All
  workers are child processes of the backend and exit when the app quits.
- **Training on your GPU**: the installer leaves out PyTorch, which is large
  and platform specific. On a Mac with Apple silicon, Get started and Fine-tune
  offer **Install training runtime**, which installs `requirements.gpu.txt` into
  `runtime/` in the data folder with the bundled pip (about 300 MB).
  NVIDIA training is being tested and is not ready yet, so the app says so and
  shows no install button; AMD and Intel GPUs are not offered for training.
  Testers can set `MODELANVIL_DESKTOP_TRAINING_DEVICE=cuda:0` to get the install
  anyway, labelled untested (about 3 GB; on Windows, PyTorch comes from PyTorch's CUDA 12.6 index, which
  `MODELANVIL_DESKTOP_TORCH_INDEX` overrides).
  The backend keeps the
  managed training service running beside the API (`run_managed_training`,
  on `mps:0`, or the device a tester chose), restarts it if it stops, and starts it as soon as the
  install finishes. Set `MODELANVIL_DESKTOP_TRAINING_DEVICE` to `off` to turn
  training off. Its log is `logs/training-service.log` in the data
  folder.

| Before: a terminal command | Get started | Fine-tune |
| --- | --- | --- |
| ![Before](docs/training-runtime-before.png) | ![Install from Get started](docs/training-runtime-get-started.png) | ![Install from Fine-tune](docs/training-runtime-finetune.png) |

## Develop

Prerequisites: Rust (stable), Node 24, the
[Tauri system dependencies](https://v2.tauri.app/start/prerequisites/), and the
repository's Python virtualenv with `requirements.desktop.txt`.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements.desktop.txt
(cd web && npm ci && npm run build)
cd desktop && npm ci
MODELANVIL_DESKTOP_PYTHON=$PWD/../.venv/bin/python MODELANVIL_DESKTOP_APP=$PWD/.. npx tauri dev
```

The two variables make the shell use your checkout instead of a bundled
runtime. Rebuild `web/` to see web changes in the app.

## Build installers

CI builds them for every pull request that touches the desktop app
(`.github/workflows/ci.yml`) and uploads them as workflow artifacts:
a `.dmg` for Apple Silicon Macs, `.exe` and `.msi` for Windows, and `.deb`
and `.rpm` for Linux. A release (see
[Versions and releases](../CONTRIBUTING.md#versions-and-releases)) builds them
again in `.github/workflows/desktop.yml`, signs them and publishes them.

To keep downloads small, `prepare_backend.py` leaves out files the backend
never loads (test suites, headers, Arrow Flight and S3, AWS API models other
than S3's, translation sources) and strips symbol tables from Linux
libraries. The `.deb` and `.rpm` use xz compression, the macOS disk image is
converted to LZMA, and the Windows installer already uses LZMA. CI prints
each installer's size in the job summary.

To build one locally, on the platform you are building for:

```sh
(cd web && npm ci && npm run build)
python3 desktop/scripts/prepare_backend.py   # stages build/backend/
python3 desktop/scripts/smoke_backend.py     # starts it and calls every page's API
cd desktop && npm ci && npx tauri build
# Linux: install the .deb, then launch it and check it starts and quits cleanly
xvfb-run -a python3 desktop/scripts/launch_installed.py /usr/bin/modelanvil-desktop
```

## Updates

The app checks for a new version 90 seconds after it starts and then every
six hours, downloads it in the background, and asks before restarting
(restarting stops a training run in progress). The workspace shows the
download's progress, then "ModelAnvil X is ready to install" with
**Restart now**, **Later** and the release notes, and says how many jobs a
restart would stop. The tray menu has **Check for updates…** and a
**Check for updates automatically** switch; the choice is saved in
`updates.json` in the app's config folder. Every update is checked against
the public key built into the app, and one that doesn't match is refused.

The shell and the workspace talk through small files in `<data folder>/updates/`
(`state.json`, `request.json`, `pending.json`, `outcome.json`), described in
`modelanvil/desktop_updates.py`.

**Rollback.** Before a new version migrates the database, the backend copies
it to `updates/rollback/`. If the first start after an update fails, the app
puts that copy back, installs the previous release from its own signed update
list (`releases/download/vX.Y.Z/`), restarts, and never
offers the failed version again; the workspace then says what happened. The
newer database is kept next to the copy in case something needs recovering.

To try the whole path on your own computer, run
`desktop/scripts/rehearse_key_change.py`. It builds the app four times with
test keys and drives installed copies through updates and rollbacks.

Builds without a public key (local builds) don't check for updates; their
**Check for updates…** opens the releases page. Test builds in CI sign with a
key that is made for that run and thrown away, so CI exercises the signed
update path on all three systems and nobody can make an update for them.

**Is this the right key?** The About panel of the desktop app shows the key it
checks updates with. For every release so far it is:

| | |
| --- | --- |
| Key ID | `3649BDBF35DF5F9E` |
| SHA-256 | `6436 EB50 FB0D 4607 A23B 72C4 CEC9 68A0 5DD3 9C40 5297 66AC 9A56 1EE4 C0D7 E425` |

To check a file you downloaded, take the `.sig` file next to it on the
releases page and run, from this repository:

```sh
MODELANVIL_UPDATER_PUBKEY=<the variable's value> \
  python desktop/scripts/update_signature.py verify --version 0.2.1 ModelAnvil_0.2.1_amd64.deb
```

## Backups

**Settings, Back up and restore** makes a full copy of the workspace in a folder the person picks, once or every week, and restores one. The format, what is left out and how a restore stays safe are in [docs/engineering/workspace-backup.md](../docs/engineering/workspace-backup.md).

A backup leaves out training software, downloaded starter models, logs, unfinished uploads, and pairings with other computers and phones. Without a password it also leaves out the secret key, so saved sign-ins have to be set up again after a restore, and anyone who can open the folder can read it.

The web app can't open a folder window and can't send a folder: the endpoint refuses one. It works through files in `<data folder>/backups/`:

- `request.json`, written by the backend: `choose` a folder, or `restart` to switch to a restored workspace. `src/workspace.rs` looks for it twice a second and removes it.
- `choice.json`, written by the shell: the folder the person picked, for that one request.
- `state.json`: the folder, the weekly schedule and how the last backup went. For a protected folder it also has the folder's key, encrypted with the installation's secret key, so the weekly backup works without the password. The password itself is never stored.

A restored workspace waits in `<data folder>/restore/`. At the next start the backend moves the current one to `previous-workspaces/` and puts the restored one in place (`modelanvil/desktop_restore.py`).

## How a release is signed

Building runs thousands of downloaded packages, so no build step can read a
key. Builds make unsigned packages and a list of their hashes. Signing happens
afterwards, in jobs of `.github/workflows/desktop.yml` that install nothing,
use no cache, and start only after a person approves them in GitHub.

| Order | Job | What it changes | Secrets it reads, and the step that needs them |
| --- | --- | --- | --- |
| 1 | `plan` | nothing | none |
| 2 | `build-macos`, `build-windows`, `build-linux` | makes the unsigned packages and `SHA256SUMS` | none |
| 3a | `sign-macos` | signs every program inside the app, then the app; writes the `.app.tar.gz` and `.dmg` again | *Import the Apple signing certificate*: `APPLE_CERTIFICATE`, `APPLE_CERTIFICATE_PASSWORD`. *Sign and notarize*: `APPLE_API_KEY`, `APPLE_API_ISSUER`, `APPLE_API_KEY_P8` (or `APPLE_ID`, `APPLE_PASSWORD`, `APPLE_TEAM_ID`) |
| 3b | `sign-windows` | signs the `.exe` and `.msi` | *Import the Windows signing certificate*: `WINDOWS_CERTIFICATE`, `WINDOWS_CERTIFICATE_PASSWORD`. Or *Sign the installers*: `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_TENANT_ID` |
| 4 | `sign-updates` | adds a `.sig` file for each package, and the update lists | *Sign the updates*: `TAURI_SIGNING_PRIVATE_KEY`, `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` |
| 5 | `publish` | tags the commit and publishes the release | *Tag the commit*: `RELEASE_TAG_KEY` |

The order matters: the update signature covers the exact bytes of a package,
so Apple's and Microsoft's signatures have to be inside it already.

Each job hands the next one the hash of `SHA256SUMS` separately from the files.
The next job refuses to go on if a file is missing, added or changed. The
signing secrets live in the `release` environment, which asks for approval and
accepts only `main`. See
[Who can release](../CONTRIBUTING.md#who-can-release) for the settings.

`desktop/scripts/release.py` does these steps and
`desktop/scripts/update_signature.py` makes the update signatures, both with
nothing but Python and `openssl`. Their tests are in
`modelanvil/test_desktop_release.py`.

The repository variables are public settings, not secrets:

- `MODELANVIL_UPDATER_PUBKEY`: the public update key that goes into the app.
- `MODELANVIL_UPDATER_PREVIOUS_PUBKEY`: the key before it, during a change.
- `MODELANVIL_UPDATER_ENDPOINT` (optional): serve the update list from
  somewhere else than the newest GitHub release.
- `MODELANVIL_SIGN_MACOS`, `MODELANVIL_SIGN_WINDOWS`: `true` once there is a
  certificate, see [Code signing](#code-signing).

## Changing the update key

**The decision.** An installed app trusts one update key. It moves to a new one
through a *bridge release*: signed with the old key, so installed apps accept
it, with the new key inside, so they accept the releases after it. The other
option was an app that accepts two keys for updates all the time. That app
would also accept updates from an old key that we stopped trusting, for as long
as it is installed, so we chose the bridge.

**People who skip the bridge.** Each key has its own update list, named after
it: `latest-<key ID>.json`. Every release carries the lists of the earlier keys
along, unchanged, and those keep pointing at the bridge. Somebody who was away
for a year is offered the bridge first and the newest release right after it.
Releases up to 0.2.1 read `latest.json`, which is the list of the first key.

**Going back.** The release before a bridge is signed with the old key. The app
therefore also carries the old key, and uses it only to go back to the release
it just came from, never for an update. If it can't go back, it puts the
earlier database back, says which release to install by hand, and can be opened
again.

To change the key, the repository owner does this:

1. Make the new pair on their own computer:
   `cd desktop && npx tauri signer generate -w ~/.modelanvil-updater-new.key`,
   with a password. Store the copies described below before going on.
2. Set the variable `MODELANVIL_UPDATER_PREVIOUS_PUBKEY` to the current public
   key and `MODELANVIL_UPDATER_PUBKEY` to the new one. Leave the secret alone.
3. Release a version as usual. This is the bridge: the log of *Sign the
   updates* says so.
4. Replace `TAURI_SIGNING_PRIVATE_KEY` and its password in the `release`
   environment with the new ones. If the repository still has secrets of these
   names outside the environment, delete them. Update the key ID and fingerprint
   in this file.
5. Release as usual from then on. Keep `MODELANVIL_UPDATER_PREVIOUS_PUBKEY` for
   at least one more release, so that one can go back to the bridge. Keep the
   old private key's copies until the bridge has been out for a year.

**The rehearsal.** `desktop/scripts/rehearse_key_change.py` does all of this
with test keys and real builds. On 2026-12-27 every step had the same result on
macOS 26.7 (Apple silicon) and Linux (x86_64):

| What happens | Result |
| --- | --- |
| 1.0.0 (old key) to 1.1.0, the bridge | Updated. The app now trusts the new key |
| 1.1.0 to 1.2.0, the first release signed with the new key | Updated. The data came along |
| 1.0.0, opened only after 1.3.0 was out | Was offered the bridge 1.1.0 first, then 1.3.0 |
| The bridge 1.1.0 fails its first start | Went back to 1.0.0 with the earlier database. 1.1.0 is not offered again |
| 1.2.0 fails its first start | Went back to the bridge 1.1.0, which is signed with the old key |
| 1.3.0, which no longer knows the old key, fails its first start | Said that 1.1.0 has to be installed by hand and put the earlier database back. Opening it again worked |

The same steps run on macOS and Linux in the `rehearse-key-change` jobs when the
Desktop workflow is run by hand on a branch.

## Keeping the update key, and emergencies

"The owner" is the owner of the GitHub repository.

**Copies.** The key exists as a secret in the `release` environment, which
nobody can read back, and as a second copy that the owner keeps offline: the
private key file on a storage device in one place, its password on paper or in
a password manager in another. Whoever finds only one of them can't sign. The
owner names one other person or place that can reach both. Only the owner uses
the offline copy, and only for the steps below.

**Test the copy** once after making it, and once a year. The owner does this
on a computer that is offline, from this repository:

```sh
echo test > /tmp/restore-test.txt
export TAURI_SIGNING_PRIVATE_KEY="$(cat /Volumes/<device>/modelanvil-updater.key)"
read -rs TAURI_SIGNING_PRIVATE_KEY_PASSWORD && export TAURI_SIGNING_PRIVATE_KEY_PASSWORD
python3 desktop/scripts/update_signature.py sign --version 0.0.0 /tmp/restore-test.txt
export MODELANVIL_UPDATER_PUBKEY=<the variable's value>
python3 desktop/scripts/update_signature.py verify --version 0.0.0 /tmp/restore-test.txt
python3 desktop/scripts/update_signature.py fingerprint
```

The copy is good when `verify` accepts the file and the fingerprint is the one
in this document. Close the terminal afterwards.

**The key is lost** (the secret is gone or unusable, but nobody else has it)

1. The owner puts the offline copy back into the `release` environment and
   releases as usual. Nobody notices.
2. If the offline copy is gone too, installed apps can never accept another
   update. The owner makes a new pair, sets it up as if it were the first, and
   releases. Whoever writes the release notes says at the top that this version
   has to be downloaded and installed by hand once, and why.

**The key is stolen** (somebody else has, or may have, the key and its password)

Changing the key does not undo a theft. A thief can sign too, so an installed
app can't tell their update from ours. What still stands between them and
people's computers is that the app only looks for updates on this repository's
releases page.

1. The owner locks that page first: change the GitHub password, end other
   sessions, remove unknown access tokens, deploy keys and apps, and remove
   other people's write access for now.
2. The owner compares the files of the newest release with the hashes in the
   log of its *Refuse files that changed after signing* step. If they differ,
   treat it as a bad release as well, see below.
3. The owner deletes the key from the `release` environment.
4. The owner publishes a
   [security advisory](https://docs.github.com/en/code-security/security-advisories)
   with the date, the versions concerned and the fingerprint of the new key. It
   asks people to download the next version from the releases page and to
   compare the fingerprint in the About panel, instead of relying on the update
   inside the app.
5. The owner makes a new pair, and signs one bridge release from the offline
   copy of the old key so that people who never read the advisory move away
   from the stolen key too. This shortens the danger and does not end it:
   someone who already installed a thief's update has to reinstall by hand.
6. The owner finds out how it happened and writes that into the advisory.

**A release is bad** (it is signed correctly, but it breaks or harms)

1. The owner, or anyone with write access, opens the release on GitHub and
   marks it as a *pre-release*. The release before it becomes the latest one
   again, and apps that have not updated yet are no longer offered the bad one.
   Leave its files in place while people may still need them to go back.
2. Apps that already installed it stay on it unless it failed to start, in
   which case they went back by themselves. An app never goes to a lower
   version, so whoever fixes the problem releases a higher one.
3. Whoever marks it as a pre-release writes at the top of its notes what is
   wrong and what to do. If people's data or safety is concerned, the owner
   also publishes a security advisory.

## Code signing

The installers are not signed by Apple or Microsoft yet. To turn that on, add
the secrets below to the `release` environment (Settings > Environments) and
set the repository variable `MODELANVIL_SIGN_MACOS` or
`MODELANVIL_SIGN_WINDOWS` to `true`. The next release is then signed, and on
macOS notarized. Test builds are never signed.

**macOS** (Apple Developer Program, $99/year). Without it, macOS asks people
to confirm the first open.

| Kind | Name | Value |
|---|---|---|
| Secret | `APPLE_CERTIFICATE` | Your **Developer ID Application** certificate with its private key, exported from Keychain Access as `.p12`, then base64: `base64 -i cert.p12 \| pbcopy` |
| Secret | `APPLE_CERTIFICATE_PASSWORD` | The password you gave the `.p12` export |
| Secret | `APPLE_API_KEY` | App Store Connect > Users and Access > Integrations > Team Keys: the key ID (role Developer is enough) |
| Secret | `APPLE_API_ISSUER` | The issuer ID shown above that key list |
| Secret | `APPLE_API_KEY_P8` | The contents of the downloaded `AuthKey_<id>.p8` |

Instead of the three API key secrets you can notarize with `APPLE_ID`,
`APPLE_PASSWORD` (an app-specific password from appleid.apple.com) and
`APPLE_TEAM_ID`.

The `sign-macos` job imports the certificate into a temporary keychain.
`desktop/scripts/sign_macos.py` then signs every program in the bundled Python
with the hardened runtime (the interpreter gets `src-tauri/python.entitlements`
so the training runtime installed later can load), signs the app, has Apple
notarize it, and makes the archive and disk image from the signed app.

**Windows**. Without signing, SmartScreen warns on download and first run.
Use one of:

- *Azure Artifact Signing* (recommended; no certificate file to look after):

  | Kind | Name | Value |
  |---|---|---|
  | Secret | `AZURE_CLIENT_ID` | App registration with the "Artifact Signing Certificate Profile Signer" role |
  | Secret | `AZURE_CLIENT_SECRET` | A client secret of that app registration |
  | Secret | `AZURE_TENANT_ID` | Its directory (tenant) ID |
  | Variable | `AZURE_SIGNING_ENDPOINT` | The account's region endpoint, such as `https://eus.codesigning.azure.net` |
  | Variable | `AZURE_SIGNING_ACCOUNT` | The Artifact Signing account name |
  | Variable | `AZURE_SIGNING_PROFILE` | The certificate profile name |

- *A code signing certificate file* (only possible where the CA lets you
  export one):

  | Kind | Name | Value |
  |---|---|---|
  | Secret | `WINDOWS_CERTIFICATE` | The `.pfx`, base64: `certutil -encode cert.pfx cert.txt` (drop the BEGIN/END lines) |
  | Secret | `WINDOWS_CERTIFICATE_PASSWORD` | Its password |
  | Variable (optional) | `WINDOWS_TIMESTAMP_URL` | Your CA's timestamp server; default DigiCert's |

Either way both installers are signed. The programs inside them are not, because
the installers are only signed after they are made. For Azure, first add a step
that puts a pinned version of `artifact-signing-cli` on the path of the
`sign-windows` job; it must not be able to read a secret.

**Linux** needs nothing; the `.deb` and `.rpm` are not signed.

## Not done yet

- Installers are signed only once the secrets above are added. Until then
  macOS and Windows ask people to confirm the first start; see
  [Opening it the first time](#opening-it-the-first-time).
- Linux updates install the `.deb` or `.rpm` with `pkexec`, so
  they ask for an administrator password.
- Intel Macs, Linux on ARM and an AppImage are not built yet.
- Other optional runtimes (the isolated specialist environment, MLX, llama.cpp,
  embedding models) can't be installed from the app yet. Recipe workers start
  automatically; specialist workers start when their runtime is configured.
