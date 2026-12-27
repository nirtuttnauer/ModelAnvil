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
- **Sign-in**: the first launch creates a single-user workspace and an owner API
  key. The key's secret stays in `desktop-key` (mode 0600) in the data folder,
  and the shell hands it to the window before the page loads. The backend only
  listens on loopback, and every API call still needs the key.
- **Lifetime**: closing the window keeps ModelAnvil in the tray so training
  keeps going. Quit from the tray. The backend exits when the shell does, even
  if the shell is killed, because it watches its stdin pipe.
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
(`.github/workflows/desktop.yml`) and uploads them as workflow artifacts:
a `.dmg` for Apple Silicon Macs, `.exe` and `.msi` for Windows, and `.deb`
and `.rpm` for Linux. A release (see
[Versions and releases](../CONTRIBUTING.md#versions-and-releases)) attaches
them to the GitHub release and publishes it.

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
puts that copy back, installs the previous release from its own signed
`latest.json` (`releases/download/vX.Y.Z/latest.json`), restarts, and never
offers the failed version again; the workspace then says what happened. The
newer database is kept next to the copy in case something needs recovering.

To try the whole path locally, build two versions with
`TAURI_CONFIG='{"version":"9.9.9","plugins":{"updater":{"pubkey":"…","endpoints":["http://127.0.0.1:8765/releases/latest/download/latest.json"],"dangerousInsecureTransportProtocol":true}}}' cargo build`,
sign each binary with `npx tauri signer sign`, and serve a `latest.json`
with a `linux-x86_64` entry: a plain debug binary updates by replacing
itself, so no package install is needed.

Updates are turned on for a release once the repository has an update
signing key:

1. Make a key pair: `cd desktop && npx tauri signer generate -w ~/.modelanvil-updater.key`.
   Keep the private key and its password somewhere safe: losing them means
   installed apps can't verify updates any more, and people have to
   download the next version by hand.
2. Add the private key file's contents as the repository secret
   `TAURI_SIGNING_PRIVATE_KEY`, and its password (if you set one) as
   `TAURI_SIGNING_PRIVATE_KEY_PASSWORD`.
3. Add the contents of the `.key.pub` file as the repository variable
   `MODELANVIL_UPDATER_PUBKEY`.
4. Optional: set the variable `MODELANVIL_UPDATER_ENDPOINT` to serve the
   update manifest from somewhere else. By default the app reads
   `latest.json` from the newest published GitHub release, which needs the
   repository's releases to be public.

The repository has this key (added 2026-12-09). Releases are cut as described
in [Versions and releases](../CONTRIBUTING.md#versions-and-releases): merge a
`VERSION` bump to `main`, and CI tags it `v<version>`, creates the release
with the `CHANGELOG.md` notes, each platform attaches its signed installers, a
last job attaches `latest.json`, and the release is published. Installed apps
see the update from then on. If the private key secret is ever lost, a new key
pair means installed apps can't verify updates and need one manual reinstall.

Builds without the key (local builds, and releases before the key is added)
don't check for updates; their **Check for updates…** opens the releases
page. Pull request builds sign with a throwaway key so CI exercises the
whole signed-update path; nobody holds that key, so those builds never
install an update.

`desktop/scripts/release.py` does the version, updater config, file
collection and `latest.json` steps, and has tests in
`modelanvil/test_desktop_release.py`.

## Code signing

The installers are unsigned until the repository has signing secrets; then
CI signs (and on macOS notarizes) every build with no other changes. All
names below go under Settings > Secrets and variables > Actions.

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

CI imports the certificate into a temporary keychain, signs every binary in
the bundled Python (`desktop/scripts/sign_macos.py`, with the hardened
runtime; the interpreter gets `src-tauri/python.entitlements` so the
training runtime installed later can load), then Tauri signs and notarizes
the app.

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

Either way CI signs the app, both installers and the bundled `python.exe`.

**Linux** needs nothing; the `.deb` and `.rpm` are not signed.

## Not done yet

- Installers are signed only once the secrets above are added. Until then
  macOS and Windows ask people to confirm the first start; see
  [Opening it the first time](#opening-it-the-first-time).
- Updates need the signing key above before the first release that should
  offer them. Linux updates install the `.deb` or `.rpm` with `pkexec`, so
  they ask for an administrator password.
- Intel Macs, Linux on ARM and an AppImage are not built yet.
- Other optional runtimes (the isolated specialist environment, MLX, llama.cpp,
  embedding models) can't be installed from the app yet. Recipe workers start
  automatically; specialist workers start when their runtime is configured.
