# ModelAnvil desktop app

A native app for macOS, Windows and Linux. Install it and open it: no Python,
Node, Docker or terminal needed. It runs the same Django API and React web app
as a server install, on your own computer, signed in to a private workspace.

| Starting | Signed in on first launch | If the backend can't start |
| --- | --- | --- |
| ![Splash window](docs/splash.png) | ![Workspace window](docs/workspace.png) | ![Startup error](docs/startup-error.png) |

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
a `.dmg` for Apple Silicon Macs, `.exe` and `.msi` for Windows, and `.deb`,
`.rpm` and `.AppImage` for Linux. Pushing a `desktop-v<version>` tag attaches
them to a draft GitHub release.

To build one locally, on the platform you are building for:

```sh
(cd web && npm ci && npm run build)
python3 desktop/scripts/prepare_backend.py   # stages build/backend/
python3 desktop/scripts/smoke_backend.py     # starts it and calls every page's API
cd desktop && npm ci && npx tauri build
```

## Not done yet

- Installers are not code-signed or notarized. macOS asks you to confirm the
  first open (Control-click > Open), and Windows SmartScreen shows a warning.
- No automatic updates yet.
- Intel Macs and Linux on ARM are not built yet.
- Training, recipe and specialist workers are not started by the app yet, and
  optional runtimes (PyTorch, MLX, llama.cpp, embedding models) are not bundled.
  Every page loads; features that need those runtimes say they are unavailable,
  as they do on a server install without them.
