//! Starts the Django backend (`python -m modelanvil.desktop`) as a child process
//! and waits for the line it prints once it accepts requests.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::Duration;

use serde::Deserialize;
use tauri::{AppHandle, Manager};

const READY_PREFIX: &str = "MODELANVIL_DESKTOP_READY ";
/// First launch migrates a new database, which can take a while on a slow disk.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(240);
const UPDATE_STARTUP_TIMEOUT: Duration = Duration::from_secs(30 * 60);

#[derive(Clone, Debug, Deserialize)]
pub struct Ready {
    pub url: String,
    /// Opens the app signed in. It works once, for the window that the app opens.
    pub sign_in: String,
}

/// The running backend. Holding `stdin` keeps the pipe open: the backend exits
/// when it closes, so it cannot outlive the app even if the app is killed.
#[derive(Default)]
pub struct BackendState {
    child: Mutex<Option<(Child, ChildStdin)>>,
    pub ready: Mutex<Option<Ready>>,
    pub log_file: Mutex<Option<PathBuf>>,
}

impl BackendState {
    pub fn stop(&self) {
        if let Some((mut child, stdin)) = self.child.lock().unwrap().take() {
            drop(stdin);
            for _ in 0..30 {
                if let Ok(Some(_)) = child.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

struct Layout {
    python: PathBuf,
    app: PathBuf,
}

/// Packaged builds carry a private Python runtime and the backend source as
/// resources. For development, MODELANVIL_DESKTOP_PYTHON and
/// MODELANVIL_DESKTOP_APP point at a checkout's virtualenv and repository.
fn layout(app: &AppHandle) -> Result<Layout, String> {
    if let (Ok(python), Ok(root)) = (
        std::env::var("MODELANVIL_DESKTOP_PYTHON"),
        std::env::var("MODELANVIL_DESKTOP_APP"),
    ) {
        return Ok(Layout { python: python.into(), app: root.into() });
    }
    let resources = app
        .path()
        .resource_dir()
        .map_err(|e| format!("Could not find the app's resources: {e}"))?
        .join("backend");
    let python = if cfg!(windows) {
        resources.join("python").join("python.exe")
    } else {
        resources.join("python").join("bin").join("python3")
    };
    let layout = Layout { python, app: resources.join("app") };
    if !layout.python.is_file() || !layout.app.join("modelanvil").is_dir() {
        return Err(format!(
            "This build is missing its bundled backend in {}. Reinstall ModelAnvil.",
            resources.display()
        ));
    }
    Ok(layout)
}

fn open_log(path: &Path) -> Result<File, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Could not create {}: {e}", parent.display()))?;
    }
    // Keep one previous run for troubleshooting.
    if path.exists() {
        let _ = fs::rename(path, path.with_extension("previous.log"));
    }
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("Could not open {}: {e}", path.display()))
}

pub fn start(app: &AppHandle, on_stopped: impl FnOnce(PathBuf) + Send + 'static) -> Result<Ready, String> {
    let state = app.state::<BackendState>();
    let layout = layout(app)?;
    let data_dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("Could not find a data folder: {e}"))?;
    let log_path = app
        .path()
        .app_log_dir()
        .unwrap_or_else(|_| data_dir.join("logs"))
        .join("backend.log");
    *state.log_file.lock().unwrap() = Some(log_path.clone());
    let log = open_log(&log_path)?;

    let mut command = Command::new(&layout.python);
    command
        .arg("-s")
        .arg("-m")
        .arg("modelanvil.desktop")
        .arg("--data-dir")
        .arg(&data_dir)
        .current_dir(&layout.app)
        .env("PYTHONPATH", &layout.app)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(log.try_clone().map_err(|e| e.to_string())?);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("Could not start the backend ({}): {e}", layout.python.display()))?;
    let stdout = child.stdout.take().expect("stdout is piped");
    let stdin = child.stdin.take().expect("stdin is piped");
    *state.child.lock().unwrap() = Some((child, stdin));

    let (sender, receiver) = mpsc::channel::<Ready>();
    let thread_log_path = log_path.clone();
    std::thread::spawn(move || {
        let mut log = log;
        let mut started = false;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(payload) = line.strip_prefix(READY_PREFIX) {
                if let Ok(ready) = serde_json::from_str::<Ready>(payload) {
                    let _ = writeln!(log, "[desktop] backend ready at {}", ready.url);
                    let _ = sender.send(ready);
                    started = true;
                    continue;
                }
            }
            let _ = writeln!(log, "{line}");
        }
        // stdout closes when the backend exits. After a successful start that
        // is unexpected unless the app is quitting, which the callback checks.
        if started {
            let _ = writeln!(log, "[desktop] backend exited");
            on_stopped(thread_log_path);
        }
    });

    // The first start after an update may run long database migrations: give it much longer.
    let timeout = if crate::updater::first_start_after_update(app) { UPDATE_STARTUP_TIMEOUT } else { STARTUP_TIMEOUT };
    match receiver.recv_timeout(timeout) {
        Ok(ready) => {
            *state.ready.lock().unwrap() = Some(ready.clone());
            Ok(ready)
        }
        Err(error) => {
            state.stop();
            let reason = match error {
                mpsc::RecvTimeoutError::Timeout => "did not start in time",
                mpsc::RecvTimeoutError::Disconnected => "stopped while starting",
            };
            Err(format!("The ModelAnvil backend {reason}. Details are in {}", log_path.display()))
        }
    }
}
