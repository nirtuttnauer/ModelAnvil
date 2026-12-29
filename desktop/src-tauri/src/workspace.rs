//! What the workspace asks the computer for: a folder for backups or model files, and a fresh start.
//!
//! The web app has no access to this shell. It asks the backend, and the backend leaves a small file in
//! `<data folder>/backups/` (see modelanvil/desktop_backups.py):
//!
//! - `request.json` (written by the backend): `choose` or `restart`; polled and removed here.
//! - `choice.json` (written here): the folder the person picked for one `choose`, or no path when they cancelled.
//!
//! So a folder is only ever used after a person picked it in the computer's own window.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::json;
use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::DialogExt;

use crate::backend::BackendState;

const POLL: Duration = Duration::from_millis(500);
/// A request older than this was left by an earlier run.
const REQUEST_TTL: u64 = 60;

#[derive(Deserialize)]
struct Request {
    action: String,
    #[serde(default)]
    id: String,
    #[serde(default)]
    purpose: String,
    #[serde(default)]
    at: u64,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_secs()).unwrap_or(0)
}

/// Take the request, if there is a fresh one. It is removed either way, so it is answered once.
fn take(folder: &Path, now: u64) -> Option<Request> {
    let path = folder.join("request.json");
    let bytes = std::fs::read(&path).ok()?;
    let _ = std::fs::remove_file(&path);
    let request: Request = serde_json::from_slice(&bytes).ok()?;
    (now.saturating_sub(request.at) <= REQUEST_TTL).then_some(request)
}

/// Written through a temporary file, so the backend never reads half of it.
fn answer(folder: &Path, id: &str, path: Option<PathBuf>) {
    let value = json!({"id": id, "path": path.map(|path| path.to_string_lossy().into_owned())});
    let temporary = folder.join("choice.json.tmp");
    if std::fs::write(&temporary, value.to_string()).is_ok() {
        let _ = std::fs::rename(&temporary, folder.join("choice.json"));
    }
}

fn choose(app: &AppHandle, folder: PathBuf, request: Request) {
    let title = match request.purpose.as_str() {
        "restore" => "Choose the folder with your backups",
        "files" => "Choose where to keep your model files",
        _ => "Choose where to keep your backups",
    };
    let mut dialog = app.dialog().file().set_title(title).set_can_create_directories(true);
    if let Some(window) = app.get_webview_window("main") {
        dialog = dialog.set_parent(&window);
    }
    dialog.pick_folder(move |picked| answer(&folder, &request.id, picked.and_then(|path| path.into_path().ok())));
}

/// Stop the backend and start it again: at its start it switches to a restored workspace or to moved model files.
fn restart(app: &AppHandle) {
    crate::show_startup_status(app, "Restarting ModelAnvil…", "");
    let app = app.clone();
    std::thread::spawn(move || {
        crate::QUITTING.store(true, Ordering::SeqCst);
        app.state::<BackendState>().stop();
        // The thread that reads the backend's output notices the end a moment later. It must not take it for a crash.
        std::thread::sleep(Duration::from_millis(500));
        crate::QUITTING.store(false, Ordering::SeqCst);
        let handle = app.clone();
        let _ = app.run_on_main_thread(move || crate::restart_backend(&handle));
    });
}

pub fn start(app: AppHandle) {
    let Ok(folder) = app.path().app_data_dir().map(|dir| dir.join("backups")) else { return };
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(POLL).await;
            let Some(request) = take(&folder, now()) else { continue };
            let (handle, folder) = (app.clone(), folder.clone());
            let _ = app.run_on_main_thread(move || match request.action.as_str() {
                "choose" => choose(&handle, folder, request),
                "restart" => restart(&handle),
                _ => {}
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("modelanvil-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_request_is_taken_once_and_not_when_it_is_old() {
        let folder = folder("requests");
        let path = folder.join("request.json");
        assert!(take(&folder, 1000).is_none());
        std::fs::write(&path, r#"{"action": "choose", "id": "a1", "purpose": "backup", "at": 990}"#).unwrap();
        let request = take(&folder, 1000).unwrap();
        assert_eq!((request.action.as_str(), request.id.as_str()), ("choose", "a1"));
        assert!(take(&folder, 1000).is_none());
        for text in [r#"{"action": "restart", "at": 100}"#, "{half"] {
            std::fs::write(&path, text).unwrap();
            assert!(take(&folder, 1000).is_none());
            assert!(!path.exists());
        }
    }

    #[test]
    fn the_answer_names_the_question_and_says_when_nothing_was_picked() {
        let folder = folder("answers");
        for (path, expected) in [(Some(PathBuf::from("/Volumes/Drive")), r#"{"id":"a1","path":"/Volumes/Drive"}"#), (None, r#"{"id":"a1","path":null}"#)] {
            answer(&folder, "a1", path);
            assert_eq!(std::fs::read_to_string(folder.join("choice.json")).unwrap(), expected);
        }
    }
}
