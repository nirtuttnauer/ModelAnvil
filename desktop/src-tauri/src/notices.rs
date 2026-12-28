//! System notifications for model builds that ended or wait for someone.
//!
//! The backend writes one small file per notice in `<data folder>/notices/`
//! (see modelanvil/builds/notices.py). The shell removes the file and then
//! shows it, so a notice appears once, also when it was written while the app
//! was closing. The web page needs no permission for this: it never talks to
//! the shell. A system that refuses notifications changes nothing else.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use tauri::{AppHandle, Manager};
use tauri_plugin_notification::NotificationExt;

use crate::{js_string, show_main};

const POLL: Duration = Duration::from_secs(2);
/// The action the plugin reports for a click on the notification itself.
const CLICK: &str = "tap";
const OPEN: &str = "open";

#[derive(Deserialize, Debug, PartialEq)]
struct Notice {
    title: String,
    body: String,
    /// The address inside the web app, such as `#training?tab=configure&build=<id>`.
    open: String,
}

/// Notices waiting in the folder, oldest name first. Each file is gone before its notice is returned.
fn take(folder: &Path) -> Vec<Notice> {
    let Ok(entries) = std::fs::read_dir(folder) else { return Vec::new() };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
            name.starts_with("build-") && name.ends_with(".json")
        })
        .collect();
    paths.sort();
    let mut notices = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(&path);
        // A file that cannot be removed would be shown again and again, so it is not shown at all.
        if std::fs::remove_file(&path).is_err() {
            continue;
        }
        if let Some(notice) = text.ok().and_then(|text| serde_json::from_str::<Notice>(&text).ok()) {
            notices.push(notice);
        }
    }
    notices
}

/// Bring the window forward, also from the tray, on the build the notice was about.
fn open_build(app: &AppHandle, address: &str) {
    if !address.starts_with('#') {
        return;
    }
    let (handle, address) = (app.clone(), address.to_string());
    let _ = app.run_on_main_thread(move || {
        show_main(&handle);
        if let Some(window) = handle.get_webview_window("main") {
            let _ = window.eval(format!("window.location.hash = {};", js_string(&address)));
        }
    });
}

/// Show notices as they arrive, for as long as the app runs.
pub fn start(app: AppHandle) {
    let handle = app.clone();
    let _ = app.notification().on_action(move |performed| {
        if performed.action_id() != CLICK {
            return;
        }
        let address = performed.notification().and_then(|notification| notification.extra().get(OPEN)).and_then(|value| value.as_str());
        if let Some(address) = address {
            open_build(&handle, address);
        }
    });
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(POLL).await;
            let Ok(data) = app.path().app_data_dir() else { continue };
            for notice in take(&data.join("notices")) {
                let shown = app.notification().builder().title(notice.title).body(notice.body).extra(OPEN, notice.open).show();
                if let Err(error) = shown {
                    eprintln!("A notification could not be shown: {error}");
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_notice_is_taken_once_and_other_files_stay() {
        let folder = std::env::temp_dir().join(format!("modelanvil-notices-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let notice = r##"{"title": "support-tickets", "body": "Finished.", "open": "#training?tab=configure&build=1"}"##;
        std::fs::write(folder.join("build-1-completed.json"), notice).unwrap();
        std::fs::write(folder.join("build-2-failed.json"), "not json").unwrap();
        std::fs::write(folder.join("build-3-failed.tmp"), notice).unwrap();
        std::fs::write(folder.join("settings.json"), r#"{"enabled": true}"#).unwrap();
        let taken = take(&folder);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].title, "support-tickets");
        assert_eq!(taken[0].open, "#training?tab=configure&build=1");
        assert!(take(&folder).is_empty());
        assert!(folder.join("settings.json").exists() && folder.join("build-3-failed.tmp").exists());
        assert!(!folder.join("build-2-failed.json").exists());
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(take(&folder).is_empty());
    }
}
