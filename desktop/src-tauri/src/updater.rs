//! Updates from signed GitHub releases.
//!
//! Release builds get an updater configuration (public key and endpoint) from
//! CI only when the repository has an update signing key. Builds without one,
//! such as local and pull request builds, keep the tray item but it opens the
//! releases page instead, so nothing here needs a key to compile or run.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::menu::{CheckMenuItem, MenuItem};
use tauri::{AppHandle, Manager, Wry};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_updater::{Update, UpdaterExt};

use crate::backend::BackendState;

pub const CHECK_LABEL: &str = "Check for updates…";
const RELEASES_URL: &str = "https://github.com/nirtuttnauer/ModelAnvil/releases";
/// Leave the first minutes after launch to the backend and the person.
const FIRST_CHECK_DELAY: Duration = Duration::from_secs(90);
const CHECK_INTERVAL: Duration = Duration::from_secs(6 * 60 * 60);

#[derive(Serialize, Deserialize)]
struct Preferences {
    #[serde(default = "enabled")]
    automatic: bool,
    #[serde(default)]
    last_check: u64,
}

fn enabled() -> bool {
    true
}

/// An update that has been downloaded and verified, waiting for a restart.
struct Ready {
    update: Update,
    bytes: Vec<u8>,
}

#[derive(Default)]
pub struct UpdateState {
    ready: Mutex<Option<Ready>>,
    busy: AtomicBool,
    item: Mutex<Option<MenuItem<Wry>>>,
}

/// True when this build was given an updater public key and endpoint.
pub fn configured(app: &AppHandle) -> bool {
    app.config().plugins.0.get("updater").is_some_and(|value| value.get("pubkey").is_some())
}

/// Register the updater plugin, but only for builds that can verify updates.
pub fn init(app: &AppHandle) -> tauri::Result<()> {
    app.manage(UpdateState::default());
    if configured(app) {
        app.plugin(tauri_plugin_updater::Builder::new().build())?;
    }
    Ok(())
}

fn preferences_path(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_config_dir().ok().map(|dir| dir.join("updates.json"))
}

fn load_preferences(app: &AppHandle) -> Preferences {
    preferences_path(app)
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or(Preferences { automatic: true, last_check: 0 })
}

fn save_preferences(app: &AppHandle, preferences: &Preferences) {
    if let Some(path) = preferences_path(app) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(preferences) {
            let _ = std::fs::write(path, bytes);
        }
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_secs()).unwrap_or(0)
}

pub fn automatic(app: &AppHandle) -> bool {
    configured(app) && load_preferences(app).automatic
}

/// The tray's "check automatically" item toggles this.
pub fn toggle_automatic(app: &AppHandle, item: &CheckMenuItem<Wry>) {
    let mut preferences = load_preferences(app);
    preferences.automatic = !preferences.automatic;
    save_preferences(app, &preferences);
    let _ = item.set_checked(preferences.automatic);
}

/// Remember the tray item so its label can say when an update is ready.
pub fn attach_menu_item(app: &AppHandle, item: MenuItem<Wry>) {
    *app.state::<UpdateState>().item.lock().unwrap() = Some(item);
}

fn set_label(app: &AppHandle, label: &str) {
    if let Some(item) = app.state::<UpdateState>().item.lock().unwrap().as_ref() {
        let _ = item.set_text(label);
    }
}

fn message(app: &AppHandle, title: &str, text: &str, kind: MessageDialogKind) {
    app.dialog().message(text).title(title).kind(kind).buttons(MessageDialogButtons::Ok).show(|_| {});
}

/// Checks every few hours while automatic checks are on.
pub fn start_background_checks(app: AppHandle) {
    if !configured(&app) {
        return;
    }
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(FIRST_CHECK_DELAY).await;
        loop {
            let preferences = load_preferences(&app);
            let due = now().saturating_sub(preferences.last_check) >= CHECK_INTERVAL.as_secs();
            if preferences.automatic && due {
                check(app.clone(), false).await;
            }
            tokio::time::sleep(Duration::from_secs(15 * 60)).await;
        }
    });
}

/// The tray item: install a downloaded update, or check now.
pub fn menu_clicked(app: &AppHandle) {
    if !configured(app) {
        let _ = app.opener().open_url(RELEASES_URL, None::<&str>);
        return;
    }
    if app.state::<UpdateState>().ready.lock().unwrap().is_some() {
        confirm_restart(app);
        return;
    }
    let app = app.clone();
    tauri::async_runtime::spawn(async move { check(app, true).await });
}

/// Check, and download the update in the background if there is one.
/// `interactive` checks also report "up to date" and errors.
async fn check(app: AppHandle, interactive: bool) {
    let state = app.state::<UpdateState>();
    if state.busy.swap(true, Ordering::SeqCst) {
        return;
    }
    if interactive {
        set_label(&app, "Checking for updates…");
    }
    let result = find_and_download(&app).await;
    let mut preferences = load_preferences(&app);
    preferences.last_check = now();
    save_preferences(&app, &preferences);
    state.busy.store(false, Ordering::SeqCst);
    match result {
        Ok(Some(version)) => {
            set_label(&app, &format!("Restart to update to {version}"));
            confirm_restart(&app);
        }
        Ok(None) => {
            set_label(&app, CHECK_LABEL);
            if interactive {
                let current = app.package_info().version.to_string();
                message(
                    &app,
                    "ModelAnvil is up to date",
                    &format!("You have the latest version, {current}."),
                    MessageDialogKind::Info,
                );
            }
        }
        Err(error) => {
            eprintln!("[updates] check failed: {error}");
            set_label(&app, CHECK_LABEL);
            if interactive {
                message(
                    &app,
                    "Could not check for updates",
                    &format!("{error}\n\nYou can download the latest version from {RELEASES_URL}."),
                    MessageDialogKind::Warning,
                );
            }
        }
    }
}

async fn find_and_download(app: &AppHandle) -> Result<Option<String>, String> {
    let updater = app.updater().map_err(|error| error.to_string())?;
    let Some(update) = updater.check().await.map_err(|error| error.to_string())? else {
        return Ok(None);
    };
    let version = update.version.clone();
    set_label(app, &format!("Downloading {version}…"));
    // download() verifies the signature against the bundled public key.
    let bytes = update.download(|_, _| {}, || {}).await.map_err(|error| error.to_string())?;
    *app.state::<UpdateState>().ready.lock().unwrap() = Some(Ready { update, bytes });
    Ok(Some(version))
}

fn confirm_restart(app: &AppHandle) {
    let version = match app.state::<UpdateState>().ready.lock().unwrap().as_ref() {
        Some(ready) => ready.update.version.clone(),
        None => return,
    };
    let handle = app.clone();
    app.dialog()
        .message(format!(
            "ModelAnvil {version} is downloaded and ready. Restarting stops any training that is running; \
             your projects, models and settings stay as they are.\n\n\
             You can also restart later from the tray icon."
        ))
        .title("Update ready")
        .kind(MessageDialogKind::Info)
        .buttons(MessageDialogButtons::OkCancelCustom("Restart now".into(), "Later".into()))
        .show(move |restart| {
            if restart {
                install(&handle);
            }
        });
}

/// Stop the backend so its files are free, install, and start the new version.
fn install(app: &AppHandle) {
    let Some(ready) = app.state::<UpdateState>().ready.lock().unwrap().take() else {
        return;
    };
    crate::QUITTING.store(true, Ordering::SeqCst);
    app.state::<BackendState>().stop();
    // On Windows install() hands over to the installer, which exits this
    // process and starts the new version when it is done.
    match ready.update.install(&ready.bytes) {
        Ok(()) => app.restart(),
        Err(error) => {
            crate::QUITTING.store(false, Ordering::SeqCst);
            set_label(app, CHECK_LABEL);
            message(
                app,
                "The update could not be installed",
                &format!("{error}\n\nModelAnvil will keep running the current version. Open it again from the tray icon."),
                MessageDialogKind::Error,
            );
            crate::restart_backend(app);
        }
    }
}
