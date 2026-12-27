//! Updates from signed GitHub releases, with a rollback if a new version fails to start.
//!
//! Release builds get an updater configuration (public key and endpoint) from
//! CI only when the repository has a public update key. Builds without one,
//! such as local and pull request builds, keep the tray item but it opens the
//! releases page instead, so nothing here needs a key to compile or run.
//!
//! The shell shares what it is doing with the backend through small JSON files
//! in `<data folder>/updates/` (see modelanvil/desktop_updates.py), so the web
//! app can show the update in the workspace and ask for the restart:
//!
//! - `state.json` (written here): idle, checking, downloading, ready, installing, error.
//! - `request.json` (written by the backend): "install" or "check"; polled and removed here.
//! - `pending.json` (written here just before installing): the version being left.
//! - `outcome.json` (written here on the first start after an update): updated or rolled back.
//!
//! Rollback: if the first start after an update fails, the shell restores the
//! database copy the backend took before migrating, installs the previous
//! release (its own signed update list), and skips the failed version.
//!
//! Changing the update key: a "bridge" release is signed with the old key and
//! carries the new one. `plugins.modelanvil.previousPubkeys` then holds the old
//! key. It is used only to go back to the release before the bridge, never to
//! accept an update. See "Changing the update key" in desktop/README.md.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;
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
const REQUEST_POLL: Duration = Duration::from_secs(2);
/// A restart request older than this was not meant for this run.
const REQUEST_TTL: u64 = 10 * 60;
/// How long after installing an update its first start still counts as "just updated".
const PENDING_TTL: u64 = 7 * 24 * 60 * 60;

#[derive(Serialize, Deserialize)]
struct Preferences {
    #[serde(default = "enabled")]
    automatic: bool,
    #[serde(default)]
    last_check: u64,
    /// A version that failed to start and was rolled back: never offered again.
    #[serde(default)]
    skipped: Option<String>,
}

fn enabled() -> bool {
    true
}

impl Default for Preferences {
    fn default() -> Self {
        Preferences { automatic: true, last_check: 0, skipped: None }
    }
}

/// Written just before an update is installed.
#[derive(Serialize, Deserialize, Clone)]
struct Pending {
    from: String,
    to: String,
    at: u64,
    /// The previous release's own update manifest, for a rollback.
    #[serde(default)]
    rollback_endpoint: Option<String>,
    #[serde(default)]
    notes: Option<String>,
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

/// The public key this build checks updates with.
fn public_key(app: &AppHandle) -> Option<String> {
    app.config().plugins.0.get("updater")?.get("pubkey")?.as_str().map(str::to_string)
}

/// Keys of earlier releases. They only open the way back, see `roll_back`.
fn previous_public_keys(app: &AppHandle) -> Vec<String> {
    let Some(keys) = app.config().plugins.0.get("modelanvil").and_then(|value| value.get("previousPubkeys")) else {
        return Vec::new();
    };
    keys.as_array().into_iter().flatten().filter_map(|key| key.as_str().map(str::to_string)).collect()
}

/// Register the updater plugin, but only for builds that can verify updates.
pub fn init(app: &AppHandle) -> tauri::Result<()> {
    app.manage(UpdateState::default());
    if configured(app) {
        app.plugin(tauri_plugin_updater::Builder::new().build())?;
    }
    Ok(())
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_secs()).unwrap_or(0)
}

fn current_version(app: &AppHandle) -> String {
    app.package_info().version.to_string()
}

// ---- files ---------------------------------------------------------------

fn preferences_path(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_config_dir().ok().map(|dir| dir.join("updates.json"))
}

/// The same folder the backend gets as --data-dir.
fn updates_dir(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_data_dir().ok().map(|dir| dir.join("updates"))
}

fn read_json<T: for<'de> Deserialize<'de>>(path: Option<PathBuf>) -> Option<T> {
    path.and_then(|path| std::fs::read(path).ok()).and_then(|bytes| serde_json::from_slice(&bytes).ok())
}

/// Write through a temporary file so the backend never reads half a file.
fn write_json<T: Serialize>(path: Option<PathBuf>, value: &T) {
    let Some(path) = path else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(bytes) = serde_json::to_vec_pretty(value) {
        let temporary = path.with_extension("json.tmp");
        if std::fs::write(&temporary, bytes).is_ok() {
            let _ = std::fs::rename(&temporary, &path);
        }
    }
}

fn file(app: &AppHandle, name: &str) -> Option<PathBuf> {
    updates_dir(app).map(|dir| dir.join(name))
}

fn load_preferences(app: &AppHandle) -> Preferences {
    read_json(preferences_path(app)).unwrap_or_default()
}

fn save_preferences(app: &AppHandle, preferences: &Preferences) {
    write_json(preferences_path(app), preferences);
}

/// Tell the web app what the updater is doing.
fn publish(app: &AppHandle, state: &str, version: Option<&str>, notes: Option<&str>, progress: Option<(u64, Option<u64>)>, error: Option<&str>) {
    let preferences = load_preferences(app);
    write_json(
        file(app, "state.json"),
        &json!({
            "state": state,
            "current": current_version(app),
            "version": version,
            "notes": notes,
            "downloaded": progress.map(|(done, _)| done),
            "total": progress.and_then(|(_, total)| total),
            "error": error,
            "checked_at": preferences.last_check,
            "automatic": preferences.automatic,
            "configured": configured(app),
            "public_key": public_key(app),
            "updated_at": now(),
        }),
    );
}

// ---- tray ----------------------------------------------------------------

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

/// Checks every few hours while automatic checks are on, and answers the
/// web app's "Restart now" and "Check now" buttons.
pub fn start_background_checks(app: AppHandle) {
    if !configured(&app) {
        publish(&app, "idle", None, None, None, None);
        return;
    }
    if app.state::<UpdateState>().ready.lock().unwrap().is_none() {
        publish(&app, "idle", None, None, None, None);
    }
    let requests = app.clone();
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(REQUEST_POLL).await;
            take_request(&requests);
        }
    });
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

#[derive(Deserialize)]
struct Request {
    action: String,
    #[serde(default)]
    at: u64,
}

fn take_request(app: &AppHandle) {
    let path = file(app, "request.json");
    let Some(request) = read_json::<Request>(path.clone()) else { return };
    if let Some(path) = path {
        let _ = std::fs::remove_file(path);
    }
    if now().saturating_sub(request.at) > REQUEST_TTL {
        return;
    }
    match request.action.as_str() {
        "install" => {
            let handle = app.clone();
            let _ = app.run_on_main_thread(move || install(&handle));
        }
        "check" => {
            let handle = app.clone();
            tauri::async_runtime::spawn(async move { check(handle, false).await });
        }
        _ => {}
    }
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

// ---- checking and downloading --------------------------------------------

/// `MODELANVIL_OFFLINE=1` stops every outside call, the same as in the backend this app starts.
fn offline() -> bool {
    std::env::var("MODELANVIL_OFFLINE").is_ok_and(|value| value == "1")
}

/// Check, and download the update in the background if there is one.
/// `interactive` checks (from the tray) also report "up to date" and errors.
async fn check(app: AppHandle, interactive: bool) {
    let state = app.state::<UpdateState>();
    if state.ready.lock().unwrap().is_some() || state.busy.swap(true, Ordering::SeqCst) {
        return;
    }
    if offline() {
        state.busy.store(false, Ordering::SeqCst);
        if interactive {
            message(
                &app,
                "ModelAnvil is offline",
                "Updates are not checked while MODELANVIL_OFFLINE=1 is set. Remove it and start ModelAnvil again to check.",
                MessageDialogKind::Info,
            );
        }
        return;
    }
    if interactive {
        set_label(&app, "Checking for updates…");
    }
    publish(&app, "checking", None, None, None, None);
    let result = find_and_download(&app).await;
    let mut preferences = load_preferences(&app);
    preferences.last_check = now();
    save_preferences(&app, &preferences);
    state.busy.store(false, Ordering::SeqCst);
    match result {
        Ok(Some((version, notes))) => {
            set_label(&app, &format!("Restart to update to {version}"));
            publish(&app, "ready", Some(&version), notes.as_deref(), None, None);
            // The workspace shows its own "Restart now" prompt (and the tray
            // item says so); a dialog only answers a check from the tray.
            if interactive {
                confirm_restart(&app);
            }
        }
        Ok(None) => {
            set_label(&app, CHECK_LABEL);
            publish(&app, "idle", None, None, None, None);
            if interactive {
                message(
                    &app,
                    "ModelAnvil is up to date",
                    &format!("You have the latest version, {}.", current_version(&app)),
                    MessageDialogKind::Info,
                );
            }
        }
        Err(error) => {
            eprintln!("[updates] check failed: {error}");
            set_label(&app, CHECK_LABEL);
            publish(&app, "error", None, None, None, Some(&error));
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

async fn find_and_download(app: &AppHandle) -> Result<Option<(String, Option<String>)>, String> {
    let skipped = load_preferences(app).skipped;
    let updater = app
        .updater_builder()
        .version_comparator(move |current, remote| {
            remote.version > current && skipped.as_deref() != Some(remote.version.to_string().as_str())
        })
        .build()
        .map_err(|error| error.to_string())?;
    let Some(update) = updater.check().await.map_err(|error| error.to_string())? else {
        return Ok(None);
    };
    let version = update.version.clone();
    let notes = update.body.clone();
    set_label(app, &format!("Downloading {version}…"));
    let bytes = download(app, &update).await?;
    *app.state::<UpdateState>().ready.lock().unwrap() = Some(Ready { update, bytes });
    Ok(Some((version, notes)))
}

/// Download with progress for the workspace. download() verifies the
/// signature against the bundled public key before returning the bytes.
async fn download(app: &AppHandle, update: &Update) -> Result<Vec<u8>, String> {
    let version = update.version.clone();
    let notes = update.body.clone();
    publish(app, "downloading", Some(&version), notes.as_deref(), Some((0, None)), None);
    let progress = app.clone();
    let mut done: u64 = 0;
    let mut last = Instant::now();
    update
        .download(
            move |chunk, total| {
                done += chunk as u64;
                if last.elapsed() >= Duration::from_millis(750) {
                    last = Instant::now();
                    publish(&progress, "downloading", Some(&version), notes.as_deref(), Some((done, total)), None);
                }
            },
            || {},
        )
        .await
        .map_err(|error| error.to_string())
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
             You can also restart later from the tray icon or the workspace."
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

// ---- installing -----------------------------------------------------------

/// The previous release's own manifest, so a rollback installs exactly that version.
fn rollback_endpoint(app: &AppHandle, version: &str) -> Option<String> {
    let endpoint = app
        .config()
        .plugins
        .0
        .get("updater")?
        .get("endpoints")?
        .as_array()?
        .first()?
        .as_str()?
        .to_string();
    endpoint
        .contains("/releases/latest/download/")
        .then(|| endpoint.replace("/releases/latest/download/", &format!("/releases/download/v{version}/")))
}

/// Stop the backend so its files are free, install, and start the new version.
fn install(app: &AppHandle) {
    let Some(ready) = app.state::<UpdateState>().ready.lock().unwrap().take() else {
        return;
    };
    let from = current_version(app);
    let to = ready.update.version.clone();
    publish(app, "installing", Some(&to), ready.update.body.as_deref(), None, None);
    write_json(
        file(app, "pending.json"),
        &Pending {
            from: from.clone(),
            to: to.clone(),
            at: now(),
            rollback_endpoint: rollback_endpoint(app, &from),
            notes: ready.update.body.clone(),
        },
    );
    crate::QUITTING.store(true, Ordering::SeqCst);
    app.state::<BackendState>().stop();
    // On Windows install() hands over to the installer, which exits this
    // process and starts the new version when it is done.
    match ready.update.install(&ready.bytes) {
        Ok(()) => app.restart(),
        Err(error) => {
            if let Some(path) = file(app, "pending.json") {
                let _ = std::fs::remove_file(path);
            }
            crate::QUITTING.store(false, Ordering::SeqCst);
            set_label(app, CHECK_LABEL);
            publish(app, "error", Some(&to), None, None, Some(&error.to_string()));
            message(
                app,
                "The update could not be installed",
                &format!("{error}\n\nModelAnvil will keep running the current version."),
                MessageDialogKind::Error,
            );
            crate::restart_backend(app);
        }
    }
}

// ---- after an update: confirm it, or roll back ----------------------------

/// The update this run is the first start of, if any.
fn pending_for_this_version(app: &AppHandle) -> Option<Pending> {
    let pending: Pending = read_json(file(app, "pending.json"))?;
    (pending.to == current_version(app) && now().saturating_sub(pending.at) < PENDING_TTL).then_some(pending)
}

/// Whether this run is the first start of a freshly installed update.
pub fn first_start_after_update(app: &AppHandle) -> bool {
    configured(app) && pending_for_this_version(app).is_some()
}

/// The backend started: the update worked.
pub fn backend_started(app: &AppHandle) {
    let Some(pending) = pending_for_this_version(app) else { return };
    write_json(
        file(app, "outcome.json"),
        &json!({"result": "updated", "version": pending.to, "from": pending.from, "notes": pending.notes, "at": now()}),
    );
    if let Some(path) = file(app, "pending.json") {
        let _ = std::fs::remove_file(path);
    }
}

/// True when a failed start was the first after an update, so the shell is
/// going back to the previous version instead of showing the error.
pub fn backend_failed(app: &AppHandle, reason: &str) -> bool {
    if !configured(app) {
        return false;
    }
    let Some(pending) = pending_for_this_version(app) else { return false };
    // Running out of time (a long migration, a busy computer) is not proof the new version is broken:
    // show the error and keep pending.json, so the next start confirms the update or rolls it back.
    if reason.contains("did not start in time") {
        return false;
    }
    let mut preferences = load_preferences(app);
    preferences.skipped = Some(pending.to.clone());
    save_preferences(app, &preferences);
    let handle = app.clone();
    let reason = reason.to_string();
    tauri::async_runtime::spawn(async move {
        if let Err(error) = roll_back(&handle, &pending, &reason).await {
            eprintln!("[updates] rollback failed: {error}");
            write_json(
                file(&handle, "outcome.json"),
                &json!({"result": "rollback_failed", "version": pending.to, "failed_version": pending.to,
                        "from": pending.from, "reason": error, "at": now()}),
            );
            let detail = format!(
                "{reason}\n\nGoing back to {} did not work either ({error}). Install {} from {RELEASES_URL}; your data is kept.",
                pending.from, pending.from
            );
            let main = handle.clone();
            let _ = handle.run_on_main_thread(move || {
                crate::show_startup_error(&main, "ModelAnvil could not start after updating", &detail)
            });
        }
    });
    true
}

/// Put back the database copy the backend took before migrating, when it was
/// taken for this update, so the previous version can read it again.
fn restore_database(app: &AppHandle, pending: &Pending) -> Result<(), String> {
    #[derive(Deserialize)]
    struct Snapshot {
        to: String,
    }
    let data = app.path().app_data_dir().map_err(|error| error.to_string())?;
    let folder = data.join("updates").join("rollback");
    let snapshot = read_json::<Snapshot>(Some(folder.join("snapshot.json")));
    let usable = snapshot.is_some_and(|snapshot| snapshot.to == pending.to) && folder.join("modelanvil.db").is_file();
    if !usable {
        // No copy from before this update. That is fine only if the new version never migrated the database.
        let migrated = std::fs::read_to_string(data.join("updates").join("db-version"))
            .map(|version| version.trim() == pending.to)
            .unwrap_or(false);
        return if migrated {
            Err(format!("the database was already upgraded for {} and no copy from before the update was saved", pending.to))
        } else {
            Ok(())
        };
    }
    let database = data.join("modelanvil.db");
    // Keep the newer database too (with its write-ahead log), in case it is needed to recover something.
    if database.is_file() {
        let _ = std::fs::copy(&database, folder.join(format!("modelanvil-{}.db", pending.to)));
    }
    for suffix in ["-wal", "-shm"] {
        let live = data.join(format!("modelanvil.db{suffix}"));
        if live.is_file() {
            let _ = std::fs::copy(&live, folder.join(format!("modelanvil-{}.db{suffix}", pending.to)));
        }
        let _ = std::fs::remove_file(live);
    }
    std::fs::copy(folder.join("modelanvil.db"), &database).map_err(|error| format!("could not restore the database: {error}"))?;
    let _ = std::fs::write(data.join("updates").join("db-version"), &pending.from);
    Ok(())
}

/// Where the previous release's update list can be. Lists are named after the key they are for; releases
/// up to 0.2.1 only have latest.json, and older desktop releases were tagged desktop-vX.Y.Z.
fn rollback_endpoints(endpoint: &str) -> Result<Vec<url::Url>, String> {
    let folder = endpoint.rsplit_once('/').map(|(folder, _)| folder).unwrap_or(endpoint);
    let mut endpoints: Vec<url::Url> = Vec::new();
    for address in [endpoint.to_string(), format!("{folder}/latest.json")] {
        for candidate in [address.clone(), address.replace("/releases/download/v", "/releases/download/desktop-v")] {
            let parsed = candidate.parse::<url::Url>().map_err(|_| "the previous release's address is not valid".to_string())?;
            if !endpoints.contains(&parsed) {
                endpoints.push(parsed);
            }
        }
    }
    Ok(endpoints)
}

async fn roll_back(app: &AppHandle, pending: &Pending, reason: &str) -> Result<(), String> {
    crate::show_startup_status(
        app,
        &format!("ModelAnvil {} didn't start", pending.to),
        &format!("Going back to {}. Your projects and models are kept.", pending.from),
    );
    if offline() {
        return Err(format!(
            "release {} has to be downloaded, and MODELANVIL_OFFLINE=1 is set. Remove it and start ModelAnvil again",
            pending.from
        ));
    }
    let endpoint = pending.rollback_endpoint.clone().ok_or("this build does not know where the previous release is")?;
    let endpoints = rollback_endpoints(&endpoint)?;
    let mut keys: Vec<String> = public_key(app).into_iter().collect();
    keys.extend(previous_public_keys(app));
    let mut refused = None;
    let mut found = None;
    for key in keys {
        let target = pending.from.clone();
        let updater = app
            .updater_builder()
            .pubkey(key)
            .endpoints(endpoints.clone())
            .map_err(|error| error.to_string())?
            .version_comparator(move |_current, remote| remote.version.to_string() == target)
            .build()
            .map_err(|error| error.to_string())?;
        let update = updater
            .check()
            .await
            .map_err(|error| error.to_string())?
            .ok_or_else(|| format!("release {} is not available", pending.from))?;
        match update.download(|_, _| {}, || {}).await {
            Ok(bytes) => {
                found = Some((update, bytes));
                break;
            }
            // Signed with another key than this one: try the next.
            Err(tauri_plugin_updater::Error::Minisign(_)) => refused = Some(pending.from.clone()),
            Err(error) => return Err(error.to_string()),
        }
    }
    let Some((update, bytes)) = found else {
        // Nothing here can install the old release, so the person has to. Give them the database it can read;
        // if this version is opened again instead, it brings that database up to date again.
        restore_database(app, pending)?;
        return Err(match refused {
            Some(version) => format!("release {version} is signed with an older key that this version does not accept"),
            None => "this build has no update key".to_string(),
        });
    };
    restore_database(app, pending)?;
    // Only now, with the old release downloaded and the database restored: a failure before this
    // keeps pending.json so the next start tries the rollback again (for example once back online).
    if let Some(path) = file(app, "pending.json") {
        let _ = std::fs::remove_file(path);
    }
    write_json(
        file(app, "outcome.json"),
        &json!({"result": "rolled_back", "version": pending.from, "failed_version": pending.to,
                "reason": reason, "at": now()}),
    );
    crate::QUITTING.store(true, Ordering::SeqCst);
    app.state::<BackendState>().stop();
    match update.install(&bytes) {
        Ok(()) => app.restart(),
        Err(error) => {
            crate::QUITTING.store(false, Ordering::SeqCst);
            Err(error.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::rollback_endpoints;

    #[test]
    fn a_rollback_looks_for_the_keys_own_list_and_then_the_first_one() {
        let base = "https://github.com/o/r/releases/download";
        let found: Vec<String> =
            rollback_endpoints(&format!("{base}/v0.2.1/latest-AB.json")).unwrap().iter().map(|url| url.to_string()).collect();
        assert_eq!(
            found,
            [
                format!("{base}/v0.2.1/latest-AB.json"),
                format!("{base}/desktop-v0.2.1/latest-AB.json"),
                format!("{base}/v0.2.1/latest.json"),
                format!("{base}/desktop-v0.2.1/latest.json"),
            ]
        );
        assert_eq!(rollback_endpoints(&format!("{base}/v0.2.1/latest.json")).unwrap().len(), 2);
        assert!(rollback_endpoints("not an address").is_err());
    }
}
