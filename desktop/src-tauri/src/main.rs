// Release builds on Windows run without a console window.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod notices;
mod updater;
mod workspace;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use backend::{BackendState, Ready};
use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt};
use tauri_plugin_opener::OpenerExt;

/// Passed by the login item, so a start at login goes straight to the tray.
const HIDDEN_FLAG: &str = "--hidden";
pub(crate) static QUITTING: AtomicBool = AtomicBool::new(false);

pub(crate) fn js_string(value: &str) -> String {
    serde_json::to_string(value).expect("strings serialize")
}

/// Show a status or error on the splash window.
fn splash_status(app: &AppHandle, status: &str, detail: &str, error: bool) {
    if let Some(splash) = app.get_webview_window("splash") {
        let script = format!(
            "document.body.dataset.state = {state};\
             document.getElementById('status').textContent = {status};\
             document.getElementById('detail').textContent = {detail};",
            state = js_string(if error { "error" } else { "starting" }),
            status = js_string(status),
            detail = js_string(detail),
        );
        let _ = splash.eval(&script);
        let _ = splash.show();
        let _ = splash.set_focus();
    }
}

/// Progress on the splash window, for example while going back to a previous version.
pub(crate) fn show_startup_status(app: &AppHandle, status: &str, detail: &str) {
    let (handle, status, detail) = (app.clone(), status.to_string(), detail.to_string());
    let _ = app.run_on_main_thread(move || splash_status(&handle, &status, &detail, false));
}

pub(crate) fn show_startup_error(app: &AppHandle, status: &str, detail: &str) {
    splash_status(app, status, detail, true);
}

pub(crate) fn show_main(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    } else if let Some(splash) = app.get_webview_window("splash") {
        let _ = splash.show();
        let _ = splash.set_focus();
    }
}

/// Signs the web app in with the per-install key before its own scripts run.
/// A token the person entered themselves (another workspace) is left alone.
fn sign_in_script(origin: &str, token: &str) -> String {
    format!(
        "(function () {{\
           if (window.location.origin !== {origin}) return;\
           try {{\
             var current = localStorage.getItem('modelanvil_token');\
             var previous = localStorage.getItem('modelanvil_desktop_token');\
             if (!current || current === previous) localStorage.setItem('modelanvil_token', {token});\
             localStorage.setItem('modelanvil_desktop_token', {token});\
           }} catch (error) {{}}\
         }})();",
        origin = js_string(origin),
        token = js_string(token),
    )
}

fn open_main_window(app: &AppHandle, ready: &Ready, visible: bool) -> tauri::Result<()> {
    let url: url::Url = ready.url.parse().expect("the backend reports a valid URL");
    let origin = url.origin().ascii_serialization();
    let navigation_handle = app.clone();
    let navigation_origin = origin.clone();
    let popup_handle = app.clone();
    let window = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
        .title("ModelAnvil")
        .inner_size(1360.0, 880.0)
        .min_inner_size(960.0, 640.0)
        .center()
        .visible(visible)
        .initialization_script(&sign_in_script(&origin, &ready.token))
        // Links that leave the local workspace open in the default browser.
        .on_navigation(move |target| {
            if target.origin().ascii_serialization() == navigation_origin
                || !matches!(target.scheme(), "http" | "https")
            {
                return true;
            }
            let _ = navigation_handle.opener().open_url(target.as_str(), None::<&str>);
            false
        })
        // target="_blank" links and window.open() go to the default browser too.
        .on_new_window(move |target, _features| {
            if matches!(target.scheme(), "http" | "https") {
                let _ = popup_handle.opener().open_url(target.as_str(), None::<&str>);
            }
            NewWindowResponse::Deny
        })
        .build()?;
    if visible {
        let _ = window.set_focus();
    }
    Ok(())
}

fn backend_stopped(app: &AppHandle, log: PathBuf) {
    if QUITTING.load(Ordering::SeqCst) {
        return;
    }
    let app_for_main = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(window) = app_for_main.get_webview_window("main") {
            let _ = window.hide();
        }
        splash_status(
            &app_for_main,
            "ModelAnvil stopped unexpectedly",
            &format!("Quit from the tray icon and open it again. Details are in {}", log.display()),
            true,
        );
    });
}

fn start_backend(app: AppHandle, visible: bool) {
    std::thread::spawn(move || {
        let stopped_handle = app.clone();
        let result = backend::start(&app, move |log| backend_stopped(&stopped_handle, log));
        let handle = app.clone();
        let _ = app.run_on_main_thread(move || match result {
            Ok(ready) => {
                updater::backend_started(&handle);
                match open_main_window(&handle, &ready, visible) {
                    Ok(()) => {
                        if let Some(splash) = handle.get_webview_window("splash") {
                            let _ = splash.hide();
                        }
                    }
                    Err(error) => splash_status(&handle, "Could not open the workspace", &error.to_string(), true),
                }
            }
            // The first start after an update goes back to the previous version instead.
            Err(message) => {
                if !updater::backend_failed(&handle, &message) {
                    splash_status(&handle, "ModelAnvil could not start", &message, true);
                }
            }
        });
    });
}

/// Start a fresh backend and workspace window, after an update failed to install.
pub(crate) fn restart_backend(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.destroy();
    }
    splash_status(app, "Starting your workspace…", "", false);
    start_backend(app.clone(), true);
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let open = MenuItem::with_id(app, "open", "Open ModelAnvil", true, None::<&str>)?;
    let autostart_enabled = app.autolaunch().is_enabled().unwrap_or(false);
    let autostart = CheckMenuItem::with_id(app, "autostart", "Start at login", true, autostart_enabled, None::<&str>)?;
    let data = MenuItem::with_id(app, "data", "Show data folder", true, None::<&str>)?;
    let logs = MenuItem::with_id(app, "logs", "Show logs", true, None::<&str>)?;
    let check_updates = MenuItem::with_id(app, "check_updates", updater::CHECK_LABEL, true, None::<&str>)?;
    let auto_updates = CheckMenuItem::with_id(
        app,
        "auto_updates",
        "Check for updates automatically",
        updater::configured(app),
        updater::automatic(app),
        None::<&str>,
    )?;
    updater::attach_menu_item(app, check_updates.clone());
    let quit = MenuItem::with_id(app, "quit", "Quit ModelAnvil", true, None::<&str>)?;
    let menu = Menu::with_items(
        app,
        &[
            &open,
            &PredefinedMenuItem::separator(app)?,
            &autostart,
            &data,
            &logs,
            &PredefinedMenuItem::separator(app)?,
            &check_updates,
            &auto_updates,
            &PredefinedMenuItem::separator(app)?,
            &quit,
        ],
    )?;
    let autostart_item = autostart.clone();
    let auto_updates_item = auto_updates.clone();
    TrayIconBuilder::with_id("main")
        .icon(app.default_window_icon().cloned().expect("bundle icon is configured"))
        .tooltip("ModelAnvil")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(move |app, event| match event.id().as_ref() {
            "open" => show_main(app),
            "autostart" => {
                let launcher = app.autolaunch();
                let enable = !launcher.is_enabled().unwrap_or(false);
                let _ = if enable { launcher.enable() } else { launcher.disable() };
                let _ = autostart_item.set_checked(launcher.is_enabled().unwrap_or(enable));
            }
            "data" => {
                if let Ok(dir) = app.path().app_data_dir() {
                    let _ = app.opener().open_path(dir.to_string_lossy(), None::<&str>);
                }
            }
            "logs" => {
                let state = app.state::<BackendState>();
                let log = state.log_file.lock().unwrap().clone();
                if let Some(log) = log {
                    let _ = app.opener().reveal_item_in_dir(log);
                }
            }
            "check_updates" => updater::menu_clicked(app),
            "auto_updates" => updater::toggle_automatic(app, &auto_updates_item),
            "quit" => {
                QUITTING.store(true, Ordering::SeqCst);
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                show_main(tray.app_handle());
            }
        })
        .build(app)?;
    Ok(())
}

fn main() {
    let app = tauri::Builder::default()
        // A second launch focuses the running app instead of starting another backend.
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| show_main(app)))
        .plugin(tauri_plugin_autostart::init(MacosLauncher::LaunchAgent, Some(vec![HIDDEN_FLAG])))
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .manage(BackendState::default())
        .setup(|app| {
            let visible = !std::env::args().any(|arg| arg == HIDDEN_FLAG);
            updater::init(app.handle())?;
            build_tray(app.handle())?;
            if visible {
                splash_status(app.handle(), "Starting your workspace…", "", false);
            }
            start_backend(app.handle().clone(), visible);
            updater::start_background_checks(app.handle().clone());
            notices::start(app.handle().clone());
            workspace::start(app.handle().clone());
            Ok(())
        })
        .on_window_event(|window, event| {
            // Closing the workspace keeps it running in the tray, so training continues.
            if let WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == "main" && !QUITTING.load(Ordering::SeqCst) {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building ModelAnvil");

    app.run(|app, event| match event {
        RunEvent::Exit => {
            QUITTING.store(true, Ordering::SeqCst);
            app.state::<BackendState>().stop();
        }
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { .. } => show_main(app),
        _ => {}
    });
}
