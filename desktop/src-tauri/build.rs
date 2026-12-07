fn main() {
    // Bundled as a resource. prepare_backend.py fills it; development builds use
    // MODELANVIL_DESKTOP_PYTHON / MODELANVIL_DESKTOP_APP and can leave it empty.
    std::fs::create_dir_all("../build/backend").expect("create desktop/build/backend");
    tauri_build::build()
}
