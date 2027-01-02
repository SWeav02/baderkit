use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Manager, State};

#[derive(Clone, Serialize, Deserialize)]
struct ServerConfig {
    host: String,
    port: u16,
    token: String,
    url: String,
}

struct SidecarState {
    config: ServerConfig,
    child: Mutex<Option<Child>>,
}

#[tauri::command]
fn get_server_config(state: State<'_, SidecarState>) -> ServerConfig {
    state.config.clone()
}

fn spawn_sidecar() -> (ServerConfig, Child) {
    // Prefer bundled sidecar binary next to executable; fall back to `python -m baderkit.ui.server` in dev
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let sidecar_name = if cfg!(windows) {
        "baderkit-server.exe"
    } else {
        "baderkit-server"
    };
    let mut cmd = if let Some(bin) = exe_dir.map(|d| d.join(sidecar_name)).filter(|p| p.exists()) {
        Command::new(bin)
    } else {
        let mut c = Command::new(if cfg!(windows) { "python" } else { "python3" });
        c.args(["-m", "baderkit.ui.server"]);
        c
    };
    cmd.args(["--port", "0", "--ready-json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let mut child = cmd.spawn().expect("failed to launch baderkit-server sidecar");
    let stdout = child.stdout.take().expect("sidecar stdout missing");
    let mut line = String::new();
    BufReader::new(stdout)
        .read_line(&mut line)
        .expect("failed reading sidecar ready JSON");
    let config: ServerConfig =
        serde_json::from_str(line.trim()).expect("invalid sidecar ready JSON");
    (config, child)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let (config, child) = spawn_sidecar();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(SidecarState {
            config,
            child: Mutex::new(Some(child)),
        })
        .invoke_handler(tauri::generate_handler![get_server_config])
        .build(tauri::generate_context!())
        .expect("error while building BaderKit Studio");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<SidecarState>() {
                if let Ok(mut guard) = state.child.lock() {
                    if let Some(mut proc) = guard.take() {
                        let _ = proc.kill();
                    }
                }
            }
        }
    });
}
