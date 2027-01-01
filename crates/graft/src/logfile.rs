//! The app's log file, `<data>/logs/graft.log` (the session before is kept as `graft.previous.log`):
//! tracing output, every line of the Log panel and panics. The Windows app has no console, so this
//! file is where a failure leaves its trace. A long session keeps its last lines (`LogFile`). Logging is best effort: a log that cannot be opened
//! never stops the app.

use graft_core::types::log_file::LogFile;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

/// A session writes at most twice this: the file, and the one that was full before it.
const CAP: u64 = 5_000_000;

/// Graft's own crates at info, everything else (window system, HTTP) at warn; `GRAFT_LOG` overrides.
const DEFAULT_FILTER: &str = "warn,graft=info,graft_core=info,graft_engine=info,graft_workers=info,graft_ipc=info,graft_ui=info,graft_registry=info";

pub fn path(data_dir: &Path) -> PathBuf {
    data_dir.join("logs").join("graft.log")
}

/// Starts a fresh log (keeping the previous one), routes tracing and panics into it and hands it to
/// the UI's log console. Call once, after it is clear this process is the app for `data_dir`.
pub fn start(data_dir: &Path) {
    let Some(file) = open(&path(data_dir)) else {
        return;
    };
    let file = Arc::new(file);
    let _ = tracing_subscriber::fmt()
        .with_env_filter(crate::log_filter(DEFAULT_FILTER))
        .with_writer(file.clone())
        .with_ansi(false)
        .try_init();
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        tracing::error!(target: "graft", "panic: {info}");
        default_hook(info);
    }));
    tracing::info!(target: "graft", "Graft {} on {} {}", env!("CARGO_PKG_VERSION"), std::env::consts::OS, std::env::consts::ARCH);
    graft_ui::set_log_file(file);
}

fn open(path: &Path) -> Option<LogFile> {
    std::fs::create_dir_all(path.parent()?).ok()?;
    if path.exists() {
        let _ = std::fs::rename(path, path.with_file_name("graft.previous.log"));
    }
    LogFile::create(path.to_path_buf(), CAP).ok()
}
