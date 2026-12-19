//! Getting an engine: attach to the running one, else start a headless core in this process.

use crate::exit::{CliError, CliResult};
use graft_core::{Config, EngineApi, LocalEngine};
use graft_ipc::{Hook, IpcEngine, IpcServer, ServeOptions};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Attach if an engine serves this data directory, else headless.
    Auto,
    AttachOnly,
    Headless,
}

impl Mode {
    pub fn from_flags(attach: bool, headless: bool) -> Self {
        match (attach, headless) {
            (true, _) => Mode::AttachOnly,
            (_, true) => Mode::Headless,
            _ => Mode::Auto,
        }
    }
}

pub struct Session {
    pub api: Arc<dyn EngineApi>,
    pub config: Config,
    /// The in-process engine (headless start), if any.
    pub local: Option<Arc<LocalEngine>>,
    /// Serves the in-process engine to other processes (and takes the engine lock).
    pub server: Option<Arc<IpcServer>>,
    /// True when the engine on the other side is the app (approvals are decided there).
    pub app: bool,
    /// The connection, when this session attached to a running engine.
    pub ipc: Option<Arc<IpcEngine>>,
}

/// `serve`: a headless start also serves the socket and holds the engine lock, so a second command
/// attaches to it and a starting app can take it over. One-shot read-only commands pass false.
pub async fn open(mode: Mode, serve: bool, label: &str, config: Config) -> CliResult<Session> {
    if mode != Mode::Headless {
        match IpcEngine::connect(&config.data_dir, label).await {
            Ok(Some(engine)) => {
                let app = !engine.headless;
                let engine = Arc::new(engine);
                return Ok(Session {
                    api: engine.clone(),
                    config,
                    local: None,
                    server: None,
                    app,
                    ipc: Some(engine),
                });
            }
            Ok(None) if mode == Mode::AttachOnly => {
                return Err(CliError::failed("no running Graft engine to attach to"));
            }
            Ok(None) => {}
            Err(e) => {
                return Err(CliError::failed(format!(
                    "cannot attach to the running engine: {e}"
                )));
            }
        }
    }
    let local = start_headless(config.clone())?;
    let server = if serve {
        let for_recovery = local.clone();
        let opts = ServeOptions {
            headless: true,
            label: label.into(),
            before_handover: Some(Hook(Arc::new(move || {
                for_recovery.write_recovery();
            }))),
            ..ServeOptions::default()
        };
        match IpcServer::serve_with(local.clone(), config.data_dir.clone(), opts).await {
            Ok(s) => Some(Arc::new(s)),
            Err(e) => {
                local.shutdown().await;
                return Err(cannot_serve(&config.data_dir, &e));
            }
        }
    } else {
        None
    };
    Ok(Session {
        api: local.clone(),
        config,
        local: Some(local),
        server,
        app: false,
        ipc: None,
    })
}

/// The engine could not take its data folder: a disk that is full or read-only says so, with what to do.
pub fn cannot_serve(data_dir: &std::path::Path, e: &std::io::Error) -> CliError {
    use std::io::ErrorKind as Kind;
    CliError::failed(match e.kind() {
        Kind::StorageFull
        | Kind::QuotaExceeded
        | Kind::ReadOnlyFilesystem
        | Kind::PermissionDenied => graft_types::folder::cannot_write(data_dir, e),
        _ => format!("cannot start the engine: {e}"),
    })
}

/// An in-process headless engine that neither attaches nor serves (graph tools, scans, status).
pub fn local_only(config: Config) -> CliResult<Arc<LocalEngine>> {
    start_headless(config)
}

/// A command line without the built-in packs would run with the Rust nodes only and report every
/// other node as not installed: it fails once instead, naming the folders it searched.
fn start_headless(config: Config) -> CliResult<Arc<LocalEngine>> {
    if let Some(message) = config.missing_packs() {
        return Err(CliError::failed(message));
    }
    Ok(LocalEngine::start(config, true)?)
}

/// The app's engine: asks the user (never headless).
pub fn local_only_app(config: Config) -> CliResult<Arc<LocalEngine>> {
    Ok(LocalEngine::start(config, false)?)
}

impl Session {
    /// Stops serving and shuts the in-process engine down (workers, recovery pass).
    pub async fn close(self) {
        if let Some(server) = self.server {
            match Arc::try_unwrap(server) {
                Ok(server) => server.shutdown().await,
                Err(_) => {
                    tracing::debug!("the engine server is still shared; leaving it to process exit")
                }
            }
        }
        if let Some(local) = self.local {
            local.shutdown().await;
        }
    }
}

pub fn load_config() -> CliResult<Config> {
    let cwd = std::env::current_dir()?;
    Config::load(&cwd).map_err(|e| CliError::failed(format!("configuration: {e}")))
}
