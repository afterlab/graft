//! `graft` without a subcommand: the app. Takes the engine over from a headless one (an agent
//! session keeps working against the app afterwards), builds the in-process engine, serves it on the
//! socket and runs the UI.

use crate::{
    engine,
    exit::{self, CliError, CliResult},
};
use graft_core::{DocSource, EngineApi};
use graft_graph::GraphDoc;
use graft_ipc::{IpcEngine, IpcServer, ServeOptions, Takeover, handover};
use std::path::PathBuf;
use std::time::Duration;

/// How long a headless engine may take to finish or cancel its jobs before the app starts anyway.
const HANDOVER_WAIT: Duration = Duration::from_secs(1200);

pub fn start(files: Vec<PathBuf>) -> CliResult {
    let files: Vec<PathBuf> = files.iter().map(graft_types::docfile::canonical).collect();
    let config = engine::load_config()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("graft-ipc")
        .enable_all()
        .build()?;
    let find_engine = || {
        let request = handover::request(&config.data_dir, "graft app", HANDOVER_WAIT);
        rt.block_on(request)
            .map_err(|e| CliError::failed(format!("cannot take over from the running engine: {e}")))
    };
    let mut takeover = find_engine()?;
    let mut app = None;
    if matches!(takeover, Takeover::AppRunning) && !files.is_empty() {
        app = rt
            .block_on(IpcEngine::connect(&config.data_dir, "graft open"))
            .unwrap_or_default();
        if app.is_none() {
            // It quit right after it answered.
            takeover = find_engine()?;
        }
    }
    let moved = match takeover {
        Takeover::AppRunning if files.is_empty() => {
            return Err(CliError::failed(
                "Graft is already running for this data directory",
            ));
        }
        // A file manager's double-click while the app is open: the running app opens the files in tabs.
        Takeover::AppRunning => {
            let app = app.ok_or_else(|| CliError::failed("the running app did not answer"))?;
            return rt.block_on(open_in_app(&app, files));
        }
        Takeover::NoEngine => None,
        Takeover::HandedOver(report) => Some(report),
    };
    // This process is the app for the data directory now: its log file is ours to start.
    crate::logfile::start(&config.data_dir);
    let local = engine::local_only_app(config.clone())?;
    if let Some(report) = moved {
        rt.block_on(open_handed_over(&local, &report));
        let _ = std::fs::remove_file(
            graft_ipc::endpoint::recovery_dir(&config.data_dir).join("handover.json"),
        );
    }
    let crashed = graft_ipc::lock::crashed_session(&config.data_dir);
    let server = rt
        // The app counts the agents that attach and refuses them while Preferences > Agents and Approvals says so.
        .block_on(IpcServer::serve_with(
            local.clone(),
            config.data_dir.clone(),
            ServeOptions {
                agents: Some(local.agents()),
                start_wait: handover::START_WAIT,
                ..ServeOptions::default()
            },
        ))
        .map_err(|e| engine::cannot_serve(&config.data_dir, &e))?;
    // This is the only engine of the data folder now: what the last one left behind is sorted, then the window
    // opens the unsaved work in it.
    local.tidy_recovery(crashed);
    // The window runs on this thread (the platform requires it); the socket runs on `rt`.
    // With no file to open (and none handed over) the window opens on the start screen.
    graft_ui::run_with(graft_ui::Launch {
        engine: Some(local.clone()),
        open: files,
        start_screen: true,
        on_quit: Some(server.on_quit()),
        ..Default::default()
    });
    rt.block_on(async {
        server.shutdown().await;
        local.shutdown().await;
    });
    // The workers are stopped: Restart to Update may hand over to the updater now.
    graft_ui::apply_on_exit();
    Ok(exit::OK)
}

/// Asks the running app to open each file (a workflow, a bundle or a Graft PNG) as a tab of its own.
async fn open_in_app(app: &IpcEngine, files: Vec<PathBuf>) -> CliResult {
    let mut failed = Vec::new();
    for file in files {
        // The app compares paths to find a file it has open already (`start` made them canonical).
        let path = file;
        let png = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"));
        let source = if png {
            DocSource::Png { path: path.clone() }
        } else {
            DocSource::Path { path: path.clone() }
        };
        if let Err(e) = app.open_document(source).await {
            failed.push(format!("{}: {e}", path.display()));
        }
    }
    if failed.is_empty() {
        Ok(exit::OK)
    } else {
        Err(CliError::failed(failed.join("; ")))
    }
}

/// Opens the documents a headless engine handed over. One with unsaved changes comes back through the
/// core's recovery file (its path and unsaved state kept); a clean one is read from its file.
async fn open_handed_over(engine: &graft_core::LocalEngine, report: &handover::HandoverReport) {
    let recoverable: Vec<String> = engine.list_recovery().into_iter().map(|r| r.id).collect();
    for doc in &report.documents {
        if recoverable.contains(&doc.id) {
            match engine.restore_recovery(&doc.id) {
                Ok(_) => {
                    if let Some(copy) = &doc.recovery {
                        let _ = std::fs::remove_file(copy);
                    }
                    continue;
                }
                Err(e) => tracing::warn!("handover: recovery of {:?}: {e}", doc.title),
            }
        }
        let source = match (&doc.recovery, &doc.path) {
            (Some(copy), _) => std::fs::read_to_string(copy)
                .ok()
                .and_then(|t| GraphDoc::load(&t).ok())
                .map(|graph| DocSource::Json { graph }),
            (None, Some(path)) => Some(DocSource::Path { path: path.clone() }),
            (None, None) => None,
        };
        let Some(source) = source else {
            tracing::warn!("handover: could not restore {:?}", doc.title);
            continue;
        };
        match engine.open_document(source).await {
            Ok(_) => {
                if let Some(copy) = &doc.recovery {
                    let _ = std::fs::remove_file(copy);
                }
            }
            Err(e) => tracing::warn!("handover: {:?}: {e}", doc.title),
        }
    }
}
