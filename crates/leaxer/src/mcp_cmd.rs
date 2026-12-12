//! `leaxer mcp`: the MCP server on stdio. Attaches to the running app, else runs the core headless
//! (serving the same socket); when an app starts and takes the engine over, the session continues on it.

use crate::{
    engine::{self, Mode, Session},
    exit::{self, CliError, CliResult},
    switch::SwitchEngine,
};
use leaxer_core::{DocId, DocInfo, EngineApi};
use leaxer_ipc::IpcEngine;
use leaxer_mcp::LeaxerMcp;
use std::{collections::HashMap, sync::Arc, time::Duration};

const CLIENT: &str = "leaxer-mcp";
/// How long a headless session waits for the app's engine after a handover.
const RECONNECT_WINDOW: Duration = Duration::from_secs(60);

pub async fn run(attach_only: bool, headless: bool) -> CliResult {
    let mode = Mode::from_flags(attach_only, headless);
    let session = engine::open(mode, true, CLIENT, engine::load_config()?).await?;
    eprintln!("leaxer mcp: {}", if session.local.is_some() { "headless engine (an app that starts takes it over)" } else if session.app { "attached to the running app" } else { "attached to a running headless engine" });
    let served = match (&session.local, &session.server) {
        (Some(local), Some(server)) => {
            let switch = SwitchEngine::new(session.api.clone());
            let mcp = LeaxerMcp::new(switch.clone(), false);
            let watcher = tokio::spawn(follow_handover(local.clone(), server.clone(), switch, mcp.attached_flag(), session.config.data_dir.clone()));
            let result = mcp.serve_stdio().await;
            watcher.abort();
            result
        }
        _ => LeaxerMcp::new(session.api.clone(), session.app).serve_stdio().await,
    };
    close(session).await;
    served.map(|()| exit::OK).map_err(|e| CliError::failed(e.message.to_string()))
}

async fn close(session: Session) {
    session.close().await;
}

/// Waits for the headless engine to hand over to an app, then moves the MCP session to the app.
async fn follow_handover(
    local: Arc<leaxer_core::LocalEngine>,
    server: Arc<leaxer_ipc::IpcServer>,
    switch: Arc<SwitchEngine>,
    attached: Arc<std::sync::atomic::AtomicBool>,
    data_dir: std::path::PathBuf,
) {
    let report = server.handed_over().await;
    tracing::info!("handover: {} document(s) moved to the app", report.documents.len());
    let old = local.list_documents().await.unwrap_or_default();
    let deadline = tokio::time::Instant::now() + RECONNECT_WINDOW;
    let app = loop {
        match IpcEngine::connect(&data_dir, CLIENT).await {
            Ok(Some(engine)) if !engine.headless => break Arc::new(engine),
            _ if tokio::time::Instant::now() > deadline => {
                eprintln!("leaxer mcp: the app did not take over in time; this session stays on the stopped engine");
                return;
            }
            _ => tokio::time::sleep(Duration::from_millis(300)).await,
        }
    };
    let new = app.list_documents().await.unwrap_or_default();
    switch.switch(app, aliases(&old, &new));
    attached.store(true, std::sync::atomic::Ordering::Relaxed);
    eprintln!("leaxer mcp: continuing on the app");
    local.shutdown().await;
}

/// Pairs each old document with the new one of the same title and path.
fn aliases(old: &[DocInfo], new: &[DocInfo]) -> HashMap<DocId, DocId> {
    let mut used = vec![false; new.len()];
    let mut map = HashMap::new();
    for o in old {
        let same = |i: usize, n: &DocInfo| !used[i] && n.title == o.title;
        let found = new.iter().enumerate().position(|(i, n)| same(i, n) && n.path == o.path).or_else(|| new.iter().enumerate().position(|(i, n)| same(i, n)));
        if let Some(i) = found {
            used[i] = true;
            map.insert(o.doc.clone(), new[i].doc.clone());
        }
    }
    map
}
