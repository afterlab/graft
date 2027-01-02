//! Handover: a starting GUI takes the engine over from a headless one.
//!
//! GUI side: [`request`] asks the headless engine to hand over and waits until it released the lock.
//! Headless side (inside [`crate::IpcServer`]): stop accepting jobs, let running jobs finish (or
//! cancel them after a timeout), write every dirty or unsaved document to the recovery area, tell
//! the clients to reconnect, stop listening and release the lock.

use crate::{
    client::{Conn, handshake_at},
    endpoint,
    lock::{self, Acquired},
    messages::*,
    server::Shared,
};
use graft_core::{DocId, JobStatus};
use graft_protocol::framing::{read_frame_async, write_frame_async};
use serde::{Deserialize, Serialize};
use std::{
    io,
    path::{Path, PathBuf},
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

/// A document the headless engine saved for the app to open.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HandoverDoc {
    /// The id the document had in the headless engine: the name of its recovery file in the core's
    /// own format (`<id>.recovery.json`), written by `ServeOptions::before_handover`.
    #[serde(default)]
    pub id: String,
    pub title: String,
    /// Where the document lives on disk, if it was saved before.
    pub path: Option<PathBuf>,
    /// The recovery copy with the unsaved state (`<data>/recovery/<document id>.json`).
    pub recovery: Option<PathBuf>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HandoverReport {
    pub documents: Vec<HandoverDoc>,
}

/// What a starting GUI found.
#[derive(Debug)]
pub enum Takeover {
    /// Nothing serves the endpoint (a stale lock file is not a holder): start serving.
    NoEngine,
    /// A headless engine handed over; the lock is free and the report lists its documents.
    HandedOver(HandoverReport),
    /// Another app instance serves this data directory.
    AppRunning,
}

fn manifest_path(data_dir: &Path) -> PathBuf {
    endpoint::recovery_dir(data_dir).join("handover.json")
}

/// The report the last handover wrote, if its documents were not opened yet.
pub(crate) fn read_report(data_dir: &Path) -> Option<HandoverReport> {
    serde_json::from_slice(&std::fs::read(manifest_path(data_dir)).ok()?).ok()
}

/// How long a starting app waits for the Graft before it to end: one that closes or was killed still holds the
/// lock for a moment, and its connections break.
pub const START_WAIT: Duration = Duration::from_secs(10);
const RETRY: Duration = Duration::from_millis(100);

/// The GUI calls this on start, before `IpcServer::serve`; `wait` bounds how long the headless
/// engine may take (its jobs finish or are cancelled first). An engine that is ending is waited for, up to
/// [`START_WAIT`]; one that answers is an answer at once.
pub async fn request(data_dir: &Path, client: &str, wait: Duration) -> io::Result<Takeover> {
    request_at(
        &endpoint::endpoint(data_dir),
        data_dir,
        client,
        wait,
        START_WAIT,
    )
    .await
}

pub(crate) async fn request_at(
    endpoint: &str,
    data_dir: &Path,
    client: &str,
    wait: Duration,
    start_wait: Duration,
) -> io::Result<Takeover> {
    let deadline = tokio::time::Instant::now() + start_wait;
    loop {
        // Not there, refused, reset, closed without a word, no token: all of it happens while an engine ends.
        let problem = match handshake_at(endpoint, data_dir, client, None).await {
            Ok(Some((_, false, _))) => return Ok(Takeover::AppRunning),
            Ok(Some((stream, true, _))) => {
                let mut tx = &*stream;
                match write_frame_async(&mut tx, &ClientMsg::Handover).await {
                    Ok(()) => return handed_over(&stream, data_dir, wait).await,
                    Err(e) => e.to_string(),
                }
            }
            Ok(None) if !lock::is_held(data_dir)? => return Ok(Takeover::NoEngine),
            Ok(None) => "it holds the engine lock but does not listen".into(),
            Err(e) if e.kind() == io::ErrorKind::InvalidInput => return Err(e),
            Err(e) => e.to_string(),
        };
        if tokio::time::Instant::now() >= deadline {
            let holder = Acquired::describe_holder(&lock::holder(data_dir));
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "{holder} neither answered nor ended within {} seconds ({problem}). End it, then start Graft again",
                    start_wait.as_secs()
                ),
            ));
        }
        tokio::time::sleep(RETRY).await;
    }
}

/// Waits until a headless engine that was asked to hand over has done so.
async fn handed_over(stream: &Conn, data_dir: &Path, wait: Duration) -> io::Result<Takeover> {
    let mut rx = &**stream;
    let finished = tokio::time::timeout(wait, async {
        // The server answers with `handover` and then closes the connection.
        while let Ok(Some(_)) = read_frame_async::<_, ServerMsg>(&mut rx, MAX_FRAME).await {}
    })
    .await;
    if finished.is_err() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "the headless engine did not hand over in time",
        ));
    }
    // The connection closes before the lock is released; wait for the lock itself.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while lock::is_held(data_dir)? {
        if tokio::time::Instant::now() > deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the headless engine still holds the engine lock",
            ));
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Ok(Takeover::HandedOver(
        read_report(data_dir).unwrap_or_default(),
    ))
}

/// Server side: starts the sequence once, on a headless server only.
pub(crate) fn begin(shared: &Arc<Shared>) {
    if !shared.opts.headless || shared.handover_started.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(run(shared.clone()));
}

async fn run(shared: Arc<Shared>) {
    shared.accepting.store(false, Ordering::SeqCst);
    wait_for_jobs(&shared).await;
    let report = save_documents(&shared).await;
    // Clients first, so they start their reconnect timer; then stop listening and release the lock.
    let ms = shared.opts.reconnect_after.as_millis() as u32;
    let _ = shared.handover_tx.send(ms);
    tokio::time::sleep(Duration::from_millis(200)).await;
    shared.stop_listening.notify_one();
    release(&shared);
    shared.done.send_replace(Some(report));
}

pub(crate) fn release(shared: &Shared) {
    crate::token::remove(&shared.data_dir);
    if let Some(path) = endpoint::socket_path(&endpoint::endpoint(&shared.data_dir)) {
        let _ = std::fs::remove_file(path);
    }
    shared.lock.lock().expect("lock slot").take();
}

async fn wait_for_jobs(shared: &Shared) {
    let deadline = tokio::time::Instant::now() + shared.opts.handover_job_wait;
    loop {
        let jobs: Vec<_> = shared
            .jobs
            .lock()
            .expect("jobs lock")
            .iter()
            .cloned()
            .collect();
        let mut running = Vec::new();
        for job in jobs {
            match shared.engine.job_status(job.clone()).await {
                Ok(s)
                    if matches!(
                        s.status,
                        JobStatus::Queued | JobStatus::Compiling | JobStatus::Running
                    ) =>
                {
                    running.push(job)
                }
                _ => {}
            }
        }
        if running.is_empty() {
            return;
        }
        if tokio::time::Instant::now() > deadline {
            for job in running {
                let _ = shared.engine.cancel(job).await;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
            return;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

async fn save_documents(shared: &Shared) -> HandoverReport {
    if let Some(hook) = &shared.opts.before_handover {
        (hook.0)();
    }
    let mut report = HandoverReport::default();
    let docs = shared.engine.list_documents().await.unwrap_or_default();
    let dir = endpoint::recovery_dir(&shared.data_dir);
    for info in docs {
        let mut recovery = None;
        if info.dirty || info.path.is_none() {
            recovery = write_recovery(shared, &dir, &info.doc).await;
        }
        report.documents.push(HandoverDoc {
            id: info.doc.0.clone(),
            title: info.title,
            path: info.path,
            recovery,
        });
    }
    let saved = serde_json::to_vec_pretty(&report).unwrap_or_default();
    if std::fs::create_dir_all(&dir)
        .and_then(|_| std::fs::write(manifest_path(&shared.data_dir), saved))
        .is_err()
    {
        tracing::warn!("handover: could not write the handover manifest");
    }
    report
}

async fn write_recovery(shared: &Shared, dir: &Path, doc: &DocId) -> Option<PathBuf> {
    let (_, graph) = shared.engine.get_graph(doc.clone()).await.ok()?;
    std::fs::create_dir_all(dir).ok()?;
    // Named by the session's id of the document: two documents can hold one workflow, and a workflow's own id is text
    // from its file.
    let path = dir.join(format!("{}.json", doc.0));
    std::fs::write(&path, graph.to_json_pretty()).ok()?;
    Some(path)
}
