//! A worker without a process: the test that made it gets every message of the host and answers as it likes. The rest
//! (routing, lifecycle, cancel with its grace, crash handling) is what a real worker goes through.

use super::conn::{Conn, CrashStats, Shared};
use crate::env::EnvId;
use graft_protocol::{
    DEFAULT_MAX_FRAME, FEATURE_LIVE, Hello, HostMsg, PROTOCOL_ID, PROTOCOL_VERSION, WorkerMsg,
    read_frame,
};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

/// Runs on a thread of its own per worker. When it returns the worker has ended: cleanly after a `shutdown`, else
/// as a crash.
pub type Script = Arc<dyn Fn(FakeWorker) + Send + Sync>;

pub struct FakeWorker {
    pub env: EnvId,
    pub worker_id: String,
    /// What the host sends; closed when the host kills the worker.
    pub host: mpsc::Receiver<HostMsg>,
    conn: Arc<Conn>,
}

impl FakeWorker {
    pub fn send(&self, msg: WorkerMsg) {
        self.conn.on_msg(msg);
    }

    /// Says hello again with these features (it starts with every one).
    pub fn features(&self, features: &[&str]) {
        self.conn.on_hello(&hello(features));
    }
}

fn hello(features: &[&str]) -> Hello {
    Hello {
        protocol: PROTOCOL_ID.into(),
        version: PROTOCOL_VERSION,
        worker_kind: graft_types::WorkerKind::Python,
        sdk_version: String::new(),
        pid: 0,
        runtime: Default::default(),
        devices: Vec::new(),
        transfer: Vec::new(),
        max_frame: DEFAULT_MAX_FRAME,
        features: features.iter().map(|f| (*f).to_owned()).collect(),
    }
}

const POLL: Duration = Duration::from_millis(5);

pub(super) fn launch(
    script: Script,
    env: &EnvId,
    worker_id: String,
    shm_prefix: &str,
    shared: &Arc<Shared>,
    stats: &Arc<Mutex<CrashStats>>,
) -> Arc<Conn> {
    let (handshake, _) = tokio::sync::mpsc::unbounded_channel();
    let (frames_tx, frames) = mpsc::channel::<Vec<u8>>();
    let kill = Arc::new(AtomicBool::new(false));
    let conn = Arc::new(Conn::new(
        env.clone(),
        worker_id.clone(),
        shm_prefix,
        0,
        shared.clone(),
        stats.clone(),
        handshake,
        frames_tx,
        kill.clone(),
    ));
    conn.on_hello(&hello(&[FEATURE_LIVE]));
    conn.on_ready();
    tokio::spawn(conn.clone().supervise());
    let (host_tx, host) = mpsc::channel();
    let worker = FakeWorker {
        env: env.clone(),
        worker_id,
        host,
        conn: conn.clone(),
    };
    let script = thread::spawn(move || script(worker));
    let ends = conn.clone();
    thread::spawn(move || {
        while !script.is_finished() && !kill.load(Ordering::SeqCst) {
            let Ok(bytes) = frames.recv_timeout(POLL) else {
                continue;
            };
            let msg = read_frame::<_, HostMsg>(&mut &bytes[..], DEFAULT_MAX_FRAME);
            let _ = host_tx.send(msg.expect("a frame the host wrote").expect("a frame"));
        }
        ends.finalize(None);
    });
    conn
}
