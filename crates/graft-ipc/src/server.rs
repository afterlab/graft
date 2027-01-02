//! `IpcServer`: serves an `EngineApi` on the endpoint to authenticated clients.

use crate::{
    endpoint::{self, check_endpoint_len, socket_name},
    handover::{self, HandoverReport},
    lock::{self, Acquired, EngineLock, LockInfo},
    messages::*,
    token,
};
use graft_core::{CoreError, EngineApi, JobId};
use graft_protocol::framing::{read_frame_async, write_frame_async};
use interprocess::local_socket::{ListenerOptions, tokio::prelude::*};
use std::{
    collections::HashSet,
    io,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::{Notify, broadcast, mpsc, watch},
    task::{JoinHandle, JoinSet},
};

const HELLO_TIMEOUT: Duration = Duration::from_secs(5);

/// How the serving engine presents itself.
#[derive(Clone, Debug)]
pub struct ServeOptions {
    /// A headless engine (CLI, MCP without an app): tells clients in `welcome` and hands over to a GUI.
    pub headless: bool,
    /// Who holds the lock, for other processes' messages.
    pub label: String,
    /// How long a handover lets running jobs finish before cancelling them.
    pub handover_job_wait: Duration,
    /// What clients are told to wait before reconnecting after a handover.
    pub reconnect_after: Duration,
    /// Runs once the jobs are done, before the documents are listed for the app: a `LocalEngine`
    /// passes its recovery pass here, so unsaved documents reach the app in the core's own recovery
    /// format (with their path and unsaved state).
    pub before_handover: Option<Hook>,
    /// The app's record of attached agents and its switch for them (`None`: every client may attach and
    /// nobody keeps count, as on a headless engine).
    pub agents: Option<Arc<graft_core::AgentPresence>>,
    /// How long to wait for an engine that is ending to let go of the lock and the endpoint (the app:
    /// [`handover::START_WAIT`]). Zero: a held lock is an error at once.
    pub start_wait: Duration,
}

/// A callback that can sit in `ServeOptions` (which is `Clone` and `Debug`).
#[derive(Clone)]
pub struct Hook(pub Arc<dyn Fn() + Send + Sync>);

impl std::fmt::Debug for Hook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Hook")
    }
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            headless: false,
            label: "graft".into(),
            handover_job_wait: Duration::from_secs(900),
            reconnect_after: Duration::from_millis(1500),
            before_handover: None,
            agents: None,
            start_wait: Duration::ZERO,
        }
    }
}

pub(crate) struct Shared {
    pub engine: Arc<dyn EngineApi>,
    pub data_dir: PathBuf,
    pub token: String,
    pub opts: ServeOptions,
    /// False once a handover started: no new jobs.
    pub accepting: AtomicBool,
    pub jobs: Mutex<HashSet<JobId>>,
    pub handover_started: AtomicBool,
    pub handover_tx: broadcast::Sender<u32>,
    pub stop_listening: Notify,
    pub lock: Mutex<Option<EngineLock>>,
    pub done: watch::Sender<Option<HandoverReport>>,
}

/// Serves an engine on the endpoint. The serving engine holds `<data>/engine.lock`.
pub struct IpcServer {
    endpoint: String,
    shared: Arc<Shared>,
    accept: JoinHandle<()>,
}

impl IpcServer {
    /// An app engine (GUI): takes the lock, writes a fresh token and listens.
    pub async fn serve(engine: Arc<dyn EngineApi>, data_dir: PathBuf) -> io::Result<Self> {
        Self::serve_with(engine, data_dir, ServeOptions::default()).await
    }

    pub async fn serve_with(
        engine: Arc<dyn EngineApi>,
        data_dir: PathBuf,
        opts: ServeOptions,
    ) -> io::Result<Self> {
        let info = LockInfo {
            pid: std::process::id(),
            headless: opts.headless,
            client: opts.label.clone(),
        };
        let endpoint = endpoint::endpoint(&data_dir);
        check_endpoint_len(&endpoint)?;
        let lock = match lock::acquire(&data_dir, &info, &endpoint, opts.start_wait).await? {
            Acquired::Held(lock) => lock,
            Acquired::Busy(holder) => {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!(
                        "{} already serves this data directory",
                        Acquired::describe_holder(&holder)
                    ),
                ));
            }
        };
        let token = token::create(&data_dir)?;
        let listener = listen(&endpoint, opts.start_wait).await?;
        if let Some(path) = endpoint::socket_path(&endpoint) {
            endpoint::restrict_file(&path)?;
        }
        let (handover_tx, _) = broadcast::channel(4);
        let shared = Arc::new(Shared {
            engine,
            data_dir,
            token,
            opts,
            accepting: AtomicBool::new(true),
            jobs: Mutex::new(HashSet::new()),
            handover_started: AtomicBool::new(false),
            handover_tx,
            stop_listening: Notify::new(),
            lock: Mutex::new(Some(lock)),
            done: watch::channel(None).0,
        });
        let accept = tokio::spawn(accept_loop(listener, shared.clone()));
        Ok(Self {
            endpoint,
            shared,
            accept,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn token_path(&self) -> PathBuf {
        endpoint::token_path(&self.shared.data_dir)
    }

    /// Resolves when a headless server finished a handover: it no longer listens or holds the lock,
    /// and the report names the documents it saved. The caller then switches to attach mode
    /// (`IpcEngine::connect`) and drops its local engine.
    pub async fn handed_over(&self) -> HandoverReport {
        let mut rx = self.shared.done.subscribe();
        loop {
            if let Some(report) = rx.borrow_and_update().clone() {
                return report;
            }
            if rx.changed().await.is_err() {
                return HandoverReport::default();
            }
        }
    }

    /// For the app to call when it quits: no new client is let in, so a Graft started now waits for this one to end
    /// instead of finding it running.
    pub fn on_quit(&self) -> Box<dyn FnOnce()> {
        let shared = self.shared.clone();
        Box::new(move || shared.stop_listening.notify_one())
    }

    /// Stops listening, removes the token and releases the lock.
    pub async fn shutdown(self) {
        self.shared.stop_listening.notify_one();
        let _ = self.accept.await;
        handover::release(&self.shared);
    }
}

/// On Windows a pipe cannot be made again while a client of the engine before is still connected to it: waits up to
/// `wait` for that engine to be gone.
pub(crate) async fn listen(
    endpoint: &str,
    wait: Duration,
) -> io::Result<interprocess::local_socket::tokio::Listener> {
    let deadline = tokio::time::Instant::now() + wait;
    loop {
        match create_listener(endpoint) {
            Err(e) if cfg!(windows) && tokio::time::Instant::now() < deadline => {
                tracing::debug!("ipc: the pipe is still in use: {e}");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            done => return done,
        }
    }
}

#[cfg(windows)]
fn create_listener(endpoint: &str) -> io::Result<interprocess::local_socket::tokio::Listener> {
    use interprocess::os::windows::{
        local_socket::ListenerOptionsExt, security_descriptor::SecurityDescriptor,
    };
    // Owner rights only: no ACE for Everyone, Anonymous or other users.
    let sddl = widestring::U16CString::from_str("D:P(A;;GA;;;OW)").map_err(io::Error::other)?;
    let sd = SecurityDescriptor::deserialize(&sddl)?;
    ListenerOptions::new()
        .name(socket_name(endpoint)?)
        .security_descriptor(sd)
        .create_tokio()
}

#[cfg(not(windows))]
fn create_listener(endpoint: &str) -> io::Result<interprocess::local_socket::tokio::Listener> {
    // The lock is ours, so any socket file left at the path belongs to a dead engine.
    ListenerOptions::new()
        .name(socket_name(endpoint)?)
        .try_overwrite(true)
        .create_tokio()
}

async fn accept_loop(listener: interprocess::local_socket::tokio::Listener, shared: Arc<Shared>) {
    loop {
        tokio::select! {
            _ = shared.stop_listening.notified() => break,
            accepted = listener.accept() => match accepted {
                Ok(stream) => { tokio::spawn(serve_connection(stream, shared.clone())); }
                Err(e) => {
                    tracing::warn!("ipc accept failed: {e}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            },
        }
    }
}

/// Reads and checks the first frame. `None` closes the connection without a reply.
async fn authenticate(
    rx: &mut (impl tokio::io::AsyncRead + Unpin),
    shared: &Shared,
) -> Option<(String, u16)> {
    let first = tokio::time::timeout(
        HELLO_TIMEOUT,
        read_frame_async::<_, ClientMsg>(rx, MAX_HELLO_FRAME),
    )
    .await;
    match first {
        Ok(Ok(Some(ClientMsg::Hello {
            protocol,
            version,
            token,
            client,
        }))) if protocol == IPC_PROTOCOL
            && version.0 == IPC_VERSION.0
            && token::matches(&shared.token, &token) =>
        {
            Some((client, version.1))
        }
        Ok(Ok(Some(ClientMsg::Hello { .. }))) => {
            tracing::warn!("ipc: refused a client (wrong token or protocol)");
            None
        }
        _ => None,
    }
}

async fn serve_connection(stream: interprocess::local_socket::tokio::Stream, shared: Arc<Shared>) {
    let stream = Arc::new(stream);
    let mut rx = &*stream;
    let Some((client, minor)) = authenticate(&mut rx, &shared).await else {
        return;
    };
    let mut tx = &*stream;
    let presence = shared
        .opts
        .agents
        .clone()
        .filter(|_| client == AGENT_CLIENT);
    if presence.as_ref().is_some_and(|p| !p.allows_attach()) {
        tracing::info!("ipc: refused an agent (agents are switched off)");
        let _ = write_frame_async(
            &mut tx,
            &ServerMsg::Refused {
                reason: AGENTS_OFF.into(),
            },
        )
        .await;
        return;
    }
    let welcome = ServerMsg::Welcome {
        version: IPC_VERSION,
        headless: shared.opts.headless,
    };
    if write_frame_async(&mut tx, &welcome).await.is_err() {
        return;
    }
    tracing::debug!("ipc: {client} attached");
    let agent = presence.as_ref().map(|p| (p.clone(), p.attach()));
    let mut gate = presence.as_ref().map(|p| p.watch_gate());

    let (out, mut queue) = mpsc::channel::<ServerMsg>(256);
    let write_half = stream.clone();
    let writer = tokio::spawn(async move {
        let mut tx = &*write_half;
        while let Some(msg) = queue.recv().await {
            if write_frame_async(&mut tx, &msg).await.is_err() {
                break;
            }
        }
    });
    let mut tasks = JoinSet::new();
    // The requests being answered that may wait for the user, which their caller may give up.
    let mut runs = std::collections::HashMap::new();
    let mut subscribed = false;
    // What an agent calls itself, once it has said so.
    let mut who = client.clone();
    let mut handover_rx = shared.handover_tx.subscribe();
    loop {
        tokio::select! {
            msg = read_frame_async::<_, ClientMsg>(&mut rx, MAX_FRAME) => match msg {
                Ok(Some(ClientMsg::Request { id, call })) => {
                    let (call, silent) = match *call {
                        ApiCall::Cancel { job } if client == AGENT_CLIENT => (asks_first(job, &who), true),
                        call => (call, false),
                    };
                    let may_ask = call.may_ask();
                    let task = tasks.spawn(answer(shared.clone(), out.clone(), id, call, silent));
                    if may_ask {
                        runs.retain(|_, t: &mut tokio::task::AbortHandle| !t.is_finished());
                        runs.insert(id, task);
                    }
                }
                Ok(Some(ClientMsg::Cancel { id })) => {
                    if let Some(task) = runs.remove(&id) {
                        task.abort();
                    }
                }
                Ok(Some(ClientMsg::Subscribe)) if !subscribed => {
                    subscribed = true;
                    tasks.spawn(forward_events(shared.engine.subscribe(), out.clone(), minor));
                }
                Ok(Some(ClientMsg::Handover)) => handover::begin(&shared),
                Ok(Some(ClientMsg::Identify { name, version })) => {
                    who.clone_from(&name);
                    if let Some((p, id)) = &agent {
                        tracing::info!("ipc: agent {name} {version} attached");
                        p.identify(*id, &name, &version);
                    }
                }
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => break,
            },
            off = gate_closed(gate.as_mut()) => if off {
                tracing::info!("ipc: agents switched off; closing an agent connection");
                let _ = out.send(ServerMsg::Refused { reason: AGENTS_OFF.into() }).await;
                break;
            },
            Ok(ms) = handover_rx.recv() => {
                let _ = out.send(ServerMsg::Handover { reconnect_after_ms: ms }).await;
                break;
            }
        }
    }
    tasks.shutdown().await;
    drop(out);
    let _ = tokio::time::timeout(Duration::from_secs(2), writer).await;
    if let Some((p, id)) = agent {
        p.detach(id);
    }
    tracing::debug!("ipc: {client} detached");
}

/// Resolves (true) when the agents switch turns off; never for a connection that is not an agent's.
async fn gate_closed(gate: Option<&mut watch::Receiver<bool>>) -> bool {
    let Some(gate) = gate else {
        return std::future::pending().await;
    };
    loop {
        if !*gate.borrow_and_update() {
            return true;
        }
        if gate.changed().await.is_err() {
            return std::future::pending().await;
        }
    }
}

/// `minor`: the client's protocol minor; an event it cannot read would end its connection.
async fn forward_events(events: graft_core::EventStream, out: mpsc::Sender<ServerMsg>, minor: u16) {
    while let Ok(event) = events.recv().await {
        use graft_core::ApprovalKindTag::{
            AssetChange, AssetRead, FileUse, ImportModel, InstallFromBundle, ResultRead, Runs,
            UserRuns,
        };
        use graft_core::EngineEvent::{
            ApprovalRequested, AssetsChanged, OutputsMarked, Run, Storage,
        };
        let since = match &event {
            AssetsChanged { .. } => ASSETS_SINCE,
            ApprovalRequested { req } if matches!(req.kind.tag(), AssetChange | AssetRead) => {
                ASSETS_SINCE
            }
            ApprovalRequested { req }
                if matches!(req.kind.tag(), ImportModel | Runs | UserRuns | ResultRead) =>
            {
                PARTS_SINCE
            }
            ApprovalRequested { req } if matches!(req.kind.tag(), InstallFromBundle | FileUse) => {
                BUNDLE_CODE_SINCE
            }
            Storage { .. } | OutputsMarked { .. } => STORAGE_SINCE,
            Run {
                run: graft_engine::RunEvent::NodeHeld { .. },
            } => PARTS_SINCE,
            _ => 0,
        };
        if minor < since {
            continue;
        }
        if out.send(ServerMsg::Event { event }).await.is_err() {
            break;
        }
    }
}

/// An agent's program of a release before cancels without a word: a run of the user is theirs to give up here too.
fn asks_first(job: JobId, who: &str) -> ApiCall {
    ApiCall::ControlRuns {
        req: graft_core::RunsControl {
            action: graft_core::RunsAction::Cancel,
            jobs: vec![graft_core::RunRef::Job(job)],
            state: None,
            origin: graft_core::graph::Origin::Mcp {
                client: who.to_owned(),
            },
        },
    }
}

/// `silent`: the caller waits for the end of the call and no more.
async fn answer(
    shared: Arc<Shared>,
    out: mpsc::Sender<ServerMsg>,
    id: u64,
    call: ApiCall,
    silent: bool,
) {
    let starts = call.starts_runs();
    let result = if starts && !shared.accepting.load(Ordering::SeqCst) {
        Err(CoreError::Denied {
            reason: "the engine is handing over to the Graft app and accepts no new jobs; retry in a moment".into(),
        })
    } else {
        let name = call.name();
        let result = call_engine(shared.engine.as_ref(), call).await;
        if starts {
            track_jobs(&shared, &result);
        }
        tracing::debug!(
            "ipc: {name} -> {}",
            if result.is_ok() { "ok" } else { "error" }
        );
        match silent {
            true => result.map(|_| serde_json::Value::Null),
            false => result,
        }
    };
    let _ = out.send(ServerMsg::Response { id, result }).await;
}

fn track_jobs(shared: &Shared, result: &Result<serde_json::Value, CoreError>) {
    let jobs = new_jobs(result);
    shared.jobs.lock().expect("jobs lock").extend(jobs);
}

/// The runs an answer queued: the jobs themselves, or the new ones of runs that were made again.
fn new_jobs(result: &Result<serde_json::Value, CoreError>) -> Vec<JobId> {
    let Ok(v) = result else { return Vec::new() };
    let ids = match v {
        serde_json::Value::Object(_) => v.get("new").cloned().unwrap_or_default(),
        list => list.clone(),
    };
    serde_json::from_value(ids).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_core::{EngineEvent, StorageState};

    #[tokio::test]
    async fn an_older_client_is_not_sent_an_event_it_cannot_read() {
        let told = |minor| async move {
            let (events, from) = async_channel::unbounded();
            let (out, mut to) = mpsc::channel(4);
            let storage = EngineEvent::Storage {
                state: StorageState::default(),
                removed: Vec::new(),
            };
            events.try_send(storage).unwrap();
            events
                .try_send(EngineEvent::AssetsChanged { ids: Vec::new() })
                .unwrap();
            let (paths, mark) = (Vec::new(), None);
            events
                .try_send(EngineEvent::OutputsMarked { paths, mark })
                .unwrap();
            events.try_send(EngineEvent::ModelsChanged).unwrap();
            drop(events);
            forward_events(from, out, minor).await;
            let mut count = 0;
            while to.recv().await.is_some() {
                count += 1;
            }
            count
        };
        assert_eq!((told(1).await, told(STORAGE_SINCE).await), (1, 4));
    }

    /// The question about a model file is of a kind an older client cannot read: it would end its connection.
    #[tokio::test]
    async fn an_older_client_is_not_sent_a_question_it_cannot_read() {
        for (minor, sent) in [(PARTS_SINCE - 1, 0), (PARTS_SINCE, 1)] {
            let (events, from) = async_channel::unbounded();
            let (out, mut to) = mpsc::channel(4);
            let req = graft_core::ApprovalRequest {
                id: "a".into(),
                kind: graft_core::ApprovalKind::ImportModel {
                    from: "a".into(),
                    to: "b".into(),
                    bytes: 1,
                    how: graft_core::ImportHow::Copy,
                    can_run_code: false,
                },
                summary: String::new(),
                details: serde_json::Value::Null,
                origin: graft_core::graph::Origin::Cli,
            };
            events
                .try_send(EngineEvent::ApprovalRequested { req })
                .unwrap();
            drop(events);
            forward_events(from, out, minor).await;
            let got = usize::from(to.recv().await.is_some());
            assert_eq!(got, sent, "1.{minor}");
        }
    }

    /// Runs made again belong to the client as those it began, and only what queues runs is refused while handing over.
    #[test]
    fn runs_made_again_are_the_clients_runs() {
        use graft_core::{RunsAction, RunsChanged, RunsControl};
        let call = |action| ApiCall::ControlRuns {
            req: RunsControl {
                action,
                jobs: vec![],
                state: None,
                origin: graft_core::graph::Origin::Cli,
            },
        };
        assert!(call(RunsAction::Retry).starts_runs() && call(RunsAction::Retry).may_ask());
        for action in [RunsAction::First, RunsAction::Cancel] {
            assert!(!call(action).starts_runs() && call(action).may_ask());
        }
        let job = |id: &str| JobId(id.to_owned());
        let changed = |new| {
            Ok(serde_json::json!(RunsChanged {
                jobs: vec![job("old")],
                new,
                left: vec![],
            }))
        };
        assert_eq!(
            new_jobs(&changed(vec![job("a"), job("b")])),
            [job("a"), job("b")]
        );
        assert!(new_jobs(&changed(vec![])).is_empty());
        assert_eq!(new_jobs(&Ok(serde_json::json!(["c"]))), [job("c")]);
    }

    /// So are the questions about runs and results.
    #[tokio::test]
    async fn an_older_client_is_not_sent_the_questions_about_runs() {
        use graft_core::{ApprovalKind, RunsQuestion};
        let runs = |action| ApprovalKind::Runs {
            action,
            count: 9,
            workflow: "fox".into(),
        };
        let results = ApprovalKind::ResultRead {
            agent: "Codex".into(),
            goes_to: None,
        };
        let kinds = [
            runs(RunsQuestion::Start),
            runs(RunsQuestion::Cancel),
            results,
        ];
        for (minor, sent) in [(PARTS_SINCE - 1, 0), (PARTS_SINCE, 3)] {
            let (events, from) = async_channel::unbounded();
            let (out, mut to) = mpsc::channel(4);
            for kind in kinds.clone() {
                let req = graft_core::ApprovalRequest {
                    id: "a".into(),
                    kind,
                    summary: String::new(),
                    details: serde_json::Value::Null,
                    origin: graft_core::graph::Origin::Cli,
                };
                events
                    .try_send(EngineEvent::ApprovalRequested { req })
                    .unwrap();
            }
            drop(events);
            forward_events(from, out, minor).await;
            let mut got = 0;
            while to.recv().await.is_some() {
                got += 1;
            }
            assert_eq!(got, sent, "1.{minor}");
        }
    }

    /// So is the one about a file a program brings in.
    #[tokio::test]
    async fn an_older_client_is_not_sent_the_question_about_a_file() {
        for (minor, sent) in [(BUNDLE_CODE_SINCE - 1, 0), (BUNDLE_CODE_SINCE, 1)] {
            let (events, from) = async_channel::unbounded();
            let (out, mut to) = mpsc::channel(4);
            let req = graft_core::ApprovalRequest {
                id: "a".into(),
                kind: graft_core::ApprovalKind::FileUse {
                    agent: "Codex".into(),
                    goes_to: None,
                    file: "/a/b.png".into(),
                },
                summary: String::new(),
                details: serde_json::Value::Null,
                origin: graft_core::graph::Origin::Cli,
            };
            let _ = events.try_send(EngineEvent::ApprovalRequested { req });
            drop(events);
            forward_events(from, out, minor).await;
            let mut got = 0;
            while to.recv().await.is_some() {
                got += 1;
            }
            assert_eq!(got, sent, "1.{minor}");
        }
    }

    /// So is the one about plugin code out of a bundle.
    #[tokio::test]
    async fn an_older_client_is_not_sent_the_question_about_code_of_a_bundle() {
        for (minor, sent) in [(BUNDLE_CODE_SINCE - 1, 0), (BUNDLE_CODE_SINCE, 1)] {
            let (events, from) = async_channel::unbounded();
            let (out, mut to) = mpsc::channel(4);
            let req = graft_core::ApprovalRequest {
                id: "a".into(),
                kind: graft_core::ApprovalKind::InstallFromBundle {
                    name: "known.plugin".into(),
                    bundle: "nice".into(),
                    source: "github.com/known/plugin".into(),
                },
                summary: String::new(),
                details: serde_json::Value::Null,
                origin: graft_core::graph::Origin::Cli,
            };
            events
                .try_send(EngineEvent::ApprovalRequested { req })
                .unwrap();
            drop(events);
            forward_events(from, out, minor).await;
            let got = usize::from(to.recv().await.is_some());
            assert_eq!(got, sent, "1.{minor}");
        }
    }

    /// So is the event that says why a node is held; the state of the node that follows it says that it did not run.
    #[tokio::test]
    async fn an_older_client_is_not_sent_a_held_node() {
        for (minor, sent) in [(PARTS_SINCE - 1, 0), (PARTS_SINCE, 1)] {
            let (events, from) = async_channel::unbounded();
            let (out, mut to) = mpsc::channel(4);
            let run = graft_engine::RunEvent::NodeHeld {
                job: graft_core::JobId("j".into()),
                held: graft_core::graph::HeldNode {
                    node: "save".into(),
                    held: graft_core::graph::HeldFor::Files,
                    why: "It saves files".into(),
                },
            };
            events.try_send(EngineEvent::Run { run }).unwrap();
            drop(events);
            forward_events(from, out, minor).await;
            let got = usize::from(to.recv().await.is_some());
            assert_eq!(got, sent, "1.{minor}");
        }
    }
}
