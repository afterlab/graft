//! `IpcEngine`: `EngineApi` over the endpoint, with transparent reconnect after a handover.

use crate::{
    endpoint::{check_endpoint_len, socket_name},
    messages::*,
    token,
};
use graft_core::*;
use graft_protocol::framing::{read_frame_async, write_frame_async};
use interprocess::local_socket::{tokio::Stream, tokio::prelude::*};
use serde::de::DeserializeOwned;
use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::{
    sync::{mpsc, oneshot, watch},
    task::JoinHandle,
};

/// How long calls wait for an engine that is handing over or restarting.
const RECONNECT_WINDOW: Duration = Duration::from_secs(30);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

type Reply = oneshot::Sender<Result<serde_json::Value, CoreError>>;

#[derive(Clone)]
enum Link {
    Up(mpsc::UnboundedSender<ClientMsg>),
    Reconnecting,
    Closed,
}

struct Inner {
    data_dir: PathBuf,
    client: String,
    link: watch::Sender<Link>,
    next_id: AtomicU64,
    pending: Mutex<HashMap<u64, Reply>>,
    subscribers: Mutex<Vec<async_channel::Sender<EngineEvent>>>,
    wants_events: AtomicBool,
    /// The MCP client `graft mcp` serves, sent again on every reconnect.
    identity: Mutex<Option<(String, String)>>,
    /// The protocol minor of the engine connected to: an older one is not sent what it cannot read.
    server_minor: AtomicU16,
}

/// `EngineApi` over the socket.
pub struct IpcEngine {
    pub endpoint: String,
    /// Whether the engine on the other side is a headless one.
    pub headless: bool,
    inner: Arc<Inner>,
    supervisor: JoinHandle<()>,
}

impl Drop for IpcEngine {
    fn drop(&mut self) {
        self.supervisor.abort();
    }
}

/// One duplex connection; both directions are used through `&Stream`.
pub(crate) type Conn = Arc<Stream>;

/// Connects and authenticates. `Ok(None)` when nothing listens. A refused token is an error
/// (`PermissionDenied`). `token` overrides the one in the token file (tests of the refusal path).
pub(crate) async fn raw_handshake(
    data_dir: &Path,
    client: &str,
    token: Option<&str>,
) -> io::Result<Option<(Conn, bool, u16)>> {
    handshake_at(
        &crate::endpoint::endpoint(data_dir),
        data_dir,
        client,
        token,
    )
    .await
}

pub(crate) async fn handshake_at(
    endpoint: &str,
    data_dir: &Path,
    client: &str,
    token: Option<&str>,
) -> io::Result<Option<(Conn, bool, u16)>> {
    check_endpoint_len(endpoint)?;
    let stream = match Stream::connect(socket_name(endpoint)?).await {
        Ok(s) => s,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    let token = match token {
        Some(t) => t.to_string(),
        None => token::read(data_dir)?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "an engine listens but left no token file",
            )
        })?,
    };
    let stream = Arc::new(stream);
    let (mut rx, mut tx) = (&*stream, &*stream);
    let hello = ClientMsg::Hello {
        protocol: IPC_PROTOCOL.into(),
        version: IPC_VERSION,
        token,
        client: client.into(),
    };
    write_frame_async(&mut tx, &hello)
        .await
        .map_err(io::Error::other)?;
    let welcome = tokio::time::timeout(
        HANDSHAKE_TIMEOUT,
        read_frame_async::<_, ServerMsg>(&mut rx, MAX_FRAME),
    )
    .await;
    match welcome {
        Ok(Ok(Some(ServerMsg::Welcome { headless, version }))) => {
            Ok(Some((stream.clone(), headless, version.1)))
        }
        Ok(Ok(Some(ServerMsg::Refused { reason }))) => {
            Err(io::Error::new(io::ErrorKind::PermissionDenied, reason))
        }
        Ok(Ok(None)) => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the engine closed the connection: wrong token or protocol",
        )),
        Ok(Ok(Some(_))) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected first message from the engine",
        )),
        Ok(Err(e)) => Err(io::Error::other(e)),
        Err(_) => Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "the engine did not answer the handshake",
        )),
    }
}

impl IpcEngine {
    /// `Ok(None)` when nothing is listening (caller falls back to a headless `LocalEngine`).
    pub async fn connect(data_dir: &Path, client: &str) -> io::Result<Option<Self>> {
        Self::connect_with(data_dir, client, None).await
    }

    /// Like [`connect`](Self::connect) with an explicit token instead of the one in the token file.
    pub async fn connect_with_token(
        data_dir: &Path,
        client: &str,
        token: &str,
    ) -> io::Result<Option<Self>> {
        Self::connect_with(data_dir, client, Some(token)).await
    }

    async fn connect_with(
        data_dir: &Path,
        client: &str,
        token: Option<&str>,
    ) -> io::Result<Option<Self>> {
        let found = raw_handshake(data_dir, client, token).await?;
        Ok(found.map(|found| Self::over(data_dir, client, token, found)))
    }

    /// The engine behind a connection that is made.
    pub(crate) fn over(
        data_dir: &Path,
        client: &str,
        token: Option<&str>,
        (conn, headless, minor): (Conn, bool, u16),
    ) -> Self {
        let (link, _) = watch::channel(Link::Reconnecting);
        let inner = Arc::new(Inner {
            data_dir: data_dir.to_path_buf(),
            client: client.into(),
            link,
            next_id: AtomicU64::new(1),
            pending: Mutex::new(HashMap::new()),
            subscribers: Mutex::new(Vec::new()),
            wants_events: AtomicBool::new(false),
            identity: Mutex::new(None),
            server_minor: AtomicU16::new(minor),
        });
        let supervisor = tokio::spawn(supervise(inner.clone(), conn, token.map(str::to_string)));
        Self {
            endpoint: crate::endpoint::endpoint(data_dir),
            headless,
            inner,
            supervisor,
        }
    }

    /// Names the MCP client this connection serves (`graft mcp`, after the client's `initialize`): the
    /// app shows it in its status bar and Preferences > Agents and Approvals. Sent again after a reconnect.
    pub fn identify(&self, name: &str, version: &str) {
        *self.inner.identity.lock().expect("identity") =
            Some((name.to_owned(), version.to_owned()));
        if let Link::Up(tx) = &*self.inner.link.borrow() {
            let _ = tx.send(ClientMsg::Identify {
                name: name.to_owned(),
                version: version.to_owned(),
            });
        }
    }

    async fn rpc<T: DeserializeOwned>(&self, call: ApiCall) -> Result<T> {
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let tx = self.inner.wait_up().await?;
        // Known once the connection is up: after a reconnect it may be another Graft that answers.
        if self.inner.server_minor.load(Ordering::SeqCst) < call.since() {
            return Err(CoreError::Other {
                message: "the running Graft is older than this command: restart it".into(),
            });
        }
        let (reply, answer) = oneshot::channel();
        self.inner
            .pending
            .lock()
            .expect("pending")
            .insert(id, reply);
        // A cancelled call (dropped future) must not leave its slot behind, and the engine is told.
        let _slot = PendingSlot {
            inner: &self.inner,
            id,
        };
        tx.send(ClientMsg::Request {
            id,
            call: Box::new(call),
        })
        .map_err(|_| lost())?;
        let value = answer.await.map_err(|_| lost())??;
        serde_json::from_value(value).map_err(|e| CoreError::Other {
            message: format!("decode: {e}"),
        })
    }
}

struct PendingSlot<'a> {
    inner: &'a Inner,
    id: u64,
}

impl Drop for PendingSlot<'_> {
    fn drop(&mut self) {
        let unanswered = self.inner.pending.lock().expect("pending").remove(&self.id);
        if unanswered.is_some()
            && self.inner.server_minor.load(Ordering::SeqCst) >= 1
            && let Link::Up(tx) = &*self.inner.link.borrow()
        {
            let _ = tx.send(ClientMsg::Cancel { id: self.id });
        }
    }
}

fn lost() -> CoreError {
    CoreError::Io {
        message: "the connection to the Graft engine was lost".into(),
    }
}

impl Inner {
    async fn wait_up(&self) -> Result<mpsc::UnboundedSender<ClientMsg>> {
        let mut rx = self.link.subscribe();
        let wait = async {
            loop {
                match &*rx.borrow_and_update() {
                    Link::Up(tx) => return Ok(tx.clone()),
                    Link::Closed => return Err(lost()),
                    Link::Reconnecting => {}
                }
                if rx.changed().await.is_err() {
                    return Err(lost());
                }
            }
        };
        tokio::time::timeout(RECONNECT_WINDOW, wait)
            .await
            .unwrap_or_else(|_| Err(lost()))
    }

    fn fail_pending(&self) {
        for (_, reply) in self.pending.lock().expect("pending").drain() {
            let _ = reply.send(Err(lost()));
        }
    }

    fn broadcast(&self, event: EngineEvent) {
        self.subscribers
            .lock()
            .expect("subscribers")
            .retain(|s| s.try_send(event.clone()).is_ok());
    }
}

/// Runs the connection; after a handover or a drop it reconnects (re-reading the token) for a while.
async fn supervise(inner: Arc<Inner>, first: Conn, token: Option<String>) {
    let mut conn = Some(first);
    let mut pause = Duration::ZERO;
    loop {
        let stream = match conn.take() {
            Some(h) => h,
            None => match reconnect(&inner, pause, token.as_deref()).await {
                Some(h) => h,
                None => {
                    inner.link.send_replace(Link::Closed);
                    return;
                }
            },
        };
        pause = run_connection(&inner, stream).await;
        inner.link.send_replace(Link::Reconnecting);
        inner.fail_pending();
        if token.is_some() {
            // An explicit token cannot be refreshed, so a lost connection is final.
            inner.link.send_replace(Link::Closed);
            return;
        }
    }
}

async fn reconnect(inner: &Inner, first_pause: Duration, token: Option<&str>) -> Option<Conn> {
    tokio::time::sleep(first_pause).await;
    let deadline = tokio::time::Instant::now() + RECONNECT_WINDOW;
    while tokio::time::Instant::now() < deadline {
        match raw_handshake(&inner.data_dir, &inner.client, token).await {
            Ok(Some((stream, _, minor))) => {
                inner.server_minor.store(minor, Ordering::SeqCst);
                return Some(stream);
            }
            Ok(None) | Err(_) => tokio::time::sleep(Duration::from_millis(250)).await,
        }
    }
    None
}

/// Pumps one connection; returns how long to wait before reconnecting.
async fn run_connection(inner: &Arc<Inner>, stream: Conn) -> Duration {
    let (out, mut queue) = mpsc::unbounded_channel::<ClientMsg>();
    if inner.wants_events.load(Ordering::SeqCst) {
        let _ = out.send(ClientMsg::Subscribe);
    }
    if let Some((name, version)) = inner.identity.lock().expect("identity").clone() {
        let _ = out.send(ClientMsg::Identify { name, version });
    }
    inner.link.send_replace(Link::Up(out));
    let write_half = stream.clone();
    let writer = tokio::spawn(async move {
        let mut tx = &*write_half;
        while let Some(msg) = queue.recv().await {
            if write_frame_async(&mut tx, &msg).await.is_err() {
                break;
            }
        }
    });
    let mut pause = Duration::from_millis(200);
    let mut rx = &*stream;
    while let Ok(Some(msg)) = read_frame_async::<_, ServerMsg>(&mut rx, MAX_FRAME).await {
        match msg {
            ServerMsg::Response { id, result } => {
                if let Some(reply) = inner.pending.lock().expect("pending").remove(&id) {
                    let _ = reply.send(result);
                }
            }
            ServerMsg::Event { event } => inner.broadcast(event),
            ServerMsg::Handover { reconnect_after_ms } => {
                pause = Duration::from_millis(u64::from(reconnect_after_ms));
                inner.link.send_replace(Link::Reconnecting);
            }
            ServerMsg::Welcome { .. } => {}
            ServerMsg::Refused { reason } => {
                tracing::warn!("the Graft app closed this connection: {reason}")
            }
        }
    }
    writer.abort();
    pause
}

#[async_trait::async_trait]
impl EngineApi for IpcEngine {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>> {
        self.rpc(ApiCall::SearchNodes { q }).await
    }
    async fn describe_node(&self, ty: types::NodeTypeRef) -> Result<types::NodeSpec> {
        self.rpc(ApiCall::DescribeNode { ty }).await
    }
    async fn list_documents(&self) -> Result<Vec<DocInfo>> {
        self.rpc(ApiCall::ListDocuments).await
    }
    async fn open_document(&self, src: DocSource) -> Result<DocId> {
        self.rpc(ApiCall::OpenDocument { src }).await
    }
    async fn save_document(&self, doc: DocId, path: Option<PathBuf>) -> Result<PathBuf> {
        self.rpc(ApiCall::SaveDocument { doc, path }).await
    }
    async fn get_graph(&self, doc: DocId) -> Result<(graph::Revision, graph::GraphDoc)> {
        self.rpc(ApiCall::GetGraph { doc }).await
    }
    async fn edit_graph(
        &self,
        doc: DocId,
        tx: graph::Transaction,
        base: Option<graph::Revision>,
        origin: graph::Origin,
    ) -> Result<graph::Applied> {
        self.rpc(ApiCall::EditGraph {
            doc,
            tx,
            base,
            origin,
        })
        .await
    }
    async fn set_selection(
        &self,
        doc: DocId,
        op: graph::SelectOp,
        origin: graph::Origin,
    ) -> Result<graph::Selection> {
        self.rpc(ApiCall::SetSelection { doc, op, origin }).await
    }
    async fn undo(&self, doc: DocId, origin: graph::Origin) -> Result<Option<graph::Revision>> {
        self.rpc(ApiCall::Undo { doc, origin }).await
    }
    async fn redo(&self, doc: DocId, origin: graph::Origin) -> Result<Option<graph::Revision>> {
        self.rpc(ApiCall::Redo { doc, origin }).await
    }
    async fn validate(&self, src: GraphSource) -> Result<graph::Diagnostics> {
        self.rpc(ApiCall::Validate { src }).await
    }
    async fn run(&self, req: RunRequest) -> Result<Vec<JobId>> {
        self.rpc(ApiCall::Run { req }).await
    }
    async fn cancel(&self, job: JobId) -> Result<()> {
        self.rpc(ApiCall::Cancel { job }).await
    }
    async fn job_status(&self, job: JobId) -> Result<JobSnapshot> {
        self.rpc(ApiCall::JobStatus { job }).await
    }
    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>> {
        self.rpc(ApiCall::Outputs { job }).await
    }
    async fn list_outputs(&self, q: OutputQuery) -> Result<OutputsPage> {
        self.rpc(ApiCall::ListOutputs { q }).await
    }
    async fn mark_outputs(&self, paths: Vec<PathBuf>, mark: Option<OutputMark>) -> Result<()> {
        self.rpc(ApiCall::MarkOutputs { paths, mark }).await
    }
    async fn storage(&self) -> Result<StorageState> {
        self.rpc(ApiCall::Storage).await
    }
    async fn clear_storage(&self, part: StoragePart) -> Result<StorageCleared> {
        self.rpc(ApiCall::ClearStorage { part }).await
    }
    async fn details_files(&self, set: Option<bool>) -> Result<bool> {
        self.rpc(ApiCall::DetailsFiles { set }).await
    }
    async fn queue(&self, action: QueueAction, origin: graph::Origin) -> Result<QueueStatus> {
        self.rpc(ApiCall::Queue { action, origin }).await
    }
    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>> {
        self.rpc(ApiCall::ListModels { q }).await
    }
    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>> {
        self.rpc(ApiCall::ListRecipes).await
    }
    async fn list_variables(&self) -> Result<Vec<graft_core::VariableName>> {
        self.rpc(ApiCall::ListVariables).await
    }
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision> {
        self.rpc(ApiCall::RequestApproval { req }).await
    }
    async fn close_document(&self, doc: DocId) -> Result<()> {
        self.rpc(ApiCall::CloseDocument { doc }).await
    }
    async fn set_active_document(&self, doc: DocId) -> Result<()> {
        self.rpc(ApiCall::SetActiveDocument { doc }).await
    }
    async fn locate_file(
        &self,
        doc: DocId,
        target: FileTarget,
        file: PathBuf,
        origin: graph::Origin,
    ) -> Result<graph::Applied> {
        self.rpc(ApiCall::LocateFile {
            doc,
            target,
            file,
            origin,
        })
        .await
    }
    async fn export_workflow(&self, doc: DocId, target: PathBuf) -> Result<BundleReport> {
        self.rpc(ApiCall::ExportWorkflow { doc, target }).await
    }
    async fn import_workflow(&self, bundle: PathBuf, dest: Option<PathBuf>) -> Result<DocId> {
        self.rpc(ApiCall::ImportWorkflow { bundle, dest }).await
    }
    async fn asset_report(&self, req: RunRequest) -> Result<AssetReport> {
        self.rpc(ApiCall::AssetReport { req }).await
    }
    async fn asset_call(&self, asset: types::AssetCall) -> Result<types::AssetReply> {
        let asset = Box::new(asset);
        self.rpc(ApiCall::AssetCall { asset }).await
    }
    async fn list_plugins(&self) -> Result<Vec<PluginInfo>> {
        self.rpc(ApiCall::ListPlugins).await
    }
    async fn reload_plugins(&self, opts: ReloadOptions) -> Result<ReloadReport> {
        self.rpc(ApiCall::ReloadPlugins { opts }).await
    }
    async fn add_plugin(&self, req: AddPlugin) -> Result<PluginAction> {
        self.rpc(ApiCall::AddPlugin { req }).await
    }
    async fn update_plugin(&self, name: String) -> Result<PluginAction> {
        self.rpc(ApiCall::UpdatePlugin { name }).await
    }
    async fn remove_plugin(&self, name: String) -> Result<PluginAction> {
        self.rpc(ApiCall::RemovePlugin { name }).await
    }
    async fn list_declared_models(&self) -> Result<Vec<graft_core::DeclaredModelInfo>> {
        self.rpc(ApiCall::ListDeclaredModels).await
    }
    async fn list_model_cards(&self) -> Result<Vec<graft_core::ModelCardInfo>> {
        self.rpc(ApiCall::ListModelCards).await
    }
    async fn installed_models(&self) -> Result<graft_core::InstalledModels> {
        self.rpc(ApiCall::InstalledModels).await
    }
    async fn trash_models(&self, req: graft_core::TrashModels) -> Result<graft_core::TrashReport> {
        self.rpc(ApiCall::TrashModels { req }).await
    }
    async fn restore_models(&self, id: String) -> Result<graft_core::TrashedModels> {
        self.rpc(ApiCall::RestoreModels { id }).await
    }
    async fn download_models(
        &self,
        req: graft_core::ModelDownloadRequest,
    ) -> Result<graft_core::ModelDownloadReport> {
        self.rpc(ApiCall::DownloadModels { req }).await
    }
    async fn cancel_model_download(&self, plugin: String, model: String) -> Result<bool> {
        self.rpc(ApiCall::CancelModelDownload { plugin, model })
            .await
    }
    async fn prepare_plan(
        &self,
        req: graft_core::PrepareRequest,
    ) -> Result<graft_core::PreparePlan> {
        self.rpc(ApiCall::PreparePlan { req }).await
    }
    async fn prepare(&self, req: graft_core::PrepareRequest) -> Result<graft_core::Preparation> {
        self.rpc(ApiCall::Prepare { req }).await
    }
    async fn prepare_control(
        &self,
        id: String,
        action: graft_core::PrepareAction,
    ) -> Result<graft_core::Preparation> {
        self.rpc(ApiCall::PrepareControl { id, action }).await
    }
    async fn list_preparations(&self) -> Result<Vec<graft_core::Preparation>> {
        self.rpc(ApiCall::ListPreparations).await
    }
    async fn plugin_versions(&self, source: String) -> Result<PluginVersions> {
        self.rpc(ApiCall::PluginVersions { source }).await
    }
    async fn resolve_plugin(&self, req: ResolvePlugin) -> Result<ResolvedPlugin> {
        self.rpc(ApiCall::ResolvePlugin { req }).await
    }
    async fn plugin_capabilities(
        &self,
        req: graft_core::CapabilityRequest,
    ) -> Result<graft_core::PluginCapabilities> {
        self.rpc(ApiCall::PluginCapabilities { req }).await
    }
    async fn plugin_gc(
        &self,
        apply: bool,
        origin: graft_core::graph::Origin,
    ) -> Result<graft_core::PluginGcReport> {
        self.rpc(ApiCall::PluginGc { apply, origin }).await
    }
    async fn check_plugins(&self, graph: GraphSource) -> Result<PluginCheck> {
        self.rpc(ApiCall::CheckPlugins { graph }).await
    }
    async fn sync_plugins(&self, req: PluginSync) -> Result<SyncReport> {
        self.rpc(ApiCall::SyncPlugins { req }).await
    }
    async fn export_workflow_with(
        &self,
        doc: DocId,
        target: PathBuf,
        opts: ExportOptions,
    ) -> Result<BundleReport> {
        self.rpc(ApiCall::ExportWorkflowWith { doc, target, opts })
            .await
    }
    async fn card_views(&self, doc: DocId) -> Result<graft_core::CardViews> {
        self.rpc(ApiCall::CardViews { doc }).await
    }
    async fn rename_document(&self, doc: DocId, name: String) -> Result<PathBuf> {
        self.rpc(ApiCall::RenameDocument { doc, name }).await
    }
    fn templates_folder(&self) -> Option<PathBuf> {
        Some(graft_core::templates::own::folder(&self.inner.data_dir))
    }
    async fn check(&self, req: CheckRequest) -> Result<CheckReport> {
        self.rpc(ApiCall::Check { req }).await
    }
    async fn read_graph(&self, doc: DocId, query: graph::GraphQuery) -> Result<graph::GraphPart> {
        self.rpc(ApiCall::ReadGraph { doc, query }).await
    }
    async fn describe_subgraph(&self, doc: DocId, id: String) -> Result<graph::SubgraphAbout> {
        self.rpc(ApiCall::DescribeSubgraph { doc, id }).await
    }
    async fn changes_since(
        &self,
        doc: DocId,
        since: graph::Revision,
    ) -> Result<graph::ChangesSince> {
        self.rpc(ApiCall::ChangesSince { doc, since }).await
    }
    async fn preview_edit(
        &self,
        doc: DocId,
        tx: graph::Transaction,
        base: Option<graph::Revision>,
        origin: graph::Origin,
    ) -> Result<graph::Applied> {
        self.rpc(ApiCall::PreviewEdit {
            doc,
            tx,
            base,
            origin,
        })
        .await
    }
    async fn edit_changes(&self, doc: DocId, edit: String) -> Result<graph::EditChanges> {
        self.rpc(ApiCall::EditChanges { doc, edit }).await
    }
    async fn undo_edit(
        &self,
        doc: DocId,
        edit: String,
        base: Option<graph::Revision>,
        origin: graph::Origin,
        turn: Option<graph::CoalesceKey>,
        preview: bool,
    ) -> Result<graph::Undone> {
        self.rpc(ApiCall::UndoEdit {
            doc,
            edit,
            base,
            origin,
            turn,
            preview,
        })
        .await
    }
    async fn find_models(&self, req: ModelFind) -> Result<Vec<FoundModel>> {
        self.rpc(ApiCall::FindModels { req }).await
    }
    async fn import_model(&self, req: graft_core::ImportModel) -> Result<ImportReport> {
        self.rpc(ApiCall::ImportModel { req }).await
    }
    async fn find_results(&self, req: ResultFind) -> Result<Vec<FoundResult>> {
        self.rpc(ApiCall::FindResults { req }).await
    }
    async fn list_runs(&self, q: RunQuery) -> Result<RunsPage> {
        self.rpc(ApiCall::ListRuns { q }).await
    }
    async fn control_runs(&self, req: RunsControl) -> Result<RunsChanged> {
        self.rpc(ApiCall::ControlRuns { req }).await
    }
    async fn run_log(&self, job: JobId, lines: u32) -> Result<RunLog> {
        self.rpc(ApiCall::RunLog { job, lines }).await
    }
    async fn memory(&self, req: MemoryAsk) -> Result<MemoryReport> {
        self.rpc(ApiCall::Memory { req }).await
    }
    async fn open_workflow(&self, path: PathBuf) -> Result<OpenedFile> {
        self.rpc(ApiCall::OpenWorkflow { path }).await
    }
    async fn copy_document(&self, doc: DocId) -> Result<DocId> {
        self.rpc(ApiCall::CopyDocument { doc }).await
    }
    async fn compare_document(&self, doc: DocId, with: CompareWith) -> Result<Compared> {
        self.rpc(ApiCall::CompareDocument { doc, with }).await
    }
    async fn list_workflows(&self) -> Result<Vec<SavedWorkflow>> {
        self.rpc(ApiCall::ListWorkflows).await
    }
    async fn put_away(&self, doc: DocId) -> Result<PutAway> {
        self.rpc(ApiCall::PutAway { doc }).await
    }
    fn subscribe(&self) -> EventStream {
        let (tx, rx) = async_channel::unbounded();
        self.inner.subscribers.lock().expect("subscribers").push(tx);
        if !self.inner.wants_events.swap(true, Ordering::SeqCst)
            && let Link::Up(out) = &*self.inner.link.borrow()
        {
            let _ = out.send(ClientMsg::Subscribe);
        }
        rx
    }
}
