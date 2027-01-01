//! An engine that re-targets: the headless core first, the app's engine after a handover. The MCP
//! session keeps one `EngineApi` object across the switch; document ids the agent already holds are
//! translated to the app's ids, and subscribers keep one event stream.

use async_channel::{Receiver, Sender};
use graft_core::{
    AddPlugin, ApprovalDecision, ApprovalRequest, BundleReport, DocId, DocInfo, DocSource,
    EngineApi, EngineEvent, EventStream, FileTarget, GraphSource, JobId, JobSnapshot, ModelEntry,
    ModelQuery, NodeQuery, NodeSummary, OutputRecord, PluginAction, PluginInfo, RecipeInfo,
    ReloadOptions, ReloadReport, Result, RunRequest,
    graph::{
        Applied, ChangesSince, Diagnostics, EditChanges, GraphDoc, GraphPart, GraphQuery, Origin,
        Revision, SelectOp, Selection, SubgraphAbout, Transaction, Undone,
    },
    types::{NodeSpec, NodeTypeRef},
};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
};
use tokio::task::JoinHandle;

type Subscribers = Arc<Mutex<Vec<Sender<EngineEvent>>>>;

pub struct SwitchEngine {
    current: RwLock<Arc<dyn EngineApi>>,
    aliases: RwLock<HashMap<DocId, DocId>>,
    subscribers: Subscribers,
    pump: Mutex<Option<JoinHandle<()>>>,
}

fn publish(subscribers: &Subscribers, event: EngineEvent) {
    subscribers
        .lock()
        .expect("subscribers lock")
        .retain(|s| s.try_send(event.clone()).is_ok());
}

impl SwitchEngine {
    /// Must be called inside a tokio runtime (the event pump is a task).
    pub fn new(first: Arc<dyn EngineApi>) -> Arc<Self> {
        let this = Arc::new(Self {
            current: RwLock::new(first.clone()),
            aliases: RwLock::default(),
            subscribers: Arc::default(),
            pump: Mutex::new(None),
        });
        this.start_pump(first.subscribe());
        this
    }

    /// Continues on `next`. `aliases` maps the document ids of the old engine to the new one's.
    /// Subscribers are told the recipe, model and asset lists may differ.
    pub fn switch(&self, next: Arc<dyn EngineApi>, aliases: HashMap<DocId, DocId>) {
        *self.aliases.write().expect("aliases lock") = aliases;
        *self.current.write().expect("engine lock") = next.clone();
        self.start_pump(next.subscribe());
        publish(&self.subscribers, EngineEvent::RecipesChanged);
        publish(&self.subscribers, EngineEvent::ModelsChanged);
        publish(
            &self.subscribers,
            EngineEvent::AssetsChanged { ids: Vec::new() },
        );
    }

    fn start_pump(&self, events: EventStream) {
        let subscribers = self.subscribers.clone();
        let task = tokio::spawn(async move {
            while let Ok(event) = events.recv().await {
                publish(&subscribers, event);
            }
        });
        if let Some(old) = self.pump.lock().expect("pump lock").replace(task) {
            old.abort();
        }
    }

    fn engine(&self) -> Arc<dyn EngineApi> {
        self.current.read().expect("engine lock").clone()
    }

    fn doc(&self, doc: DocId) -> DocId {
        self.aliases
            .read()
            .expect("aliases lock")
            .get(&doc)
            .cloned()
            .unwrap_or(doc)
    }

    fn source(&self, src: GraphSource) -> GraphSource {
        match src {
            GraphSource::Doc { doc } => GraphSource::Doc { doc: self.doc(doc) },
            other => other,
        }
    }
}

impl Drop for SwitchEngine {
    fn drop(&mut self) {
        if let Some(task) = self.pump.lock().expect("pump lock").take() {
            task.abort();
        }
    }
}

#[async_trait::async_trait]
impl EngineApi for SwitchEngine {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>> {
        self.engine().search_nodes(q).await
    }
    async fn describe_node(&self, ty: NodeTypeRef) -> Result<NodeSpec> {
        self.engine().describe_node(ty).await
    }
    async fn list_documents(&self) -> Result<Vec<DocInfo>> {
        self.engine().list_documents().await
    }
    async fn open_document(&self, src: DocSource) -> Result<DocId> {
        self.engine().open_document(src).await
    }
    async fn save_document(&self, doc: DocId, path: Option<PathBuf>) -> Result<PathBuf> {
        self.engine().save_document(self.doc(doc), path).await
    }
    async fn get_graph(&self, doc: DocId) -> Result<(Revision, GraphDoc)> {
        self.engine().get_graph(self.doc(doc)).await
    }
    async fn edit_graph(
        &self,
        doc: DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<Applied> {
        self.engine()
            .edit_graph(self.doc(doc), tx, base, origin)
            .await
    }
    async fn set_selection(&self, doc: DocId, op: SelectOp, origin: Origin) -> Result<Selection> {
        self.engine().set_selection(self.doc(doc), op, origin).await
    }
    async fn undo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>> {
        self.engine().undo(self.doc(doc), origin).await
    }
    async fn redo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>> {
        self.engine().redo(self.doc(doc), origin).await
    }
    async fn validate(&self, src: GraphSource) -> Result<Diagnostics> {
        self.engine().validate(self.source(src)).await
    }
    async fn run(&self, mut req: RunRequest) -> Result<Vec<JobId>> {
        req.source = self.source(req.source);
        self.engine().run(req).await
    }
    async fn cancel(&self, job: JobId) -> Result<()> {
        self.engine().cancel(job).await
    }
    async fn job_status(&self, job: JobId) -> Result<JobSnapshot> {
        self.engine().job_status(job).await
    }
    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>> {
        self.engine().outputs(job).await
    }
    async fn list_outputs(&self, q: graft_core::OutputQuery) -> Result<graft_core::OutputsPage> {
        self.engine().list_outputs(q).await
    }
    async fn mark_outputs(
        &self,
        paths: Vec<PathBuf>,
        mark: Option<graft_core::OutputMark>,
    ) -> Result<()> {
        self.engine().mark_outputs(paths, mark).await
    }
    async fn storage(&self) -> Result<graft_core::StorageState> {
        self.engine().storage().await
    }
    async fn clear_storage(
        &self,
        part: graft_core::StoragePart,
    ) -> Result<graft_core::StorageCleared> {
        self.engine().clear_storage(part).await
    }
    async fn details_files(&self, set: Option<bool>) -> Result<bool> {
        self.engine().details_files(set).await
    }
    async fn queue(
        &self,
        action: graft_core::QueueAction,
        origin: Origin,
    ) -> Result<graft_core::QueueStatus> {
        self.engine().queue(action, origin).await
    }
    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>> {
        self.engine().list_models(q).await
    }
    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>> {
        self.engine().list_recipes().await
    }
    async fn list_variables(&self) -> Result<Vec<graft_core::VariableName>> {
        self.engine().list_variables().await
    }
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision> {
        self.engine().request_approval(req).await
    }
    async fn close_document(&self, doc: DocId) -> Result<()> {
        self.engine().close_document(self.doc(doc)).await
    }
    async fn set_active_document(&self, doc: DocId) -> Result<()> {
        self.engine().set_active_document(self.doc(doc)).await
    }
    async fn locate_file(
        &self,
        doc: DocId,
        target: FileTarget,
        file: PathBuf,
        origin: Origin,
    ) -> Result<Applied> {
        self.engine()
            .locate_file(self.doc(doc), target, file, origin)
            .await
    }
    async fn export_workflow(&self, doc: DocId, target: PathBuf) -> Result<BundleReport> {
        self.engine().export_workflow(self.doc(doc), target).await
    }
    async fn import_workflow(&self, bundle: PathBuf, dest: Option<PathBuf>) -> Result<DocId> {
        self.engine().import_workflow(bundle, dest).await
    }
    async fn asset_report(&self, mut req: RunRequest) -> Result<graft_core::AssetReport> {
        req.source = self.source(req.source);
        self.engine().asset_report(req).await
    }
    async fn asset_call(
        &self,
        call: graft_core::types::AssetCall,
    ) -> Result<graft_core::types::AssetReply> {
        self.engine().asset_call(call).await
    }
    async fn list_plugins(&self) -> Result<Vec<PluginInfo>> {
        self.engine().list_plugins().await
    }
    async fn reload_plugins(&self, opts: ReloadOptions) -> Result<ReloadReport> {
        self.engine().reload_plugins(opts).await
    }
    async fn add_plugin(&self, req: AddPlugin) -> Result<PluginAction> {
        self.engine().add_plugin(req).await
    }
    async fn update_plugin(&self, name: String) -> Result<PluginAction> {
        self.engine().update_plugin(name).await
    }
    async fn remove_plugin(&self, name: String) -> Result<PluginAction> {
        self.engine().remove_plugin(name).await
    }
    async fn list_declared_models(&self) -> Result<Vec<graft_core::DeclaredModelInfo>> {
        self.engine().list_declared_models().await
    }
    async fn list_model_cards(&self) -> Result<Vec<graft_core::ModelCardInfo>> {
        self.engine().list_model_cards().await
    }
    async fn installed_models(&self) -> Result<graft_core::InstalledModels> {
        self.engine().installed_models().await
    }
    async fn trash_models(&self, req: graft_core::TrashModels) -> Result<graft_core::TrashReport> {
        self.engine().trash_models(req).await
    }
    async fn restore_models(&self, id: String) -> Result<graft_core::TrashedModels> {
        self.engine().restore_models(id).await
    }
    async fn download_models(
        &self,
        req: graft_core::ModelDownloadRequest,
    ) -> Result<graft_core::ModelDownloadReport> {
        self.engine().download_models(req).await
    }
    async fn cancel_model_download(&self, plugin: String, model: String) -> Result<bool> {
        self.engine().cancel_model_download(plugin, model).await
    }
    async fn prepare_plan(
        &self,
        req: graft_core::PrepareRequest,
    ) -> Result<graft_core::PreparePlan> {
        self.engine().prepare_plan(req).await
    }
    async fn prepare(&self, req: graft_core::PrepareRequest) -> Result<graft_core::Preparation> {
        self.engine().prepare(req).await
    }
    async fn prepare_control(
        &self,
        id: String,
        action: graft_core::PrepareAction,
    ) -> Result<graft_core::Preparation> {
        self.engine().prepare_control(id, action).await
    }
    async fn list_preparations(&self) -> Result<Vec<graft_core::Preparation>> {
        self.engine().list_preparations().await
    }
    async fn plugin_versions(&self, source: String) -> Result<graft_core::PluginVersions> {
        self.engine().plugin_versions(source).await
    }
    async fn resolve_plugin(
        &self,
        req: graft_core::ResolvePlugin,
    ) -> Result<graft_core::ResolvedPlugin> {
        self.engine().resolve_plugin(req).await
    }
    async fn plugin_capabilities(
        &self,
        req: graft_core::CapabilityRequest,
    ) -> Result<graft_core::PluginCapabilities> {
        self.engine().plugin_capabilities(req).await
    }
    async fn plugin_gc(
        &self,
        apply: bool,
        origin: graft_graph::Origin,
    ) -> Result<graft_core::PluginGcReport> {
        self.engine().plugin_gc(apply, origin).await
    }
    async fn check_plugins(&self, graph: GraphSource) -> Result<graft_core::PluginCheck> {
        self.engine().check_plugins(self.source(graph)).await
    }
    async fn sync_plugins(
        &self,
        mut req: graft_core::PluginSync,
    ) -> Result<graft_core::SyncReport> {
        req.graph = self.source(req.graph);
        self.engine().sync_plugins(req).await
    }
    async fn export_workflow_with(
        &self,
        doc: DocId,
        target: PathBuf,
        opts: graft_core::ExportOptions,
    ) -> Result<BundleReport> {
        self.engine()
            .export_workflow_with(self.doc(doc), target, opts)
            .await
    }
    async fn card_views(&self, doc: DocId) -> Result<graft_core::CardViews> {
        self.engine().card_views(self.doc(doc)).await
    }
    async fn rename_document(&self, doc: DocId, name: String) -> Result<PathBuf> {
        self.engine().rename_document(self.doc(doc), name).await
    }
    fn templates_folder(&self) -> Option<PathBuf> {
        self.engine().templates_folder()
    }
    async fn check(&self, mut req: graft_core::CheckRequest) -> Result<graft_core::CheckReport> {
        req.source = self.source(req.source);
        self.engine().check(req).await
    }
    async fn read_graph(&self, doc: DocId, query: GraphQuery) -> Result<GraphPart> {
        self.engine().read_graph(self.doc(doc), query).await
    }
    async fn describe_subgraph(&self, doc: DocId, id: String) -> Result<SubgraphAbout> {
        self.engine().describe_subgraph(self.doc(doc), id).await
    }
    async fn changes_since(&self, doc: DocId, since: Revision) -> Result<ChangesSince> {
        self.engine().changes_since(self.doc(doc), since).await
    }
    async fn preview_edit(
        &self,
        doc: DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<Applied> {
        self.engine()
            .preview_edit(self.doc(doc), tx, base, origin)
            .await
    }
    async fn edit_changes(&self, doc: DocId, edit: String) -> Result<EditChanges> {
        self.engine().edit_changes(self.doc(doc), edit).await
    }
    async fn undo_edit(
        &self,
        doc: DocId,
        edit: String,
        base: Option<Revision>,
        origin: Origin,
        turn: Option<graft_core::graph::CoalesceKey>,
        preview: bool,
    ) -> Result<Undone> {
        self.engine()
            .undo_edit(self.doc(doc), edit, base, origin, turn, preview)
            .await
    }
    async fn find_models(&self, req: graft_core::ModelFind) -> Result<Vec<graft_core::FoundModel>> {
        self.engine().find_models(req).await
    }
    async fn import_model(&self, req: graft_core::ImportModel) -> Result<graft_core::ImportReport> {
        self.engine().import_model(req).await
    }
    async fn find_results(
        &self,
        req: graft_core::ResultFind,
    ) -> Result<Vec<graft_core::FoundResult>> {
        self.engine().find_results(req).await
    }
    async fn list_runs(&self, q: graft_core::RunQuery) -> Result<graft_core::RunsPage> {
        self.engine().list_runs(q).await
    }
    async fn control_runs(&self, req: graft_core::RunsControl) -> Result<graft_core::RunsChanged> {
        self.engine().control_runs(req).await
    }
    async fn run_log(&self, job: JobId, lines: u32) -> Result<graft_core::RunLog> {
        self.engine().run_log(job, lines).await
    }
    async fn memory(&self, req: graft_core::MemoryAsk) -> Result<graft_core::MemoryReport> {
        self.engine().memory(req).await
    }
    async fn open_workflow(&self, path: PathBuf) -> Result<graft_core::OpenedFile> {
        self.engine().open_workflow(path).await
    }
    async fn copy_document(&self, doc: DocId) -> Result<DocId> {
        self.engine().copy_document(self.doc(doc)).await
    }
    async fn compare_document(
        &self,
        doc: DocId,
        with: graft_core::CompareWith,
    ) -> Result<graft_core::Compared> {
        use graft_core::CompareWith;
        let with = match with {
            CompareWith::Doc { doc } => CompareWith::Doc { doc: self.doc(doc) },
            other => other,
        };
        self.engine().compare_document(self.doc(doc), with).await
    }
    async fn list_workflows(&self) -> Result<Vec<graft_core::SavedWorkflow>> {
        self.engine().list_workflows().await
    }
    async fn put_away(&self, doc: DocId) -> Result<graft_core::PutAway> {
        self.engine().put_away(self.doc(doc)).await
    }
    fn subscribe(&self) -> EventStream {
        let (tx, rx): (Sender<EngineEvent>, Receiver<EngineEvent>) = async_channel::unbounded();
        self.subscribers.lock().expect("subscribers lock").push(tx);
        rx
    }
}
