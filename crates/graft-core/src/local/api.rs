//! `EngineApi` for the in-process engine: each method calls the module that owns the work.

use super::{LocalEngine, run::Source};
use crate::{
    ApprovalDecision, ApprovalRequest, BundleReport, CoreError, DocId, DocInfo, DocSource,
    EngineApi, EventStream, FileTarget, GraphSource, ModelEntry, ModelQuery, NodeQuery,
    NodeSummary, Preparation, PrepareAction, PreparePlan, PrepareRequest, RecipeInfo, Result,
    RunRequest, StoragePart, util::other,
};
use crate::{
    CheckReport, CheckRequest, FoundModel, ImportModel, ImportReport, ModelFind, QueueAction,
    QueueStatus, not_built,
};
use graft_engine::{
    JobId, JobSnapshot, JobStatus, OutputRecord, PauseReason, QueuePause, StorageCleared,
    StorageState,
};
use graft_graph::{
    Applied, ChangesSince, Diagnostics, EditChanges, GraphDoc, GraphPart, GraphQuery, Origin,
    Revision, SelectOp, Selection, SubgraphAbout, Transaction, Undone,
};
use graft_types::{NodeSpec, NodeTypeRef};
use std::path::PathBuf;

#[async_trait::async_trait]
impl EngineApi for LocalEngine {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>> {
        self.nodes
            .get()
            .try_search(&q, &*self.model_types())
            .map_err(|e| other(e.to_string()))
    }

    async fn describe_node(&self, ty: NodeTypeRef) -> Result<NodeSpec> {
        // A plugin's subgraph node (FaceDetailer) is described by its document's interface.
        let reg = self.nodes.get();
        let ty = graft_graph::current_type(&*reg, &ty);
        let spec = reg
            .resolve(&ty)
            .or_else(|| graft_graph::resolve_spec(&*reg, &*self.models, &ty));
        spec.map(|s| (*s).clone())
            .ok_or(CoreError::UnknownNodeType { ty: ty.to_string() })
    }

    async fn list_documents(&self) -> Result<Vec<DocInfo>> {
        Ok(self.list_docs())
    }

    async fn open_document(&self, src: DocSource) -> Result<DocId> {
        self.open(src)
    }

    async fn save_document(&self, doc: DocId, path: Option<PathBuf>) -> Result<PathBuf> {
        self.save(&doc, path)
    }

    async fn get_graph(&self, doc: DocId) -> Result<(Revision, GraphDoc)> {
        self.graph_of(&doc)
    }

    async fn edit_graph(
        &self,
        doc: DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<Applied> {
        self.edit(&doc, tx, base, origin)
    }

    async fn set_selection(&self, doc: DocId, op: SelectOp, _origin: Origin) -> Result<Selection> {
        self.select(&doc, op)
    }

    async fn undo(&self, doc: DocId, _origin: Origin) -> Result<Option<Revision>> {
        self.step_history(&doc, false, None)
    }

    async fn redo(&self, doc: DocId, _origin: Origin) -> Result<Option<Revision>> {
        self.step_history(&doc, true, None)
    }

    /// The document checks plus the pre-flight a run makes (the same compile, so a graph that
    /// validates is not refused by `run`), one diagnostic per code and place at its highest severity.
    async fn validate(&self, src: GraphSource) -> Result<Diagnostics> {
        let source = self.source_graph(&src)?;
        let graph = source.graph.clone();
        let session = match &src {
            GraphSource::Doc { doc } => self
                .with_session(doc, |s| s.validation())
                .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?(
            ),
            _ => self.new_session(graph).1.diagnostics,
        };
        self.check(source, session).await
    }

    async fn run(&self, req: RunRequest) -> Result<Vec<JobId>> {
        // Never run as if nothing had been asked.
        if !req.hold.is_none() {
            return Err(not_built("a run that holds requests or files"));
        }
        self.run_jobs(req).await
    }

    async fn cancel(&self, job: JobId) -> Result<()> {
        self.runtime
            .snapshot(&job)
            .ok_or_else(|| CoreError::UnknownJob { job: job.clone() })?;
        self.cancel_runs(&[job]);
        Ok(())
    }

    async fn job_status(&self, job: JobId) -> Result<JobSnapshot> {
        let snap = self
            .runtime
            .snapshot(&job)
            .ok_or(CoreError::UnknownJob { job })?;
        // Who asks for a finished job may read its files next.
        if !matches!(
            snap.status,
            JobStatus::Queued | JobStatus::Compiling | JobStatus::Running
        ) {
            self.runtime.lease_files(&snap.outputs);
        }
        Ok(snap)
    }

    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>> {
        let snap = self
            .runtime
            .snapshot(&job)
            .ok_or(CoreError::UnknownJob { job })?;
        self.runtime.lease_files(&snap.outputs);
        Ok(snap.outputs)
    }

    async fn list_outputs(&self, q: crate::OutputQuery) -> Result<crate::OutputsPage> {
        self.page_of_outputs(q).await
    }

    async fn mark_outputs(
        &self,
        paths: Vec<PathBuf>,
        mark: Option<crate::OutputMark>,
    ) -> Result<()> {
        self.mark_saved(paths, mark).await
    }

    async fn storage(&self) -> Result<StorageState> {
        Ok(self.storage_state().await)
    }

    async fn clear_storage(&self, part: StoragePart) -> Result<StorageCleared> {
        Ok(self.clear_storage_part(part).await)
    }

    async fn queue(&self, action: QueueAction, origin: Origin) -> Result<QueueStatus> {
        let agent = matches!(origin, Origin::Mcp { .. });
        match action {
            QueueAction::Status => {}
            QueueAction::Pause => drop(self.pause_queue(agent)),
            QueueAction::Resume => {
                let theirs = |p: QueuePause| p.reason == PauseReason::User;
                if agent && self.queue_pause().is_some_and(theirs) {
                    return Err(CoreError::Denied {
                        reason: "the user paused the queue: only they resume it (Resume in the Run widget of the Graft app)".into(),
                    });
                }
                self.resume_queue().await;
            }
        }
        let jobs = self.runtime.jobs();
        let count =
            |of: &[JobStatus]| jobs.iter().filter(|j| of.contains(&j.status)).count() as u32;
        Ok(QueueStatus {
            paused: self.queue_pause(),
            running: count(&[JobStatus::Compiling, JobStatus::Running]),
            waiting: count(&[JobStatus::Queued]),
        })
    }

    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>> {
        Ok(self.models.list(&q))
    }

    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>> {
        Ok(self.recipes())
    }

    async fn list_variables(&self) -> Result<Vec<crate::VariableName>> {
        let vars = self.variables();
        let list = tokio::task::spawn_blocking(move || vars.list())
            .await
            .map_err(|e| crate::util::other(e.to_string()))?
            .map_err(|e| crate::util::other(e.to_string()))?;
        Ok(list.iter().map(crate::VariableName::from).collect())
    }

    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision> {
        self.request_approval_with(req, None).await
    }

    async fn close_document(&self, doc: DocId) -> Result<()> {
        LocalEngine::close_document(self, &doc)
    }

    async fn set_active_document(&self, doc: DocId) -> Result<()> {
        LocalEngine::set_active_document(self, &doc)
    }

    async fn locate_file(
        &self,
        doc: DocId,
        target: FileTarget,
        file: PathBuf,
        origin: Origin,
    ) -> Result<Applied> {
        self.locate_input(&doc, &target, &file, origin)
    }

    async fn export_workflow(&self, doc: DocId, target: PathBuf) -> Result<BundleReport> {
        self.export_bundle(&doc, &target)
    }

    async fn import_workflow(&self, bundle: PathBuf, dest: Option<PathBuf>) -> Result<DocId> {
        self.import_bundle(&bundle, dest)
    }

    async fn list_plugins(&self) -> Result<Vec<crate::PluginInfo>> {
        Ok(self.plugin_infos())
    }

    async fn list_declared_models(&self) -> Result<Vec<crate::DeclaredModelInfo>> {
        Ok(self.declared_models())
    }

    async fn list_model_cards(&self) -> Result<Vec<crate::ModelCardInfo>> {
        self.list_cards().await
    }

    async fn installed_models(&self) -> Result<crate::InstalledModels> {
        self.installed().await
    }

    async fn trash_models(&self, req: crate::TrashModels) -> Result<crate::TrashReport> {
        LocalEngine::trash_models(self, req).await
    }

    async fn restore_models(&self, id: String) -> Result<crate::TrashedModels> {
        LocalEngine::restore_models(self, id).await
    }

    async fn download_models(
        &self,
        req: crate::ModelDownloadRequest,
    ) -> Result<crate::ModelDownloadReport> {
        self.download_declared(req).await
    }

    async fn cancel_model_download(&self, plugin: String, model: String) -> Result<bool> {
        Ok(self.cancel_download(&plugin, &model))
    }

    async fn reload_plugins(&self, opts: crate::ReloadOptions) -> Result<crate::ReloadReport> {
        self.reload(opts).await
    }

    async fn add_plugin(&self, req: crate::AddPlugin) -> Result<crate::PluginAction> {
        self.add_plugin_from(req).await
    }

    async fn update_plugin(&self, name: String) -> Result<crate::PluginAction> {
        self.update_plugin_named(name).await
    }

    async fn remove_plugin(&self, name: String) -> Result<crate::PluginAction> {
        self.remove_plugin_named(name).await
    }

    async fn plugin_versions(&self, source: String) -> Result<crate::PluginVersions> {
        self.plugin_versions_of(source).await
    }

    async fn resolve_plugin(&self, req: crate::ResolvePlugin) -> Result<crate::ResolvedPlugin> {
        self.resolve_plugin_req(req).await
    }

    async fn plugin_capabilities(
        &self,
        req: crate::CapabilityRequest,
    ) -> Result<crate::PluginCapabilities> {
        self.plugin_capabilities_of(req).await
    }

    async fn plugin_gc(
        &self,
        apply: bool,
        origin: graft_graph::Origin,
    ) -> Result<crate::PluginGcReport> {
        self.plugin_gc_run(apply, origin).await
    }

    async fn check_plugins(&self, graph: GraphSource) -> Result<crate::PluginCheck> {
        let doc = self.graph_for(&graph).await?;
        Ok(self.check_requires(&doc.requires))
    }

    async fn sync_plugins(&self, req: crate::PluginSync) -> Result<crate::SyncReport> {
        self.sync_plugins_req(req).await
    }

    async fn rename_document(&self, doc: DocId, name: String) -> Result<PathBuf> {
        self.rename_doc(&doc, &name).await
    }

    async fn card_views(&self, doc: DocId) -> Result<crate::CardViews> {
        self.cards_of(&doc)
    }

    async fn asset_report(&self, req: RunRequest) -> Result<graft_graph::AssetReport> {
        self.report_assets(&req).await
    }

    async fn asset_call(&self, call: graft_types::AssetCall) -> Result<graft_types::AssetReply> {
        self.call_assets(call).await
    }

    async fn export_workflow_with(
        &self,
        doc: DocId,
        target: PathBuf,
        opts: crate::ExportOptions,
    ) -> Result<crate::BundleReport> {
        self.export_bundle_with(&doc, &target, &opts)
    }

    async fn prepare_plan(&self, req: PrepareRequest) -> Result<PreparePlan> {
        self.plan_preparation(&req).await
    }

    async fn prepare(&self, req: PrepareRequest) -> Result<Preparation> {
        self.prepare_workflow(req).await
    }

    async fn prepare_control(&self, id: String, action: PrepareAction) -> Result<Preparation> {
        self.control_preparation(&id, action)
    }

    async fn list_preparations(&self) -> Result<Vec<Preparation>> {
        Ok(self.preparations())
    }

    async fn check(&self, _req: CheckRequest) -> Result<CheckReport> {
        Err(not_built("a check by level"))
    }

    async fn read_graph(&self, _doc: DocId, _query: GraphQuery) -> Result<GraphPart> {
        Err(not_built("a part of a workflow"))
    }

    async fn describe_subgraph(&self, _doc: DocId, _id: String) -> Result<SubgraphAbout> {
        Err(not_built("the description of a subgraph"))
    }

    async fn changes_since(&self, _doc: DocId, _since: Revision) -> Result<ChangesSince> {
        Err(not_built("what changed since a revision"))
    }

    async fn preview_edit(
        &self,
        _doc: DocId,
        _tx: Transaction,
        _base: Option<Revision>,
        _origin: Origin,
    ) -> Result<Applied> {
        Err(not_built("the preview of an edit"))
    }

    async fn edit_changes(&self, _doc: DocId, _edit: String) -> Result<EditChanges> {
        Err(not_built("what one edit changed"))
    }

    async fn undo_edit(
        &self,
        _doc: DocId,
        _edit: String,
        _base: Option<Revision>,
        _origin: Origin,
        _preview: bool,
    ) -> Result<Undone> {
        Err(not_built("taking back one edit"))
    }

    async fn find_models(&self, _req: ModelFind) -> Result<Vec<FoundModel>> {
        Err(not_built("resolve and rescan of models"))
    }

    async fn import_model(&self, _req: ImportModel) -> Result<ImportReport> {
        Err(not_built("the import of models"))
    }

    fn subscribe(&self) -> EventStream {
        self.stream()
    }
}

impl LocalEngine {
    /// The second half of `validate`: `all` is what the document check found.
    pub(super) async fn check(&self, source: Source, mut all: Diagnostics) -> Result<Diagnostics> {
        let graph = source.graph.clone();
        all.0
            .extend(self.file_diagnostics(&graph, source.dir.as_deref()));
        all.0.extend(self.preflight(source).await?.0);
        let mut d = Diagnostics(Vec::with_capacity(all.0.len()));
        for x in all.0 {
            match d.0.iter_mut().find(|k| same_problem(k, &x)) {
                Some(kept) => kept.severity = kept.severity.max(x.severity),
                None => d.0.push(x),
            }
        }
        d.label_ports(&graph, &*self.specs());
        Ok(d)
    }
}

/// Memory control (status bar, Run menu, resident-model card): the app calls these on the in-process
/// engine. The scheduler still swaps models by itself; these are overrides, and `EngineEvent::Memory`
/// streams every change.
impl LocalEngine {
    /// VRAM and RAM used / total and every resident model (tier, size, in use, residency).
    pub async fn model_state(&self) -> Result<graft_engine::MemoryState> {
        Ok(self.runtime.memory_state())
    }

    /// Frees VRAM in every running worker: `offload` (to RAM), `unload` (out of the worker) or `trim`
    /// (offload until `target_free_gb` is free). Models in use or kept loaded stay.
    pub async fn free_vram(
        &self,
        mode: graft_protocol::FreeMode,
        target_free_gb: Option<f64>,
    ) -> Result<graft_engine::FreeReport> {
        let target = target_free_gb.map(|gb| (gb.max(0.0) * (1u64 << 30) as f64) as u64);
        self.runtime.free_vram(mode, target).await.map_err(other)
    }

    /// Unloads every model not in use, kept-loaded ones included ("Unload All Models"); says what went and
    /// what still takes memory.
    pub async fn unload_all(&self) -> Result<graft_engine::UnloadReport> {
        self.runtime.unload_all().await.map_err(other)
    }

    /// Drops the results kept for the next run ("Clear Results"); those a running job needs stay.
    pub async fn clear_results(&self) -> Result<graft_engine::ClearReport> {
        Ok(self.runtime.clear_results().await)
    }

    /// Unloads one resident model (`ResidentModel.env` and `.key` from `model_state`).
    pub async fn unload_model(&self, env: String, key: String) -> Result<()> {
        match self.runtime.unload_model(&env, &key).await.map_err(other)? {
            true => Ok(()),
            false => Err(other(format!("no worker of environment {env} is running"))),
        }
    }
}

/// Whether the document check and the compile found the same problem: same code and place. The compile
/// reports a node inlined from a plugin's subgraph node (`FaceDetailer`) on the calling node without
/// a port, its message naming the inner node: it repeats the document check's line for that port.
fn same_problem(a: &graft_graph::Diagnostic, b: &graft_graph::Diagnostic) -> bool {
    if (&a.code, &a.scope, &a.node) != (&b.code, &b.scope, &b.node) {
        return false;
    }
    match (&a.port, &b.port) {
        (Some(p), Some(q)) => p == q,
        (None, Some(_)) => a.message.contains(&b.message),
        (Some(_), None) => b.message.contains(&a.message),
        (None, None) => a.message.contains(&b.message) || b.message.contains(&a.message),
    }
}
