//! `EngineApi` for the in-process engine: each method calls the module that owns the work.

use super::LocalEngine;
use crate::{
    util::other, ApprovalDecision, BundleReport, FileTarget, ApprovalRequest, CoreError, DocId, DocInfo, DocSource, EngineApi, EventStream, GraphSource, ModelEntry, ModelQuery, NodeQuery,
    NodeSummary, RecipeInfo, Result, RunRequest,
};
use graft_engine::{JobId, JobSnapshot, OutputRecord};
use graft_graph::{Applied, Diagnostics, GraphDoc, Origin, Revision, SelectOp, Selection, Transaction};
use graft_types::{NodeSpec, NodeTypeRef};
use std::path::PathBuf;

#[async_trait::async_trait]
impl EngineApi for LocalEngine {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>> {
        self.nodes.get().try_search(&q, &*self.model_types()).map_err(|e| other(e.to_string()))
    }

    async fn describe_node(&self, ty: NodeTypeRef) -> Result<NodeSpec> {
        // A plugin's subgraph node (FaceDetailer) is described by its document's interface.
        let reg = self.nodes.get();
        let spec = reg.resolve(&ty).or_else(|| graft_graph::resolve_spec(&*reg, &*self.models, &ty));
        spec.map(|s| (*s).clone()).ok_or(CoreError::UnknownNodeType { ty: ty.to_string() })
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

    async fn edit_graph(&self, doc: DocId, tx: Transaction, base: Option<Revision>, origin: Origin) -> Result<Applied> {
        self.edit(&doc, tx, base, origin)
    }

    async fn set_selection(&self, doc: DocId, op: SelectOp, _origin: Origin) -> Result<Selection> {
        self.select(&doc, op)
    }

    async fn undo(&self, doc: DocId, _origin: Origin) -> Result<Option<Revision>> {
        self.step_history(&doc, false)
    }

    async fn redo(&self, doc: DocId, _origin: Origin) -> Result<Option<Revision>> {
        self.step_history(&doc, true)
    }

    async fn validate(&self, src: GraphSource) -> Result<Diagnostics> {
        match src {
            GraphSource::Doc { doc } => {
                let mut d = self.with_session(&doc, |s| s.validate()).ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
                let (_, graph) = self.graph_of(&doc)?;
                d.0.extend(self.file_diagnostics(&graph, self.doc_dir(&doc).as_deref()));
                d.label_ports(&graph, &*self.specs());
                Ok(d)
            }
            GraphSource::Graph { graph } => Ok(self.new_session(graph).1.diagnostics),
            GraphSource::Recipe { slug } => Ok(self.new_session(self.recipe_graph(&slug)?.0).1.diagnostics),
        }
    }

    async fn run(&self, req: RunRequest) -> Result<Vec<JobId>> {
        self.run_jobs(req).await
    }

    async fn cancel(&self, job: JobId) -> Result<()> {
        self.runtime.snapshot(&job).ok_or_else(|| CoreError::UnknownJob { job: job.clone() })?;
        self.runtime.cancel(&job);
        Ok(())
    }

    async fn job_status(&self, job: JobId) -> Result<JobSnapshot> {
        self.runtime.snapshot(&job).ok_or(CoreError::UnknownJob { job })
    }

    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>> {
        self.runtime.snapshot(&job).map(|s| s.outputs).ok_or(CoreError::UnknownJob { job })
    }

    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>> {
        Ok(self.models.list(&q))
    }

    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>> {
        Ok(self.recipes())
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

    async fn locate_file(&self, doc: DocId, target: FileTarget, file: PathBuf, origin: Origin) -> Result<Applied> {
        self.locate_input(&doc, &target, &file, origin)
    }

    async fn export_workflow(&self, doc: DocId, target: PathBuf) -> Result<BundleReport> {
        self.export_bundle(&doc, &target)
    }

    async fn import_workflow(&self, bundle: PathBuf, dest: Option<PathBuf>) -> Result<DocId> {
        self.import_bundle(&bundle, dest)
    }

    async fn model_state(&self) -> Result<graft_engine::MemoryState> {
        Ok(self.runtime.memory_state())
    }

    async fn free_vram(&self, mode: graft_protocol::FreeMode, target_free_gb: Option<f64>) -> Result<graft_engine::FreeReport> {
        let target = target_free_gb.map(|gb| (gb.max(0.0) * (1u64 << 30) as f64) as u64);
        self.runtime.free_vram(mode, target).await.map_err(other)
    }

    async fn unload_all(&self) -> Result<()> {
        self.runtime.unload_all().await.map_err(other)
    }

    async fn unload_model(&self, env: String, key: String) -> Result<()> {
        match self.runtime.unload_model(&env, &key).await.map_err(other)? {
            true => Ok(()),
            false => Err(other(format!("no worker of environment {env} is running"))),
        }
    }

    async fn list_plugins(&self) -> Result<Vec<crate::PluginInfo>> {
        Ok(self.plugin_infos())
    }

    async fn list_declared_models(&self) -> Result<Vec<crate::DeclaredModelInfo>> {
        Ok(self.declared_models())
    }

    async fn download_models(&self, req: crate::ModelDownloadRequest) -> Result<crate::ModelDownloadReport> {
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

    async fn plugin_capabilities(&self, req: crate::CapabilityRequest) -> Result<crate::PluginCapabilities> {
        self.plugin_capabilities_of(req).await
    }

    async fn plugin_gc(&self, apply: bool, origin: graft_graph::Origin) -> Result<crate::PluginGcReport> {
        self.plugin_gc_run(apply, origin).await
    }

    async fn check_plugins(&self, graph: GraphSource) -> Result<crate::PluginCheck> {
        let doc = self.graph_for(&graph).await?;
        Ok(self.check_requires(&doc.requires))
    }

    async fn sync_plugins(&self, req: crate::PluginSync) -> Result<crate::SyncReport> {
        self.sync_plugins_req(req).await
    }

    async fn export_workflow_with(&self, doc: DocId, target: PathBuf, opts: crate::ExportOptions) -> Result<crate::BundleReport> {
        self.export_bundle_with(&doc, &target, &opts)
    }

    fn subscribe(&self) -> EventStream {
        self.stream()
    }
}
