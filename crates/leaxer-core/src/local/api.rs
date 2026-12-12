//! `EngineApi` for the in-process engine: each method calls the module that owns the work.

use super::LocalEngine;
use crate::{
    util::other, ApprovalDecision, ApprovalRequest, CoreError, DocId, DocInfo, DocSource, EngineApi, EventStream, GraphSource, ModelEntry, ModelQuery, NodeQuery,
    NodeSummary, RecipeInfo, Result, RunRequest,
};
use leaxer_engine::{JobId, JobSnapshot, OutputRecord};
use leaxer_graph::{Applied, Diagnostics, GraphDoc, Origin, Revision, SelectOp, Selection, Transaction};
use leaxer_types::{NodeSpec, NodeTypeRef};
use std::path::PathBuf;

#[async_trait::async_trait]
impl EngineApi for LocalEngine {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>> {
        self.nodes.try_search(&q).map_err(|e| other(e.to_string()))
    }

    async fn describe_node(&self, ty: NodeTypeRef) -> Result<NodeSpec> {
        self.nodes.resolve(&ty).map(|s| (*s).clone()).ok_or(CoreError::UnknownNodeType { ty: ty.to_string() })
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
            GraphSource::Doc { doc } => self.with_session(&doc, |s| s.validate()).ok_or(CoreError::UnknownDocument { doc }),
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

    fn subscribe(&self) -> EventStream {
        self.stream()
    }
}
