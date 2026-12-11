//! In-process engine: owns documents, registries, the runtime and the tokio runtime.

use crate::*;
use leaxer_graph::Session;
use std::sync::Arc;

pub struct LocalEngine {
    pub config: Config,
    /// Headless engines (CLI, MCP without an app) never ask: they honour remembered approvals and the
    /// CLI grants of the requesting job, and deny everything else.
    pub headless: bool,
}

impl LocalEngine {
    pub fn start(config: Config, headless: bool) -> anyhow_like::Result<Arc<Self>> {
        let _ = (config, headless);
        todo!("core lane")
    }
    /// Synchronous access for the UI's render path (drawing never awaits).
    pub fn with_session<R>(&self, doc: &DocId, f: impl FnOnce(&mut Session) -> R) -> Option<R> {
        let _ = (doc, f);
        todo!("core lane")
    }
    pub fn registry(&self) -> Arc<leaxer_registry::NodeRegistry> {
        todo!("core lane")
    }
    pub fn models(&self) -> Arc<leaxer_registry::ModelRegistry> {
        todo!("core lane")
    }
}

/// Minimal error alias so this crate does not need `anyhow`.
pub mod anyhow_like {
    pub type Result<T> = std::result::Result<T, crate::CoreError>;
}

#[async_trait::async_trait]
impl EngineApi for LocalEngine {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>> {
        Ok(self.registry().search(&q))
    }
    async fn describe_node(&self, ty: leaxer_types::NodeTypeRef) -> Result<leaxer_types::NodeSpec> {
        self.registry()
            .resolve(&ty)
            .map(|s| (*s).clone())
            .ok_or(CoreError::UnknownNodeType { ty: ty.to_string() })
    }
    async fn list_documents(&self) -> Result<Vec<DocInfo>> {
        todo!("core lane")
    }
    async fn open_document(&self, src: DocSource) -> Result<DocId> {
        let _ = src;
        todo!("core lane")
    }
    async fn save_document(&self, doc: DocId, path: Option<std::path::PathBuf>) -> Result<std::path::PathBuf> {
        let _ = (doc, path);
        todo!("core lane")
    }
    async fn get_graph(&self, doc: DocId) -> Result<(leaxer_graph::Revision, leaxer_graph::GraphDoc)> {
        let _ = doc;
        todo!("core lane")
    }
    async fn edit_graph(&self, doc: DocId, tx: leaxer_graph::Transaction, base: Option<leaxer_graph::Revision>, origin: leaxer_graph::Origin) -> Result<leaxer_graph::Applied> {
        let _ = (doc, tx, base, origin);
        todo!("core lane")
    }
    async fn set_selection(&self, doc: DocId, op: leaxer_graph::SelectOp, origin: leaxer_graph::Origin) -> Result<leaxer_graph::Selection> {
        let _ = (doc, op, origin);
        todo!("core lane")
    }
    async fn undo(&self, doc: DocId, origin: leaxer_graph::Origin) -> Result<Option<leaxer_graph::Revision>> {
        let _ = (doc, origin);
        todo!("core lane")
    }
    async fn redo(&self, doc: DocId, origin: leaxer_graph::Origin) -> Result<Option<leaxer_graph::Revision>> {
        let _ = (doc, origin);
        todo!("core lane")
    }
    async fn validate(&self, src: GraphSource) -> Result<leaxer_graph::Diagnostics> {
        let _ = src;
        todo!("core lane")
    }
    async fn run(&self, req: RunRequest) -> Result<Vec<JobId>> {
        let _ = req;
        todo!("core lane")
    }
    async fn cancel(&self, job: JobId) -> Result<()> {
        let _ = job;
        todo!("core lane")
    }
    async fn job_status(&self, job: JobId) -> Result<JobSnapshot> {
        let _ = job;
        todo!("core lane")
    }
    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>> {
        let _ = job;
        todo!("core lane")
    }
    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>> {
        Ok(self.models().list(&q))
    }
    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>> {
        todo!("core lane")
    }
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision> {
        // core lane: check `<data>/approvals.json` (kind, subject hash) first, then, headless, the
        // CLI grants of the job that raised `req` (origin `Cli` only).
        if self.headless {
            return Ok(ApprovalDecision::Denied {
                reason: Some(format!(
                    "{}: not approved. Approve it once in the Leaxer app with \"remember\", or pass --approve {} to leaxer run",
                    req.summary,
                    req.kind.tag()
                )),
            });
        }
        todo!("core lane: approval queue")
    }
    fn subscribe(&self) -> EventStream {
        todo!("core lane")
    }
}
