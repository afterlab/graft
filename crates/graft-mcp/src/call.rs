//! Per-request context shared by every tool: the engine and who is asking. An MCP client asks through a request
//! of its own; the assistant in the app calls the same tools in the process ([`crate::call_tool`]).

use crate::{assets::Access, reply::Reply};
use graft_core::{
    ASSISTANT, DocId, EngineApi, GraphSource,
    graph::{CoalesceKey, GraphDoc, Origin},
};
use rmcp::{RoleServer, model::ProgressNotificationParam, service::RequestContext};
use std::{path::PathBuf, sync::Arc};

/// What a tool needs to know from whoever calls it.
#[async_trait::async_trait]
pub trait Caller: Send + Sync {
    /// The name its edits, runs and questions carry.
    fn name(&self) -> String;
    /// Whether [`Self::progress`] goes anywhere; messages are not formatted otherwise.
    fn wants_progress(&self) -> bool;
    async fn progress(&self, progress: f64, total: Option<f64>, message: String);
    /// Resolves when the caller gives the call up; a run it waits for is cancelled then.
    async fn cancelled(&self);
}

pub struct Call<'a> {
    pub engine: &'a Arc<dyn EngineApi>,
    pub caller: &'a dyn Caller,
    /// Attached to the running app (approvals appear there) or headless (approvals are denied).
    pub attached: bool,
    /// The one workflow this caller works on, whatever the user looks at. `None`: the `doc` argument or the
    /// active document, and files and graphs given inline.
    pub doc: Option<DocId>,
    /// The caller's turn: its edits are one undo step.
    pub turn: Option<CoalesceKey>,
    /// What the caller may see of the user's assets, and what it did to them.
    pub assets: &'a Access,
}

#[async_trait::async_trait]
impl Caller for RequestContext<RoleServer> {
    fn name(&self) -> String {
        let name = self.peer.peer_info().map(|i| i.client_info.name.clone());
        match name {
            // The built-in assistant's questions are answered in its chat: nobody else goes by its name.
            Some(name) if name == ASSISTANT => format!("{name} (MCP)"),
            Some(name) => name,
            None => "mcp".into(),
        }
    }

    fn wants_progress(&self) -> bool {
        self.meta.get_progress_token().is_some()
    }

    async fn progress(&self, progress: f64, total: Option<f64>, message: String) {
        let Some(token) = self.meta.get_progress_token() else {
            return;
        };
        let mut p = ProgressNotificationParam::new(token, progress).with_message(message);
        if let Some(t) = total {
            p = p.with_total(t);
        }
        if let Err(e) = self.peer.notify_progress(p).await {
            tracing::debug!("progress notification not sent: {e}");
        }
    }

    async fn cancelled(&self) {
        self.ct.cancelled().await;
    }
}

impl Call<'_> {
    /// Edits and runs from this session carry the client's name (history, toasts, the approval
    /// policy). An MCP origin can never carry approval grants.
    pub fn origin(&self) -> Origin {
        Origin::Mcp {
            client: self.caller.name(),
        }
    }

    /// The caller's own document; without one the document argument, else the one the user is looking at, else
    /// the only open one.
    pub async fn doc(&self, given: Option<String>) -> Result<DocId, Reply> {
        if let Some(d) = &self.doc {
            return Ok(d.clone());
        }
        if let Some(d) = given {
            return Ok(DocId(d));
        }
        let docs = self.engine.list_documents().await?;
        if let Some(d) = docs
            .iter()
            .find(|d| d.active)
            .or_else(|| (docs.len() == 1).then(|| &docs[0]))
        {
            return Ok(d.doc.clone());
        }
        Err(Reply::error(if docs.is_empty() {
            "no document is open: call open_graph first (new_title to start an empty graph)"
        } else {
            "several documents are open and none is active: pass `doc` (see list_documents)"
        }))
    }

    /// The workflow a tool works on: `graph` as given, the file at `path`, else the document (see [`Self::doc`]).
    pub async fn source(
        &self,
        doc: Option<String>,
        path: Option<PathBuf>,
        graph: Option<GraphDoc>,
    ) -> Result<GraphSource, Reply> {
        if self.doc.is_some() && (path.is_some() || graph.is_some()) {
            return Err(Reply::error(
                "this works on the open workflow only: leave out path and graph",
            ));
        }
        let graph = match (graph, path) {
            (Some(graph), _) => graph,
            (None, Some(path)) => {
                let wrong =
                    |e: &dyn std::fmt::Display| Reply::error(format!("{}: {e}", path.display()));
                let text = std::fs::read_to_string(&path).map_err(|e| wrong(&e))?;
                let graph = GraphDoc::load(&text).map_err(|e| wrong(&e))?;
                let file = std::path::absolute(&path).map_err(|e| wrong(&e))?;
                return Ok(GraphSource::Graph {
                    graph,
                    dir: file.parent().map(PathBuf::from),
                });
            }
            (None, None) => {
                let doc = self.doc(doc).await?;
                return Ok(GraphSource::Doc { doc });
            }
        };
        Ok(GraphSource::graph(graph))
    }

    pub(crate) fn wants_progress(&self) -> bool {
        self.caller.wants_progress()
    }

    /// Reports progress when the caller asked for it.
    pub async fn progress(&self, progress: f64, total: Option<f64>, message: String) {
        self.caller.progress(progress, total, message).await;
    }
}
