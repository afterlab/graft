//! Per-request context shared by every tool: the engine, who is asking, and the progress channel.

use crate::reply::Reply;
use graft_core::{DocId, EngineApi, graph::Origin};
use rmcp::{RoleServer, model::ProgressNotificationParam, service::RequestContext};
use std::sync::Arc;

pub struct Call<'a> {
    pub engine: &'a Arc<dyn EngineApi>,
    pub ctx: &'a RequestContext<RoleServer>,
    /// Attached to the running app (approvals appear there) or headless (approvals are denied).
    pub attached: bool,
}

impl Call<'_> {
    /// Edits and runs from this session carry the client's name (history, toasts, the approval
    /// policy). An MCP origin can never carry approval grants.
    pub fn origin(&self) -> Origin {
        let client = self
            .ctx
            .peer
            .peer_info()
            .map(|i| i.client_info.name.clone())
            .unwrap_or_else(|| "mcp".into());
        Origin::Mcp { client }
    }

    /// The document argument, else the one the user is looking at, else the only open one.
    pub async fn doc(&self, given: Option<String>) -> Result<DocId, Reply> {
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

    pub(crate) fn wants_progress(&self) -> bool {
        self.ctx.meta.get_progress_token().is_some()
    }

    /// Sends a progress notification when the client asked for them (it sent a progress token).
    pub async fn progress(&self, progress: f64, total: Option<f64>, message: String) {
        let Some(token) = self.ctx.meta.get_progress_token() else {
            return;
        };
        let mut p = ProgressNotificationParam::new(token, progress).with_message(message);
        if let Some(t) = total {
            p = p.with_total(t);
        }
        if let Err(e) = self.ctx.peer.notify_progress(p).await {
            tracing::debug!("progress notification not sent: {e}");
        }
    }
}
