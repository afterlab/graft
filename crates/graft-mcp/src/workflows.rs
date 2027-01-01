//! Workflows beside each other: opening files, copies, saved ones, what is different, closing (parts of `open_graph`,
//! `list_documents`, `get_graph` and `close_document`).

use crate::{
    call::Call,
    reply::{Reply, ToolResult},
    results::{Closed, Opened},
};
use graft_core::{CompareWith, Compared, DocId, DocSource, graph::Revision};
use serde::Serialize;
use std::path::PathBuf;

/// `get_graph` with `against`.
#[derive(Serialize, schemars::JsonSchema)]
pub struct AgainstAnswer {
    pub doc: DocId,
    pub revision: Revision,
    /// What it was compared with.
    pub against: String,
    /// What leads from there to this document.
    pub changes: graft_core::graph::Changes,
}

/// `open_graph` with `path`.
pub(crate) async fn open_file(c: &Call<'_>, path: PathBuf) -> ToolResult {
    let doc = c.engine.open_document(DocSource::Path { path }).await?;
    Ok(Reply::json(&Opened {
        doc,
        left_out: Vec::new(),
    }))
}

/// `open_graph` with `copy`.
pub(crate) async fn copy(c: &Call<'_>, doc: String) -> ToolResult {
    let doc = c.engine.copy_document(DocId(doc)).await?;
    Ok(Reply::json(&Opened {
        doc,
        left_out: Vec::new(),
    }))
}

/// `list_documents` with `saved`.
pub(crate) async fn saved(c: &Call<'_>) -> ToolResult {
    Ok(Reply::json(&c.engine.list_workflows().await?))
}

/// `get_graph` with `against`: `saved`, an absolute path, or an open document.
pub(crate) async fn against(c: &Call<'_>, doc: DocId, other: String) -> ToolResult {
    let path = PathBuf::from(&other);
    let with = match other.as_str() {
        "saved" => CompareWith::Saved,
        _ if path.is_absolute() => CompareWith::File { path },
        _ => CompareWith::Doc {
            doc: DocId(other.clone()),
        },
    };
    let Compared { revision, changes } = c.engine.compare_document(doc.clone(), with).await?;
    Ok(Reply::json(&AgainstAnswer {
        doc,
        revision,
        against: other,
        changes,
    }))
}

/// `close_document`.
pub(crate) async fn close(c: &Call<'_>, doc: DocId) -> ToolResult {
    c.engine.close_document(doc.clone()).await?;
    Ok(Reply::json(&Closed {
        closed: doc,
        kept: false,
    }))
}
