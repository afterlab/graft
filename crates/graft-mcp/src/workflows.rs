//! Workflows beside each other: opening files, copies, saved ones, what is different, closing (parts of `open_graph`,
//! `list_documents`, `get_graph` and `close_document`).

use crate::{
    assets,
    call::Call,
    reply::{Reply, ToolResult},
    results::{Closed, Opened},
};
use graft_core::{CompareWith, Compared, CoreError, DocId, DocSource, OpenedFile, graph::Revision};
use serde::Serialize;
use std::path::PathBuf;

/// Lines of what a ComfyUI workflow lost; the note at the top of the workflow has them all.
const LEFT_OUT: usize = 50;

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

/// The app that is running may be from before 0.1.6, and does not know the call.
fn is_older(e: &CoreError) -> bool {
    matches!(e, CoreError::Other { message } if message.contains("older than this"))
}

/// `open_graph` with `path`.
pub(crate) async fn open_file(c: &Call<'_>, path: PathBuf) -> ToolResult {
    let OpenedFile { doc, mut left_out } = match c.engine.open_workflow(path.clone()).await {
        Err(e) if is_older(&e) => OpenedFile {
            doc: c.engine.open_document(DocSource::Path { path }).await?,
            left_out: Vec::new(),
        },
        opened => opened?,
    };
    if left_out.len() > LEFT_OUT {
        let more = left_out.len() - LEFT_OUT;
        left_out.truncate(LEFT_OUT);
        left_out.push(format!(
            "and {more} more: the note in the workflow has them"
        ));
    }
    Ok(Reply::json(&Opened { doc, left_out }))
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
    let (with, file) = match other.as_str() {
        "saved" => {
            let docs = c.engine.list_documents().await?;
            let path = docs.into_iter().find(|d| d.doc == doc).and_then(|d| d.path);
            (CompareWith::Saved, path)
        }
        _ if path.is_absolute() => (CompareWith::File { path: path.clone() }, Some(path)),
        _ => (
            CompareWith::Doc {
                doc: DocId(other.clone()),
            },
            None,
        ),
    };
    let Compared { revision, changes } = c.engine.compare_document(doc.clone(), with).await?;
    let mut reply = Reply::json(&AgainstAnswer {
        doc,
        revision,
        against: other,
        changes,
    });
    // The file may name files of assets that no open workflow does.
    if c.assets.leaves() {
        assets::clean(c, &mut reply, file.as_deref()).await;
    }
    Ok(reply)
}

/// `close_document`: what is not saved is kept.
pub(crate) async fn close(c: &Call<'_>, doc: DocId) -> ToolResult {
    let kept = match c.engine.put_away(doc.clone()).await {
        Err(e) if is_older(&e) => {
            // That one would close it with its changes gone.
            let docs = c.engine.list_documents().await?;
            if docs.iter().any(|d| d.doc == doc && d.dirty) {
                return Err(Reply::error(
                    "it has unsaved changes, which the running Graft would drop: save it first, or restart Graft",
                ));
            }
            c.engine.close_document(doc.clone()).await?;
            false
        }
        put => put?.kept,
    };
    Ok(Reply::json(&Closed { closed: doc, kept }))
}
