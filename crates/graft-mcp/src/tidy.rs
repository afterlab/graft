//! `tidy_workflow`: moves nodes, lays a graph or a part of it out by stage and renames the workflow's tab, as one undo
//! step. The edit is built by [`graft_core::graph::arrange`], so the MCP server, the assistant and the programs of other
//! vendors (through the assistant's bridge) send the same one. Only the arrangement changes. The answer says how it is
//! arranged now and what is still wrong with it.

use crate::{
    args::parse,
    arranged::Cards,
    call::Call,
    reply::{Reply, ToolResult},
    results::Tidied,
};
use graft_core::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, DocId,
    graph::{
        Scope, Transaction,
        arrange::{self, Arrange, FrameAct, Move, Tidy},
    },
    templates,
    types::{NodeId, docfile},
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

type Args = Option<Map<String, Value>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TidyArgs {
    doc: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    moves: Vec<Move>,
    #[serde(default)]
    layout: Option<Arrange>,
    #[serde(default)]
    frames: Vec<FrameAct>,
    /// The name the workflow's tab shows.
    #[serde(default)]
    name: Option<String>,
    label: Option<String>,
    base_revision: Option<u64>,
}

pub async fn tidy_workflow(c: &Call<'_>, a: Args) -> ToolResult {
    let a: TidyArgs = parse("tidy_workflow", a)?;
    let nothing = a.moves.is_empty() && a.frames.is_empty() && a.layout.is_none();
    if nothing && a.name.is_none() {
        return Err(Reply::error(
            "nothing to tidy: give moves, layout, frames or name",
        ));
    }
    let doc = c.doc(a.doc).await?;
    let scope: Scope = a
        .scope
        .as_deref()
        .unwrap_or("root")
        .parse()
        .map_err(Reply::error)?;
    let (revision, graph) = c.engine.get_graph(doc.clone()).await?;
    let info = c.engine.list_documents().await?;
    let path = info.into_iter().find(|d| d.doc == doc).and_then(|d| d.path);
    // A saved workflow's tab shows its file's name: the file is renamed, as the tab's Rename does.
    let rename = match (a.name.as_deref().map(str::trim), &path) {
        (Some(name), Some(path)) if docfile::stem(path).as_deref() != Some(name) => {
            if templates::is_shipped(path) {
                return Err(Reply::error(templates::SHIPPED_KEEPS_ITS_FILE));
            }
            if let Some(why) = docfile::name_problem(name) {
                return Err(Reply::error(why));
            }
            let to = docfile::renamed(path, name);
            if to.exists() && docfile::canonical(&to) != docfile::canonical(path) {
                return Err(Reply::error(format!("{} is there already.", to.display())));
            }
            Some((name.to_owned(), path.clone(), to))
        }
        _ => None,
    };
    let cards = Cards::of(c, &doc, &graph, std::slice::from_ref(&scope)).await;
    // It starts from what the user sees.
    let (seen, mut ops) = cards.settled(&graph, &scope, false);
    let size = |id: &NodeId| cards.card(&graph, &scope, id).size;
    let ask = Tidy {
        moves: a.moves,
        layout: a.layout,
        frames: a.frames,
        title: a.name.clone().filter(|_| path.is_none()),
    };
    let tidied = arrange::tidy(&seen, &scope, &ask, &size).map_err(Reply::error)?;
    let not_renamed = match &rename {
        Some((_, from, to)) => asked(c, &doc, from, to).await?,
        None => None,
    };
    let mut revision = revision;
    if !tidied.ops.is_empty() {
        ops.extend(tidied.ops.iter().cloned());
        let tx = Transaction {
            ops,
            label: Some(a.label.unwrap_or_else(|| arrange::LABEL.into())),
            coalesce: c.turn.clone(),
        };
        let base = a.base_revision.or(Some(revision));
        revision = c
            .engine
            .edit_graph(doc.clone(), tx, base, c.origin())
            .await?
            .revision;
    }
    let renamed = match (&rename, &not_renamed) {
        (Some((name, ..)), None) => {
            Some(c.engine.rename_document(doc.clone(), name.clone()).await?)
        }
        _ => None,
    };
    let (_, after) = c.engine.get_graph(doc.clone()).await?;
    let cards = Cards::of(c, &doc, &after, std::slice::from_ref(&scope)).await;
    let arrangement = cards.look(&after, &scope);
    Ok(Reply::json(&Tidied {
        doc,
        revision,
        moved: tidied.moved.len(),
        stages: tidied.stages,
        locked: tidied.locked.iter().map(ToString::to_string).collect(),
        locked_frames: tidied
            .locked_frames
            .iter()
            .map(ToString::to_string)
            .collect(),
        title: tidied.title,
        renamed,
        not_renamed,
        frames: tidied.frames,
        arrangement,
    }))
}

/// Asks the user before a saved workflow's file is renamed: in the assistant's chat for the assistant, in the app
/// for an agent. `None`: allowed; else why not.
async fn asked(
    c: &Call<'_>,
    doc: &DocId,
    from: &std::path::Path,
    to: &std::path::Path,
) -> Result<Option<String>, Reply> {
    let name = |p: &std::path::Path| docfile::stem(p).unwrap_or_else(|| p.display().to_string());
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let req = ApprovalRequest {
        id: format!("rename-{}-{stamp}", doc.0),
        kind: ApprovalKind::RenameFile {
            from: from.display().to_string(),
            to: to.display().to_string(),
        },
        summary: format!("Rename the workflow “{}” to “{}”", name(from), name(to)),
        details: json!({"doc": doc}),
        origin: c.origin(),
    };
    Ok(match c.engine.request_approval(req).await? {
        ApprovalDecision::Approved { .. } => None,
        ApprovalDecision::Denied { reason } => {
            Some(reason.unwrap_or_else(|| "the user did not allow it".into()))
        }
    })
}
