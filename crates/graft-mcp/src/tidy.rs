//! `tidy_workflow`: moves nodes, lays a graph or a part of it out by stage and renames the workflow's tab, as one undo
//! step. The edit is built by [`graft_core::graph::arrange`], so the MCP server, the assistant and the programs of other
//! vendors (through the assistant's bridge) send the same one. Only the arrangement changes.

use crate::{
    args::parse,
    call::Call,
    reply::{Reply, ToolResult},
    results::Tidied,
};
use graft_core::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, DocId,
    graph::{
        Scope, Transaction,
        arrange::{self, Arrange, Move, Tidy},
    },
    templates,
    types::{NodeSpec, NodeTypeRef, docfile},
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{collections::BTreeMap, sync::Arc};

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
    /// The name the workflow's tab shows.
    #[serde(default)]
    name: Option<String>,
    label: Option<String>,
    base_revision: Option<u64>,
}

pub async fn tidy_workflow(c: &Call<'_>, a: Args) -> ToolResult {
    let a: TidyArgs = parse("tidy_workflow", a)?;
    if a.moves.is_empty() && a.layout.is_none() && a.name.is_none() {
        return Err(Reply::error("nothing to tidy: give moves, layout or name"));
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
    let specs = specs_of(c, &graph, &scope).await;
    let layout = graph.scope_layout(&scope);
    let size = |id: &graft_core::types::NodeId| {
        let node = graph.node(&scope, id);
        let spec = node.and_then(|n| specs.get(&n.ty)).map(Arc::as_ref);
        arrange::estimate_size(node, layout.and_then(|l| l.nodes.get(id)), spec)
    };
    let ask = Tidy {
        moves: a.moves,
        layout: a.layout,
        title: a.name.clone().filter(|_| path.is_none()),
    };
    let tidied = arrange::tidy(&graph, &scope, &ask, &size).map_err(Reply::error)?;
    let not_renamed = match &rename {
        Some((_, from, to)) => asked(c, &doc, from, to).await?,
        None => None,
    };
    let mut revision = revision;
    if !tidied.ops.is_empty() {
        let tx = Transaction {
            ops: tidied.ops.clone(),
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
    }))
}

/// The node specs of the scope's types, for the sizes of their cards. A type the engine does not know gets the plain
/// estimate.
async fn specs_of(
    c: &Call<'_>,
    graph: &graft_core::graph::GraphDoc,
    scope: &Scope,
) -> BTreeMap<NodeTypeRef, Arc<NodeSpec>> {
    let mut specs = BTreeMap::new();
    let types = graph
        .scope_nodes(scope)
        .into_iter()
        .flat_map(|n| n.values())
        .map(|n| &n.ty);
    for ty in types {
        if specs.contains_key(ty) || !matches!(ty, NodeTypeRef::Plugin { .. }) {
            continue;
        }
        if let Ok(spec) = c.engine.describe_node(ty.clone()).await {
            specs.insert(ty.clone(), Arc::new(spec));
        }
    }
    specs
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
