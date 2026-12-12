//! Git plugin tools: list a repository's versions, check what a workflow needs, install (always
//! asked in the app; a headless engine refuses and names the command for the user), sync a workflow.

use crate::{
    args::parse,
    call::Call,
    reply::{Reply, ToolResult},
};
use graft_core::{graph::GraphDoc, AddPlugin, GraphSource, PluginSync};
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;

type Args = Option<serde_json::Map<String, serde_json::Value>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    source: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Install {
    source: String,
    version: Option<String>,
    #[serde(default)]
    replace: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Workflow {
    doc: Option<String>,
    path: Option<PathBuf>,
    graph: Option<GraphDoc>,
}

async fn workflow(c: &Call<'_>, a: Workflow) -> Result<GraphSource, Reply> {
    if let Some(graph) = a.graph {
        return Ok(GraphSource::Graph { graph });
    }
    if let Some(path) = a.path {
        let text = std::fs::read_to_string(&path).map_err(|e| Reply::error(format!("{}: {e}", path.display())))?;
        let graph = GraphDoc::load(&text).map_err(|e| Reply::error(format!("{}: {e}", path.display())))?;
        return Ok(GraphSource::Graph { graph });
    }
    Ok(GraphSource::Doc { doc: c.doc(a.doc).await? })
}

pub async fn plugin_versions(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Source = parse("plugin_versions", a)?;
    Ok(Reply::json(&c.engine.plugin_versions(a.source).await?))
}

pub async fn check_plugins(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Workflow = parse("check_plugins", a)?;
    let src = workflow(c, a).await?;
    Ok(Reply::json(&c.engine.check_plugins(src).await?))
}

/// Resolves first so the answer names the exact commit, then asks the user (the engine raises the
/// approval with repository, version and commit; an MCP request can never approve itself).
pub async fn install_plugin(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Install = parse("install_plugin", a)?;
    let resolved = c.engine.resolve_plugin(graft_core::ResolvePlugin { source: a.source.clone(), version: a.version.clone() }).await?;
    let req = AddPlugin { version: Some(resolved.resolution.requested.clone()), replace: a.replace, origin: c.origin(), ..AddPlugin::new(a.source) };
    let action = c.engine.add_plugin(req).await?;
    Ok(Reply::json(&json!({"resolved": resolved, "installed": action.plugin, "report": action.report})))
}

pub async fn sync_plugins(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Workflow = parse("sync_plugins", a)?;
    let graph = workflow(c, a).await?;
    Ok(Reply::json(&c.engine.sync_plugins(PluginSync { graph, approved: false, origin: c.origin() }).await?))
}
