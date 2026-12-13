//! Git plugin tools: list a repository's versions, check what a workflow needs, install (always
//! asked in the app; a headless engine refuses and names the command for the user), sync a workflow.

use crate::{
    args::parse,
    call::Call,
    reply::{Reply, ToolResult},
};
use graft_core::{AddPlugin, GraphSource, PluginSync, graph::GraphDoc};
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
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Reply::error(format!("{}: {e}", path.display())))?;
        let graph =
            GraphDoc::load(&text).map_err(|e| Reply::error(format!("{}: {e}", path.display())))?;
        return Ok(GraphSource::Graph { graph });
    }
    Ok(GraphSource::Doc {
        doc: c.doc(a.doc).await?,
    })
}

pub async fn plugin_versions(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Source = parse("plugin_versions", a)?;
    Ok(Reply::json(&c.engine.plugin_versions(a.source).await?))
}

/// What a plugin at an exact commit can do, read from its files (nothing is run).
pub async fn plugin_capabilities(c: &Call<'_>, a: Args) -> ToolResult {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Q {
        source: String,
        version: Option<String>,
    }
    let a: Q = parse("plugin_capabilities", a)?;
    let resolved = c
        .engine
        .resolve_plugin(graft_core::ResolvePlugin {
            source: a.source.clone(),
            version: a.version,
        })
        .await?;
    let caps = c
        .engine
        .plugin_capabilities(graft_core::CapabilityRequest {
            source: a.source,
            commit: resolved.resolution.commit.clone(),
        })
        .await?;
    Ok(Reply::json(
        &json!({"resolved": resolved, "capabilities": caps}),
    ))
}

/// Unused plugin versions in the store; `apply: true` asks the user in the app before deleting.
pub async fn plugin_gc(c: &Call<'_>, a: Args) -> ToolResult {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Q {
        #[serde(default)]
        apply: bool,
    }
    let a: Q = parse("plugin_gc", a)?;
    Ok(Reply::json(&c.engine.plugin_gc(a.apply, c.origin()).await?))
}

pub async fn check_plugins(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Workflow = parse("check_plugins", a)?;
    let src = workflow(c, a).await?;
    let check = c.engine.check_plugins(src).await?;
    let mut reply = Reply::json(&check);
    if !check.needs.is_empty() {
        // The commands that install what is missing, and why the others need the user.
        reply
            .content
            .push(rmcp::model::ContentBlock::text(check.hint(None)));
    }
    Ok(reply)
}

/// Resolves first so the answer names the exact commit, then asks the user (the engine raises the
/// approval with repository, version and commit; an MCP request can never approve itself).
pub async fn install_plugin(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Install = parse("install_plugin", a)?;
    let resolved = c
        .engine
        .resolve_plugin(graft_core::ResolvePlugin {
            source: a.source.clone(),
            version: a.version.clone(),
        })
        .await?;
    let req = AddPlugin {
        version: Some(resolved.resolution.requested.clone()),
        replace: a.replace,
        origin: c.origin(),
        ..AddPlugin::new(a.source)
    };
    let action = c.engine.add_plugin(req).await?;
    Ok(Reply::json(
        &json!({"resolved": resolved, "installed": action.plugin, "report": action.report}),
    ))
}

pub async fn sync_plugins(c: &Call<'_>, a: Args) -> ToolResult {
    let a: Workflow = parse("sync_plugins", a)?;
    let graph = workflow(c, a).await?;
    Ok(Reply::json(
        &c.engine
            .sync_plugins(PluginSync {
                graph,
                approved: false,
                origin: c.origin(),
            })
            .await?,
    ))
}
