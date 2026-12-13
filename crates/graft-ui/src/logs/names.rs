//! Readable names for the log's source tags. The engine tags some lines by id: a Python worker's lines by its
//! environment (`worker:<env>`), a node's lines by its run path (`node:<path>`, or the bare path). Those read
//! as the plugins the environment serves and as the node's title in the open workflow that has it; every other
//! tag reads as [`super::panel::source_label`] makes it.

use graft_core::LocalEngine;
use graft_registry::NodeRegistry;
use graft_types::NodeTypeRef;

/// The name the log shows for `source`, looked up once per tag (the bridge keeps it).
pub(crate) fn readable(engine: Option<&LocalEngine>, source: &str) -> String {
    let known = super::panel::source_label(source);
    let Some(engine) = engine else { return known };
    if let Some(env) = source.strip_prefix("worker:") {
        // A worker's own output, named by what its environment serves: the shared environment of the
        // built-in packs is "the" Python worker; any other by its plugin.
        let mut plugins: Vec<(String, String)> = engine
            .plugin_infos()
            .into_iter()
            .filter(|p| p.environment.as_ref().is_some_and(|e| e.id == env))
            .map(|p| {
                (
                    p.name.clone(),
                    if p.title.is_empty() { p.name } else { p.title },
                )
            })
            .collect();
        plugins.sort_by(|a, b| a.1.cmp(&b.1));
        return match plugins.as_slice() {
            [] => "Python worker".to_owned(),
            p if p.iter().any(|(name, _)| name == "graft.core") => {
                "Python worker output".to_owned()
            }
            [(_, one)] => format!("{one} worker"),
            [(_, first), rest @ ..] => format!("{first} worker +{}", rest.len()),
        };
    }
    let path = source.strip_prefix("node:").unwrap_or(source);
    let registry = engine.registry();
    engine
        .document_ids()
        .iter()
        .find_map(|doc| {
            engine
                .with_session(doc, |s| node_title(&s.snapshot(), &registry, path))
                .flatten()
        })
        .unwrap_or(known)
}

/// The title of the node at run path `path` (`a/b`: node `b` inside the subgraph node `a`) in `doc`.
fn node_title(doc: &graft_graph::GraphDoc, registry: &NodeRegistry, path: &str) -> Option<String> {
    let (_, _, node) = crate::canvas::resolve_run_path(doc, path)?;
    if let Some(title) = &node.title {
        return Some(title.clone());
    }
    match &node.ty {
        NodeTypeRef::Subgraph(sg) => doc.subgraphs.get(sg).map(|s| s.title.clone()),
        ty @ NodeTypeRef::Plugin { .. } => registry
            .resolve(ty)
            .map(|s| crate::display::title(&s.title)),
    }
}
