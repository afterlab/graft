//! ND: publish a subgraph to the user's own node pack.
//!
//! The pack is an ordinary plugin folder (`<data>/plugins/user.pack`) with no code: its manifest lists one
//! `subgraph_nodes` entry per published subgraph and each node is a graph document under `subgraphs/`
//! whose root `interface` is the node's ports. A help page for each node goes to `docs/nodes/<Id>.md`.
//! Publishing the same title again replaces the node; Window > Reload Plugins makes it appear in Add Node.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use graft_graph::{GraphDoc, Input, InterfaceInput, InterfaceOutput, PluginRequirement, Scope};
use graft_types::{InPortRef, NodeTypeRef, SubgraphId};

/// The pack's plugin name and folder.
pub(crate) const PACK_NAME: &str = "user.pack";

/// sha256 of `[]`, the `manifest_hash` of a manifest without code nodes.
const EMPTY_NODES_HASH: &str = "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945";

/// What a publish wrote.
pub(crate) struct Published {
    pub node_id: String,
    pub title: String,
    pub file: PathBuf,
    /// The sockets the node had before and has no more (a rename is one gone and one new): other workflows that
    /// use the node lose their wires and values there.
    pub gone: Vec<String>,
}

/// `My Upscale pass` -> `MyUpscalePass` (letters and digits only, starting with a letter).
fn node_id(title: &str) -> String {
    let mut id: String = title
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut c = w.chars();
            c.next()
                .map(|f| f.to_ascii_uppercase().to_string() + c.as_str())
                .unwrap_or_default()
        })
        .collect();
    if !id.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        id.insert_str(0, "Sub");
    }
    id.truncate(48);
    id
}

/// File stem of the node's document: `MyUpscalePass` -> `my-upscale-pass`.
fn file_stem(id: &str) -> String {
    let mut out = String::new();
    for (i, c) in id.chars().enumerate() {
        if c.is_ascii_uppercase() && i > 0 {
            out.push('-');
        }
        out.push(c.to_ascii_lowercase());
    }
    out
}

/// The subgraph `id` and every subgraph it calls (a call node or a flow node's body), as one document whose
/// interface is the subgraph's inputs and outputs.
pub(crate) fn node_document(doc: &GraphDoc, id: &SubgraphId) -> Result<GraphDoc, String> {
    let sg = doc
        .subgraphs
        .get(id)
        .ok_or_else(|| "that subgraph no longer exists".to_owned())?;
    if sg.outputs.is_empty() {
        return Err("the subgraph has no outputs to publish".to_owned());
    }
    // This subgraph and what it uses.
    let mut used: BTreeSet<SubgraphId> = BTreeSet::new();
    let mut todo = vec![id.clone()];
    while let Some(next) = todo.pop() {
        let Some(s) = doc.subgraphs.get(&next) else {
            continue;
        };
        for n in s.nodes.values() {
            let mut named: Vec<SubgraphId> = Vec::new();
            if let NodeTypeRef::Subgraph(c) = &n.ty {
                named.push(c.clone());
            }
            for v in n.props.values() {
                if let Some(t) = v
                    .as_str()
                    .map(SubgraphId::new)
                    .filter(|c| doc.subgraphs.contains_key(c))
                {
                    named.push(t);
                }
            }
            for c in named {
                if c != *id && used.insert(c.clone()) {
                    todo.push(c);
                }
            }
        }
    }

    let mut out = GraphDoc::new(sg.title.clone());
    out.nodes = sg.nodes.clone();
    out.subgraphs = used
        .iter()
        .filter_map(|u| doc.subgraphs.get(u).map(|s| (u.clone(), s.clone())))
        .collect();
    out.meta.description = format!(
        "{} nodes published from a workflow's subgraph.",
        sg.nodes.len()
    );
    out.meta.extra.insert("category".into(), "user".into());
    out.meta.extra.insert(
        "category_labels".into(),
        serde_json::json!({ "user": "My nodes" }),
    );

    // Links from the subgraph's input pseudo-node become interface bindings.
    let mut binds: BTreeMap<String, Vec<InPortRef>> = BTreeMap::new();
    graft_graph::for_each_node_mut(&mut out.nodes, |nid, node| {
        node.inputs.retain(|port, input| match input {
            Input::Link { from } if from.node.is_subgraph_inputs() => {
                binds
                    .entry(from.port.to_string())
                    .or_default()
                    .push(InPortRef {
                        node: nid.clone(),
                        port: port.clone(),
                    });
                false
            }
            _ => true,
        })
    });
    // An input nothing inside reads yet stays a socket of the node, as it is one of the subgraph's calls.
    for p in &sg.inputs {
        out.interface.inputs.push(InterfaceInput {
            port: p.clone(),
            bind: binds.remove(p.name.as_str()).unwrap_or_default(),
        });
    }
    for o in &sg.outputs {
        let name = crate::display::port(o.name.as_str(), o.label.as_deref());
        let from = match &o.from {
            Some(from) if !from.node.is_subgraph_inputs() => from.clone(),
            Some(_) => {
                return Err(format!(
                    "the output {name} only passes an input through; put a node between them or remove it"
                ));
            }
            None => {
                return Err(format!(
                    "nothing is connected to the output {name}; connect it or remove it"
                ));
            }
        };
        out.interface.outputs.push(InterfaceOutput {
            name: o.name.clone(),
            from,
            label: o.label.clone(),
            aliases: Default::default(),
            extra: Default::default(),
        });
    }

    // The plugins the nodes come from, so the pack is disabled (never half working) without them.
    let plugin_of = |nodes: &graft_graph::NodeMap,
                     into: &mut BTreeMap<String, PluginRequirement>| {
        for n in nodes.values() {
            if let NodeTypeRef::Plugin { plugin, .. } = &n.ty {
                into.insert(plugin.to_string(), PluginRequirement::Range("*".to_owned()));
            }
        }
    };
    plugin_of(&out.nodes, &mut out.requires.plugins);
    let bodies: Vec<_> = out.subgraphs.values().map(|s| s.nodes.clone()).collect();
    for b in &bodies {
        plugin_of(b, &mut out.requires.plugins);
    }

    // Where the nodes sat.
    for key in std::iter::once(id.clone()).chain(used.iter().cloned()) {
        if let Some(l) = doc.layout.0.get(&Scope::Subgraph(key.clone()).to_string()) {
            let to = if key == *id {
                Scope::Root.to_string()
            } else {
                Scope::Subgraph(key).to_string()
            };
            out.layout.0.insert(to, l.clone());
        }
    }
    Ok(out)
}

fn help_page(title: &str, doc: &GraphDoc) -> String {
    let mut s = format!(
        "# {title}\n\nA subgraph published from a workflow. It runs the {} nodes inside it.\n",
        doc.nodes.len()
    );
    if !doc.interface.inputs.is_empty() {
        s.push_str("\n## Inputs\n\n");
        for i in &doc.interface.inputs {
            s.push_str(&format!(
                "- **{}** ({})\n",
                i.port.label.as_deref().unwrap_or(i.port.name.as_str()),
                i.port.ty
            ));
        }
    }
    if !doc.interface.outputs.is_empty() {
        s.push_str("\n## Outputs\n\n");
        for o in &doc.interface.outputs {
            s.push_str(&format!(
                "- **{}**\n",
                o.label.as_deref().unwrap_or(o.name.as_str())
            ));
        }
    }
    s.push_str("\nEdit this file (`docs/nodes/<Id>.md` in the pack folder) to say more; Node Help shows it.\n");
    s
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("could not write {}: {e}", path.display()))
}

/// Writes subgraph `id` of `doc` into the pack folder under `plugins_root` (created on first use).
pub(crate) fn publish(
    doc: &GraphDoc,
    id: &SubgraphId,
    plugins_root: &Path,
) -> Result<Published, String> {
    let node = node_document(doc, id)?;
    let title = node.meta.title.clone();
    let nid = node_id(&title);
    let pack = plugins_root.join(PACK_NAME);
    let rel = format!("subgraphs/{}.graft.json", file_stem(&nid));
    let before = std::fs::read_to_string(pack.join(&rel))
        .ok()
        .and_then(|text| GraphDoc::load(&text).ok());
    write_atomic(&pack.join(&rel), node.to_json_pretty().as_bytes())?;
    // The page lists the sockets, so it follows them, unless the user wrote something in it.
    let help = pack.join("docs").join("nodes").join(format!("{nid}.md"));
    let edited = std::fs::read_to_string(&help).is_ok_and(|page| {
        before
            .as_ref()
            .is_none_or(|b| page != help_page(&b.meta.title, b))
    });
    if !edited {
        write_atomic(&help, help_page(&title, &node).as_bytes())?;
    }
    let gone = before.map(|b| gone(&b, &node)).unwrap_or_default();

    let manifest_path = pack.join("graft-plugin.json");
    let mut manifest: serde_json::Value = match std::fs::read_to_string(&manifest_path) {
        Ok(text) => {
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", manifest_path.display()))?
        }
        Err(_) => serde_json::json!({
            "manifest_version": 1, "name": PACK_NAME, "version": "0.1.0", "title": "My nodes", "license": "", "sdk": ">=0.1, <0.2",
            "requires": {}, "archs": [], "opaque_types": [], "nodes": [], "subgraph_nodes": [],
            "manifest_hash": EMPTY_NODES_HASH, "code_hash": ""
        }),
    };
    let requires = manifest["requires"]
        .as_object_mut()
        .ok_or("the pack manifest has no requires table")?;
    requires.insert("graft.core".into(), "^0.1".into());
    for p in node
        .requires
        .plugins
        .keys()
        .filter(|p| !p.starts_with("graft.std") && !p.starts_with("graft.flow"))
    {
        requires.entry(p.clone()).or_insert_with(|| "*".into());
    }
    let list = manifest["subgraph_nodes"]
        .as_array_mut()
        .ok_or("the pack manifest has no subgraph_nodes list")?;
    list.retain(|e| e["id"].as_str() != Some(nid.as_str()));
    list.push(serde_json::json!({ "id": nid, "version": "1.0", "file": rel }));
    write_atomic(
        &manifest_path,
        serde_json::to_string_pretty(&manifest)
            .unwrap_or_default()
            .as_bytes(),
    )?;
    Ok(Published {
        node_id: nid,
        title,
        file: pack.join(rel),
        gone,
    })
}

/// The sockets of `before` that `now` does not have, as the cards named them.
fn gone(before: &GraphDoc, now: &GraphDoc) -> Vec<String> {
    let (old, new) = (&before.interface, &now.interface);
    let inputs = old
        .inputs
        .iter()
        .filter(|i| new.inputs.iter().all(|n| n.port.name != i.port.name));
    let outputs = old
        .outputs
        .iter()
        .filter(|o| new.outputs.iter().all(|n| n.name != o.name));
    inputs
        .map(|i| (&i.port.name, &i.port.label))
        .chain(outputs.map(|o| (&o.name, &o.label)))
        .map(|(name, label)| crate::display::port(name.as_str(), label.as_deref()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_subgraph_loads_as_a_node() {
        let text = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/plugins/graft-utils/subgraphs/xy-seed.graft.json"
        ))
        .unwrap();
        let doc = GraphDoc::load(&text).unwrap();
        let root = std::env::temp_dir().join(format!("graft-pack-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let done = publish(&doc, &SubgraphId::new("sg_cell"), &root).unwrap();
        assert_eq!(done.node_id, "OneCell");
        publish(&doc, &SubgraphId::new("sg_cell"), &root).unwrap();
        let reg = graft_registry::NodeRegistry::load(
            vec![graft_std::std_manifest(), graft_std::flow_manifest()],
            &[
                std::path::PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../python/plugins"
                )),
                root.clone(),
            ],
        );
        let reg = reg.unwrap();
        assert!(
            reg.disabled().iter().all(|d| d.name.as_str() != PACK_NAME),
            "{:?}",
            reg.disabled()
        );
        let n = reg
            .subgraph_nodes()
            .iter()
            .find(|n| n.plugin.as_str() == PACK_NAME)
            .expect("the published node");
        assert!(
            n.doc
                .interface
                .inputs
                .iter()
                .any(|i| i.port.name.as_str() == "model")
        );
        assert_eq!(n.doc.interface.outputs.len(), 1);
        assert!(root.join(PACK_NAME).join("docs/nodes/OneCell.md").is_file());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ids_and_stems() {
        assert_eq!(node_id("my upscale pass"), "MyUpscalePass");
        assert_eq!(node_id("3 steps"), "Sub3Steps");
        assert_eq!(file_stem("MyUpscalePass"), "my-upscale-pass");
    }
}
