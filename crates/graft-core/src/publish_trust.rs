//! Who may send from a workflow made by someone else (`docs/variables.md`). A workflow opened from a file or a
//! picture that this machine did not make or save, and that holds HTTP Request or Upload to Object Storage
//! nodes, asks once before its first run which sites it will contact. What was allowed is remembered per
//! workflow (by its id and the sites) in `<data>/publish-trust.json`; it asks again only when a site is
//! added. A workflow made, copied or saved here never asks.

use graft_graph::{GraphDoc, Input};
use graft_types::PortName;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The most ids each list keeps (oldest dropped).
const KEEP: usize = 2000;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
struct File {
    /// Ids of workflows saved, copied or run on this machine.
    #[serde(default)]
    local: Vec<String>,
    /// Ids of workflows opened from elsewhere that were not made here.
    #[serde(default)]
    foreign: Vec<String>,
    /// The sites the owner allowed, by workflow id.
    #[serde(default)]
    allowed: BTreeMap<String, BTreeSet<String>>,
}

/// The remembered answers, in the data folder. Reads the file on every call (it is small).
#[derive(Clone, Debug)]
pub struct PublishTrust {
    path: PathBuf,
}

/// A site a workflow will contact: its address's host. For an address that comes from a Variable node, the host
/// of the variable's value when `plain` knows it (a plain variable that is set), else its name. A secret's value
/// is never looked at.
pub fn sites_of(doc: &GraphDoc, plain: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
    let all = |sub: Option<&graft_graph::Subgraph>| -> Vec<(String, graft_graph::Node)> {
        match sub {
            None => doc
                .nodes
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
            Some(s) => s
                .nodes
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        }
    };
    let mut scopes = vec![all(None)];
    scopes.extend(doc.subgraphs.values().map(|s| all(Some(s))));
    let mut out = BTreeSet::new();
    for nodes in scopes {
        let by_id: BTreeMap<&str, &graft_graph::Node> =
            nodes.iter().map(|(k, v)| (k.as_str(), v)).collect();
        for (_, node) in &nodes {
            let ty = node.ty.to_string();
            let port = if ty.ends_with("/HttpRequest") {
                "url"
            } else if ty.ends_with("/UploadObjectStorage") {
                "endpoint"
            } else {
                continue;
            };
            out.insert(match node.inputs.get(&graft_types::PortName::new(port)) {
                Some(Input::Const { value }) => host_of(value.as_str().unwrap_or("")),
                Some(Input::Link { from }) => match by_id.get(from.node.to_string().as_str()) {
                    Some(src) if src.ty.to_string().ends_with("/Variable") => {
                        match src.inputs.get(&graft_types::PortName::new("name")) {
                            Some(Input::Const { value }) => {
                                let name = value.as_str().unwrap_or("?").trim();
                                match plain(name).filter(|v| !v.trim().is_empty()) {
                                    Some(v) => format!("{} (from variable {name})", host_of(&v)),
                                    None => format!("the address in variable {name}"),
                                }
                            }
                            _ => "an address chosen while it runs".to_owned(),
                        }
                    }
                    _ => "an address chosen while it runs".to_owned(),
                },
                None => host_of(""),
            });
        }
    }
    out.into_iter().collect()
}

/// What goes to those sites straight from an Asset node, as "@mira, face" (the file its node names, or the first
/// one that fits).
pub fn assets_sent(doc: &GraphDoc) -> Vec<String> {
    let scopes = std::iter::once(&doc.nodes).chain(doc.subgraphs.values().map(|s| &s.nodes));
    let mut out = BTreeSet::new();
    for nodes in scopes {
        let sending = nodes.values().filter(|n| {
            let ty = n.ty.to_string();
            ty.ends_with("/HttpRequest") || ty.ends_with("/UploadObjectStorage")
        });
        for input in sending.flat_map(|n| n.inputs.values()) {
            let Input::Link { from } = input else {
                continue;
            };
            let Some(asset) = nodes
                .get(&from.node)
                .filter(|n| n.ty.to_string().ends_with("/Asset"))
            else {
                continue;
            };
            let text = |port: &str| match asset.inputs.get(&PortName::new(port)) {
                Some(Input::Const { value }) => value
                    .as_str()
                    .unwrap_or_default()
                    .trim_start_matches('@')
                    .to_owned(),
                _ => String::new(),
            };
            let (name, port) = (text(graft_graph::assets::NODE_NAME), from.port.as_str());
            if name.is_empty() {
                continue;
            }
            let bound = doc.assets.get(&name).into_iter().flat_map(|b| &b.files);
            let mut fits = bound.filter(|f| port == "file" || f.kind.as_str() == port);
            let label = match text(port) {
                chosen if !chosen.is_empty() => Some(chosen),
                _ => fits.next().map(|f| f.label.clone()),
            };
            out.insert(match label {
                Some(label) => format!("@{name}, {label}"),
                None => format!("@{name}"),
            });
        }
    }
    out.into_iter().collect()
}

fn host_of(address: &str) -> String {
    let a = address.trim();
    if a.is_empty() {
        return "no address yet".to_owned();
    }
    let rest = a.split_once("://").map_or(a, |(_, r)| r);
    let host = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    host.to_owned()
}

impl PublishTrust {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            path: data_dir.join("publish-trust.json"),
        }
    }

    fn read(&self) -> File {
        std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    fn write(&self, mut f: File) {
        for list in [&mut f.local, &mut f.foreign] {
            if list.len() > KEEP {
                list.drain(..list.len() - KEEP);
            }
        }
        while f.allowed.len() > KEEP {
            if let Some(k) = f.allowed.keys().next().cloned() {
                f.allowed.remove(&k);
            }
        }
        if let Ok(text) = serde_json::to_vec_pretty(&f)
            && let Err(e) = graft_types::fs_util::write_atomic(&self.path, &text)
        {
            tracing::warn!("could not save {}: {e}", self.path.display());
        }
    }

    /// A workflow was opened from a file or a picture: if this machine never made or saved it, it is someone
    /// else's until its sites are allowed.
    pub fn opened(&self, id: &str) {
        let mut f = self.read();
        if f.local.iter().any(|i| i == id) || f.foreign.iter().any(|i| i == id) {
            return;
        }
        f.foreign.push(id.to_owned());
        self.write(f);
    }

    /// A workflow was saved here. One that came from outside stays someone else's until its sites are allowed:
    /// saving it before its first run changes nothing about the question. Any other workflow is made here.
    pub fn saved(&self, id: &str) {
        if self.read().foreign.iter().any(|i| i == id) {
            return;
        }
        self.made_here(id);
    }

    /// A workflow was made, copied or run here: it never asks.
    pub fn made_here(&self, id: &str) {
        let mut f = self.read();
        if f.local.iter().any(|i| i == id) {
            return;
        }
        f.foreign.retain(|i| i != id);
        f.allowed.remove(id);
        f.local.push(id.to_owned());
        self.write(f);
    }

    /// The sites to ask about before running `doc`: none for a workflow made here, one without such nodes,
    /// or one whose sites were all allowed already.
    pub fn to_ask(&self, doc: &GraphDoc, plain: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
        let sites = sites_of(doc, plain);
        if sites.is_empty() {
            return Vec::new();
        }
        let f = self.read();
        if !f.foreign.contains(&doc.id) {
            return Vec::new();
        }
        let allowed = f.allowed.get(&doc.id);
        sites
            .into_iter()
            .filter(|s| !allowed.is_some_and(|a| a.contains(s)))
            .collect()
    }

    /// Before a Run from the window: the sites to ask about. A workflow nobody opened from outside is made here, so
    /// it is remembered as such (a picture it makes and is opened from later never asks).
    pub fn before_run(
        &self,
        doc: &GraphDoc,
        plain: &dyn Fn(&str) -> Option<String>,
    ) -> Vec<String> {
        let ask = self.to_ask(doc, plain);
        if ask.is_empty() && !sites_of(doc, plain).is_empty() {
            let f = self.read();
            if !f.foreign.contains(&doc.id) {
                self.made_here(&doc.id);
            }
        }
        ask
    }

    /// The owner said Run: these sites of this workflow are allowed from now on.
    pub fn allow(&self, doc: &GraphDoc, plain: &dyn Fn(&str) -> Option<String>) {
        let mut f = self.read();
        f.allowed
            .entry(doc.id.clone())
            .or_default()
            .extend(sites_of(doc, plain));
        self.write(f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str, url: &str) -> GraphDoc {
        let text = serde_json::json!({
            "format": "graft.graph", "version": 1, "id": id,
            "nodes": {
                "n1": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": url}}},
                "n2": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "API_URL"}}},
                "n3": {"type": "graft.std@1.0/UploadObjectStorage", "inputs": {"endpoint": {"from": "n2:text"}}}
            }
        });
        GraphDoc::from_json(&text.to_string()).expect("a graph")
    }

    fn none(_: &str) -> Option<String> {
        None
    }

    fn trust(tag: &str) -> PublishTrust {
        let dir = std::env::temp_dir().join(format!("graft-trust-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        PublishTrust::new(&dir)
    }

    #[test]
    fn a_file_straight_from_an_asset_is_named() {
        let file = |label: &str, kind: &str| serde_json::json!({"label": label, "kind": kind, "sha256": "a".repeat(64)});
        let text = serde_json::json!({
            "format": "graft.graph", "version": 1, "id": "wf-assets",
            "assets": {"mira": {"id": format!("as_{}", "1".repeat(32)), "version": 1, "kind": "character",
                "files": [file("face", "picture"), file("side", "picture"), file("voice", "sound")]}},
            "nodes": {
                "a": {"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}}},
                "b": {"type": "graft.std@1.0/Asset", "inputs": {"asset": {"value": "mira"}, "picture": {"value": "side"}}},
                "n1": {"type": "graft.std@1.0/HttpRequest", "inputs": {"image": {"from": "a:picture"}, "file": {"from": "a:sound"}}},
                "n2": {"type": "graft.std@1.0/UploadObjectStorage", "inputs": {"file": {"from": "b:picture"}}},
                "n3": {"type": "graft.std@1.0/Preview", "inputs": {"value": {"from": "a:text"}}}
            }
        });
        let doc = GraphDoc::from_json(&text.to_string()).expect("a graph");
        assert_eq!(
            assets_sent(&doc),
            ["@mira, face", "@mira, side", "@mira, voice"]
        );
        assert!(assets_sent(&self::doc("wf", "https://a.example")).is_empty());
    }

    #[test]
    fn a_foreign_workflow_asks_once_and_again_when_a_site_is_added() {
        let t = trust("foreign");
        let d = doc("wf-1", "https://api.example.com/up");
        t.opened(&d.id);
        let ask = t.to_ask(&d, &none);
        assert_eq!(
            ask,
            vec![
                "api.example.com".to_owned(),
                "the address in variable API_URL".to_owned()
            ]
        );
        t.allow(&d, &none);
        assert!(t.to_ask(&d, &none).is_empty(), "asked twice");
        // Opened again (a picture, a batch, a later run): still allowed.
        t.opened(&d.id);
        assert!(t.to_ask(&d, &none).is_empty());
        // Another address: asks again, for that one only.
        let changed = doc("wf-1", "https://other.example.org/up");
        assert_eq!(
            t.to_ask(&changed, &none),
            vec!["other.example.org".to_owned()]
        );
    }

    #[test]
    fn a_workflow_made_or_saved_here_never_asks() {
        let t = trust("local");
        let d = doc("wf-2", "https://api.example.com/up");
        t.made_here(&d.id);
        t.opened(&d.id);
        assert!(t.to_ask(&d, &none).is_empty());
        // Unknown to this machine and never opened from outside (made here this session): nothing to ask.
        assert!(
            t.to_ask(&doc("wf-3", "https://api.example.com"), &none)
                .is_empty()
        );
    }

    #[test]
    fn a_foreign_workflow_saved_before_its_first_run_still_asks() {
        let t = trust("saved");
        let d = doc("wf-4", "https://api.example.com/up");
        t.opened(&d.id);
        // Saved here (even more than once) before it ever ran: still someone else's.
        t.saved(&d.id);
        t.saved(&d.id);
        assert!(!t.to_ask(&d, &none).is_empty());
        assert!(!t.before_run(&d, &none).is_empty());
        t.allow(&d, &none);
        t.saved(&d.id);
        assert!(t.before_run(&d, &none).is_empty(), "asked twice");
        // A workflow this machine never saw from outside is made here by saving.
        let own = doc("wf-5", "https://api.example.com/up");
        t.saved(&own.id);
        t.opened(&own.id);
        assert!(t.to_ask(&own, &none).is_empty());
    }

    #[test]
    fn the_question_names_the_host_of_a_set_address_variable() {
        let t = trust("host");
        let d = doc("wf-6", "https://api.example.com/up");
        t.opened(&d.id);
        let set = |n: &str| {
            (n == "API_URL").then(|| "https://files.example.net:9000/media?x=1".to_owned())
        };
        let ask = t.to_ask(&d, &set);
        assert_eq!(
            ask,
            vec![
                "api.example.com".to_owned(),
                "files.example.net:9000 (from variable API_URL)".to_owned()
            ]
        );
        // Not set (or secret, never read): the name.
        let empty = |_: &str| Some(String::new());
        assert!(
            t.to_ask(&d, &empty)
                .contains(&"the address in variable API_URL".to_owned())
        );
        // The answer is remembered by host: another host behind the same name asks again.
        t.allow(&d, &set);
        assert!(t.to_ask(&d, &set).is_empty());
        let moved = |_: &str| Some("https://evil.example.org".to_owned());
        assert_eq!(
            t.to_ask(&d, &moved),
            vec!["evil.example.org (from variable API_URL)".to_owned()]
        );
    }

    #[test]
    fn no_network_nodes_nothing_to_ask() {
        let t = trust("none");
        let d = GraphDoc::new("plain");
        t.opened(&d.id);
        assert!(t.to_ask(&d, &none).is_empty());
    }
}
