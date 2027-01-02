//! What a workflow sends over the network, read from its document: the sites its HTTP Request and Upload to Object Storage
//! nodes contact, and the files and assets that go there (`docs/variables.md`).

use graft_graph::{GraphDoc, Input, Node, NodeMap, named};
use graft_types::{NodeId, NodeTypeRef, PortName, SubgraphId};
use serde_json::Value;
use sha2::Digest;
use std::collections::{BTreeMap, BTreeSet};

/// The value of a plain variable that is set.
pub type Plain<'a> = &'a dyn Fn(&str) -> Option<String>;

/// A node and the subgraph it is in.
pub(crate) type Place<'a> = (Option<&'a SubgraphId>, &'a NodeId);

/// What stands for a site while the address is empty.
pub(crate) const NOWHERE: &str = "no address yet";

/// How what tells a site apart begins when only the run knows the address.
pub(crate) const COMPUTED: &str = "computed ";

/// How the label of a site begins whose variable is a secret or not set.
pub(crate) const IN_VARIABLE: &str = "the address in variable ";

/// Calls of a subgraph in subgraphs are followed this deep.
const DEEP: usize = 16;

/// Where a request goes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Address {
    Host(String),
    Variable(String),
    /// Made while it runs, from these texts (their hash).
    Computed(String),
}

pub(crate) struct Reading<'a>(pub &'a GraphDoc);

fn is_type(node: &Node, name: &str) -> bool {
    matches!(&node.ty, NodeTypeRef::Plugin { name: n, .. } if n == name)
}

/// The input that holds the address, for a node that sends.
fn address_port(node: &Node) -> Option<&'static str> {
    if is_type(node, "HttpRequest") {
        Some("url")
    } else if is_type(node, "UploadObjectStorage") {
        Some("endpoint")
    } else {
        None
    }
}

/// Every text of a value, in lists too.
fn texts<'v>(v: &'v Value, out: &mut Vec<&'v str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(items) => items.iter().for_each(|v| texts(v, out)),
        _ => {}
    }
}

/// Every file a value names, in lists too.
fn files(v: &Value, out: &mut BTreeSet<String>) {
    match v {
        Value::Array(items) => items.iter().for_each(|v| files(v, out)),
        Value::Object(map) => {
            out.extend(map.get("path").and_then(Value::as_str).map(str::to_owned))
        }
        _ => {}
    }
}

impl<'a> Reading<'a> {
    fn scopes(&self) -> impl Iterator<Item = (Option<&'a SubgraphId>, &'a NodeMap)> + use<'a> {
        let doc = self.0;
        let inner = doc.subgraphs.iter().map(|(id, s)| (Some(id), &s.nodes));
        std::iter::once((None, &doc.nodes)).chain(inner)
    }

    pub(crate) fn all(&self) -> impl Iterator<Item = (Place<'a>, &'a Node)> + use<'a> {
        (self.scopes()).flat_map(|(scope, nodes)| nodes.iter().map(move |(id, n)| ((scope, id), n)))
    }

    fn node(&self, (scope, id): Place<'a>) -> Option<&'a Node> {
        match scope {
            None => self.0.nodes.get(id),
            Some(s) => self.0.subgraphs.get(s)?.nodes.get(id),
        }
    }

    fn sending(&self) -> Vec<(Place<'a>, &'a Node, &'static str)> {
        let all = self.all();
        all.filter_map(|(at, n)| Some((at, n, address_port(n)?)))
            .collect()
    }

    /// The subgraphs a node runs: the one it is a call of, or the bodies of a loop or a branch.
    fn bodies(&self, node: &'a Node) -> Vec<&'a SubgraphId> {
        let call = match &node.ty {
            NodeTypeRef::Subgraph(id) => Some(id.as_str()),
            NodeTypeRef::Plugin { .. } => None,
        };
        let named = call
            .into_iter()
            .chain(node.props.values().filter_map(Value::as_str));
        let named = named.map(|n| n.trim_start_matches("@sub/"));
        named
            .filter_map(|n| self.0.subgraphs.keys().find(|k| k.as_str() == n))
            .collect()
    }

    fn callers(&self, sub: &SubgraphId) -> Vec<(Place<'a>, &'a Node)> {
        let all = self.all();
        all.filter(|(_, n)| self.bodies(n).contains(&sub)).collect()
    }

    /// The addresses input `port` of this node can hold.
    fn addresses(&self, at: Place<'a>, port: &PortName, deep: usize, out: &mut BTreeSet<Address>) {
        let input = self.node(at).and_then(|n| n.inputs.get(port));
        let given = match input {
            Some(Input::Link { from }) => Ok(from),
            Some(Input::Const { value }) => Err(value.as_str().unwrap_or_default()),
            None => Err(""),
        };
        let from = match given {
            Ok(from) => from,
            Err(text) => {
                out.insert(Address::Host(text.to_owned()));
                return;
            }
        };
        let computed = || Address::Computed(self.made_of(at));
        if from.node.as_str() != NodeId::SUBGRAPH_INPUTS {
            let source = self.node((at.0, &from.node));
            let name = source.filter(|n| is_type(n, "Variable")).and_then(|n| {
                match n.inputs.get(&PortName::new("name")) {
                    Some(Input::Const { value }) => value.as_str(),
                    _ => None,
                }
            });
            out.insert(name.map_or_else(computed, |n| Address::Variable(n.trim().to_owned())));
            return;
        }
        // The input of the subgraph: what its calls give, or its own value.
        let Some(sub) = at.0 else { return };
        let callers = if deep < DEEP {
            self.callers(sub)
        } else {
            Vec::new()
        };
        let own = (self.0.subgraphs.get(sub))
            .and_then(|s| s.inputs.iter().find(|i| i.name == from.port))
            .and_then(|i| i.default.as_ref()?.as_str());
        let own = || Address::Host(own.unwrap_or_default().to_owned());
        if callers.is_empty() {
            out.insert(if deep < DEEP { own() } else { computed() });
        }
        for (caller, node) in callers {
            let address = match (&node.ty, node.inputs.contains_key(&from.port)) {
                (NodeTypeRef::Subgraph(_), true) => {
                    self.addresses(caller, &from.port, deep + 1, out);
                    continue;
                }
                (NodeTypeRef::Subgraph(_), false) => own(),
                _ => computed(),
            };
            out.insert(address);
        }
    }

    /// What an input is given as a text: written there, in a String node before it, or by the calls of the subgraph it is an
    /// input of. Err: what the node before it makes, as the node it comes from.
    pub(crate) fn given(
        &self,
        at: Place<'a>,
        port: &PortName,
        deep: usize,
        out: &mut Vec<Result<&'a str, Place<'a>>>,
    ) {
        let Some(input) = self.node(at).and_then(|n| n.inputs.get(port)) else {
            return;
        };
        let from = match input {
            Input::Const { value } => return out.extend(value.as_str().map(Ok)),
            Input::Link { from } => from,
        };
        if deep > DEEP {
            return out.push(Err(at));
        }
        if let (Some(sub), NodeId::SUBGRAPH_INPUTS) = (at.0, from.node.as_str()) {
            let own = (self.0.subgraphs.get(sub))
                .and_then(|s| s.inputs.iter().find(|i| i.name == from.port))
                .and_then(|i| i.default.as_ref()?.as_str());
            out.extend(own.map(Ok));
            for (caller, node) in self.callers(sub) {
                match &node.ty {
                    NodeTypeRef::Subgraph(_) => self.given(caller, &from.port, deep + 1, out),
                    // A loop or a branch gives what it makes.
                    _ => out.push(Err(caller)),
                }
            }
            return;
        }
        let source = (at.0, &from.node);
        match self.node(source) {
            Some(node) if is_type(node, "String") => {
                self.given(source, &PortName::new("value"), deep + 1, out);
            }
            _ => out.push(Err(source)),
        }
    }

    /// The texts that something made by this node can be made of, and what tells it from another one.
    pub(crate) fn made_from(&self, at: Place<'a>) -> (Vec<&'a str>, String) {
        let nodes = self.before(at);
        let constants = self.constants(&nodes);
        let mut all = Vec::new();
        constants.iter().for_each(|(_, v)| texts(v, &mut all));
        all.retain(|t| !t.trim().is_empty());
        let kinds: Vec<String> = nodes.values().map(|n| n.ty.to_string()).collect();
        (all, format!("{}:{}", kinds.join(","), self.made_of(at)))
    }

    /// The nodes whose results can reach this one, itself included.
    fn before(&self, at: Place<'a>) -> BTreeMap<Place<'a>, &'a Node> {
        let (mut found, mut open) = (BTreeMap::new(), vec![at]);
        while let Some(at) = open.pop() {
            let Some(node) = self.node(at).filter(|_| !found.contains_key(&at)) else {
                continue;
            };
            found.insert(at, node);
            // A Get reads what the Sets of its name are given.
            if named::kind(&node.ty) == Some(named::NamedKind::Get)
                && let Some((_, nodes)) = self.scopes().find(|(scope, _)| *scope == at.0)
            {
                let name = named::name_of(node).filter(|n| !n.is_empty());
                let sets = nodes.iter().filter(|(_, n)| {
                    let set = named::kind(&n.ty) == Some(named::NamedKind::Set);
                    set && name.is_some() && named::name_of(n) == name
                });
                open.extend(sets.map(|(id, _)| (at.0, id)));
            }
            for input in node.inputs.values() {
                let Input::Link { from } = input else {
                    continue;
                };
                match at
                    .0
                    .filter(|_| from.node.as_str() == NodeId::SUBGRAPH_INPUTS)
                {
                    Some(sub) => open.extend(self.callers(sub).into_iter().map(|(at, _)| at)),
                    None => open.push((at.0, &from.node)),
                }
            }
            for sub in self.bodies(node) {
                let inner = self.0.subgraphs.get(sub);
                let inner = inner.into_iter().flat_map(|s| s.nodes.keys());
                open.extend(inner.map(|id| (Some(sub), id)));
            }
        }
        found
    }

    /// The constants of these nodes, and the values the inputs of their subgraphs have by themselves.
    fn constants(
        &self,
        nodes: &BTreeMap<Place<'a>, &'a Node>,
    ) -> Vec<(Option<(&'a Node, &'a PortName)>, &'a Value)> {
        let mut out = Vec::new();
        for node in nodes.values() {
            out.extend(node.inputs.iter().filter_map(|(port, input)| match input {
                Input::Const { value } => Some((Some((*node, port)), value)),
                Input::Link { .. } => None,
            }));
            out.extend(node.props.values().map(|v| (None, v)));
        }
        let subs: BTreeSet<&SubgraphId> = nodes.keys().filter_map(|(scope, _)| *scope).collect();
        let inputs = subs
            .iter()
            .filter_map(|s| self.0.subgraphs.get(*s))
            .flat_map(|s| &s.inputs);
        out.extend(inputs.filter_map(|i| Some((None, i.default.as_ref()?))));
        out
    }

    /// A short hash of every text an address made while it runs can be made of.
    fn made_of(&self, at: Place<'a>) -> String {
        let nodes = self.before(at);
        let constants = self.constants(&nodes);
        let mut all = Vec::new();
        constants.iter().for_each(|(_, v)| texts(v, &mut all));
        all.sort_unstable();
        let mut hash = sha2::Sha256::new();
        for text in all {
            hash.update((text.len() as u64).to_le_bytes());
            hash.update(text);
        }
        format!("{:x}", hash.finalize()).chars().take(16).collect()
    }
}

/// The sites that the nodes of one type contact, as [`sites`] gives them, and the files and assets that go there or that
/// something is made of. A node of another kind says of its sites nothing.
pub(crate) fn of_type(
    doc: &GraphDoc,
    ty: &str,
    plain: Plain<'_>,
    reads: &dyn Fn(&Node, &PortName) -> bool,
) -> (BTreeSet<(String, String)>, BTreeSet<String>) {
    let of = |n: &Node| n.ty.to_string() == ty;
    let mut named = files_of(doc, reads, &of);
    let reading = Reading(doc);
    if reading.sending().iter().any(|(_, n, _)| of(n)) {
        named.extend(assets_sent(doc));
        return (sites_from(doc, plain, &of), named);
    }
    // A node of a plugin: the addresses among the texts it is given.
    let mut sites = BTreeSet::new();
    for (at, node) in reading.all().filter(|(_, n)| of(n)) {
        for port in node.inputs.keys() {
            let mut given = Vec::new();
            reading.given(at, port, 0, &mut given);
            sites.extend(given.into_iter().filter_map(|one| match one {
                Ok(text) if text.contains("://") => {
                    let host = host_of(text.trim());
                    Some((host.to_lowercase(), host))
                }
                Ok(_) => None,
                Err(source) => {
                    let name = port.as_str().to_lowercase();
                    let address = ["url", "uri", "endpoint", "address", "host"];
                    (address.iter().any(|a| name.contains(a)))
                        .then(|| computed(&reading.made_of(source)))
                }
            }));
        }
    }
    (sites, named)
}

fn computed(from: &str) -> (String, String) {
    (
        format!("{COMPUTED}{from}"),
        "an address chosen while it runs".to_owned(),
    )
}

/// The sites a workflow contacts: what each is remembered by for a workflow made here, and how the question names it. A
/// site is the address's host. For an address that comes from a Variable node, the host of the variable's value when
/// `plain` knows it (a plain variable that is set), else its name. A secret's value is never looked at.
pub(crate) fn sites(doc: &GraphDoc, plain: Plain<'_>) -> BTreeSet<(String, String)> {
    sites_from(doc, plain, &|_| true)
}

fn sites_from(
    doc: &GraphDoc,
    plain: Plain<'_>,
    of: &dyn Fn(&Node) -> bool,
) -> BTreeSet<(String, String)> {
    let doc = Reading(doc);
    let mut found = BTreeSet::new();
    for (at, _, port) in doc.sending().into_iter().filter(|(_, n, _)| of(n)) {
        doc.addresses(at, &PortName::new(port), 0, &mut found);
    }
    let named = |address| match address {
        Address::Host(text) => {
            let host = host_of(&text);
            (host.to_lowercase(), host)
        }
        Address::Variable(name) => {
            let label = match plain(&name).filter(|v| !v.trim().is_empty()) {
                Some(v) => format!("{} (from variable {name})", host_of(&v)),
                None => format!("{IN_VARIABLE}{name}"),
            };
            (format!("variable {name}"), label)
        }
        Address::Computed(from) => computed(&from),
    };
    found.into_iter().map(named).collect()
}

/// The sites as the question names them.
pub fn sites_of(doc: &GraphDoc, plain: Plain<'_>) -> Vec<String> {
    let labels: BTreeSet<String> = sites(doc, plain)
        .into_iter()
        .map(|(_, label)| label)
        .collect();
    labels.into_iter().collect()
}

/// The files that go to those sites, or what the workflow makes of them, as the workflow names them. `reads`: whether an
/// input takes the path of a file or folder as a text.
pub fn files_sent(doc: &GraphDoc, reads: &dyn Fn(&Node, &PortName) -> bool) -> Vec<String> {
    let sending = |n: &Node| address_port(n).is_some();
    files_of(doc, reads, &sending).into_iter().collect()
}

/// The files that reach the nodes `of` is true of.
fn files_of(
    doc: &GraphDoc,
    reads: &dyn Fn(&Node, &PortName) -> bool,
    of: &dyn Fn(&Node) -> bool,
) -> BTreeSet<String> {
    let doc = Reading(doc);
    let mut nodes = BTreeMap::new();
    for (at, _) in doc.all().filter(|(_, n)| of(n)) {
        nodes.extend(doc.before(at));
    }
    let mut out = BTreeSet::new();
    for (place, value) in doc.constants(&nodes) {
        files(value, &mut out);
        if let (Some((node, port)), Some(text)) = (place, value.as_str())
            && !text.trim().is_empty()
            && reads(node, port)
        {
            out.insert(text.trim().to_owned());
        }
    }
    out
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
        return NOWHERE.to_owned();
    }
    let rest = a.split_once("://").map_or(a, |(_, r)| r);
    let host = rest.split(['/', '\\', '?', '#']).next().unwrap_or(rest);
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    host.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn doc(value: Value) -> GraphDoc {
        let mut whole = json!({"format": "graft.graph", "version": 1, "id": "t"});
        for (key, v) in value.as_object().unwrap() {
            whole[key] = v.clone();
        }
        serde_json::from_value(whole).unwrap()
    }

    /// A subgraph that sends to the address and the file its calls give, or its own.
    fn sender(calls: Value) -> GraphDoc {
        doc(json!({
            "nodes": calls,
            "subgraphs": {"s": {"title": "S", "outputs": [],
                "inputs": [{"name": "to", "type": "String", "default": "https://own.example/x"},
                           {"name": "file", "type": "File<*/*>"}],
                "nodes": {"i": {"type": "graft.std@1.0/HttpRequest", "inputs": {
                    "url": {"from": "$in:to"}, "file": {"from": "$in:file"}}}}}}
        }))
    }

    #[test]
    fn a_site_is_found_through_the_subgraph_that_is_given_it() {
        let call = |inputs: Value| json!({"type": "@sub/s", "inputs": inputs});
        let to = |url: &str| json!({"to": {"value": url}});
        let sites = |calls| sites_of(&sender(calls), &|_| None);
        assert_eq!(sites(json!({})), ["own.example"]);
        assert_eq!(sites(json!({"a": call(json!({}))})), ["own.example"]);
        let both =
            json!({"a": call(to("https://a.example/1")), "b": call(to("https://B.example?x"))});
        assert_eq!(sites(both), ["B.example", "a.example"]);
        let variable = json!({"v": {"type": "graft.std@1.0/Variable", "inputs": {"name": {"value": "URL"}}},
            "a": call(json!({"to": {"from": "v:text"}}))});
        assert_eq!(sites(variable), ["the address in variable URL"]);
    }

    #[test]
    fn an_address_made_of_another_text_is_another_site() {
        let made = |text: &str| {
            let doc = doc(json!({"nodes": {
                "t": {"type": "graft.std@1.0/String", "inputs": {"value": {"value": text}}},
                "r": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"from": "t:value"}}}}}));
            super::sites(&doc, &|_| None)
        };
        assert_eq!(made("https://a.example"), made("https://a.example"));
        assert_ne!(made("https://a.example"), made("https://b.example"));
    }

    #[test]
    fn the_files_that_go_to_the_sites_are_named_and_others_are_not() {
        let file = |path: &str| json!({"value": {"path": path}});
        let doc = sender(json!({
            "a": {"type": "@sub/s", "inputs": {"file": file("sent.png")}},
            "b": {"type": "graft.core@1.0/LoadImage", "inputs": {"image": file("made-of.png")}},
            "r": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://x.example"}, "image": {"from": "b:image"}}},
            "l": {"type": "graft.core@1.0/LoadImagesFromFolder", "inputs": {"folder": {"value": "pictures"}}},
            "q": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://x.example"}, "image": {"from": "l:images"}}},
            "here": {"type": "graft.core@1.0/LoadImage", "inputs": {"image": file("stays.png")}},
        }));
        let reads = |_: &Node, port: &PortName| port.as_str() == "folder";
        assert_eq!(
            files_sent(&doc, &reads),
            ["made-of.png", "pictures", "sent.png"]
        );
    }
}
