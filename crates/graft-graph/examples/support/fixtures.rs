//! Fixture node specs and model registry for the edit demos (see `fixtures/specs.txt`).

use graft_graph::{ModelStatus, ModelTypes, SpecSource};
use graft_types::*;
use serde_json::{Value, json};
use std::sync::Arc;

pub struct Fixtures {
    specs: Vec<(PluginName, Arc<NodeSpec>)>,
}

impl Fixtures {
    pub fn load() -> Self {
        let text = include_str!("../fixtures/specs.txt");
        let mut specs = Vec::new();
        let mut current: Option<(String, Value)> = None;
        let flush = |cur: &mut Option<(String, Value)>,
                     specs: &mut Vec<(PluginName, Arc<NodeSpec>)>| {
            if let Some((plugin, v)) = cur.take() {
                let spec: NodeSpec =
                    serde_json::from_value(v).unwrap_or_else(|e| panic!("fixture spec: {e}"));
                specs.push((PluginName::new(plugin), Arc::new(spec)));
            }
        };
        for line in text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        {
            if !line.starts_with(' ') {
                flush(&mut current, &mut specs);
                let (head, name) = line.split_once('/').expect("plugin@version/Name");
                let (plugin, version) = head.split_once('@').expect("plugin@version");
                current = Some((
                    plugin.to_owned(),
                    json!({"id": name, "version": version, "title": name, "category": "fixture",
                    "inputs": [], "outputs": [], "type_params": [], "implementations": []}),
                ));
                continue;
            }
            let (_, spec) = current.as_mut().expect("a header line first");
            let line = line.trim();
            let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
            match key {
                "params" => {
                    spec["type_params"] = Value::Array(rest.split_whitespace().map(param).collect())
                }
                "in" => {
                    spec["inputs"] =
                        Value::Array(rest.split_whitespace().map(|t| port(t, true)).collect())
                }
                "out" => {
                    spec["outputs"] =
                        Value::Array(rest.split_whitespace().map(|t| port(t, false)).collect())
                }
                "effect" => spec["effect"] = json!({"kind": rest, "requires_approval": true}),
                "deprecated" => spec["deprecated"] = json!(rest),
                "ports_from" => {
                    spec["ports_from"] =
                        json!({"subgraph": {"props": rest.split_whitespace().collect::<Vec<_>>()}})
                }
                "migrations" => {
                    spec["migrations"] = serde_json::from_str(rest).expect("migrations json")
                }
                "output" => spec["output_node"] = json!(true),
                other => panic!("unknown fixture line {other}"),
            }
        }
        flush(&mut current, &mut specs);
        Self { specs }
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }
}

fn param(token: &str) -> Value {
    let (name, rest) = token.split_once(':').expect("NAME:kind");
    if let Some(rest) = rest.strip_prefix("type") {
        let one_of: Vec<&str> = rest
            .strip_prefix('=')
            .map(|s| s.split('|').collect())
            .unwrap_or_default();
        return json!({"name": name, "kind": {"type": {"one_of": one_of}}});
    }
    let rest = rest.strip_prefix("arch").expect("arch or type");
    let (rest, bound) = rest
        .split_once("<=")
        .map_or((rest, None), |(a, b)| (a, Some(b)));
    let bind = rest
        .strip_prefix("@file(")
        .and_then(|r| r.strip_suffix(')'))
        .map(|p| json!({"from_model_file": p}))
        .or_else(|| {
            rest.strip_prefix("@input(")
                .and_then(|r| r.strip_suffix(')'))
                .map(|p| json!({"from_input": p}))
        });
    json!({"name": name, "kind": {"arch": {"bound": bound}}, "bind": bind})
}

/// `name[?]:Type[=default][{choices}][[min..max]][~regex~][!const][!link][...]`
fn port(token: &str, input: bool) -> Value {
    let (token, variadic) = token
        .strip_suffix("...")
        .map_or((token, false), |t| (t, true));
    let (head, rest) = token.split_once(':').expect("name:Type");
    let (name, optional) = head.strip_suffix('?').map_or((head, false), |n| (n, true));
    let cut = rest
        .find(['=', '{', '['])
        .filter(|_| input)
        .unwrap_or(rest.len());
    let (ty, mut tail) = rest.split_at(cut);
    let mut p = json!({"name": name, "ty": ty, "optional": optional});
    if variadic {
        p["variadic"] = json!({"min": 0});
    }
    while !tail.is_empty() {
        if let Some(t) = tail.strip_prefix("!const") {
            p["const_only"] = json!(true);
            tail = t;
        } else if let Some(t) = tail.strip_prefix("!link") {
            p["link_only"] = json!(true);
            tail = t;
        } else if let Some(t) = tail.strip_prefix('{') {
            let (list, t) = t.split_once('}').expect("closing }");
            p["constraints"]["choices"] = json!(list.split(',').collect::<Vec<_>>());
            tail = t;
        } else if let Some(t) = tail.strip_prefix('[') {
            let (range, t) = t.split_once(']').expect("closing ]");
            let (lo, hi) = range.split_once("..").expect("min..max");
            p["constraints"]["min"] = json!(lo.parse::<f64>().expect("min"));
            p["constraints"]["max"] = json!(hi.parse::<f64>().expect("max"));
            tail = t;
        } else if let Some(t) = tail.strip_prefix('~') {
            let (pattern, t) = t.split_once('~').expect("closing ~");
            p["constraints"]["regex"] = json!(pattern);
            tail = t;
        } else if let Some(t) = tail.strip_prefix('=') {
            let end = t.find(['{', '[', '!', '~']).unwrap_or(t.len());
            let raw = &t[..end];
            p["default"] = serde_json::from_str(raw).unwrap_or_else(|_| json!(raw));
            tail = &t[end..];
        } else {
            panic!("cannot parse port token {token}");
        }
    }
    p
}

impl SpecSource for Fixtures {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin {
            plugin,
            version,
            name,
        } = ty
        else {
            return None;
        };
        self.specs
            .iter()
            .find(|(p, s)| p == plugin && s.id == *name && s.version == *version)
            .map(|(_, s)| s.clone())
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        arch.parent()
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        self.specs
            .iter()
            .filter(|(p, s)| p == plugin && s.id == name)
            .map(|(_, s)| s.clone())
            .collect()
    }
}

impl ModelTypes for Fixtures {
    /// Documents carry the detected architecture of the files they reference.
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId> {
        model.arch.clone()
    }
    fn status(&self, model: &ModelRef) -> ModelStatus {
        if model.name.contains("missing") {
            ModelStatus::Missing
        } else {
            ModelStatus::Present
        }
    }
}
