//! The starter graphs shipped with the app (`assets/templates/`, embedded) and how one becomes a new
//! document: a fresh id and, where the engine knows model files, real files in place of the
//! placeholder model names.

use graft_graph::{GraphDoc, Input, Node, for_each_node_mut};
use graft_registry::ModelEntry;
use serde_json::Value;

macro_rules! embedded {
    ($($file:literal),* $(,)?) => {
        &[$(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/templates/", $file, ".graft.json"))),*]
    };
}

const FILES: &[&str] = embedded!["sdxl-text-to-image", "sdxl-vpred", "sdxl-hires-fix", "sdxl-lora", "flux-dev", "flux-schnell"];

#[derive(Clone, Debug)]
pub struct Template {
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub graph: GraphDoc,
    /// Model inputs the template names (kind, arch), for the card's "needs" line.
    pub needs: Vec<String>,
}

/// Every embedded template that parses (a broken one is logged and left out).
pub fn templates() -> Vec<Template> {
    FILES
        .iter()
        .filter_map(|text| match GraphDoc::load(text) {
            Ok(graph) => Some(Template::new(graph)),
            Err(e) => {
                tracing::error!("an embedded template does not load: {e}");
                None
            }
        })
        .collect()
}

fn model_slots(graph: &GraphDoc) -> Vec<(String, String, Option<String>)> {
    let mut out = Vec::new();
    for node in graph.nodes.values() {
        for (port, input) in &node.inputs {
            if let Input::Const { value } = input {
                if let (Some(kind), Some(_)) = (value.get("kind").and_then(Value::as_str), value.get("name")) {
                    out.push((port.to_string(), kind.to_owned(), value.get("arch").and_then(Value::as_str).map(str::to_owned)));
                }
            }
        }
    }
    out
}

impl Template {
    fn new(graph: GraphDoc) -> Self {
        let mut needs: Vec<String> = Vec::new();
        for (_, kind, arch) in model_slots(&graph) {
            let label = match arch {
                Some(a) => format!("{} {}", crate::models::arch_label(&a), crate::display::words(&kind)),
                None => crate::display::words(&kind),
            };
            if !needs.contains(&label) {
                needs.push(label);
            }
        }
        Self { title: graph.meta.title.clone(), description: graph.meta.description.clone(), tags: graph.meta.tags.clone(), needs, graph }
    }

    /// A new document from the template: fresh id, model slots filled from `models` where a
    /// supported file of the right kind and architecture exists.
    pub fn instantiate(&self, models: &[ModelEntry]) -> GraphDoc {
        let mut graph = self.graph.clone();
        graph.id = uuid::Uuid::now_v7().to_string();
        for_each_node_mut(&mut graph.nodes, |_, node| fill_models(node, models));
        graph
    }
}

fn arch_matches(wanted: &str, found: &str) -> bool {
    found == wanted || found.starts_with(&format!("{wanted}.")) || wanted.starts_with(&format!("{found}."))
}

fn fill_models(node: &mut Node, models: &[ModelEntry]) {
    let wants_v = node.inputs.get(&graft_types::PortName::new("prediction")).is_some_and(|i| matches!(i, Input::Const { value } if value.as_str().is_some_and(|p| p.starts_with('v'))));
    for (port, input) in node.inputs.iter_mut() {
        let Input::Const { value } = input else { continue };
        let (Some(kind), Some(_)) = (value.get("kind").and_then(Value::as_str).map(str::to_owned), value.get("name")) else { continue };
        let arch = value.get("arch").and_then(Value::as_str).map(str::to_owned);
        let subtype = match port.as_str() {
            "clip_l" => Some("clip_l"),
            "t5" => Some("t5xxl"),
            _ => None,
        };
        let fits = |m: &&ModelEntry| {
            let d = &m.detected;
            d.unsupported.is_none()
                && d.kind.as_str() == kind
                && arch.as_deref().is_none_or(|a| d.arch.as_ref().is_some_and(|f| arch_matches(a, f.as_str())))
                && subtype.is_none_or(|s| d.subtype.as_deref() == Some(s))
        };
        let mut found: Vec<&ModelEntry> = models.iter().filter(fits).collect();
        found.sort_by_key(|m| {
            let v_pred = m.detected.prediction.as_deref().is_some_and(|p| p.starts_with('v'));
            (v_pred != wants_v, m.name.clone())
        });
        if let Some(model) = found.first() {
            let reference = graft_types::ModelRef {
                sha256: model.sha256.clone(),
                name: model.name.clone(),
                kind: model.detected.kind.clone(),
                arch: model.detected.arch.clone(),
                size: Some(model.size),
                folder: model.is_folder(),
                sources: Vec::new(),
            };
            if let Ok(v) = serde_json::to_value(reference) {
                *value = v;
            }
        }
    }
}
