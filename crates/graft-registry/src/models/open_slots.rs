//! Model slots a document leaves open. A model reference with no hash whose name holds a `*`
//! (`*`, `*.gguf`) asks for any installed file of its kind and architecture whose name (folders included) matches;
//! opening the document replaces it with the installed file. Examples and templates use this, so they
//! never name a file that exists on one machine only.

use graft_graph::{GraphDoc, Input, Node, for_each_node_mut};
use graft_types::{ModelRef, PortName};
use std::path::PathBuf;

use super::{FileFormat, ModelEntry};

/// Whether a reference's name is a pattern (it holds a `*`) rather than a file name.
pub(crate) fn is_pattern(name: &str) -> bool {
    name.contains('*')
}

/// `*` matches any run of characters; the rest compares without regard to case.
pub(crate) fn glob(pattern: &str, text: &str) -> bool {
    let (p, t) = (pattern.to_lowercase(), text.to_lowercase());
    let parts: Vec<&str> = p.split('*').collect();
    if parts.len() == 1 {
        return t == p;
    }
    let Some(mut rest) = t.strip_prefix(parts[0]) else {
        return false;
    };
    for mid in &parts[1..parts.len() - 1] {
        let Some(at) = rest.find(mid) else {
            return false;
        };
        rest = &rest[at + mid.len()..];
    }
    rest.ends_with(parts[parts.len() - 1])
}

/// The architecture a reference asks for, as an installed file has it: a prefix of its architecture
/// (`flux1` finds `flux1.dev`), or its sub-type (`clip_l`, `t5xxl`).
fn arch_fits(wanted: &str, e: &ModelEntry) -> bool {
    let d = &e.detected;
    d.subtype.as_deref() == Some(wanted)
        || d.arch.as_ref().is_some_and(|a| {
            let a = a.as_str();
            a == wanted
                || (wanted == "flux1.dev" && a == "flux1.krea") // Krea dev is a FLUX.1 dev with other weights
                || a.starts_with(&format!("{wanted}."))
                || wanted.starts_with(&format!("{a}."))
        })
}

/// Replaces every open slot of `graph` (and its subgraphs) with an installed model. A slot with no
/// match stays as written, so the run reports it as missing. A prediction-type input on the same node,
/// or a "v-pred" tag on the graph, steers the choice between eps and v-prediction checkpoints;
/// safetensors come before GGUF; two slots of one kind take different files while there are enough.
/// Returns how many slots were filled.
pub fn fill_open_slots(graph: &mut GraphDoc, models: &[ModelEntry]) -> usize {
    let mut used: Vec<PathBuf> = Vec::new();
    let mut filled = 0;
    let v_pred = graph.meta.tags.iter().any(|t| t == "v-pred");
    for_each_node_mut(&mut graph.nodes, |_, node| {
        filled += fill_node(node, models, v_pred, &mut used)
    });
    for sub in graph.subgraphs.values_mut() {
        for_each_node_mut(&mut sub.nodes, |_, node| {
            filled += fill_node(node, models, v_pred, &mut used)
        });
    }
    filled
}

fn fill_node(
    node: &mut Node,
    models: &[ModelEntry],
    v_pred: bool,
    used: &mut Vec<PathBuf>,
) -> usize {
    let wants_v = v_pred || node.inputs.get(&PortName::new("prediction")).is_some_and(|i| matches!(i, Input::Const { value } if value.as_str().is_some_and(|p| p.starts_with('v'))));
    let mut filled = 0;
    for input in node.inputs.values_mut() {
        let Input::Const { value } = input else {
            continue;
        };
        let Ok(want) = serde_json::from_value::<ModelRef>(value.clone()) else {
            continue;
        };
        if want.sha256.is_some() || !is_pattern(&want.name) {
            continue;
        }
        let mut found: Vec<&ModelEntry> = models
            .iter()
            .filter(|m| {
                m.detected.unsupported.is_none()
                    && m.is_folder() == want.folder
                    && m.detected.kind == want.kind
                    && want.arch.as_ref().is_none_or(|a| arch_fits(a.as_str(), m))
                    && glob(&want.name, &m.name)
            })
            .collect();
        found.sort_by_key(|m| {
            let v_pred = m
                .detected
                .prediction
                .as_deref()
                .is_some_and(|p| p.starts_with('v'));
            (
                v_pred != wants_v,
                used.contains(&m.path),
                m.format == FileFormat::Gguf,
                m.name.clone(),
            )
        });
        let Some(model) = found.first() else { continue };
        used.push(model.path.clone());
        let reference = ModelRef {
            sha256: model.sha256.clone(),
            name: model.name.clone(),
            kind: model.detected.kind.clone(),
            arch: model.detected.arch.clone().or(want.arch),
            size: Some(model.size),
            folder: model.is_folder(),
            sources: Vec::new(),
        };
        if let Ok(v) = serde_json::to_value(reference) {
            *value = v;
            filled += 1;
        }
    }
    filled
}
