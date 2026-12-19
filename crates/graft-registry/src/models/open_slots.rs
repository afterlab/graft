//! Model slots a document leaves open. A model reference with no hash whose name holds a `*`
//! (`*`, `*.gguf`) asks for any installed file of its kind and architecture whose name (folders included) matches;
//! opening the document replaces it with the installed file. Examples and templates use this, so they
//! never name a file that exists on one machine only.
//!
//! A slot takes a file that fits the model it feeds or none at all: the reference's `arch` (an
//! architecture or a sub-type), else what the node and its `family` input need. Among files that fit,
//! the family's standard release comes before its variants (see [`rank`]).

use graft_graph::{EditOp, GraphDoc, Input, Node, NodeMap, Scope, for_each_node_mut};
use graft_types::{ArchId, InPortRef, ModelRef, NodeTypeRef, PortName, needs_family};
use std::path::PathBuf;

use super::{
    FileFormat, ModelEntry,
    slot_needs::{encoder_arch, expert_fits, expert_wanted, family_need, node_need},
    wan::{Expert, expert_of, is_a14b, says_a14b, variant_id},
};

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
/// (`flux1` finds `flux1.dev`), its sub-type (`clip_l`, `t5xxl`), or both (`wan21.i2v14b`).
pub(super) fn arch_fits(wanted: &str, e: &ModelEntry) -> bool {
    let d = &e.detected;
    let variant = variant_id(e);
    let broader = variant.is_none(); // a file that names its variant is that one, not its siblings
    if wan21_vae(wanted, e) {
        return true;
    }
    variant.as_deref() == Some(wanted)
        || d.subtype.as_deref() == Some(wanted)
        || d.arch.as_ref().is_some_and(|a| {
            let a = a.as_str();
            a == wanted
                || (wanted == "flux1.dev" && a == "flux1.krea") // Krea dev is a FLUX.1 dev with other weights
                || (own_weights(a) == own_weights(wanted)
                    && (a.starts_with(&format!("{wanted}."))
                        || (broader && wanted.starts_with(&format!("{a}.")))))
        })
}

/// The Wan 2.1 autoencoder is detected by its layout, which the Qwen-Image one copied.
fn wan21_vae(wanted: &str, e: &ModelEntry) -> bool {
    let d = &e.detected;
    d.kind.as_str() == "vae"
        && (wanted == "wan21" || wanted.starts_with("wan21."))
        && d.arch.as_ref().is_some_and(|a| a.as_str() == "qwen_image")
}

/// Sub-architectures whose files never stand in for the family's, nor the family's for them: the
/// layered Qwen-Image has its own transformer and an RGBA autoencoder of the same latent width.
fn own_weights(arch: &str) -> bool {
    arch.ends_with(".layered")
}

/// Words of a file name that mark a variant of its family's standard release: made for another task or
/// another number of steps. The header is the same, so the name is all there is.
const VARIANT_WORDS: &[&str] = &[
    "edit",
    "inpaint",
    "inpainting",
    "fill",
    "turbo",
    "lightning",
    "hyper",
    "lcm",
    "dmd",
    "dmd2",
    "distill",
    "distilled",
    "refiner",
    "pe",
    "pup",
    "small",
    "tiny",
    "lite",
    // PuLID was trained with the EVA02-CLIP release made at 336 pixels, not the resized one
    "224to336",
    "s4b",
    // MiniMax H3 with reference inputs, and the step-distilled or retrained Wan releases
    "ref2va",
    "ref2v",
    "causvid",
    "fastwan",
    "fusionx",
    "lightx2v",
    "phantom",
    "skyreels",
];

/// 0 for a standard release, 1 for a variant: a special autoencoder by its header (a sub-type such as
/// `small_decoder`, or a file that cannot encode), or a variant by its name.
fn variant(e: &ModelEntry) -> u8 {
    let d = &e.detected;
    let name = e.name.to_lowercase();
    let file = name.rsplit('/').next().unwrap_or(&name);
    // A shard or a `model.safetensors` has its release's name on the folder.
    let words = |s: &str| {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| VARIANT_WORDS.contains(&w))
    };
    let generic = ["model.", "diffusion_pytorch_model.", "pytorch_model."]
        .iter()
        .any(|g| file.starts_with(g));
    let special_vae = d.kind.as_str() == "vae"
        && (d.subtype.is_some() || !d.capabilities.iter().any(|c| c == "encoder"));
    // FLUX.2 klein is the distilled release; its undistilled sibling says "base".
    let klein_base = d
        .arch
        .as_ref()
        .is_some_and(|a| a.as_str().starts_with("flux2.klein"))
        && file.contains("base");
    u8::from(special_vae || klein_base || words(if generic { &name } else { file }))
}

/// 0 when an autoencoder's name is the wanted family's, 1 when it only shares the layout (the Wan 2.1
/// autoencoder in a Qwen-Image slot decodes, with other weights, and the other way round).
fn other_family(e: &ModelEntry, wanted: &str) -> u8 {
    let d = &e.detected;
    let own = match (d.kind.as_str(), d.arch.as_ref().map(|a| a.as_str())) {
        ("vae", Some("qwen_image")) if wanted.starts_with("wan21") => "wan",
        ("vae", Some("qwen_image")) => "qwen",
        ("vae", Some("sdxl")) => "xl",
        _ => return 0,
    };
    u8::from(!e.name.to_lowercase().contains(own))
}

/// The transformer a LoRA goes on: the Wan sizes and experts each have LoRAs of their own.
#[derive(Clone, Debug)]
struct Base {
    expert: Option<Expert>,
    model: ModelEntry,
}

/// The loader at the top of a LoRA node's `model` chain, with the file its slot took.
fn base_of(nodes: &NodeMap, node: &Node, models: &[ModelEntry]) -> Option<Base> {
    let mut at = node;
    for _ in 0..nodes.len() {
        let Some(Input::Link { from }) = at.inputs.get(&PortName::new("model")) else {
            break;
        };
        at = nodes.get(&from.node)?;
    }
    at.inputs.values().find_map(|input| {
        let Input::Const { value } = input else {
            return None;
        };
        let m = serde_json::from_value::<ModelRef>(value.clone()).ok()?;
        let model = models
            .iter()
            .find(|e| e.name == m.name && e.detected.kind.as_str() == "diffusion_model")?;
        Some(Base {
            expert: expert_wanted(at).or_else(|| expert_of(&model.name)),
            model: model.clone(),
        })
    })
}

/// Whether a LoRA has the width of its model and is not the other expert's.
fn lora_fits(lora: &ModelEntry, base: &Base) -> bool {
    let (Some(size), Some(variant)) = (
        lora.detected.subtype.as_deref(),
        variant_or_arch(&base.model),
    ) else {
        return true;
    };
    if !size.starts_with("wan") || !variant.starts_with("wan") {
        return true;
    }
    let needs = if variant.starts_with("wan22") {
        "wan5b"
    } else if variant.ends_with("1_3b") || variant.ends_with("1_7b") {
        "wan1_3b"
    } else {
        "wan14b"
    };
    size == needs && !matches!((base.expert, expert_of(&lora.name)), (Some(a), Some(b)) if a != b)
}

fn variant_or_arch(e: &ModelEntry) -> Option<String> {
    variant_id(e).or_else(|| e.detected.arch.as_ref().map(|a| a.to_string()))
}

/// How far a LoRA's name is from its Wan model: the release (2.1 or 2.2 A14B), the expert, the task.
fn lora_distance(lora: &ModelEntry, base: &Base) -> u8 {
    let wan = |e: &ModelEntry| {
        e.detected
            .arch
            .as_ref()
            .is_some_and(|a| a.as_str().starts_with("wan21"))
    };
    if !wan(lora) || !wan(&base.model) {
        return 0;
    }
    let name = lora.name.to_lowercase();
    let variant = variant_or_arch(&base.model).unwrap_or_default();
    let other_task = ["t2v", "i2v"]
        .iter()
        .any(|task| name.contains(task) && !variant.contains(task));
    4 * u8::from(says_a14b(&name) != is_a14b(&base.model))
        + 2 * u8::from(expert_of(&name) != base.expert)
        + u8::from(other_task)
}

/// Replaces every open slot of `graph` (and its subgraphs) with an installed model that fits it. A slot
/// nothing fits stays open, so the run reports what it needs (a text encoder's slot then names the encoder of
/// its family). Returns how many slots were filled.
pub fn fill_open_slots(graph: &mut GraphDoc, models: &[ModelEntry]) -> usize {
    // Every role of a file fills slots of its kind (a Stable Audio 3 checkpoint is its own autoencoder too).
    let models: Vec<ModelEntry> = models.iter().flat_map(ModelEntry::roles).collect();
    let models = &models[..];
    let mut used: Vec<PathBuf> = Vec::new();
    let mut filled = 0;
    let v_pred = graph.meta.tags.iter().any(|t| t == "v-pred");
    // The LoRA slots come after the models they go on.
    for loras in [false, true] {
        let mut fill = |nodes: &mut NodeMap| {
            let before = nodes.clone();
            for_each_node_mut(nodes, |_, node| {
                let base = loras.then(|| base_of(&before, node, models)).flatten();
                filled += fill_node(node, models, (v_pred, loras), base.as_ref(), &mut used)
            });
        };
        fill(&mut graph.nodes);
        for sub in graph.subgraphs.values_mut() {
            fill(&mut sub.nodes);
        }
    }
    filled
}

/// The edits that fill the open slots of `graph` an installed model fits now: a workflow opened before its model
/// was downloaded takes it once it arrives.
pub fn open_slot_edits(graph: &GraphDoc, models: &[ModelEntry]) -> Vec<EditOp> {
    let mut filled = graph.clone();
    if fill_open_slots(&mut filled, models) == 0 {
        return Vec::new();
    }
    let mut ops = Vec::new();
    let mut changed = |scope: Scope, before: &NodeMap, after: &NodeMap| {
        for (id, node) in after {
            let Some(old) = before.get(id) else { continue };
            for (port, input) in &node.inputs {
                if let Input::Const { value } = input
                    && old.inputs.get(port) != Some(input)
                    && !value["name"].as_str().is_some_and(is_pattern)
                {
                    ops.push(EditOp::SetInput {
                        scope: scope.clone(),
                        to: InPortRef {
                            node: id.clone(),
                            port: port.clone(),
                        },
                        value: value.clone(),
                    });
                }
            }
        }
    };
    changed(Scope::Root, &graph.nodes, &filled.nodes);
    for (id, sub) in &graph.subgraphs {
        if let Some(after) = filled.subgraphs.get(id) {
            changed(Scope::Subgraph(id.clone()), &sub.nodes, &after.nodes);
        }
    }
    ops
}

/// The same for values that override inputs of root nodes for one run (`graft run --set n:ckpt={"name":"*xl*",...}`): each
/// pattern becomes the installed file its slot would get if the document held it.
pub fn fill_open_values(
    graph: &GraphDoc,
    values: &mut [(InPortRef, serde_json::Value)],
    models: &[ModelEntry],
) {
    let open = |value: &serde_json::Value| {
        serde_json::from_value::<ModelRef>(value.clone())
            .is_ok_and(|m| m.sha256.is_none() && is_pattern(&m.name))
    };
    if !values.iter().any(|(_, value)| open(value)) {
        return;
    }
    let mut graph = graph.clone();
    for (to, value) in values.iter() {
        if let Some(node) = graph.nodes.get_mut(&to.node) {
            let value = value.clone();
            node.inputs.insert(to.port.clone(), Input::Const { value });
        }
    }
    fill_open_slots(&mut graph, models);
    for (to, value) in values.iter_mut().filter(|(_, value)| open(value)) {
        if let Some(Input::Const { value: file }) = graph
            .nodes
            .get(&to.node)
            .and_then(|n| n.inputs.get(&to.port))
        {
            *value = file.clone();
        }
    }
}

/// What a slot asks for beyond the files that fit it.
struct Wish<'a> {
    v_pred: bool,
    arch: &'a str,
    expert: Option<Expert>,
    base: Option<&'a Base>,
}

/// The order among files that fit, first one first: the prediction type the node (its `prediction`
/// input) or the graph (a "v-pred" tag) asks for; a file that names the expert, a LoRA made for its model; a LoRA
/// no other slot took yet; a standard release before a variant; the family's own autoencoder; safetensors before
/// GGUF; then the name.
fn rank(m: &ModelEntry, wish: &Wish, used: &[PathBuf]) -> (bool, u8, bool, u8, u8, bool, String) {
    let is_v = m
        .detected
        .prediction
        .as_deref()
        .is_some_and(|p| p.starts_with('v'));
    let lora = m.detected.kind.as_str() == "lora";
    let distance = match wish.base {
        Some(base) if lora => lora_distance(m, base),
        _ => u8::from(wish.expert.is_some() && expert_of(&m.name) != wish.expert),
    };
    (
        is_v != wish.v_pred,
        distance,
        lora && used.contains(&m.path),
        variant(m),
        other_family(m, wish.arch),
        m.format == FileFormat::Gguf,
        m.name.clone(),
    )
}

fn fill_node(
    node: &mut Node,
    models: &[ModelEntry],
    (v_pred, loras): (bool, bool),
    base: Option<&Base>,
    used: &mut Vec<PathBuf>,
) -> usize {
    let wants_v = v_pred || node.inputs.get(&PortName::new("prediction")).is_some_and(|i| matches!(i, Input::Const { value } if value.as_str().is_some_and(|p| p.starts_with('v'))));
    let plugin = match &node.ty {
        NodeTypeRef::Plugin { plugin, .. } => Some(plugin),
        NodeTypeRef::Subgraph(_) => None,
    };
    let (mut picks, mut filled) = (Vec::new(), 0);
    for (port, input) in &node.inputs {
        let Input::Const { value } = input else {
            continue;
        };
        let Ok(mut want) = serde_json::from_value::<ModelRef>(value.clone()) else {
            continue;
        };
        if want.sha256.is_some()
            || !is_pattern(&want.name)
            || (want.kind.as_str() == "lora") != loras
        {
            continue;
        }
        let mut named = false;
        if let Some(arch) = encoder_arch(node, port, want.kind.as_str())
            && want.arch.as_ref().is_none_or(|a| a.as_str() != arch)
        {
            want.arch = Some(ArchId::new(arch));
            named = true;
        }
        let only = node_need(node, port);
        let family = match want.arch {
            Some(_) => None,
            None => family_need(node, want.kind.as_str()),
        };
        // "Any file" of a kind that only works with its own family is a guess: the slot stays open.
        if want.arch.is_none()
            && only.is_none()
            && family.is_none()
            && want.name == "*"
            && needs_family(&want.kind)
        {
            continue;
        }
        let arch = want.arch.as_ref().map_or("", |a| a.as_str());
        let wish = Wish {
            v_pred: wants_v,
            arch: match (arch, constant_family(node)) {
                ("", Some(family)) => family,
                (arch, _) => arch,
            },
            expert: expert_wanted(node),
            base,
        };
        let best = models
            .iter()
            .filter(|m| {
                m.detected.unsupported.is_none()
                    && m.is_folder() == want.folder
                    && m.detected.kind == want.kind
                    && want.arch.as_ref().is_none_or(|a| arch_fits(a.as_str(), m))
                    && only.is_none_or(|n| n.met(m))
                    && family.is_none_or(|n| n.met(m))
                    && expert_fits(node, m, arch.contains("a14b"))
                    && (!loras || base.is_none_or(|b| lora_fits(m, b)))
                    && glob(&want.name, &m.name)
            })
            // One file as two things: what the loader's own plugin calls it.
            .min_by_key(|m| (rank(m, &wish, used), m.detected.plugin.as_ref() != plugin));
        let Some(model) = best else {
            if named && let Ok(v) = serde_json::to_value(&want) {
                picks.push((port.clone(), v));
            }
            continue;
        };
        filled += 1;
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
            picks.push((port.clone(), v));
        }
    }
    for (port, v) in picks {
        node.inputs.insert(port, Input::Const { value: v });
    }
    filled
}

fn constant_family(node: &Node) -> Option<&str> {
    match node.inputs.get(&PortName::new("family")) {
        Some(Input::Const { value }) => value.as_str(),
        _ => None,
    }
}

#[cfg(test)]
#[path = "open_slots_tests.rs"]
mod tests;
