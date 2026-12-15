//! Model slots a document leaves open. A model reference with no hash whose name holds a `*`
//! (`*`, `*.gguf`) asks for any installed file of its kind and architecture whose name (folders included) matches;
//! opening the document replaces it with the installed file. Examples and templates use this, so they
//! never name a file that exists on one machine only.
//!
//! A slot takes a file that fits the model it feeds or none at all: the reference's `arch` (an
//! architecture or a sub-type), else what the node and its `family` input need. Among files that fit,
//! the family's standard release comes before its variants (see [`rank`]).

use graft_graph::{GraphDoc, Input, Node, for_each_node_mut};
use graft_types::{ModelRef, PortName, needs_family};
use std::path::PathBuf;

use super::{FileFormat, ModelEntry};

/// Whether a reference's name is a pattern (it holds a `*`) rather than a file name.
pub(crate) fn is_pattern(name: &str) -> bool {
    name.contains('*')
}

/// `*` matches any run of characters; the rest compares without regard to case.
fn glob(pattern: &str, text: &str) -> bool {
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
                || (own_weights(a) == own_weights(wanted)
                    && (a.starts_with(&format!("{wanted}."))
                        || wanted.starts_with(&format!("{a}."))))
        })
}

/// Sub-architectures whose files never stand in for the family's, nor the family's for them: the
/// layered Qwen-Image has its own transformer and an RGBA autoencoder of the same latent width.
fn own_weights(arch: &str) -> bool {
    arch.ends_with(".layered")
}

/// What a node's model input takes, beyond the reference's own `arch`.
#[derive(Clone, Copy)]
enum Need {
    /// Files of this architecture or sub-type only, whatever the reference says.
    Only(&'static str),
    /// Files without an architecture only (the first Segment Anything, not SAM 3).
    NoArch,
}

impl Need {
    fn met(self, e: &ModelEntry) -> bool {
        match self {
            Need::Only(a) => arch_fits(a, e),
            Need::NoArch => e.detected.arch.is_none(),
        }
    }
}

/// Inputs that load one release only, though other files share their kind.
fn node_need(node: &Node, port: &PortName) -> Option<Need> {
    let ty = node.ty.to_string();
    let id = ty.rsplit('/').next().unwrap_or(&ty);
    Some(match (id, port.as_str()) {
        ("ApplyInstantID", "instantid") => Need::Only("instantid"),
        ("ApplyPuLID", "pulid") => Need::Only("pulid"),
        ("ApplyPuLID", "eva_clip") => Need::Only("eva02_clip"),
        ("DepthMap", "model") => Need::Only("depth_anything_v2"),
        ("DepthMapDA3", "model") => Need::Only("depth_anything_3"),
        ("Caption", "model") => Need::Only("florence2"),
        ("TagImage", "model") => Need::Only("wd_tagger"),
        ("SamSegment" | "FaceDetailer", "sam") => Need::NoArch,
        _ => return None,
    })
}

/// The files a `family` input stands for, for a reference that names no architecture: the text
/// encoder and the autoencoder of each family (the families' `text` and `vae` slots in Python).
fn family_need(node: &Node, kind: &str) -> Option<Need> {
    let Some(Input::Const { value }) = node.inputs.get(&PortName::new("family")) else {
        return None;
    };
    Some(Need::Only(match (kind, value.as_str()?) {
        ("text_encoder", "anima") => "qwen3_06b",
        ("text_encoder", "krea2") => "qwen3vl_4b",
        ("text_encoder", "moss") => "qwen35_9b",
        ("text_encoder", "qwen_image") => "qwen25vl_7b",
        ("text_encoder", "qwen_image21") => "qwen3vl_8b",
        ("text_encoder", "zimage") => "qwen3_4b",
        ("vae", "anima" | "krea2" | "qwen_image") => "qwen_image",
        ("vae", "qwen_image21") => "qwen_image21",
        ("vae", "moss") => "flux2",
        ("vae", "zimage") => "flux1",
        ("vae", "sd15") => "sd15",
        ("vae", "sdxl") => "sdxl",
        _ => return None,
    }))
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

/// 0 when an autoencoder's name is its family's, 1 when it only shares the layout (the Wan 2.1
/// autoencoder in a Qwen-Image slot decodes, with other weights).
fn other_family(e: &ModelEntry) -> u8 {
    let d = &e.detected;
    let own = match (d.kind.as_str(), d.arch.as_ref().map(|a| a.as_str())) {
        ("vae", Some("qwen_image")) => "qwen",
        ("vae", Some("sdxl")) => "xl",
        _ => return 0,
    };
    u8::from(!e.name.to_lowercase().contains(own))
}

/// Replaces every open slot of `graph` (and its subgraphs) with an installed model that fits it. A slot
/// nothing fits stays as written, so the run reports what it needs. Returns how many slots were filled.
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

/// The order among files that fit, first one first: the prediction type the node (its `prediction`
/// input) or the graph (a "v-pred" tag) asks for; a LoRA no other slot took yet; a standard release
/// before a variant; the family's own autoencoder; safetensors before GGUF; then the name.
fn rank(m: &ModelEntry, wants_v: bool, used: &[PathBuf]) -> (bool, bool, u8, u8, bool, String) {
    let is_v = m
        .detected
        .prediction
        .as_deref()
        .is_some_and(|p| p.starts_with('v'));
    (
        is_v != wants_v,
        m.detected.kind.as_str() == "lora" && used.contains(&m.path),
        variant(m),
        other_family(m),
        m.format == FileFormat::Gguf,
        m.name.clone(),
    )
}

fn fill_node(
    node: &mut Node,
    models: &[ModelEntry],
    v_pred: bool,
    used: &mut Vec<PathBuf>,
) -> usize {
    let wants_v = v_pred || node.inputs.get(&PortName::new("prediction")).is_some_and(|i| matches!(i, Input::Const { value } if value.as_str().is_some_and(|p| p.starts_with('v'))));
    let mut picks = Vec::new();
    for (port, input) in &node.inputs {
        let Input::Const { value } = input else {
            continue;
        };
        let Ok(want) = serde_json::from_value::<ModelRef>(value.clone()) else {
            continue;
        };
        if want.sha256.is_some() || !is_pattern(&want.name) {
            continue;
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
        let best = models
            .iter()
            .filter(|m| {
                m.detected.unsupported.is_none()
                    && m.is_folder() == want.folder
                    && m.detected.kind == want.kind
                    && want.arch.as_ref().is_none_or(|a| arch_fits(a.as_str(), m))
                    && only.is_none_or(|n| n.met(m))
                    && family.is_none_or(|n| n.met(m))
                    && glob(&want.name, &m.name)
            })
            .min_by_key(|m| rank(m, wants_v, used));
        let Some(model) = best else { continue };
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
    let filled = picks.len();
    for (port, v) in picks {
        node.inputs.insert(port, Input::Const { value: v });
    }
    filled
}

#[cfg(test)]
#[path = "open_slots_tests.rs"]
mod tests;
