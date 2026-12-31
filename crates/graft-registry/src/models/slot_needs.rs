//! What a node's model input takes beyond the reference's own `arch`: some nodes load one release only though other files
//! share their kind, and a `family` input stands for that family's text encoder and autoencoder.

use graft_graph::{Input, Node};
use graft_types::PortName;

use super::{
    ModelEntry,
    open_slots::arch_fits,
    wan::{Expert, expert_of, is_a14b, variant_id},
};

#[derive(Clone, Copy)]
pub(super) enum Need {
    /// Files of this architecture or sub-type only, whatever the reference says.
    Only(&'static str),
    /// Files of one of these architectures or sub-types only.
    AnyOf(&'static [&'static str]),
    /// Files of one of these variants (`wan21.i2v14b`) or sub-architectures only.
    Variants(&'static [&'static str]),
    /// Files without an architecture only (the first Segment Anything, not SAM 3).
    NoArch,
    /// ONNX graphs only, not the tensor file that lies beside one under a like name.
    Graph,
}

impl Need {
    pub(super) fn met(self, e: &ModelEntry) -> bool {
        match self {
            Need::Only(a) => arch_fits(a, e),
            Need::AnyOf(archs) => archs.iter().any(|a| arch_fits(a, e)),
            Need::Variants(ids) => {
                let arch = e.detected.arch.as_ref().map(|a| a.as_str().to_owned());
                let id = variant_id(e).or(arch);
                id.is_some_and(|id| ids.contains(&id.as_str()))
            }
            Need::NoArch => e.detected.arch.is_none(),
            Need::Graph => e.name.to_ascii_lowercase().ends_with(".onnx"),
        }
    }
}

/// The plain Wan networks (`LoadWanModel`); every other Wan file has a loader of its own.
const WAN: &[&str] = &[
    "wan21.t2v1_3b",
    "wan21.t2v14b",
    "wan21.i2v14b",
    "wan21.flf2v14b",
    "wan21.magref14b",
    "wan21.fun14b",
    "wan21.a14b_t2v",
    "wan21.a14b_i2v",
    "wan22.ti2v5b",
];
const VACE: &[&str] = &["wan21.vace1_3b", "wan21.vace14b", "wan21.vace_a14b"];
const FUN: &[&str] = &[
    "wan21.fun_control_a14b",
    "wan21.fun_camera_a14b",
    "wan22.fun_control5b",
    "wan22.fun_camera5b",
];

fn constant<'a>(node: &'a Node, port: &str) -> Option<&'a str> {
    match node.inputs.get(&PortName::new(port)) {
        Some(Input::Const { value }) => value.as_str(),
        _ => None,
    }
}

fn id_of(node: &Node) -> String {
    let ty = node.ty.to_string();
    ty.rsplit('/').next().unwrap_or(&ty).to_owned()
}

/// Inputs that load one release only, though other files share their kind.
pub(super) fn node_need(node: &Node, port: &PortName) -> Option<Need> {
    Some(match (id_of(node).as_str(), port.as_str()) {
        ("ApplyInstantID", "instantid") => Need::Only("instantid"),
        ("ApplyPuLID", "pulid") => Need::Only("pulid"),
        ("ApplyPuLID", "eva_clip") => Need::Only("eva02_clip"),
        ("DepthMap", "model") => Need::Only("depth_anything_v2"),
        ("DepthMapDA3", "model") => Need::Only("depth_anything_3"),
        ("Preprocessor", "model") if matches!(constant(node, "mode"), Some("depth" | "normal")) => {
            Need::Only("depth_anything_v2")
        }
        ("WanAnimatePreprocess", "detector" | "pose_model") => Need::Graph,
        ("Caption", "model") => Need::Only("florence2"),
        ("TagImage", "model") => Need::Only("wd_tagger"),
        ("SamSegment" | "FaceDetailer", "sam") => Need::NoArch,
        ("LoadWanModel", "file") => Need::Variants(WAN),
        ("LoadWanVaceModel", "file") => Need::Variants(VACE),
        ("LoadWanFunModel", "file") => Need::Variants(FUN),
        ("LoadWanHuMoModel", "file") => Need::Variants(&["wan21.humo17b", "wan21.humo1_7b"]),
        ("LoadScail2Model", "file") => Need::Variants(&["wan21.scail2"]),
        ("LoadWanAnimateModel", "file") => Need::Variants(&["wan21.animate"]),
        ("LoadWanAnimate2Model", "file") => Need::Variants(&["wan21.animate2"]),
        ("LoadWanS2VModel", "file") => Need::Variants(&["wan21.s2v"]),
        ("LoadWanInfiniteTalkModel", "file") => {
            Need::Variants(&["wan21.i2v14b", "wan21.infinitetalk"])
        }
        ("LoadWanInfiniteTalkModel", "patch") => Need::Only("wan21.infinitetalk"),
        (
            "WanImageToVideo"
            | "WanMagrefToVideo"
            | "WanAnimateToVideo"
            | "WanAnimate2ToVideo"
            | "WanInfiniteTalkToVideo"
            | "ScailAnimate",
            "clip_vision",
        ) => Need::Only("vit_h"),
        // Two speech encoders of one layout: S2V was trained on the large one, InfiniteTalk on the base one.
        ("WanSoundToVideo", "audio_encoder") => Need::Only("wav2vec2_large"),
        ("WanInfiniteTalkToVideo", "audio_encoder") => Need::Only("wav2vec2_base"),
        ("WanHuMoToVideo", "audio_encoder") => Need::Only("whisper_large"),
        ("HunyuanVideo15ImageToVideo", "clip_vision") => Need::Only("siglip"),
        // Text encoder loaders of one family: another family's encoder never fills their slot.
        ("LoadHunyuanVideo15TextEncoder", "file") => Need::Only("qwen25vl_7b"),
        ("LoadHunyuanVideo15GlyphEncoder", "file") => Need::Only("byt5_small"),
        ("LoadFluxTextEncoders", "clip_l") => Need::Only("clip_l"),
        ("LoadFluxTextEncoders", "t5") => Need::Only("t5xxl"),
        ("LoadFlux2TextEncoder", "file") => Need::Only("mistral3_24b"),
        ("LoadFlux2KleinTextEncoder", "file") => Need::AnyOf(&["qwen3_4b", "qwen3_8b"]),
        ("LoadFlux3TextEncoder", "file") => Need::Only("qwen3vl_4b"),
        ("LoadFlux3Upsampler", "file") => Need::Only("qwen35_9b"),
        ("LoadFlux3Upsampler", "mmproj") => Need::Only("qwen35_9b_mmproj"),
        ("LoadLTXTextEncoder", "file") => Need::Only("gemma4u_12b"),
        ("LoadWanTextEncoder", "file") => Need::Only("umt5_xxl"),
        ("LoadMiniMaxMusic3", "text_encoder") => Need::Only("minimax_music3"),
        ("LoadStableAudio3TextEncoder", "file") => Need::Only("t5gemma_b"),
        ("LoadMossSfxTextEncoder", "file") => Need::Only("qwen3_1.7b"),
        ("LoadAceStepTextEncoder", "encoder") => Need::Only("ace_step"),
        _ => return None,
    })
}

/// The one architecture a text encoder slot of this node takes: its `family` input's, whatever the reference was
/// written with (the family may have changed since), else its loader's.
pub(super) fn encoder_arch(node: &Node, port: &PortName, kind: &str) -> Option<&'static str> {
    if kind != "text_encoder" || port.as_str() == "mmproj" {
        return None;
    }
    match family_need(node, kind).or_else(|| node_need(node, port))? {
        Need::Only(arch) => Some(arch),
        _ => None,
    }
}

/// Whether a loader's `expert` input allows the file: the chosen expert of a Wan 2.2 A14B pair, never its sibling,
/// and no expert where none is asked for (`names_a14b`: the reference itself asks for an A14B file).
pub(super) fn expert_fits(node: &Node, e: &ModelEntry, names_a14b: bool) -> bool {
    if e.detected.kind.as_str() != "diffusion_model" {
        return true;
    }
    let Some(chosen) = constant(node, "expert") else {
        return true;
    };
    match expert_of(chosen) {
        Some(want) => is_a14b(e) && expert_of(&e.name).is_none_or(|is| is == want),
        None => names_a14b || !is_a14b(e),
    }
}

/// The expert a loader's `expert` input asks for.
pub(super) fn expert_wanted(node: &Node) -> Option<Expert> {
    constant(node, "expert").and_then(expert_of)
}

/// The files a `family` input stands for, for a reference that names no architecture: the text
/// encoder and the autoencoder of each family (the families' `text` and `vae` slots in Python).
pub(super) fn family_need(node: &Node, kind: &str) -> Option<Need> {
    Some(Need::Only(match (kind, constant(node, "family")?) {
        ("text_encoder", "anima") => "qwen3_06b",
        ("text_encoder", "krea2" | "sana_video25") => "qwen3vl_4b",
        ("text_encoder", "moss") => "qwen35_9b",
        ("text_encoder", "qwen_image" | "hunyuan_video15") => "qwen25vl_7b",
        ("text_encoder", "qwen_image21") => "qwen3vl_8b",
        ("text_encoder", "zimage") => "qwen3_4b",
        ("text_encoder", "h3" | "h3_image") => "qwen3vl_32b_h3",
        ("text_encoder", "wan21" | "wan22") => "umt5_xxl",
        ("vae", "anima" | "krea2" | "qwen_image") => "qwen_image",
        ("vae", "qwen_image21") => "qwen_image21",
        ("vae", "moss") => "flux2",
        ("vae", "zimage") => "flux1",
        ("vae", "sd15") => "sd15",
        ("vae", "sdxl") => "sdxl",
        ("vae", "wan21") => "wan21",
        ("vae", "wan22") => "wan22",
        ("vae", "h3_image") => "h3_image",
        ("vae", "hunyuan_video15") => "hunyuan_video15",
        _ => return None,
    }))
}
