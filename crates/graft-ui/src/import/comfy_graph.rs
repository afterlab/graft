//! ComfyUI workflow conversion: a ComfyUI workflow (UI format with nodes, links, groups and notes, or
//! API format) rebuilt as a Graft graph. Written from the JSON file format alone.
//!
//! Each ComfyUI node becomes the Graft node that declares its class type (the `comfy` alias of a node
//! spec, a search keyword, or the table below for core types whose shape differs), picking the one that
//! fits the model family of the wires around it. Widget values become constants of the matching ports,
//! reroutes and primitive nodes fold into links and constants, ComfyUI notes and groups become sticky
//! notes and frames, and a node with no Graft counterpart becomes a sticky note holding its values.
//! The report lists everything that was not carried over.

use serde_json::{Map, Value, json};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

/// A node type Graft has: its full type ref (`graft.core@1.0/Sampler`) and its spec as JSON.
pub struct NodeType {
    pub ty: String,
    pub spec: Value,
}

/// An installed model file found for a ComfyUI file name.
pub struct ModelHit {
    pub reference: Value,
    pub arch: Option<String>,
}

/// What the conversion may look up.
pub struct Env<'a> {
    pub types: &'a [NodeType],
    /// The installed model of a kind (`checkpoint`, `lora`, ...) for a ComfyUI file name.
    pub model: &'a dyn Fn(&str, &str) -> Option<ModelHit>,
}

/// The Graft graph document (JSON) and what the conversion could not carry over.
pub struct Converted {
    pub graph: Value,
    /// ComfyUI nodes that became Graft nodes, of all nodes that do work (notes, reroutes and
    /// primitive nodes are not counted).
    pub converted: usize,
    pub total: usize,
    pub report: Vec<String>,
}

/// ComfyUI and Graft coordinates: Graft cards are taller, so the layout is spread a little.
const SCALE: f64 = 1.25;

/// Core ComfyUI types whose ports or widgets differ from what the Graft node declares, or that a Graft
/// node covers without an alias: (class type, Graft node id or "*" for any candidate, input renames,
/// widget order (`~name` skips a ComfyUI-only value), output ports, constants as JSON).
struct Row {
    class: &'static str,
    node: &'static str,
    inputs: &'static [(&'static str, &'static str)],
    widgets: &'static [&'static str],
    outputs: &'static [&'static str],
    consts: &'static [(&'static str, &'static str)],
}

const fn row(
    class: &'static str,
    node: &'static str,
    inputs: &'static [(&'static str, &'static str)],
    widgets: &'static [&'static str],
    outputs: &'static [&'static str],
    consts: &'static [(&'static str, &'static str)],
) -> Row {
    Row {
        class,
        node,
        inputs,
        widgets,
        outputs,
        consts,
    }
}

const ROWS: &[Row] = &[
    row(
        "CLIPTextEncode",
        "*",
        &[],
        &["text"],
        &["conditioning"],
        &[],
    ),
    // FLUX.1 takes the one prompt for both of its encoders (mirrored into clip_text below).
    row(
        "CLIPTextEncode",
        "TextEncodeFlux",
        &[("text", "t5_text")],
        &["t5_text"],
        &["conditioning"],
        &[],
    ),
    row(
        "CLIPTextEncodeSDXL",
        "TextEncodeSDXL",
        &[("text_g", "text")],
        &[
            "width",
            "height",
            "crop_w",
            "crop_h",
            "target_width",
            "target_height",
            "text",
            "~text_l",
        ],
        &["conditioning"],
        &[],
    ),
    row(
        "UNETLoader",
        "*",
        &[("unet_name", "file")],
        &["file", "weight_dtype"],
        &["model"],
        &[],
    ),
    row(
        "CLIPLoader",
        "*",
        &[("clip_name", "file")],
        &["file", "~type", "~device"],
        &["clip"],
        &[],
    ),
    row(
        "DualCLIPLoader",
        "LoadFluxTextEncoders",
        &[("clip_name1", "clip_l"), ("clip_name2", "t5")],
        &["clip_l", "t5", "~type", "~device"],
        &["clip"],
        &[],
    ),
    row(
        "CheckpointLoader",
        "LoadCheckpoint",
        &[("ckpt_name", "ckpt")],
        &["~config_name", "ckpt"],
        &["model", "clip", "vae"],
        &[],
    ),
    row(
        "LoraLoaderModelOnly",
        "LoadLoRA",
        &[("lora_name", "lora")],
        &["lora", "strength_model"],
        &["model"],
        &[],
    ),
    row(
        "EmptyLatentImage",
        "EmptyFlux2Latent",
        &[("batch_size", "batch")],
        &["width", "height", "batch"],
        &["latent"],
        &[],
    ),
    row(
        "EmptySD3LatentImage",
        "*",
        &[("batch_size", "batch")],
        &["width", "height", "batch"],
        &["latent"],
        &[],
    ),
    row(
        "LatentUpscale",
        "LatentUpscale",
        &[("samples", "latent"), ("upscale_method", "method")],
        &["method", "width", "height", "~crop"],
        &["latent"],
        &[("mode", "\"to_size\"")],
    ),
    row(
        "LatentUpscaleBy",
        "LatentUpscale",
        &[
            ("samples", "latent"),
            ("upscale_method", "method"),
            ("scale_by", "factor"),
        ],
        &["method", "factor"],
        &["latent"],
        &[("mode", "\"by_factor\"")],
    ),
    row(
        "ImageScale",
        "ImageScale",
        &[],
        &[],
        &[],
        &[("mode", "\"to_size\"")],
    ),
    row(
        "ImageScaleBy",
        "ImageScale",
        &[("upscale_method", "method"), ("scale_by", "factor")],
        &["method", "factor"],
        &["image"],
        &[("mode", "\"by_factor\"")],
    ),
    row(
        "VAEDecodeTiled",
        "VAEDecode",
        &[("samples", "latent")],
        &[
            "tile_size",
            "overlap",
            "~temporal_size",
            "~temporal_overlap",
        ],
        &["image"],
        &[("tiled", "true")],
    ),
    row(
        "VAEEncodeTiled",
        "VAEEncode",
        &[("pixels", "image")],
        &[
            "tile_size",
            "~overlap",
            "~temporal_size",
            "~temporal_overlap",
        ],
        &["latent"],
        &[("tiled", "true")],
    ),
    row(
        "ModelSamplingSD3",
        "SetFlowShift",
        &[],
        &["shift"],
        &["model"],
        &[("shift_mode", "\"fixed\"")],
    ),
    row(
        "ModelSamplingAuraFlow",
        "SetFlowShift",
        &[],
        &["shift"],
        &["model"],
        &[("shift_mode", "\"fixed\"")],
    ),
    row(
        "ModelSamplingFlux",
        "SetFlowShift",
        &[],
        &["max_shift", "base_shift", "~width", "~height"],
        &["model"],
        &[("shift_mode", "\"dynamic\"")],
    ),
    row(
        "FreeU_V2",
        "FreeU",
        &[],
        &["b1", "b2", "s1", "s2"],
        &["model"],
        &[],
    ),
    row(
        "ControlNetApply",
        "ApplyControlNet",
        &[("conditioning", "positive")],
        &["strength"],
        &["positive"],
        &[],
    ),
    row(
        "ConditioningCombine",
        "ConditioningCombine",
        &[],
        &[],
        &["conditioning"],
        &[],
    ),
    row("LatentBatch", "LatentBatch", &[], &[], &["latent"], &[]),
    row("ImageInvert", "*", &[], &[], &["image"], &[]),
];

/// ComfyUI-only nodes folded into the nodes they feed: their value becomes a constant there.
const CONST_SOURCES: &[(&str, &str)] = &[
    ("PrimitiveNode", "value"),
    ("PrimitiveInt", "value"),
    ("PrimitiveFloat", "value"),
    ("PrimitiveString", "value"),
    ("PrimitiveStringMultiline", "value"),
    ("PrimitiveBoolean", "value"),
    // Graft's control nodes take the ControlNet file directly.
    ("ControlNetLoader", "control_net_name"),
];

const NOTE_TYPES: &[&str] = &["Note", "MarkdownNote"];
const REROUTE_TYPES: &[&str] = &["Reroute"];
const SEED_CONTROLS: &[&str] = &["fixed", "randomize", "increment", "decrement"];

#[derive(Default)]
struct CNode {
    id: String,
    class: String,
    title: Option<String>,
    pos: Option<[f64; 2]>,
    size: Option<[f64; 2]>,
    mode: i64,
    /// Linked inputs in order: (ComfyUI input name, link type when the file says, source id, slot).
    links: Vec<(String, Option<String>, String, usize)>,
    /// Widget values by name (API format; UI widgets stored as an object).
    named: Vec<(String, Value)>,
    /// Widget values in order (UI format).
    widgets: Vec<Value>,
    /// Widget names in order, when the file lists them (UI format of newer front ends).
    widget_names: Vec<String>,
    /// Output types by slot (UI format).
    out_types: Vec<String>,
}

impl CNode {
    fn label(&self) -> String {
        match &self.title {
            Some(t) if t != &self.class => format!("{} \"{t}\" (#{})", self.class, self.id),
            _ => format!("{} #{}", self.class, self.id),
        }
    }

    /// The first widget value: by name, else by position.
    fn first_value(&self, name: &str) -> Option<&Value> {
        self.named
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v)
            .or_else(|| self.widgets.first())
    }
}

struct Group {
    title: String,
    rect: [f64; 4],
    color: String,
}

fn id_str(v: &Value) -> Option<String> {
    match v {
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

fn nums<const N: usize>(v: Option<&Value>) -> Option<[f64; N]> {
    let v = v?;
    let mut out = [0.0; N];
    for (i, o) in out.iter_mut().enumerate() {
        *o = v
            .get(i)
            .or_else(|| v.get(i.to_string().as_str()))
            .and_then(Value::as_f64)?;
    }
    Some(out)
}

fn parse_ui(v: &Value) -> (Vec<CNode>, Vec<Group>) {
    let mut links: HashMap<String, (String, usize, Option<String>)> = HashMap::new();
    for l in v["links"].as_array().into_iter().flatten() {
        let (id, from, slot, ty) = match l.as_array() {
            Some(a) => (a.first(), a.get(1), a.get(2), a.get(5)),
            None => (
                l.get("id"),
                l.get("origin_id"),
                l.get("origin_slot"),
                l.get("type"),
            ),
        };
        if let (Some(id), Some(from), Some(slot)) = (
            id.and_then(id_str),
            from.and_then(id_str),
            slot.and_then(Value::as_u64),
        ) {
            let ty = ty.and_then(Value::as_str).map(str::to_owned);
            links.insert(id, (from, slot as usize, ty));
        }
    }
    let mut nodes = Vec::new();
    for n in v["nodes"].as_array().into_iter().flatten() {
        let (Some(id), Some(class)) = (n.get("id").and_then(id_str), n["type"].as_str()) else {
            continue;
        };
        let mut c = CNode {
            id,
            class: class.to_owned(),
            title: n["title"].as_str().map(str::to_owned),
            pos: nums(n.get("pos")),
            size: nums(n.get("size")),
            mode: n["mode"].as_i64().unwrap_or(0),
            ..CNode::default()
        };
        for inp in n["inputs"].as_array().into_iter().flatten() {
            let name = inp["name"].as_str().unwrap_or_default().to_owned();
            if let Some(w) = inp["widget"]["name"].as_str() {
                c.widget_names.push(w.to_owned());
            }
            if let Some((from, slot, ty)) =
                inp.get("link").and_then(id_str).and_then(|l| links.get(&l))
            {
                let ty = ty
                    .clone()
                    .or_else(|| inp["type"].as_str().map(str::to_owned));
                c.links.push((name, ty, from.clone(), *slot));
            }
        }
        match &n["widgets_values"] {
            Value::Array(a) => c.widgets = a.clone(),
            Value::Object(o) => c.named = o.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            _ => {}
        }
        c.out_types = n["outputs"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|o| o["type"].as_str().unwrap_or_default().to_owned())
            .collect();
        nodes.push(c);
    }
    let groups = v["groups"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|g| {
            Some(Group {
                title: g["title"].as_str().unwrap_or("Group").to_owned(),
                rect: nums(g.get("bounding"))?,
                color: g["color"].as_str().unwrap_or_default().to_owned(),
            })
        })
        .collect();
    (nodes, groups)
}

fn parse_api(v: &Map<String, Value>) -> Vec<CNode> {
    let mut nodes = Vec::new();
    for (id, n) in v {
        let Some(class) = n["class_type"].as_str() else {
            continue;
        };
        let mut c = CNode {
            id: id.clone(),
            class: class.to_owned(),
            title: n["_meta"]["title"].as_str().map(str::to_owned),
            ..CNode::default()
        };
        for (k, val) in n["inputs"].as_object().into_iter().flatten() {
            let link = val
                .as_array()
                .filter(|a| a.len() == 2)
                .and_then(|a| Some((id_str(&a[0])?, a[1].as_u64()? as usize)));
            match link {
                Some((from, slot)) => c.links.push((k.clone(), None, from, slot)),
                None => c.named.push((k.clone(), val.clone())),
            }
        }
        nodes.push(c);
    }
    nodes
}

fn sort_key(id: &str) -> (u64, String) {
    let head = id.split([':', '.']).next().unwrap_or(id);
    (head.parse().unwrap_or(u64::MAX), id.to_owned())
}

/// The model families a type string names: `Clip<sdxl>` -> sdxl; type variables are skipped.
fn families(ty: &str, vars: &HashSet<String>, out: &mut BTreeSet<String>) -> bool {
    let mut generic = false;
    for ctor in ["Model<", "Clip<", "Vae<", "Latent<", "Conditioning<"] {
        let mut rest = ty;
        while let Some(i) = rest.find(ctor) {
            let after = &rest[i + ctor.len()..];
            let end = after.find(['>', ',']).unwrap_or(after.len());
            let arg = after[..end].trim();
            if vars.contains(arg) {
                generic = true;
            } else if !arg.is_empty() {
                out.insert(arg.to_owned());
            }
            rest = &after[end..];
        }
    }
    generic
}

/// Whether model family 'fam' (a node's) and 'arch' (a file's) are the same family.
fn family_ok(arch: &str, fam: &str) -> bool {
    arch == fam
        || arch.strip_prefix(fam).is_some_and(|r| r.starts_with('.'))
        || fam.strip_prefix(arch).is_some_and(|r| r.starts_with('.'))
}

fn norm(s: &str) -> String {
    s.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The family a model file name suggests (used when the file is not installed). Other networks of a family come before
/// the plain one: `wan2.2_fun_control_high_noise_14B` is a Wan 2.2 file too.
pub fn guess_arch(name: &str) -> Option<&'static str> {
    let n = name.to_ascii_lowercase();
    let m = norm(&n);
    let has = |s: &str| n.contains(s) || m.contains(s);
    let any = |list: &[&str]| list.iter().any(|s| has(s));
    if let Some(wan) = guess_wan(&n, &m) {
        return Some(wan);
    }
    if any(&["flux2", "klein"]) && !has("flux3") {
        return Some(match () {
            () if has("klein") && has("4b") => "flux2.klein4b",
            () if has("klein") && has("9b") => "flux2.klein9b",
            () => "flux2",
        });
    }
    // The names that are the family's own, the longer before the one it holds.
    for (word, arch) in [
        ("flux3", "flux3"),
        ("krea2", "krea2"),
        ("qwenimagelayered", "qwen_image.layered"),
        ("qwenimage21", "qwen_image21"),
        ("qwenimage", "qwen_image"),
        ("zimage", "zimage"),
        ("mossimage", "moss"),
        ("ltx2", "ltx2"),
        ("ltxv2", "ltx2"),
        ("hunyuanvideo15", "hunyuan_video15"),
        ("hunyuan3d", "hunyuan3d"),
        ("trellis2", "trellis2"),
        ("pixal3d", "pixal3d"),
        ("direct3dv3", "direct3d_v3"),
        ("minimaxmusic", "minimax_music3"),
        ("h3image", "h3_image"),
        ("minimaxh3", "h3"),
        ("acestep", "ace_step"),
        ("aceflash", "ace_flash"),
        ("stableaudio", "stable_audio"),
        ("seedvr2", "seedvr2"),
    ] {
        if m.contains(word) {
            return Some(arch);
        }
    }
    if m.contains("flux") {
        return Some(match () {
            () if has("kontext") => "flux1.kontext",
            () if has("krea") => "flux1.krea",
            () if has("schnell") => "flux1.schnell",
            () if has("fill") => "flux1.fill",
            () if has("depth") => "flux1.depth",
            () if has("canny") => "flux1.canny",
            () => "flux1.dev",
        });
    }
    if has("anima") && !any(&["animate", "animagine"]) {
        return Some("anima");
    }
    if any(&["sd15", "sd1.5", "sd_1.5", "v1-5", "v1_5"]) {
        return Some("sd15");
    }
    let xl = [
        "sdxl",
        "sd_xl",
        "_xl",
        "-xl",
        "xl_",
        "animagine",
        "pony",
        "illustrious",
        "noob",
    ];
    any(&xl).then_some("sdxl")
}

/// The Wan network a file name suggests: `n` the name in small letters, `m` its letters and digits alone.
fn guess_wan(n: &str, m: &str) -> Option<&'static str> {
    let has = |s: &str| n.contains(s) || m.contains(s);
    let wan = m.contains("wan2")
        || n.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "wan");
    // A14B files come as two experts.
    let a14b = has("wan22") || has("a14b") || has("highnoise") || has("lownoise");
    Some(match () {
        () if has("relayvsr") => "wan22.relayvsr",
        () if has("infinitetalk") => "wan21.infinitetalk",
        () if has("humo") && has("1.7b") => "wan21.humo1_7b",
        () if has("humo") => "wan21.humo17b",
        () if has("scail") => "wan21.scail2",
        () if !wan => return None,
        () if has("animate2") => "wan21.animate2",
        () if has("animate") => "wan21.animate",
        () if has("s2v") => "wan21.s2v",
        () if has("vace") && a14b => "wan21.vace_a14b",
        () if has("vace") && has("1.3b") => "wan21.vace1_3b",
        () if has("vace") => "wan21.vace14b",
        () if has("fun") && has("control") && has("5b") => "wan22.fun_control5b",
        () if has("fun") && has("camera") && has("5b") => "wan22.fun_camera5b",
        () if has("fun") && has("control") && a14b => "wan21.fun_control_a14b",
        () if has("fun") && has("camera") && a14b => "wan21.fun_camera_a14b",
        () if has("ti2v") || has("5b") => "wan22.ti2v5b",
        () if has("i2v") && a14b => "wan21.a14b_i2v",
        () if has("t2v") && a14b => "wan21.a14b_t2v",
        () if has("flf2v") => "wan21.flf2v14b",
        () if has("i2v") => "wan21.i2v14b",
        () if has("1.3b") => "wan21.t2v1_3b",
        () if has("t2v") => "wan21.t2v14b",
        () => "wan21",
    })
}

/// The family a ComfyUI text-encoder loader's `type` widget names.
fn clip_type_arch(t: &str) -> Option<&'static str> {
    Some(match t {
        "sdxl" => "sdxl",
        "flux" => "flux1",
        "flux2" => "flux2",
        "flux3" => "flux3",
        "qwen_image" => "qwen_image",
        "krea2" => "krea2",
        "wan" => "wan21",
        "lumina2" => "zimage", // what ComfyUI's own Z-Image workflows choose
        "ltxv" => "ltx2",
        "hunyuan_video_15" => "hunyuan_video15",
        "ace" => "ace_step",
        "stable_audio" => "stable_audio",
        _ => return None,
    })
}

const MODEL_EXTS: &[&str] = &[
    ".safetensors",
    ".gguf",
    ".ckpt",
    ".pt",
    ".pth",
    ".sft",
    ".bin",
];

fn is_model_name(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    MODEL_EXTS.iter().any(|e| l.ends_with(e))
}

/// A ComfyUI model name as a portable Graft name: '/' separators, no leading '/', no '..'.
fn portable(name: &str) -> String {
    name.replace('\\', "/")
        .split('/')
        .filter(|p| !p.is_empty() && *p != "." && *p != "..")
        .collect::<Vec<_>>()
        .join("/")
}

fn ctor(ty: &str) -> &str {
    if ty.starts_with("Opaque<") {
        return ty;
    }
    ty.split('<').next().unwrap_or(ty)
}

/// The Graft type constructor of a ComfyUI link type.
fn comfy_ctor(t: &str) -> Option<&'static str> {
    Some(match t {
        "MODEL" => "Model",
        "CLIP" => "Clip",
        "VAE" => "Vae",
        "LATENT" => "Latent",
        "CONDITIONING" => "Conditioning",
        "IMAGE" => "Image",
        "MASK" => "Mask",
        "INT" => "Int",
        "FLOAT" => "Float",
        "STRING" => "String",
        "BOOLEAN" => "Bool",
        "UPSCALE_MODEL" => "Opaque<graft.core.upscale_model>",
        "CONTROL_NET" => "ModelFile",
        _ => return None,
    })
}

#[derive(Clone, Default)]
struct Mapping {
    inputs: BTreeMap<String, String>,
    outputs: Vec<String>,
    widgets: Vec<String>,
    /// The widget order is known (an alias or the table); else values are placed by name only.
    known_widgets: bool,
    consts: Vec<(String, Value)>,
}

struct Chosen<'a> {
    t: &'a NodeType,
    map: Mapping,
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s.as_str().map(str::to_owned))
        .collect()
}

fn spec_input<'a>(spec: &'a Value, name: &str) -> Option<&'a Value> {
    spec["inputs"]
        .as_array()?
        .iter()
        .find(|i| i["name"].as_str() == Some(name))
}

fn choices(port: &Value) -> Vec<String> {
    strs(&port["constraints"]["choices"])
}

/// The choice of 'offered' that names family 'arch' most closely.
fn arch_choice(offered: &[String], arch: &str) -> Option<String> {
    offered
        .iter()
        .filter(|c| family_ok(arch, c))
        .max_by_key(|c| (*c == arch, c.len()))
        .cloned()
}

/// The input whose choice is the node's model family: of EmptyLatent, and of a text encoder loader (where it can be `auto`).
fn family_input(spec: &Value) -> Option<&str> {
    let params = spec["type_params"].as_array()?;
    params.iter().find_map(|p| {
        let bind = &p["bind"];
        let or_file = &bind["from_input_or_model_file"];
        let follows = || {
            let picker = &spec_input(spec, or_file["file"].as_str()?)?["widget"]["model"];
            (picker["arch_from"]["input"] == or_file["input"]).then_some(())
        };
        bind["from_input"]
            .as_str()
            .or_else(|| follows().and(or_file["input"].as_str()))
    })
}

/// Of a node that loads a network: how exactly it names the family of the file, and how many files it wants. `None` when
/// it loads other families; a node that is no such loader takes any.
fn loads(spec: &Value, arch: &str) -> Option<i32> {
    let inputs = || spec["inputs"].as_array().into_iter().flatten();
    let outputs = spec["outputs"].as_array().into_iter().flatten();
    let gives_model = |o: &Value| ctor(o["ty"].as_str().unwrap_or_default()) == "Model";
    let file = |p: &&Value| {
        p["ty"]
            .as_str()
            .is_some_and(|t| t.starts_with("ModelFile<"))
    };
    let network = |p: &Value| {
        let picker = &p["widget"]["model"];
        let kind = picker["kind"].as_str()?;
        let mut archs = strs(&picker["archs"]);
        archs.extend(picker["arch"].as_str().map(str::to_owned));
        (["diffusion_model", "mesh_model"].contains(&kind) && !archs.is_empty()).then_some(archs)
    };
    let Some(archs) = outputs
        .into_iter()
        .any(gives_model)
        .then(|| inputs().find_map(network))
        .flatten()
    else {
        return Some(0);
    };
    let own = |a: &str| a.ends_with(".layered"); // weights of its own, under its family's name
    let exact = archs
        .iter()
        .filter(|w| family_ok(arch, w) && own(arch) == own(w))
        .map(|w| match () {
            () if w == arch => 6,
            () if arch.starts_with(w.as_str()) => 4,
            () => 2, // the file is of the family, which network is not known
        })
        .max()?;
    Some(20 + exact - inputs().filter(file).count() as i32)
}

/// How well node type 't' fits a ComfyUI node of a model family ('None' when it cannot take it).
fn fit(t: &NodeType, declared: bool, arch: Option<&str>) -> Option<i32> {
    let spec = &t.spec;
    let vars: HashSet<String> = spec["type_params"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| p["name"].as_str().map(str::to_owned))
        .collect();
    let mut fams = BTreeSet::new();
    for side in ["inputs", "outputs"] {
        for p in spec[side].as_array().into_iter().flatten() {
            families(p["ty"].as_str().unwrap_or_default(), &vars, &mut fams);
        }
    }
    let mut bound_choices = Vec::new();
    for p in spec["type_params"].as_array().into_iter().flatten() {
        if let Some(b) = p["kind"]["arch"]["bound"].as_str() {
            fams.insert(b.to_owned());
        }
    }
    if let Some(port) = family_input(spec).and_then(|i| spec_input(spec, i)) {
        bound_choices = choices(port);
        bound_choices.retain(|c| c != "auto");
    }
    let id = norm(spec["id"].as_str().unwrap_or_default());
    let mut score = 10;
    if let Some(a) = arch {
        let loader = loads(spec, a)?;
        if loader == 0 && fams.iter().any(|f| !family_ok(a, f)) {
            return None;
        }
        if !bound_choices.is_empty() && arch_choice(&bound_choices, a).is_none() {
            return None;
        }
        score += loader;
        if loader == 0 && !fams.is_empty() {
            score += 20;
        }
        let root = a.split('.').next().unwrap_or(a);
        if id.contains(&norm(a)) {
            score += 5;
        } else if root != a && id.contains(&norm(root)) {
            score += 3;
        }
    } else if !fams.is_empty() {
        score -= 5;
    }
    if declared {
        score += 2;
    }
    if t.ty.starts_with("graft.core@") {
        score += 1;
    }
    Some(score)
}

fn choose<'a>(env: &Env<'a>, class: &str, arch: Option<&str>) -> Option<Chosen<'a>> {
    let mut best: Option<((i32, Reverse<usize>), Chosen<'a>)> = None;
    for t in env.types {
        let spec = &t.spec;
        let id = spec["id"].as_str().unwrap_or_default();
        let declared = spec["comfy"]["class_type"].as_str() == Some(class);
        let keyword = strs(&spec["keywords"]).iter().any(|k| k == class);
        let rows: Vec<&Row> = ROWS
            .iter()
            .filter(|r| {
                r.class == class && (r.node == id || (r.node == "*" && (declared || keyword)))
            })
            .collect();
        if !declared && !keyword && rows.is_empty() {
            continue;
        }
        let tabled = rows.iter().any(|r| r.node == id);
        let Some(score) = fit(t, declared || tabled, arch) else {
            continue;
        };
        // Of two that fit alike the plain one: "Load Wan model" before "Load Wan VACE model".
        let score = (score, Reverse(id.len()));
        if best.as_ref().is_some_and(|(s, _)| *s >= score) {
            continue;
        }
        let mut map = Mapping::default();
        if declared {
            let c = &spec["comfy"];
            for (k, v) in c["inputs"].as_object().into_iter().flatten() {
                if let Some(v) = v.as_str() {
                    map.inputs.insert(k.clone(), v.to_owned());
                }
            }
            map.outputs = strs(&c["outputs"]);
            map.widgets = strs(&c["widgets"]);
            map.known_widgets = true;
        }
        for r in rows {
            for (k, v) in r.inputs {
                map.inputs.insert((*k).to_owned(), (*v).to_owned());
            }
            if !r.widgets.is_empty() || !map.known_widgets {
                map.widgets = r.widgets.iter().map(|s| (*s).to_owned()).collect();
                map.known_widgets = true;
            }
            if !r.outputs.is_empty() {
                map.outputs = r.outputs.iter().map(|s| (*s).to_owned()).collect();
            }
            for (k, v) in r.consts {
                if let Ok(v) = serde_json::from_str(v) {
                    map.consts.push(((*k).to_owned(), v));
                }
            }
        }
        best = Some((score, Chosen { t, map }));
    }
    best.map(|(_, c)| c)
}

enum Put {
    Raw(Value, Option<String>),
    Link(String),
}

fn short(v: &Value) -> String {
    let s = match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let one: String = s
        .split('\n')
        .next()
        .unwrap_or_default()
        .chars()
        .take(80)
        .collect();
    if one.len() < s.len() {
        format!("{one}…")
    } else {
        one
    }
}

/// How the family of a network file is known.
#[derive(Clone, Copy, PartialEq)]
enum Known {
    /// The file is installed.
    File,
    Name,
    No,
}

struct Conv<'a, 'e> {
    env: &'e Env<'a>,
    /// Why the node at hand loads a file that is not installed.
    loader: Option<String>,
    report: Vec<String>,
}

impl Conv<'_, '_> {
    fn note(&mut self, s: String) {
        if !self.report.contains(&s) {
            self.report.push(s);
        }
    }

    /// A ComfyUI value as the constant of Graft port 'port' ('None', reported, when it does not fit).
    fn constant(
        &mut self,
        who: &str,
        port: &Value,
        raw: &Value,
        control: Option<&str>,
        arch: Option<&str>,
    ) -> Option<Value> {
        let name = port["name"].as_str().unwrap_or_default();
        let ty = port["ty"].as_str().unwrap_or_default();
        let num = || {
            raw.as_f64()
                .or_else(|| raw.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
        };
        let out = match ty {
            "Seed" => {
                let value = num().filter(|n| *n >= 0.0)? as u64;
                let mode = match control {
                    Some("randomize") => "random",
                    Some("increment") => "increment",
                    _ => "fixed",
                };
                json!({ "mode": mode, "value": value })
            }
            "Int" => json!(num()?.round() as i64),
            "Float" => json!(num()?),
            "Bool" => json!(match raw {
                Value::Bool(b) => *b,
                Value::Number(n) => n.as_f64() != Some(0.0),
                Value::String(s) => matches!(
                    s.to_ascii_lowercase().as_str(),
                    "enable" | "enabled" | "true" | "on" | "yes"
                ),
                _ => return None,
            }),
            "String" => {
                let s = match raw {
                    Value::String(s) => s.clone(),
                    Value::Number(_) | Value::Bool(_) => raw.to_string(),
                    _ => return None,
                };
                let offered = choices(port);
                if offered.is_empty() || offered.contains(&s) {
                    json!(s)
                } else if let Some(c) = offered.iter().find(|c| {
                    c.eq_ignore_ascii_case(&s)
                        || s.strip_suffix("_gpu").is_some_and(|b| b == c.as_str())
                        || s.strip_suffix("-exact").is_some_and(|b| b == c.as_str())
                        || (s == "disabled" && c.as_str() == "none")
                        || (s == "default" && c.as_str() == "auto")
                }) {
                    json!(c)
                } else {
                    let default = port["default"].as_str().unwrap_or("its default");
                    self.note(format!(
                        "{who}: {name} \"{s}\" is not offered by Graft; {default} is used."
                    ));
                    return None;
                }
            }
            t if t.starts_with("ModelFile<") => {
                let kind = t["ModelFile<".len()..].trim_end_matches('>');
                let file = portable(raw.as_str()?);
                if file.is_empty() {
                    return None;
                }
                match (self.env.model)(kind, &file) {
                    Some(hit) => hit.reference,
                    None => {
                        let network = ["diffusion_model", "mesh_model"].contains(&kind);
                        let chosen = self.loader.clone().filter(|_| network);
                        let chosen = chosen.map(|c| format!(" {c}")).unwrap_or_default();
                        self.note(format!("{who}: model {file} is not installed.{chosen}"));
                        let mut r = json!({ "name": file, "kind": kind });
                        let a = match kind {
                            "checkpoint" | "diffusion_model" | "controlnet" => guess_arch(&file)
                                .map(str::to_owned)
                                .or(arch.map(str::to_owned)),
                            "text_encoder" => {
                                let l = file.to_ascii_lowercase();
                                ["clip_l", "clip_g", "t5xxl"]
                                    .into_iter()
                                    .find(|s| l.contains(s))
                                    .or(l.contains("t5").then_some("t5xxl"))
                                    .map(str::to_owned)
                            }
                            _ => None,
                        };
                        if let Some(a) = a {
                            r["arch"] = json!(a);
                        }
                        r
                    }
                }
            }
            t if t.starts_with("File<") => {
                let s = raw.as_str()?;
                let s = s
                    .strip_suffix(" [input]")
                    .or_else(|| s.strip_suffix(" [output]"))
                    .or_else(|| s.strip_suffix(" [temp]"))
                    .unwrap_or(s);
                let path = portable(s);
                if path.is_empty() {
                    return None;
                }
                self.note(format!("{who}: {path} was in ComfyUI's input folder; locate it if Graft does not find it."));
                json!({ "path": path })
            }
            t if t.starts_with("List<") && raw.is_array() => raw.clone(),
            _ => {
                self.note(format!(
                    "{who}: {name} = {} has no constant form in Graft.",
                    short(raw)
                ));
                return None;
            }
        };
        Some(out)
    }
}

/// The Graft node id for ComfyUI node 'id'.
fn graft_id(id: &str, used: &mut HashSet<String>) -> String {
    let mut base: String = format!("n_{}", id.to_ascii_lowercase())
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(28)
        .collect();
    if base.len() < 3 {
        base.push('x');
    }
    let mut id = base.clone();
    let mut n = 2;
    while !used.insert(id.clone()) {
        id = format!("{base}_{n}");
        n += 1;
    }
    id
}

fn label_token(seed: &str, fallback: u32) -> String {
    if seed.is_empty() {
        return format!("label{fallback}");
    }
    let h = seed
        .bytes()
        .fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
    format!("label{}", h % 8 + 1)
}

fn note_height(text: &str) -> f64 {
    let lines: usize = text.lines().map(|l| l.chars().count() / 48 + 1).sum();
    (40.0 + 22.0 * lines as f64).min(640.0)
}

/// The ComfyUI document (UI or API format) 'v' as a Graft graph; 'source' names it in the
/// description ("cat.png", "the clipboard").
pub fn convert(v: &Value, source: &str, env: &Env) -> Result<Converted, String> {
    let obj = v.as_object().ok_or("not a ComfyUI workflow")?;
    let ui = obj.get("nodes").is_some_and(Value::is_array);
    let (mut nodes, groups) = if ui {
        parse_ui(v)
    } else {
        (parse_api(obj), Vec::new())
    };
    if nodes.is_empty() {
        return Err("the workflow has no nodes".into());
    }
    nodes.sort_by_key(|n| sort_key(&n.id));
    let at: HashMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.clone(), i))
        .collect();
    let mut cv = Conv {
        env,
        loader: None,
        report: Vec::new(),
    };

    // A source through reroutes.
    let resolve = |mut id: String, mut slot: usize| -> Option<(usize, usize)> {
        for _ in 0..64 {
            let i = *at.get(&id)?;
            let n = &nodes[i];
            if !REROUTE_TYPES.contains(&n.class.as_str()) {
                return Some((i, slot));
            }
            let (_, _, from, s) = n.links.first()?;
            id = from.clone();
            slot = *s;
        }
        None
    };
    let is_const = |n: &CNode| CONST_SOURCES.iter().any(|(c, _)| *c == n.class);
    let ui_only = |n: &CNode| {
        is_const(n)
            || NOTE_TYPES.contains(&n.class.as_str())
            || REROUTE_TYPES.contains(&n.class.as_str())
    };

    // Model families: from the loaders' files and text-encoder types, then along the wires (not
    // through images or masks, which cross families).
    let small = nodes.iter().any(|n| {
        n.class.contains("EmptyLatent")
            && match (
                n.widgets.first().and_then(Value::as_f64),
                n.widgets.get(1).and_then(Value::as_f64),
            ) {
                (Some(w), Some(h)) => w * h < 700_000.0,
                _ => false,
            }
    });
    let mut arch: Vec<Option<String>> = vec![None; nodes.len()];
    let mut why: Vec<Option<Known>> = vec![None; nodes.len()];
    let mut queue = VecDeque::new();
    for (i, n) in nodes.iter().enumerate() {
        let kind = if n.class.contains("Checkpoint") {
            Some("checkpoint")
        } else if n.class.contains("UNET")
            || n.class.contains("Unet")
            || n.class.contains("DiffusionModel")
        {
            Some("diffusion_model")
        } else {
            None
        };
        let values = n.widgets.iter().chain(n.named.iter().map(|(_, v)| v));
        let mut found = None;
        if let Some(kind) = kind {
            for s in values
                .clone()
                .filter_map(Value::as_str)
                .filter(|s| is_model_name(s))
            {
                let file = portable(s);
                let installed = (env.model)(kind, &file).and_then(|h| h.arch);
                let by_name = || guess_arch(&file).map(str::to_owned);
                why[i] = Some(match () {
                    () if installed.is_some() => Known::File,
                    () if by_name().is_some() => Known::Name,
                    () => Known::No,
                });
                found = installed.or_else(by_name).or_else(|| {
                    (kind == "checkpoint").then(|| if small { "sd15" } else { "sdxl" }.to_owned())
                });
                if found.is_some() {
                    break;
                }
            }
        }
        if found.is_none() && n.class.contains("CLIPLoader") {
            found = values
                .filter_map(Value::as_str)
                .find_map(clip_type_arch)
                .map(str::to_owned);
        }
        if found.is_some() {
            arch[i] = found;
            queue.push_back(i);
        }
    }
    let primary = queue.front().and_then(|&i| arch[i].clone());
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for (name, ty, from, _) in &n.links {
            let image = match ty.as_deref() {
                Some(t) => matches!(t, "IMAGE" | "MASK"),
                None => ["image", "pixels", "mask", "source", "destination"]
                    .iter()
                    .any(|w| name.contains(w)),
            };
            if let (false, Some(&j)) = (image, at.get(from)) {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    while let Some(i) = queue.pop_front() {
        for &j in &adj[i] {
            if arch[j].is_none() {
                arch[j] = arch[i].clone();
                queue.push_back(j);
            }
        }
    }
    for a in arch.iter_mut().filter(|a| a.is_none()) {
        a.clone_from(&primary);
    }

    // Node types.
    let mut used = HashSet::new();
    let mut gid: Vec<Option<String>> = vec![None; nodes.len()];
    let mut chosen: Vec<Option<Chosen>> = Vec::new();
    let mut unknown = Vec::new();
    let mut total = 0;
    for (i, n) in nodes.iter().enumerate() {
        if ui_only(n) {
            chosen.push(None);
            continue;
        }
        total += 1;
        // A file no installed node loads still gets the plain loader, which says so.
        let c = choose(env, &n.class, arch[i].as_deref()).or_else(|| {
            why[i].as_ref()?;
            arch[i] = None;
            choose(env, &n.class, None)
        });
        if c.is_some() {
            gid[i] = Some(graft_id(&n.id, &mut used));
        } else {
            unknown.push(i);
        }
        chosen.push(c);
    }

    // Output port names of a converted node by ComfyUI slot.
    let out_port = |i: usize, slot: usize| -> Option<(String, String)> {
        let c = chosen[i].as_ref()?;
        let outs = c.t.spec["outputs"].as_array()?;
        let by_name = |name: &str| outs.iter().find(|o| o["name"].as_str() == Some(name));
        let port = c
            .map
            .outputs
            .get(slot)
            .and_then(|n| by_name(n.as_str()))
            .or_else(|| {
                let want = comfy_ctor(nodes[i].out_types.get(slot)?)?;
                let same: Vec<_> = outs
                    .iter()
                    .filter(|o| ctor(o["ty"].as_str().unwrap_or_default()) == want)
                    .collect();
                (same.len() == 1).then(|| same[0])
            })
            .or_else(|| outs.get(slot))?;
        Some((
            port["name"].as_str()?.to_owned(),
            port["ty"].as_str().unwrap_or_default().to_owned(),
        ))
    };

    let mut gnodes = Map::new();
    let mut glayout = Map::new();
    let mut gnotes = Map::new();
    let mut pos_of: HashMap<usize, [f64; 2]> = HashMap::new();
    // API format: columns by depth along the links.
    if !ui {
        let mut depth = vec![0usize; nodes.len()];
        for _ in 0..nodes.len().min(64) {
            let mut changed = false;
            for (i, n) in nodes.iter().enumerate() {
                for (_, _, from, _) in &n.links {
                    if let Some(&j) = at.get(from)
                        && depth[i] < depth[j] + 1
                        && depth[j] < 64
                    {
                        depth[i] = depth[j] + 1;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut rows: HashMap<usize, usize> = HashMap::new();
        for (i, &d) in depth.iter().enumerate().take(nodes.len()) {
            let r = rows.entry(d).or_default();
            pos_of.insert(i, [d as f64 * 380.0, *r as f64 * 280.0]);
            *r += 1;
        }
    } else {
        for (i, n) in nodes.iter().enumerate() {
            if let Some(p) = n.pos {
                pos_of.insert(i, [p[0] * SCALE, p[1] * SCALE]);
            }
        }
    }

    for (i, n) in nodes.iter().enumerate() {
        let (Some(c), Some(id)) = (&chosen[i], &gid[i]) else {
            continue;
        };
        let who = n.label();
        let spec = &c.t.spec;
        let a = arch[i].as_deref();
        cv.loader = why[i].filter(|w| *w != Known::File).map(|w| {
            let title = spec["title"].as_str().unwrap_or_default();
            match (w, a) {
                (Known::Name, Some(_)) => format!("By its name it is for {title}."),
                (Known::No, Some(_)) => format!("Its name does not say its family; {title} fits the rest of the workflow."),
                _ => format!("Neither its name nor the workflow says its family: {title} is used, and Graft names the right node once the file is here."),
            }
        });
        let mut puts: BTreeMap<String, Put> = BTreeMap::new();
        let mut variadic: HashMap<String, usize> = HashMap::new();
        let port_exists = |p: &str| spec_input(spec, p).is_some();
        let slot_for = |base: &str, variadic: &mut HashMap<String, usize>| -> String {
            if spec_input(spec, base).is_some_and(|p| !p["variadic"].is_null()) {
                let k = variadic.entry(base.to_owned()).or_default();
                *k += 1;
                format!("{base}.{}", *k - 1)
            } else {
                base.to_owned()
            }
        };
        for (k, v) in &c.map.consts {
            puts.insert(k.clone(), Put::Raw(v.clone(), None));
        }
        // Widget values.
        let mut named: Vec<(String, Value)> = Vec::new();
        let mut control = None;
        if c.map.known_widgets && !n.widgets.is_empty() {
            for (w, val) in c.map.widgets.iter().zip(&n.widgets) {
                if w == "~control_after_generate" {
                    control = val.as_str().map(str::to_owned);
                } else if !w.starts_with('~') {
                    named.push((w.clone(), val.clone()));
                }
            }
        } else if !n.widgets.is_empty() {
            let mut names = n.widget_names.iter();
            let mut last = String::new();
            let mut placed = true;
            for val in &n.widgets {
                if last.contains("seed") && val.as_str().is_some_and(|s| SEED_CONTROLS.contains(&s))
                {
                    control = val.as_str().map(str::to_owned);
                    continue;
                }
                match names.next() {
                    Some(name) => {
                        last.clone_from(name);
                        let port = c
                            .map
                            .inputs
                            .get(name)
                            .cloned()
                            .unwrap_or_else(|| name.clone());
                        named.push((port, val.clone()));
                    }
                    None => placed = false,
                }
            }
            if !placed {
                let vals: Vec<String> = n.widgets.iter().map(short).collect();
                cv.note(format!(
                    "{who}: widget values {} were not placed (their order is not known).",
                    vals.join(", ")
                ));
            }
        }
        for (k, val) in &n.named {
            let port = c.map.inputs.get(k).cloned().unwrap_or_else(|| k.clone());
            named.push((port, val.clone()));
        }
        for (port, val) in named {
            if port_exists(&port) {
                puts.insert(port, Put::Raw(val, control.clone()));
            } else if !c
                .map
                .widgets
                .iter()
                .any(|w| w.strip_prefix('~') == Some(port.as_str()))
                && port != "control_after_generate"
            {
                cv.note(format!(
                    "{who}: {port} = {} has no Graft input.",
                    short(&val)
                ));
            }
        }
        // Links.
        for (cname, lty, from, slot) in &n.links {
            let Some((j, slot)) = resolve(from.clone(), *slot) else {
                continue;
            };
            let src = &nodes[j];
            if is_const(src) {
                let key = CONST_SOURCES
                    .iter()
                    .find(|(c, _)| *c == src.class)
                    .map_or("value", |(_, k)| k);
                let Some(val) = src.first_value(key).cloned() else {
                    continue;
                };
                let ctrl = src
                    .widgets
                    .get(1)
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let port = c
                    .map
                    .inputs
                    .get(cname)
                    .cloned()
                    .unwrap_or_else(|| cname.clone());
                if port_exists(&port) {
                    puts.insert(port, Put::Raw(val, ctrl));
                } else {
                    cv.note(format!(
                        "{who}: {cname} from {} has no Graft input.",
                        src.label()
                    ));
                }
                continue;
            }
            let (Some(src_id), Some((out, out_ty))) = (&gid[j], out_port(j, slot)) else {
                cv.note(format!(
                    "{who}: the {cname} wire from {} was dropped (that node was not converted).",
                    src.label()
                ));
                continue;
            };
            let want = lty
                .as_deref()
                .and_then(comfy_ctor)
                .unwrap_or_else(|| ctor(&out_ty))
                .to_owned();
            let port = c
                .map
                .inputs
                .get(cname)
                .cloned()
                .filter(|p| port_exists(p.as_str()))
                .or_else(|| port_exists(cname.as_str()).then(|| cname.clone()))
                .or_else(|| {
                    let free: Vec<&str> = spec["inputs"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter(|p| ctor(p["ty"].as_str().unwrap_or_default()) == want)
                        .filter_map(|p| p["name"].as_str())
                        .filter(|p| {
                            !puts.contains_key(*p)
                                || spec_input(spec, p).is_some_and(|q| !q["variadic"].is_null())
                        })
                        .collect();
                    (free.len() == 1).then(|| free[0].to_owned())
                });
            match port {
                Some(p) => {
                    let p = slot_for(p.as_str(), &mut variadic);
                    puts.insert(p, Put::Link(format!("{src_id}:{out}")));
                }
                None => cv.note(format!(
                    "{who}: the {cname} wire from {} has no Graft input.",
                    src.label()
                )),
            }
        }
        // The family on inputs that bind it (EmptyLatent.arch, LoadTextEncoder.family).
        if let Some(a) = a
            && let Some(input) = family_input(spec)
            && !puts.contains_key(input)
            && let Some(port) = spec_input(spec, input)
            && let Some(ch) = arch_choice(&choices(port), a)
        {
            puts.insert(input.to_owned(), Put::Raw(json!(ch), None));
        }
        // A size preset when the node has one.
        if let (Some(port), Some(Put::Raw(w, _)), Some(Put::Raw(h, _))) = (
            spec_input(spec, "preset"),
            puts.get("width"),
            puts.get("height"),
        ) && !puts.contains_key("preset")
        {
            let size = format!(
                "{}x{}",
                w.as_f64().unwrap_or(0.0) as i64,
                h.as_f64().unwrap_or(0.0) as i64
            );
            let p = if choices(port).contains(&size) {
                size
            } else {
                "custom".into()
            };
            puts.insert("preset".into(), Put::Raw(json!(p), None));
        }
        // One prompt for both FLUX.1 encoders.
        if spec["id"] == "TextEncodeFlux"
            && n.class == "CLIPTextEncode"
            && !puts.contains_key("clip_text")
        {
            let copy = match puts.get("t5_text") {
                Some(Put::Raw(v, _)) => Some(Put::Raw(v.clone(), None)),
                Some(Put::Link(l)) => Some(Put::Link(l.clone())),
                None => None,
            };
            if let Some(p) = copy {
                puts.insert("clip_text".into(), p);
            }
        }
        // ComfyUI's DualCLIPLoader takes the files in either order.
        if let (Some(Put::Raw(l, _)), Some(Put::Raw(t, _))) = (puts.get("clip_l"), puts.get("t5")) {
            let low = |v: &Value| v.as_str().unwrap_or_default().to_ascii_lowercase();
            if low(l).contains("t5") && !low(t).contains("t5") {
                let (l, t) = (l.clone(), t.clone());
                puts.insert("clip_l".into(), Put::Raw(t, None));
                puts.insert("t5".into(), Put::Raw(l, None));
            }
        }
        let mut inputs = Map::new();
        for (port, put) in puts {
            match put {
                Put::Link(from) => {
                    inputs.insert(port, json!({ "from": from }));
                }
                Put::Raw(raw, ctrl) => {
                    let Some(spec_port) = spec_input(spec, &port) else {
                        continue;
                    };
                    if let Some(val) = cv.constant(&who, spec_port, &raw, ctrl.as_deref(), a) {
                        inputs.insert(port, json!({ "value": val }));
                    }
                }
            }
        }
        let mut node = json!({ "type": c.t.ty, "inputs": inputs });
        if let Some(t) = &n.title
            && t != &n.class
            && Some(t.as_str()) != spec["title"].as_str()
        {
            node["title"] = json!(t);
        }
        match n.mode {
            2 => node["mode"] = json!("muted"),
            4 => node["mode"] = json!("bypass"),
            _ => {}
        }
        gnodes.insert(id.clone(), node);
        let p = pos_of.get(&i).copied().unwrap_or([0.0, 0.0]);
        let mut l = json!({ "pos": [p[0].round(), p[1].round()] });
        if let Some(s) = n.size {
            l["width"] = json!((s[0] * SCALE).clamp(220.0, 900.0).round());
        }
        glayout.insert(id.clone(), l);
    }

    // Sticky notes: ComfyUI notes, then the nodes that were not converted.
    let mut note_n = 0;
    let mut add_note =
        |gnotes: &mut Map<String, Value>, rect: [f64; 4], text: String, color: &str| {
            note_n += 1;
            gnotes.insert(
                format!("sn_c{note_n}"),
                json!({ "rect": rect.map(f64::round), "text": text, "color": color }),
            );
        };
    for (i, n) in nodes.iter().enumerate() {
        if !NOTE_TYPES.contains(&n.class.as_str()) {
            continue;
        }
        let text = n
            .first_value("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let p = pos_of.get(&i).copied().unwrap_or([0.0, 0.0]);
        let w = n.size.map_or(400.0, |s| s[0] * SCALE).max(240.0);
        let h = n
            .size
            .map_or_else(|| note_height(&text), |s| s[1] * SCALE)
            .max(120.0);
        add_note(&mut gnotes, [p[0], p[1], w, h], text, "label4");
    }
    let mut missing: BTreeMap<&str, usize> = BTreeMap::new();
    for &i in &unknown {
        let n = &nodes[i];
        *missing.entry(n.class.as_str()).or_default() += 1;
        let mut text = format!("**{}**", n.class);
        if let Some(t) = n.title.as_ref().filter(|t| *t != &n.class) {
            text.push_str(&format!(" · {t}"));
        }
        text.push_str("\n\nNot converted: Graft has no node for this ComfyUI node");
        if let Some(a) = &arch[i] {
            text.push_str(&format!(" (for {a} models)"));
        }
        text.push('.');
        let mut names = n.widget_names.iter();
        let mut vals = Vec::new();
        for v in &n.widgets {
            match names.next() {
                Some(name) => vals.push(format!("- {name}: {}", short(v))),
                None => vals.push(format!("- {}", short(v))),
            }
        }
        for (k, v) in &n.named {
            vals.push(format!("- {k}: {}", short(v)));
        }
        if !vals.is_empty() {
            text.push_str("\n\n");
            text.push_str(&vals.join("\n"));
        }
        let wires: Vec<String> = n
            .links
            .iter()
            .filter_map(|(name, _, from, slot)| {
                let (j, _) = resolve(from.clone(), *slot)?;
                Some(format!("{name} ← {}", nodes[j].label()))
            })
            .collect();
        if !wires.is_empty() {
            text.push_str("\n\nWired from: ");
            text.push_str(&wires.join(", "));
        }
        let p = pos_of.get(&i).copied().unwrap_or([0.0, 0.0]);
        let w = n.size.map_or(320.0, |s| s[0] * SCALE).clamp(260.0, 600.0);
        let h = note_height(&text);
        add_note(&mut gnotes, [p[0], p[1], w, h], text, "label2");
    }
    let mut lead: Vec<String> = missing
        .iter()
        .map(|(class, count)| {
            let what = if *count == 1 {
                "1 node".to_owned()
            } else {
                format!("{count} nodes")
            };
            format!("{class} ({what}): no Graft node; kept as a sticky note with its values.")
        })
        .collect();
    lead.append(&mut cv.report);
    cv.report = lead;
    for n in nodes
        .iter()
        .filter(|n| n.mode == 4 && gid[at[&n.id]].is_none() && !ui_only(n))
    {
        cv.note(format!("{}: was bypassed in ComfyUI.", n.label()));
    }

    // Frames from groups.
    let mut frames = Map::new();
    for (k, g) in groups.iter().enumerate() {
        let r = g.rect.map(|x| (x * SCALE).round());
        if r[2] <= 0.0 || r[3] <= 0.0 {
            continue;
        }
        frames.insert(
            format!("f_c{}", k + 1),
            json!({ "rect": r, "title": g.title, "color": label_token(&g.color, 3) }),
        );
    }

    // The report, as a note above the graph and in the description.
    let converted = gid.iter().filter(|g| g.is_some()).count();
    let mut head = format!(
        "Converted from the ComfyUI {} {source}: {converted} of {total} nodes.",
        if ui { "workflow" } else { "API workflow" }
    );
    if cv.report.is_empty() {
        head.push_str(" Everything was carried over.");
    }
    let mut text = format!("**Imported from ComfyUI**\n\n{head}");
    for r in &cv.report {
        text.push_str("\n- ");
        text.push_str(r);
    }
    let min_x = pos_of.values().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let min_y = pos_of.values().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let (min_x, min_y) = if min_x.is_finite() {
        (min_x, min_y)
    } else {
        (0.0, 0.0)
    };
    let h = note_height(&text);
    add_note(
        &mut gnotes,
        [min_x, min_y - h - 60.0, 520.0, h],
        text,
        "label1",
    );

    let mut description = head;
    for r in &cv.report {
        description.push(' ');
        description.push_str(r);
    }
    let title = {
        let file = source.rsplit(['/', '\\']).next().unwrap_or(source);
        let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
        if stem.is_empty() || source == "the clipboard" {
            "ComfyUI workflow".to_owned()
        } else {
            stem.to_owned()
        }
    };
    let mut root = json!({ "nodes": glayout, "notes": gnotes });
    if !frames.is_empty() {
        root["frames"] = Value::Object(frames);
    }
    let graph = json!({
        "format": "graft.graph",
        "version": 1,
        "id": uuid::Uuid::now_v7().to_string(),
        "meta": { "title": title, "description": description },
        "nodes": gnodes,
        "layout": { "root": root },
    });
    Ok(Converted {
        graph,
        converted,
        total,
        report: cv.report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFESTS: &[&str] = &[
        include_str!("../../../../python/plugins/graft-core-nodes/graft-plugin.json"),
        include_str!("../../../../python/plugins/graft-control/graft-plugin.json"),
        include_str!("../../../../python/plugins/graft-flux2/graft-plugin.json"),
        include_str!("../../../../python/plugins/graft-hunyuan-video/graft-plugin.json"),
        include_str!("../../../../python/plugins/graft-ltx/graft-plugin.json"),
        include_str!("../../../../python/plugins/graft-3d/graft-plugin.json"),
        include_str!("../../../../python/plugins/graft-music/graft-plugin.json"),
        include_str!("../../../../python/plugins/graft-restore/graft-plugin.json"),
    ];

    /// Files as they are published, what each is, and the node that loads it.
    const NETWORKS: &[(&str, &str, &str)] = &[
        ("flux1-dev.safetensors", "flux1.dev", "LoadFluxModel"),
        (
            "flux1-schnell-Q4_K_S.gguf",
            "flux1.schnell",
            "LoadFluxModel",
        ),
        (
            "flux1-dev-kontext_fp8_scaled.safetensors",
            "flux1.kontext",
            "LoadFluxModel",
        ),
        ("flux1-krea-dev.safetensors", "flux1.krea", "LoadFluxModel"),
        (
            "flux-2-klein-9b.safetensors",
            "flux2.klein9b",
            "LoadFlux2Model",
        ),
        ("flux2_dev_fp8mixed.safetensors", "flux2", "LoadFlux2Model"),
        ("flux-3-image-klein.safetensors", "flux3", "LoadFlux3Model"),
        ("anima-base-v1.0.safetensors", "anima", "LoadAnimaModel"),
        ("krea2_turbo.safetensors", "krea2", "LoadKrea2Model"),
        ("moss_image_sft.safetensors", "moss", "LoadMossModel"),
        (
            "qwen_image_2512_fp8_e4m3fn.safetensors",
            "qwen_image",
            "LoadQwenImageModel",
        ),
        (
            "qwen_image_edit_2509.safetensors",
            "qwen_image",
            "LoadQwenImageModel",
        ),
        (
            "qwen_image_layered_bf16.safetensors",
            "qwen_image.layered",
            "LoadQwenImageModel",
        ),
        (
            "qwen_image_2.1_turbo.safetensors",
            "qwen_image21",
            "LoadQwenImage21Model",
        ),
        (
            "z_image_turbo_bf16.safetensors",
            "zimage",
            "LoadZImageModel",
        ),
        ("minimax_h3_t2va.safetensors", "h3", "LoadMiniMaxH3Model"),
        (
            "minimax_h3_image.safetensors",
            "h3_image",
            "LoadMiniMaxH3ImageModel",
        ),
        ("ltx-2.5-distilled.safetensors", "ltx2", "LoadLTXModel"),
        (
            "hunyuanvideo1.5_480p_t2v.safetensors",
            "hunyuan_video15",
            "LoadHunyuanVideo15Model",
        ),
        (
            "wan2.1_t2v_1.3B_fp16.safetensors",
            "wan21.t2v1_3b",
            "LoadWanModel",
        ),
        (
            "wan2.1_i2v_720p_14B_fp8.safetensors",
            "wan21.i2v14b",
            "LoadWanModel",
        ),
        (
            "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
            "wan21.a14b_t2v",
            "LoadWanModel",
        ),
        (
            "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
            "wan21.a14b_i2v",
            "LoadWanModel",
        ),
        (
            "wan2.2_ti2v_5B_fp16.safetensors",
            "wan22.ti2v5b",
            "LoadWanModel",
        ),
        (
            "wan2.1_vace_14B_fp16.safetensors",
            "wan21.vace14b",
            "LoadWanVaceModel",
        ),
        (
            "wan2.2_fun_vace_high_noise_14B.safetensors",
            "wan21.vace_a14b",
            "LoadWanVaceModel",
        ),
        (
            "wan2.2_fun_control_high_noise_14B.safetensors",
            "wan21.fun_control_a14b",
            "LoadWanFunModel",
        ),
        (
            "wan2.2_fun_camera_low_noise_14B.safetensors",
            "wan21.fun_camera_a14b",
            "LoadWanFunModel",
        ),
        (
            "wan2.2_fun_control_5B_bf16.safetensors",
            "wan22.fun_control5b",
            "LoadWanFunModel",
        ),
        (
            "wan2.2_animate_14B_bf16.safetensors",
            "wan21.animate",
            "LoadWanAnimateModel",
        ),
        (
            "wan2.2_animate-2_14B.safetensors",
            "wan21.animate2",
            "LoadWanAnimate2Model",
        ),
        (
            "wan2.2_s2v_14B_fp8_scaled.safetensors",
            "wan21.s2v",
            "LoadWanS2VModel",
        ),
        (
            "humo_17B_fp16.safetensors",
            "wan21.humo17b",
            "LoadWanHuMoModel",
        ),
        (
            "wan2.1_infinitetalk_merged_14B.safetensors",
            "wan21.infinitetalk",
            "LoadWanInfiniteTalkModel",
        ),
        (
            "wan2.1_SCAIL_2_14B.safetensors",
            "wan21.scail2",
            "LoadScail2Model",
        ),
        (
            "acestep_v1.5_turbo.safetensors",
            "ace_step",
            "LoadAceStepModel",
        ),
        (
            "stable_audio_3_medium.safetensors",
            "stable_audio",
            "LoadStableAudio3Model",
        ),
        (
            "seedvr2_ema_3b_fp16.safetensors",
            "seedvr2",
            "LoadSeedVR2Model",
        ),
        (
            "relayvsr_wan2.2_x4_int8.safetensors",
            "wan22.relayvsr",
            "LoadRelayVSRModel",
        ),
    ];

    /// A workflow that is a UNETLoader and, when given, a CLIPLoader of a type: the loader, the port of the file, the report.
    fn unet(file: &str, arch: Option<&str>, clip: Option<&str>) -> (String, Value, Vec<String>) {
        let types = types();
        let model = |kind: &str, name: &str| {
            (kind == "diffusion_model" && name == file).then_some(())?;
            let reference = json!({"name": name, "kind": kind, "sha256": "0".repeat(64)});
            let arch = Some(arch?.to_owned());
            Some(ModelHit { reference, arch })
        };
        let env = Env {
            types: &types,
            model: &model,
        };
        let mut flow = json!({
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": file, "weight_dtype": "default"}},
            "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}}});
        if let Some(clip) = clip {
            flow["2"] = json!({"class_type": "CLIPLoader", "inputs": {"clip_name": "encoder.safetensors", "type": clip}});
            flow["4"] = json!({"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "a fox"}});
            flow["3"]["inputs"]["positive"] = json!(["4", 0]);
        }
        let c = convert(&flow, "sample.json", &env).unwrap();
        let node = &c.graph["nodes"]["n_1"]["inputs"];
        let held = node
            .as_object()
            .into_iter()
            .flatten()
            .find(|(_, v)| v["value"]["name"] == file);
        let held = held.map_or(Value::Null, |(_, v)| v["value"].clone());
        (ty(&c, "n_1"), held, c.report)
    }

    /// By what the installed file is, whatever it is called.
    #[test]
    fn a_unet_loader_becomes_the_loader_of_the_files_family() {
        for (_, arch, loader) in NETWORKS {
            let (node, file, report) = unet("my_model.safetensors", Some(arch), None);
            assert_eq!(node, *loader, "{arch}");
            assert_eq!(file["name"], "my_model.safetensors", "{arch}");
            assert!(
                !report.iter().any(|r| r.contains("not installed")),
                "{report:?}"
            );
        }
    }

    /// Without the file its name says the family, and the report says so.
    #[test]
    fn a_unet_file_that_is_missing_is_known_by_its_name() {
        for (name, arch, loader) in NETWORKS {
            assert_eq!(guess_arch(name), Some(*arch), "{name}");
            let (node, file, report) = unet(name, None, None);
            assert_eq!(
                (node.as_str(), &file["name"]),
                (*loader, &json!(name)),
                "{name}"
            );
            let said = format!("{name} is not installed. By its name it is for Load ");
            assert!(report.iter().any(|r| r.contains(&said)), "{report:?}");
        }
    }

    /// Graft reads this one from a folder, so the file itself has no place.
    #[test]
    fn a_unet_file_of_a_family_in_folders() {
        let (node, file, report) = unet("ace_flash_dit.safetensors", None, None);
        assert_eq!((node.as_str(), file), ("LoadAceFlashModel", Value::Null));
        assert!(
            report.iter().any(|r| r.contains("ace_flash_dit")),
            "{report:?}"
        );
    }

    #[test]
    fn a_unet_file_nobody_knows_goes_with_the_rest_of_the_workflow() {
        let (node, _, report) = unet("my_merge.safetensors", None, Some("wan"));
        assert_eq!(node, "LoadWanModel");
        let said = "my_merge.safetensors is not installed. Its name does not say its family; Load Wan model fits the rest of the workflow.";
        assert!(report.iter().any(|r| r.contains(said)), "{report:?}");
        let (node, _, report) = unet("my_merge.safetensors", None, None);
        assert_eq!(node, "LoadFluxModel");
        let said = "Neither its name nor the workflow says its family: Load FLUX.1 model is used";
        assert!(report.iter().any(|r| r.contains(said)), "{report:?}");
    }

    #[test]
    fn names_that_hold_another_familys_name() {
        for (name, arch) in [
            ("animagine-xl-4.0.safetensors", Some("sdxl")),
            ("wan2.1_t2v_14B.safetensors", Some("wan21.t2v14b")),
            ("swan_lake_style.safetensors", None),
            ("hunyuan_video_720_bf16.safetensors", None),
        ] {
            assert_eq!(guess_arch(name), arch, "{name}");
        }
    }

    fn types() -> Vec<NodeType> {
        let mut out = Vec::new();
        for m in MANIFESTS {
            let m: Value = serde_json::from_str(m).unwrap();
            let plugin = m["name"].as_str().unwrap();
            // As the catalog offers them: a deprecated node is for old workflows.
            let offered = |spec: &&Value| spec.get("deprecated").is_none_or(Value::is_null);
            for spec in m["nodes"].as_array().unwrap().iter().filter(offered) {
                let v = spec["version"].as_str().unwrap_or("1.0");
                out.push(NodeType {
                    ty: format!("{plugin}@{v}/{}", spec["id"].as_str().unwrap()),
                    spec: spec.clone(),
                });
            }
        }
        out
    }

    fn run(text: &str) -> Converted {
        let types = types();
        let none = |_: &str, _: &str| None;
        let env = Env {
            types: &types,
            model: &none,
        };
        let c = convert(&serde_json::from_str(text).unwrap(), "sample.json", &env).unwrap();
        graft_graph::GraphDoc::load(&c.graph.to_string()).unwrap();
        c
    }

    fn ty(c: &Converted, id: &str) -> String {
        let t = c.graph["nodes"][id]["type"].as_str().unwrap_or_default();
        t.rsplit('/').next().unwrap_or_default().to_owned()
    }

    fn val<'a>(c: &'a Converted, id: &str, port: &str) -> &'a Value {
        &c.graph["nodes"][id]["inputs"][port]["value"]
    }

    fn from<'a>(c: &'a Converted, id: &str, port: &str) -> &'a Value {
        &c.graph["nodes"][id]["inputs"][port]["from"]
    }

    /// ComfyUI and Graft count CFG alike for every model, 1 being one pass.
    #[test]
    fn cfg_is_the_same_number_on_every_model() {
        for (file, loader) in [
            (
                "z_image_turbo_bf16.safetensors",
                "graft.core@2.0/LoadZImageModel",
            ),
            ("krea2_raw.safetensors", "graft.core@2.0/LoadKrea2Model"),
        ] {
            for cfg in [1.0, 4.5] {
                let flow = json!({
                    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": file, "weight_dtype": "default"}},
                    "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "cfg": cfg, "steps": 8}}});
                let c = run(&flow.to_string());
                assert_eq!(c.graph["nodes"]["n_1"]["type"], loader);
                assert_eq!(val(&c, "n_3", "cfg"), &json!(cfg), "{file}");
            }
        }
    }

    #[test]
    fn sdxl_ui_with_reroute_primitive_note_group_and_unknown() {
        let c = run(include_str!("comfy_samples/sdxl-ui.json"));
        assert_eq!((c.converted, c.total), (7, 8));
        assert_eq!(ty(&c, "n_3"), "Sampler");
        assert_eq!(
            val(&c, "n_3", "seed"),
            &json!({"mode": "fixed", "value": 1234})
        );
        assert_eq!(
            (val(&c, "n_3", "sampler"), val(&c, "n_3", "scheduler")),
            (&json!("dpmpp_2m"), &json!("karras"))
        );
        assert_eq!(val(&c, "n_3", "cfg"), &json!(6.5));
        assert_eq!(from(&c, "n_8", "vae"), "n_4:vae");
        assert_eq!(from(&c, "n_3", "latent"), "n_5:latent");
        assert_eq!(ty(&c, "n_6"), "TextEncodeSDXL");
        assert_eq!(c.graph["nodes"]["n_6"]["title"], "Positive");
        assert_eq!(
            (val(&c, "n_5", "arch"), val(&c, "n_5", "preset")),
            (&json!("sdxl"), &json!("1024x1024"))
        );
        assert_eq!(val(&c, "n_4", "ckpt")["arch"], "sdxl");
        let root = &c.graph["layout"]["root"];
        assert_eq!(root["notes"].as_object().unwrap().len(), 3);
        assert_eq!(root["frames"].as_object().unwrap().len(), 1);
        assert!(
            c.report[0].starts_with("FancySharpen (1 node)"),
            "{:?}",
            c.report
        );
        assert!(
            c.report
                .iter()
                .any(|r| r.contains("my-sdxl-checkpoint.safetensors is not installed"))
        );
    }

    /// Inputs of one list are numbered from 0, as the card and the engine count them.
    #[test]
    fn lists_count_from_zero() {
        let load = json!({"class_type": "LoadImage", "inputs": {"image": "a.png"}});
        let c = run(&json!({"1": load, "2": load, "3": {"class_type": "ImageBatch", "inputs": {"image1": ["1", 0], "image2": ["2", 0]}}}).to_string());
        assert_eq!(ty(&c, "n_3"), "ImageBatch");
        assert_eq!(
            (from(&c, "n_3", "items.0"), from(&c, "n_3", "items.1")),
            (&json!("n_1:image"), &json!("n_2:image"))
        );
    }

    #[test]
    fn flux_api() {
        let c = run(include_str!("comfy_samples/flux-api.json"));
        assert_eq!((c.converted, c.total), (10, 10), "{:?}", c.report);
        assert_eq!(ty(&c, "n_1"), "LoadFluxModel");
        assert_eq!(ty(&c, "n_2"), "LoadFluxTextEncoders");
        assert_eq!(
            val(&c, "n_2", "clip_l")["name"],
            "clip-l-encoder.safetensors"
        );
        assert_eq!(val(&c, "n_2", "t5")["arch"], "t5xxl");
        assert_eq!(ty(&c, "n_4"), "TextEncodeFlux");
        assert_eq!(val(&c, "n_4", "clip_text"), val(&c, "n_4", "t5_text"));
        assert_eq!(
            (val(&c, "n_6", "arch"), val(&c, "n_6", "preset")),
            (&json!("flux1"), &json!("custom"))
        );
        assert_eq!(
            (ty(&c, "n_7"), val(&c, "n_7", "shift_mode")),
            ("SetFlowShift".to_owned(), &json!("dynamic"))
        );
        assert_eq!(from(&c, "n_8", "model"), "n_7:model");
        assert_eq!(
            val(&c, "n_8", "seed"),
            &json!({"mode": "fixed", "value": 7})
        );
        assert_eq!(val(&c, "n_10", "filename_prefix"), "fox");
    }

    #[test]
    fn sd15_hires_new_format() {
        let c = run(include_str!("comfy_samples/sd15-hires-ui.json"));
        assert_eq!((c.converted, c.total), (13, 13), "{:?}", c.report);
        assert_eq!(ty(&c, "n_4"), "TextEncodeSD15");
        assert_eq!(from(&c, "n_4", "clip"), "n_3:clip");
        assert_eq!(val(&c, "n_3", "last_layer"), &json!(-2));
        assert_eq!(
            (
                val(&c, "n_2", "strength_model"),
                val(&c, "n_2", "strength_clip")
            ),
            (&json!(0.8), &json!(0.6))
        );
        assert_eq!(
            (ty(&c, "n_8"), val(&c, "n_8", "mode")),
            ("LatentUpscale".to_owned(), &json!("by_factor"))
        );
        assert_eq!(
            (val(&c, "n_8", "method"), val(&c, "n_8", "factor")),
            (&json!("nearest"), &json!(1.5))
        );
        assert_eq!(val(&c, "n_9", "sampler"), "dpmpp_2m_sde");
        assert_eq!(val(&c, "n_9", "denoise"), &json!(0.5));
        assert_eq!(c.graph["nodes"]["n_9"]["title"], "Hires pass");
        assert_eq!(c.graph["nodes"]["n_13"]["mode"], "bypass");
        assert_eq!(
            (val(&c, "n_6", "arch"), val(&c, "n_6", "preset")),
            (&json!("sd15"), &json!("custom"))
        );
        assert_eq!(
            (val(&c, "n_11", "mode"), val(&c, "n_11", "factor")),
            (&json!("by_factor"), &json!(0.5))
        );
    }

    #[test]
    fn qwen_image_api() {
        let c = run(include_str!("comfy_samples/qwen-image-api.json"));
        assert_eq!((c.converted, c.total), (10, 10), "{:?}", c.report);
        assert_eq!(ty(&c, "n_1"), "LoadQwenImageModel");
        assert_eq!(
            (ty(&c, "n_2"), val(&c, "n_2", "family")),
            ("LoadTextEncoder".to_owned(), &json!("qwen_image"))
        );
        assert_eq!(ty(&c, "n_4"), "TextEncodeQwenImage");
        assert_eq!(val(&c, "n_6", "arch"), "qwen_image");
        assert_eq!(val(&c, "n_7", "shift"), &json!(3.1));
    }

    #[test]
    fn img2img_controlnet_upscale() {
        let c = run(include_str!("comfy_samples/img2img-controlnet-ui.json"));
        assert_eq!((c.converted, c.total), (11, 11), "{:?}", c.report);
        assert_eq!(ty(&c, "n_7"), "ApplyControlNet");
        assert_eq!(
            val(&c, "n_7", "control_net")["name"],
            "sdxl-canny-controlnet.safetensors"
        );
        assert_eq!(from(&c, "n_7", "image"), "n_2:image");
        assert_eq!(from(&c, "n_8", "negative"), "n_7:negative");
        assert_eq!(
            val(&c, "n_8", "seed"),
            &json!({"mode": "increment", "value": 5})
        );
        assert_eq!(val(&c, "n_2", "file"), &json!({"path": "photo.png"}));
        assert_eq!(from(&c, "n_11", "upscale_model"), "n_10:upscale_model");
    }
}
