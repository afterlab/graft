//! Model slots a document leaves open. A model reference with no hash whose name holds a `*`
//! (`*`, `*.gguf`) asks for any installed file of its kind and architecture whose name (folders included) matches;
//! opening the document replaces it with the installed file. Examples and templates use this, so they
//! never name a file that exists on one machine only.
//!
//! A slot takes a file that fits the model it feeds or none at all: the reference's `arch` (an
//! architecture or a sub-type), else what the node and its `family` input need. Among files that fit,
//! the family's standard release comes before its variants (see [`rank`]).

use graft_graph::{EditOp, GraphDoc, Input, Node, NodeMap, Scope, for_each_node_mut};
use graft_types::{ArchId, InPortRef, ModelRef, NodeTypeRef, PluginName, PortName, needs_family};
use serde_json::Value;
use std::path::PathBuf;

use super::{
    DeclaredEntry, FileFormat, ModelEntry,
    offers::{Expected, Fill, OpenSlot, Room},
    slot_needs::{Need, encoder_arch, expert_fits, expert_wanted, family_need, node_need},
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

/// Files made for one workflow in the layout of a family's own: Marigold v2's autoencoders decode maps of a surface, not pictures, and
/// Comfy Tatami's LoRAs make them. Only a pattern that names them takes one.
const NAMED_ONLY: &[&str] = &["marigold", "tatami"];

/// [`glob`] for the file of a slot.
pub(super) fn name_fits(pattern: &str, name: &str) -> bool {
    let (p, n) = (pattern.to_lowercase(), name.to_lowercase());
    let file = n.rsplit('/').next().unwrap_or(&n);
    glob(&p, &n)
        && NAMED_ONLY
            .iter()
            .all(|w| p.contains(w) || !file.contains(w))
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
    // Sandflow's Dust, a Qwen3.5-9B fine-tune that writes Sand3D programs: never MOSS-Image's text encoder when the release is there
    "dust",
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
    "kromoss",
    "lightx2v",
    "phantom",
    "skyreels",
];

/// Words of a release that a newer one of the same model replaced: it stands behind it, though a slot takes it when it is the only one.
const EARLIER_WORDS: &[&str] = &["2509"]; // Qwen-Image-Edit, before 2511

/// 0 for a standard release, 1 for a variant, one more for an earlier release: a special autoencoder by its header (a sub-type such as
/// `small_decoder`, or a file that cannot encode), or a variant by its name.
fn variant(e: &ModelEntry) -> u8 {
    let d = &e.detected;
    let name = e.name.to_lowercase();
    let file = name.rsplit('/').next().unwrap_or(&name);
    // A shard or a `model.safetensors` has its release's name on the folder.
    let words = |s: &str, of: &[&str]| {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| of.contains(&w))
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
    let said = if generic { &name } else { file };
    u8::from(special_vae || klein_base || words(said, VARIANT_WORDS))
        + u8::from(words(said, EARLIER_WORDS))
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
fn base_of(nodes: &NodeMap, node: &Node, shelf: &Shelf) -> Option<Base> {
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
        let mut known = shelf.installed.iter().chain(shelf.entries());
        let model =
            known.find(|e| e.name == m.name && e.detected.kind.as_str() == "diffusion_model")?;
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
    let slots = walk_open_slots(graph, models, &[], &Room::default());
    let filled = |s: &&OpenSlot| matches!(s.fill, Fill::Installed(_));
    slots.iter().filter(filled).count()
}

/// Where a slot's file can come from.
struct Shelf<'a> {
    installed: &'a [ModelEntry],
    declared: &'a [Expected<'a>],
    room: &'a Room,
}

impl Shelf<'_> {
    fn entries(&self) -> impl Iterator<Item = &ModelEntry> {
        self.declared.iter().map(|e| &e.role)
    }
}

/// Fills every open slot of `graph` with an installed file, else with the declared model to download for it, and
/// tells for each slot what it got.
pub(super) fn walk_open_slots(
    graph: &mut GraphDoc,
    models: &[ModelEntry],
    declared: &[Expected],
    room: &Room,
) -> Vec<OpenSlot> {
    // Every role of a file fills slots of its kind (a Stable Audio 3 checkpoint is its own autoencoder too).
    let installed: Vec<ModelEntry> = models.iter().flat_map(ModelEntry::roles).collect();
    let shelf = Shelf {
        installed: &installed,
        declared,
        room,
    };
    let mut used: Vec<PathBuf> = Vec::new();
    let mut slots = Vec::new();
    let v_pred = graph.meta.tags.iter().any(|t| t == "v-pred");
    // The LoRA slots come after the models they go on.
    for loras in [false, true] {
        let mut fill = |scope: Scope, nodes: &mut NodeMap| {
            let before = nodes.clone();
            for_each_node_mut(nodes, |id, node| {
                let base = loras.then(|| base_of(&before, node, &shelf)).flatten();
                for (port, want, fill) in
                    fill_node(node, &shelf, (v_pred, loras), base.as_ref(), &mut used)
                {
                    slots.push(OpenSlot {
                        scope: scope.clone(),
                        to: InPortRef {
                            node: id.clone(),
                            port,
                        },
                        want,
                        fill,
                    });
                }
            });
        };
        fill(Scope::Root, &mut graph.nodes);
        for (id, sub) in &mut graph.subgraphs {
            fill(Scope::Subgraph(id.clone()), &mut sub.nodes);
        }
    }
    slots
}

/// The edits that fill the open slots of `graph` an installed model fits now: a workflow opened before its model
/// was downloaded takes it once it arrives.
pub fn open_slot_edits(graph: &GraphDoc, models: &[ModelEntry]) -> Vec<EditOp> {
    let mut filled = graph.clone();
    if fill_open_slots(&mut filled, models) == 0 {
        return Vec::new();
    }
    input_edits(graph, &filled)
}

/// The edits that take the inputs of one graph to those of the same graph with files filled in.
pub fn input_edits(graph: &GraphDoc, filled: &GraphDoc) -> Vec<EditOp> {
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

/// How far a file is from what a slot asks for, the nearest first: the prediction type the node (its `prediction`
/// input) or the graph (a "v-pred" tag) asks for; a file that names the expert, a LoRA made for its model; a LoRA
/// no other slot took yet; a standard release before a variant; the family's own autoencoder.
pub(super) type Distance = (bool, u8, bool, u8, u8);

fn distance(m: &ModelEntry, wish: &Wish, used: &[PathBuf]) -> Distance {
    let is_v = m
        .detected
        .prediction
        .as_deref()
        .is_some_and(|p| p.starts_with('v'));
    let lora = m.detected.kind.as_str() == "lora";
    let made_for = match wish.base {
        Some(base) if lora => lora_distance(m, base),
        _ => u8::from(wish.expert.is_some() && expert_of(&m.name) != wish.expert),
    };
    (
        is_v != wish.v_pred,
        made_for,
        lora && used.contains(&m.path),
        variant(m),
        other_family(m, wish.arch),
    )
}

/// The order among files that fit, first one first: the nearest; safetensors before GGUF; then the name.
fn rank(m: &ModelEntry, wish: &Wish, used: &[PathBuf]) -> (Distance, bool, String) {
    let gguf = m.format == FileFormat::Gguf;
    (distance(m, wish, used), gguf, m.name.clone())
}

/// The distance of a file from a reference alone, with no node to say more.
pub(super) fn plain_distance(m: &ModelEntry, want: &ModelRef) -> Distance {
    let wish = Wish {
        v_pred: false,
        arch: want.arch.as_ref().map_or("", |a| a.as_str()),
        expert: None,
        base: None,
    };
    distance(m, &wish, &[])
}

/// One open reference of a node, with all that the node says of the file it takes.
pub(super) struct Ask<'a> {
    node: &'a Node,
    want: ModelRef,
    /// The node names another architecture than the document: kept in the document when no file fits.
    named: bool,
    only: Option<Need>,
    family: Option<Need>,
    wish: Wish<'a>,
}

impl<'a> Ask<'a> {
    /// `None` for "any file" of a kind that only works with its own family: a pick would be a guess.
    fn new(
        node: &'a Node,
        port: &PortName,
        mut want: ModelRef,
        v_pred: bool,
        base: Option<&'a Base>,
    ) -> Option<Self> {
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
        if want.arch.is_none()
            && only.is_none()
            && family.is_none()
            && want.name == "*"
            && needs_family(&want.kind)
        {
            return None;
        }
        let wants_v = matches!(node.inputs.get(&PortName::new("prediction")),
            Some(Input::Const { value }) if value.as_str().is_some_and(|p| p.starts_with('v')));
        Some(Self {
            wish: Wish {
                v_pred: v_pred || wants_v,
                arch: "",
                expert: expert_wanted(node),
                base,
            },
            node,
            want,
            named,
            only,
            family,
        })
    }

    fn arch(&self) -> &str {
        self.want.arch.as_ref().map_or("", |a| a.as_str())
    }

    fn wish(&self) -> Wish<'_> {
        Wish {
            arch: match (self.arch(), constant_family(self.node)) {
                ("", Some(family)) => family,
                (arch, _) => arch,
            },
            ..self.wish
        }
    }

    fn fits(&self, m: &ModelEntry) -> bool {
        let want = &self.want;
        m.detected.unsupported.is_none()
            && m.is_folder() == want.folder
            && m.detected.kind == want.kind
            && want.arch.as_ref().is_none_or(|a| arch_fits(a.as_str(), m))
            && self.only.is_none_or(|n| n.met(m))
            && self.family.is_none_or(|n| n.met(m))
            && expert_fits(self.node, m, self.arch().contains("a14b"))
            && self.wish.base.is_none_or(|b| lora_fits(m, b))
            && name_fits(&want.name, &m.name)
    }

    fn installed<'m>(&self, models: &'m [ModelEntry], used: &[PathBuf]) -> Option<&'m ModelEntry> {
        let wish = self.wish();
        let plugin = plugin_of(self.node);
        // One file as two things: what the loader's own plugin calls it.
        let order = |m: &&ModelEntry| (rank(m, &wish, used), m.detected.plugin.as_ref() != plugin);
        models.iter().filter(|m| self.fits(m)).min_by_key(order)
    }

    /// The declared models that fill the slot, the one for this machine first, and why that one.
    fn declared<'s>(
        &self,
        shelf: &Shelf<'s>,
        used: &[PathBuf],
    ) -> Option<(Vec<&'s Expected<'s>>, String)> {
        let wish = self.wish();
        // Nothing said at all: a file for one purpose is no better a guess than another.
        let anything = self.want.name == "*"
            && self.want.arch.is_none()
            && self.only.is_none()
            && self.family.is_none();
        let fitting: Vec<(Distance, &Expected)> = shelf
            .declared
            .iter()
            .filter(|e| self.fits(&e.role) && !(anything && e.role.detected.arch.is_some()))
            .map(|e| (distance(&e.role, &wish, used), e))
            // Another prediction type gives noise.
            .filter(|(d, _)| !(d.0 && wish.v_pred))
            .collect();
        // A close relative (FLUX.1 Krea for FLUX.1 dev) is used when it is there, not downloaded in its place.
        let exact = |e: &Expected| e.declared.model.arch == self.want.arch;
        let any = fitting.iter().any(|(_, e)| exact(e));
        let fitting = fitting.into_iter().filter(|(_, e)| !any || exact(e));
        shelf.room.pick(fitting.collect())
    }
}

/// The declared models that fill one open reference of a node, the one for this machine first.
pub(super) fn offer_at(
    node: &Node,
    port: &PortName,
    want: &ModelRef,
    declared: &[Expected],
    room: &Room,
) -> Option<DeclaredEntry> {
    let shelf = Shelf {
        installed: &[],
        declared,
        room,
    };
    let ask = Ask::new(node, port, want.clone(), false, None)?;
    let (models, _) = ask.declared(&shelf, &[])?;
    Some(models.first()?.declared.clone())
}

/// A reference that waits for a file: no hash, and a pattern for a name.
pub(super) fn is_open(want: &ModelRef) -> bool {
    want.sha256.is_none() && is_pattern(&want.name)
}

/// Calls `f` for every model reference in an input's value, also in the rows of a list (a LoRA stack), with the place
/// it is at.
pub fn for_each_ref(value: &mut Value, f: &mut impl FnMut(&mut Value, ModelRef)) {
    if let Value::Object(o) = &*value
        && o.contains_key("name")
        && o.contains_key("kind")
        && let Ok(m) = serde_json::from_value::<ModelRef>(value.clone())
    {
        return f(value, m);
    }
    match value {
        Value::Array(list) => list.iter_mut().for_each(|v| for_each_ref(v, f)),
        Value::Object(o) => o.values_mut().for_each(|v| for_each_ref(v, f)),
        _ => {}
    }
}

fn fill_node(
    node: &mut Node,
    shelf: &Shelf,
    (v_pred, loras): (bool, bool),
    base: Option<&Base>,
    used: &mut Vec<PathBuf>,
) -> Vec<(PortName, ModelRef, Fill)> {
    let (mut picks, mut slots) = (Vec::new(), Vec::new());
    for (port, input) in &node.inputs {
        let Input::Const { value } = input else {
            continue;
        };
        let mut new = value.clone();
        for_each_ref(&mut new, &mut |place, want| {
            if !is_open(&want) || (want.kind.as_str() == "lora") != loras {
                return;
            }
            let Some(ask) = Ask::new(node, port, want.clone(), v_pred, base) else {
                slots.push((port.clone(), want, Fill::Nothing));
                return;
            };
            let (filled, fill) = if let Some(m) = ask.installed(shelf.installed, used) {
                used.push(m.path.clone());
                let model = ModelRef {
                    sha256: m.sha256.clone(),
                    name: m.name.clone(),
                    kind: m.detected.kind.clone(),
                    arch: m.detected.arch.clone().or(ask.want.arch.clone()),
                    size: Some(m.size),
                    folder: m.is_folder(),
                    sources: Vec::new(),
                };
                (Some(model.clone()), Fill::Installed(model))
            } else if let Some((models, why)) = ask.declared(shelf, used) {
                used.push(models[0].role.path.clone());
                let model = models[0].reference();
                let models = models.iter().map(|e| e.declared.clone()).collect();
                (Some(model), Fill::Declared { models, why })
            } else {
                (ask.named.then(|| ask.want.clone()), Fill::Nothing)
            };
            if let Some(v) = filled.and_then(|m| serde_json::to_value(m).ok()) {
                *place = v;
            }
            slots.push((port.clone(), ask.want, fill));
        });
        if new != *value {
            picks.push((port.clone(), new));
        }
    }
    for (port, v) in picks {
        node.inputs.insert(port, Input::Const { value: v });
    }
    slots
}

fn plugin_of(node: &Node) -> Option<&PluginName> {
    match &node.ty {
        NodeTypeRef::Plugin { plugin, .. } => Some(plugin),
        NodeTypeRef::Subgraph(_) => None,
    }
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
