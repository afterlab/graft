//! Step "assets": what "@name" and the Asset node stand for (`docs/contracts/core-api.md` §5, Assets). It works on the flat
//! plan, never on the document, so what it adds are ordinary nodes with ordinary keys: the plan of a prompt with "@mira" is
//! the plan of the same graph wired by hand.
//!
//! * [`nodes`], before the type check: an Asset node becomes the loaders of its files.
//! * [`prompts`], after folding: a name in the text of an encoder becomes references, words or a LoRA. Wildcards are drawn
//!   and templates filled in by then.
//!
//! A workflow without the `assets` table passes both untouched.

mod find;
mod lora;
mod nodes;
mod place;
mod prompts;
mod text;

pub(crate) use find::Found;
pub(crate) use nodes::nodes;
pub(crate) use place::fills;
pub(crate) use prompts::{prompts, written};

use crate::flat::{FIn, FNode, Flat, Idx, Origin};
use crate::inline::resolve_spec;
use crate::{Ctx, NodePath};
use graft_graph::NodeMode;
use graft_types::asset_names::KnownNames;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// The library of assets as the compiler reads it.
pub trait AssetSource: Send + Sync {
    /// The asset with all its versions; `None` when this computer does not have it.
    fn get(&self, id: &AssetId) -> Option<Asset>;
    fn state(&self, file: &AssetFile) -> FileState;
    /// Its names, to tell a word that could be one.
    fn names(&self) -> Arc<KnownNames>;
    /// Whether a video has a sound track, when that can be told.
    fn has_sound(&self, video: &Path) -> Option<bool> {
        let _ = video;
        None
    }
}

/// No library.
pub struct NoAssets;

impl AssetSource for NoAssets {
    fn get(&self, _: &AssetId) -> Option<Asset> {
        None
    }
    fn state(&self, _: &AssetFile) -> FileState {
        FileState::Gone {
            path: Default::default(),
        }
    }
    fn names(&self) -> Arc<KnownNames> {
        Arc::default()
    }
}

const CORE: &str = "graft.core";
const MEDIA: &str = "graft.media";

/// The loader of a kind of file: plugin, node and output.
fn loader(kind: FileKind) -> Option<(&'static str, &'static str, &'static str)> {
    match kind {
        FileKind::Picture => Some((CORE, "LoadImage", "image")),
        FileKind::Video => Some((MEDIA, "LoadVideoClip", "video")),
        FileKind::Sound => Some((MEDIA, "LoadAudioClip", "audio")),
        FileKind::Text | FileKind::Other => None,
    }
}

fn port(name: &str) -> PortName {
    PortName::new(name)
}

/// `<plugin>/<id>`, or `<id>` of the plugin `own`: the newest installed 1.x.
fn node_type(cx: &Ctx<'_>, own: &PluginName, name: &str) -> Option<(PluginName, Arc<NodeSpec>)> {
    let (plugin, id) = match name.split_once('/') {
        Some((p, id)) => (PluginName::new(p), id),
        None => (own.clone(), name),
    };
    let ty = NodeTypeRef::Plugin {
        plugin: plugin.clone(),
        version: NodeVersion { major: 1, minor: 0 },
        name: id.to_owned(),
    };
    Some((plugin, resolve_spec(cx.specs, &ty)?))
}

/// Adds a node beside the one it is for: `n_pos/asset_1`. What goes wrong in it is reported there.
fn add(
    cx: &Ctx<'_>,
    flat: &mut Flat,
    beside: Idx,
    (own, name): (&PluginName, &str),
    inputs: impl IntoIterator<Item = (PortName, FIn)>,
) -> Result<Idx, String> {
    let (plugin, spec) = node_type(cx, own, name)
        .ok_or_else(|| format!("the node {name} it needs is not installed"))?;
    let at = flat.nodes[beside].path.clone();
    let path = (1..)
        .map(|n| NodePath(format!("{at}/asset_{n}")))
        .find(|p| flat.nodes.iter().all(|n| n.path != *p))
        .expect("numbers do not run out");
    let origin = Origin {
        exact: false,
        ..flat.nodes[beside].origin.clone()
    };
    flat.nodes.push(FNode {
        path,
        ty: graft_graph::migrate::spec_ref(&plugin, &spec),
        plugin,
        spec,
        inputs: inputs.into_iter().collect(),
        mode: NodeMode::Active,
        props: BTreeMap::new(),
        origin,
        flow: None,
        hidden: BTreeMap::new(),
        alive: true,
    });
    Ok(flat.nodes.len() - 1)
}

/// The output of a loader of this file: one that is there already, or a new one.
fn load(cx: &Ctx<'_>, flat: &mut Flat, beside: Idx, file: &find::FoundFile) -> Result<FIn, String> {
    let (plugin, name, out) = loader(file.kind).ok_or("it cannot be loaded")?;
    let path = file.path.as_ref().map_err(|p| p.message.clone())?;
    let value = FIn::Const(json!({"path": path.to_string_lossy()}));
    let there = flat.nodes.iter().position(|n| {
        n.alive
            && n.plugin.as_str() == plugin
            && n.spec.id == name
            && n.inputs.len() == 1
            && n.inputs.get(&port("file")) == Some(&value)
    });
    let i = match there {
        Some(i) => i,
        None => add(
            cx,
            flat,
            beside,
            (&PluginName::new(plugin), name),
            [(port("file"), value)],
        )?,
    };
    Ok(FIn::Link(i, port(out)))
}

/// The file behind a wire that comes straight from a loader.
fn loaded_file(cx: &Ctx<'_>, flat: &Flat, v: &FIn) -> Option<(std::path::PathBuf, Sha256)> {
    let FIn::Link(i, _) = flat.chase(v) else {
        return None;
    };
    let node = &flat.nodes[i];
    // Encoded, sized or cropped on the way, it is still that file.
    let changes = node.spec.id == "VAEEncode"
        || matches!(
            node.spec.category.as_str(),
            "image/transform" | "conditioning/image"
        );
    if changes {
        return loaded_file(cx, flat, node.inputs.get(&port("image"))?);
    }
    let ours = [FileKind::Picture, FileKind::Video, FileKind::Sound]
        .into_iter()
        .filter_map(loader)
        .any(|(plugin, name, _)| node.plugin.as_str() == plugin && node.spec.id == name);
    if !ours {
        return None;
    }
    let file: FileRef = serde_json::from_value(flat.constant(i, &port("file"))?.clone()).ok()?;
    let sha = cx.opts.files.hash_of(&file).ok()?;
    Some((cx.opts.files.path_of(&file), sha))
}

/// The output of a small node that goes on in the place of its input `port`: the one of the same type.
fn output_like(spec: &NodeSpec, port: &PortName) -> Option<PortName> {
    let ty = &spec.input_port(port)?.ty;
    spec.outputs
        .iter()
        .find(|o| o.ty == *ty)
        .map(|o| o.name.clone())
}

fn is_conditioning(ty: &TypeExpr) -> bool {
    match ty {
        TypeExpr::Concrete(Type::Conditioning(_)) => true,
        TypeExpr::ArchVar { ctor, .. } => *ctor == ArchCtor::Conditioning,
        _ => false,
    }
}

/// The conditioning output of an encoder or of a node that changes one.
fn conditioning_out(spec: &NodeSpec) -> Option<PortName> {
    let out = spec.outputs.iter().find(|o| is_conditioning(&o.ty));
    out.map(|o| o.name.clone())
}

/// What the conditioning of a node runs into, near ones first: the node and the input it comes in at.
fn downstream(flat: &Flat, from: Idx) -> Vec<(Idx, PortName)> {
    let consumers = flat.consumers();
    let mut out: Vec<(Idx, PortName)> = Vec::new();
    let mut queue = std::collections::VecDeque::from([from]);
    while let Some(i) = queue.pop_front() {
        for (c, port, source) in &consumers[i] {
            let gives = flat.nodes[i]
                .spec
                .outputs
                .iter()
                .find(|o| o.name == *source);
            if !gives.is_some_and(|o| is_conditioning(&o.ty))
                || out.iter().any(|(n, p)| n == c && p == port)
            {
                continue;
            }
            if out.iter().all(|(n, _)| n != c) {
                queue.push_back(*c);
            }
            out.push((*c, port.clone()));
        }
    }
    out
}

fn is_set(node: &FNode, port: &PortName) -> bool {
    node.inputs
        .get(port)
        .is_some_and(|v| !matches!(v, FIn::Const(Value::Null)))
}

/// `@mira, @tom and @harbour`.
fn listed(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [most @ .., last] => format!("{} and {last}", most.join(", ")),
    }
}

fn plural(kind: FileKind, n: usize) -> String {
    let what = match kind {
        FileKind::Other => "file",
        kind => kind.as_str(),
    };
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}
