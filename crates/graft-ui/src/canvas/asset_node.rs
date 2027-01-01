//! The Asset node on its card: the picture of what it gives, what the asset is, a list for each kind of which it has several,
//! and sockets only for what it has. And the socket that takes a whole asset, on any node.

use gpui_kit::{Bounds, SharedString, point, size};
use graft_graph::assets::{AssetTable, NODE_NAME, entry};
use graft_graph::{GraphDoc, Node, NodeAsset};
use graft_tokens::{self as tk, Size, Space, TypeRole};
use graft_types::asset_names::name_key;
use graft_types::{Asset, AssetBinding, AssetKind, FileKind, PortName, Type};
use std::path::Path;
use std::rc::Rc;

use super::controls::NameAct;
use super::model::{CanvasNode, InputRow, PortSpec, Value, WidgetKind};
use super::names::{Face, Way};
use crate::assets_tab::words;

/// The outputs and lists of a kind of file; none: any file.
const KINDS: [(&str, Option<FileKind>); 5] =
    [("picture", Some(FileKind::Picture)), ("video", Some(FileKind::Video)), ("sound", Some(FileKind::Sound)), ("text", Some(FileKind::Text)), ("file", None)];

/// What an Asset node shows of its asset.
#[derive(Clone, Debug, PartialEq)]
pub struct AssetView {
    pub name: SharedString,
    pub id: graft_types::AssetId,
    pub kind: AssetKind,
    pub version: u32,
    pub files: usize,
    /// "3 pictures and a voice".
    pub holds: SharedString,
    /// The file it gives, with its label.
    pub face: Option<(Face, SharedString)>,
    pub newer: Option<u32>,
    pub now_called: Option<SharedString>,
    /// It is not on this PC.
    pub missing: bool,
    /// The workflow brought its files along.
    pub brought: bool,
    /// Another thing that stops the run.
    pub problem: Option<SharedString>,
}

/// A part of the control.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Picture,
    /// The button on the picture that chooses another asset.
    Swap,
    About,
    Press(Way),
}

impl Part {
    pub fn act(&self) -> Option<NameAct> {
        match self {
            Part::Swap => Some(NameAct::Own(Way::Choose)),
            Part::Press(way) => Some(NameAct::Own(way.clone())),
            _ => None,
        }
    }
}

impl AssetView {
    fn new(name: &str, binding: &AssetBinding, picture: &str, folder: Option<&Path>) -> Self {
        let of = |f: &graft_types::BoundFile| (Face::of(f, folder), f.label.clone().into());
        let chosen = binding.files.iter().find(|f| f.kind == FileKind::Picture && f.label == picture);
        let first = binding.files.iter().find(|f| f.kind == FileKind::Picture).or(binding.files.first());
        Self {
            name: name.to_owned().into(),
            id: binding.id.clone(),
            kind: binding.kind,
            version: binding.version,
            files: binding.files.len(),
            holds: sentence(binding, false).into(),
            face: chosen.or(first).map(of),
            newer: None,
            now_called: None,
            missing: false,
            brought: false,
            problem: None,
        }
    }

    /// With what the library says of it: a node that no output needs is in no report.
    pub fn looked_up(&self, asset: Option<&Asset>, own_files: bool) -> Self {
        let version = asset.and_then(|a| a.version_no(self.version));
        Self {
            newer: asset.map(|a| a.current).filter(|n| *n > self.version),
            now_called: asset.filter(|a| name_key(&a.name) != name_key(&self.name)).map(|a| a.name.clone().into()),
            missing: version.is_none() && !own_files,
            brought: version.is_none() && own_files,
            ..self.clone()
        }
    }

    /// With what the engine says of the node.
    pub fn told(&self, said: &NodeAsset) -> Self {
        let stop = said.notes.iter().find(|n| n.stops);
        Self {
            newer: said.asset.newer,
            now_called: said.asset.now_called.clone().map(Into::into),
            missing: stop.is_some_and(|n| n.code == "asset.missing"),
            brought: said.asset.from_workflow,
            problem: stop.filter(|n| n.code != "asset.missing").map(|n| n.message.clone().into()),
            ..self.clone()
        }
    }

    /// "Character · 4 files · version 3".
    pub fn about(&self) -> String {
        if let Some(problem) = &self.problem {
            return problem.to_string();
        }
        let version = match self.newer {
            Some(newest) => format!("version {} of {newest}", self.version),
            None => format!("version {}", self.version),
        };
        let from = if self.brought { " · from this workflow" } else { "" };
        format!("{} · {} · {version}{from}", words::kind(self.kind), words::files(self.files))
    }

    /// "Character, 3 pictures and a voice, version 3".
    pub fn lost(&self) -> String {
        format!("{}, {}, version {}", words::kind(self.kind), self.holds, self.version)
    }

    fn ways(&self) -> Vec<Way> {
        if self.missing {
            return vec![Way::Import, Way::Choose];
        }
        let called = self.now_called.clone().filter(|_| !self.brought).map(Way::NewName);
        let keep = self.brought.then_some(Way::Keep);
        keep.into_iter().chain(called).chain(self.newer.map(Way::Version)).collect()
    }
}

/// "3 pictures and a voice"; `sent`: only what a model takes.
fn sentence(binding: &AssetBinding, sent: bool) -> String {
    let count = |kind: FileKind| binding.files.iter().filter(|f| f.kind == kind).count();
    let voice = |f: &&graft_types::BoundFile| f.kind == FileKind::Sound && f.label.starts_with("voice");
    let sound = if binding.files.iter().any(|f| voice(&f)) { "voice" } else { "sound" };
    let all = [(FileKind::Picture, "picture"), (FileKind::Video, "video"), (FileKind::Sound, sound), (FileKind::Text, "text"), (FileKind::Other, "file")];
    let part = |(kind, word): (FileKind, &str)| match count(kind) {
        0 => None,
        _ if sent && matches!(kind, FileKind::Text | FileKind::Other) => None,
        1 => Some(format!("a {word}")),
        n => Some(format!("{n} {word}s")),
    };
    let parts: Vec<String> = all.into_iter().filter_map(part).collect();
    match parts.split_last() {
        None => "no files".into(),
        Some((one, [])) => one.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
    }
}

/// Whether a port takes or gives a whole asset.
fn is_whole(ty: Option<&Type>) -> bool {
    ty.is_some_and(|t| t.to_string() == format!("Opaque<{}>", graft_types::WHOLE_ASSET_KIND))
}

/// The control of an unwired socket for a whole asset: it chooses one.
pub fn socket_widget(ty: Option<&Type>) -> Option<WidgetKind> {
    is_whole(ty).then_some(WidgetKind::Asset { view: None })
}

/// Makes the card of the Asset node `node` from its asset. `used`: outputs with a wire, which stay.
/// `folder`: where the workflow is.
pub fn shape(view: &mut CanvasNode, node: &Node, doc: &GraphDoc, used: &[PortName], folder: Option<&Path>) {
    let text = |view: &CanvasNode, port: &str| match view.inputs.iter().find(|r| r.port.name.as_ref() == port).map(|r| &r.value) {
        Some(Value::Text(t)) => t.trim().trim_start_matches('@').to_owned(),
        _ => String::new(),
    };
    let name = text(view, NODE_NAME);
    let found = entry(&doc.assets, &name);
    let binding = found.map(|(_, b)| b);
    let shown = found.map(|(name, b)| Rc::new(AssetView::new(name, b, &text(view, "picture"), folder)));
    if node.title.is_none() {
        view.title = match name.is_empty() {
            true => "Asset".into(),
            false => format!("@{}", found.map_or(name.as_str(), |(n, _)| n)).into(),
        };
    }
    view.category = "Asset".into();
    view.outputs_last = true;
    let has = |kind: Option<FileKind>| binding.is_some_and(|b| b.files.iter().any(|f| f.kind == kind.unwrap_or(FileKind::Other)));
    let there = |p: &PortSpec| {
        let kind = KINDS.iter().find(|(name, _)| *name == p.name.as_ref());
        kind.is_none_or(|(_, kind)| has(*kind)) || used.iter().any(|u| u.as_str() == p.name.as_ref())
    };
    view.outputs.retain(there);
    view.outputs.sort_by_key(|p| p.name.as_ref() != "asset");
    let file_out = view.outputs.iter().any(|p| p.name.as_ref() == "file");
    let mut rows = Vec::new();
    for mut row in std::mem::take(&mut view.inputs) {
        row.bare = true;
        row.changed = false;
        if row.port.name.as_ref() == NODE_NAME {
            row.widget = Some(WidgetKind::Asset { view: shown.clone() });
            row.value = Value::Text(found.map_or(name.clone(), |(n, _)| n.clone()).into());
            rows.push(row);
            continue;
        }
        let Some((_, kind)) = KINDS.iter().find(|(name, _)| *name == row.port.name.as_ref()) else { continue };
        let files = binding.map(|b| b.files.as_slice()).unwrap_or_default().iter();
        let labels: Vec<SharedString> = files.filter(|f| kind.is_none_or(|k| f.kind == k)).map(|f| f.label.clone().into()).collect();
        let now = match &row.value {
            Value::Text(t) => t.clone(),
            _ => SharedString::default(),
        };
        let place = if now.is_empty() { Some(0) } else { labels.iter().position(|l| *l == now) };
        // One of a kind needs no choice, unless what was chosen is not there any more.
        let asks = labels.len() > 1 || place.is_none();
        if !asks || (kind.is_none() && !file_out) {
            continue;
        }
        row.value = place.map_or(Value::Text(now), Value::Choice);
        row.widget = Some(WidgetKind::Select { options: labels.into() });
        rows.push(row);
    }
    view.inputs = rows;
}

/// What a wired socket for a whole asset sends on: "Sends 3 pictures and a voice".
pub fn sends(row: &InputRow, from: &CanvasNode, table: &AssetTable) -> Option<SharedString> {
    if !is_whole(row.port.ty.as_ref()) {
        return None;
    }
    let source = from.inputs.iter().find_map(|r| match &r.widget {
        Some(WidgetKind::Asset { view: Some(view) }) => Some(view.name.clone()),
        _ => None,
    })?;
    let (_, binding) = entry(table, &source)?;
    Some(format!("Sends {}", sentence(binding, true)).into())
}

/// Places the parts of the control in `width`; and the height they take.
pub fn layout(view: Option<&AssetView>, width: f32) -> (Vec<(Part, Bounds<f32>)>, f32) {
    let (gap, press) = (tk::space(Space::S), tk::size(Size::Control));
    let mut out = Vec::new();
    let mut y = 0.0;
    let mut put = |part: Part, high: f32, y: &mut f32| {
        out.push((part, Bounds { origin: point(0.0, *y), size: size(width, high) }));
        *y += high + gap;
    };
    let Some(view) = view else {
        put(Part::Press(Way::Choose), press, &mut y);
        return (out, y - gap);
    };
    let picture = if view.missing { tk::canvas::ASSET_LOST_HEIGHT } else { width * tk::canvas::ASSET_PICTURE_ASPECT };
    put(Part::Picture, picture, &mut y);
    if !view.missing {
        put(Part::About, tk::font(TypeRole::UiSmall).line_height, &mut y);
    }
    for way in view.ways() {
        put(Part::Press(way), press, &mut y);
    }
    if !view.missing {
        let inset = tk::space(Space::Xs) * 1.5;
        let at = point(width - press - inset, picture - press - inset);
        out.push((Part::Swap, Bounds { origin: at, size: size(press, press) }));
    }
    (out, y - gap)
}

#[cfg(test)]
#[path = "asset_node_tests.rs"]
mod tests;
