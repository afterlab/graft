//! The canvas view-model: what the canvas draws, in graph units, projected from one scope of the
//! core session's document (`project`). It is rebuilt from the snapshot after every edit and never
//! owns graph semantics; transient gesture state (a drag's offset) is applied to a copy and thrown
//! away on release or Escape.

use gpui_kit::*;
use graft_tokens::{SocketRole, SocketShape};
use std::rc::Rc;

use crate::numeric;

/// What a node shows in its media slot under the rows (contract control-media.md §6, §10): the
/// files its outputs produced (an output node), two of its outputs against each other (a compare
/// view), or the file a loader input points at.
#[derive(Clone, Debug, PartialEq)]
pub enum MediaSpec {
    /// An output node: one viewer for the files of its latest run.
    Output,
    /// `NodeSpec.view = Compare`: the ports holding sides A and B, image, video or audio, and the input
    /// that holds the mode with its value now.
    Compare { a: SharedString, b: SharedString, video: bool, audio: bool, mode_input: Option<SharedString>, mode: Option<SharedString> },
    /// A `video`, `audio` or `text_file` widget: the input's index, the family and the extensions;
    /// `range`: the start and end inputs a `time_range` hint ties to this audio input.
    Loader { input: usize, kind: FileKind, extensions: Rc<[String]>, range: Option<(usize, usize)> },
    /// `NodeSpec.view = AudioRange`: the sound of output `source` with a region kept in the inputs
    /// `start` and `end` (row indices).
    AudioRange { source: SharedString, start: usize, end: usize },
    /// `NodeView::Stems`: the sounds of these output ports as lanes with solo, mute and gain.
    Stems { sources: Vec<SharedString> },
    /// A node without any of these that streams while it runs (`ctx.stream`): what it streamed, until the next run.
    Live,
}

/// One socket: its name, the palette role and shape of its type, and whether it is optional.
#[derive(Clone, Debug)]
pub struct PortSpec {
    /// The port id (files, API, edits).
    pub name: SharedString,
    /// What the card shows: the manifest label, else the id as words.
    pub label: SharedString,
    pub role: SocketRole,
    pub shape: SocketShape,
    pub optional: bool,
    /// The socket's type once its variables are bound (palette filters on wire drops).
    pub ty: Option<graft_types::Type>,
    pub edit: RowEdit,
}

/// What a row offers besides its value and its socket.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum RowEdit {
    #[default]
    None,
    /// A part of a list input; it can be removed while the list is longer than its minimum.
    Part { removable: bool },
    /// A socket of the open subgraph, on its inputs or outputs card: renamed, moved and removed there.
    Socket,
    /// The "+" row that ends a list, with its text: a click or a dropped wire adds the next part or socket.
    Add(SharedString),
}

impl PortSpec {
    /// The text of a "+" row.
    pub fn adds(&self) -> Option<&SharedString> {
        match &self.edit {
            RowEdit::Add(text) => Some(text),
            _ => None,
        }
    }

    /// Whether the row shows a remove button while it is hovered.
    pub fn removable(&self) -> bool {
        matches!(self.edit, RowEdit::Part { removable: true } | RowEdit::Socket)
    }
}

/// The largest seed value: seeds are unsigned 53-bit integers (`types.md`, `Seed`).
pub const SEED_MAX: i64 = (1 << 53) - 1;

/// What a file input holds, which decides its inline preview and the dialog filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    Any,
    Image,
    Video,
    Audio,
    Text,
    /// A vector drawing (`image/svg+xml`): its own preview.
    Svg,
    /// A saved material (`material.json`): its own preview.
    Material,
}

impl FileKind {
    /// The kind a MIME type (`image/png`, `video/*`) or a file extension implies.
    pub fn of_mime(mime: &str) -> Self {
        if mime == crate::media::svg::MIME {
            return FileKind::Svg;
        }
        if mime == crate::media::material::MIME {
            return FileKind::Material;
        }
        match mime.split('/').next().unwrap_or_default() {
            "image" => FileKind::Image,
            "video" => FileKind::Video,
            "audio" => FileKind::Audio,
            "text" => FileKind::Text,
            _ => FileKind::Any,
        }
    }

    pub fn of_extensions(extensions: &[String]) -> Self {
        let is = |set: &[&str]| extensions.iter().any(|e| set.contains(&e.trim_start_matches('.').to_ascii_lowercase().as_str()));
        if is(&["png", "jpg", "jpeg", "webp", "bmp", "gif", "tiff"]) {
            FileKind::Image
        } else if is(&["svg"]) {
            FileKind::Svg
        } else if is(&["mp4", "mov", "mkv", "webm", "avi"]) {
            FileKind::Video
        } else if is(&["wav", "mp3", "flac", "ogg", "m4a"]) {
            FileKind::Audio
        } else if is(&["txt", "md", "json", "csv", "srt"]) {
            FileKind::Text
        } else {
            FileKind::Any
        }
    }
}

/// The widget an input shows while it is not linked.
#[derive(Clone, Debug)]
pub enum WidgetKind {
    /// `min` and `max` are the track's ends; `limits` are what the input accepts (infinite where it sets none).
    Slider { min: f64, max: f64, step: f64, limits: (f64, f64) },
    Number { min: f64, max: f64, step: f64, integer: bool },
    Toggle,
    Select { options: Rc<[SharedString]> },
    Seed,
    /// Plain text; `multiline`: the input declares several lines. A text with line breaks or tabs shows
    /// several lines either way (`controls::tall_text`).
    Text { multiline: bool },
    /// A multi-line, auto-growing text area with prompt weight highlighting.
    Prompt,
    /// `#RRGGBB` (or `#RRGGBBAA`): a swatch and a hex field.
    Color,
    /// A file path: a field, a browse button, drop, and an inline preview for images.
    File { kind: FileKind, extensions: Rc<[String]> },
    /// The folder a save node writes into: a path field and a button that opens the folder dialog. `usual`: the
    /// folder an empty field stands for, shown in its place.
    Folder { usual: SharedString },
    /// Launches the mask painter on the image the node's `image_port` input holds.
    Mask { image_port: Option<SharedString> },
    /// Control points on a plot; `rgb` adds the three colour channels to the master curve.
    Curve { rgb: bool },
    /// OpenPose keypoint JSON, edited in the pose editor over the image the node's `image_port` input holds.
    Pose { image_port: Option<SharedString> },
    /// Boxes (`x0,y0,x1,y1; …` in 0..1) drawn over the image `image_port` holds; `single` keeps one.
    Bbox { image_port: Option<SharedString>, single: bool },
    /// Points (`x,y; …` in 0..1) clicked on the image `image_port` holds.
    Points { image_port: Option<SharedString> },
    /// The `x` of a crop rectangle (with the node's `y`, `width`, `height`) drawn over the image
    /// `image_port` holds; `min`/`max`/`step` are `x`'s own bounds.
    Crop { image_port: Option<SharedString>, min: f64, max: f64, step: f64 },
    /// A model reference: a trigger that opens the model picker for this kind of model file (or, with
    /// `folder`, of model folder: a `ModelDir<kind>` input).
    /// `archs`: the input takes only files of these architectures (the picker lists only those); empty: any.
    Model { kind: SharedString, folder: bool, archs: Vec<SharedString> },
    /// ABC notation: the lead sheet over the editable text, with a sine audition.
    Abc,
    /// Song lyrics: section tags highlighted and checked, an outline, insert-section, counts against limits.
    Lyrics { max_chars: Option<u32>, max_tokens: Option<u32> },
    /// A music caption form whose value is the composed caption text.
    Caption,
    /// The name of a saved variable (Preferences > Variables): a field, a list of the saved names with whether each is a
    /// secret, and the way to add one that is not saved yet.
    Variable,
    /// An asset of the library. `view`: what an Asset node shows of it; none: nothing is chosen, or a socket that takes one.
    Asset { view: Option<Rc<super::asset_node::AssetView>> },
    /// HTTP request's fields: the rows as JSON text, shown as a summary with the button that opens the rows editor.
    Fields,
    /// Rows the user adds, removes and reorders (`controls::repeat_rows`); the value is the JSON
    /// array text. `list`: the port is a `List<ModelFile<kind>>` (one model reference per row);
    /// `files`: the input kept equal to the rows' model references; `tags_from`: the prompt input
    /// whose `<lora:…>` tags add rows.
    Rows { columns: Rc<[super::controls::repeat_rows::Col]>, list: bool, files: Option<SharedString>, tags_from: Option<SharedString> },
}

impl WidgetKind {
    #[cfg(feature = "dev")]
    pub fn name(&self) -> &'static str {
        match self {
            WidgetKind::Slider { .. } => "slider",
            WidgetKind::Number { .. } => "number",
            WidgetKind::Toggle => "toggle",
            WidgetKind::Select { .. } => "select",
            WidgetKind::Seed => "seed",
            WidgetKind::Text { .. } => "text",
            WidgetKind::Prompt => "prompt",
            WidgetKind::Color => "color",
            WidgetKind::File { .. } => "file",
            WidgetKind::Folder { .. } => "folder",
            WidgetKind::Mask { .. } => "mask",
            WidgetKind::Curve { .. } => "curve",
            WidgetKind::Pose { .. } => "pose",
            WidgetKind::Bbox { .. } => "bbox",
            WidgetKind::Points { .. } => "points",
            WidgetKind::Crop { .. } => "crop",
            WidgetKind::Model { .. } => "model",
            WidgetKind::Abc => "abc",
            WidgetKind::Lyrics { .. } => "lyrics",
            WidgetKind::Caption => "caption",
            WidgetKind::Rows { .. } => "rows",
            WidgetKind::Variable => "variable",
            WidgetKind::Asset { .. } => "asset",
            WidgetKind::Fields => "fields",
        }
    }
}

/// How a seed input picks its value each run (the document's `mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeedMode {
    #[default]
    Fixed,
    Random,
    Increment,
}

impl SeedMode {
    pub const ALL: [SeedMode; 3] = [SeedMode::Fixed, SeedMode::Random, SeedMode::Increment];

    /// The mode's name in the document.
    pub fn id(self) -> &'static str {
        match self {
            SeedMode::Fixed => "fixed",
            SeedMode::Random => "random",
            SeedMode::Increment => "increment",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SeedMode::Fixed => "Fixed",
            SeedMode::Random => "Random",
            SeedMode::Increment => "Increment",
        }
    }

    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.id() == id)
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|m| *m == self).unwrap_or(0)
    }
}

/// A constant input value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Float(f64),
    Int(i64),
    Bool(bool),
    Choice(usize),
    Text(SharedString),
}

impl Value {
    /// The value as the canvas prints it (painted LOD, value cells, probe log).
    pub fn display(&self, kind: Option<&WidgetKind>) -> SharedString {
        match (self, kind) {
            (Value::Float(v), Some(WidgetKind::Slider { step, .. })) => numeric::shown(*v, *step).into(),
            (Value::Float(v), Some(WidgetKind::Number { step, .. })) => numeric::exact(*v, *step).into(),
            (Value::Float(v), _) => format!("{v:.2}").into(),
            (Value::Int(v), _) => v.to_string().into(),
            (Value::Bool(v), _) => if *v { "on" } else { "off" }.into(),
            (Value::Choice(i), Some(WidgetKind::Select { options })) => options.get(*i).cloned().unwrap_or_default(),
            (Value::Choice(i), _) => i.to_string().into(),
            (Value::Text(s), Some(WidgetKind::Select { .. })) if s.is_empty() => "Choose…".into(),
            (Value::Text(s), Some(WidgetKind::Select { .. })) => format!("{s} (not an option)").into(),
            (Value::Text(s), Some(WidgetKind::Rows { columns, list, .. })) => super::controls::repeat_rows::summary(s, *list, columns),
            (Value::Text(s), _) => s.clone(),
        }
    }

    /// The seed this row shows, to the last digit (a float is exact only below 2^53).
    pub fn as_seed(&self) -> u64 {
        match self {
            Value::Int(v) => (*v).max(0) as u64,
            other => other.as_f64().clamp(0.0, SEED_MAX as f64) as u64,
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Value::Float(v) => *v,
            Value::Int(v) => *v as f64,
            Value::Bool(v) => f64::from(u8::from(*v)),
            Value::Choice(i) => *i as f64,
            Value::Text(s) => s.parse().unwrap_or_default(),
        }
    }
}

/// A float widget's bounds with `lo <= hi`, so `f64::clamp` never panics: an unreadable (NaN)
/// bound is open, and a maximum below the minimum pins the widget to its minimum (`int_range` in
/// `controls` does the same for whole numbers). `plugin-manifest.md` promises no ordering.
pub fn float_range(min: f64, max: f64) -> (f64, f64) {
    let lo = if min.is_nan() { f64::MIN } else { min };
    let hi = if max.is_nan() { f64::MAX } else { max };
    (lo, hi.max(lo))
}

/// Where a value sits on a slider's track, 0..=1 (0 when the bounds leave no travel).
pub fn slider_frac(value: f64, min: f64, max: f64) -> f32 {
    let (lo, hi) = float_range(min, max);
    let frac = (value - lo) / (hi - lo);
    if frac.is_finite() { frac.clamp(0.0, 1.0) as f32 } else { 0.0 }
}

/// The slider value at track position `frac` (0..=1), snapped to the step and kept in bounds.
pub fn slider_value(frac: f32, min: f64, max: f64, step: f64) -> f64 {
    let (lo, hi) = float_range(min, max);
    let span = hi - lo;
    let v = if span.is_finite() { lo + f64::from(frac.clamp(0.0, 1.0)) * span } else { lo.max(0.0).min(hi) };
    numeric::snap(v, step).clamp(lo, hi)
}

#[derive(Clone, Debug)]
pub struct InputRow {
    pub port: PortSpec,
    pub widget: Option<WidgetKind>,
    pub value: Value,
    /// Folded under "Advanced" until the node's fold is opened (a linked input always shows).
    pub advanced: bool,
    /// A link feeds this input (filled from the wires): the row shows where it comes from.
    pub linked: bool,
    /// "Node title · port" of the producer, for a linked input.
    pub source: Option<SharedString>,
    /// A short note beside a model trigger (the architecture), when the value names a model.
    pub badge: Option<SharedString>,
    /// The constant differs from the manifest default (an unlinked widget input): the row shows a
    /// changed marker and offers Reset.
    pub changed: bool,
    /// A seed row's mode (`Fixed` for every other row).
    pub seed_mode: SeedMode,
    /// A required input with no value or link: its socket carries the missing ring.
    pub missing: bool,
    /// A model input whose file is not installed: the trigger reads "not found" in muted ink.
    pub unavailable: bool,
    /// What an open slot waits for ("needs Qwen3-VL-8B text encoder"), shown instead of its pattern.
    pub needs: Option<SharedString>,
    /// The model it misses is being downloaded.
    pub coming: bool,
    /// A flow node's body prop (`then`, `else`, `body`) shown as a select of the document's subgraphs:
    /// no socket, and a pick sets the prop. Holds the subgraph id of each option ("" for None).
    pub body: Option<Rc<[SharedString]>>,
    /// A part of a list that nothing was typed into or wired to.
    pub empty: bool,
    /// A row that is there because the list grew past its minimum: the "+" row and the parts after the first ones.
    pub grown: bool,
    /// A select whose options read differently from the text a pick writes (a Get's name picker lists
    /// "name · Type"): the text written for each option.
    pub picks: Option<Rc<[SharedString]>>,
    /// An "@name" in this text means an asset: the list opens there and names are coloured.
    pub names: bool,
    /// It has no socket: the lists of an Asset node.
    pub bare: bool,
    /// A line under the label of a wired input: "Sends 3 pictures and a voice".
    pub note: Option<SharedString>,
    /// The chips under it, one for each name in the text.
    pub named: Option<Rc<super::names::Names>>,
}

impl InputRow {
    /// What an open model slot says in place of its value: "needs ...", and "getting ..." while it is downloaded.
    pub fn waits(&self) -> Option<SharedString> {
        let needs = self.needs.clone()?;
        match (self.coming, needs.strip_prefix("needs ")) {
            (true, Some(what)) => Some(format!("getting {what}").into()),
            _ => Some(needs),
        }
    }

    /// The names in its text that something is wrong with.
    pub fn wrong_names(&self) -> Vec<SharedString> {
        self.named.as_ref().map(|n| n.wrong()).unwrap_or_default()
    }

    pub fn new(port: PortSpec, widget: Option<WidgetKind>, value: Value) -> Self {
        Self { port, widget, value, advanced: false, linked: false, source: None, badge: None, changed: false, seed_mode: SeedMode::Fixed, missing: false, unavailable: false, needs: None, coming: false, body: None, empty: false, grown: false, picks: None, names: false, bare: false, note: None, named: None }
    }
}

/// What an issue is, which decides how a node shows it. No issue ever puts a band on the card: editing
/// stays calm, and a Run that needs the node is refused with one status line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IssueKind {
    /// A validation problem: the message in the hover card, its one-click fix there and in the node menu.
    #[default]
    Validation,
    /// A required input with no value or link: only a calm ring on its socket and a line in the hover
    /// cards. It never blocks editing; a Run that needs the node is refused with one status line.
    Missing,
    /// The node failed in the last run: its border and tag say so, the message is in the hover card.
    Runtime,
    /// The node warned when it last ran (a setting had no effect): a small mark at the right end of its title
    /// band, the message in the hover card.
    Warned,
    /// Something the node needs is not here (a model file, a plugin's node type): a calm marker (a muted
    /// node, a note on the model input), the actions (Download, Locate, Install) in its hover card and in
    /// the status line when Run is blocked. Never a band.
    Unavailable,
}

/// An error or warning the document's validation (or the last run) reports for a node or one of its inputs.
#[derive(Clone, Debug)]
pub struct Issue {
    pub error: bool,
    pub message: SharedString,
    pub port: Option<SharedString>,
    /// The one-click fix: its label and the transaction it applies.
    pub fix: Option<(SharedString, Rc<graft_graph::Transaction>)>,
    pub kind: IssueKind,
    /// "Locate": the input holds a file or a model that cannot be found.
    pub locate: Option<Locate>,
    /// "Download": the missing model is one a plugin declares (plugin name, model id).
    pub download: Option<(SharedString, SharedString)>,
    /// "Install": the node's type belongs to a plugin that is not installed.
    pub install: bool,
}

/// What a Locate action does for a missing input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Locate {
    /// Pick the file again in the file dialog.
    File,
    /// Pick an installed model in the model picker.
    Model,
}

#[derive(Clone, Debug, Default)]
pub struct CanvasNode {
    pub id: SharedString,
    pub title: SharedString,
    /// The subgraph this node calls (a group), opened as a tab.
    pub call: Option<SharedString>,
    /// Muted nodes (and nodes whose type is not installed) are drawn dimmed.
    pub dimmed: bool,
    /// Bypassed nodes pass their inputs through: a label-colour tint on the header.
    pub bypassed: bool,
    /// Collapsed: only the title band shows; every socket sits on it.
    pub collapsed: bool,
    /// Node colour: a label colour 1..=8 tinting the title band and body.
    pub label: Option<u8>,
    /// Locked (pinned): the node refuses moves and deletes and shows a lock glyph.
    pub locked: bool,
    /// Top-left corner in graph units.
    pub pos: Point<f32>,
    pub width: f32,
    /// The height saved in the layout for a node sized by hand; only nodes that resize in height
    /// (`rows::resizes_height`: a media slot or an inline image preview) keep one. The card is never
    /// shorter than its content.
    pub height: Option<f32>,
    pub outputs: Vec<PortSpec>,
    pub inputs: Vec<InputRow>,
    /// The outputs stand under the inputs (an Asset node, which is mostly its picture).
    pub outputs_last: bool,
    /// The node type's category from its manifest, shown muted at the right of the header.
    pub category: SharedString,
    /// The node type's description, shown in the hover card.
    pub summary: SharedString,
    pub issues: Vec<Issue>,
    /// The "Advanced" fold is open.
    pub fold_open: bool,
    /// What the media slot shows (none: the node has no slot).
    pub media: Option<MediaSpec>,
    /// Height of the media slot's content in graph units, from the slot's `preferred_height` (0 while
    /// it has nothing to show); the canvas view sets it, `rows::compute` places it.
    pub media_height: f32,
    /// Height of the run preview a node without a media slot shows under its rows (the Sampler's live and
    /// final latent), graph units; 0 for none. The canvas view sets it from the run log, `rows::compute` places it.
    pub preview: f32,
    /// What the media slot needs besides its picture (loader row, captions, transport, compare rows),
    /// from the slot; a hand-set height keeps room for it and `NodePreviewMin`.
    pub media_overhead: f32,
    /// How far `clearance::keep_clear` pushed the node down from its saved position (graph units,
    /// already in `pos`): a grown media slot above it would otherwise cover it.
    pub shift: f32,
    /// Row positions, from `rows::compute` (never set by hand: `CanvasGraph::new` fills it).
    pub slots: super::rows::Slots,
}

impl CanvasNode {
    /// The port of a row of the card.
    pub fn port(&self, side: Side, index: usize) -> Option<&PortSpec> {
        match side {
            Side::Input => self.inputs.get(index).map(|r| &r.port),
            Side::Output => self.outputs.get(index),
        }
    }

    /// The rows of the card, outputs first, as they are laid out.
    pub fn ports(&self) -> impl Iterator<Item = (Side, usize, &PortSpec)> {
        let outputs = self.outputs.iter().enumerate().map(|(i, p)| (Side::Output, i, p));
        outputs.chain(self.inputs.iter().enumerate().map(|(i, r)| (Side::Input, i, &r.port)))
    }

    /// The node's type is not installed (its plugin is missing): drawn muted with a marker.
    pub fn unavailable(&self) -> bool {
        self.issues.iter().any(|i| i.kind == IssueKind::Unavailable && i.port.is_none())
    }

    /// The node warned when it last ran.
    pub fn warned(&self) -> bool {
        self.issues.iter().any(|i| i.kind == IssueKind::Warned)
    }

    /// The title band has a mark at its right end: a warning, a missing model or file, the lock, or the plug of a missing plugin.
    pub fn marked(&self) -> bool {
        self.locked || self.unavailable() || self.warned() || self.lacks_file()
    }

    /// An input names a model or a file that is not here.
    pub fn lacks_file(&self) -> bool {
        self.issues.iter().any(|i| i.kind == IssueKind::Unavailable && i.port.is_some())
    }

    /// The node failed in the last run (the slim accent on its title band).
    pub fn failed(&self) -> bool {
        self.issues.iter().any(|i| i.kind == IssueKind::Runtime)
    }
}

/// An output socket (`out`) of node `node`, or an input socket (`input`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Socket {
    pub node: u32,
    pub side: Side,
    pub index: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Input,
    Output,
}

/// A link, identified by its destination; `route` lists the reroute dots it passes through.
#[derive(Clone, Debug)]
pub struct Wire {
    pub from: (u32, u16),
    pub to: (u32, u16),
    pub role: SocketRole,
    pub route: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Reroute {
    pub id: SharedString,
    pub pos: Point<f32>,
    pub role: SocketRole,
}

/// A visual group: title, label colour (1..=8) and rectangle in graph units.
#[derive(Clone, Debug)]
pub struct Frame {
    pub id: SharedString,
    pub bounds: Bounds<f32>,
    pub title: SharedString,
    pub label: u8,
    /// A locked frame does not move or resize.
    pub locked: bool,
    /// Bypass or mute applied to the nodes inside (shown in the title band).
    pub mode: graft_graph::FrameMode,
    /// How far `clearance::keep_clear` grew the frame's bottom past its saved rectangle (already in
    /// `bounds`), so a grown node it holds stays inside.
    pub grown: f32,
}

#[derive(Clone, Debug, Default)]
pub struct CanvasGraph {
    pub nodes: Vec<CanvasNode>,
    pub wires: Vec<Wire>,
    pub reroutes: Vec<Reroute>,
    pub frames: Vec<Frame>,
    /// Named wires (Set, Get) by node index: drawn between the cards while one of them is hovered.
    pub named: Vec<(u32, u32)>,
    /// Per node, per input: the wire feeding it (an input with a link shows no widget).
    linked: Vec<Vec<Option<u32>>>,
}

impl CanvasGraph {
    /// A graph over these parts. Nodes narrower than they may be (`geometry::min_width`: a seed
    /// field must show all its digits) are widened, so every later geometry call agrees.
    pub fn new(mut nodes: Vec<CanvasNode>, wires: Vec<Wire>, reroutes: Vec<Reroute>, frames: Vec<Frame>) -> Self {
        let mut linked: Vec<Vec<Option<u32>>> = nodes.iter().map(|n| vec![None; n.inputs.len()]).collect();
        for (i, w) in wires.iter().enumerate() {
            linked[w.to.0 as usize][w.to.1 as usize] = Some(i as u32);
        }
        for node in &mut nodes {
            node.width = super::snap::round_up(node.width.max(super::geometry::min_width(node)));
        }
        for (n, row_links) in nodes.iter_mut().zip(&linked) {
            for (row, link) in n.inputs.iter_mut().zip(row_links) {
                row.linked = link.is_some();
            }
            super::rows::relayout(n);
        }
        Self { nodes, wires, reroutes, frames, named: Vec::new(), linked }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn input_link(&self, node: u32, input: u16) -> Option<u32> {
        self.linked[node as usize][input as usize]
    }

    /// Whether an output feeds at least one wire (unconnected optional sockets are dimmed).
    pub fn output_used(&self, node: u32, output: u16) -> bool {
        self.wires.iter().any(|w| w.from == (node, output))
    }

    pub fn find(&self, id: &str) -> Option<u32> {
        self.nodes.iter().position(|n| n.id.as_ref() == id).map(|i| i as u32)
    }

    pub fn find_reroute(&self, id: &str) -> Option<u32> {
        self.reroutes.iter().position(|r| r.id.as_ref() == id).map(|i| i as u32)
    }

    pub fn find_frame(&self, id: &str) -> Option<u32> {
        self.frames.iter().position(|f| f.id.as_ref() == id).map(|i| i as u32)
    }
}
