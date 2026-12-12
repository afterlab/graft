//! The Outputs panel: gallery of finished outputs, the viewer with its compare modes, manifest diff,
//! reuse seed, graph restore from a dropped PNG and the mask painter. State and behaviour live here;
//! `render.rs` draws it, `surface.rs` paints and reports pointer input, `keys.rs` binds the keys.

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent};
use gpui_kit::*;
use graft_core::EngineEvent;
use graft_engine::{OutputRecord, RunEvent};
use graft_graph::GraphDoc;
use std::{cell::Cell, collections::HashMap, path::PathBuf, rc::Rc, sync::Arc};

use super::item::{self, ItemId, Loaded, OutputItem};
use super::mask::MaskEditor;
use super::options::{self, ViewerOptions};
use super::pixel_diff::{self, Gain, PixelDiff};
use crate::media::{CompareMedia, CompareMode, MediaEvent, MediaKind, MediaSource, MediaViewer};
use super::surface::{PointerEvent, Xform};
use crate::bridge::{BridgeEvent, EngineBridge, Severity};
use crate::icons::Icon;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Single,
    Side,
    Wipe,
    Difference,
    Manifest,
    /// Onion skin: A and B laid over each other with an opacity (the media compare view).
    Onion,
    Mask,
}

impl ViewMode {
    pub const ALL: [ViewMode; 7] =
        [ViewMode::Single, ViewMode::Side, ViewMode::Wipe, ViewMode::Difference, ViewMode::Onion, ViewMode::Manifest, ViewMode::Mask];

    pub fn label(self) -> &'static str {
        match self {
            ViewMode::Single => "View",
            ViewMode::Side => "Side by side",
            ViewMode::Wipe => "Wipe",
            ViewMode::Difference => "Difference",
            ViewMode::Onion => "Onion skin",
            ViewMode::Manifest => "Manifest diff",
            ViewMode::Mask => "Mask",
        }
    }

    pub fn parse(name: &str) -> Option<ViewMode> {
        match name {
            "view" | "single" => Some(ViewMode::Single),
            "side" => Some(ViewMode::Side),
            "wipe" => Some(ViewMode::Wipe),
            "diff" | "difference" => Some(ViewMode::Difference),
            "onion" => Some(ViewMode::Onion),
            "manifest" => Some(ViewMode::Manifest),
            "mask" => Some(ViewMode::Mask),
            _ => None,
        }
    }

    /// Modes that compare A with B.
    pub fn needs_b(self) -> bool {
        matches!(self, ViewMode::Side | ViewMode::Wipe | ViewMode::Difference | ViewMode::Onion | ViewMode::Manifest)
    }

    fn next(self) -> ViewMode {
        let i = Self::ALL.iter().position(|m| *m == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }
}

/// What the panel tells the rest of the app. The shell and the canvas session act on these
/// (open a document, set a node's seed); the viewer itself never edits a graph.
#[derive(Clone, Debug)]
pub enum ViewerEvent {
    /// "Reuse seed": set `node`'s seed input to `seed`.
    ReuseSeed { node: String, seed: u64, source: PathBuf },
    /// A dropped or chosen PNG carries a graph: open it as a new document.
    RestoreGraph { graph: Arc<GraphDoc>, source: PathBuf },
    /// The mask painter saved a mask file.
    MaskSaved { path: PathBuf, source: PathBuf },
}

#[derive(Clone)]
pub(super) enum PixelState {
    Loading,
    Ready(Arc<Loaded>),
    Failed(String),
}

pub(super) struct DiffState {
    pub a: ItemId,
    pub b: ItemId,
    pub gain: Gain,
    pub result: Arc<PixelDiff>,
}

#[derive(Clone, Copy)]
enum Drag {
    Pan { surface: u8, last: Point<Pixels> },
    Wipe,
    Paint { surface: u8 },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum After {
    Nothing,
    /// A drop or "Open": select it, and restore its embedded graph.
    Open,
    /// The mask painter's hand-off: select it and paint, without restoring a graph.
    Paint,
}

pub(super) struct Notice {
    pub severity: Severity,
    pub text: String,
}

pub struct OutputsPanel {
    pub(super) focus: FocusHandle,
    pub(super) items: Vec<OutputItem>,
    pub(super) a: Option<ItemId>,
    pub(super) b: Option<ItemId>,
    pub(super) pixels: HashMap<ItemId, PixelState>,
    pub(super) mode: ViewMode,
    pub(super) xform: Xform,
    pub(super) wipe: f32,
    pub(super) gain: Gain,
    pub(super) diff: Option<DiffState>,
    pub(super) diff_pending: bool,
    pub(super) mask: Option<MaskEditor>,
    pub(super) hover: Option<Point<Pixels>>,
    pub(super) notice: Option<Notice>,
    pub(super) bounds: Rc<Cell<Bounds<Pixels>>>,
    /// The stage the media viewer fills, from the last paint.
    pub(super) media_stage: Rc<Cell<Bounds<Pixels>>>,
    /// Whole-panel frame from the last paint; decides the compact layout.
    pub(super) frame: Rc<Cell<Bounds<Pixels>>>,
    /// The panel is narrow (a dock, not a window): small thumbnails, stacked compare panes.
    pub(super) compact: bool,
    pub(super) outputs_dir: Option<PathBuf>,
    pub(super) notice_generation: u64,
    next_id: ItemId,
    next_front: i64,
    /// Records already requested, by job and file: `NodeOutputs` announces each before the job ends and
    /// `JobFinished` lists them all again.
    announced: std::collections::HashSet<(String, PathBuf)>,
    pending_loads: usize,
    /// The dock-size media viewer: video and audio players, text, and the compare views.
    pub(super) media: Entity<MediaViewer>,
    /// What the media viewer shows now (the selection and mode it was fed for).
    media_key: Option<(Option<ItemId>, Option<ItemId>, ViewMode)>,
    /// The person chose an output since the last run started: a finished run leaves the selection.
    pub(super) user_picked: bool,
    /// The newest output of the last finished run, until it has loaded and been selected.
    newest: Option<PathBuf>,
    /// The last saved output the running job announced.
    job_last: Option<PathBuf>,
    startup: Option<ViewerOptions>,
    drag: Option<Drag>,
    /// Held so the event stream the subscription listens to lives as long as the panel.
    _bridge: Entity<EngineBridge>,
    _subscription: Subscription,
    _media_events: Subscription,
}

impl EventEmitter<PanelEvent> for OutputsPanel {}
impl EventEmitter<ViewerEvent> for OutputsPanel {}

impl OutputsPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let startup = options::take();
        let outputs_dir = startup
            .outputs_dir
            .clone()
            .or_else(|| bridge.read(cx).engine().map(|e| e.config.outputs_dir.clone()))
            .or_else(|| graft_types::legacy::env_var_os("GRAFT_OUTPUT_DIR").map(PathBuf::from));
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| this.on_engine_event(&event.0, cx));
        let media = cx.new(|_| MediaViewer::dock());
        let media_events = cx.subscribe(&media, |this, _, event: &MediaEvent, cx| this.on_media_event(event, cx));
        let mut panel = Self {
            focus: cx.focus_handle(),
            items: Vec::new(),
            a: None,
            b: None,
            pixels: HashMap::new(),
            mode: startup.mode.unwrap_or(ViewMode::Single),
            xform: Xform::default(),
            wipe: startup.wipe.unwrap_or(0.5),
            gain: Gain::X4,
            diff: None,
            diff_pending: false,
            mask: None,
            hover: None,
            notice: None,
            bounds: Rc::new(Cell::new(Bounds::default())),
            media_stage: Rc::new(Cell::new(Bounds::default())),
            frame: Rc::new(Cell::new(Bounds::default())),
            compact: false,
            outputs_dir,
            notice_generation: 0,
            next_id: 1,
            next_front: 0,
            announced: Default::default(),
            pending_loads: 0,
            media,
            media_key: None,
            user_picked: false,
            newest: None,
            job_last: None,
            startup: None,
            drag: None,
            _bridge: bridge,
            _subscription: subscription,
            _media_events: media_events,
        };
        let mut scan: Vec<PathBuf> = panel.outputs_dir.as_deref().map(item::scan_dir).unwrap_or_default();
        scan.extend(startup.files.iter().cloned());
        for (i, path) in scan.into_iter().enumerate() {
            panel.request(path, None, i as i64, After::Nothing, cx);
        }
        let drops = startup.drops.clone();
        panel.startup = Some(startup);
        if !drops.is_empty() {
            panel.drop_paths(&drops, cx);
        }
        panel.finish_startup_if_idle(cx);
        panel
    }

    pub fn items(&self) -> &[OutputItem] {
        &self.items
    }

    pub(super) fn item(&self, id: ItemId) -> Option<&OutputItem> {
        self.items.iter().find(|i| i.id == id)
    }

    pub(super) fn selected(&self, which: Option<ItemId>) -> Option<&OutputItem> {
        which.and_then(|id| self.item(id))
    }

    pub(super) fn pixels_of(&self, which: Option<ItemId>) -> Option<Arc<Loaded>> {
        match self.pixels.get(&which?) {
            Some(PixelState::Ready(l)) => Some(l.clone()),
            _ => None,
        }
    }

    // ---- loading -----------------------------------------------------------------------------

    fn request(&mut self, path: PathBuf, record: Option<OutputRecord>, seq: i64, after: After, cx: &mut Context<Self>) {
        let id = self.next_id;
        self.next_id += 1;
        self.pending_loads += 1;
        cx.spawn(async move |this, cx| {
            let loaded = cx.background_executor().spawn(async move { item::load_item(id, path, record.as_ref()) }).await;
            this.update(cx, |panel, cx| panel.insert_item(loaded, seq, after, cx)).ok();
        })
        .detach();
    }

    fn insert_item(&mut self, mut new: OutputItem, seq: i64, after: After, cx: &mut Context<Self>) {
        self.pending_loads = self.pending_loads.saturating_sub(1);
        new.seq = seq;
        let id = match self.items.iter().position(|i| i.path == new.path) {
            Some(at) => {
                new.id = self.items[at].id;
                new.seq = self.items[at].seq;
                self.pixels.remove(&new.id);
                self.items[at] = new;
                self.items[at].id
            }
            None => {
                let at = self.items.partition_point(|i| i.seq <= new.seq);
                let id = new.id;
                self.items.insert(at, new);
                id
            }
        };
        let newest = self.newest.as_ref().is_some_and(|p| self.items.iter().any(|i| i.id == id && i.path == *p));
        if after == After::Open {
            self.select_a(id, cx);
            self.restore_graph(id, cx);
        } else if after == After::Paint {
            self.select_a(id, cx);
            self.set_mode(ViewMode::Mask, cx);
        } else if newest && !self.user_picked {
            self.newest = None;
            self.select_a(id, cx);
        } else if self.a == Some(id) || self.b == Some(id) {
            self.ensure_pixels(id, cx);
        }
        self.finish_startup_if_idle(cx);
        cx.notify();
    }

    /// Apply the preset selection once every file of the first scan has loaded.
    fn finish_startup_if_idle(&mut self, cx: &mut Context<Self>) {
        if self.pending_loads > 0 {
            return;
        }
        let Some(options) = self.startup.take() else { return };
        let pick = |n: Option<usize>| n.and_then(|n| self.items.get(n)).map(|i| i.id);
        let (a, b) = (pick(options.select_a), pick(options.select_b));
        if self.a.is_none() {
            if let Some(a) = a {
                self.select_a(a, cx);
            }
        }
        if let Some(b) = b {
            self.select_b(b, cx);
        }
        if options.mode == Some(ViewMode::Mask) {
            self.set_mode(ViewMode::Mask, cx);
        }
        cx.notify();
    }

    fn on_engine_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        let EngineEvent::Run { run } = event else { return };
        if matches!(run, RunEvent::JobStarted { .. }) {
            self.user_picked = false;
            self.newest = None;
            self.job_last = None;
        }
        let (RunEvent::NodeOutputs { outputs, .. } | RunEvent::JobFinished { outputs, .. }) = run else { return };
        if let Some(last) = outputs.iter().rev().find(|r| r.kind == graft_engine::OutputKind::Saved) {
            self.job_last = Some(last.path.clone());
        }
        for record in outputs.iter().filter(|r| r.kind == graft_engine::OutputKind::Saved) {
            if !self.announced.insert((record.job.0.clone(), record.path.clone())) {
                continue;
            }
            self.next_front -= 1;
            let seq = self.next_front;
            self.request(record.path.clone(), Some(record.clone()), seq, After::Nothing, cx);
        }
        // A finished run shows its newest output, unless the person picked another one meanwhile.
        if matches!(run, RunEvent::JobFinished { .. }) && !self.user_picked {
            if let Some(path) = self.job_last.take() {
                match self.items.iter().find(|i| i.path == path).map(|i| i.id) {
                    Some(id) => self.select_a(id, cx),
                    None => self.newest = Some(path),
                }
            }
        }
    }

    /// Open `path` for painting a mask: select it and switch to the mask painter (nothing is restored).
    pub fn open_for_painting(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if !path.is_file() {
            return;
        }
        self.next_front -= 1;
        let seq = self.next_front;
        self.user_picked = true;
        self.request(path, None, seq, After::Paint, cx);
    }

    /// The media viewer's own mode switcher moved the mode.
    fn on_media_event(&mut self, event: &MediaEvent, cx: &mut Context<Self>) {
        if let MediaEvent::ModeChanged(mode) = event {
            let view = match mode {
                CompareMode::Wipe => ViewMode::Wipe,
                CompareMode::SideBySide => ViewMode::Side,
                CompareMode::Difference => ViewMode::Difference,
                CompareMode::Onion => ViewMode::Onion,
            };
            if self.mode != view {
                self.mode = view;
                self.media_key = self.media_key.map(|(a, b, _)| (a, b, view));
                cx.notify();
            }
        }
    }

    fn media_source(item: &OutputItem) -> MediaSource {
        let mut meta = match &item.meta {
            serde_json::Value::Object(m) => m.clone(),
            _ => serde_json::Map::new(),
        };
        for (key, value) in [("width", item.width.map(u64::from)), ("height", item.height.map(u64::from)), ("duration_ms", item.duration_ms)] {
            if let Some(v) = value {
                meta.entry(key).or_insert_with(|| v.into());
            }
        }
        MediaSource::new(item.path.clone(), item.mime.clone(), serde_json::Value::Object(meta))
    }

    /// Whether A and B go to the media compare view: two pictures or two clips, in the onion mode or
    /// when either is not a PNG (the pixel viewer draws PNG pairs itself).
    pub(super) fn media_pair(&self) -> Option<(MediaSource, MediaSource, CompareMedia, CompareMode)> {
        let mode = match self.mode {
            ViewMode::Side => CompareMode::SideBySide,
            ViewMode::Wipe => CompareMode::Wipe,
            ViewMode::Difference => CompareMode::Difference,
            ViewMode::Onion => CompareMode::Onion,
            _ => return None,
        };
        let (a, b) = (self.selected(self.a)?, self.selected(self.b)?);
        let (sa, sb) = (Self::media_source(a), Self::media_source(b));
        let media = match (sa.kind().is_picture(), sb.kind().is_picture(), sa.kind(), sb.kind()) {
            (true, true, ..) => CompareMedia::Image,
            (_, _, MediaKind::Video, MediaKind::Video) => CompareMedia::Video,
            _ => return None,
        };
        let png_pair = a.viewable() && b.viewable();
        (!png_pair || mode == CompareMode::Onion).then_some((sa, sb, media, mode))
    }

    /// Feed the media viewer what the selection and mode ask for (only when they changed).
    pub(super) fn sync_media(&mut self, cx: &mut Context<Self>) {
        let key = (self.a, self.b, self.mode);
        if self.media_key == Some(key) {
            return;
        }
        self.media_key = Some(key);
        if let Some((a, b, media, mode)) = self.media_pair() {
            if media == CompareMedia::Video && !CompareMedia::Video.modes().contains(&mode) {
                self.media.update(cx, |m, cx| m.set_sources(Vec::new(), cx));
            } else {
                self.media.update(cx, |m, cx| m.set_compare(vec![a], vec![b], media, mode, cx));
            }
            return;
        }
        let single = self.selected(self.a).filter(|i| !i.viewable() && i.media() != super::route::MediaKind::Other).map(Self::media_source);
        self.media.update(cx, |m, cx| m.set_sources(single.into_iter().collect(), cx));
    }

    /// Files opened with the file dialog or dropped on the window.
    pub fn drop_paths(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        for (n, path) in paths.iter().filter(|p| p.is_file()).enumerate() {
            self.next_front -= 1;
            let seq = self.next_front;
            let after = if n == 0 { After::Open } else { After::Nothing };
            self.request(path.clone(), None, seq, after, cx);
        }
    }

    pub(super) fn open_dialog(&mut self, cx: &mut Context<Self>) {
        let options = PathPromptOptions { files: true, directories: false, multiple: true, prompt: None };
        let chosen = cx.prompt_for_paths(options);
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = chosen.await {
                this.update(cx, |panel, cx| panel.drop_paths(&paths, cx)).ok();
            }
        })
        .detach();
    }

    fn ensure_pixels(&mut self, id: ItemId, cx: &mut Context<Self>) {
        let Some(item) = self.item(id).filter(|i| i.viewable()) else { return };
        if self.pixels.contains_key(&id) {
            return;
        }
        let path = item.path.clone();
        self.pixels.insert(id, PixelState::Loading);
        cx.spawn(async move |this, cx| {
            let decoded = cx.background_executor().spawn(async move { item::decode_loaded(&path) }).await;
            this.update(cx, |panel, cx| panel.pixels_ready(id, decoded, cx)).ok();
        })
        .detach();
    }

    fn pixels_ready(&mut self, id: ItemId, decoded: Result<Loaded, String>, cx: &mut Context<Self>) {
        if self.a != Some(id) && self.b != Some(id) {
            self.pixels.remove(&id);
            return;
        }
        match decoded {
            Ok(l) => {
                self.pixels.insert(id, PixelState::Ready(Arc::new(l)));
            }
            Err(e) => {
                self.pixels.insert(id, PixelState::Failed(e));
            }
        }
        if self.mode == ViewMode::Mask && self.mask.is_none() {
            self.start_mask(cx);
        }
        self.recompute_diff(cx);
        cx.notify();
    }

    fn trim_pixels(&mut self) {
        let keep = [self.a, self.b];
        self.pixels.retain(|id, _| keep.contains(&Some(*id)));
    }

    // ---- selection and modes ---------------------------------------------------------------

    pub(super) fn select_a(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.b == Some(id) {
            self.b = None;
        }
        if self.a != Some(id) {
            self.mask = None;
        }
        self.a = Some(id);
        self.trim_pixels();
        self.ensure_pixels(id, cx);
        self.xform = Xform::default();
        self.diff = None;
        self.recompute_diff(cx);
        if self.mode == ViewMode::Mask {
            self.start_mask(cx);
        }
        self.sync_media(cx);
        cx.notify();
    }

    pub(super) fn select_b(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.a == Some(id) {
            return;
        }
        self.b = if self.b == Some(id) { None } else { Some(id) };
        self.trim_pixels();
        if let Some(b) = self.b {
            self.ensure_pixels(b, cx);
        }
        self.diff = None;
        self.recompute_diff(cx);
        self.sync_media(cx);
        cx.notify();
    }

    pub(super) fn step_selection(&mut self, delta: isize, cx: &mut Context<Self>) {
        if self.items.is_empty() {
            return;
        }
        let at = self.a.and_then(|id| self.items.iter().position(|i| i.id == id));
        let next = match at {
            Some(i) => (i as isize + delta).clamp(0, self.items.len() as isize - 1) as usize,
            None => 0,
        };
        let id = self.items[next].id;
        self.user_picked = true;
        self.select_a(id, cx);
    }

    pub(super) fn set_mode(&mut self, mode: ViewMode, cx: &mut Context<Self>) {
        self.mode = mode;
        self.drag = None;
        match mode {
            ViewMode::Difference => self.recompute_diff(cx),
            ViewMode::Mask => self.start_mask(cx),
            _ => {}
        }
        self.sync_media(cx);
        cx.notify();
    }

    pub(super) fn cycle_mode(&mut self, cx: &mut Context<Self>) {
        self.set_mode(self.mode.next(), cx);
    }

    pub(super) fn cycle_gain(&mut self, cx: &mut Context<Self>) {
        self.gain = self.gain.next();
        self.recompute_diff(cx);
    }

    pub(super) fn fit(&mut self, cx: &mut Context<Self>) {
        self.xform = Xform::default();
        cx.notify();
    }

    pub(super) fn actual_size(&mut self, cx: &mut Context<Self>) {
        if let Some(l) = self.pixels_of(self.a) {
            self.xform = Xform::actual(self.bounds.get(), l.rgba.dimensions());
        }
        cx.notify();
    }

    fn recompute_diff(&mut self, cx: &mut Context<Self>) {
        if self.mode != ViewMode::Difference {
            return;
        }
        let (Some(a), Some(b)) = (self.a, self.b) else { return };
        if self.diff.as_ref().is_some_and(|d| d.a == a && d.b == b && d.gain == self.gain) {
            return;
        }
        let (Some(pa), Some(pb)) = (self.pixels_of(Some(a)), self.pixels_of(Some(b))) else { return };
        let gain = self.gain;
        self.diff_pending = true;
        cx.spawn(async move |this, cx| {
            let result = cx.background_executor().spawn(async move { pixel_diff::compute(&pa.rgba, &pb.rgba, gain) }).await;
            this.update(cx, |panel, cx| {
                panel.diff_pending = false;
                if panel.a == Some(a) && panel.b == Some(b) && panel.gain == gain {
                    panel.diff = Some(DiffState { a, b, gain, result: Arc::new(result) });
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    // ---- pointer ----------------------------------------------------------------------------

    pub(super) fn pointer(&mut self, surface: u8, event: PointerEvent, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let dims = self.pixels_of(self.a).map(|l| l.rgba.dimensions());
        match event {
            PointerEvent::Down { button, at, .. } => {
                window.focus(&self.focus, cx);
                self.drag = match (button, self.mode) {
                    (MouseButton::Left, ViewMode::Wipe) => {
                        self.wipe = ((f32::from(at.x - bounds.origin.x)) / f32::from(bounds.size.width)).clamp(0.0, 1.0);
                        Some(Drag::Wipe)
                    }
                    (MouseButton::Left, ViewMode::Mask) => {
                        if let (Some(dims), Some(mask)) = (dims, self.mask.as_mut()) {
                            let (x, y) = self.xform.to_image(at, bounds, dims);
                            mask.begin_stroke(x, y);
                        }
                        Some(Drag::Paint { surface })
                    }
                    (MouseButton::Left | MouseButton::Middle | MouseButton::Right, _) => Some(Drag::Pan { surface, last: at }),
                    _ => None,
                };
                cx.notify();
            }
            PointerEvent::Move { at, .. } => {
                self.hover = Some(at);
                match self.drag {
                    Some(Drag::Pan { surface: s, last }) if s == surface => {
                        self.xform.pan.0 += f32::from(at.x - last.x);
                        self.xform.pan.1 += f32::from(at.y - last.y);
                        self.drag = Some(Drag::Pan { surface, last: at });
                    }
                    Some(Drag::Wipe) => {
                        self.wipe = ((f32::from(at.x - bounds.origin.x)) / f32::from(bounds.size.width)).clamp(0.0, 1.0);
                    }
                    Some(Drag::Paint { surface: s }) if s == surface => {
                        if let (Some(dims), Some(mask)) = (dims, self.mask.as_mut()) {
                            let (x, y) = self.xform.to_image(at, bounds, dims);
                            mask.stroke_to(x, y);
                        }
                    }
                    _ => {}
                }
                cx.notify();
            }
            PointerEvent::Up => {
                if self.drag.take().is_some() {
                    if let Some(mask) = self.mask.as_mut() {
                        mask.end_stroke();
                    }
                    cx.notify();
                }
            }
            PointerEvent::Wheel { at, notches } => {
                self.xform.wheel(at, notches, bounds);
                cx.notify();
            }
        }
    }
}

impl Focusable for OutputsPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for OutputsPanel {
    fn panel_name(&self) -> &'static str {
        crate::panels::PanelKind::Outputs.name()
    }

    /// Docks are toggled, panels are not closed: the layout stays well formed.
    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for OutputsPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(crate::panels::PanelKind::Outputs.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        use graft_tokens as tk;
        div()
            .flex()
            .items_center()
            .gap(crate::theme::px_space(tk::Space::Xs))
            .child(crate::icons::icon(Icon::Gallery, tk::Size::IconSmall, tk::ColorRole::Muted))
            .child(crate::panels::PanelKind::Outputs.title())
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }

    fn title_bar(&self, _: &App) -> bool {
        true
    }
}
