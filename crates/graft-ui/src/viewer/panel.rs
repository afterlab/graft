//! The Outputs panel: the finished outputs, the viewer with its compare modes, manifest diff,
//! graph restore from a dropped PNG and the mask painter. State and behaviour live here; `render.rs` and
//! `grid.rs` draw it, `surface.rs` paints and reports pointer input, `keys.rs` binds the keys.

use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::resizable::ResizableState;
use gpui_kit::*;
use graft_core::EngineEvent;
use graft_engine::{OutputRecord, RunEvent};
use graft_graph::GraphDoc;
use std::{cell::Cell, collections::HashMap, path::PathBuf, rc::Rc, sync::Arc};

use super::item::{self, ItemId, Loaded, OutputItem};
use super::mask::MaskEditor;
use super::options::{self, ViewerOptions};
use super::pixel_diff::{self, Gain, PixelDiff};
use super::route::Group;
use crate::media::{CompareMode, MediaEvent, MediaViewer};
use super::surface::{PointerEvent, Xform};
use crate::bridge::{BridgeEvent, EngineBridge, Severity};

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
            ViewMode::Single => "Output A",
            ViewMode::Side => "Side by side",
            ViewMode::Wipe => "Wipe",
            ViewMode::Difference => "Difference",
            ViewMode::Onion => "Onion skin",
            ViewMode::Manifest => "Settings",
            ViewMode::Mask => "Paint mask",
        }
    }

    #[cfg(feature = "dev")]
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

    /// Modes that compare A with B (the settings view also lists A's alone).
    pub fn needs_b(self) -> bool {
        matches!(self, ViewMode::Side | ViewMode::Wipe | ViewMode::Difference | ViewMode::Onion)
    }

    /// The next mode Tab steps to; the compare modes only while a B is selected.
    fn next(self, has_b: bool) -> ViewMode {
        let i = Self::ALL.iter().position(|m| *m == self).unwrap_or(0);
        (1..=Self::ALL.len()).map(|k| Self::ALL[(i + k) % Self::ALL.len()]).find(|m| has_b || !m.needs_b()).unwrap_or(ViewMode::Single)
    }
}

/// What the panel tells the rest of the app. The shell and the canvas session act on these
/// (open a document, set a node's seed); the viewer itself never edits a graph.
#[derive(Clone, Debug)]
pub enum ViewerEvent {
    /// A dropped or chosen PNG carries a graph: open it as a new document.
    RestoreGraph { graph: Arc<GraphDoc> },
    /// The mask painter saved a mask file.
    MaskSaved { path: PathBuf },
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
    /// The Queue's result pictures: select it.
    Select,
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
    /// The name search and the kind filter of the thumbnails.
    pub(super) query: String,
    search: Option<(Entity<InputState>, Subscription)>,
    pub(super) filter: Option<Group>,
    /// The divider between the viewer and the thumbnails, and where the person left it (a share of the height).
    pub(super) split: Entity<ResizableState>,
    pub(super) split_at: Option<f32>,
    /// The two sides together, from the last paint.
    pub(super) split_area: Rc<Cell<Bounds<Pixels>>>,
    /// The output Delete was asked for, until it is confirmed or cancelled.
    pub(super) confirm_delete: Option<ItemId>,
    /// The first reading of the outputs folder is not finished.
    pub(super) scanning: bool,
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
    pub(super) _bridge: Entity<EngineBridge>,
    _subscription: Subscription,
    _media_events: Subscription,
}

impl EventEmitter<PanelEvent> for OutputsPanel {}
impl EventEmitter<ViewerEvent> for OutputsPanel {}

mod media_sync;

impl OutputsPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let startup = options::take();
        let outputs_dir = startup
            .outputs_dir
            .clone()
            .or_else(|| bridge.read(cx).engine().map(|e| e.outputs_folder()));
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| this.on_engine_event(&event.0, cx));
        let media = cx.new(|_| MediaViewer::dock());
        let more = super::render::more_in_player(cx.weak_entity());
        media.update(cx, |m, cx| m.set_row_extra(Some(more), cx));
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
            query: String::new(),
            search: None,
            filter: None,
            split: cx.new(|_| ResizableState::default()),
            split_at: None,
            split_area: Rc::new(Cell::new(Bounds::default())),
            confirm_delete: None,
            scanning: true,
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
        panel.split_at = panel.ui_dir(cx).and_then(|dir| super::split::load(&dir));
        // Listing the outputs folder stats every file: it runs off the UI thread, and counts as a
        // pending load so the preset selection waits for it.
        let (dir, ui_dir, files) = (panel.outputs_dir.clone(), panel.ui_dir(cx), startup.files.clone());
        panel.pending_loads += 1;
        cx.spawn(async move |this, cx| {
            let mut scan = cx.background_executor().spawn(async move { item::scan_dirs(&folders(dir, ui_dir.as_deref())) }).await;
            scan.extend(files);
            this.update(cx, |panel, cx| {
                panel.pending_loads -= 1;
                panel.scanning = false;
                for (i, path) in scan.into_iter().enumerate() {
                    panel.request(path, None, i as i64, After::Nothing, cx);
                }
                panel.finish_startup_if_idle(cx);
            })
            .ok();
        })
        .detach();
        let drops = startup.drops.clone();
        panel.startup = Some(startup);
        if !drops.is_empty() {
            panel.drop_paths(&drops, cx);
        }
        panel.finish_startup_if_idle(cx);
        panel
    }

    /// Where the interface keeps the list of projects.
    fn ui_dir(&self, cx: &App) -> Option<PathBuf> {
        self._bridge.read(cx).engine().map(|e| e.config.data_dir.join("ui"))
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

    /// The newest pictures, for a message to the Assistant: file and name.
    pub fn recent_pictures(&self, most: usize) -> Vec<(PathBuf, String)> {
        let pictures = self.items.iter().filter(|i| i.mime.starts_with("image/") && i.problem.is_none());
        pictures.take(most).map(|i| (i.path.clone(), i.name.clone())).collect()
    }

    /// Everything a run made, for its card in the chat: file, name and kind of file.
    pub fn results_of(&self, jobs: &[String]) -> Vec<(PathBuf, String, String)> {
        let of_run = |i: &&OutputItem| i.problem.is_none() && i.job.as_ref().is_some_and(|j| jobs.contains(j));
        let items = self.items.iter().filter(of_run);
        items.map(|i| (i.path.clone(), i.name.clone(), i.mime.clone())).collect()
    }

    // ---- the list ------------------------------------------------------------------------------

    /// The outputs that pass the search and the kind filter.
    pub(super) fn visible(&self) -> impl Iterator<Item = &OutputItem> {
        self.items.iter().filter(|i| {
            let name = i.name.to_lowercase();
            self.filter.is_none_or(|g| Group::of(i.media()) == g)
                && self.query.split_whitespace().all(|w| name.contains(w))
        })
    }

    /// The kinds present, in a fixed order.
    pub(super) fn groups(&self) -> Vec<Group> {
        Group::ALL
            .into_iter()
            .filter(|g| self.items.iter().any(|i| Group::of(i.media()) == *g))
            .collect()
    }

    /// The search field, made on first use (it needs a window).
    pub(super) fn search_state(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some((state, _)) = &self.search {
            return state.clone();
        }
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search outputs"));
        let typed = cx.subscribe_in(&state, window, |this, state, event: &InputEvent, _, cx| {
            if matches!(event, InputEvent::Change) {
                this.query = state.read(cx).value().to_string().to_lowercase();
                cx.notify();
            }
        });
        self.search = Some((state.clone(), typed));
        state
    }

    /// Read the outputs folder again: files that are gone leave the list, new ones join it.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        if self.outputs_dir.is_none() {
            self.outputs_dir = self._bridge.read(cx).engine().map(|e| e.outputs_folder());
        }
        let (dir, ui_dir) = (self.outputs_dir.clone(), self.ui_dir(cx));
        let listed: Vec<PathBuf> = self.items.iter().map(|i| i.path.clone()).collect();
        cx.spawn(async move |this, cx| {
            let (found, gone) = cx
                .background_executor()
                .spawn(async move {
                    let gone: Vec<PathBuf> = listed.into_iter().filter(|p| !p.exists()).collect();
                    (item::scan_dirs(&folders(dir, ui_dir.as_deref())), gone)
                })
                .await;
            this.update(cx, |panel, cx| {
                for path in gone {
                    panel.forget(&path, cx);
                }
                // Oldest first, so the newest ends up in front.
                for path in found.into_iter().rev() {
                    if !panel.items.iter().any(|i| i.path == path) {
                        panel.next_front -= 1;
                        let seq = panel.next_front;
                        panel.request(path, None, seq, After::Nothing, cx);
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Take a file off the list. The next output takes the selection, so a run of deletes stays in place.
    fn forget(&mut self, path: &std::path::Path, cx: &mut Context<Self>) {
        let Some(at) = self.items.iter().position(|i| i.path == path) else { return };
        let id = self.items.remove(at).id;
        self.pixels.remove(&id);
        if self.b == Some(id) {
            self.select_b(id, cx);
        }
        if self.a == Some(id) {
            self.a = None;
            self.mask = None;
            let next = self.items.get(at).or_else(|| at.checked_sub(1).and_then(|i| self.items.get(i))).map(|i| i.id);
            match next {
                Some(next) => self.select_a(next, cx),
                None => {
                    self.mode = ViewMode::Single;
                    self.sync_media(cx);
                }
            }
        }
        cx.notify();
    }

    /// The list keeps as many outputs as a scan of the folder finds, so a long session does not collect
    /// thousands of thumbnails and manifests: the oldest leave it (their files stay), never a selected one.
    fn trim_items(&mut self, cx: &mut Context<Self>) {
        while self.items.len() > item::SCAN_LIMIT {
            let shown = [self.a, self.b];
            let Some(at) = self.items.iter().rposition(|i| !shown.contains(&Some(i.id))) else { return };
            let old = self.items.remove(at);
            self.pixels.remove(&old.id);
            if let Some(thumb) = old.thumb {
                cx.drop_image(thumb, None);
            }
        }
    }

    /// Delete an output's file and its manifest, after the confirmation.
    pub(super) fn delete(&mut self, id: ItemId, cx: &mut Context<Self>) {
        self.confirm_delete = None;
        let Some((path, name)) = self.item(id).map(|i| (i.path.clone(), i.name.clone())) else { return };
        match remove_output(&path) {
            Ok(None) => self.say(Severity::Info, format!("Deleted {name}"), cx),
            Ok(Some(e)) => self.say(Severity::Warn, format!("Deleted {name}, but not its manifest: {e}"), cx),
            Err(e) => {
                self.say(Severity::Error, format!("Could not delete {name}: {e}"), cx);
                return;
            }
        }
        self.forget(&path, cx);
    }

    /// End the comparison, the settings or the mask: back to the selected output.
    pub(super) fn back_to_single(&mut self, cx: &mut Context<Self>) {
        if let Some(b) = self.b {
            self.select_b(b, cx);
        }
        self.set_mode(ViewMode::Single, cx);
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
                self.trim_items(cx);
                id
            }
        };
        let newest = self.newest.as_ref().is_some_and(|p| self.items.iter().any(|i| i.id == id && i.path == *p));
        if after == After::Open {
            self.select_a(id, cx);
            // Only a PNG can carry the graph that made it; a clip, a sound or a text file just opens.
            if self.item(id).is_some_and(|i| i.mime == "image/png") {
                self.restore_graph(id, cx);
            }
        } else if after == After::Select {
            self.select_a(id, cx);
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
        // Nothing chosen yet: the newest output shows.
        if self.a.is_none()
            && let Some(a) = a.or_else(|| pick(Some(0))) {
                self.select_a(a, cx);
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
        if matches!(event, EngineEvent::FoldersChanged) {
            self.outputs_dir = None;
            return self.refresh(cx);
        }
        if let EngineEvent::Storage { removed, .. } = event {
            for path in removed {
                self.forget(path, cx);
            }
        }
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
        if matches!(run, RunEvent::JobFinished { .. }) && !self.user_picked
            && let Some(path) = self.job_last.take() {
                match self.items.iter().find(|i| i.path == path).map(|i| i.id) {
                    Some(id) => self.select_a(id, cx),
                    None => self.newest = Some(path),
                }
            }
        // Nothing of this job is announced again.
        if let RunEvent::JobFinished { job, .. } = run {
            self.announced.retain(|(j, _)| *j != job.0);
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

    /// Select the output `path`, which joins the list when it is not in it (a result clicked in the Queue).
    pub fn show_file(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.user_picked = true;
        self.back_to_single(cx);
        if let Some(id) = self.items.iter().find(|i| i.path == path).map(|i| i.id) {
            self.select_a(id, cx);
        } else if path.is_file() {
            self.next_front -= 1;
            let seq = self.next_front;
            self.request(path, None, seq, After::Select, cx);
        } else {
            let engine = self._bridge.read(cx).engine();
            let preview = engine.is_some_and(|e| path.starts_with(&e.runtime().config.temp_dir));
            let text = match path.file_name().filter(|_| preview) {
                Some(name) => format!("{}: {}", name.to_string_lossy(), graft_core::NO_LONGER_KEPT),
                None => format!("{} is gone", path.display()),
            };
            self.say(Severity::Info, text, cx);
        }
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
        self.hold_selected(cx);
        cx.notify();
    }

    /// A preview that is open here stays on the disk.
    fn hold_selected(&self, cx: &App) {
        if let Some(engine) = self._bridge.read(cx).engine() {
            let shown = [self.a, self.b].into_iter().filter_map(|i| self.selected(i));
            let files: Vec<PathBuf> = shown.map(|i| i.path.clone()).collect();
            engine.hold_files("outputs", &files);
        }
    }

    pub(super) fn select_b(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.a == Some(id) {
            return;
        }
        self.b = if self.b == Some(id) { None } else { Some(id) };
        if self.b.is_none() && self.mode.needs_b() {
            self.mode = ViewMode::Single;
        } else if self.b.is_some() && self.mode == ViewMode::Single {
            // Picking B is asking to compare: two pictures or clips in one view, anything else by its settings.
            self.mode = ViewMode::Wipe;
            let pixels = [self.a, self.b].iter().all(|i| self.selected(*i).is_some_and(|i| i.viewable()));
            if !pixels && self.media_pair().is_none() {
                self.mode = ViewMode::Manifest;
            }
        }
        self.trim_pixels();
        if let Some(b) = self.b {
            self.ensure_pixels(b, cx);
        }
        self.diff = None;
        self.recompute_diff(cx);
        self.sync_media(cx);
        self.hold_selected(cx);
        cx.notify();
    }

    pub(super) fn step_selection(&mut self, delta: isize, cx: &mut Context<Self>) {
        let ids: Vec<ItemId> = self.visible().map(|i| i.id).collect();
        if ids.is_empty() {
            return;
        }
        let at = self.a.and_then(|id| ids.iter().position(|i| *i == id));
        let next = match at {
            Some(i) => (i as isize + delta).clamp(0, ids.len() as isize - 1) as usize,
            None => 0,
        };
        let id = ids[next];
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
        self.set_mode(self.mode.next(self.b.is_some()), cx);
    }

    pub(super) fn cycle_gain(&mut self, cx: &mut Context<Self>) {
        self.gain = self.gain.next();
        self.recompute_diff(cx);
    }

    /// Zoom the picture by `factor` about the middle of the view.
    pub(super) fn zoom_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        let bounds = self.bounds.get();
        self.xform.zoom_about(bounds.center(), factor, bounds);
        cx.notify();
    }

    /// The picture's scale on screen, in percent of its own pixels.
    pub(super) fn zoom_percent(&self) -> Option<u32> {
        let dims = self.pixels_of(self.a)?.rgba.dimensions();
        let bounds = Some(self.bounds.get()).filter(|b| !b.is_empty())?;
        Some((Xform::fit_scale(bounds, dims) * self.xform.zoom * 100.0).round() as u32)
    }

    /// The divider was let go: keep where it is.
    pub(super) fn split_moved(&mut self, cx: &mut Context<Self>) {
        let state = self.split.read(cx);
        let (viewer, whole) = (f32::from(state.sizes().first().copied().unwrap_or_default()), f32::from(state.container_size()));
        if whole < 1.0 {
            return;
        }
        let at = (viewer / whole).clamp(super::split::MIN, 1.0 - super::split::MIN);
        self.split_at = Some(at);
        if let Some(dir) = self.ui_dir(cx) {
            super::split::save(&dir, Some(at));
        }
    }

    /// Double click on the divider: back to the default place.
    pub(super) fn split_reset(&mut self, cx: &mut Context<Self>) {
        self.split_at = None;
        self.split.update(cx, |state, cx| {
            for ix in 0..2 {
                state.reset_panel(ix, cx);
            }
        });
        if let Some(dir) = self.ui_dir(cx) {
            super::split::save(&dir, None);
        }
        cx.notify();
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
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        crate::panels::PanelKind::Outputs.title()
    }
}

/// The folders whose files the panel lists: the outputs folder, every project's, and the others files were saved
/// into (a save node's own folder), of which only what Graft wrote is listed (`true`).
fn folders(outputs: Option<PathBuf>, ui_dir: Option<&std::path::Path>) -> Vec<(PathBuf, bool)> {
    let projects = ui_dir.map(graft_core::project::registered).unwrap_or_default();
    let saved = ui_dir.map(graft_core::save_folders::remembered).unwrap_or_default();
    let whole = outputs.into_iter().chain(projects.into_iter().map(|p| p.path.join(graft_core::project::OUTPUTS)));
    let all = whole.map(|d| (d, false)).chain(saved.into_iter().map(|d| (d, true)));
    let mut seen = std::collections::HashSet::new();
    all.filter(|(d, _)| seen.insert(d.canonicalize().unwrap_or_else(|_| d.clone()))).collect()
}

/// Remove an output and the manifest beside it; a file already gone is fine. The inner error is the
/// manifest's (the output itself is deleted then).
fn remove_output(path: &std::path::Path) -> std::io::Result<Option<std::io::Error>> {
    let gone = |r: std::io::Result<()>| match r {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        r => r,
    };
    // What Graft wrote beside a mesh or a material goes with it; one from elsewhere keeps its textures.
    let beside = if item::sidecar_of(path).exists() { item::output_files(path) } else { Vec::new() };
    gone(std::fs::remove_file(path))?;
    for file in beside {
        let _ = std::fs::remove_file(file);
    }
    let sidecar = gone(std::fs::remove_file(item::sidecar_of(path))).err();
    // A material's own folder goes once it is empty.
    if path.file_name().is_some_and(|n| n == "material.json")
        && let Some(folder) = path.parent()
    {
        let _ = std::fs::remove_dir(folder);
    }
    Ok(sidecar)
}

#[cfg(test)]
mod tests {
    use super::{item, remove_output};

    /// Deleting a saved material takes its maps and its folder with it.
    #[test]
    fn deleting_a_material_takes_its_folder() {
        let dir = std::env::temp_dir().join(format!("graft-delete-material-{}", std::process::id()));
        let json = crate::media::material::load::tests::material(&dir.join("brick_00001"), "opengl", &[("ao", [200; 3])]);
        std::fs::write(item::sidecar_of(&json), b"{}").unwrap();
        remove_output(&json).unwrap();
        assert!(!dir.join("brick_00001").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_outputs_of_every_project_are_listed_too() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-dirs-{}", std::process::id()));
        let (ui, outputs, shoot) = (dir.join("ui"), dir.join("outputs"), dir.join("shoot"));
        std::fs::create_dir_all(&outputs).unwrap();
        let project = graft_core::project::create(&shoot, "").unwrap();
        graft_core::project::register(&ui, &project.path).unwrap();
        std::fs::write(outputs.join("a.png"), b"x").unwrap();
        std::fs::write(shoot.join("outputs/b.png"), b"x").unwrap();
        let mut names: Vec<_> = item::scan_dirs(&super::folders(Some(outputs), Some(&ui)))
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["a.png", "b.png"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_save_nodes_own_folder_lists_what_graft_wrote_there() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-own-{}", std::process::id()));
        let (ui, outputs, own) = (dir.join("ui"), dir.join("outputs"), dir.join("own"));
        for d in [&ui, &outputs, &own] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(ui.join("output-folders.json"), serde_json::to_vec(&[&own, &outputs]).unwrap()).unwrap();
        let (saved, mine) = (own.join("graft_00001.png"), own.join("holiday.png"));
        for path in [&saved, &item::sidecar_of(&saved), &mine, &outputs.join("a.png")] {
            std::fs::write(path, b"x").unwrap();
        }
        let mut found = item::scan_dirs(&super::folders(Some(outputs.clone()), Some(&ui)));
        found.sort();
        assert_eq!(found, [outputs.join("a.png"), saved]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn deleting_an_output_takes_its_manifest_along() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (file, other) = (dir.join("a.png"), dir.join("b.png"));
        for path in [&file, &item::sidecar_of(&file), &other] {
            std::fs::write(path, b"x").unwrap();
        }
        assert!(remove_output(&file).unwrap().is_none());
        assert!(!file.exists() && !item::sidecar_of(&file).exists());
        assert!(other.exists(), "nothing else is touched");
        assert!(remove_output(&file).unwrap().is_none(), "gone already is fine");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A mesh Graft saved goes with everything written beside it; one from elsewhere goes alone.
    #[test]
    fn deleting_a_mesh_takes_its_poster_and_textures_along() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-mesh-gone-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files = ["cup.obj", "cup.mtl", "cup.obj.png", "cup_base_color.png", "own.obj", "own.mtl"].map(|f| dir.join(f));
        for path in files.iter().chain([&item::sidecar_of(&files[0])]) {
            std::fs::write(path, b"x").unwrap();
        }
        remove_output(&files[0]).unwrap();
        remove_output(&files[4]).unwrap();
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name()).collect();
        assert_eq!(left, ["own.mtl"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
