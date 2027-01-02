//! The Outputs panel: the finished outputs, the viewer with its compare modes, manifest diff,
//! graph restore from a dropped PNG and the mask painter. State and behaviour live here (`panel/list.rs`: the list,
//! its thumbnails and deleting); `render.rs` and `grid.rs` draw it, `surface.rs` paints and reports pointer input,
//! `keys.rs` binds the keys.

use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::component::VirtualListScrollHandle;
use gpui_kit::component::resizable::ResizableState;
use gpui_kit::component::slider::SliderState;
use gpui_kit::*;
use graft_core::{EngineEvent, MarkFilter, OutputMarks};
use graft_engine::{OutputRecord, RunEvent};
use graft_graph::GraphDoc;
use std::{
    cell::Cell,
    collections::{HashMap, HashSet, VecDeque},
    path::PathBuf,
    rc::Rc,
    sync::Arc,
};

use super::arrange::{Grouping, Runs};
use super::full::FullView;
use super::item::{self, ItemId, OutputItem};
use super::mask::MaskEditor;
use super::options::{self, ViewerOptions};
use super::pixel_diff::{self, Gain};
use super::pixels::{Loaded, PixelState};
use super::route::{Group, MediaKind};
use crate::media::compare::same_shape;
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

}

/// What the panel tells the rest of the app. The shell and the canvas session act on these
/// (open a document, set a node's seed); the viewer itself never edits a graph.
#[derive(Clone, Debug)]
pub enum ViewerEvent {
    /// A dropped or chosen PNG carries a graph: open it as a new document.
    RestoreGraph { graph: Arc<GraphDoc>, file: PathBuf },
    /// The mask painter saved a mask file.
    MaskSaved { path: PathBuf },
}

pub(super) struct DiffState {
    pub a: ItemId,
    pub b: ItemId,
    pub gain: Gain,
    pub image: Rc<Loaded>,
    pub mean: f32,
    pub max: u8,
    pub changed_percent: f32,
}

#[derive(Clone, Copy)]
enum Drag {
    /// `opens`: the press is the second of a double click on a picture, which opens it unless it moves.
    Pan { surface: u8, last: Point<Pixels>, from: Point<Pixels>, opens: bool },
    Wipe,
    Paint { surface: u8 },
}

/// How a key moves the selection through the thumbnails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    By(isize),
    Rows(isize),
    Pages(isize),
    First,
    Last,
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
    /// Pictures being decoded now.
    decoding: usize,
    /// The person goes through the outputs one by one: the next ones are read ahead.
    stepping: bool,
    /// Screen pixels per logical one, from the last paint.
    pub(super) scale: f32,
    pub(super) mode: ViewMode,
    pub(super) xform: Xform,
    pub(super) wipe: f32,
    pub(super) gain: Gain,
    pub(super) diff: Option<DiffState>,
    pub(super) diff_pending: bool,
    /// The masks painted and not saved, by the output's file: another selection leaves them as they are.
    pub(super) masks: HashMap<PathBuf, MaskEditor>,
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
    /// Only the outputs with this mark, or without one.
    pub(super) mark_filter: Option<MarkFilter>,
    pub(super) grouping: Grouping,
    pub(super) runs: Runs,
    /// Keep and Reject, shared with the agents.
    pub(super) marks: Arc<OutputMarks>,
    /// More than one output is chosen, not to compare: at least two, A among them.
    pub(super) chosen: HashSet<ItemId>,
    /// The chosen output the mouse is held on, and the files a drag from it takes.
    pub(super) grabbed: Option<(ItemId, ExternalPaths)>,
    /// Where a range of a Shift+click begins.
    anchor: Option<ItemId>,
    /// The view over the whole window, while it is open.
    pub(super) full: Option<Entity<FullView>>,
    /// The mask's brush size.
    pub(super) brush: Option<(Entity<SliderState>, Subscription)>,
    /// The divider between the viewer and the thumbnails, and where the person left it (a share of the height).
    pub(super) split: Entity<ResizableState>,
    pub(super) split_at: Option<f32>,
    /// The two sides together, from the last paint.
    pub(super) split_area: Rc<Cell<Bounds<Pixels>>>,
    /// What was done to the outputs, newest last: Undo takes it back.
    changes: Vec<(u64, changes::Change)>,
    change_id: u64,
    /// Files are being copied or moved.
    pub(super) working: Option<String>,
    /// What tests count: file lists made, and outputs looked up one by one.
    #[cfg(test)]
    pub(super) counts: Counts,
    /// The output whose right-click menu is open, and which menu that is.
    pub(super) menu_for: Option<(ItemId, EntityId)>,
    /// The thumbnails: how many are being made, those on screen that wait, how many are held, and the paints so far.
    making: usize,
    wanted: VecDeque<ItemId>,
    held: usize,
    pub(super) paints: u64,
    pub(super) grid_scroll: VirtualListScrollHandle,
    pub(super) strip_scroll: VirtualListScrollHandle,
    /// Columns and whole rows on screen, from the last paint.
    pub(super) grid_shape: (usize, usize),
    /// Outputs whose details are being read.
    reading: HashSet<ItemId>,
    /// The first reading of the outputs folder is not finished.
    pub(super) scanning: bool,
    pub(super) notice_generation: u64,
    next_id: ItemId,
    next_front: i64,
    /// Records already requested, by job and file: `NodeOutputs` announces each before the job ends and
    /// `JobFinished` lists them all again.
    announced: HashSet<(String, PathBuf)>,
    pending_loads: usize,
    /// The dock-size media viewer: video and audio players, text, and the compare views.
    pub(super) media: Entity<MediaViewer>,
    /// What the media viewer shows now (the selection and mode it was fed for).
    media_key: Option<(Option<ItemId>, Option<ItemId>, ViewMode)>,
    /// The view shows the newest output: a finished run shows its own next, unless something is going on ([`Self::busy`]).
    follow: bool,
    /// The newest output of a finished run that did not take the view.
    pub(super) new_output: Option<ItemId>,
    /// The newest output of the last finished run, until it is listed.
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

/// How often the panel did what should not grow with the outputs.
#[cfg(test)]
#[derive(Default)]
pub(super) struct Counts {
    pub lists: Cell<usize>,
    pub lookups: Cell<usize>,
}

mod changes;
mod choose;
mod list;
mod media_sync;
mod sharpen;
#[cfg(test)]
mod tests;

impl OutputsPanel {
    pub fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        Self::with(options::take(), bridge, cx)
    }

    fn with(startup: ViewerOptions, bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        if let Some(engine) = bridge.read(cx).engine() {
            super::thumbs::open(&engine.config.data_dir.join("cache"));
        }
        let outputs_dir = startup
            .outputs_dir
            .clone()
            .or_else(|| bridge.read(cx).engine().map(|e| e.outputs_folder()));
        let subscription = cx.subscribe(&bridge, |this, _, event: &BridgeEvent, cx| this.on_engine_event(&event.0, cx));
        let media = cx.new(|_| MediaViewer::dock());
        let more = super::render::more_in_player(cx.weak_entity());
        media.update(cx, |m, cx| m.set_row_extra(Some(more), cx));
        let media_events = cx.subscribe(&media, |this, _, event: &MediaEvent, cx| this.on_media_event(event, cx));
        let marks = bridge.read(cx).engine().map(|e| e.marks().clone()).unwrap_or_default();
        let mut panel = Self {
            focus: cx.focus_handle().tab_stop(true),
            items: Vec::new(),
            a: None,
            b: None,
            pixels: HashMap::new(),
            decoding: 0,
            stepping: false,
            scale: 1.0,
            mode: ViewMode::Single,
            xform: Xform::default(),
            wipe: startup.wipe.unwrap_or(0.5),
            gain: Gain::X4,
            diff: None,
            diff_pending: false,
            masks: HashMap::new(),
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
            mark_filter: None,
            grouping: Grouping::default(),
            runs: Runs::default(),
            marks,
            chosen: HashSet::new(),
            grabbed: None,
            anchor: None,
            full: None,
            brush: None,
            split: cx.new(|_| ResizableState::default()),
            split_at: None,
            split_area: Rc::new(Cell::new(Bounds::default())),
            changes: Vec::new(),
            change_id: 0,
            working: None,
            menu_for: None,
            #[cfg(test)]
            counts: Counts::default(),
            making: 0,
            wanted: VecDeque::new(),
            held: 0,
            paints: 0,
            grid_scroll: VirtualListScrollHandle::new(),
            strip_scroll: VirtualListScrollHandle::new(),
            grid_shape: (1, 1),
            reading: HashSet::new(),
            scanning: true,
            notice_generation: 0,
            next_id: 1,
            next_front: 0,
            announced: Default::default(),
            pending_loads: 0,
            media,
            media_key: None,
            follow: true,
            new_output: None,
            newest: None,
            job_last: None,
            startup: None,
            drag: None,
            _bridge: bridge,
            _subscription: subscription,
            _media_events: media_events,
        };
        panel.split_at = panel.ui_dir(cx).and_then(|dir| super::split::load(&dir));
        panel.grouping = panel.ui_dir(cx).map(|dir| Grouping::load(&dir)).unwrap_or_default();
        // Listing the outputs folder stats every file: it runs off the UI thread, and counts as a
        // pending load so the preset selection waits for it.
        let (dir, ui_dir, files) = (panel.outputs_dir.clone(), panel.ui_dir(cx), startup.files.clone());
        let records = panel.records(cx);
        panel.pending_loads += 1;
        cx.spawn(async move |this, cx| {
            let scan = cx.background_executor().spawn(async move {
                let found = item::scan_dirs(records.as_deref(), &folders(dir, ui_dir.as_deref())).into_iter().chain(files);
                found.map(|path| item::list_item(0, path, None)).collect::<Vec<_>>()
            });
            let found = scan.await;
            this.update(cx, |panel, cx| {
                panel.pending_loads -= 1;
                panel.scanning = false;
                panel.add_listed(found, 0);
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

    /// Graft's own records of what made each output.
    fn records(&self, cx: &App) -> Option<std::sync::Arc<graft_engine::Records>> {
        self._bridge.read(cx).engine().map(|e| e.records().clone())
    }

    pub(super) fn item(&self, id: ItemId) -> Option<&OutputItem> {
        #[cfg(test)]
        self.counts.lookups.set(self.counts.lookups.get() + 1);
        self.items.iter().find(|i| i.id == id)
    }

    pub(super) fn selected(&self, which: Option<ItemId>) -> Option<&OutputItem> {
        which.and_then(|id| self.item(id))
    }

    /// The newest pictures, for a message to the Assistant: file and name.
    pub fn recent_pictures(&self, most: usize) -> Vec<(PathBuf, String)> {
        let pictures = self.items.iter().filter(|i| i.mime.starts_with("image/") && i.problem.is_none());
        pictures.take(most).map(|i| (i.path.clone(), i.name.clone())).collect()
    }

    /// Everything these runs made, for their card in the chat: which run, file, name and kind of file. In the order of the
    /// runs.
    pub fn results_of(&self, jobs: &[String]) -> Vec<(usize, PathBuf, String, String)> {
        let places: std::collections::HashMap<&str, usize> =
            jobs.iter().enumerate().map(|(at, j)| (j.as_str(), at)).collect();
        let items = self.items.iter().filter(|i| i.problem.is_none()).filter_map(|i| {
            let at = *places.get(i.job.as_deref()?)?;
            Some((at, i.path.clone(), i.name.clone(), i.mime.clone()))
        });
        let mut all: Vec<_> = items.collect();
        all.sort_by_key(|(at, ..)| *at);
        all
    }

    // ---- the list ------------------------------------------------------------------------------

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

    /// End the comparison, the settings or the mask: back to the selected output.
    pub(super) fn back_to_single(&mut self, cx: &mut Context<Self>) {
        if let Some(b) = self.b {
            self.select_b(b, cx);
        }
        self.set_mode(ViewMode::Single, cx);
    }

    // ---- loading -----------------------------------------------------------------------------

    /// Lists one file: a run's output, a dropped or a chosen one. Its details are read at once, its pixels are not.
    fn request(&mut self, path: PathBuf, record: Option<OutputRecord>, seq: i64, after: After, cx: &mut Context<Self>) {
        let id = self.next_id;
        self.next_id += 1;
        self.pending_loads += 1;
        let records = self.records(cx);
        cx.spawn(async move |this, cx| {
            let loaded = cx.background_executor().spawn(async move {
                let mut item = item::list_item(id, path, record.as_ref());
                item.learn(item::read_details(records.as_deref(), &item.path, &item.mime));
                item
            });
            let loaded = loaded.await;
            this.update(cx, |panel, cx| {
                panel.pending_loads -= 1;
                panel.insert_item(loaded, seq, after, cx);
            })
            .ok();
        })
        .detach();
    }

    fn insert_item(&mut self, mut new: OutputItem, seq: i64, after: After, cx: &mut Context<Self>) {
        new.seq = seq;
        new.mark = self.marks.get(&new.path, new.modified);
        #[cfg(test)]
        self.counts.lookups.set(self.counts.lookups.get() + 1);
        let id = match self.items.iter().position(|i| i.path == new.path) {
            Some(at) => {
                (new.id, new.seq) = (self.items[at].id, self.items[at].seq);
                self.drop_pixels(new.id, cx);
                let old = std::mem::replace(&mut self.items[at], new);
                self.drop_thumb(old, cx);
                self.items[at].id
            }
            None => {
                let at = self.items.partition_point(|i| i.seq <= new.seq);
                let id = new.id;
                self.items.insert(at, new);
                id
            }
        };
        if self.a == Some(id) || self.b == Some(id) {
            self.sharpen(cx);
        }
        match after {
            After::Open => {
                self.select_a(id, cx);
                // Only a PNG can carry the graph that made it; a clip, a sound or a text file just opens.
                if self.item(id).is_some_and(|i| i.mime == "image/png") {
                    self.restore_graph(id, cx);
                }
            }
            After::Select => self.select_a(id, cx),
            After::Paint => {
                self.select_a(id, cx);
                self.set_mode(ViewMode::Mask, cx);
            }
            After::Nothing => {}
        }
        if self.newest.as_ref().is_some_and(|p| self.item(id).is_some_and(|i| i.path == *p)) {
            self.newest = None;
            self.offer(id, cx);
        }
        self.finish_startup_if_idle(cx);
        cx.notify();
    }

    /// Lists many at once: those already listed are replaced where they are, the others join where their numbers
    /// put them, in one walk of the list. Returns their ids, in the order given.
    fn insert_all(&mut self, new: Vec<OutputItem>, cx: &mut Context<Self>) -> Vec<ItemId> {
        if new.is_empty() {
            return Vec::new();
        }
        let order: Vec<PathBuf> = new.iter().map(|i| i.path.clone()).collect();
        let mut coming: HashMap<PathBuf, OutputItem> = new.into_iter().map(|i| (i.path.clone(), i)).collect();
        let mut ids: HashMap<PathBuf, ItemId> = HashMap::new();
        let mut replaced = Vec::new();
        for item in &mut self.items {
            let Some(mut new) = coming.remove(&item.path) else { continue };
            (new.id, new.seq) = (item.id, item.seq);
            new.mark = self.marks.get(&new.path, new.modified);
            ids.insert(new.path.clone(), new.id);
            replaced.push(std::mem::replace(item, new));
        }
        for old in replaced {
            self.drop_pixels(old.id, cx);
            self.drop_thumb(old, cx);
        }
        for path in &order {
            let Some(mut new) = coming.remove(path) else { continue };
            new.mark = self.marks.get(&new.path, new.modified);
            ids.insert(path.clone(), new.id);
            self.items.push(new);
        }
        // The list is in the order of the numbers already, and equal numbers keep theirs.
        self.items.sort_by_key(|i| i.seq);
        let ids: Vec<ItemId> = order.iter().filter_map(|p| ids.get(p).copied()).collect();
        if ids.iter().any(|id| self.a == Some(*id) || self.b == Some(*id)) {
            self.sharpen(cx);
        }
        if let Some(newest) = self.newest.take() {
            match order.iter().find(|p| **p == newest).and_then(|_| self.items.iter().find(|i| i.path == newest)) {
                Some(item) => self.offer(item.id, cx),
                None => self.newest = Some(newest),
            }
        }
        self.finish_startup_if_idle(cx);
        cx.notify();
        ids
    }

    /// A finished run's newest output: shown when the view shows the newest one and nothing is going on in it, else
    /// offered over the view.
    fn offer(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.a.is_none() || (self.follow && !self.busy(cx)) {
            self.select_a(id, cx);
            self.follow = true;
        } else if self.a != Some(id) {
            self.new_output = Some(id);
            cx.notify();
        }
    }

    /// Whether the person is doing something in the view that a new output would take away: comparing, painting, reading
    /// the settings, zoomed or turned, or playing.
    fn busy(&self, cx: &App) -> bool {
        self.mode != ViewMode::Single
            || self.b.is_some()
            || self.xform != Xform::default()
            || self.drag.is_some()
            || !self.chosen.is_empty()
            || self.media.read(cx).busy(cx)
    }

    /// The "New output" button over the view: back to one output, the new one.
    pub(super) fn show_new_output(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.new_output.take() else { return };
        self.back_to_single(cx);
        self.select_a(id, cx);
        self.follow = true;
    }

    /// Apply the preset selection once the first scan is listed.
    fn finish_startup_if_idle(&mut self, cx: &mut Context<Self>) {
        if self.pending_loads > 0 {
            return;
        }
        let Some(options) = self.startup.take() else { return };
        let pick = |n: Option<usize>| n.and_then(|n| self.items.get(n)).map(|i| i.id);
        let (a, b) = (pick(options.select_a), pick(options.select_b));
        // Nothing chosen yet: the newest output shows.
        if self.a.is_none()
            && let Some(a) = a.or_else(|| pick(Some(0)))
        {
            self.select_a(a, cx);
        }
        if let Some(b) = b {
            self.select_b(b, cx);
        }
        if let Some(mode) = options.mode.filter(|m| self.modes().contains(m)) {
            self.set_mode(mode, cx);
        }
        cx.notify();
    }

    fn on_engine_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        if matches!(event, EngineEvent::FoldersChanged) {
            self.outputs_dir = None;
            return self.refresh(cx);
        }
        if let EngineEvent::OutputsMarked { paths, .. } = event {
            self.read_marks(paths);
            return cx.notify();
        }
        if let EngineEvent::Storage { removed, .. } = event {
            for path in removed {
                if let Some(old) = self.forget(path, cx) {
                    self.drop_thumb(old, cx);
                }
            }
        }
        let EngineEvent::Run { run } = event else { return };
        if matches!(run, RunEvent::JobStarted { .. }) {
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
        if matches!(run, RunEvent::JobFinished { .. })
            && let Some(path) = self.job_last.take()
        {
            match self.items.iter().find(|i| i.path == path).map(|i| i.id) {
                Some(id) => self.offer(id, cx),
                None => self.newest = Some(path),
            }
        }
        // Only now the record of the run is written: what was read while it ran may not have had it.
        if let RunEvent::JobFinished { job, .. } = run {
            let mut of_run = Vec::new();
            for i in &mut self.items {
                if i.job.as_ref() == Some(&job.0) && matches!(i.manifest, item::ManifestState::Missing) {
                    i.manifest = item::ManifestState::Unread;
                    of_run.push(i.id);
                }
            }
            for id in of_run.into_iter().filter(|id| self.a == Some(*id) || self.b == Some(*id)).collect::<Vec<_>>() {
                self.ensure_details(id, cx);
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
        self.request(path, None, seq, After::Paint, cx);
    }

    /// Select the output `path`, which joins the list when it is not in it (a result clicked in the Queue).
    pub fn show_file(&mut self, path: PathBuf, cx: &mut Context<Self>) {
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
            let failed = match chosen.await {
                Ok(Ok(paths)) => {
                    if let Some(paths) = paths {
                        this.update(cx, |panel, cx| panel.drop_paths(&paths, cx)).ok();
                    }
                    return;
                }
                Ok(Err(e)) => e.to_string(),
                Err(_) => "it was closed by the system".to_owned(),
            };
            tracing::warn!("no file dialog: {failed}");
            let text = "The file dialog did not open. Drop the files on this panel instead.";
            this.update(cx, |panel, cx| panel.say(Severity::Error, text, cx)).ok();
        })
        .detach();
    }

    // ---- selection and modes ---------------------------------------------------------------

    /// The modes that show something for what is selected, in the order of the switcher.
    pub(super) fn modes(&self) -> Vec<ViewMode> {
        use ViewMode::*;
        let Some(a) = self.selected(self.a) else { return vec![Single] };
        let Some(b) = self.selected(self.b) else {
            return if a.viewable() { vec![Single, Manifest, Mask] } else { vec![Single, Manifest] };
        };
        match (a.media(), b.media()) {
            _ if a.viewable() && b.viewable() => vec![Single, Side, Wipe, Difference, Onion, Manifest],
            (MediaKind::Video, MediaKind::Video) => vec![Single, Side, Wipe, Manifest],
            // Two sounds: both waveforms on one clock.
            (MediaKind::Audio, MediaKind::Audio) => vec![Single, Side, Manifest],
            _ => vec![Single, Manifest],
        }
    }

    /// Leaves a mode the selection has no view for: the first that compares, else the settings of the two, else the
    /// output alone.
    fn settle_mode(&mut self) {
        let modes = self.modes();
        if modes.contains(&self.mode) {
            return;
        }
        self.leave_mask();
        self.mode = match self.b {
            Some(_) => [ViewMode::Wipe, ViewMode::Side].into_iter().find(|m| modes.contains(m)).unwrap_or(ViewMode::Manifest),
            None => ViewMode::Single,
        };
    }

    /// Chooses one output, and nothing else but the one it is compared with.
    pub(super) fn select_a(&mut self, id: ItemId, cx: &mut Context<Self>) {
        self.grabbed = None;
        self.chosen.clear();
        self.anchor = Some(id);
        self.show(id, cx);
    }

    /// Shows an output, whatever is chosen.
    fn show(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if self.b == Some(id) {
            self.b = None;
        }
        if self.a != Some(id) {
            self.leave_mask();
        }
        self.a = Some(id);
        self.drag = None;
        self.follow = self.items.first().is_some_and(|i| i.id == id);
        self.new_output = self.new_output.filter(|new| *new != id);
        self.settle_mode();
        self.xform = Xform::default();
        self.trim_pixels(cx);
        self.sharpen(cx);
        self.ensure_details(id, cx);
        self.drop_diff(cx);
        self.recompute_diff(cx);
        if self.mode == ViewMode::Mask {
            self.start_mask(cx);
        }
        self.scroll_to(id);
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
        self.grabbed = None;
        self.chosen.clear();
        // Picking B is asking to compare.
        if self.b.is_some() && self.mode == ViewMode::Single {
            self.mode = ViewMode::Wipe;
        }
        self.settle_mode();
        self.trim_pixels(cx);
        self.sharpen(cx);
        if let Some(b) = self.b {
            self.ensure_details(b, cx);
        }
        self.drop_diff(cx);
        self.recompute_diff(cx);
        self.sync_media(cx);
        self.hold_selected(cx);
        cx.notify();
    }

    pub(super) fn set_mode(&mut self, mode: ViewMode, cx: &mut Context<Self>) {
        if self.mode == ViewMode::Mask && mode != ViewMode::Mask {
            self.leave_mask();
        }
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
        let modes = self.modes();
        let at = modes.iter().position(|m| *m == self.mode).unwrap_or(0);
        self.set_mode(modes[(at + 1) % modes.len()], cx);
    }

    /// Esc: the choice of several goes first, then what the view shows besides the output,
    /// and the full view. False when there is none of them.
    pub(super) fn escape(&mut self, cx: &mut Context<Self>) -> bool {
        if !self.chosen.is_empty() {
            self.choose_none(cx);
        } else if self.mode != ViewMode::Single || self.b.is_some() {
            self.back_to_single(cx);
        } else {
            return self.close_full(cx);
        }
        true
    }

    pub(super) fn cycle_gain(&mut self, cx: &mut Context<Self>) {
        self.gain = self.gain.next();
        self.recompute_diff(cx);
    }

    /// How the second picture lies over the first: its share of the first's width and height, both 1 when the two have the
    /// same shape (it is scaled to it).
    pub(super) fn share_of_b(a: (u32, u32), b: (u32, u32)) -> (f32, f32) {
        if same_shape(a, b) { (1.0, 1.0) } else { (b.0 as f32 / a.0.max(1) as f32, b.1 as f32 / a.1.max(1) as f32) }
    }

    /// Zoom the picture by `factor` about the middle of the view.
    pub(super) fn zoom_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        let bounds = self.bounds.get();
        self.xform.zoom_about(bounds.center(), factor, bounds);
        cx.notify();
    }

    /// The picture's scale on screen, in percent of its own pixels.
    pub(super) fn zoom_percent(&self) -> Option<u32> {
        let dims = self.dims_of(self.a)?;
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

    /// Whether the pixel viewer shows pictures: its zoom buttons and keys apply.
    pub(super) fn shows_pixels(&self) -> bool {
        let pixels = |which| self.selected(which).is_some_and(|i| i.viewable());
        match self.mode {
            ViewMode::Single | ViewMode::Mask => pixels(self.a),
            ViewMode::Side | ViewMode::Wipe | ViewMode::Difference => pixels(self.a) && pixels(self.b),
            ViewMode::Onion | ViewMode::Manifest => false,
        }
    }

    /// The whole picture, or a model, splat, material or drawing as it was at first.
    pub(super) fn fit(&mut self, cx: &mut Context<Self>) {
        self.xform = Xform::default();
        self.media.update(cx, |m, cx| m.reset_view(cx));
        cx.notify();
    }

    pub(super) fn actual_size(&mut self, cx: &mut Context<Self>) {
        if let Some(dims) = self.dims_of(self.a).filter(|_| self.shows_pixels()) {
            self.xform = Xform::actual(self.bounds.get(), dims);
        } else {
            self.media.update(cx, |m, cx| m.actual_size(cx));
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
        // Every pixel counts: the whole files are read first.
        let whole = |id| self.pixels_of(Some(id)).filter(|l| l.level() == 0).map(|l| l.rgba().clone());
        let (Some(pa), Some(pb)) = (whole(a), whole(b)) else { return };
        let gain = self.gain;
        self.diff_pending = true;
        cx.spawn(async move |this, cx| {
            let result = cx.background_executor().spawn(async move { pixel_diff::compute(&pa, &pb, gain) }).await;
            this.update(cx, |panel, cx| {
                panel.diff_pending = false;
                if panel.a == Some(a) && panel.b == Some(b) && panel.gain == gain {
                    let image = Rc::new(result.image);
                    panel.diff = Some(DiffState { a, b, gain, image, mean: result.mean, max: result.max, changed_percent: result.changed_percent });
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    // ---- pointer ----------------------------------------------------------------------------

    pub(super) fn pointer(&mut self, surface: u8, event: PointerEvent, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let dims = self.dims_of(self.a);
        match event {
            PointerEvent::Down { button, at, clicks, keys } => {
                window.focus(&self.focus, cx);
                self.drag = match (button, self.mode) {
                    (MouseButton::Left, ViewMode::Wipe) => {
                        self.wipe = ((f32::from(at.x - bounds.origin.x)) / f32::from(bounds.size.width)).clamp(0.0, 1.0);
                        Some(Drag::Wipe)
                    }
                    (MouseButton::Left, ViewMode::Mask) => {
                        let xform = self.xform;
                        if let (Some(dims), Some(mask)) = (dims, self.mask_mut()) {
                            let (x, y) = xform.to_image(at, bounds, dims);
                            mask.begin_stroke(x, y);
                        }
                        Some(Drag::Paint { surface })
                    }
                    (MouseButton::Left | MouseButton::Middle | MouseButton::Right, _) => {
                        let one = matches!(self.mode, ViewMode::Single | ViewMode::Side);
                        let opens = one && button == MouseButton::Left && clicks == 2 && !keys;
                        Some(Drag::Pan { surface, last: at, from: at, opens })
                    }
                    _ => None,
                };
                cx.notify();
            }
            PointerEvent::Move { at, .. } => {
                self.hover = Some(at);
                match self.drag {
                    Some(Drag::Pan { surface: s, last, from, opens }) if s == surface => {
                        self.xform.pan.0 += f32::from(at.x - last.x);
                        self.xform.pan.1 += f32::from(at.y - last.y);
                        self.drag = Some(Drag::Pan { surface, last: at, from, opens });
                    }
                    Some(Drag::Wipe) => {
                        self.wipe = ((f32::from(at.x - bounds.origin.x)) / f32::from(bounds.size.width)).clamp(0.0, 1.0);
                    }
                    Some(Drag::Paint { surface: s }) if s == surface => {
                        let xform = self.xform;
                        if let (Some(dims), Some(mask)) = (dims, self.mask_mut()) {
                            let (x, y) = xform.to_image(at, bounds, dims);
                            mask.stroke_to(x, y);
                        }
                    }
                    _ => {}
                }
                // Drawn again only for what follows the pointer: a drag, the ring of the brush, the readout.
                if self.drag.is_some() || self.mode == ViewMode::Mask || super::scopes::follows_pointer() {
                    cx.notify();
                }
            }
            PointerEvent::Up { at } => {
                let Some(drag) = self.drag.take() else { return };
                if let Some(mask) = self.mask_mut() {
                    mask.end_stroke();
                }
                if let Drag::Pan { surface, from, opens: true, .. } = drag
                    && crate::opener::still(from, at)
                    && let Some(id) = if surface == 1 { self.b } else { self.a }
                {
                    self.open_external(id, cx);
                }
                cx.notify();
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
