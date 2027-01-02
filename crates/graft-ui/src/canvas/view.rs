//! `CanvasView`: the graph panel's view. Holds the editor (the core session of the open document),
//! the viewport, the widget cache and the gesture state; projects the current scope into the
//! view-model after every edit, builds the live cards (every visible node at full detail; at compact
//! detail the node under the pointer, holding focus or being dragged), the popups (option list,
//! palette, context menu) and the chrome (tabs, history, notice); `layers` stacks what it draws and hands
//! drawing to `element` and `motion`. Pointer input lives in `gesture`/`finish`, edits in `commit`/`commands`.

use gpui_kit::component::input;
use gpui_kit::*;
use graft_graph::{GraphDoc, NodeMode};
use graft_tokens::{self as tk, zoom};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use super::activity::Activity;
use super::card::{self, CardCtx};
use super::commit::SelView;
use super::context_menu::ContextMenu;
use super::controls::{Key, RowActions, WidgetCache, WidgetSet};
use super::events::CanvasEvent;
use super::runinfo::RunLog;
use super::decor::Decor;
use super::element::Shared;
use super::geometry;
use super::gesture::Gesture;
use super::index::GridIndex;
use super::model::{Issue, Side, Socket};
use super::palette::Palette;
use super::rem_zoom::RemZoom;
use super::rename::Rename;
use super::select_menu::Menu;
use super::settings::{self, CanvasSettings};
use super::viewport::{Lod, Viewport};
use super::wires::WireStyle;
use super::project;
use crate::actions::{self, ctx};
use crate::editor::{Catalog, Editor, MAX_GRAPH_BYTES, read_bounded};

/// Canvas start-up options (the dev launcher's flags).
#[derive(Clone, Debug)]
pub struct CanvasOptions {
    /// Open this graph document.
    pub graph: Option<PathBuf>,
    /// More graph documents, each in its own workflow tab after the first (the first stays on screen).
    pub extra_graphs: Vec<PathBuf>,
    /// Extra node manifests (development catalogs) and plugin folders for the node catalog.
    pub manifests: Vec<PathBuf>,
    pub plugins: Vec<PathBuf>,
    pub zoom: Option<f32>,
    /// Centre the view on this node id.
    pub center: Option<String>,
    pub widgets: WidgetSet,
    /// Where the canvas settings (wire style, minimap) are kept; none: defaults, not saved.
    pub settings: Option<PathBuf>,
    /// Start with this wire style (and keep it), whatever the settings say.
    pub wire_style: Option<WireStyle>,
    /// The development examples' harness: fixture, frame-time overlay, history list, probes.
    #[cfg(feature = "dev")]
    pub harness: super::harness::Harness,
}

impl CanvasOptions {
    /// The options with the settings file in `data_dir` (unless one was given).
    pub fn with_settings_in(mut self, data_dir: &std::path::Path) -> Self {
        self.settings.get_or_insert_with(|| settings::path_in(data_dir));
        self
    }
}

impl Default for CanvasOptions {
    fn default() -> Self {
        Self {
            graph: None,
            extra_graphs: Vec::new(),
            manifests: Vec::new(),
            plugins: Vec::new(),
            zoom: None,
            center: None,
            widgets: WidgetSet::Rem,
            settings: None,
            wire_style: None,
            #[cfg(feature = "dev")]
            harness: Default::default(),
        }
    }
}

pub use super::hit::Hover;

type Rebind = Box<dyn Fn(Key) -> Option<Key>>;

pub struct CanvasView {
    pub(super) shared: Shared,
    pub(super) viewport: Viewport,
    pub(super) options: CanvasOptions,
    pub(super) widgets: WidgetCache,
    pub(super) actions: RowActions,
    pub(super) gesture: Gesture,
    /// The zoom on its way, Space held, the view following a drag.
    pub(super) travel: super::travel::Travel,
    pub(super) hover: Hover,
    pub(super) focus: FocusHandle,
    pub(super) pending_fit: bool,
    /// The view the last fit chose: while it is unchanged, a new canvas size fits again (place.rs).
    pub(super) auto_fit: Option<Viewport>,
    /// Nodes in the order they were added (newest last): they paint and hit above older ones.
    pub(super) raised: Vec<SharedString>,
    /// The focused card field last seen (outer None: nothing seen yet).
    probed_focus: Option<Option<Key>>,
    /// The open option list of a select trigger, if any.
    pub(super) menu: Option<Menu>,
    /// Menus that closed with no window at hand: the keyboard leaves them at the next frame.
    pub(super) gone_menu: Option<Menu>,
    pub(super) gone_context: Option<ContextMenu>,
    pub(super) editor: Editor,
    pub(super) sel: SelView,
    /// Revision and scope the view-model was projected from.
    pub(super) seen: (u64, graft_graph::Scope),
    /// Widget-cache key remap from the last projection, applied at the next frame.
    pub(super) pending_rebind: Option<Rebind>,
    /// The last pointer position (window px): paste and the palette go there.
    pub(super) pointer: Point<Pixels>,
    /// The input under a dragged asset or result.
    pub(super) drag_over: Option<super::asset_drop::Over>,
    pub(super) palette: Option<Palette>,
    pub(super) context: Option<ContextMenu>,
    /// The tabs that came back with unsaved work at the start, until the line about them is closed.
    pub(super) recovered: Vec<super::recovered::Recovered>,
    pub(super) notice: Option<SharedString>,
    /// Bumped per notice; the toast timer clears only the notice it was started for.
    pub(super) notice_seq: u64,
    pub(super) notice_due: bool,
    /// The current notice stays longer than a toast (notices held while the app was starting).
    pub(super) notice_long: bool,
    /// Notices raised while the window is still being set up (files opened at launch), shown together once
    /// it draws; `None` outside launch.
    pub(super) held_notices: Option<Vec<SharedString>>,
    pub(super) clipboard: Option<String>,
    /// The view each open tab had when it was left.
    pub(super) views: HashMap<graft_graph::Scope, Viewport>,
    /// The widget row being typed into and its undo step.
    pub(super) coalesce: Option<super::commit::Typing>,
    pub(super) gesture_seq: u64,
    /// Wire style and minimap, kept between sessions.
    pub(super) settings: CanvasSettings,
    /// The models the workflow on screen misses are being downloaded.
    pub(super) coming: bool,
    /// The floating Run widget the shell made; the canvas places it in its dock.
    pub(super) run_widget: Option<super::run_dock::RunSlot>,
    /// The minimap card, and what it keeps here.
    pub(super) map_card: Entity<super::map_card::MapCard>,
    pub(super) map: super::zoom_controls::MapState,
    /// Alt is held during a drag: snapping is bypassed.
    pub(super) snap_bypass: bool,
    /// The open workflows (tabs); the active one is in the fields above.
    pub(super) flows: super::workflows::Workflows,
    /// The open rename field of a node title, if any.
    pub(super) rename: Option<Rename>,
    /// A frame or subgraph was just made: its name is asked for at once (Escape keeps the one it has).
    pub(super) name_new: bool,
    /// The larger prompt editor, when it is open.
    pub(super) large_prompt: Option<super::prompt_panel::LargePrompt>,
    /// Sticky notes: the open text editor and the drag of one.
    pub(super) notes: super::notes::Notes,
    /// Nodes whose "Advanced" fold is open (view state, not saved in the document).
    pub(super) folds: HashSet<String>,
    /// Validation issues per node for the revision and scope they were computed at.
    /// What a run would send of the assets, by workflow.
    pub(super) named: super::name_acts::Reports,
    pub(super) issue_cache: ((u64, graft_graph::Scope), HashMap<String, Vec<Issue>>),
    /// The check that follows a change of the models on this PC.
    pub(super) model_look: Option<Task<()>>,
    /// What the engine reported per node (the hover card).
    pub(super) runs: RunLog,
    /// The activity look derived from `runs` for one run-log and graph generation.
    pub(super) activity_cache: Option<((u64, u64, graft_graph::Scope), Rc<Activity>)>,
    /// The engine this canvas edits documents in (one engine document per workflow), if attached.
    pub(super) engine: Option<Arc<graft_core::LocalEngine>>,
    /// Which workflow each running job belongs to.
    pub(super) owners: super::jobs::JobOwners,
    /// Nodes an agent just edited in the workflow on screen.
    pub(super) agent: super::agent::AgentMarks,
    /// Preview images of workflows other than the one on screen that left their run logs.
    pub(super) parked_retired: Vec<Arc<RenderImage>>,
    /// The edit history list is shown (View > Undo History, Ctrl+H).
    pub(super) history_open: bool,
    #[cfg(feature = "dev")]
    pub(super) harness: super::harness::HarnessState,
    /// The node a press armed for editing at the compact level of detail (it gets a live card).
    pub(super) pressed_live: Option<u32>,
    /// That press, until the live card is there to take it, with its release when that came before.
    pub(super) passed_on: Option<(MouseDownEvent, Option<MouseUpEvent>)>,
    /// The node the pointer rests on and since when (the hover card appears after a delay).
    pub(super) dwell: Option<super::hovercard::Dwell>,
    /// The inputs folder of a test.
    #[cfg(test)]
    pub(super) inputs_for_test: Option<std::path::PathBuf>,
    /// Drops whose files are still read and copied.
    pub(super) incoming: usize,
    /// The hover card that was closed while the pointer rests on what it is about.
    pub(super) card_shut: Option<u64>,
    /// The hover card on screen has buttons.
    pub(super) card_buttons: std::rc::Rc<std::cell::Cell<bool>>,
    /// The pointer rests on it.
    pub(super) card_hot: std::rc::Rc<std::cell::Cell<bool>>,
    /// Where the hover card was drawn last (the pointer may cross the gap to it and rest on it).
    pub(super) card_rect: std::rc::Rc<std::cell::Cell<Option<Bounds<Pixels>>>>,
    /// File diagnostics of the engine document on screen (missing inputs: Locate).
    pub(super) files: super::locate::FileIssues,
    /// The subgraph socket the keyboard acts on, on the open subgraph's inputs or outputs card.
    pub(super) socket: Option<super::sockets::SubSocket>,
    /// What "Add Output" and "Add Input" list, filled when their menu opens.
    pub(super) choices: [Option<super::sockets::Choices>; 2],
    /// The open dialog for the control of a subgraph input.
    pub(super) control: Option<super::socket_control::ControlDialog>,
    /// The socket a refused Run points at (it pulses briefly).
    pub(super) pulse: Option<super::blocked::Pulse>,
    /// The media slots of the nodes on screen (previews, compares, loader files).
    pub(super) media_slots: super::media_slots::MediaSlots,
    /// How the cards are drawn, as the engine was told.
    pub(super) told: super::card_views::Told,
    /// The still layers, bottom first, and the moving parts between them.
    layers: [Entity<super::layers::Layer>; 4],
    pub(super) live: Entity<super::motion::Moving>,
    /// This frame's layers have what they draw (`layers::begin_frame`).
    pub(super) frame_begun: bool,
    pub(super) scene: super::layers::Scene,
    pub(super) stamp: Option<super::layers::Stamp>,
    /// Data on the move along the wires.
    pub(super) living: super::living::Living,
    /// The wires the moving parts draw instead of the back layer, and the nodes whose shadow and glow they draw.
    pub(super) lifted: Rc<Vec<u32>>,
    pub(super) glowing: Rc<HashSet<u32>>,
    /// When the moving parts are drawn again.
    pub(super) next: super::motion::Next,
    /// A screen covers the whole canvas: nothing on it needs to move.
    pub(crate) covered: bool,
    pub(super) visibility: Option<Subscription>,
    /// How often each still layer was drawn.
    #[cfg(test)]
    pub(super) drawn: [usize; 4],
    /// How often the workflow was projected.
    #[cfg(test)]
    pub(super) projections: usize,
    /// How often what moves was drawn.
    #[cfg(test)]
    pub(super) moves: usize,
    /// Up and Down in number fields.
    _number_keys: Subscription,
}

impl EventEmitter<CanvasEvent> for CanvasView {}

/// The document and catalog the options ask for; an unreadable file starts an empty graph.
fn open(options: &CanvasOptions, engine: Option<&Arc<graft_core::LocalEngine>>) -> (Editor, Option<String>) {
    let mut extra = Vec::new();
    let mut problems = Vec::new();
    for path in &options.manifests {
        match Catalog::read_manifest(path) {
            Ok(m) => extra.push(m),
            Err(e) => problems.push(e),
        }
    }
    #[cfg(feature = "dev")]
    let fixture = options.harness.fixture.map(super::fixture_doc::build);
    #[cfg(not(feature = "dev"))]
    let fixture = None;
    let doc = if let Some((manifest, doc)) = fixture {
        extra.push(manifest);
        doc
    } else if let Some(path) = &options.graph {
        match read_bounded(path, MAX_GRAPH_BYTES, "a workflow").and_then(|t| GraphDoc::load(&t).map_err(|e| format!("{}: {e}", path.display()))) {
            Ok(doc) => doc,
            Err(e) => {
                problems.push(e);
                GraphDoc::new("Untitled")
            }
        }
    } else {
        GraphDoc::new("Untitled")
    };
    let (catalog, problem) = Catalog::open(extra, &options.plugins, engine);
    problems.extend(problem);
    let catalog = Arc::new(catalog);
    let editor = match engine {
        Some(engine) => Editor::in_engine(engine, doc, None, catalog),
        None => Editor::new(doc, catalog),
    };
    (editor, (!problems.is_empty()).then(|| problems.join("; ")))
}

impl CanvasView {

    /// A canvas whose workflows are documents of `engine` (none: they live in the canvas).
    pub fn with_engine(options: CanvasOptions, engine: Option<Arc<graft_core::LocalEngine>>, cx: &mut Context<Self>) -> Self {
        let (editor, problem) = open(&options, engine.as_ref());
        let issues = project::issues_by_node(&editor, editor.scope());
        let mut graph = project::project(&editor, &HashSet::new(), &issues, &[]);
        super::commit::show_save_folder(&mut graph, engine.as_deref(), &editor);
        super::clearance::keep_clear(&mut graph);
        let mut viewport = Viewport { zoom: options.zoom.unwrap_or(1.0).clamp(zoom::MIN, zoom::MAX), ..Viewport::default() };
        // `--center` names a node, or a graph point as `x,y`.
        let point_given = options.center.as_deref().and_then(|c| {
            let (x, y) = c.split_once(',')?;
            Some(point(x.trim().parse().ok()?, y.trim().parse().ok()?))
        });
        let centred = point_given.or_else(|| options.center.as_deref().and_then(|id| graph.find(id)).map(|ix| geometry::node_bounds(&graph.nodes[ix as usize]).center()));
        if let Some(c) = centred {
            viewport.center = c;
        }
        // A document that saved its view opens there (unless the launcher asked for a zoom or node).
        let saved = editor.doc().scope_layout(editor.scope()).and_then(|l| l.viewport.clone());
        if let Some(v) = saved.filter(|_| centred.is_none() && options.zoom.is_none()) {
            viewport = Viewport { center: point(v.center[0], v.center[1]), zoom: v.zoom.clamp(zoom::MIN, zoom::MAX) };
        }
        let pending_fit = centred.is_none() && options.zoom.is_none() && !graph.is_empty();
        let weak = cx.entity().downgrade();
        let (weak_down, weak_menu, weak_act) = (weak.clone(), weak.clone(), weak.clone());
        let keys = cx.weak_entity();
        let number_keys = cx.intercept_keystrokes(move |e, window, cx| {
            keys.update(cx, |v, cx| v.field_key(e, window, cx)).ok();
        });
        let actions = RowActions {
            set: Rc::new(move |key, value, window, cx| {
                weak.update(cx, |v, cx| v.set_value(key, value, window, cx)).ok();
            }),
            slider_down: Rc::new(move |key, at, window, cx| {
                weak_down.update(cx, |v, cx| v.begin_slider(key, at, window, cx)).ok();
            }),
            tracks: Rc::new(RefCell::new(HashMap::new())),
            open_menu: Rc::new(move |key, window, cx| {
                weak_menu.update(cx, |v, cx| v.toggle_menu(key, window, cx)).ok();
            }),
            menu_open: Rc::new(Cell::new(None)),
            act: Rc::new(move |act, window, cx| {
                weak_act.update(cx, |v, cx| v.row_act(act, window, cx)).ok();
            }),
            curve_channel: Rc::new(RefCell::new(HashMap::new())),
            zoom: Rc::new(Cell::new(1.0)),
            step: Default::default(),
            prompt: Rc::new(super::prompt::Sources::new(engine.clone())),
            numbers: Default::default(),
            variables: Default::default(),
        };
        actions.prompt.note_doc(&editor.doc());
        let shared = Shared {
            graph: Rc::new(RefCell::new(graph)),
            nodes: Rc::new(GridIndex::default()),
            wires: Rc::new(GridIndex::default()),
            wire_bounds: Rc::new(Vec::new()),
            #[cfg(feature = "dev")]
            stats: Rc::new(RefCell::new(super::overlay::FrameStats::new(options.widgets.name()))),
            bounds: Rc::new(Cell::new(None)),
            drawn_wires: Rc::new(RefCell::new(Vec::new())),
            generation: Rc::new(Cell::new(0)),
            painted: Default::default(),
        };
        let seen = (editor.revision(), editor.scope().clone());
        let seen_key = seen.clone();
        #[cfg(feature = "dev")]
        let harness = super::harness::HarnessState::new(&options.harness);
        #[cfg(feature = "dev")]
        let history_open = options.harness.history;
        #[cfg(not(feature = "dev"))]
        let history_open = false;
        let mut settings = settings::load(options.settings.as_deref());
        if let Some(style) = options.wire_style {
            settings.wire_style = style;
        }
        actions.prompt.set_enabled(settings.prompt_complete);
        let weak_self = cx.weak_entity();
        let mut view = Self {
            shared,
            viewport,
            options,
            widgets: WidgetCache::default(),
            actions,
            gesture: Gesture::Idle,
            travel: Default::default(),
            hover: Hover::default(),
            focus: cx.focus_handle(),
            pending_fit,
            auto_fit: None,
            run_widget: None,
            map_card: { let canvas = cx.entity(); cx.new(|cx| super::map_card::MapCard::new(&canvas, cx)) },
            map: Default::default(),
            raised: Vec::new(),
            probed_focus: None,
            menu: None,
            gone_menu: None,
            gone_context: None,
            editor,
            sel: SelView::default(),
            seen,
            pending_rebind: None,
            pointer: Point::default(),
            drag_over: None,
            palette: None,
            context: None,
            recovered: Vec::new(),
            notice: None,
            notice_seq: 0,
            notice_due: false,
            notice_long: false,
            held_notices: None,
            clipboard: None,
            views: HashMap::new(),
            coalesce: None,
            gesture_seq: 0,
            settings,
            coming: false,
            snap_bypass: false,
            flows: super::workflows::Workflows::single(),
            rename: None,
            name_new: false,
            large_prompt: None,
            notes: Default::default(),
            folds: HashSet::new(),
            named: Default::default(),
            issue_cache: (seen_key, issues),
            model_look: None,
            runs: RunLog::default(),
            activity_cache: None,
            engine,
            owners: Default::default(),
            agent: Default::default(),
            parked_retired: Vec::new(),
            history_open,
            #[cfg(feature = "dev")]
            harness,
            dwell: None,
            #[cfg(test)]
            inputs_for_test: None,
            incoming: 0,
            card_shut: None,
            card_buttons: Default::default(),
            card_hot: Default::default(),
            card_rect: Default::default(),
            files: Default::default(),
            pulse: None,
            socket: None,
            choices: [None, None],
            control: None,
            pressed_live: None,
            passed_on: None,
            media_slots: Default::default(),
            told: Default::default(),
            layers: super::layers::Layer::stack(&cx.entity(), cx),
            live: cx.new(|cx| super::motion::Moving::new(weak_self, cx)),
            frame_begun: false,
            scene: Default::default(),
            stamp: None,
            living: Default::default(),
            lifted: Default::default(),
            glowing: Default::default(),
            next: Default::default(),
            covered: false,
            visibility: None,
            #[cfg(test)]
            drawn: [0; 4],
            #[cfg(test)]
            projections: 0,
            #[cfg(test)]
            moves: 0,
            _number_keys: number_keys,
        };
        let uid = view.editor.uid();
        view.flows.book.land(uid);
        view.reindex();
        if let Some(p) = problem {
            view.notice(p);
        }
        view.follow_names(cx);
        view.refresh_variables(cx);
        if let Some(engine) = view.engine.clone() {
            view.take_renames(&engine, cx);
            view.take_imports(&engine, cx);
        }
        for path in view.options.extra_graphs.clone() {
            view.open_workflow_path(path, cx);
        }
        if !view.options.extra_graphs.is_empty() {
            view.activate_workflow(0, cx);
        }
        view
    }

    /// Which workflow is on screen and its edit revision (Run on Change runs again when the revision moves).
    pub fn change_stamp(&self) -> (u64, u64) {
        (self.editor.uid(), self.editor.revision())
    }

    pub fn is_empty(&self) -> bool {
        self.shared.graph.borrow().is_empty()
    }

    /// What a fitted view shows: the scope's content and its notes.
    pub(super) fn content_bounds(&self) -> Option<Bounds<f32>> {
        let content = geometry::content_bounds(&self.shared.graph.borrow());
        let notes = self.notes_of_scope().into_iter().map(|(_, n)| {
            let [x, y, w, h] = n.rect;
            Bounds { origin: point(x, y), size: size(w, h) }
        });
        content.into_iter().chain(notes).reduce(|a, b| a.union(&b))
    }

    // ----- pointer -----

    pub(super) fn on_scroll(&mut self, e: &ScrollEvent, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.log(format_args!("scroll {:?}", e.delta));
        // The wheel over a text being edited scrolls the text, and nothing at its two ends.
        let text = self.widgets.scrolls(window, cx).or_else(|| self.notes.scrolls(cx));
        if !e.modifiers.secondary(cx) && text.is_some_and(|t| t.contains(&e.position)) {
            return;
        }
        match e.delta {
            _ if self.wheel_pans(e, window, cx) => {}
            ScrollDelta::Lines(d) => self.zoom_eased(e.position, zoom::WHEEL_STEP.powf(d.y), cx),
            ScrollDelta::Pixels(d) if e.modifiers.secondary(cx) => {
                let lines = f32::from(d.y) / f32::from(window.line_height());
                self.viewport.zoom_about(e.position, zoom::WHEEL_STEP.powf(lines), canvas);
            }
            ScrollDelta::Pixels(d) => self.pan(d),
        }
        cx.stop_propagation();
        cx.notify();
    }

    // ----- keyboard -----

    pub(super) fn zoom_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        if let Some(b) = self.shared.bounds.get() {
            self.viewport.zoom_about(b.center(), factor, b);
            cx.notify();
        }
    }

    // ----- frame -----

    /// Nodes that get a live card at the compact level of detail: the one a press armed, the one
    /// whose field holds focus, the one whose slider is being dragged and the one whose option list
    /// is open. Hovering never makes a node live (the swap would shift its rows); every other node
    /// there stays painted, without widget entities.
    fn live_at_compact(&self, window: &Window, cx: &App) -> Vec<u32> {
        let mut live: Vec<u32> = [
            self.pressed_live,
            self.widgets.focused_key(window, cx).map(|k| k.0),
            match self.gesture {
                Gesture::Slider { key, .. } => Some(key.0),
                _ => None,
            },
            self.menu.as_ref().map(|m| m.key.0),
            self.actions.numbers.node(),
        ]
        .into_iter()
        .flatten()
        .collect();
        live.sort_unstable();
        live.dedup();
        live
    }

    /// The live cards, and the media slots of painted (compact) nodes.
    pub(super) fn build_cards(&mut self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) -> (Vec<(u32, RemZoom)>, Vec<(u32, RemZoom)>) {
        self.actions.zoom.set(self.viewport.zoom);
        let lod = Lod::for_zoom(self.viewport.zoom);
        let vis = self.viewport.visible(bounds);
        self.cull_media(vis, lod, cx);
        if lod == Lod::Silhouette {
            return (Vec::new(), Vec::new());
        }
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        let on_screen = |i: &u32| geometry::node_bounds(&graph.nodes[*i as usize]).intersects(&vis);
        let ids: Vec<u32> = match lod {
            Lod::Full => self.shared.nodes.query(vis).into_iter().filter(on_screen).collect(),
            _ => self.live_at_compact(window, cx).into_iter().filter(on_screen).collect(),
        };
        let media = self.media_slots.by_ix();
        let painted: Vec<(u32, RemZoom)> = match lod {
            Lod::Full => Vec::new(),
            _ => media
                .iter()
                .filter(|(ix, _)| !ids.contains(*ix) && graph.nodes.get(**ix as usize).and_then(geometry::media_rect).is_some_and(|r| r.intersects(&vis)))
                .map(|(ix, host)| (*ix, RemZoom::new(self.viewport.zoom, card::media_only(*ix, host))))
                .collect(),
        };
        let ctx = CardCtx { graph: &graph, set: self.options.widgets, actions: &self.actions, media, renaming: self.renaming().0 };
        self.widgets.begin_frame();
        let cards = ids.into_iter().map(|ix| (ix, RemZoom::new(self.viewport.zoom, card::card(&ctx, ix, &mut self.widgets, window, cx)))).collect();
        self.widgets.evict(window, cx);
        self.press_on(window, cx);
        #[cfg(feature = "dev")]
        {
            self.shared.stats.borrow_mut().entities = (self.widgets.len(), self.widgets.evicted());
        }
        (cards, painted)
    }

    /// Widget entities follow the last projection; what the user changed in one becomes a `SetInput` edit.
    pub(super) fn sync_widgets(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(remap) = self.pending_rebind.take() {
            let graph = self.shared.graph.clone();
            self.widgets.rebind(remap, &graph.borrow(), window, cx);
        }
        self.sync_large_prompt(window, cx);
        let focused = self.widgets.focused_key(window, cx);
        if self.probed_focus.is_some_and(|before| before != focused) {
            self.end_coalescing();
        }
        #[cfg(feature = "dev")]
        self.probe_focus(focused, self.probed_focus);
        self.probed_focus = Some(focused);
        let changes = self.widgets.changes(&self.shared.graph.borrow(), cx);
        for (key, value) in changes {
            // Typing (the focused field) coalesces per visit; other entity changes are single edits.
            self.commit_value(key, value, focused == Some(key), cx);
        }
    }

    /// A notice stays for the toast duration, then clears (unless a newer one replaced it).
    pub(super) fn arm_notice_timer(&mut self, cx: &mut Context<Self>) {
        if !std::mem::take(&mut self.notice_due) {
            return;
        }
        let seq = self.notice_seq;
        // Notices from start-up stay three toasts long: the window may still be mapping or covered when it first draws.
        let shown = if std::mem::take(&mut self.notice_long) { tk::timing::TOAST * 3 } else { tk::timing::TOAST };
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(shown).await;
            this.update(cx, |v, cx| {
                if v.notice_seq == seq {
                    v.notice = None;
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    /// Editing state for the element: marquee, wire being drawn, dimmed sockets, insert target.
    pub(super) fn decor(&mut self, bounds: Option<Bounds<Pixels>>) -> Decor {
        let mut d = Decor { selection: Rc::new(self.sel.clone()), lit: self.lit_socket(), ..Decor::default() };
        match &self.gesture {
            Gesture::Marquee { from, to, .. } => {
                d.marquee = Some(Bounds::from_corners(point(from.x.min(to.x), from.y.min(to.y)), point(from.x.max(to.x), from.y.max(to.y))));
            }
            Gesture::Move(m) => d.insert_wire = m.insert,
            Gesture::Wire(w) => {
                let (fixed, cursor, snap, picked) = (w.fixed, w.cursor, w.snap, w.picked);
                let graph = self.shared.graph.borrow();
                let a = geometry::anchor(&graph.nodes, fixed);
                let b = snap.map_or(cursor, |s| geometry::anchor(&graph.nodes, s));
                let n = &graph.nodes[fixed.node as usize];
                let role = match fixed.side {
                    Side::Output => n.outputs[fixed.index as usize].role,
                    Side::Input => n.inputs[fixed.index as usize].port.role,
                };
                let pts = if fixed.side == Side::Output { vec![a, b] } else { vec![b, a] };
                d.temp_wire = Some((role, pts));
                d.snap = snap;
                d.hidden_wire = picked;
                let want = if fixed.side == Side::Output { Side::Input } else { Side::Output };
                let visible: Vec<Socket> = bounds
                    .map(|b| self.shared.nodes.query(self.viewport.visible(b)))
                    .unwrap_or_default()
                    .into_iter()
                    .flat_map(|i| {
                        let node = &graph.nodes[i as usize];
                        let count = if want == Side::Input { node.inputs.len() } else { node.outputs.len() };
                        (0..count).map(move |k| Socket { node: i, side: want, index: k as u16 })
                    })
                    .collect();
                drop(graph);
                let dim: HashSet<Socket> = visible.into_iter().filter(|s| self.wire_rank(*s) >= 3).collect();
                d.dim = Rc::new(dim);
            }
            _ => {}
        }
        d
    }
}

impl Render for CanvasView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.frame_begun = false;
        #[cfg(feature = "dev")]
        {
            self.harness.started = Some(std::time::Instant::now());
        }
        self.watch_visibility(window, cx);
        self.watch_space(window, cx);
        if std::mem::take(&mut self.name_new) {
            // After the menu that asked has given the keyboard back.
            cx.defer_in(window, |this, window, cx| this.open_rename(window, cx));
        }
        let root = div()
            .id("canvas-view")
            .key_context(ctx::CANVAS)
            .track_focus(&self.focus)
            .size_full()
            .relative()
            .on_drop(cx.listener(|this, drag: &crate::models::ModelDrag, window, cx| {
                let at = window.mouse_position();
                this.drop_loader(&drag.0, at, cx);
                cx.stop_propagation();
            }))
            .on_drop(cx.listener(|this, drag: &crate::assets_tab::AssetDrag, window, cx| {
                this.drop_asset(&drag.0.id, window.mouse_position(), window, cx);
                cx.stop_propagation();
            }))
            .on_drag_move(cx.listener(|this, e: &DragMoveEvent<crate::assets_tab::AssetDrag>, _, cx| {
                let name = e.drag(cx).0.name.clone();
                this.drag_asset(&name, e.event.position, cx)
            }))
            .on_drag_move(cx.listener(|this, e: &DragMoveEvent<ExternalPaths>, _, cx| this.drag_files(e.event.position, cx)))
            .on_action(cx.listener(|this, _: &actions::ZoomIn, _, cx| this.zoom_step(true, cx)))
            .on_action(cx.listener(|this, _: &actions::ZoomOut, _, cx| this.zoom_step(false, cx)))
            .on_action(cx.listener(|this, _: &actions::ZoomReset, _, cx| this.zoom_reset(cx)))
            .on_action(cx.listener(|this, _: &actions::FitView, _, cx| this.fit(cx)))
            // A field on a card has no history of its own: its text is part of the workflow's.
            .capture_action(cx.listener(|this, _: &input::Undo, window, cx| this.field_undo(true, window, cx)))
            .capture_action(cx.listener(|this, _: &input::Redo, window, cx| this.field_undo(false, window, cx)))
            .on_action(cx.listener(|this, _: &actions::Undo, _, cx| this.undo(cx)))
            .on_action(cx.listener(|this, _: &actions::Redo, _, cx| this.redo(cx)))
            .on_action(cx.listener(|this, _: &actions::Copy, _, cx| {
                this.copy(cx);
            }))
            .on_action(cx.listener(|this, _: &actions::Cut, _, cx| this.cut(cx)))
            .on_action(cx.listener(|this, _: &actions::Paste, _, cx| this.paste(cx)))
            .on_action(cx.listener(|this, _: &actions::Duplicate, _, cx| this.duplicate(cx)))
            .on_action(cx.listener(|this, _: &actions::Delete, window, cx| match this.lit_socket() {
                // The socket lit on an inputs or outputs card is what was picked last.
                Some(s) => this.remove_at(s, window, cx),
                None => this.delete(false, "Delete", cx),
            }))
            .on_action(cx.listener(|this, _: &actions::SelectAll, _, cx| this.select_all(cx)))
            .on_action(cx.listener(|this, _: &actions::ClearSelection, window, cx| this.escape(window, cx)))
            .on_action(cx.listener(|this, _: &actions::GroupNodes, _, cx| this.group(cx)))
            .on_action(cx.listener(|this, _: &crate::help::ShowNodeHelp, _, cx| this.node_help(cx)))
            .on_action(cx.listener(|this, _: &crate::help::PublishSubgraph, _, cx| this.publish_subgraph(cx)))
            .on_action(cx.listener(|this, _: &actions::UngroupNodes, _, cx| this.ungroup(cx)))
            .on_action(cx.listener(|this, _: &actions::FrameSelection, _, cx| this.frame_selection(cx)))
            .on_action(cx.listener(|this, _: &actions::BypassNodes, _, cx| this.toggle_mode(NodeMode::Bypass, cx)))
            .on_action(cx.listener(|this, _: &actions::MuteNodes, _, cx| this.toggle_mode(NodeMode::Muted, cx)))
            .on_action(cx.listener(|this, _: &actions::OpenPalette, window, cx| {
                let at = this.drop_point();
                this.open_palette(at, None, window, cx);
            }))
            .on_action(cx.listener(|this, _: &actions::ToggleHistory, _, cx| {
                this.history_open = !this.history_open;
                cx.notify();
            }));
        #[cfg(feature = "dev")]
        let root = self.harness_actions(root, cx);
        let [back, cards, over, chrome] = self.layers.clone().map(|layer| crate::kept::kept(layer, StyleRefinement::default().absolute().size_full()));
        let root = root.on_key_up(cx.listener(|this, e: &KeyUpEvent, window, cx| {
            if e.keystroke.key == "space" {
                this.release_space(window, cx);
            }
        }));
        self.node_actions(root, cx).child(back).child(self.live.clone()).child(cards).child(self.moving_on_cards(cx)).child(over).child(chrome).children(self.space_sheet(cx)).children(self.drag_mark(cx))
    }
}

impl Focusable for CanvasView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}
