//! The five dockable panels. The graph panel is the node canvas (A2); the others are placeholders
//! with their real identity (name, title, icon, key context) until later packages replace the body,
//! keeping `PanelKind` as the stable id that the persisted layout refers to.

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent, panel_handle};
use gpui_kit::*;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::actions::ctx;
use crate::bridge::{BridgeEvent, EngineBridge, Severity};
use crate::logs::LogPanel;
use crate::runs::QueuePanel;
use crate::models::{ModelsEvent, ModelsPanel};
use crate::canvas::{CanvasOptions, CanvasView, InputTarget};
use crate::icons::Icon;
use crate::viewer::{OutputsPanel, ViewerEvent};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PanelKind {
    Graph,
    Outputs,
    Queue,
    Models,
    Log,
}

impl PanelKind {
    pub const ALL: [PanelKind; 5] = [
        PanelKind::Graph,
        PanelKind::Outputs,
        PanelKind::Queue,
        PanelKind::Models,
        PanelKind::Log,
    ];

    /// The persisted panel name. Never change one once shipped.
    pub fn name(self) -> &'static str {
        match self {
            PanelKind::Graph => "graft.graph",
            PanelKind::Outputs => "graft.outputs",
            PanelKind::Queue => "graft.queue",
            PanelKind::Models => "graft.models",
            PanelKind::Log => "graft.log",
        }
    }

    pub fn from_name(name: &str) -> Option<PanelKind> {
        PanelKind::ALL.into_iter().find(|k| k.name() == name)
    }

    pub fn title(self) -> &'static str {
        match self {
            PanelKind::Graph => "Graph",
            PanelKind::Outputs => "Outputs",
            PanelKind::Queue => "Queue",
            PanelKind::Models => "Models",
            PanelKind::Log => "Log",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            PanelKind::Graph => Icon::Graph,
            PanelKind::Outputs => Icon::Gallery,
            PanelKind::Queue => Icon::List,
            PanelKind::Models => Icon::Stack,
            PanelKind::Log => Icon::Terminal,
        }
    }

    /// The dock that holds this panel in the docked arrangements (the graph is the centre).
    pub fn home(self) -> Option<gpui_kit::component::dock::DockPlacement> {
        use gpui_kit::component::dock::DockPlacement::Bottom;
        match self {
            PanelKind::Graph => None,
            PanelKind::Models => None,
            PanelKind::Outputs => Some(Bottom),
            PanelKind::Queue | PanelKind::Log => Some(Bottom),
        }
    }

    pub fn key_context(self) -> &'static str {
        match self {
            PanelKind::Graph => ctx::CANVAS,
            PanelKind::Outputs => ctx::OUTPUTS,
            PanelKind::Queue => ctx::QUEUE,
            PanelKind::Models => ctx::MODELS,
            PanelKind::Log => ctx::LOG,
        }
    }
}

impl EventEmitter<PanelEvent> for CanvasView {}

impl BasePanel for CanvasView {
    fn panel_name(&self) -> &'static str {
        PanelKind::Graph.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for CanvasView {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(PanelKind::Graph.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Graph.title()
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }

    /// The graph fills the centre without a title bar.
    fn title_bar(&self, _: &App) -> bool {
        false
    }
}

/// The panel entities, built once per window and reused across arrangements.
#[derive(Clone)]
pub struct PanelSet {
    graph: Entity<CanvasView>,
    outputs: Entity<OutputsPanel>,
    models: Entity<ModelsPanel>,
    log: Entity<LogPanel>,
    queue: Entity<QueuePanel>,
    /// The mask input the painter was opened from; a saved mask goes there.
    mask_target: Rc<RefCell<Option<InputTarget>>>,
}

impl PanelSet {
    pub fn new(bridge: &Entity<EngineBridge>, canvas: CanvasOptions, cx: &mut App) -> Self {
        let engine = bridge.read(cx).engine().cloned();
        let graph = cx.new(|cx| CanvasView::with_engine(canvas, engine, cx));
        let outputs = cx.new(|cx| OutputsPanel::new(bridge.clone(), cx));
        let mask_target: Rc<RefCell<Option<InputTarget>>> = Rc::default();
        let (canvas, target) = (graph.clone(), mask_target.clone());
        cx.subscribe(&outputs, move |_, event: &ViewerEvent, cx| {
            tracing::info!(?event, "viewer event");
            match event {
                ViewerEvent::ReuseSeed { node, seed, .. } => canvas.update(cx, |view, cx| view.reuse_seed(node, *seed, cx)),
                ViewerEvent::RestoreGraph { graph, .. } => canvas.update(cx, |view, cx| view.open_workflow((**graph).clone(), None, cx)),
                ViewerEvent::MaskSaved { path, .. } => {
                    if let Some(target) = target.borrow_mut().take() {
                        canvas.update(cx, |view, cx| view.apply_file_input(&target, path, cx));
                    }
                }
            }
        })
        .detach();
        let models = cx.new(|cx| ModelsPanel::new(bridge.clone(), cx));
        let (note_bridge, note_graph) = (bridge.clone(), graph.clone());
        cx.subscribe(&models, move |_, event: &ModelsEvent, cx| match event {
            ModelsEvent::AddLoader(request) => Self::add_loader(&note_bridge, &note_graph, request, None, "the Add loader button", cx),
            ModelsEvent::Download { plugin, model } => note_bridge.update(cx, |b, cx| b.download_model_clicked(plugin, model, cx)),
            ModelsEvent::Picked(_) | ModelsEvent::Closed => {}
        })
        .detach();
        let log = cx.new(|cx| LogPanel::new(bridge.clone(), cx));
        let queue = cx.new(|cx| QueuePanel::new(bridge.clone(), graph.clone(), cx));
        // Run events reach the canvas for its node hover cards.
        let canvas = graph.clone();
        cx.subscribe(bridge, move |_, event: &BridgeEvent, cx| {
            match &*event.0 {
                graft_core::EngineEvent::Run { run } => canvas.update(cx, |view, cx| view.on_run_event(run, cx)),
                other => canvas.update(cx, |view, cx| view.on_engine_event(other, cx)),
            }
        })
        .detach();
        Self { graph, outputs, models, log, queue, mask_target }
    }

    /// A loader was asked for (button or drop): the graph panel adds the node (one undoable edit,
    /// at `at` in window coordinates or the canvas centre) and the log says what happened.
    pub fn add_loader(
        bridge: &Entity<EngineBridge>,
        graph: &Entity<CanvasView>,
        request: &crate::models::LoaderRequest,
        at: Option<Point<Pixels>>,
        via: &str,
        cx: &mut App,
    ) {
        let result = graph.update(cx, |canvas, cx| canvas.add_loader(request, at, cx));
        let (severity, text) = match result {
            Ok(id) => (Severity::Info, format!("added {} ({id}) with {} through {via}", request.node_type, request.model.name)),
            Err(e) => (Severity::Warn, format!("could not add the loader for {} through {via}: {e}", request.model.name)),
        };
        tracing::info!("{text}");
        bridge.update(cx, |b, cx| b.note(severity, "models", text, cx));
    }

    /// A model picked in the picker popover: set it on the selected loader node.
    pub fn model_picked(&self, bridge: &Entity<EngineBridge>, entry: &graft_registry::ModelEntry, cx: &mut App) {
        let (severity, text) = match crate::models::LoaderRequest::for_entry(entry) {
            None => (Severity::Warn, format!("{} has no loader node", entry.name)),
            Some(request) => match self.graph.update(cx, |canvas, cx| canvas.set_loader_model(&request, cx)) {
                Ok(id) => (Severity::Info, format!("set {} on {id}", entry.name)),
                Err(e) => (Severity::Warn, format!("model {} not set: {e}", entry.name)),
            },
        };
        tracing::info!("{text}");
        bridge.update(cx, |b, cx| b.note(severity, "models", text, cx));
    }

    /// The model kind of the selected loader node, for opening its picker.
    pub fn selected_loader_kind(&self, cx: &App) -> Option<&'static str> {
        self.graph.read(cx).selected_loader().map(|(_, kind)| kind)
    }

    /// Files dropped on the window: the outputs panel opens them (and restores an embedded graph).
    pub fn drop_files(&self, paths: &[std::path::PathBuf], cx: &mut App) {
        self.outputs.update(cx, |panel, cx| panel.drop_paths(paths, cx));
    }

    /// The mask painter's hand-off: open `path` in the outputs panel for painting, without the
    /// graph restore a dropped file gets.
    pub fn paint_file(&self, path: &std::path::Path, cx: &mut App) {
        self.outputs.update(cx, |panel, cx| panel.open_for_painting(path.to_path_buf(), cx));
    }

    pub fn entity_id(&self, kind: PanelKind) -> EntityId {
        match kind {
            PanelKind::Graph => self.graph.entity_id(),
            PanelKind::Outputs => self.outputs.entity_id(),
            PanelKind::Models => self.models.entity_id(),
            PanelKind::Log => self.log.entity_id(),
            PanelKind::Queue => self.queue.entity_id(),
        }
    }

    /// The painter opens for this mask input: remember it for the mask the painter saves.
    pub fn set_mask_target(&self, target: Option<InputTarget>) {
        *self.mask_target.borrow_mut() = target;
    }

    pub fn graph(&self) -> &Entity<CanvasView> {
        &self.graph
    }

    pub fn models(&self) -> &Entity<ModelsPanel> {
        &self.models
    }

    pub fn view(&self, kind: PanelKind) -> AnyView {
        match kind {
            PanelKind::Graph => self.graph.clone().into(),
            PanelKind::Outputs => self.outputs.clone().into(),
            PanelKind::Models => self.models.clone().into(),
            PanelKind::Log => self.log.clone().into(),
            PanelKind::Queue => self.queue.clone().into(),
        }
    }

    pub fn handle(&self, kind: PanelKind) -> Arc<dyn gpui_kit::component::dock::BasePanelView> {
        match kind {
            PanelKind::Graph => panel_handle(self.graph.clone()),
            PanelKind::Outputs => panel_handle(self.outputs.clone()),
            PanelKind::Models => panel_handle(self.models.clone()),
            PanelKind::Log => panel_handle(self.log.clone()),
            PanelKind::Queue => panel_handle(self.queue.clone()),
        }
    }
}
