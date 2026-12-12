//! The six dockable panels. The graph panel is the node canvas (A2); the others are placeholders
//! with their real identity (name, title, icon, key context) until later packages replace the body,
//! keeping `PanelKind` as the stable id that the persisted layout refers to.

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent, panel_handle};
use gpui_kit::*;
use leaxer_tokens as tk;
use std::sync::Arc;

use crate::actions::ctx;
use crate::bridge::{EngineBridge, Severity};
use crate::logs::LogPanel;
use crate::models::{ModelsEvent, ModelsPanel};
use crate::canvas::{CanvasOptions, CanvasView};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::viewer::{OutputsPanel, ViewerEvent};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PanelKind {
    Graph,
    Outputs,
    Inspector,
    Queue,
    Models,
    Log,
}

impl PanelKind {
    pub const ALL: [PanelKind; 6] = [
        PanelKind::Graph,
        PanelKind::Outputs,
        PanelKind::Inspector,
        PanelKind::Queue,
        PanelKind::Models,
        PanelKind::Log,
    ];

    /// The persisted panel name. Never change one once shipped.
    pub fn name(self) -> &'static str {
        match self {
            PanelKind::Graph => "leaxer.graph",
            PanelKind::Outputs => "leaxer.outputs",
            PanelKind::Inspector => "leaxer.inspector",
            PanelKind::Queue => "leaxer.queue",
            PanelKind::Models => "leaxer.models",
            PanelKind::Log => "leaxer.log",
        }
    }

    pub fn from_name(name: &str) -> Option<PanelKind> {
        PanelKind::ALL.into_iter().find(|k| k.name() == name)
    }

    pub fn title(self) -> &'static str {
        match self {
            PanelKind::Graph => "Graph",
            PanelKind::Outputs => "Outputs",
            PanelKind::Inspector => "Inspector",
            PanelKind::Queue => "Queue",
            PanelKind::Models => "Models",
            PanelKind::Log => "Log",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            PanelKind::Graph => Icon::Graph,
            PanelKind::Outputs => Icon::Gallery,
            PanelKind::Inspector => Icon::Sliders,
            PanelKind::Queue => Icon::List,
            PanelKind::Models => Icon::Stack,
            PanelKind::Log => Icon::Terminal,
        }
    }

    /// The dock that holds this panel in the docked arrangements (the graph is the centre).
    pub fn home(self) -> Option<gpui_kit::component::dock::DockPlacement> {
        use gpui_kit::component::dock::DockPlacement::{Bottom, Right};
        match self {
            PanelKind::Graph => None,
            PanelKind::Models => None,
            PanelKind::Inspector => Some(Right),
            PanelKind::Outputs => Some(Bottom),
            PanelKind::Queue | PanelKind::Log => Some(Bottom),
        }
    }

    pub fn key_context(self) -> &'static str {
        match self {
            PanelKind::Graph => ctx::CANVAS,
            PanelKind::Outputs => ctx::OUTPUTS,
            PanelKind::Inspector => ctx::INSPECTOR,
            PanelKind::Queue => ctx::QUEUE,
            PanelKind::Models => ctx::MODELS,
            PanelKind::Log => ctx::LOG,
        }
    }

    fn empty_state(self) -> &'static str {
        match self {
            PanelKind::Graph => "No graph open. Press Space to add a node.",
            PanelKind::Outputs => "Finished images and their manifests appear here.",
            PanelKind::Inspector => "Select a node to edit its inputs.",
            PanelKind::Queue => "No jobs yet.",
            PanelKind::Models => "Model folders are scanned when the engine starts.",
            PanelKind::Log => "",
        }
    }
}

pub struct PlaceholderPanel {
    kind: PanelKind,
    focus: FocusHandle,
    bridge: Entity<EngineBridge>,
}

impl PlaceholderPanel {
    pub fn new(kind: PanelKind, bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        cx.observe(&bridge, |_, _, cx| cx.notify()).detach();
        Self { kind, focus: cx.focus_handle(), bridge }
    }

    pub fn kind(&self) -> PanelKind {
        self.kind
    }
}

impl EventEmitter<PanelEvent> for PlaceholderPanel {}

impl Focusable for PlaceholderPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for PlaceholderPanel {
    fn panel_name(&self) -> &'static str {
        self.kind.name()
    }

    /// Docks are toggled, panels are not closed: the layout stays well formed.
    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for PlaceholderPanel {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(self.kind.title().into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .child(icon(self.kind.icon(), tk::Size::IconSmall, tk::ColorRole::Muted))
            .child(self.kind.title())
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }

    /// The graph fills the centre without a title bar.
    fn title_bar(&self, _: &App) -> bool {
        self.kind != PanelKind::Graph
    }
}

impl Render for PlaceholderPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = match self.kind {
            PanelKind::Queue => self.queue_summary(cx).into_any_element(),
            _ => self.empty(self.kind.empty_state()).into_any_element(),
        };
        let background = match self.kind {
            PanelKind::Graph => tk::ColorRole::Canvas,
            _ => tk::ColorRole::Surface,
        };
        div()
            .id(self.kind.name())
            .key_context(self.kind.key_context())
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(body)
    }
}

impl PlaceholderPanel {
    fn empty(&self, text: &'static str) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(theme::px_space(tk::Space::S))
            .text_color(theme::color(tk::ColorRole::Faint))
            .child(icon(self.kind.icon(), tk::Size::IconLarge, tk::ColorRole::Faint))
            .child(div().type_role(tk::TypeRole::Ui).child(text))
    }

    fn queue_summary(&self, cx: &App) -> impl IntoElement {
        let bridge = self.bridge.read(cx);
        let (active, finished) = (bridge.jobs_active(), bridge.jobs_finished());
        if active == 0 && finished == 0 {
            return self.empty(self.kind.empty_state()).into_any_element();
        }
        div()
            .p(theme::px_space(tk::Space::M))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(div().child(format!("Running: {active}")).type_role(tk::TypeRole::Value))
            .child(div().child(format!("Finished: {finished}")).type_role(tk::TypeRole::Value))
            .into_any_element()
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

/// The six panel entities, built once per window and reused across arrangements.
#[derive(Clone)]
pub struct PanelSet {
    graph: Entity<CanvasView>,
    outputs: Entity<OutputsPanel>,
    models: Entity<ModelsPanel>,
    log: Entity<LogPanel>,
    others: Vec<(PanelKind, Entity<PlaceholderPanel>)>,
}

impl PanelSet {
    pub fn new(bridge: &Entity<EngineBridge>, canvas: CanvasOptions, cx: &mut App) -> Self {
        let graph = cx.new(|cx| CanvasView::new(canvas, cx));
        let others = PanelKind::ALL
            .into_iter()
            .filter(|k| !matches!(k, PanelKind::Graph | PanelKind::Outputs | PanelKind::Models | PanelKind::Log))
            .map(|kind| (kind, cx.new(|cx| PlaceholderPanel::new(kind, bridge.clone(), cx))))
            .collect();
        let outputs = cx.new(|cx| OutputsPanel::new(bridge.clone(), cx));
        cx.subscribe(&outputs, |_, event: &ViewerEvent, _| tracing::info!(?event, "viewer event")).detach();
        let models = cx.new(|cx| ModelsPanel::new(bridge.clone(), cx));
        let (note_bridge, note_graph) = (bridge.clone(), graph.clone());
        cx.subscribe(&models, move |_, event: &ModelsEvent, cx| match event {
            ModelsEvent::AddLoader(request) => Self::add_loader(&note_bridge, &note_graph, request, None, "the Add loader button", cx),
            ModelsEvent::Picked(_) | ModelsEvent::Closed => {}
        })
        .detach();
        let log = cx.new(|cx| LogPanel::new(bridge.clone(), cx));
        Self { graph, outputs, models, log, others }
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
    pub fn model_picked(&self, bridge: &Entity<EngineBridge>, entry: &leaxer_registry::ModelEntry, cx: &mut App) {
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

    fn placeholder(&self, kind: PanelKind) -> &Entity<PlaceholderPanel> {
        self.others.iter().find(|(k, _)| *k == kind).map(|(_, e)| e).expect("every kind is built")
    }

    /// Files dropped on the window: the outputs panel opens them (and restores an embedded graph).
    pub fn drop_files(&self, paths: &[std::path::PathBuf], cx: &mut App) {
        self.outputs.update(cx, |panel, cx| panel.drop_paths(paths, cx));
    }

    pub fn entity_id(&self, kind: PanelKind) -> EntityId {
        match kind {
            PanelKind::Graph => self.graph.entity_id(),
            PanelKind::Outputs => self.outputs.entity_id(),
            PanelKind::Models => self.models.entity_id(),
            PanelKind::Log => self.log.entity_id(),
            _ => self.placeholder(kind).entity_id(),
        }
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
            _ => self.placeholder(kind).clone().into(),
        }
    }

    pub fn handle(&self, kind: PanelKind) -> Arc<dyn gpui_kit::component::dock::BasePanelView> {
        match kind {
            PanelKind::Graph => panel_handle(self.graph.clone()),
            PanelKind::Outputs => panel_handle(self.outputs.clone()),
            PanelKind::Models => panel_handle(self.models.clone()),
            PanelKind::Log => panel_handle(self.log.clone()),
            _ => panel_handle(self.placeholder(kind).clone()),
        }
    }
}
