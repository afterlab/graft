//! The six dockable panels. In A1 each is a placeholder with its real identity (name, title, icon,
//! key context); later packages replace the body, keeping `PanelKind` as the stable id that the
//! persisted layout refers to.

use gpui_kit::component::dock::{BasePanel, Panel, PanelControl, PanelEvent, panel_handle};
use gpui_kit::*;
use leaxer_tokens as tk;
use std::sync::Arc;

use crate::actions::ctx;
use crate::bridge::{EngineBridge, Severity};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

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
        use gpui_kit::component::dock::DockPlacement::{Bottom, Left, Right};
        match self {
            PanelKind::Graph => None,
            PanelKind::Models => Some(Left),
            PanelKind::Inspector | PanelKind::Outputs => Some(Right),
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
            PanelKind::Log => self.log_lines(cx).into_any_element(),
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

    fn log_lines(&self, cx: &App) -> impl IntoElement {
        let bridge = self.bridge.read(cx);
        let rows = bridge.log().rev().take(200).collect::<Vec<_>>().into_iter().rev().map(|line| {
            let ink = match line.severity {
                Severity::Info => tk::ColorRole::Muted,
                Severity::Warn => tk::ColorRole::Warn,
                Severity::Error => tk::ColorRole::Error,
            };
            div()
                .flex()
                .gap(theme::px_space(tk::Space::S))
                .child(div().w(theme::px_size(tk::Size::PropertiesLabelWidth)).flex_none().text_color(theme::color(tk::ColorRole::Faint)).child(line.source.clone()))
                .child(div().text_color(theme::color(ink)).child(line.message.clone()))
        });
        div()
            .id("log-lines")
            .size_full()
            .overflow_y_scroll()
            .p(theme::px_space(tk::Space::S))
            .type_role(tk::TypeRole::Value)
            .flex()
            .flex_col()
            .children(rows)
    }
}

/// The six panel entities, built once per window and reused across arrangements.
#[derive(Clone)]
pub struct PanelSet {
    items: Vec<(PanelKind, Entity<PlaceholderPanel>)>,
}

impl PanelSet {
    pub fn new(bridge: &Entity<EngineBridge>, cx: &mut App) -> Self {
        let items = PanelKind::ALL
            .into_iter()
            .map(|kind| (kind, cx.new(|cx| PlaceholderPanel::new(kind, bridge.clone(), cx))))
            .collect();
        Self { items }
    }

    pub fn entity(&self, kind: PanelKind) -> Entity<PlaceholderPanel> {
        self.items.iter().find(|(k, _)| *k == kind).map(|(_, e)| e.clone()).expect("every kind is built")
    }

    pub fn handle(&self, kind: PanelKind) -> Arc<dyn gpui_kit::component::dock::BasePanelView> {
        panel_handle(self.entity(kind))
    }
}
