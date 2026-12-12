//! The root view: title bar, dock area, status bar and the narrow-layout overlay sheets. It owns the
//! panel entities, the saved layouts and the engine bridge; graph state lives in the core session.

use gpui_kit::component::dock::{
    DockArea, DockAreaState, DockEvent, DockPlacement, DockSkin, DockToggleEvent, PanelId, PanelStyle, register_panel,
};
use leaxer_tokens::{self as tk, breakpoints::Breakpoint};
use gpui_kit::*;
use std::rc::Rc;

use crate::actions::{self, ctx};
use crate::appmode::{AppModeEvent, AppModePanel};
use crate::approvals::ApprovalCenter;
use crate::arrangement;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::chrome::{self, icon_button};
use crate::icons::{Icon, icon};
use crate::layout_store::{LAYOUT_VERSION, LayoutStore, SavedLayouts};
use crate::panels::{PanelKind, PanelSet};
use crate::models::{ModelsEvent, ModelsPanel, models_dialog, picker_popover};
use crate::start::{RecentStore, StartEvent, StartScreen};
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;
use leaxer_graph::GraphDoc;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sheet {
    Right,
}

pub struct Shell {
    bridge: Entity<EngineBridge>,
    area: Entity<DockArea>,
    panels: PanelSet,
    store: LayoutStore,
    saved: SavedLayouts,
    breakpoint: Breakpoint,
    sheet: Option<Sheet>,
    sheet_tab: PanelKind,
    save_generation: u64,
    focus: FocusHandle,
    /// App mode (the form over the graph's interface) replaces the dock area.
    app_mode: bool,
    app: Entity<AppModePanel>,
    approvals: Entity<ApprovalCenter>,
    start: Entity<StartScreen>,
    start_open: bool,
    doc_title: String,
    /// The floating Models dialog.
    models_open: bool,
    /// The loader picker popover: its panel and the window position it opens at.
    picker: Option<(Entity<ModelsPanel>, Point<Pixels>)>,
    _picker_subscription: Option<Subscription>,
    _subscriptions: Vec<Subscription>,
}

impl Shell {
    pub fn new(bridge: Entity<EngineBridge>, store: LayoutStore, canvas: CanvasOptions, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let panels = PanelSet::new(&bridge, canvas, cx);
        for kind in PanelKind::ALL {
            let set = panels.clone();
            register_panel(cx, kind.name(), move |_, _, _| set.handle(kind));
        }
        let (area, skin): (Entity<DockArea>, Rc<DockSkin>) =
            DockSkin::dock_area("leaxer", Some(LAYOUT_VERSION), window, cx);
        skin.set_panel_style(PanelStyle::TabBar, cx);

        let app = cx.new(|cx| AppModePanel::new(bridge.clone(), cx));
        let approvals = cx.new(|cx| ApprovalCenter::new(bridge.clone(), cx));
        let recent = RecentStore::in_dir(store.path().parent().unwrap_or_else(|| std::path::Path::new(".")));
        let start = cx.new(|cx| StartScreen::new(bridge.clone(), recent, cx));
        let subscriptions = vec![
            cx.subscribe(&app, |this, _, event: &AppModeEvent, cx| match event {
                AppModeEvent::ShowGraph => this.set_app_mode(false, cx),
                AppModeEvent::ShowStart => this.set_start(true, cx),
            }),
            cx.subscribe(&start, |this, _, event: &StartEvent, cx| match event {
                StartEvent::Open { graph, title, .. } => this.open_graph(graph.clone(), title.clone(), cx),
                StartEvent::Dismissed => this.set_start(false, cx),
            }),
            cx.observe(&approvals, |_, _, cx| cx.notify()),
            cx.subscribe_in(panels.models(), window, |this, _, event: &ModelsEvent, window, cx| {
                if matches!(event, ModelsEvent::Closed) {
                    this.show_models(false, window, cx);
                }
            }),
            cx.subscribe_in(panels.graph(), window, |this, _, event: &crate::canvas::CanvasEvent, window, cx| this.canvas_event(event, window, cx)),
            cx.subscribe(&area, |this, _, _: &DockEvent, cx| this.schedule_save(cx)),
            cx.subscribe(&area, |this, _, _: &DockToggleEvent, cx| this.schedule_save(cx)),
            cx.observe(&area, |_, _, cx| cx.notify()),
            cx.observe(&bridge, |_, _, cx| cx.notify()),
        ];
        let mut shell = Self {
            bridge,
            area,
            panels,
            saved: store.load(),
            store,
            breakpoint: tk::breakpoints::classify(theme::logical_width(window)),
            sheet: None,
            sheet_tab: PanelKind::Inspector,
            save_generation: 0,
            focus: cx.focus_handle(),
            app_mode: false,
            app,
            approvals,
            start,
            start_open: false,
            doc_title: "Untitled graph".to_owned(),
            models_open: false,
            picker: None,
            _picker_subscription: None,
            _subscriptions: subscriptions,
        };
        shell.install(shell.breakpoint, window, cx);
        window.focus(&shell.focus, cx);
        shell
    }

    /// Put the saved layout for `bp` in place, or the default arrangement when there is none.
    fn install(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        let restored = self.saved.get(bp).cloned().is_some_and(|state| self.load_state(state, window, cx));
        if !restored {
            self.install_default(bp, window, cx);
        }
    }

    fn load_state(&mut self, state: DockAreaState, window: &mut Window, cx: &mut Context<Self>) -> bool {
        self.area.update(cx, |area, cx| area.load(state, window, cx).is_ok())
    }

    fn install_default(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        let panels = self.panels.clone();
        self.area.update(cx, |area, cx| arrangement::install_default(area, bp, &panels, window, cx));
    }

    fn set_breakpoint(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        if bp == self.breakpoint {
            return;
        }
        self.write_layout(cx);
        self.breakpoint = bp;
        self.sheet = None;
        self.install(bp, window, cx);
        cx.notify();
    }

    /// Record the live layout for the current breakpoint (the narrow layout has none to record).
    fn write_layout(&mut self, cx: &mut Context<Self>) {
        if self.breakpoint == Breakpoint::Narrow {
            return;
        }
        let state = self.area.read(cx).dump(cx);
        self.saved.set(self.breakpoint, state);
        if let Err(e) = self.store.save(&self.saved) {
            tracing::warn!("could not save the layout to {}: {e}", self.store.path().display());
        }
    }

    /// Debounced save: only the last of a burst of layout events writes.
    fn schedule_save(&mut self, cx: &mut Context<Self>) {
        self.save_generation += 1;
        let generation = self.save_generation;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(tk::timing::LAYOUT_SAVE_DEBOUNCE).await;
            this.update(cx, |this, cx| {
                if this.save_generation == generation {
                    this.write_layout(cx);
                }
            })
            .ok();
        })
        .detach();
    }

    fn dock_open(&self, placement: DockPlacement, cx: &App) -> bool {
        self.area.read(cx).is_dock_open(placement)
    }

    fn toggle(&mut self, placement: DockPlacement, window: &mut Window, cx: &mut Context<Self>) {
        let sheet = match (self.breakpoint, placement) {
            (Breakpoint::Narrow, DockPlacement::Right) => Some(Sheet::Right),
            _ => None,
        };
        match sheet {
            Some(side) => self.sheet = if self.sheet == Some(side) { None } else { Some(side) },
            None => self.area.update(cx, |area, cx| area.toggle_dock(placement, window, cx)),
        }
        cx.notify();
    }

    /// Bring a panel into view: select its tab, open its dock (or sheet in the narrow layout).
    fn show_panel(&mut self, kind: PanelKind, window: &mut Window, cx: &mut Context<Self>) {
        let narrow = self.breakpoint == Breakpoint::Narrow;
        match (narrow, kind.home()) {
            (true, Some(DockPlacement::Right)) => {
                self.sheet = Some(Sheet::Right);
                self.sheet_tab = kind;
            }
            (_, home) => {
                let id = PanelId::from(self.panels.entity_id(kind));
                self.area.update(cx, |area, cx| {
                    if let Some(placement) = home.filter(|p| !area.is_dock_open(*p)) {
                        area.toggle_dock(placement, window, cx);
                    }
                    area.select_panel(id, window, cx);
                });
            }
        }
        cx.notify();
    }

    /// Open (or close) the Models dialog, a floating window you can drag a model out of.
    pub fn show_models(&mut self, open: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.models_open = open;
        if open {
            self.panels.models().update(cx, |panel, cx| panel.request_focus(cx));
        } else {
            // The dialog's focus handle goes away with it: put focus back so shortcuts keep working.
            window.focus(&self.focus, cx);
        }
        cx.notify();
    }

    /// Open the model picker for one loader kind at a window position. The canvas calls this from a
    /// loader node's model field; the choice comes back as a `ModelsEvent::Picked` note on the log.
    pub fn show_model_picker(&mut self, kind: &str, current: Option<String>, at: Point<Pixels>, target: Option<crate::canvas::InputTarget>, window: &mut Window, cx: &mut Context<Self>) {
        let bridge = self.bridge.clone();
        let kind = kind.to_owned();
        let panel = cx.new(|cx| ModelsPanel::picker(bridge, kind, current, cx));
        self._picker_subscription = Some(cx.subscribe_in(&panel, window, move |this, _, event: &ModelsEvent, window, cx| match event {
            ModelsEvent::Picked(entry) => {
                let text = format!("model picked: {} ({})", entry.name, entry.detected.kind);
                tracing::info!("{text}");
                this.bridge.update(cx, |b, cx| b.note(crate::bridge::Severity::Info, "models", text, cx));
                if let Some(target) = &target {
                    this.panels.graph().update(cx, |canvas, cx| canvas.apply_model(target, entry, cx));
                }
            }
            ModelsEvent::Closed => this.close_picker(window, cx),
            ModelsEvent::AddLoader(_) => {}
        }));
        let focus = panel.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        self.picker = Some((panel, at));
        cx.notify();
    }

    /// What the canvas asks for: the log, the model picker for a loader input, the mask painter.
    fn canvas_event(&mut self, event: &crate::canvas::CanvasEvent, window: &mut Window, cx: &mut Context<Self>) {
        use crate::canvas::CanvasEvent;
        match event {
            CanvasEvent::ShowLog => self.show_panel(PanelKind::Log, window, cx),
            CanvasEvent::PickModel { target, kind, current, at } => self.show_model_picker(kind, current.clone(), *at, Some(target.clone()), window, cx),
            CanvasEvent::PaintMask { image, .. } => {
                // The mask painter lives in the output viewer: open the node's image there.
                self.show_panel(PanelKind::Outputs, window, cx);
                if let Some(image) = image {
                    self.panels.drop_files(std::slice::from_ref(image), cx);
                }
            }
        }
    }

    fn close_picker(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.picker = None;
        window.focus(&self.focus, cx);
        cx.notify();
    }

    /// Switch between the dock area and app mode.
    fn set_app_mode(&mut self, on: bool, cx: &mut Context<Self>) {
        self.app_mode = on;
        if on {
            self.app.update(cx, |app, cx| app.follow_engine(cx));
        }
        cx.notify();
    }

    pub fn set_start(&mut self, open: bool, cx: &mut Context<Self>) {
        self.start_open = open;
        if open {
            self.start.update(cx, |start, cx| start.refresh(cx));
        }
        cx.notify();
    }

    /// Show the start screen first (a fresh launch with nothing open).
    pub fn show_start_first(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_start(true, cx);
        let focus = self.start.read(cx).focus_handle().clone();
        window.focus(&focus, cx);
    }

    /// Start in app mode (launch option).
    pub fn show_app_mode(&mut self, cx: &mut Context<Self>) {
        self.set_app_mode(true, cx);
    }

    /// The start screen chose a graph: hand it to the engine as a new active document. A graph with
    /// a declared interface opens in app mode (the graph panel follows engine documents when the app
    /// lane connects it).
    fn open_graph(&mut self, graph: Arc<GraphDoc>, title: String, cx: &mut Context<Self>) {
        self.start_open = false;
        self.doc_title = title;
        let has_form = !graph.interface.inputs.is_empty();
        if let Some(engine) = self.bridge.read(cx).engine().cloned() {
            use leaxer_core::{DocSource, EngineApi};
            let source = DocSource::Json { graph: (*graph).clone() };
            crate::rt::call(
                cx,
                async move {
                    let doc = engine.open_document(source).await?;
                    engine.set_active_document(&doc)?;
                    Ok::<_, leaxer_core::CoreError>(doc)
                },
                move |this, result, cx| {
                    match result {
                        Ok(_) => {
                            this.app.update(cx, |app, cx| app.follow_engine(cx));
                            this.app_mode = has_form;
                        }
                        Err(e) => tracing::warn!("could not open the graph: {e}"),
                    }
                    cx.notify();
                },
            );
        } else {
            self.app.update(cx, |app, cx| app.set_graph(graph, cx));
            self.app_mode = has_form;
        }
        cx.notify();
    }

    fn reset_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.store.reset();
        self.saved = SavedLayouts::default();
        self.sheet = None;
        self.install_default(self.breakpoint, window, cx);
        cx.notify();
    }

    fn quit(&mut self, cx: &mut Context<Self>) {
        self.write_layout(cx);
        cx.quit();
    }
}

impl Render for Shell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bp = tk::breakpoints::classify(theme::logical_width(window));
        if bp != self.breakpoint {
            cx.defer_in(window, move |this, window, cx| this.set_breakpoint(bp, window, cx));
        }
        let narrow = self.breakpoint == Breakpoint::Narrow;
        let content = div()
            .flex_1()
            .min_h_0()
            .w_full()
            .relative()
            .child(if self.app_mode { self.app.clone().into_any_element() } else { self.area.clone().into_any_element() })
            .children(self.sheet.filter(|_| !self.app_mode).map(|side| self.render_sheet(side, cx)))
            .children(self.start_open.then(|| self.start.clone()));

        div()
            .id("shell")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .size_full()
            .relative()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .on_drop(cx.listener(|this, drag: &crate::models::ModelDrag, _, cx| {
                PanelSet::loader_requested(&this.bridge, &drag.0, "a drop on the window", cx);
            }))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                this.show_panel(PanelKind::Outputs, window, cx);
                this.panels.drop_files(paths.paths(), cx);
            }))
            .on_action(cx.listener(|this, _: &actions::Quit, _, cx| this.quit(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleRightDock, w, cx| this.toggle(DockPlacement::Right, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleBottomDock, w, cx| this.toggle(DockPlacement::Bottom, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ResetLayout, w, cx| this.reset_layout(w, cx)))
            .on_action(cx.listener(|this, _: &actions::CloseOverlay, window, cx| {
                // The loader picker first, else the Models dialog.
                if this.picker.is_some() {
                    this.close_picker(window, cx);
                } else {
                    this.show_models(false, window, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &actions::ShowGraph, w, cx| this.show_panel(PanelKind::Graph, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowOutputs, w, cx| this.show_panel(PanelKind::Outputs, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowInspector, w, cx| this.show_panel(PanelKind::Inspector, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowQueue, w, cx| this.show_panel(PanelKind::Queue, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ShowModels, w, cx| {
                let open = !this.models_open;
                this.show_models(open, w, cx);
            }))
            .on_action(cx.listener(|this, _: &actions::ShowLog, w, cx| this.show_panel(PanelKind::Log, w, cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleAppMode, _, cx| {
                let on = !this.app_mode;
                this.set_app_mode(on, cx);
            }))
            .on_action(cx.listener(|this, _: &actions::ShowStart, w, cx| {
                this.show_start_first(w, cx);
            }))
            .on_action(cx.listener(|this, _: &actions::ShowApprovals, _, cx| this.approvals.update(cx, |a, cx| a.open_settings(cx))))
            .child(self.render_title_bar(narrow, cx))
            .child(content)
            .child(self.render_status_bar(window, cx))
            .children(self.models_open.then(|| {
                let weak = cx.entity().downgrade();
                models_dialog(self.panels.models(), move |w, cx| {
                    weak.update(cx, |this, cx| this.show_models(false, w, cx)).ok();
                })
            }))
            .children(self.picker.as_ref().map(|(panel, at)| {
                let weak = cx.entity().downgrade();
                picker_popover(panel, *at, move |window, cx| {
                    weak.update(cx, |this, cx| this.close_picker(window, cx)).ok();
                })
            }))
            .child(self.approvals.clone())
    }
}

impl Shell {
    fn dock_button(&self, id: &'static str, glyph: Icon, placement: DockPlacement, sheet: Sheet, cx: &mut Context<Self>) -> Stateful<Div> {
        let active = match self.breakpoint {
            Breakpoint::Narrow if placement != DockPlacement::Bottom => self.sheet == Some(sheet),
            _ => self.dock_open(placement, cx),
        };
        icon_button(id, glyph, active, true)
            .on_click(cx.listener(move |this, _, window, cx| this.toggle(placement, window, cx)))
    }

    fn render_title_bar(&self, _narrow: bool, cx: &mut Context<Self>) -> impl IntoElement {
        let has_engine = self.bridge.read(cx).engine().is_some();
        chrome::bar(true)
            .h(chrome::title_bar_height())
            .child(icon(Icon::Graph, tk::Size::Icon, tk::ColorRole::Accent))
            .child(div().type_role(tk::TypeRole::Title).child("Leaxer"))
            .child(div().flex_1().flex().justify_center().text_color(theme::color(tk::ColorRole::Muted)).child(self.doc_title.clone()))
            .child(text_button("start", "Start", self.start_open, true).on_click(cx.listener(|this, _, w, cx| {
                let open = !this.start_open;
                if open {
                    this.show_start_first(w, cx);
                } else {
                    this.set_start(false, cx);
                }
            })))
            .child(text_button("app-mode", "App mode", self.app_mode, true).on_click(cx.listener(|this, _, _, cx| {
                let on = !this.app_mode;
                this.set_app_mode(on, cx);
            })))
            .child(icon_button("run", Icon::Play, false, has_engine))
            .child(self.dock_button("toggle-bottom", Icon::DockBottom, DockPlacement::Bottom, Sheet::Right, cx))
            .child(self.dock_button("toggle-right", Icon::DockRight, DockPlacement::Right, Sheet::Right, cx))
    }

    fn render_status_bar(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bridge = self.bridge.read(cx);
        let (engine, ink) = match (bridge.engine().is_some(), bridge.is_connected()) {
            (true, true) => ("engine attached", tk::ColorRole::Ok),
            (false, true) => ("event feed attached", tk::ColorRole::Ok),
            (_, false) if bridge.events_seen() > 0 => ("event stream closed", tk::ColorRole::Warn),
            _ => ("no engine", tk::ColorRole::Faint),
        };
        let width = theme::logical_width(window).round() as i32;
        let layout = match self.breakpoint {
            Breakpoint::Wide => "wide",
            Breakpoint::Medium => "medium",
            Breakpoint::Narrow => "narrow",
        };
        chrome::bar(false)
            .h(chrome::status_bar_height())
            .child(icon(Icon::Plug, tk::Size::IconSmall, ink))
            .child(chrome::status_text(engine))
            .child(chrome::status_text(format!("{} events", bridge.events_seen())))
            .child(div().flex_1())
            .child(
                div()
                    .id("models-badge")
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, w, cx| {
                        let open = !this.models_open;
                        this.show_models(open, w, cx);
                    }))
                    .child(chrome::status_text("Models")),
            )
            .child(self.approvals_badge(cx))
            .child(chrome::status_text(format!("{layout} layout, {width} px")))
    }

    /// "Approvals" in the status bar: a warning count while requests wait, otherwise the entry to the
    /// remembered approvals.
    fn approvals_badge(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let waiting = self.approvals.read(cx).waiting();
        let label = if waiting > 0 { format!("{waiting} approval{} waiting", if waiting == 1 { "" } else { "s" }) } else { "Approvals".to_owned() };
        let ink = if waiting > 0 { tk::ColorRole::Warn } else { tk::ColorRole::Muted };
        div()
            .id("approvals-badge")
            .cursor_pointer()
            .on_click(cx.listener(|this, _, _, cx| this.approvals.update(cx, |a, cx| a.open_settings(cx))))
            .child(chrome::status_text(label).text_color(theme::color(ink)))
    }

    fn render_sheet(&self, side: Sheet, cx: &mut Context<Self>) -> impl IntoElement {
        let scrim = div()
            .id("sheet-scrim")
            .absolute()
            .inset_0()
            .bg(theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(0.35)))
            .on_click(cx.listener(|this, _, _, cx| {
                this.sheet = None;
                cx.notify();
            }));
        let sheet = chrome::sheet(side == Sheet::Right);
        let sheet = match side {
            Sheet::Right => {
                let tab = |kind: PanelKind, cx: &mut Context<Self>| {
                    icon_button(kind.name(), kind.icon(), self.sheet_tab == kind, true)
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.sheet_tab = kind;
                            cx.notify();
                        }))
                };
                let strip = chrome::bar(true)
                    .h(chrome::title_bar_height())
                    .child(tab(PanelKind::Inspector, cx))
                    .child(div().type_role(tk::TypeRole::Title).child(self.sheet_tab.title()));
                sheet.child(strip).child(div().flex_1().min_h_0().child(self.panels.view(self.sheet_tab)))
            }
        };
        div().absolute().inset_0().child(scrim).child(sheet)
    }
}
