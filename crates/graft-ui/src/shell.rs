//! The root view: the menu row, the dock area (left sidebar, workspace with the bottom panel under it,
//! right sidebar) and the status bar. It owns the panel entities, the saved layouts and the engine
//! bridge; graph state lives in the core session of each workflow.

use gpui_kit::component::dock::{
    DockArea, DockAreaState, DockEvent, DockPlacement, register_panel,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, breakpoints::Breakpoint};

use crate::actions::{self, ctx};
use crate::approvals::ApprovalCenter;
use crate::arrangement::{self, Arrangement, PanelMove};
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::chrome;
use crate::icons::{Icon, icon};
use crate::layout_store::{LayoutStore, SavedLayouts};
use crate::models::{ModelPicker, ModelsClosed, picker_popover};
use crate::panels::{PanelKind, PanelSet};
use crate::runs;
use crate::setup::SetupScreen;
use crate::start::{RecentStore, StartEvent, StartScreen};
use crate::theme::{self, StyledExt};
use graft_graph::GraphDoc;
use std::sync::Arc;

#[cfg(test)]
mod asset_tests;
#[cfg(test)]
mod batch_tests;
#[cfg(test)]
mod copy_tests;
#[cfg(test)]
mod dock_tests;
#[cfg(test)]
mod elsewhere_tests;
#[cfg(test)]
mod fault_tests;
mod find_action;
#[cfg(test)]
mod find_tests;
#[cfg(test)]
mod focus_tests;
#[cfg(test)]
mod held_tests;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod name_drop_tests;
#[cfg(test)]
mod name_field_tests;
#[cfg(test)]
mod name_share_tests;
#[cfg(test)]
mod name_speed_tests;
#[cfg(test)]
mod name_tests;
#[cfg(test)]
mod page_tests;
mod picker;
#[cfg(test)]
mod plugin_tests;
pub(crate) mod publish;
#[cfg(test)]
mod recovery_tests;
#[cfg(test)]
mod rename_tests;
mod status;
#[cfg(test)]
#[path = "shell/stop_tests.rs"]
mod stop_tests;
#[cfg(test)]
mod tab_tests;
mod tabs;
#[cfg(test)]
mod template_tests;
#[cfg(test)]
mod tour_tests;

/// The questions the shell draws itself.
#[derive(Default)]
pub(crate) struct Dialogs {
    pub unsaved: crate::dialog::While,
    pub publish: crate::dialog::While,
    pub about: crate::dialog::While,
    pub prompt: crate::dialog::While,
}

pub struct Shell {
    pub(crate) bridge: Entity<EngineBridge>,
    area: Entity<DockArea>,
    pub(crate) panels: PanelSet,
    store: LayoutStore,
    saved: SavedLayouts,
    /// The open workflow tabs between sessions.
    tabs: tabs::TabKeeper,
    /// The workflow switcher, while open.
    switcher: Option<tabs::Switcher>,
    /// Find an Action, while open.
    finder: Option<Entity<crate::pick_list::PickList>>,
    pub(crate) breakpoint: Breakpoint,
    save_generation: u64,
    /// How large the user wants the regions, and the interface scale they were fitted at.
    wishes: arrangement::Wishes,
    fitted_at: f32,
    pub(crate) focus: FocusHandle,
    /// The menu bar of the top row.
    pub(crate) menu_bar: Entity<crate::menubar::MenuBar>,
    /// The floating Run widget in the canvas (Run > Run Count… puts the keyboard in its count field).
    pub(crate) run_widget: Option<Entity<crate::run_widget::RunWidget>>,
    /// The jobs this app queued.
    pub(crate) jobs: Vec<graft_engine::JobId>,
    /// Run Until Cancelled, while it goes.
    pub(crate) until: Option<crate::batch::Until>,
    /// Run requests sent and not answered yet, and a count Cancel All Runs bumps: a request answered after a
    /// cancel has its jobs cancelled at once (a Stop pressed right after Run still stops it).
    pub(crate) pending_runs: usize,
    /// Told by Stop: the Run requests still waiting for the engine are given up.
    pub(crate) stop_requests: tokio::sync::watch::Sender<()>,
    pub(crate) run_epoch: u64,
    /// Held runs on their way back into the queue: their workflow tab and how many.
    pub(crate) returning: Option<(Option<u64>, u32)>,
    /// Escape said how to stop the runs that go now.
    pub(crate) escape_told: bool,
    /// The last Run the engine refused: one status-bar line (a click pans to the node).
    pub(crate) blocked: Option<crate::canvas::RunBlock>,
    /// The interface and recipe dialog, while open.
    pub(crate) interface: Option<Entity<crate::interface::InterfaceDialog>>,
    /// The Preferences window, once it was opened.
    pub(crate) prefs: Option<crate::prefs::Open>,
    /// Window > Plugins, while open.
    pub(crate) plugins_window: Option<Entity<crate::plugins::PluginsWindow>>,
    /// The missing-plugins prompt of a workflow just opened.
    pub(crate) plugin_prompt: Option<Entity<crate::plugins::PluginPrompt>>,
    approvals: Entity<ApprovalCenter>,
    /// The first-run Python setup screen (also opened by runs that need Python).
    pub(crate) setup: Entity<SetupScreen>,
    /// Updates of an installed copy (Help > Check for Updates, the status-bar notice).
    pub(crate) updates: Entity<crate::updates::Updates>,
    start: Entity<StartScreen>,
    pub(crate) start_open: bool,
    /// The pages open as tabs beside the workflows, one of them perhaps on screen.
    pub(crate) pages: crate::pages::Pages,
    /// A notice told while the start screen covers the canvas, shown over it (with its sequence number).
    pub(crate) start_notice: (u64, Option<SharedString>),
    /// The About box, while open.
    about_open: bool,
    /// Save / Discard / Cancel before unsaved work would be lost.
    pub(crate) unsaved: Option<crate::unsaved::Unsaved>,
    /// The memory card (hover state, the last memory action).
    pub(crate) memory: crate::memory::MemoryUi,
    /// The loader picker popover: its panel and the window position it opens at.
    pub(crate) picker: Option<(Entity<ModelPicker>, Point<Pixels>)>,
    /// The bottom panel has not been open yet: it opens at the first log error (the log lines seen
    /// so far).
    pub(crate) bottom_waiting: Option<usize>,
    /// Outputs has not been shown yet: it opens by itself at the first output.
    pub(crate) outputs_waiting: bool,
    /// A panel tab is being dragged: the closed regions show their drop places.
    panel_drag: bool,
    /// The keys and the drop line of the region headers.
    pub(crate) header_keys: std::rc::Rc<crate::frame::HeaderKeys>,
    _picker_subscription: Option<Subscription>,
    /// The rows editor of an HTTP request's fields, while it is open.
    pub(crate) fields_editor: Option<Entity<crate::fields_editor::FieldsEditor>>,
    _fields_subscription: Option<Subscription>,
    /// The question before a workflow from someone else sends over the network (which sites; Run or Cancel).
    pub(crate) publish_ask: Option<publish::PublishAsk>,
    /// What the status bar said of the engine at its last news, and which news of the runs that was.
    status_seen: (u64, status::StatusSeen),
    /// Where the keyboard was before each question of the shell's own.
    pub(crate) dialogs: Dialogs,
    /// The full view of an output was open at the last draw.
    full_view: bool,
    /// The fault the queue is paused for, as it was told, and whether Graft's own parts were missing.
    pub(crate) told_faults: crate::repair::Told,
    /// Repair is at work.
    pub(crate) repairing: bool,
    _subscriptions: Vec<Subscription>,
}

impl Shell {
    pub fn new(
        bridge: Entity<EngineBridge>,
        store: LayoutStore,
        canvas: CanvasOptions,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let panels = PanelSet::new(&bridge, canvas, cx);
        crate::assets_tab::attach(panels.graph(), cx);
        let yours = crate::start::yours::of(&bridge, cx);
        yours.update(cx, |y, _| y.attach(panels.graph()));
        crate::assets_tab::at_list::follow(&bridge, cx);
        for kind in PanelKind::ALL {
            let set = panels.clone();
            register_panel(cx, kind.name(), move |_, _, _| set.handle(kind));
        }
        let header_keys = std::rc::Rc::new(crate::frame::HeaderKeys::default());
        let area = crate::frame::dock_area(
            panels.clone(),
            cx.weak_entity(),
            header_keys.clone(),
            window,
            cx,
        );

        let approvals = cx.new(|cx| ApprovalCenter::new(bridge.clone(), cx));
        let setup = cx.new(|cx| SetupScreen::new(bridge.clone(), cx));
        let data = store
            .path()
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        let updates = cx.new(|cx| crate::updates::Updates::new(data, cx));
        let recent = RecentStore::in_dir(
            store
                .path()
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".")),
        );
        let start = cx.new(|cx| StartScreen::new(bridge.clone(), recent, cx));
        let subscriptions = vec![
            cx.subscribe_in(
                &start,
                window,
                |this, _, event: &StartEvent, window, cx| match event {
                    StartEvent::Open { graph, source } => {
                        this.open_graph(graph.clone(), source.clone(), cx);
                        // The page had the keyboard, and is gone.
                        this.focus_canvas(window, cx);
                        crate::help::first_workflow(cx);
                    }
                    StartEvent::First { graph, write } => {
                        match this.tab_like(graph, cx) {
                            Some(uid) => this.show_workflow(uid, window, cx),
                            None => this.open_graph(graph.clone(), None, cx),
                        }
                        this.focus_canvas(window, cx);
                        crate::help::first_workflow(cx);
                        if !*write {
                            return;
                        }
                        let canvas = this.panels.graph().clone();
                        // Once the canvas shows it. The tour of a first workflow keeps the keyboard.
                        window.on_next_frame(move |window, cx| {
                            if !crate::help::is_open(cx) {
                                canvas.update(cx, |c, cx| c.write_prompt(window, cx));
                            }
                        });
                    }
                    StartEvent::OpenFile { path } => {
                        this.set_start(false, cx);
                        this.focus_canvas(window, cx);
                        this.open_any(path.clone(), cx);
                    }
                    StartEvent::Dismissed => {
                        this.set_start(false, cx);
                        this.focus_canvas(window, cx);
                    }
                },
            ),
            // The recent workflows changed.
            cx.observe(&start, |this, _, cx| {
                if this.panel_region_open(PanelKind::Workflows, cx) {
                    this.panels.workflows().update(cx, |w, cx| w.reload(cx));
                }
            }),
            cx.observe(&approvals, |_, _, cx| cx.notify()),
            cx.observe_global::<crate::assistant::Working>(|_, cx| cx.notify()),
            cx.observe(&setup, |_, _, cx| cx.notify()),
            cx.observe(&updates, |_, _, cx| cx.notify()),
            cx.subscribe_in(
                &updates,
                window,
                |this, _, notice: &crate::updates::UpdateNotice, window, cx| match notice {
                    crate::updates::UpdateNotice::Said(text) => this.tell(text.clone(), cx),
                    crate::updates::UpdateNotice::Failed(t) => {
                        this.ask_help("Could not check for updates", t.clone(), window, cx)
                    }
                    crate::updates::UpdateNotice::Ready(version) => {
                        this.offer_restart(version, window, cx)
                    }
                },
            ),
            cx.subscribe_in(
                &setup,
                window,
                |this, _, _: &crate::setup::SetupClosed, window, cx| this.focus_canvas(window, cx),
            ),
            cx.subscribe_in(
                panels.models(),
                window,
                |this, _, _: &ModelsClosed, window, cx| this.focus_canvas(window, cx),
            ),
            cx.subscribe_in(
                panels.graph(),
                window,
                |this, _, event: &crate::canvas::CanvasEvent, window, cx| {
                    this.canvas_event(event, window, cx)
                },
            ),
            cx.subscribe(&area, |this, _, _: &DockEvent, cx| this.schedule_save(cx)),
            cx.observe(&area, |this, _, cx| this.regions_changed(cx)),
            cx.observe_window_bounds(window, |this, window, cx| this.fit_regions(window, cx)),
            cx.subscribe_in(
                &bridge,
                window,
                |this, _, event: &crate::bridge::BridgeEvent, window, cx| {
                    this.open_outputs_on_first(&event.0, window, cx)
                },
            ),
            cx.observe_in(&bridge, window, |this, _, window, cx| {
                this.open_bottom_on_activity(window, cx);
                this.follow_until(cx);
                this.follow_queue(cx);
                this.tell_faults(cx);
                this.follow_models(cx);
                this.open_tried(window, cx);
                this.restart_if_idle(window, cx);
                this.redraw_if_said(cx);
            }),
        ];
        let mut subscriptions = subscriptions;
        // Back from Preferences: the Variable nodes' list and chips read the saved variables again.
        subscriptions.push(cx.observe_window_activation(window, |this, window, cx| {
            if window.is_window_active() {
                this.graph_do(cx, |c, cx| c.refresh_variables(cx));
            }
        }));
        // What had the keyboard is gone (a field of a card of another graph, a closed screen): it goes back to
        // the canvas, so shortcuts work without a click first. Under an open dialog it stays with the window.
        subscriptions.push(
            cx.on_focus_lost(window, |this, window, cx| match this.covered(cx) {
                true => window.focus(&this.focus, cx),
                false => this.focus_canvas(window, cx),
            }),
        );
        // Preferences goes with the main window.
        let main = window.window_handle().window_id();
        subscriptions.push(cx.on_window_closed(move |cx, closed| {
            if closed == main {
                for other in cx.windows() {
                    other.update(cx, |_, window, _| window.remove_window()).ok();
                }
            }
        }));
        let shell_handle = cx.weak_entity();
        let menu_bar = cx.new(|cx| {
            crate::menubar::MenuBar::new(panels.graph().clone(), start.clone(), shell_handle, cx)
        });
        // File dialogs start in the folder of the last workflow used.
        let last_dir = start
            .read(cx)
            .recent()
            .first()
            .and_then(|r| r.path.parent().map(std::path::Path::to_path_buf));
        panels.graph().update(cx, |c, _| c.set_last_dir(last_dir));
        // The window manager's close asks about unsaved work first, like Quit.
        let weak = cx.weak_entity();
        window.on_window_should_close(cx, move |window, cx| {
            weak.update(cx, |this, cx| this.window_should_close(window, cx))
                .unwrap_or(true)
        });
        let saved = store.load();
        let mut shell = Self {
            tabs: tabs::TabKeeper::new(store.path()),
            switcher: None,
            finder: None,
            bridge,
            area,
            panels,
            outputs_waiting: !saved.outputs_shown,
            saved,
            store,
            breakpoint: tk::breakpoints::classify(theme::logical_width(window)),
            save_generation: 0,
            wishes: Default::default(),
            fitted_at: theme::ui_scale(),
            focus: cx.focus_handle(),
            menu_bar,
            run_widget: None,
            jobs: Vec::new(),
            until: None,
            pending_runs: 0,
            stop_requests: tokio::sync::watch::channel(()).0,
            run_epoch: 0,
            returning: None,
            escape_told: false,
            blocked: None,
            interface: None,
            prefs: None,
            plugins_window: None,
            plugin_prompt: None,
            told_faults: Default::default(),
            repairing: false,
            approvals,
            setup,
            updates,
            start,
            start_open: false,
            pages: Default::default(),
            start_notice: (0, None),
            about_open: false,
            unsaved: None,
            memory: Default::default(),
            picker: None,
            bottom_waiting: None,
            panel_drag: false,
            header_keys,
            _picker_subscription: None,
            fields_editor: None,
            _fields_subscription: None,
            publish_ask: None,
            status_seen: Default::default(),
            dialogs: Dialogs::default(),
            full_view: false,
            _subscriptions: subscriptions,
        };
        // The floating Run widget lives in the canvas, which places it in its dock.
        let me = cx.entity();
        let (graph, bridge) = (shell.panels.graph().clone(), shell.bridge.clone());
        let widget = cx.new(|cx| crate::run_widget::RunWidget::new(&me, graph, bridge, window, cx));
        shell.run_widget = Some(widget.clone());
        if let Some(version) = shell.updates.update(cx, |u, _| u.take_failed()) {
            shell.say_update_failed(version, window, cx);
        }
        let extent = widget.read(cx).extent();
        shell
            .panels
            .graph()
            .update(cx, |c, _| c.set_run_widget(widget.into(), extent));
        shell
            .panels
            .workspace()
            .update(cx, |w, cx| w.attach(&me, cx));
        shell.install(shell.breakpoint, window, cx);
        shell.watch_agents(cx);
        // The canvas holds focus from the start, so the menus' editing actions reach it.
        shell.focus_canvas(window, cx);
        shell
    }

    /// Put the saved layout for `bp` in place, or the default arrangement when there is none. A window
    /// that crosses to another size class for the first time keeps what is open.
    /// Every size class has the same arrangement: one saved while panels moved in another class gets it here.
    fn install(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        self.wishes = Default::default();
        let restored = self
            .saved
            .get(bp)
            .cloned()
            .map(|state| crate::layout_store::conform(state, &self.saved.arrangement))
            .is_some_and(|state| self.load_state(state, window, cx));
        if !restored {
            let open = arrangement::REGIONS.map(|r| (r, self.region_open(r, cx)));
            self.install_default(window, cx);
            let (panels, places) = (self.panels.clone(), self.saved.arrangement.clone());
            self.area.update(cx, |area, cx| {
                for (region, _) in open.into_iter().filter(|(_, open)| *open) {
                    arrangement::set_open(area, region, true, &places, &panels, window, cx);
                }
            });
        }
        self.fit_regions(window, cx);
    }

    /// The regions as large as the user wants them, or as the window can afford.
    fn fit_regions(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.fitted_at = theme::ui_scale();
        let wishes = &mut self.wishes;
        self.area
            .update(cx, |area, cx| arrangement::fit(area, wishes, window, cx));
    }

    fn load_state(
        &mut self,
        state: DockAreaState,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        self.area
            .update(cx, |area, cx| area.load(state, window, cx).is_ok())
    }

    fn install_default(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let panels = self.panels.clone();
        self.area.update(cx, |area, cx| {
            arrangement::install_default(area, &panels, window, cx)
        });
        self.bottom_waiting = Some(self.bridge.read(cx).log_len());
    }

    /// The layout changed. A region that has been open once no longer opens by itself.
    fn regions_changed(&mut self, cx: &mut Context<Self>) {
        if self.panel_region_open(PanelKind::Queue, cx) {
            self.bottom_waiting = None;
        }
        if self.panel_shown(PanelKind::Outputs, cx) {
            self.outputs_waiting = false;
        }
        self.queue_says_it(cx);
        cx.notify();
    }

    fn set_breakpoint(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        if bp == self.breakpoint {
            return;
        }
        self.write_layout(cx);
        self.breakpoint = bp;
        self.install(bp, window, cx);
        cx.notify();
    }

    /// Record the live layout for the current breakpoint.
    pub(crate) fn write_layout(&mut self, cx: &mut Context<Self>) {
        let area = self.area.read(cx);
        self.wishes.follow(area);
        let state = crate::layout_store::sized(area.dump(cx), |region| self.wishes.of(region));
        self.saved.set(self.breakpoint, state);
        self.saved.outputs_shown = !self.outputs_waiting;
        if let Err(e) = self.store.save(&self.saved) {
            tracing::warn!(
                "could not save the layout to {}: {e}",
                self.store.path().display()
            );
        }
    }

    /// Debounced save: only the last of a burst of layout events writes.
    fn schedule_save(&mut self, cx: &mut Context<Self>) {
        self.save_generation += 1;
        let generation = self.save_generation;
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(tk::timing::LAYOUT_SAVE_DEBOUNCE)
                .await;
            this.update(cx, |this, cx| {
                if this.save_generation == generation {
                    this.write_layout(cx);
                }
            })
            .ok();
        })
        .detach();
    }

    /// Whether a region is open (the checks of View > Left Sidebar, Right Sidebar and Bottom Panel, and the
    /// menu row's buttons).
    pub(crate) fn region_open(&self, region: DockPlacement, cx: &App) -> bool {
        self.area.read(cx).is_dock_open(region)
    }

    fn toggle(&mut self, region: DockPlacement, window: &mut Window, cx: &mut Context<Self>) {
        let open = !self.region_open(region, cx);
        let (panels, places) = (self.panels.clone(), self.saved.arrangement.clone());
        self.area.update(cx, |area, cx| {
            arrangement::set_open(area, region, open, &places, &panels, window, cx)
        });
        self.fit_regions(window, cx);
        self.schedule_save(cx);
        cx.notify();
    }

    /// The panel a region shows, while it is open.
    pub(crate) fn shown_panel(&self, region: DockPlacement, cx: &App) -> Option<PanelKind> {
        let area = self.area.read(cx);
        area.is_dock_open(region).then_some(())?;
        arrangement::selected(area, region, &self.panels)
    }

    /// Where each panel is.
    pub(crate) fn arrangement(&self) -> &Arrangement {
        &self.saved.arrangement
    }

    /// The region that holds a panel now; `None` for the graph.
    pub(crate) fn region_of(&self, kind: PanelKind) -> Option<DockPlacement> {
        self.saved.arrangement.region_of(kind)
    }

    /// Whether the region that holds a panel is open.
    pub(crate) fn panel_region_open(&self, kind: PanelKind, cx: &App) -> bool {
        self.region_of(kind)
            .is_some_and(|region| self.region_open(region, cx))
    }

    /// Whether a panel is on screen: its region is open and shows it.
    pub(crate) fn panel_shown(&self, kind: PanelKind, cx: &App) -> bool {
        self.region_of(kind)
            .is_some_and(|region| self.shown_panel(region, cx) == Some(kind))
    }

    /// Dock a panel elsewhere (a dropped tab, a tab's menu): it shows in its new place, and the arrangement is
    /// kept for every size class.
    pub(crate) fn move_panel(
        &mut self,
        kind: PanelKind,
        to: PanelMove,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.panel_drag = false;
        let old = self.saved.arrangement.clone();
        let new = old.moved(kind, to);
        if new == old {
            return;
        }
        self.saved.arrangement = new.clone();
        let panels = self.panels.clone();
        self.area.update(cx, |area, cx| {
            arrangement::move_panel(area, kind, &old, &new, &panels, window, cx)
        });
        self.fit_regions(window, cx);
        tracing::info!(panel = kind.name(), ?to, "panel moved");
        self.schedule_save(cx);
        cx.notify();
    }

    /// While a panel tab is dragged: the drop place of each closed region, at its edge of the dock area.
    fn drop_places(&self, cx: &Context<Self>) -> Vec<AnyElement> {
        if !self.panel_drag {
            return Vec::new();
        }
        let area = self.area.read(cx);
        let open = |r| match area.is_dock_open(r) {
            true => area.dock_size(r).unwrap_or_default(),
            false => Pixels::ZERO,
        };
        let inset = (open(DockPlacement::Left), open(DockPlacement::Right));
        arrangement::REGIONS
            .into_iter()
            .filter(|r| !area.is_dock_open(*r))
            .map(|r| crate::frame::drop_place(r, inset, cx.weak_entity()))
            .collect()
    }

    /// A panel button of the status bar: opens the panel's region on it, switches the region to it, or
    /// closes the region when it already shows this panel.
    pub(crate) fn press_panel(
        &mut self,
        kind: PanelKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match self.region_of(kind) {
            Some(region) if self.shown_panel(region, cx) == Some(kind) => {
                self.toggle(region, window, cx)
            }
            _ => self.show_panel(kind, window, cx),
        }
    }

    /// Bring a panel into view: open its region and select it there.
    pub(crate) fn show_panel(
        &mut self,
        kind: PanelKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.leave_full_view(cx);
        let (panels, places) = (self.panels.clone(), self.saved.arrangement.clone());
        self.area.update(cx, |area, cx| {
            arrangement::show(area, kind, &places, &panels, window, cx)
        });
        self.fit_regions(window, cx);
        // What is listed from disk is read again when its panel opens.
        match kind {
            PanelKind::Workflows => panels.workflows().update(cx, |w, cx| w.reload(cx)),
            PanelKind::Outputs => panels.outputs().update(cx, |o, cx| o.refresh(cx)),
            PanelKind::Assistant => panels
                .assistant()
                .update(cx, |a, cx| a.focus_box(window, cx)),
            _ => {}
        }
        self.schedule_save(cx);
        cx.notify();
    }

    /// Ctrl+I: the Assistant with the cursor in its box; pressed there, the panel closes. A click on its tab only
    /// shows it.
    fn show_assistant(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let kind = PanelKind::Assistant;
        if !kind.enabled() {
            return;
        }
        let shown = self.panel_shown(kind, cx);
        let writing = self.panels.assistant().read(cx).box_focused(window, cx);
        if let (true, true, true, Some(region)) = (
            shown,
            writing,
            window.last_input_was_keyboard(),
            self.region_of(kind),
        ) {
            self.toggle(region, window, cx);
            self.focus_canvas(window, cx);
        } else {
            self.show_panel(kind, window, cx);
        }
    }

    /// The window's approval dialog, for the tests that ask where a question is shown.
    #[cfg(test)]
    pub(crate) fn approvals(&self) -> &Entity<ApprovalCenter> {
        &self.approvals
    }

    /// The regions of the window: tests give a sidebar another width.
    #[cfg(test)]
    pub(crate) fn area(&self) -> &Entity<DockArea> {
        &self.area
    }

    /// While the Assistant's panel is open, the question of its turn is asked there and not in the window's dialog.
    /// Questions of other agents, and of a chat that is not shown, still open the dialog.
    fn leave_question_to_chat(&self, cx: &mut Context<Self>) {
        let open = self.panel_shown(PanelKind::Assistant, cx);
        let asking = open.then(|| self.panels.assistant().read(cx).asking());
        self.approvals
            .update(cx, |dialog, cx| dialog.in_chat(asking.flatten(), cx));
    }

    /// An ask from a node, an error, the start screen or the Help menu: the panel opens with the words in its box.
    /// Nothing is sent.
    fn ask_assistant(
        &mut self,
        ask: &actions::AskAssistant,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !PanelKind::Assistant.enabled() {
            return;
        }
        // The start screen or a page covers the canvas the chat is about.
        if self.canvas_covered() {
            self.set_start(false, cx);
        }
        self.show_panel(PanelKind::Assistant, window, cx);
        let ask = crate::assistant::Ask {
            text: ask.text.clone(),
            nodes: ask.nodes.clone(),
        };
        self.panels
            .assistant()
            .update(cx, |panel, cx| panel.put(&ask, window, cx));
    }

    /// Whether the start screen or a page covers the whole canvas.
    pub(crate) fn canvas_covered(&self) -> bool {
        self.start_open || self.pages.shown().is_some()
    }

    /// What covers the canvas besides a page: the start screen, and the notices over either.
    pub(crate) fn over_canvas(&self) -> Vec<AnyElement> {
        self.start_open
            .then(|| self.start.clone().into_any_element())
            .into_iter()
            .chain(self.start_notice_toast())
            .collect()
    }

    /// Something else of the window is asked for: the full view of an output makes way.
    pub(crate) fn leave_full_view(&self, cx: &mut Context<Self>) {
        self.panels.outputs().update(cx, |o, cx| {
            o.close_full(cx);
        });
    }

    /// Focus returns to the canvas (after a dialog or menu), where the editing actions are handled, or to the page that
    /// is on screen instead.
    pub(crate) fn focus_canvas(&self, window: &mut Window, cx: &mut Context<Self>) {
        self.leave_full_view(cx);
        let page = self.pages.shown().map(|p| p.focus.clone());
        let focus = page.unwrap_or_else(|| self.panels.graph().read(cx).focus_handle(cx));
        window.focus(&focus, cx);
    }

    /// Closes what lies over the window without a focus of its own: a help page, the tour, else the About box.
    fn close_box(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if crate::help::is_open(cx) {
            crate::help::close(cx);
        } else if self.about_open {
            self.about_open = false;
        } else {
            return false;
        }
        self.focus_canvas(window, cx);
        cx.stop_propagation();
        cx.notify();
        true
    }

    /// The help page or the tour, which points at what this window has on screen now.
    fn help_overlay(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<crate::dialog::Dialog> {
        if !crate::help::is_open(cx) {
            return crate::help::overlay(Default::default(), window, cx);
        }
        let places = |canvas: &crate::canvas::CanvasView| {
            let run = canvas.run_widget_shown();
            let run = run
                .then(|| canvas.run_widget_rect(canvas.run_dock()))
                .flatten();
            (canvas.prompt_place(), run.map(|(rect, _)| rect))
        };
        let canvas = self.panels.graph().clone();
        let (prompt, run) = places(canvas.read(cx));
        // The canvas may move its view after this draw (a workflow that was just opened).
        cx.on_next_frame(window, move |_, _, cx| {
            if places(canvas.read(cx)) != (prompt, run) {
                cx.notify();
            }
        });
        let ground = crate::help::Ground {
            covered: self.covered(cx) || self.full_view || crate::dialog::is_open(window, cx),
            prompt,
            run,
        };
        crate::help::overlay(ground, window, cx)
    }

    /// Help > Take the Tour. It points at a workflow: with none on screen an example opens first.
    fn take_tour(&mut self, cx: &mut Context<Self>) {
        self.set_start(false, cx);
        self.leave_full_view(cx);
        if self.panels.graph().read(cx).is_empty() {
            let first = self.start.read(cx).first_example(cx);
            if let Some(graph) = first {
                self.open_graph(Arc::new(graph), None, cx);
            }
        }
        crate::help::begin(cx);
    }

    /// A dialog or a screen covers the canvas.
    fn covered(&self, cx: &App) -> bool {
        self.start_open
            || self.about_open
            || self.picker.is_some()
            || self.interface.is_some()
            || self.plugins_window.is_some()
            || self.plugin_prompt.is_some()
            || self.unsaved.is_some()
            || self.fields_editor.is_some()
            || self.publish_ask.is_some()
            || self.switcher.is_some()
            || self.finder.is_some()
            || self.setup.read(cx).is_open()
    }

    /// Run a command on the canvas entity (the active workflow).
    pub(crate) fn graph_do(
        &mut self,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut crate::canvas::CanvasView, &mut Context<crate::canvas::CanvasView>),
    ) {
        self.panels.graph().update(cx, f);
        cx.notify();
    }

    pub fn set_start(&mut self, open: bool, cx: &mut Context<Self>) {
        self.start_open = open;
        self.pages.leave();
        if open {
            self.leave_full_view(cx);
        }
        self.start.update(cx, |start, cx| match open {
            true => start.refresh(cx),
            false => start.closed(cx),
        });
        cx.notify();
    }

    /// Show the start screen first (a fresh launch with nothing open).
    pub fn show_start_first(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_start(true, cx);
        let focus = self.start.read(cx).focus_handle().clone();
        window.focus(&focus, cx);
    }

    /// The start screen chose a graph (a template, a recent file or a blank one): it opens as a
    /// new workflow tab.
    pub(crate) fn open_graph(
        &mut self,
        graph: Arc<GraphDoc>,
        source: Option<std::path::PathBuf>,
        cx: &mut Context<Self>,
    ) {
        self.set_start(false, cx);
        self.leave_full_view(cx);
        let doc = (*graph).clone();
        self.graph_do(cx, |c, cx| c.open_workflow(doc, source, cx));
    }

    fn reset_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.store.reset();
        self.saved = SavedLayouts::default();
        self.outputs_waiting = true;
        self.install_default(window, cx);
        cx.notify();
    }

    /// The runs that still wait or go end with Graft; the history says so.
    pub(crate) fn write_history(&mut self, cx: &mut Context<Self>) {
        let queue = self.panels.queue().clone();
        queue.update(cx, |q, cx| q.close(cx));
    }

    pub(crate) fn quit(&mut self, cx: &mut Context<Self>) {
        crate::quitting(cx);
        self.write_layout(cx);
        self.write_tabs(cx);
        self.write_history(cx);
        self.graph_do(cx, |c, _| c.give_up_unsaved());
        self.updates.update(cx, |u, _| u.on_quit());
        cx.quit();
    }
}

impl Render for Shell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        crate::frames::begin();
        self.leave_question_to_chat(cx);
        let held = self
            .dialogs
            .prompt
            .open(self.plugin_prompt.is_some(), window, cx);
        if let Some(prompt) = &self.plugin_prompt {
            prompt.update(cx, |p, _| p.held = held);
        }
        let full = self.panels.outputs().read(cx).full();
        if std::mem::replace(&mut self.full_view, full.is_some())
            && full.is_none()
            && !self.panel_shown(PanelKind::Outputs, cx)
        {
            // It was opened from the menu: the panel it would go back to is not there.
            self.focus_canvas(window, cx);
        }
        let bp = tk::breakpoints::classify(theme::logical_width(window));
        if bp != self.breakpoint {
            cx.defer_in(window, move |this, window, cx| {
                this.set_breakpoint(bp, window, cx)
            });
        } else if self.fitted_at != theme::ui_scale() {
            cx.defer_in(window, |this, window, cx| this.fit_regions(window, cx));
        }
        // A drag that ended anywhere (or was given up) leaves no drop places or lines behind.
        if !cx.has_active_drag() {
            self.panel_drag = false;
            self.header_keys.drag_ended();
        }
        let content = div()
            .flex_1()
            .min_h_0()
            .w_full()
            .relative()
            .map(|d| match full {
                Some(full) => d.child(full),
                None => d.child(self.area.clone()).children(self.drop_places(cx)),
            });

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
            .on_drop(
                cx.listener(|this, drag: &crate::models::ModelDrag, window, cx| {
                    PanelSet::add_loader(
                        &this.bridge,
                        this.panels.graph(),
                        &drag.0,
                        Some(window.mouse_position()),
                        "a drop on the window",
                        cx,
                    );
                }),
            )
            // On a panel or a bar: the asset goes to the workflow on screen.
            .on_drop(
                cx.listener(|_, drag: &crate::assets_tab::AssetDrag, window, cx| {
                    crate::assets_tab::use_in_workflow(drag.0.id.clone(), window, cx);
                }),
            )
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                this.drop_paths(paths.paths(), window, cx)
            }))
            .on_drag_move(
                cx.listener(|this, _: &DragMoveEvent<crate::frame::PanelDrag>, _, cx| {
                    if !this.panel_drag {
                        this.panel_drag = true;
                        cx.notify();
                    }
                }),
            )
            .capture_any_mouse_up(cx.listener(|this, _, _, cx| {
                this.header_keys.drag_ended();
                if std::mem::take(&mut this.panel_drag) {
                    cx.notify();
                }
            }))
            // After a key press nothing counts as under the pointer until the mouse moves, and files dragged in
            // from another program do not count as a move: without this one the drop would reach nothing.
            .on_drag_move(
                cx.listener(|_, drag: &DragMoveEvent<ExternalPaths>, window, cx| {
                    if window.last_input_was_keyboard() {
                        let moved = PlatformInput::MouseMove(drag.event.clone());
                        window.defer(cx, |window, cx| {
                            window.dispatch_event(moved, cx);
                        });
                    }
                }),
            )
            .on_action(
                cx.listener(|this, _: &actions::Quit, window, cx| this.request_quit(window, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::ToggleBottomPanel, w, cx| {
                this.toggle(DockPlacement::Bottom, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ToggleLeftSidebar, w, cx| {
                this.toggle(DockPlacement::Left, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ToggleRightSidebar, w, cx| {
                this.toggle(DockPlacement::Right, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::FindAction, w, cx| this.find_action(w, cx)))
            .on_action(
                cx.listener(|this, _: &actions::ResetLayout, w, cx| this.reset_layout(w, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::CloseOverlay, window, cx| {
                // The workflow switcher and the unsaved-changes question first, then the memory card, the loader picker, the Plugins
                // window, the interface dialog, else the About box.
                if this.close_switcher(window, cx)
                    || this.close_finder(window, cx)
                    || this.unsaved_cancel(window, cx)
                    || this.publish_cancel(window, cx)
                    || this.close_fields_editor(window, cx)
                    || this.memory_close(cx)
                {
                    // closed the switcher, the question or the card
                } else if this.picker.is_some() {
                    this.close_picker(window, cx);
                } else if this.plugins_window.is_some() {
                    this.close_plugins(window, cx);
                } else if this.interface.is_some() {
                    this.close_interface(window, cx);
                } else if !this.close_box(window, cx) {
                    // Nothing of the shell's is open: Escape belongs to what has focus (a canvas
                    // context menu, a select list), which would otherwise need a second press.
                    cx.propagate();
                }
            }))
            .on_action(
                cx.listener(|this, _: &actions::PickLoaderModel, window, cx| {
                    match this.panels.selected_loader_kind(cx) {
                        Some((kind, archs)) => {
                            let at = window.mouse_position();
                            let want = crate::models::picker::Want {
                                kind,
                                archs,
                                current: None,
                                folder: false,
                            };
                            this.show_model_picker(want, at, None, window, cx);
                        }
                        None => this.bridge.update(cx, |b, cx| {
                            b.note(
                                crate::bridge::Severity::Warn,
                                "models",
                                "select one loader node to choose its model",
                                cx,
                            )
                        }),
                    }
                }),
            )
            .on_action(cx.listener(|this, _: &actions::ShowGraph, w, cx| {
                this.pages.leave();
                this.show_panel(PanelKind::Graph, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowWorkflows, w, cx| {
                this.show_panel(PanelKind::Workflows, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowTemplates, w, cx| {
                this.show_panel(PanelKind::Templates, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowOutputs, w, cx| {
                this.show_panel(PanelKind::Outputs, w, cx)
            }))
            .on_action(
                cx.listener(|this, _: &actions::ToggleFullView, window, cx| {
                    if this.covered(cx) {
                        return;
                    }
                    this.panels.outputs().update(cx, |o, cx| {
                        if !o.close_full(cx) {
                            o.open_full(window, cx)
                        }
                    })
                }),
            )
            .on_action(cx.listener(|this, _: &actions::ShowQueue, w, cx| {
                this.show_panel(PanelKind::Queue, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowModels, w, cx| {
                this.show_panel(PanelKind::Models, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowModelLibrary, w, cx| {
                this.show_library(None, w, cx)
            }))
            .on_action(
                cx.listener(|this, _: &actions::ShowAssets, w, cx| this.show_assets(None, w, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::AddAsset, w, cx| this.add_asset(w, cx)))
            .on_action(cx.listener(|this, a: &actions::OpenAssets, w, cx| {
                this.show_assets(Some(a.place.clone()), w, cx)
            }))
            .on_action(cx.listener(|this, a: &actions::OpenModelLibrary, w, cx| {
                this.show_library(Some(a.place.clone()), w, cx)
            }))
            .on_action(
                cx.listener(|this, a: &actions::UseModel, w, cx| this.use_model(&a.path, w, cx)),
            )
            .on_action(cx.listener(|this, a: &actions::UnloadModel, _, cx| {
                this.unload_resident(a.env.clone(), a.key.clone(), a.label.clone(), cx)
            }))
            .on_action(
                cx.listener(|this, _: &actions::ShowAssistant, w, cx| this.show_assistant(w, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::ShowLog, w, cx| {
                this.show_panel(PanelKind::Log, w, cx)
            }))
            .on_action(
                cx.listener(|this, _: &actions::ShowStart, w, cx| this.show_start_first(w, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::ShowAbout, _, cx| {
                this.about_open = true;
                cx.notify();
            }))
            .on_action(cx.listener(|this, a: &actions::ShowPreferences, w, cx| {
                this.show_prefs(a.page, w, cx)
            }))
            .on_action(
                cx.listener(|this, a: &actions::AskAssistant, w, cx| this.ask_assistant(a, w, cx)),
            )
            .on_action(cx.listener(|this, a: &actions::AddVariable, w, cx| {
                crate::prefs::variables::ask_to_add(&a.name);
                this.show_prefs(crate::prefs::Page::Variables, w, cx);
            }))
            .on_action(cx.listener(|_, _: &actions::OpenDocumentation, _, cx| {
                cx.open_url(crate::about::DOCUMENTATION)
            }))
            .on_action(cx.listener(|this, _: &actions::CheckForUpdates, w, cx| {
                this.check_for_updates(w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::RestartToUpdate, w, cx| {
                this.restart_to_update(w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowSetup, _, cx| {
                this.setup.update(cx, |s, cx| s.show(cx))
            }))
            .on_action(cx.listener(|this, _: &actions::NewDocument, w, cx| {
                this.set_start(false, cx);
                this.focus_canvas(w, cx);
                this.graph_do(cx, |c, cx| c.new_workflow(cx))
            }))
            .on_action(cx.listener(|this, _: &actions::OpenDocument, _, cx| this.open_dialog(cx)))
            .on_action(cx.listener(|this, _: &actions::OpenFolder, w, cx| {
                this.show_panel(PanelKind::Workflows, w, cx);
                let panel = this.panels.workflows().clone();
                panel.update(cx, |panel, cx| panel.choose_folder(cx));
            }))
            .on_action(cx.listener(|this, a: &actions::OpenRecent, w, cx| {
                this.open_file(a.path.clone(), w, cx)
            }))
            .on_action(cx.listener(|this, a: &actions::OpenGraph, w, cx| {
                this.focus_canvas(w, cx);
                this.open_graph(a.graph.clone(), None, cx)
            }))
            .on_action(cx.listener(|this, a: &actions::OpenPrepared, w, cx| {
                this.open_prepared(&a.id, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::SaveDocument, _, cx| {
                this.graph_do(cx, |c, cx| c.save_workflow(cx))
            }))
            .on_action(cx.listener(|this, _: &actions::SaveDocumentAs, _, cx| {
                this.graph_do(cx, |c, cx| c.save_workflow_as(cx))
            }))
            .map(|root| self.tab_actions(root, cx))
            .on_action(
                cx.listener(|this, _: &actions::ImportWorkflow, _, cx| this.import_dialog(cx)),
            )
            .on_action(
                cx.listener(|this, _: &actions::ExportWorkflow, w, cx| this.export_workflow(w, cx)),
            )
            .on_action(
                cx.listener(|this, _: &actions::EditInterface, w, cx| this.show_interface(w, cx)),
            )
            .on_action(
                cx.listener(|this, _: &actions::ValidateGraph, _, cx| this.validate_graph(cx)),
            )
            .on_action(
                cx.listener(|this, _: &actions::ShowPlugins, w, cx| this.show_plugins(w, cx)),
            )
            .on_action(
                cx.listener(|this, _: &actions::ExportWorkflowWithPlugins, w, cx| {
                    this.export_workflow_with(true, w, cx)
                }),
            )
            .on_action(cx.listener(|this, _: &actions::RunGraph, w, cx| this.press_run(w, cx)))
            .on_action(cx.listener(|this, _: &actions::RunOnce, _, cx| this.run_once(cx)))
            .on_action(
                cx.listener(|this, _: &actions::RunToSelected, _, cx| this.run_to_selected(cx)),
            )
            .on_action(cx.listener(|this, _: &actions::RunUntilCancelled, _, cx| {
                this.run_until_cancelled(cx)
            }))
            .on_action(cx.listener(|this, _: &actions::FocusRunCount, window, cx| {
                // A hidden widget has no field: it shows first.
                this.graph_do(cx, |c, cx| c.set_run_widget_shown(true, cx));
                if let Some(w) = this.run_widget.clone() {
                    window.defer(cx, move |window, cx| {
                        w.update(cx, |w, cx| w.focus_count(window, cx))
                    });
                }
            }))
            .on_action(cx.listener(|this, a: &actions::SetRunDock, _, cx| {
                let dock = a.dock;
                this.graph_do(cx, |c, cx| {
                    c.set_run_dock(dock, cx);
                });
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &actions::CancelRun, w, cx| this.press_stop(w, cx)))
            .on_action(cx.listener(|this, _: &actions::CancelAllRuns, _, cx| this.cancel_run(cx)))
            .on_action(cx.listener(|this, _: &actions::CancelThisRun, _, cx| {
                if let Some((job, _)) = this.this_run(cx) {
                    this.cancel_jobs(&[job], cx);
                }
            }))
            .on_action(cx.listener(|this, _: &actions::CancelThisBatch, _, cx| {
                if let Some((batch, _)) = this.this_batch(cx) {
                    this.cancel_batch(batch, cx);
                }
            }))
            .on_action(
                cx.listener(|this, a: &actions::CancelJobs, _, cx| this.cancel_jobs(&a.jobs, cx)),
            )
            .on_action(
                cx.listener(|this, a: &actions::CancelBatch, _, cx| this.cancel_batch(a.batch, cx)),
            )
            .on_action(cx.listener(|this, a: &actions::ShowRun, window, cx| {
                this.show_panel(PanelKind::Queue, window, cx);
                let (queue, job) = (this.panels.queue().clone(), a.job.clone());
                queue.update(cx, |q, cx| q.show(job, cx));
            }))
            .on_action(cx.listener(|this, _: &actions::PauseQueue, _, cx| this.pause_queue(cx)))
            .on_action(cx.listener(|this, _: &actions::ResumeQueue, _, cx| this.resume_queue(cx)))
            .on_action(
                cx.listener(|this, _: &actions::RepairPython, w, cx| this.repair_python(w, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::BringBackRuns, _, cx| this.bring_back(cx)))
            .on_action(
                cx.listener(|this, a: &actions::RunAgain, _, cx| this.run_again(&a.jobs, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::FreeVram, _, cx| this.free_vram(cx)))
            .on_action(
                cx.listener(|this, _: &actions::UnloadAllModels, _, cx| this.unload_all_models(cx)),
            )
            .on_action(cx.listener(|this, _: &actions::ClearResults, _, cx| this.clear_results(cx)))
            .on_action(
                cx.listener(|this, _: &actions::ReloadPlugins, _, cx| this.reload_plugins(cx)),
            )
            .on_action(cx.listener(|this, _: &crate::help::ShowTour, _, cx| this.take_tour(cx)))
            .on_action(
                cx.listener(|this, _: &crate::diagnostics::CopySystemInfo, _, cx| {
                    this.tell(crate::diagnostics::copy(false, cx), cx)
                }),
            )
            .on_action(
                cx.listener(|this, _: &crate::diagnostics::CopyErrorReport, _, cx| {
                    this.tell(crate::diagnostics::copy(true, cx), cx)
                }),
            )
            .child(self.render_menu_row())
            .child(content)
            .child(self.render_status_bar(window, cx))
            .children(self.memory_card(window, cx))
            .children(self.picker.as_ref().map(|(panel, at)| {
                let weak = cx.entity().downgrade();
                picker_popover(panel, *at, move |window, cx| {
                    weak.update(cx, |this, cx| this.close_picker(window, cx))
                        .ok();
                })
            }))
            .children(self.interface.clone())
            .children(self.plugins_window.clone())
            .children(self.plugin_prompt.clone())
            .children(
                self.dialogs
                    .about
                    .open(self.about_open, window, cx)
                    .map(|held| {
                        let close = cx.listener(|this, _: &(), _, cx| {
                            this.about_open = false;
                            cx.notify();
                        });
                        crate::about::about_dialog(&held, close)
                    }),
            )
            .children(self.help_overlay(window, cx))
            .child(self.setup.clone())
            .child(self.approvals.clone())
            .children(self.switcher_list(cx))
            .children(self.finder.clone())
            .children(self.unsaved_dialog(window, cx))
            .children(self.fields_editor.clone())
            .children(self.publish_dialog(window, cx))
            .children(crate::dialog::layer(window, cx))
            .children(crate::snack::overlay(
                self.panels.graph().read(cx).notice_lift(),
                cx,
            ))
            .children(crate::popup::overlay(cx))
            .children(crate::frames::end())
    }
}
