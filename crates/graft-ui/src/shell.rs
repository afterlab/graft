//! The root view: the menu row, the workflow tab row, the canvas with its one bottom dock, and the
//! status bar. It owns the panel entities, the saved layouts and the engine bridge; graph state
//! lives in the core session of each workflow.

use gpui_kit::component::dock::{
    DockArea, DockAreaState, DockEvent, DockPlacement, DockSkin, DockToggleEvent, PanelId,
    PanelStyle, register_panel,
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, breakpoints::Breakpoint};
use std::rc::Rc;

use crate::actions::{self, ctx};
use crate::approvals::ApprovalCenter;
use crate::arrangement;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::chrome;
use crate::icons::{Icon, icon};
use crate::layout_store::{LAYOUT_VERSION, LayoutStore, SavedLayouts};
use crate::models::{ModelsEvent, ModelsPanel, models_dialog, picker_popover};
use crate::panels::{PanelKind, PanelSet};
use crate::runs;
use crate::setup::SetupScreen;
use crate::start::{RecentStore, StartEvent, StartScreen};
use crate::theme::{self, StyledExt};
use graft_graph::GraphDoc;
use std::sync::Arc;

mod picker;
mod status;

pub struct Shell {
    pub(crate) bridge: Entity<EngineBridge>,
    area: Entity<DockArea>,
    pub(crate) panels: PanelSet,
    store: LayoutStore,
    saved: SavedLayouts,
    pub(crate) breakpoint: Breakpoint,
    save_generation: u64,
    pub(crate) focus: FocusHandle,
    /// The menu bar of the top row.
    pub(crate) menu_bar: Entity<crate::menubar::MenuBar>,
    /// The jobs the Run button started (Cancel stops them).
    pub(crate) jobs: Vec<graft_engine::JobId>,
    /// Run Until Cancelled, while it goes.
    pub(crate) until: Option<crate::batch::Until>,
    /// Run requests sent and not answered yet, and a count Cancel Run bumps: a request answered after a
    /// cancel has its jobs cancelled at once (a Stop pressed right after Run still stops it).
    pub(crate) pending_runs: usize,
    pub(crate) run_epoch: u64,
    /// The last Run the engine refused: one status-bar line (a click pans to the node).
    pub(crate) blocked: Option<crate::canvas::RunBlock>,
    /// The interface and recipe dialog, while open.
    pub(crate) interface: Option<Entity<crate::interface::InterfaceDialog>>,
    /// Preferences, while open.
    pub(crate) prefs: Option<Entity<crate::prefs::PrefsWindow>>,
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
    /// A notice told while the start screen covers the canvas, shown over it (with its sequence number).
    pub(crate) start_notice: (u64, Option<SharedString>),
    /// The About box, while open.
    about_open: bool,
    /// Save / Discard / Cancel before unsaved work would be lost.
    pub(crate) unsaved: Option<crate::unsaved::Unsaved>,
    /// The floating Models dialog.
    models_open: bool,
    /// The memory card (hover state, the last memory action).
    pub(crate) memory: crate::memory::MemoryUi,
    /// The loader picker popover: its panel and the window position it opens at.
    picker: Option<(Entity<ModelsPanel>, Point<Pixels>)>,
    /// The default layout's bottom dock starts collapsed to its tab strip; it opens at the first job or log
    /// error (the log lines seen so far), unless the user opens or closes it first.
    pub(crate) dock_waiting: Option<usize>,
    /// The workflow tab strip's scroll (the overflow menu shows only when it can scroll).
    pub(crate) tab_scroll: ScrollHandle,
    /// The workflow tab last scrolled into view, so a newly active tab is revealed once.
    pub(crate) tab_revealed: std::cell::Cell<Option<usize>>,
    _picker_subscription: Option<Subscription>,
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
        for kind in PanelKind::ALL {
            let set = panels.clone();
            register_panel(cx, kind.name(), move |_, _, _| set.handle(kind));
        }
        for entry in crate::sidebar::enabled() {
            let (set, name) = (panels.clone(), entry.name);
            register_panel(cx, name, move |_, _, _| {
                set.sidebar(name)
                    .expect("an enabled sidebar entry has a view")
            });
        }
        let (area, skin): (Entity<DockArea>, Rc<DockSkin>) =
            DockSkin::dock_area("graft", Some(LAYOUT_VERSION), window, cx);
        skin.set_panel_style(PanelStyle::Auto, cx);

        let approvals = cx.new(|cx| ApprovalCenter::new(bridge.clone(), cx));
        let setup = cx.new(|cx| SetupScreen::new(bridge.clone(), cx));
        let updates = cx.new(crate::updates::Updates::new);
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
                        this.open_graph(graph.clone(), source.clone(), cx)
                    }
                    StartEvent::OpenFile { path } => {
                        this.set_start(false, cx);
                        this.open_any(path.clone(), cx);
                    }
                    StartEvent::ConnectAgent => {
                        this.show_prefs(crate::prefs::Page::Agents, window, cx)
                    }
                    StartEvent::Dismissed => this.set_start(false, cx),
                },
            ),
            cx.observe(&approvals, |_, _, cx| cx.notify()),
            cx.observe(&setup, |_, _, cx| cx.notify()),
            cx.observe(&updates, |_, _, cx| cx.notify()),
            cx.subscribe(&updates, |this, _, n: &crate::updates::UpdateNotice, cx| {
                this.tell(n.0.clone(), cx)
            }),
            cx.subscribe_in(
                &setup,
                window,
                |this, _, _: &crate::setup::SetupClosed, window, cx| this.focus_canvas(window, cx),
            ),
            cx.subscribe_in(
                panels.models(),
                window,
                |this, _, event: &ModelsEvent, window, cx| {
                    if matches!(event, ModelsEvent::Closed) {
                        this.show_models(false, window, cx);
                    }
                },
            ),
            cx.subscribe_in(
                panels.graph(),
                window,
                |this, _, event: &crate::canvas::CanvasEvent, window, cx| {
                    this.canvas_event(event, window, cx)
                },
            ),
            cx.subscribe(&area, |this, _, _: &DockEvent, cx| this.schedule_save(cx)),
            cx.subscribe(&area, |this, _, _: &DockToggleEvent, cx| {
                this.dock_waiting = None;
                this.schedule_save(cx);
            }),
            cx.observe(&area, |_, _, cx| cx.notify()),
            cx.observe_in(&bridge, window, |this, _, window, cx| {
                this.open_dock_on_activity(window, cx);
                this.follow_until(cx);
                this.restart_if_idle(window, cx);
                cx.notify();
            }),
        ];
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
        let mut shell = Self {
            bridge,
            area,
            panels,
            saved: store.load(),
            store,
            breakpoint: tk::breakpoints::classify(theme::logical_width(window)),
            save_generation: 0,
            focus: cx.focus_handle(),
            menu_bar,
            jobs: Vec::new(),
            until: None,
            pending_runs: 0,
            run_epoch: 0,
            blocked: None,
            interface: None,
            prefs: None,
            plugins_window: None,
            plugin_prompt: None,
            approvals,
            setup,
            updates,
            start,
            start_open: false,
            start_notice: (0, None),
            about_open: false,
            unsaved: None,
            models_open: false,
            memory: Default::default(),
            picker: None,
            dock_waiting: None,
            tab_scroll: ScrollHandle::new(),
            tab_revealed: Default::default(),
            _picker_subscription: None,
            _subscriptions: subscriptions,
        };
        // The floating Run widget lives in the canvas, which places it in its dock.
        let me = cx.entity();
        let (graph, bridge) = (shell.panels.graph().clone(), shell.bridge.clone());
        let widget = cx.new(|cx| crate::run_widget::RunWidget::new(&me, graph, bridge, cx));
        shell
            .panels
            .graph()
            .update(cx, |c, _| c.set_run_widget(widget.into()));
        shell.install(shell.breakpoint, window, cx);
        shell.watch_agents(cx);
        // The canvas holds focus from the start, so the menus' editing actions reach it.
        shell.focus_canvas(window, cx);
        shell
    }

    /// Put the saved layout for `bp` in place, or the default arrangement when there is none.
    fn install(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        let restored = self
            .saved
            .get(bp)
            .cloned()
            .is_some_and(|state| self.load_state(state, window, cx));
        if !restored {
            self.install_default(bp, window, cx);
        }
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

    fn install_default(&mut self, bp: Breakpoint, window: &mut Window, cx: &mut Context<Self>) {
        let panels = self.panels.clone();
        self.area.update(cx, |area, cx| {
            arrangement::install_default(area, bp, &panels, window, cx)
        });
        self.dock_waiting = Some(self.bridge.read(cx).log_len());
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

    /// Record the live layout for the current breakpoint (the narrow layout has none to record).
    pub(crate) fn write_layout(&mut self, cx: &mut Context<Self>) {
        if self.breakpoint == Breakpoint::Narrow {
            return;
        }
        let state = self.area.read(cx).dump(cx);
        self.saved.set(self.breakpoint, state);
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

    /// View > Bottom Panel's check.
    pub(crate) fn bottom_dock_open(&self, cx: &App) -> bool {
        self.area.read(cx).is_dock_open(DockPlacement::Bottom)
    }

    /// View > Left Sidebar and Right Sidebar's check.
    pub(crate) fn dock_open(&self, placement: DockPlacement, cx: &App) -> bool {
        self.area.read(cx).is_dock_open(placement)
    }

    fn toggle(&mut self, placement: DockPlacement, window: &mut Window, cx: &mut Context<Self>) {
        self.area
            .update(cx, |area, cx| area.toggle_dock(placement, window, cx));
        cx.notify();
    }

    /// Bring a panel into view: select its tab and open its dock.
    pub(crate) fn show_panel_pub(
        &mut self,
        kind: PanelKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_panel(kind, window, cx);
    }

    fn show_panel(&mut self, kind: PanelKind, window: &mut Window, cx: &mut Context<Self>) {
        let id = PanelId::from(self.panels.entity_id(kind));
        let home = kind.home();
        self.area.update(cx, |area, cx| {
            if let Some(placement) = home.filter(|p| !area.is_dock_open(*p)) {
                area.toggle_dock(placement, window, cx);
            }
            area.select_panel(id, window, cx);
        });
        cx.notify();
    }

    /// Focus returns to the canvas (after a dialog or menu), where the editing actions are handled.
    pub(crate) fn focus_canvas(&self, window: &mut Window, cx: &mut Context<Self>) {
        let focus = self.panels.graph().read(cx).focus_handle(cx);
        window.focus(&focus, cx);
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

    /// The start screen chose a graph (a template, a recent file or a blank one): it opens as a
    /// new workflow tab.
    fn open_graph(
        &mut self,
        graph: Arc<GraphDoc>,
        source: Option<std::path::PathBuf>,
        cx: &mut Context<Self>,
    ) {
        self.start_open = false;
        let doc = (*graph).clone();
        self.graph_do(cx, |c, cx| c.open_workflow(doc, source, cx));
    }

    fn reset_layout(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.store.reset();
        self.saved = SavedLayouts::default();
        self.install_default(self.breakpoint, window, cx);
        cx.notify();
    }

    pub(crate) fn quit(&mut self, cx: &mut Context<Self>) {
        self.write_layout(cx);
        self.updates.update(cx, |u, _| u.on_quit());
        cx.quit();
    }
}

impl Render for Shell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bp = tk::breakpoints::classify(theme::logical_width(window));
        if bp != self.breakpoint {
            cx.defer_in(window, move |this, window, cx| {
                this.set_breakpoint(bp, window, cx)
            });
        }
        let content = div()
            .flex_1()
            .min_h_0()
            .w_full()
            .relative()
            .child(self.area.clone())
            .children(self.start_open.then(|| self.start.clone()))
            .children(self.start_notice_toast(window))
            .children(crate::help::overlay(window, cx));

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
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                this.drop_paths(paths.paths(), window, cx)
            }))
            .on_action(
                cx.listener(|this, _: &actions::Quit, window, cx| this.request_quit(window, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::ToggleBottomDock, w, cx| {
                this.toggle(DockPlacement::Bottom, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ToggleLeftSidebar, w, cx| {
                this.toggle(DockPlacement::Left, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ToggleRightSidebar, w, cx| {
                this.toggle(DockPlacement::Right, w, cx)
            }))
            .on_action(
                cx.listener(|this, _: &actions::ResetLayout, w, cx| this.reset_layout(w, cx)),
            )
            // The About box closes on Escape wherever the keyboard is (the canvas binds Escape itself).
            .when(self.about_open, |root| {
                root.capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                    if event.keystroke.key == "escape" {
                        this.about_open = false;
                        this.focus_canvas(window, cx);
                        cx.stop_propagation();
                        cx.notify();
                    }
                }))
            })
            .on_action(cx.listener(|this, _: &actions::CloseOverlay, window, cx| {
                // The unsaved-changes question first, then the memory card, the loader picker, Preferences, the Plugins
                // window, the interface dialog, else the Models dialog.
                if this.unsaved_cancel(window, cx) || this.memory_close(cx) {
                    // closed the card
                } else if this.picker.is_some() {
                    this.close_picker(window, cx);
                } else if this.prefs.is_some() {
                    this.close_prefs(window, cx);
                } else if this.plugins_window.is_some() {
                    this.close_plugins(window, cx);
                } else if this.interface.is_some() {
                    this.close_interface(window, cx);
                } else if this.models_open {
                    this.show_models(false, window, cx);
                } else if this.about_open {
                    this.about_open = false;
                    this.focus_canvas(window, cx);
                    cx.notify();
                } else {
                    // Nothing of the shell's is open: Escape belongs to what has focus (a canvas
                    // context menu, a select list), which would otherwise need a second press.
                    cx.propagate();
                }
            }))
            .on_action(
                cx.listener(|this, _: &actions::PickLoaderModel, window, cx| {
                    match this.panels.selected_loader_kind(cx) {
                        Some(kind) => {
                            let at = window.mouse_position();
                            this.show_model_picker(kind, None, false, None, at, None, window, cx);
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
                this.show_panel(PanelKind::Graph, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowOutputs, w, cx| {
                this.show_panel(PanelKind::Outputs, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowQueue, w, cx| {
                this.show_panel(PanelKind::Queue, w, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::ShowModels, w, cx| {
                let open = !this.models_open;
                this.show_models(open, w, cx);
            }))
            .on_action(cx.listener(|this, _: &actions::ShowLog, w, cx| {
                this.show_panel(PanelKind::Log, w, cx)
            }))
            .on_action(
                cx.listener(|this, _: &actions::ShowStart, w, cx| this.show_start_first(w, cx)),
            )
            .on_action(cx.listener(|this, _: &actions::ShowAbout, window, cx| {
                this.about_open = true;
                // The box takes the keyboard (the menu bar or a canvas would keep Escape for themselves).
                window.focus(&this.focus, cx);
                cx.notify();
            }))
            .on_action(cx.listener(|this, a: &actions::ShowPreferences, w, cx| {
                this.show_prefs(a.page, w, cx)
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
            .on_action(cx.listener(|this, _: &actions::NewDocument, _, cx| {
                this.graph_do(cx, |c, cx| c.new_workflow(cx))
            }))
            .on_action(cx.listener(|this, _: &actions::OpenDocument, _, cx| this.open_dialog(cx)))
            .on_action(
                cx.listener(|this, a: &actions::OpenRecent, _, cx| {
                    this.open_any(a.path.clone(), cx)
                }),
            )
            .on_action(cx.listener(|this, a: &actions::OpenGraph, _, cx| {
                this.open_graph(a.graph.clone(), None, cx)
            }))
            .on_action(cx.listener(|this, _: &actions::SaveDocument, _, cx| {
                this.graph_do(cx, |c, cx| c.save_workflow(cx))
            }))
            .on_action(cx.listener(|this, _: &actions::SaveDocumentAs, _, cx| {
                this.graph_do(cx, |c, cx| c.save_workflow_as(cx))
            }))
            .on_action(cx.listener(|this, _: &actions::CloseWorkflow, _, cx| {
                this.graph_do(cx, |c, cx| c.close_active_workflow(cx))
            }))
            .on_action(cx.listener(|this, _: &actions::NextWorkflow, _, cx| {
                this.graph_do(cx, |c, cx| c.step_workflow(true, cx))
            }))
            .on_action(cx.listener(|this, _: &actions::PreviousWorkflow, _, cx| {
                this.graph_do(cx, |c, cx| c.step_workflow(false, cx))
            }))
            .on_action(
                cx.listener(|this, _: &actions::ImportWorkflowPng, _, cx| {
                    this.import_png_dialog(cx)
                }),
            )
            .on_action(
                cx.listener(|this, _: &actions::ExportWorkflow, _, cx| this.export_workflow(cx)),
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
                cx.listener(|this, _: &actions::ExportWorkflowWithPlugins, _, cx| {
                    this.export_workflow_with(true, cx)
                }),
            )
            .on_action(cx.listener(|this, _: &actions::RunGraph, _, cx| this.run_graph(cx)))
            .on_action(
                cx.listener(|this, _: &actions::RunToSelected, _, cx| this.run_to_selected(cx)),
            )
            .on_action(cx.listener(|this, _: &actions::RunUntilCancelled, _, cx| {
                this.run_until_cancelled(cx)
            }))
            .on_action(
                cx.listener(|this, a: &actions::SetRunCount, _, cx| {
                    this.set_run_count(a.count, cx)
                }),
            )
            .on_action(cx.listener(|this, a: &actions::SetRunDock, _, cx| {
                let dock = a.dock;
                this.graph_do(cx, |c, cx| c.set_run_dock(dock, cx));
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &actions::CancelRun, _, cx| this.cancel_run(cx)))
            .on_action(cx.listener(|this, _: &actions::FreeVram, _, cx| this.free_vram(cx)))
            .on_action(
                cx.listener(|this, _: &actions::UnloadAllModels, _, cx| this.unload_all_models(cx)),
            )
            .on_action(
                cx.listener(|this, _: &actions::ReloadPlugins, _, cx| this.reload_plugins(cx)),
            )
            .child(self.render_menu_row(cx))
            .child(self.render_tab_row(cx))
            .child(content)
            .child(self.render_status_bar(window, cx))
            .children(self.memory_card(window, cx))
            .children(self.models_open.then(|| {
                let weak = cx.entity().downgrade();
                models_dialog(self.panels.models(), move |w, cx| {
                    weak.update(cx, |this, cx| this.show_models(false, w, cx))
                        .ok();
                })
            }))
            .children(self.picker.as_ref().map(|(panel, at)| {
                let weak = cx.entity().downgrade();
                picker_popover(panel, *at, move |window, cx| {
                    weak.update(cx, |this, cx| this.close_picker(window, cx))
                        .ok();
                })
            }))
            .children(self.interface.clone())
            .children(self.prefs.clone())
            .children(self.plugins_window.clone())
            .children(self.plugin_prompt.clone())
            .children(self.about_open.then(|| {
                let weak = cx.entity().downgrade();
                crate::about::about_dialog(move |_, cx| {
                    weak.update(cx, |this, cx| {
                        this.about_open = false;
                        cx.notify();
                    })
                    .ok();
                })
            }))
            .children(crate::models::downloads_card(
                &self.bridge,
                self.models_open || self.picker.is_some(),
                cx,
            ))
            .child(self.setup.clone())
            .child(self.approvals.clone())
            .children(self.unsaved_dialog(cx))
    }
}
