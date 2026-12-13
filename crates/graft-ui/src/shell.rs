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
    start: Entity<StartScreen>,
    start_open: bool,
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
        let (area, skin): (Entity<DockArea>, Rc<DockSkin>) =
            DockSkin::dock_area("graft", Some(LAYOUT_VERSION), window, cx);
        skin.set_panel_style(PanelStyle::Auto, cx);

        let approvals = cx.new(|cx| ApprovalCenter::new(bridge.clone(), cx));
        let setup = cx.new(|cx| SetupScreen::new(bridge.clone(), cx));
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
            blocked: None,
            interface: None,
            prefs: None,
            plugins_window: None,
            plugin_prompt: None,
            approvals,
            setup,
            start,
            start_open: false,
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

    /// Open (or close) the Models dialog, a floating window you can drag a model out of.
    pub fn show_models(&mut self, open: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.models_open = open;
        if open {
            self.panels
                .models()
                .update(cx, |panel, cx| panel.request_focus(cx));
        } else {
            // The dialog's focus handle goes away with it: put focus back so shortcuts keep working.
            self.focus_canvas(window, cx);
        }
        cx.notify();
    }

    /// Open the model picker for one loader kind at a window position. The canvas calls this from a
    /// loader node's model field; the choice comes back as a `ModelsEvent::Picked` note on the log.
    pub fn show_model_picker(
        &mut self,
        kind: &str,
        arch: Option<String>,
        folder: bool,
        current: Option<String>,
        at: Point<Pixels>,
        target: Option<crate::canvas::InputTarget>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // The picker fits the window: near the right or bottom edge it moves in (never off-screen).
        let (win, m) = (window.viewport_size(), theme::px_space(tk::Space::S));
        let (w, h) = (
            theme::px_size(tk::Size::ModelsDetailWidth),
            theme::px_size(tk::Size::ModelsDetailHeight),
        );
        let at = point(
            at.x.min(win.width - w - m).max(m),
            at.y.min(win.height - h - m).max(m),
        );
        let bridge = self.bridge.clone();
        let kind = kind.to_owned();
        let panel = cx.new(|cx| ModelsPanel::picker(bridge, kind, arch, current, folder, cx));
        self._picker_subscription = Some(cx.subscribe_in(
            &panel,
            window,
            move |this, _, event: &ModelsEvent, window, cx| {
                match event {
                    ModelsEvent::Picked(entry) => {
                        let text =
                            format!("model picked: {} ({})", entry.name, entry.detected.kind);
                        tracing::info!("{text}");
                        this.bridge.update(cx, |b, cx| {
                            b.note(crate::bridge::Severity::Info, "models", text, cx)
                        });
                        if let Some(target) = &target {
                            this.panels
                                .graph()
                                .update(cx, |canvas, cx| canvas.apply_model(target, entry, cx));
                        }
                    }
                    ModelsEvent::Closed => this.close_picker(window, cx),
                    ModelsEvent::Download { plugin, model } => this
                        .bridge
                        .update(cx, |b, cx| b.download_model_clicked(plugin, model, cx)),
                    ModelsEvent::AddLoader(_) => {}
                }
            },
        ));
        let focus = panel.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        self.picker = Some((panel, at));
        cx.notify();
    }

    /// What the canvas asks for: the log, the model picker for a loader input, the mask painter.
    fn canvas_event(
        &mut self,
        event: &crate::canvas::CanvasEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use crate::canvas::CanvasEvent;
        match event {
            CanvasEvent::PickModel {
                target,
                kind,
                arch,
                folder,
                current,
                at,
            } => self.show_model_picker(
                kind,
                arch.clone(),
                *folder,
                current.clone(),
                *at,
                Some(target.clone()),
                window,
                cx,
            ),
            CanvasEvent::DownloadModel { plugin, model } => self
                .bridge
                .update(cx, |b, cx| b.download_model(plugin, model, cx)),
            CanvasEvent::InstallPlugins => self.install_missing_plugins(window, cx),
            CanvasEvent::WorkflowsChanged => cx.notify(),
            CanvasEvent::ConfirmClose { uid } => self.ask_close(*uid, window, cx),
            CanvasEvent::PathUsed { path, title } => self
                .start
                .update(cx, |start, cx| start.remember(path, title, cx)),
            CanvasEvent::WorkflowOpened { graph, title } => {
                self.check_workflow_plugins(graph.clone(), title.clone(), cx)
            }
            CanvasEvent::DocumentArrived if self.start_open => {
                self.set_start(false, cx);
                self.focus_canvas(window, cx);
            }
            CanvasEvent::DocumentArrived => {}
            CanvasEvent::PaintMask { image, target } => {
                self.panels.set_mask_target(Some(target.clone()));
                // The mask painter lives in the output viewer: open the node's image there.
                self.show_panel(PanelKind::Outputs, window, cx);
                if let Some(image) = image {
                    self.panels.paint_file(image, cx);
                }
            }
        }
    }

    fn close_picker(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.picker = None;
        self.focus_canvas(window, cx);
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

impl Shell {
    fn render_status_bar(&self, _window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let bridge = self.bridge.read(cx);
        // Nothing while the engine is healthy: the bar only speaks up about a problem.
        let engine = match (bridge.engine().is_some(), bridge.is_connected()) {
            (true, true) => None,
            (false, true) => Some(("Event feed only", tk::ColorRole::Muted)),
            (_, false) if bridge.events_seen() > 0 => Some(("Engine stopped", tk::ColorRole::Warn)),
            _ => Some(("No engine", tk::ColorRole::Faint)),
        };
        let packs = bridge.missing_packs().map(|_| {
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(runs::packs_missing())
                .child(chrome::status_divider())
        });
        let (run, blocked) = (self.run_segment(cx), self.blocked_segment(cx));
        // The engine text is the first thing to go when a narrow bar needs the room for a message.
        let counter =
            !(self.breakpoint == Breakpoint::Narrow && (run.is_some() || blocked.is_some()));
        let engine = engine.filter(|_| counter).map(|(text, ink)| {
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(icon(Icon::Plug, tk::Size::IconSmall, ink))
                .child(chrome::status_text(text))
        });
        chrome::bar(false)
            .h(chrome::status_bar_height())
            .children(engine)
            .children(packs)
            // What is running or why Run is blocked takes the room that is left and ends in an ellipsis; the
            // memory readings and labels on the right always keep their full text.
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .children(run)
                    .children(blocked),
            )
            .child(self.memory_segment(cx))
            .child(chrome::status_divider())
            .child(
                chrome::status_item("models-badge")
                    .on_click(cx.listener(|this, _, w, cx| {
                        let open = !this.models_open;
                        this.show_models(open, w, cx);
                    }))
                    .child(chrome::status_text("Models")),
            )
            .children(self.setup_badge(cx).map(|b| {
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(chrome::status_divider())
                    .child(b)
            }))
            .children(self.agent_badge(cx).map(|b| {
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(chrome::status_divider())
                    .child(b)
            }))
            .child(chrome::status_divider())
            .child(self.approvals_badge(cx))
    }

    /// The node running now (name, step, bar, ETA); a click pans the canvas to it. With nothing
    /// running, the number of jobs waiting.
    fn run_segment(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let bridge = self.bridge.read(cx);
        let board = bridge.board();
        let Some(running) = board.running() else {
            let live = board.live();
            return (live > 0).then(|| {
                chrome::status_text(format!("{live} queued"))
                    .text_color(theme::color(tk::ColorRole::Warn))
                    .into_any_element()
            });
        };
        let title = self
            .panels
            .graph()
            .read(cx)
            .job_node_title(&running.job, &running.node)
            .map_or_else(|| running.node.clone(), |t| t.to_string());
        let waiting = board.waiting();
        let (node, job) = (running.node.clone(), running.job.clone());
        let graph = self.panels.graph().clone();
        Some(
            runs::running_segment(&running, &title, waiting, move |_, _, cx| {
                graph.update(cx, |c, cx| c.reveal_job_node(&job, &node, cx))
            })
            .into_any_element(),
        )
    }

    /// The Python setup in the status bar while its screen is hidden: progress, a failure, or that
    /// it is needed; a click opens the screen.
    fn setup_badge(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let (label, ink) = self
            .setup
            .read(cx)
            .status()
            .filter(|_| !self.setup.read(cx).is_open())?;
        Some(
            chrome::status_item("setup-badge")
                .on_click(cx.listener(|this, _, _, cx| this.setup.update(cx, |s, cx| s.show(cx))))
                .child(chrome::status_text(label).text_color(theme::color(ink))),
        )
    }

    /// A refused Run: "Sampler: Latent is not connected" in the error colour; a click pans to the node
    /// and pulses its socket.
    fn blocked_segment(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        use crate::canvas::BlockAction;
        let block = self.blocked.as_ref()?;
        // An edit (the missing link made, an undo) or another tab makes the line stale.
        if !self.panels.graph().read(cx).block_current(block) {
            return None;
        }
        let path = block.path.clone();
        let graph = self.panels.graph().clone();
        let link = |id: &'static str, label: &'static str| {
            chrome::status_item(id)
                .flex_none()
                .whitespace_nowrap()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Accent))
                .child(label)
        };
        // The one line says what is wrong and offers the fix beside it: Download / Locate for a model that is not
        // installed, Install for a node whose plugin is not installed.
        let actions: Vec<AnyElement> = match block.action.clone() {
            Some(BlockAction::Install) => vec![
                link("run-blocked-install", "Install plugin…")
                    .on_click(
                        cx.listener(|this, _, window, cx| this.install_missing_plugins(window, cx)),
                    )
                    .into_any_element(),
            ],
            Some(BlockAction::Model {
                node,
                port,
                download,
            }) => {
                let mut v = Vec::new();
                if let Some((plugin, model)) = download {
                    v.push(
                        link("run-blocked-download", "Download…")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.bridge
                                    .update(cx, |b, cx| b.download_model(&plugin, &model, cx))
                            }))
                            .into_any_element(),
                    );
                }
                let canvas = self.panels.graph().clone();
                v.push(
                    link("run-blocked-locate", "Locate…")
                        .on_click(move |_, _, cx| {
                            canvas.update(cx, |c, cx| c.locate_blocked(&node, &port, cx))
                        })
                        .into_any_element(),
                );
                v
            }
            None => Vec::new(),
        };
        Some(
            div()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .id("run-blocked")
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .cursor_pointer()
                        .child(icon(
                            Icon::ErrorCircle,
                            tk::Size::IconSmall,
                            tk::ColorRole::Error,
                        ))
                        .child(
                            chrome::status_text_shrink(block.text.clone())
                                .text_color(theme::color(tk::ColorRole::Foreground)),
                        )
                        .on_click(move |_, _, cx| {
                            graph.update(cx, |c, cx| c.show_blocked(&path, cx))
                        }),
                )
                .children(actions)
                .into_any_element(),
        )
    }

    /// Install what the workflow on screen needs: the install prompt when it records plugins that are missing,
    /// else the Plugins window (the workflow names no source to install from).
    pub(crate) fn install_missing_plugins(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (graph, title) = self.panels.graph().read(cx).current_workflow();
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        if engine.check_requires(&graph.requires).needs.is_empty() {
            self.tell("This workflow does not record where its missing plugin comes from: add it under Add from git.", cx);
            self.show_plugins(window, cx);
        } else {
            self.plugin_prompt = None;
            self.check_workflow_plugins(graph, title, cx);
        }
    }

    /// "Approvals" in the status bar: a warning count while requests wait; a click opens Preferences >
    /// Approvals (Ask or Allow per kind, the remembered approvals).
    fn approvals_badge(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let waiting = self.approvals.read(cx).waiting();
        let label = if waiting > 0 {
            format!(
                "{waiting} approval{} waiting",
                if waiting == 1 { "" } else { "s" }
            )
        } else {
            "Approvals".to_owned()
        };
        let ink = if waiting > 0 {
            tk::ColorRole::Warn
        } else {
            tk::ColorRole::Muted
        };
        chrome::status_item("approvals-badge")
            .on_click(
                cx.listener(|this, _, w, cx| this.show_prefs(crate::prefs::Page::Approvals, w, cx)),
            )
            .child(chrome::status_text(label).text_color(theme::color(ink)))
    }
}
