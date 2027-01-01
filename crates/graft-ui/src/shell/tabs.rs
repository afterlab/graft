//! What the window does for the workflow tabs: their commands (a tab's menu, the File and Window menus and
//! the keymap end here, and every one of them gives the keyboard back to the canvas), the switcher on
//! Ctrl+Tab, and keeping the open tabs between sessions.

use super::*;
use crate::canvas::{CloseTabs, WorkflowInfo};
use crate::pages::PageKind;
use crate::popup::Item;
use crate::rows;
use crate::tab_store::{SavedTabs, TabStore};

/// The tabs as the last session left them, and whether they are written down again.
pub(super) struct TabKeeper {
    store: TabStore,
    /// What the file holds; none until the tabs of the last session were opened, so it is not written before.
    written: Option<SavedTabs>,
    /// A write is on its way.
    due: bool,
}

impl TabKeeper {
    pub fn new(layout: &std::path::Path) -> Self {
        Self {
            store: TabStore::beside(layout),
            written: None,
            due: false,
        }
    }
}

/// The open switcher: the workflows by last use, and the one it goes to.
pub(crate) struct Switcher {
    tabs: Vec<WorkflowInfo>,
    at: usize,
    /// It was opened with a modifier key down: letting go of it chooses.
    held: bool,
    focus: FocusHandle,
    scroll: ScrollHandle,
}

/// Ctrl, Alt or the platform key: what a switcher's shortcut is held with. Shift only turns its direction.
fn holds(m: &Modifiers) -> bool {
    m.control || m.alt || m.platform
}

impl Shell {
    /// The workflow a command without one is about: the one on screen.
    fn tab_or_active(&self, uid: Option<u64>, cx: &App) -> Option<usize> {
        let canvas = self.panels.graph().read(cx);
        match uid {
            Some(uid) => canvas.tab_of(uid),
            None => Some(canvas.active_tab()),
        }
    }

    /// A workflow takes the screen: the start screen goes, and the canvas has the keyboard.
    fn show_canvas(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.set_start(false, cx);
        self.focus_canvas(window, cx);
    }

    /// Goes to workflow `uid`, or to the page with that number.
    pub(crate) fn show_workflow(&mut self, uid: u64, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(page) = PageKind::of(uid) {
            return self.show_page(page, window, cx);
        }
        self.graph_do(cx, |c, cx| {
            if let Some(i) = c.tab_of(uid) {
                c.activate_workflow(i, cx);
            }
        });
        self.show_canvas(window, cx);
    }

    /// Opens a file in a tab that stays (File > Open Recent, a double click in the Workflows panel, a drop).
    pub(crate) fn open_file(
        &mut self,
        path: std::path::PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_canvas(window, cx);
        self.open_any(path, cx);
    }

    /// A single click in the Workflows panel: the preview tab, unless the setting turns it off.
    fn preview(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        show: impl FnOnce(&mut crate::canvas::CanvasView, &mut Context<crate::canvas::CanvasView>),
    ) {
        if self.panels.graph().read(cx).canvas_settings().preview_tabs {
            self.show_canvas(window, cx);
            self.graph_do(cx, show);
        }
    }

    fn open_template(
        &mut self,
        a: &actions::OpenTemplate,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let (doc, name) = ((*a.graph).clone(), a.name.clone());
        if a.preview {
            let list = window.focused(cx);
            self.preview(window, cx, |c, cx| {
                c.preview_workflow(doc, None, Some(name), cx)
            });
            // Looking through the list leaves the keyboard there, as in the tree of workflows.
            if let Some(list) = list {
                window.focus(&list, cx);
            }
            return;
        }
        self.show_canvas(window, cx);
        self.graph_do(cx, |c, cx| {
            if !c.keep_template(&name, cx) {
                c.open_workflow(doc, None, cx);
            }
        });
    }

    /// Closes the tabs a command is about, seen from workflow `uid` (none: the one on screen).
    pub(crate) fn close_workflows(
        &mut self,
        which: CloseTabs,
        uid: Option<u64>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let on_page = uid.or(self.pages.shown().map(|p| p.kind.uid()));
        let Some(which) = self.close_pages(which, uid, window, cx) else {
            return;
        };
        let uid = uid.filter(|_| on_page.and_then(PageKind::of).is_none());
        let Some(i) = self.tab_or_active(uid, cx) else {
            return;
        };
        // Before the close, which may ask: the question takes the keyboard then.
        self.focus_canvas(window, cx);
        self.graph_do(cx, |c, cx| c.close_tabs(which, i, cx));
    }

    pub(crate) fn go_workflow(&mut self, back: bool, window: &mut Window, cx: &mut Context<Self>) {
        // Back from a page is the workflow it lies over.
        if self.pages.shown().is_none() {
            self.graph_do(cx, |c, cx| c.go(back, cx));
        }
        self.show_canvas(window, cx);
    }

    pub(crate) fn pin_workflow(&mut self, uid: u64, window: &mut Window, cx: &mut Context<Self>) {
        self.graph_do(cx, |c, cx| c.toggle_pin(uid, cx));
        self.focus_canvas(window, cx);
    }

    fn rename_tab(&mut self, uid: u64, window: &mut Window, cx: &mut Context<Self>) {
        let workspace = self.panels.workspace().clone();
        // The tab row reads the shell while it draws: after this update.
        window.defer(cx, move |window, cx| {
            workspace.update(cx, |w, cx| w.rename(uid, window, cx));
        });
    }

    fn duplicate_tab(&mut self, uid: u64, window: &mut Window, cx: &mut Context<Self>) {
        if PageKind::of(uid).is_some() {
            return;
        }
        self.show_canvas(window, cx);
        self.graph_do(cx, |c, cx| c.duplicate_workflow(uid, cx));
    }

    /// Save as Template…: asks for the name, over the window. The workflow stays as it is.
    pub(crate) fn save_as_template(
        &mut self,
        uid: u64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let graph = self.panels.graph().clone();
        let Some(mut source) = graph.update(cx, |c, cx| c.for_template(uid, cx)) else {
            return;
        };
        let path = self.path_of(uid, cx);
        source.picture = source
            .picture
            .or_else(|| self.last_picture(path.as_deref()?, cx));
        self.ask_template(source, window, cx);
    }

    fn save_file_as_template(
        &mut self,
        path: &std::path::Path,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let graph = self.panels.graph().clone();
        match graph.update(cx, |c, cx| c.file_for_template(path, cx)) {
            Ok(mut source) => {
                source.picture = source.picture.or_else(|| self.last_picture(path, cx));
                self.ask_template(source, window, cx);
            }
            Err(e) => self.failed("Could not read the workflow", &e, cx),
        }
    }

    fn ask_template(
        &mut self,
        source: crate::canvas::TemplateSource,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let yours = crate::start::yours::of(&self.bridge, cx);
        // After this update: the dialog takes the keyboard from what has it then.
        window.defer(cx, move |window, cx| {
            crate::start::save_template::ask(&yours, source, window, cx)
        });
    }

    /// The picture the last run of the workflow at `path` made, as the Start page shows it.
    fn last_picture(&self, path: &std::path::Path, cx: &App) -> Option<std::path::PathBuf> {
        let path = graft_types::docfile::canonical(path);
        let recent = self
            .start
            .read(cx)
            .recent()
            .iter()
            .find(|r| r.path == path)?;
        recent.picture.clone().filter(|p| p.is_file())
    }

    fn path_of(&self, uid: u64, cx: &App) -> Option<std::path::PathBuf> {
        let tabs = self.panels.graph().read(cx).workflows();
        tabs.into_iter().find(|t| t.uid == uid)?.path
    }

    fn copy_tab_path(&mut self, uid: u64, cx: &mut Context<Self>) {
        match self.path_of(uid, cx) {
            Some(path) => {
                cx.write_to_clipboard(ClipboardItem::new_string(path.display().to_string()))
            }
            None => self.tell("This workflow is in no file yet.", cx),
        }
    }

    fn reveal_tab(&mut self, uid: u64, cx: &mut Context<Self>) {
        let Some(path) = self.path_of(uid, cx) else {
            return self.tell("This workflow is in no file yet.", cx);
        };
        match graft_types::fs_util::canonicalize(&path) {
            Ok(path) => cx.reveal_path(&path),
            Err(e) => self.failed("Could not show the workflow in its folder", &e, cx),
        }
    }

    /// The right-click menu of the tab of `uid`.
    pub(crate) fn tab_menu(&self, uid: u64, me: &Entity<Shell>, cx: &App) -> Vec<Item> {
        if let Some(page) = PageKind::of(uid) {
            return Self::page_menu(page, me);
        }
        let canvas = self.panels.graph().read(cx);
        let Some(i) = canvas.tab_of(uid) else {
            return Vec::new();
        };
        let tab = canvas.workflows().into_iter().nth(i);
        let (pinned, filed) = tab.map_or((false, false), |t| (t.pinned, t.path.is_some()));
        let item = |label: &str,
                    action: &dyn Action,
                    run: fn(&mut Shell, u64, &mut Window, &mut Context<Shell>)| {
            let me = me.clone();
            let item = Item::new(label.to_owned(), move |window, cx| {
                me.update(cx, |shell, cx| run(shell, uid, window, cx))
            });
            match actions::action_shortcut(action) {
                Some(keys) => item.keys(keys),
                None => item,
            }
        };
        let any = |which| !canvas.tabs_to_close(which, i).is_empty();
        vec![
            item("Close", &actions::CloseWorkflow, |s, uid, w, cx| {
                s.close_workflows(CloseTabs::This, Some(uid), w, cx)
            }),
            item(
                "Close Others",
                &actions::CloseOtherWorkflows,
                |s, uid, w, cx| s.close_workflows(CloseTabs::Others, Some(uid), w, cx),
            )
            .enabled(any(CloseTabs::Others)),
            item(
                "Close Left",
                &actions::CloseWorkflowsToTheLeft,
                |s, uid, w, cx| s.close_workflows(CloseTabs::Left, Some(uid), w, cx),
            )
            .enabled(any(CloseTabs::Left)),
            item(
                "Close Right",
                &actions::CloseWorkflowsToTheRight,
                |s, uid, w, cx| s.close_workflows(CloseTabs::Right, Some(uid), w, cx),
            )
            .enabled(any(CloseTabs::Right)),
            Item::separator(),
            item(
                "Close Saved",
                &actions::CloseSavedWorkflows,
                |s, uid, w, cx| s.close_workflows(CloseTabs::Saved, Some(uid), w, cx),
            )
            .enabled(any(CloseTabs::Saved)),
            item("Close All", &actions::CloseAllWorkflows, |s, uid, w, cx| {
                s.close_workflows(CloseTabs::All, Some(uid), w, cx)
            })
            .enabled(any(CloseTabs::All)),
            Item::separator(),
            item(
                if pinned { "Unpin Tab" } else { "Pin Tab" },
                &actions::PinWorkflow,
                |s, uid, w, cx| s.pin_workflow(uid, w, cx),
            ),
            Item::separator(),
            item("Copy Path", &actions::CopyWorkflowPath, |s, uid, _, cx| {
                s.copy_tab_path(uid, cx)
            })
            .enabled(filed),
            item(
                "Show in Folder",
                &actions::ShowWorkflowInFolder,
                |s, uid, _, cx| s.reveal_tab(uid, cx),
            )
            .enabled(filed),
            Item::separator(),
            item("Rename…", &actions::RenameWorkflow, |s, uid, w, cx| {
                s.rename_tab(uid, w, cx)
            }),
            item("Duplicate", &actions::DuplicateWorkflow, |s, uid, w, cx| {
                s.duplicate_tab(uid, w, cx)
            }),
            item(
                "Save as Template…",
                &actions::SaveAsTemplate,
                |s, uid, w, cx| s.save_as_template(uid, w, cx),
            )
            .enabled(self.bridge.read(cx).engine().is_some()),
        ]
    }

    /// The tab commands of the menus and the keymap, on the window's root.
    pub(super) fn tab_actions(&self, root: Stateful<Div>, cx: &mut Context<Self>) -> Stateful<Div> {
        // With a page on screen these are not about the workflow behind it.
        let on_screen = |this: &Self, cx: &App| match this.pages.shown() {
            Some(page) => page.kind.uid(),
            None => this.panels.graph().read(cx).active_uid(),
        };
        root.on_action(cx.listener(|this, _: &actions::CloseWorkflow, w, cx| {
            this.close_workflows(CloseTabs::This, None, w, cx)
        }))
        .on_action(
            cx.listener(|this, _: &actions::CloseOtherWorkflows, w, cx| {
                this.close_workflows(CloseTabs::Others, None, w, cx)
            }),
        )
        .on_action(
            cx.listener(|this, _: &actions::CloseWorkflowsToTheLeft, w, cx| {
                this.close_workflows(CloseTabs::Left, None, w, cx)
            }),
        )
        .on_action(
            cx.listener(|this, _: &actions::CloseWorkflowsToTheRight, w, cx| {
                this.close_workflows(CloseTabs::Right, None, w, cx)
            }),
        )
        .on_action(
            cx.listener(|this, _: &actions::CloseSavedWorkflows, w, cx| {
                this.close_workflows(CloseTabs::Saved, None, w, cx)
            }),
        )
        .on_action(cx.listener(|this, _: &actions::CloseAllWorkflows, w, cx| {
            this.close_workflows(CloseTabs::All, None, w, cx)
        }))
        .on_action(
            cx.listener(|this, _: &actions::ReopenClosedWorkflow, w, cx| {
                this.show_canvas(w, cx);
                this.graph_do(cx, |c, cx| c.reopen_closed(cx))
            }),
        )
        .on_action(cx.listener(|this, _: &actions::NextWorkflow, w, cx| this.step_tab(true, w, cx)))
        .on_action(
            cx.listener(|this, _: &actions::PreviousWorkflow, w, cx| this.step_tab(false, w, cx)),
        )
        .on_action(cx.listener(|this, a: &actions::GoToWorkflow, w, cx| {
            let number = a.number;
            this.show_canvas(w, cx);
            this.graph_do(cx, |c, cx| c.go_to_tab(number, cx))
        }))
        .on_action(
            cx.listener(|this, _: &actions::WorkflowBack, w, cx| this.go_workflow(true, w, cx)),
        )
        .on_action(
            cx.listener(|this, _: &actions::WorkflowForward, w, cx| this.go_workflow(false, w, cx)),
        )
        .on_action(cx.listener(move |this, _: &actions::PinWorkflow, w, cx| {
            this.pin_workflow(on_screen(this, cx), w, cx)
        }))
        .on_action(
            cx.listener(move |this, _: &actions::RenameWorkflow, w, cx| {
                this.rename_tab(on_screen(this, cx), w, cx)
            }),
        )
        .on_action(
            cx.listener(move |this, _: &actions::DuplicateWorkflow, w, cx| {
                this.duplicate_tab(on_screen(this, cx), w, cx)
            }),
        )
        .on_action(
            cx.listener(move |this, _: &actions::SaveAsTemplate, w, cx| {
                let uid = on_screen(this, cx);
                if PageKind::of(uid).is_none() && !this.start_open {
                    this.save_as_template(uid, w, cx)
                }
            }),
        )
        .on_action(cx.listener(|this, a: &actions::SaveFileAsTemplate, w, cx| {
            this.save_file_as_template(&a.path, w, cx)
        }))
        .on_action(
            cx.listener(move |this, _: &actions::CopyWorkflowPath, _, cx| {
                this.copy_tab_path(on_screen(this, cx), cx)
            }),
        )
        .on_action(
            cx.listener(move |this, _: &actions::ShowWorkflowInFolder, _, cx| {
                this.reveal_tab(on_screen(this, cx), cx)
            }),
        )
        .on_action(cx.listener(|this, a: &actions::PreviewWorkflow, w, cx| {
            let path = a.path.clone();
            let list = w.focused(cx);
            this.preview(w, cx, |c, cx| c.preview_workflow_path(path, cx));
            // Looking through the tree leaves the keyboard there.
            if let Some(list) = list {
                w.focus(&list, cx);
            }
        }))
        .on_action(
            cx.listener(|this, a: &actions::OpenTemplate, w, cx| this.open_template(a, w, cx)),
        )
        .on_action(cx.listener(|this, _: &actions::SwitchWorkflow, w, cx| this.switch(true, w, cx)))
        .on_action(
            cx.listener(|this, _: &actions::SwitchWorkflowBack, w, cx| this.switch(false, w, cx)),
        )
        .on_modifiers_changed(cx.listener(
            |this, e: &ModifiersChangedEvent, window, cx| {
                if this.switcher.as_ref().is_some_and(|s| s.held) && !holds(&e.modifiers) {
                    this.choose(window, cx);
                }
            },
        ))
    }

    // ----- the switcher -----

    /// Ctrl+Tab: opens the switcher at the workflow used before this one, or goes one further in it.
    fn switch(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.switcher.is_none() {
            let tabs = self.tabs_by_use(cx);
            if tabs.len() < 2 {
                return;
            }
            let focus = cx.focus_handle();
            window.focus(&focus, cx);
            self.switcher = Some(Switcher {
                tabs,
                at: 0,
                held: holds(&window.modifiers()),
                focus,
                scroll: ScrollHandle::new(),
            });
        }
        self.step_switcher(forward, cx);
    }

    fn step_switcher(&mut self, forward: bool, cx: &mut Context<Self>) {
        if let Some(s) = &mut self.switcher {
            let n = s.tabs.len();
            s.at = (s.at + if forward { 1 } else { n - 1 }) % n;
            s.scroll.scroll_to_item(s.at);
            cx.notify();
        }
    }

    /// Goes to the workflow the switcher is at.
    fn choose(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(uid) = self
            .switcher
            .take()
            .and_then(|s| s.tabs.get(s.at).map(|t| t.uid))
        {
            self.show_workflow(uid, window, cx);
        }
    }

    /// Escape, or a press outside: the workflow on screen stays. False when the switcher is not open.
    pub(super) fn close_switcher(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let open = self.switcher.take().is_some();
        if open {
            self.focus_canvas(window, cx);
            cx.notify();
        }
        open
    }

    pub(super) fn switcher_list(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let s = self.switcher.as_ref()?;
        let list = s.tabs.iter().enumerate().map(|(i, t)| {
            let marks = div()
                .w(theme::px_size(tk::Size::Icon))
                .flex_none()
                .when(t.dirty, |d| {
                    d.child(
                        div()
                            .size(theme::scaled(tk::dock::DIRTY_DOT))
                            .rounded(theme::px_radius(tk::Radius::Full))
                            .bg(theme::color(tk::ColorRole::Foreground)),
                    )
                });
            let folder = t.path.as_deref().and_then(|p| p.parent()?.file_name());
            let folder = folder.map(|f| f.to_string_lossy().into_owned());
            rows::row(("switcher", i), i == s.at)
                .debug_selector(|| format!("switcher-{i}"))
                .aria_label(t.title.clone())
                .aria_selected(i == s.at)
                .child(marks)
                .child(rows::glyph(
                    PageKind::of(t.uid).map_or(Icon::Workflow, PageKind::icon),
                ))
                .child(rows::name(t.title.clone()))
                .children(folder.map(rows::note))
                .on_mouse_move(cx.listener(move |this, _: &MouseMoveEvent, _, cx| {
                    if let Some(s) = this.switcher.as_mut().filter(|s| s.at != i) {
                        s.at = i;
                        cx.notify();
                    }
                }))
                .on_click(cx.listener(move |this, _, window, cx| {
                    if let Some(s) = &mut this.switcher {
                        s.at = i;
                    }
                    this.choose(window, cx);
                }))
        });
        let card = div()
            .id("switcher")
            .role(Role::ListBox)
            .aria_label("Switch workflow")
            .track_focus(&s.focus)
            .occlude()
            .w(theme::scaled(tk::dock::SWITCHER_WIDTH))
            .max_w_full()
            .max_h_full()
            .overflow_y_scroll()
            .track_scroll(&s.scroll)
            .py(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Popup)
            .children(list)
            .on_mouse_down_out(cx.listener(|this, _, window, cx| {
                this.close_switcher(window, cx);
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                match e.keystroke.key.as_str() {
                    "down" | "tab" => this.step_switcher(!e.keystroke.modifiers.shift, cx),
                    "up" => this.step_switcher(false, cx),
                    "enter" | "space" => this.choose(window, cx),
                    _ => return,
                }
                cx.stop_propagation();
            }));
        Some(
            div()
                .absolute()
                .inset_0()
                .flex()
                .flex_col()
                .items_center()
                .py(theme::scaled(tk::dock::SWITCHER_TOP))
                .child(
                    div()
                        .relative()
                        .max_w_full()
                        .min_h_0()
                        .flex()
                        .flex_col()
                        .child(card)
                        .child(crate::pick_list::scrollbar(&s.scroll))
                        .child(crate::tip::modal("switcher-mark")),
                )
                .into_any_element(),
        )
    }

    // ----- between sessions -----

    /// Opens the tabs of the last session and keeps them written down from here on. Returns how many there are.
    pub(crate) fn restore_tabs(&mut self, cx: &mut Context<Self>) -> usize {
        let saved = self.tabs.store.load();
        let count = self
            .panels
            .graph()
            .update(cx, |c, cx| c.restore_tabs(&saved, cx));
        self.tabs.written = Some(saved);
        count
    }

    /// The pages of the last session after its workflows, the one that was on screen on it again. Whether there is one.
    pub(crate) fn restore_pages(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let saved = self.tabs.written.as_ref().map(|t| t.pages.clone());
        self.open_saved_pages(&saved.unwrap_or_default(), window, cx)
    }

    /// The tabs changed: one write for a burst of changes. Run Until Cancelled ends with its workflow's tab.
    pub(crate) fn tabs_changed(&mut self, cx: &mut Context<Self>) {
        self.end_until_closed(cx);
        if self.tabs.written.is_none() || std::mem::replace(&mut self.tabs.due, true) {
            return;
        }
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(tk::timing::LAYOUT_SAVE_DEBOUNCE)
                .await;
            this.update(cx, |this, cx| this.write_tabs(cx)).ok();
        })
        .detach();
    }

    pub(crate) fn write_tabs(&mut self, cx: &mut Context<Self>) {
        self.tabs.due = false;
        let Some(written) = &self.tabs.written else {
            return;
        };
        let mut now = self.panels.graph().read(cx).saved_tabs();
        now.pages = self.pages.saved(cx);
        if now == *written {
            return;
        }
        match self.tabs.store.save(&now) {
            Ok(()) => self.tabs.written = Some(now),
            Err(e) => tracing::warn!("could not save the open tabs: {e}"),
        }
    }
}
