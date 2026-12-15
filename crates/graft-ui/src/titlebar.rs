//! The window's top rows. Row one: the Graft glyph and name and the menus (File, Edit, View, Graph, Run,
//! Window, Help); Run itself is the floating Run widget in the canvas (`run_widget`). Row two: one tab
//! per open workflow with its title, an unsaved dot and a close button; "+" opens a blank workflow, middle-click closes, tabs drag to reorder, an overflow
//! menu lists every tab, and Ctrl+Tab, Ctrl+W and Ctrl+N (or Ctrl+T) work from the keymap.

use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use crate::actions;
use crate::canvas::WorkflowInfo;
use crate::chrome::{self, icon_button};
use crate::icons::{Icon, icon};
use crate::shell::Shell;
use crate::theme::{self, StyledExt};

/// The payload of a tab being dragged: its position.
#[derive(Clone)]
pub struct TabDrag {
    pub from: usize,
}

struct TabGhost(String);

impl Render for TabGhost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .px(theme::px_space(tk::Space::S))
            .h(theme::px_size(tk::Size::Control))
            .flex()
            .items_center()
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Accent))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Drag)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(self.0.clone())
    }
}

impl Shell {
    /// How many jobs the Run button started are still queued or running (a job the engine has not
    /// reported on yet counts, and so does a Run whose jobs the engine has not named yet).
    pub(crate) fn live_jobs(&self, cx: &App) -> usize {
        let board = self.bridge.read(cx).board();
        self.pending_runs
            + self
                .jobs
                .iter()
                .filter(|j| board.job(j).is_none_or(|r| r.live()))
                .count()
    }

    /// What the Run menu and the Run widget show now.
    pub(crate) fn run_state(&self, cx: &App) -> crate::menus::RunState {
        crate::menus::RunState {
            live: self.live_jobs(cx),
            count: self.run_count(cx),
            until: self.until.is_some(),
        }
    }

    /// A menu bar row's state: whether its action would do anything now, and its check for a toggle.
    pub(crate) fn menu_state(&self, action: &dyn Action, cx: &App) -> (bool, Option<bool>) {
        let is = |other: &dyn Action| action.partial_eq(other);
        let engine = self.bridge.read(cx).engine().is_some();
        if let Some(a) = action.as_any().downcast_ref::<actions::SetRunCount>() {
            return (true, Some(a.count == self.run_count(cx)));
        }
        if let Some(a) = action.as_any().downcast_ref::<actions::SetRunDock>() {
            return (
                true,
                Some(a.dock == self.panels.graph().read(cx).run_dock()),
            );
        }
        match () {
            _ if is(&NoAction) => (false, None),
            _ if is(&actions::CancelRun) => (self.stoppable(cx), None),
            _ if is(&actions::RunUntilCancelled) => {
                (engine && self.until.is_none(), Some(self.until.is_some()))
            }
            _ if is(&actions::RunGraph) || is(&actions::ValidateGraph) => (engine, None),
            _ if is(&actions::RunToSelected) => (
                engine && !self.panels.graph().read(cx).run_targets().is_empty(),
                None,
            ),
            _ if is(&actions::ToggleBottomDock) => (true, Some(self.bottom_dock_open(cx))),
            _ if is(&actions::ToggleLeftSidebar) => (
                true,
                Some(self.dock_open(gpui_kit::component::dock::DockPlacement::Left, cx)),
            ),
            _ if is(&actions::ToggleRightSidebar) => (
                true,
                Some(self.dock_open(gpui_kit::component::dock::DockPlacement::Right, cx)),
            ),
            _ => {
                let canvas = self.panels.graph().read(cx);
                (canvas.menu_enabled(action, cx), canvas.menu_checked(action))
            }
        }
    }

    pub(crate) fn render_menu_row(&self, _cx: &mut Context<Self>) -> impl IntoElement {
        chrome::bar(true)
            .h(chrome::title_bar_height())
            .child(icon(Icon::Brand, tk::Size::Icon, tk::ColorRole::Foreground))
            .child(div().type_role(tk::TypeRole::Title).child("Graft"))
            .child(
                div()
                    .h_full()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .child(self.menu_bar.clone()),
            )
    }

    /// The workflow tab row: gpui-kit's folder tabs (the active tab joins the canvas below, thin
    /// dividers between the others, an overflow menu only when they overflow), fed by the theme bridge. Each tab adds
    /// an unsaved dot before the name and a close button after it; "+" sits at the far right.
    pub(crate) fn render_tab_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tabs: Vec<WorkflowInfo> = self.panels.graph().read(cx).workflows();
        let active = tabs.iter().position(|t| t.active).unwrap_or(0);
        if self.tab_revealed.replace(Some(active)) != Some(active) {
            self.tab_scroll.scroll_to_item(active);
        }
        let plus = div().px(theme::px_space(tk::Space::Xs)).child(
            icon_button("wf-new", Icon::Plus, false, true)
                .tooltip(|window, cx| Tooltip::new("New workflow (Ctrl+N)").build(window, cx))
                // The new workflow takes the keyboard, so Space opens the palette as its empty state says.
                .on_click(cx.listener(|this, _, window, cx| {
                    this.graph_do(cx, |c, cx| c.new_workflow(cx));
                    this.focus_canvas(window, cx);
                })),
        );
        let tab = |i: usize, t: &WorkflowInfo| {
            let ghost = t.title.clone();
            let dot = t.dirty.then(|| {
                div()
                    .size(px(tk::dock::DIRTY_DOT))
                    .flex_none()
                    .rounded(theme::px_radius(tk::Radius::Full))
                    .bg(theme::color(tk::ColorRole::Foreground))
            });
            let close = div()
                .id(("wf-close", i))
                .flex_none()
                .rounded(theme::px_radius(tk::Radius::Small))
                .hover(|s| s.bg(theme::hsla(tk::surface(4, tk::State::Hover))))
                .on_click(cx.listener(move |this, _, window, cx| {
                    cx.stop_propagation();
                    this.graph_do(cx, |c, cx| c.close_workflow(i, cx));
                    this.focus_canvas(window, cx);
                }))
                .child(icon(Icon::Close, tk::Size::IconSmall, tk::ColorRole::Muted));
            Tab::new()
                .label(t.title.clone())
                .when_some(dot, |tab, dot| tab.prefix(dot))
                .suffix(close)
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.graph_do(cx, |c, cx| c.activate_workflow(i, cx));
                    this.focus_canvas(window, cx);
                }))
                .on_mouse_up(
                    MouseButton::Middle,
                    cx.listener(move |this, _, _, cx| {
                        this.graph_do(cx, |c, cx| c.close_workflow(i, cx))
                    }),
                )
                .on_drag(TabDrag { from: i }, move |_, _, _, cx| {
                    cx.new(|_| TabGhost(ghost.clone()))
                })
                .drag_over::<TabDrag>(|s, _, _, _| {
                    s.border_l_2()
                        .border_color(theme::color(tk::ColorRole::Accent))
                })
                .on_drop(cx.listener(move |this, d: &TabDrag, _, cx| {
                    let from = d.from;
                    this.graph_do(cx, |c, cx| c.move_workflow(from, i, cx));
                }))
        };
        div()
            .w_full()
            .flex_none()
            .h(theme::px_size(tk::Size::TabBar))
            .child(
                TabBar::new("wf-tabs")
                    .folder()
                    // The overflow menu only when the tabs do not all fit (measured at the last layout).
                    .track_scroll(&self.tab_scroll)
                    .menu(self.tab_scroll.max_offset().x > Pixels::ZERO)
                    .max_width(px(tk::dock::TAB_MAX_WIDTH))
                    .selected_index(active)
                    .suffix(plus)
                    .children(tabs.iter().enumerate().map(|(i, t)| tab(i, t))),
            )
    }
}
