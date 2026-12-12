//! The window's top rows. Row one: the Leaxer glyph and name, the menus (File, Edit, View, Graph,
//! Window, Help) and, at the far right, the Run button (its state, tooltip and the queue count
//! carry the run options). Row two: one tab per open workflow with its title, an unsaved dot and a
//! close button; "+" opens a blank workflow, middle-click closes, tabs drag to reorder, an overflow
//! menu lists every tab, and Ctrl+Tab, Ctrl+W and Ctrl+T work from the keymap.

use gpui_kit::component::menu::AppMenuBar;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_tokens as tk;

use crate::canvas::WorkflowInfo;
use crate::chrome::{self, icon_button};
use crate::icons::{Icon, icon};
use crate::shell::Shell;
use crate::theme::{self, StyledExt};

/// The payload of a tab being dragged: its position.
#[derive(Clone)]
pub struct TabDrag {
    pub from: usize,
    pub title: String,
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

/// The menu bar entity, built once the menus are installed.
pub fn menu_bar(cx: &mut App) -> Entity<AppMenuBar> {
    AppMenuBar::new(cx)
}

impl Shell {
    pub(crate) fn render_menu_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (has_engine, running) = {
            let bridge = self.bridge.read(cx);
            (bridge.engine().is_some(), bridge.jobs_active())
        };
        let (glyph, tip) = if running > 0 {
            (Icon::Close, format!("Cancel the run ({running} in the queue)"))
        } else if has_engine {
            (Icon::Play, "Run the graph (Ctrl+Enter)".to_owned())
        } else {
            (Icon::Play, "No engine is attached".to_owned())
        };
        let button = icon_button("run", glyph, running > 0, has_engine)
            .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
            .on_click(cx.listener(move |this, _, _, cx| {
                if running > 0 { this.cancel_run(cx) } else { this.run_graph(cx) }
            }));
        chrome::bar(true)
            .h(chrome::title_bar_height())
            .child(icon(Icon::Brand, tk::Size::Icon, tk::ColorRole::Accent))
            .child(div().type_role(tk::TypeRole::Title).child("Leaxer"))
            .child(div().h_full().flex_1().min_w_0().flex().items_center().child(self.menu_bar.clone()))
            .child(button)
    }

    pub(crate) fn render_tab_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tabs: Vec<WorkflowInfo> = self.panels.graph().read(cx).workflows();
        let many = tabs.len() > 1;
        let ink = |active: bool| theme::color(if active { tk::ColorRole::Foreground } else { tk::ColorRole::Muted });
        let strip = tabs.iter().enumerate().map(|(i, t)| {
            let title = t.title.clone();
            let ghost = title.clone();
            div()
                .id(("wf-tab", i))
                .group("wf-tab")
                .h_full()
                .flex_none()
                .max_w(px(tk::dock::TAB_MAX_WIDTH))
                .px(theme::px_space(tk::Space::S))
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .cursor_pointer()
                .type_role(tk::TypeRole::Ui)
                .text_color(ink(t.active))
                .border_r_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .when(t.active, |d| d.bg(theme::color(tk::ColorRole::Canvas)).border_t_2().border_color(theme::color(tk::ColorRole::Accent)))
                .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
                .on_click(cx.listener(move |this, _, _, cx| this.graph_do(cx, |c, cx| c.activate_workflow(i, cx))))
                .on_mouse_up(MouseButton::Middle, cx.listener(move |this, _, _, cx| this.graph_do(cx, |c, cx| c.close_workflow(i, cx))))
                .on_drag(TabDrag { from: i, title }, move |_, _, _, cx| cx.new(|_| TabGhost(ghost.clone())))
                .drag_over::<TabDrag>(|s, _, _, _| s.border_l_2().border_color(theme::color(tk::ColorRole::Accent)))
                .on_drop(cx.listener(move |this, d: &TabDrag, _, cx| {
                    let from = d.from;
                    this.graph_do(cx, |c, cx| c.move_workflow(from, i, cx));
                }))
                .child(div().min_w_0().truncate().child(t.title.clone()))
                .when(t.dirty, |d| d.child(div().size(px(tk::dock::DIRTY_DOT)).flex_none().rounded(theme::px_radius(tk::Radius::Full)).bg(theme::color(tk::ColorRole::Accent))))
                .child(
                    div()
                        .id(("wf-close", i))
                        .flex_none()
                        .rounded(theme::px_radius(tk::Radius::Small))
                        .hover(|s| s.bg(theme::hsla(tk::surface(4, tk::State::Hover))))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.graph_do(cx, |c, cx| c.close_workflow(i, cx));
                        }))
                        .child(icon(Icon::Close, tk::Size::IconSmall, tk::ColorRole::Muted)),
                )
        });
        chrome::bar(true)
            .h(theme::px_size(tk::Size::TabBar))
            .px_0()
            .gap_0()
            .relative()
            .child(div().id("wf-strip").h_full().flex_1().min_w_0().flex().overflow_x_scroll().children(strip))
            .child(div().px(theme::px_space(tk::Space::Xs)).child(icon_button("wf-new", Icon::Plus, false, true).tooltip(|window, cx| Tooltip::new("New workflow (Ctrl+T)").build(window, cx)).on_click(cx.listener(|this, _, _, cx| this.graph_do(cx, |c, cx| c.new_workflow(cx))))))
            .when(many, |d| {
                d.child(div().pr(theme::px_space(tk::Space::Xs)).child(icon_button("wf-list-toggle", Icon::CaretDown, self.tab_list_open, true).tooltip(|window, cx| Tooltip::new("All workflows").build(window, cx)).on_mouse_down(MouseButton::Left, cx.listener(|this, _, _, cx| {
                    this.tab_list_open = !this.tab_list_open;
                    cx.stop_propagation();
                    cx.notify();
                }))))
            })
    }
    /// The overflow list of every workflow (opened from the chevron at the right of the tab row).
    pub(crate) fn render_tab_list(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let tabs: Vec<WorkflowInfo> = self.panels.graph().read(cx).workflows();
        let ink = |active: bool| theme::color(if active { tk::ColorRole::Foreground } else { tk::ColorRole::Muted });
        self.tab_list_open.then(|| {
            let rows = tabs.iter().enumerate().map(|(i, t)| {
                div()
                    .id(("wf-list", i))
                    .h(theme::px_size(tk::Size::Control))
                    .px(theme::px_space(tk::Space::S))
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .cursor_pointer()
                    .type_role(tk::TypeRole::Ui)
                    .text_color(ink(t.active))
                    .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.tab_list_open = false;
                        this.graph_do(cx, |c, cx| c.activate_workflow(i, cx));
                    }))
                    .child(div().flex_1().truncate().child(t.title.clone()))
                    .when(t.dirty, |d| d.child(div().size(px(tk::dock::DIRTY_DOT)).rounded(theme::px_radius(tk::Radius::Full)).bg(theme::color(tk::ColorRole::Accent))))
            });
            div()
                .absolute()
                .top(chrome::title_bar_height() + theme::px_size(tk::Size::TabBar))
                .right(theme::px_space(tk::Space::S))
                .w(px(tk::dock::TAB_LIST_WIDTH))
                .occlude()
                .py(theme::px_space(tk::Space::Xxs))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .elevation(tk::Elevation::Popup)
                .children(rows)
                .into_any_element()
        })
    }
}
