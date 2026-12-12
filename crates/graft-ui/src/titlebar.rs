//! The window's top rows. Row one: the Graft glyph and name, the menus (File, Edit, View, Graph,
//! Window, Help) and, at the far right, the Run button (its state, tooltip and the queue count
//! carry the run options). Row two: one tab per open workflow with its title, an unsaved dot and a
//! close button; "+" opens a blank workflow, middle-click closes, tabs drag to reorder, an overflow
//! menu lists every tab, and Ctrl+Tab, Ctrl+W and Ctrl+T work from the keymap.

use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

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
            .child(div().type_role(tk::TypeRole::Title).child("Graft"))
            .child(div().h_full().flex_1().min_w_0().flex().items_center().child(self.menu_bar.clone()))
            .child(button)
    }

    /// The workflow tab row: gpui-kit's folder tabs (the active tab joins the canvas below, thin
    /// dividers between the others, an overflow menu when crowded), fed by the theme bridge. Each tab adds
    /// an unsaved dot before the name and a close button after it; "+" sits at the far right.
    pub(crate) fn render_tab_row(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tabs: Vec<WorkflowInfo> = self.panels.graph().read(cx).workflows();
        let active = tabs.iter().position(|t| t.active).unwrap_or(0);
        let plus = div().px(theme::px_space(tk::Space::Xs)).child(
            icon_button("wf-new", Icon::Plus, false, true)
                .tooltip(|window, cx| Tooltip::new("New workflow (Ctrl+T)").build(window, cx))
                // The new workflow takes the keyboard, so Space opens the palette as its empty state says.
                .on_click(cx.listener(|this, _, window, cx| {
                    this.graph_do(cx, |c, cx| c.new_workflow(cx));
                    this.focus_canvas(window, cx);
                })),
        );
        let tab = |i: usize, t: &WorkflowInfo| {
            let (title, ghost) = (t.title.clone(), t.title.clone());
            let dot = t.dirty.then(|| div().size(px(tk::dock::DIRTY_DOT)).flex_none().rounded(theme::px_radius(tk::Radius::Full)).bg(theme::color(tk::ColorRole::Foreground)));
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
                .on_mouse_up(MouseButton::Middle, cx.listener(move |this, _, _, cx| this.graph_do(cx, |c, cx| c.close_workflow(i, cx))))
                .on_drag(TabDrag { from: i, title }, move |_, _, _, cx| cx.new(|_| TabGhost(ghost.clone())))
                .drag_over::<TabDrag>(|s, _, _, _| s.border_l_2().border_color(theme::color(tk::ColorRole::Accent)))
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
                    .menu(true)
                    .max_width(px(tk::dock::TAB_MAX_WIDTH))
                    .selected_index(active)
                    .suffix(plus)
                    .children(tabs.iter().enumerate().map(|(i, t)| tab(i, t))),
            )
    }
}
