//! The workspace: the middle column of the window, between the sidebars and above the bottom panel. It
//! holds the workflow tabs and, joined to the active one, the canvas; the start screen and its notices
//! cover the canvas. Being one panel of the dock area, it narrows with the sidebars, so the tabs always
//! sit over the canvas they belong to.

use gpui_kit::base::ElementExt as _;
use gpui_kit::component::Sizable;
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::tab::{Tab, TabBar};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::{cell::Cell, rc::Rc};

use crate::canvas::{CanvasView, WorkflowInfo};
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::panels::PanelKind;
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

pub struct Workspace {
    canvas: Entity<CanvasView>,
    /// Set once the shell exists: it owns the start screen and handles what the tabs ask for.
    shell: Option<(WeakEntity<Shell>, Subscription)>,
    /// The tab strip's scroll (the overflow menu shows only when it can scroll).
    tab_scroll: ScrollHandle,
    /// The tab last scrolled into view, so a newly active tab is revealed once.
    tab_revealed: Cell<Option<usize>>,
    /// Where the canvas is in the window, from the last paint.
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
}

impl Workspace {
    pub fn new(canvas: Entity<CanvasView>, _: &mut Context<Self>) -> Self {
        Self {
            canvas,
            shell: None,
            tab_scroll: ScrollHandle::new(),
            tab_revealed: Cell::default(),
            canvas_bounds: Rc::default(),
        }
    }

    pub fn attach(&mut self, shell: &Entity<Shell>, cx: &mut Context<Self>) {
        let follow = cx.observe(shell, |_, _, cx| cx.notify());
        self.shell = Some((shell.downgrade(), follow));
    }

    /// Run a command on the canvas through the shell, which follows what changed.
    fn graph_do(&self, cx: &mut App, f: impl FnOnce(&mut CanvasView, &mut Context<CanvasView>)) {
        if let Some((shell, _)) = &self.shell {
            shell.update(cx, |shell, cx| shell.graph_do(cx, f)).ok();
        }
    }

    fn focus_canvas(&self, window: &mut Window, cx: &mut App) {
        let focus = self.canvas.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
    }

    fn render_tab(&self, i: usize, t: &WorkflowInfo, cx: &mut Context<Self>) -> Tab {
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
    }

    /// The workflow tabs: document tabs (the kit's folder variant), each with an unsaved dot, its name
    /// and a close button; the active one is filled with the canvas colour and joins the canvas. "+"
    /// sits at the right end, with the overflow menu before it when the tabs do not all fit.
    fn render_tabs(&self, cx: &mut Context<Self>) -> Div {
        let tabs: Vec<WorkflowInfo> = self.canvas.read(cx).workflows();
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
        let height = theme::px_size(tk::Size::TabBar);
        // Whether the tabs overflow is known after layout only: when that changes (a sidebar was dragged, a
        // tab opened), draw once more with or without the menu.
        let overflows = self.tab_scroll.max_offset().x > Pixels::ZERO;
        let (scroll, me) = (self.tab_scroll.clone(), cx.entity_id());
        let measure = canvas(
            move |_, window, _| {
                if (scroll.max_offset().x > Pixels::ZERO) != overflows {
                    window.on_next_frame(move |_, cx| cx.notify(me));
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .size_0();
        let items: Vec<Tab> = tabs
            .iter()
            .enumerate()
            .map(|(i, t)| self.render_tab(i, t, cx))
            .collect();
        div()
            .w_full()
            .flex_none()
            .h(height)
            .relative()
            .flex()
            .flex_col()
            .justify_end()
            .overflow_hidden()
            .bg(theme::color(tk::ColorRole::Surface))
            .child(
                TabBar::new("wf-tabs")
                    .folder()
                    .with_size(tab_size(height))
                    .track_scroll(&self.tab_scroll)
                    .menu(overflows)
                    .max_width(px(tk::dock::TAB_MAX_WIDTH))
                    .selected_index(active)
                    .suffix(plus)
                    .children(items),
            )
            // After the bar, so it reads this frame's layout.
            .child(measure)
    }
}

/// The largest of the kit's tab sizes that fits a row this tall (they do not follow the interface scale).
fn tab_size(row: Pixels) -> gpui_kit::component::Size {
    use gpui_kit::component::Size;
    match f32::from(row) {
        h if h >= 40.0 => Size::Large,
        h if h >= 36.0 => Size::Medium,
        h if h >= 28.0 => Size::Small,
        _ => Size::XSmall,
    }
}

impl EventEmitter<PanelEvent> for Workspace {}

impl Focusable for Workspace {
    fn focus_handle(&self, cx: &App) -> FocusHandle {
        self.canvas.read(cx).focus_handle(cx)
    }
}

impl BasePanel for Workspace {
    fn panel_name(&self) -> &'static str {
        PanelKind::Graph.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for Workspace {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Graph.title()
    }
}

impl Render for Workspace {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let over = self
            .shell
            .as_ref()
            .and_then(|(shell, _)| shell.upgrade())
            .map(|shell| shell.read(cx).over_canvas(self.canvas_bounds.get()))
            .unwrap_or_default();
        let bounds = self.canvas_bounds.clone();
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(self.render_tabs(cx))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .relative()
                    .overflow_hidden()
                    .on_prepaint(move |b, _, _| bounds.set(b))
                    .child(
                        AnyView::from(self.canvas.clone())
                            .cached(StyleRefinement::default().absolute().size_full()),
                    )
                    .children(over),
            )
    }
}
