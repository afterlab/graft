//! The workspace: the middle column of the window, between the sidebars and above the bottom panel. It
//! holds the workflow tabs (`workspace/tabs.rs`) and, joined to the active one, the canvas; the start
//! screen and its notices cover the canvas. Being one panel of the dock area, it narrows with the
//! sidebars, so the tabs always sit over the canvas they belong to.

use gpui_kit::base::ElementExt as _;
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::*;
use std::{cell::Cell, rc::Rc};

use crate::canvas::{CanvasView, WorkflowInfo};
use crate::frame::header_height;
use crate::panels::PanelKind;
use crate::shell::Shell;

mod tabs;

pub struct Workspace {
    canvas: Entity<CanvasView>,
    /// Set once the shell exists: it owns the start screen and handles what the tabs ask for.
    shell: Option<(WeakEntity<Shell>, Subscription)>,
    tabs: tabs::TabRow,
    /// The tab row and what lies over the canvas are views of their own: the canvas draws a frame of its own while
    /// something moves on it, and they stand still.
    parts: [Entity<Part>; 2],
    /// Where the canvas is in the window, from the last paint.
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
}

/// A still part of the workspace, drawn again when the workspace changes.
struct Part {
    workspace: WeakEntity<Workspace>,
    draw: fn(&mut Workspace, &mut Window, &mut Context<Workspace>) -> AnyElement,
    _follow: Subscription,
}

impl Render for Part {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let draw = self.draw;
        self.workspace
            .update(cx, |workspace, cx| draw(workspace, window, cx))
            .unwrap_or_else(|_| Empty.into_any_element())
    }
}

impl Workspace {
    pub fn new(canvas: Entity<CanvasView>, cx: &mut Context<Self>) -> Self {
        // A tab shows that the assistant works on its workflow.
        cx.observe_global::<crate::assistant::Working>(|_, cx| cx.notify())
            .detach();
        let me = cx.entity();
        let parts = [Self::draw_tabs, Self::draw_over].map(|draw| {
            cx.new(|cx| Part {
                workspace: me.downgrade(),
                draw,
                _follow: cx.observe(&me, |_, _, cx| cx.notify()),
            })
        });
        Self {
            canvas,
            parts,
            shell: None,
            tabs: tabs::TabRow::new(cx),
            canvas_bounds: Rc::default(),
        }
    }

    fn draw_tabs(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.render_tabs(window, cx).into_any_element()
    }

    /// The start screen, and the notices over it or over a page.
    fn draw_over(&mut self, _: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let over = self
            .shell
            .as_ref()
            .and_then(|(shell, _)| shell.upgrade())
            .map(|shell| shell.read(cx).over_canvas())
            .unwrap_or_default();
        div().size_full().children(over).into_any_element()
    }

    pub fn attach(&mut self, shell: &Entity<Shell>, cx: &mut Context<Self>) {
        let follow = cx.observe(shell, |_, _, cx| cx.notify());
        self.shell = Some((shell.downgrade(), follow));
    }

    /// The tabs of the row: the workflows and the open pages.
    fn all_tabs(&self, cx: &App) -> Vec<WorkflowInfo> {
        let shell = self.shell.as_ref().and_then(|(s, _)| s.upgrade());
        match shell {
            Some(shell) => shell.read(cx).all_tabs(cx),
            None => self.canvas.read(cx).workflows(),
        }
    }

    /// Run something on the shell, which follows what changed.
    fn with_shell(&self, cx: &mut App, f: impl FnOnce(&mut Shell, &mut Context<Shell>)) {
        if let Some((shell, _)) = &self.shell {
            shell.update(cx, f).ok();
        }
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
        let shell = self.shell.as_ref().and_then(|(s, _)| s.upgrade());
        let covered = (shell.as_ref()).is_some_and(|shell| shell.read(cx).canvas_covered());
        // Not in a part of its own: what moves on a page would draw the whole part again.
        let page = shell.and_then(|shell| Some(shell.read(cx).pages.shown()?.view.clone()));
        self.canvas.update(cx, |canvas, _| canvas.covered = covered);
        let [tabs, over] = &self.parts;
        let row = StyleRefinement::default()
            .w_full()
            .h(header_height())
            .flex_none();
        // Without its place given it would stand below the canvas, out of sight.
        let whole = StyleRefinement::default().absolute().inset_0().size_full();
        let bounds = self.canvas_bounds.clone();
        div()
            .size_full()
            .flex()
            .flex_col()
            // The extra buttons of a mouse: back and forward through the workflows visited.
            .on_mouse_down(
                MouseButton::Navigate(NavigationDirection::Back),
                cx.listener(|this, _, window, cx| {
                    this.with_shell(cx, |shell, cx| shell.go_workflow(true, window, cx))
                }),
            )
            .on_mouse_down(
                MouseButton::Navigate(NavigationDirection::Forward),
                cx.listener(|this, _, window, cx| {
                    this.with_shell(cx, |shell, cx| shell.go_workflow(false, window, cx))
                }),
            )
            .child(crate::kept::kept(tabs.clone(), row))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .relative()
                    .overflow_hidden()
                    .on_prepaint(move |b, _, _| bounds.set(b))
                    .child(self.canvas.clone())
                    .children(page.map(|page| div().absolute().inset_0().child(page)))
                    .child(crate::kept::kept(over.clone(), whole)),
            )
    }
}
