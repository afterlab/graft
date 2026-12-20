//! The workspace: the middle column of the window, between the sidebars and above the bottom panel. It
//! holds the workflow tabs (`workspace/tabs.rs`) and, joined to the active one, the canvas; the start
//! screen and its notices cover the canvas. Being one panel of the dock area, it narrows with the
//! sidebars, so the tabs always sit over the canvas they belong to.

use gpui_kit::base::ElementExt as _;
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::*;
use std::{cell::Cell, rc::Rc};

use crate::canvas::CanvasView;
use crate::panels::PanelKind;
use crate::shell::Shell;

mod tabs;

pub struct Workspace {
    canvas: Entity<CanvasView>,
    /// Set once the shell exists: it owns the start screen and handles what the tabs ask for.
    shell: Option<(WeakEntity<Shell>, Subscription)>,
    tabs: tabs::TabRow,
    /// Where the canvas is in the window, from the last paint.
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
}

impl Workspace {
    pub fn new(canvas: Entity<CanvasView>, cx: &mut Context<Self>) -> Self {
        // A tab shows that the assistant works on its workflow.
        cx.observe_global::<crate::assistant::Working>(|_, cx| cx.notify())
            .detach();
        Self {
            canvas,
            shell: None,
            tabs: tabs::TabRow::new(cx),
            canvas_bounds: Rc::default(),
        }
    }

    pub fn attach(&mut self, shell: &Entity<Shell>, cx: &mut Context<Self>) {
        let follow = cx.observe(shell, |_, _, cx| cx.notify());
        self.shell = Some((shell.downgrade(), follow));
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
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let over = self
            .shell
            .as_ref()
            .and_then(|(shell, _)| shell.upgrade())
            .map(|shell| shell.read(cx).over_canvas())
            .unwrap_or_default();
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
            .child(self.render_tabs(window, cx))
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
