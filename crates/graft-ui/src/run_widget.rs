//! The floating Run widget: a pill inside the canvas with Run (a white circle; Stop, a red one, while its runs
//! go), the Run count ("×4": a click opens Run > Run Count, the wheel steps it) and a chevron for the Run
//! menu. The canvas places it in one of eight docks (`canvas::run_dock`), vertical on the left and right
//! edges; dragging it shows the docks and it snaps to the nearest one on release. View > Run Widget Position
//! does the same from the menu.

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Size, TypeRole, canvas::run_pill as pill};

use crate::bridge::EngineBridge;
use crate::canvas::run_dock::pill_size;
use crate::canvas::{CanvasView, RunDock};
use crate::icons::{Icon, icon};
use crate::shell::Shell;
use crate::theme::{self, StyledExt};

/// A press on the widget, until it is let go: where in the widget it was grabbed and where the pointer is.
struct RunDrag {
    grab: Point<Pixels>,
    start: Point<Pixels>,
    at: Point<Pixels>,
    moved: bool,
}

/// The pointer must travel this far before a press becomes a drag (a click on a button stays a click).
const DRAG_START: f32 = 4.0;

pub struct RunWidget {
    shell: WeakEntity<Shell>,
    canvas: Entity<CanvasView>,
    bridge: Entity<EngineBridge>,
    drag: Option<RunDrag>,
    /// The drag that just ended ate the click its release would make.
    eaten: bool,
    _watch: Vec<Subscription>,
}

fn slot(id: &'static str) -> Stateful<Div> {
    let side = px(pill::BUTTON);
    div()
        .id(id)
        .size(side)
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(side / 2.0)
        .cursor_pointer()
}

impl RunWidget {
    pub fn new(
        shell: &Entity<Shell>,
        canvas: Entity<CanvasView>,
        bridge: Entity<EngineBridge>,
        cx: &mut Context<Self>,
    ) -> Self {
        // The Run state follows the jobs (bridge) and Run Until Cancelled and the count (shell).
        let watch = vec![
            cx.observe(shell, |_, _, cx| cx.notify()),
            cx.observe(&bridge, |_, _, cx| cx.notify()),
        ];
        Self {
            shell: shell.downgrade(),
            canvas,
            bridge,
            drag: None,
            eaten: false,
            _watch: watch,
        }
    }

    fn shell_do(&self, cx: &mut Context<Self>, f: impl FnOnce(&mut Shell, &mut Context<Shell>)) {
        if let Some(shell) = self.shell.upgrade() {
            shell.update(cx, f);
        }
    }

    /// While the widget is pressed: follows the pointer anywhere in the window and ends the drag on release.
    fn tracker(&self, cx: &mut Context<Self>) -> AnyElement {
        let weak = cx.weak_entity();
        canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let w = weak.clone();
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                    if phase == DispatchPhase::Capture {
                        w.update(cx, |this, cx| this.drag_move(e.position, cx)).ok();
                    }
                });
                let w = weak.clone();
                window.on_mouse_event(move |e: &MouseUpEvent, phase, _, cx| {
                    if phase == DispatchPhase::Capture && e.button == MouseButton::Left {
                        w.update(cx, |this, cx| this.drag_end(e.position, cx)).ok();
                    }
                });
            },
        )
        .absolute()
        .size_0()
        .into_any_element()
    }

    fn drag_move(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(d) = self.drag.as_mut() else { return };
        d.at = at;
        let (dx, dy) = (f32::from(at.x - d.start.x), f32::from(at.y - d.start.y));
        if !d.moved && dx.hypot(dy) >= DRAG_START {
            d.moved = true;
        }
        if d.moved {
            cx.notify();
        }
    }

    /// Let go: a drag snaps to the nearest dock and keeps that place; the click it would make is eaten.
    fn drag_end(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(d) = self.drag.take() else { return };
        self.eaten = d.moved;
        if d.moved {
            let sz = pill_size(self.canvas.read(cx).run_dock().vertical());
            let center = at - d.grab + point(sz.width / 2.0, sz.height / 2.0);
            self.canvas.update(cx, |c, cx| {
                let dock = c.nearest_run_dock(center);
                c.set_run_dock(dock, cx);
            });
        }
        cx.notify();
    }

    /// The chevron's Run menu, or the count's Run Count submenu, beside the widget.
    fn open_menu(&mut self, count_only: bool, window: &mut Window, cx: &mut Context<Self>) {
        if std::mem::take(&mut self.eaten) {
            return;
        }
        let canvas = self.canvas.read(cx);
        let Some((anchor, _)) = canvas.run_widget_rect(canvas.run_dock()) else {
            return;
        };
        let Some(bar) = self.shell.upgrade().map(|s| s.read(cx).menu_bar.clone()) else {
            return;
        };
        // After this click is handled (the menu bar reads the shell to grey its rows).
        window.defer(cx, move |window, cx| {
            bar.update(cx, |bar, cx| {
                if count_only {
                    bar.open_run_count(anchor, window, cx)
                } else {
                    bar.open_run_menu(anchor, window, cx)
                }
            })
        });
    }
}

impl Render for RunWidget {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let canvas = self.canvas.read(cx);
        let dock = canvas.run_dock();
        let Some((rect, vertical)) = canvas.run_widget_rect(dock) else {
            return div().into_any_element();
        };
        let dragging = self.drag.as_ref().filter(|d| d.moved);
        // Offsets from the dock's place (the canvas puts this view there).
        let offset = dragging.map_or(point(Pixels::ZERO, Pixels::ZERO), |d| {
            d.at - d.grab - rect.origin
        });
        let sz = pill_size(vertical);
        let targets: Vec<(bool, Bounds<Pixels>)> = match dragging {
            Some(_) => {
                let near = canvas.nearest_run_dock(
                    rect.origin + offset + point(sz.width / 2.0, sz.height / 2.0),
                );
                RunDock::ALL
                    .into_iter()
                    .filter_map(|d| canvas.run_widget_rect(d).map(|(r, _)| (d == near, r)))
                    .collect()
            }
            None => Vec::new(),
        };
        let Some(shell) = self.shell.upgrade() else {
            return div().into_any_element();
        };
        let state = shell.read(cx).run_state(cx);
        let until_runs = shell.read(cx).until.as_ref().map_or(0, |u| u.runs());
        let engine = self.bridge.read(cx).engine().is_some();
        let count = state.count;
        // While its runs go, the main button is Stop: it cancels the running job, the rest of the batch and
        // Run Until Cancelled (Queue Another Run is in the chevron's menu).
        let running = state.live > 0 || state.until;
        let tip = match (engine, running, state.until) {
            (false, _, _) => "No engine is attached".to_owned(),
            (true, true, true) => {
                format!("Stop (Esc, Ctrl+.): running until cancelled, run {until_runs}")
            }
            (true, true, false) => format!("Stop (Esc, Ctrl+.): {} queued or running", state.live),
            (true, false, _) if count == 1 => "Run (Ctrl+Enter)".to_owned(),
            (true, false, _) => format!("Run ×{count} (Ctrl+Enter)"),
        };
        let (fill, ink, glyph) = match (running, engine) {
            (true, _) => (tk::color(ColorRole::Error), pill::BUTTON_FILL, Icon::Stop),
            (false, true) => (pill::BUTTON_FILL, pill::BUTTON_ICON, Icon::Play),
            (false, false) => (
                pill::BUTTON_FILL.with_alpha(0.4),
                pill::BUTTON_ICON,
                Icon::Play,
            ),
        };
        let thick = px(pill::THICKNESS);
        let run = slot(if running {
            "run-widget-stop"
        } else {
            "run-widget-run"
        })
        .bg(theme::hsla(fill))
        .child(
            icon(glyph, Size::Icon, ColorRole::Canvas)
                .size(px(pill::ICON))
                .text_color(theme::hsla(ink)),
        )
        .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        .on_click(cx.listener(move |this, _, _, cx| {
            if std::mem::take(&mut this.eaten) {
                return;
            }
            this.shell_do(cx, |s, cx| {
                if running {
                    s.cancel_run(cx)
                } else {
                    s.run_graph(cx)
                }
            });
        }));
        let hover =
            |d: Stateful<Div>| d.hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))));
        let count_slot = hover(slot("run-widget-count"))
            .type_role(TypeRole::Value)
            .text_color(theme::color(if count > 1 {
                ColorRole::Foreground
            } else {
                ColorRole::Muted
            }))
            .child(format!("×{count}"))
            .tooltip(|window, cx| {
                Tooltip::new("Run count (click to choose, scroll to change)").build(window, cx)
            })
            .on_click(cx.listener(|this, _, window, cx| this.open_menu(true, window, cx)))
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| {
                let dy = match e.delta {
                    ScrollDelta::Lines(d) => d.y,
                    ScrollDelta::Pixels(d) => f32::from(d.y) / f32::from(window.line_height()),
                };
                if dy.abs() >= 0.5 {
                    this.shell_do(cx, |s, cx| s.step_run_count(dy > 0.0, cx));
                }
            }));
        let menu = hover(slot("run-widget-menu"))
            .child(icon(Icon::CaretDown, Size::Icon, ColorRole::Muted).size(px(pill::ICON)))
            .tooltip(|window, cx| Tooltip::new("Run menu").build(window, cx))
            .on_click(cx.listener(|this, _, window, cx| this.open_menu(false, window, cx)));
        let pill_el = div()
            .id("run-widget")
            .occlude()
            .absolute()
            .left(offset.x)
            .top(offset.y)
            .w(sz.width)
            .h(sz.height)
            .flex()
            .when(vertical, |d| d.flex_col())
            .items_center()
            .p((thick - px(pill::BUTTON)) / 2.0)
            .gap(px(pill::PITCH - pill::BUTTON))
            .rounded(thick / 2.0)
            .bg(theme::hsla(pill::FILL))
            .border_1()
            .border_color(theme::hsla(pill::BORDER))
            .elevation(tk::Elevation::Popup)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    this.eaten = false;
                    this.drag = Some(RunDrag {
                        grab: e.position - rect.origin,
                        start: e.position,
                        at: e.position,
                        moved: false,
                    });
                    cx.notify();
                }),
            )
            .child(run)
            .child(count_slot)
            .child(menu);
        let mut root = div().size_full().relative();
        for (lit, r) in targets {
            let at = r.origin - rect.origin;
            root = root.child(
                div()
                    .absolute()
                    .left(at.x)
                    .top(at.y)
                    .w(r.size.width)
                    .h(r.size.height)
                    .rounded(thick / 2.0)
                    .border_2()
                    .border_color(
                        theme::color(if lit {
                            ColorRole::Accent
                        } else {
                            ColorRole::Border
                        })
                        .opacity(if lit {
                            1.0
                        } else {
                            pill::TARGET_ALPHA * 2.0
                        }),
                    )
                    .bg(theme::color(ColorRole::Accent).opacity(if lit {
                        pill::TARGET_ALPHA
                    } else {
                        0.0
                    })),
            );
        }
        root.child(pill_el)
            .children(self.drag.is_some().then(|| self.tracker(cx)))
            .into_any_element()
    }
}
