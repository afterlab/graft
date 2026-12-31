//! The floating Run widget: a card inside the canvas with the node cards' radius and a drop shadow. Left to right
//! (top to bottom on the left and right edges): Run (Stop, red, while its runs go), a divider, minus, the Run count
//! as a number field (type any number; Enter applies, Up and Down and the wheel step it), plus and the more button
//! (three vertical dots) that opens the Run menu. The canvas places it in one of eight places (`canvas::run_dock`);
//! dragging it shows the places it may take (not the minimap group's) and it snaps to the nearest on release.

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{
    self as tk, ColorRole, Elevation, Radius, Size, TypeRole, canvas::run_pill as pill,
};
use std::time::Duration;

use crate::bridge::EngineBridge;
use crate::canvas::run_dock::pill_size;
use crate::canvas::widgets::{Press, tracker};
use crate::canvas::{CanvasView, RunDock};
use crate::icons::{Icon, icon};
use crate::shell::Shell;
use crate::theme::{self, StyledExt, scaled};

/// What a typed Run count means: a whole number, held to 1 and the most the queue takes; none for anything else.
pub(crate) fn parse_count(text: &str) -> Option<u32> {
    let digits = text.trim();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // More digits than the limit has are past it.
    let n = digits.parse::<u64>().unwrap_or(u64::MAX);
    Some(n.clamp(1, u64::from(graft_graph::MAX_RUN_COUNT)) as u32)
}

/// `by` steps up (or down) from `count`, held to 1 and the limit.
pub(crate) fn stepped(count: u32, by: i64) -> u32 {
    (i64::from(count) + by).clamp(1, i64::from(graft_graph::MAX_RUN_COUNT)) as u32
}

/// How long minus or plus is held before it repeats, and the time between repeats.
const HOLD_DELAY: Duration = Duration::from_millis(400);
const HOLD_REPEAT: Duration = Duration::from_millis(70);

pub struct RunWidget {
    shell: WeakEntity<Shell>,
    canvas: Entity<CanvasView>,
    bridge: Entity<EngineBridge>,
    /// The count field.
    input: Entity<InputState>,
    drag: Option<Press>,
    /// The drag that just ended ate the click its release would make.
    eaten: bool,
    /// The press that goes on brought the keyboard to the count: its release selects the number.
    entering: bool,
    /// Something was typed that is not applied yet: a panel that takes the keyboard draws the window before the field
    /// hears that it lost it.
    typed: bool,
    /// Counts the presses of minus and plus; a held press repeats until the count moves on.
    hold: u64,
    _watch: Vec<Subscription>,
}

fn slot(id: &'static str) -> Stateful<Div> {
    let side = scaled(pill::STEP);
    div()
        .id(id)
        .size(side)
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(Radius::Small))
        .cursor_pointer()
}

impl RunWidget {
    pub fn new(
        shell: &Entity<Shell>,
        canvas: Entity<CanvasView>,
        bridge: Entity<EngineBridge>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let input = cx.new(|cx| InputState::new(window, cx));
        let me = cx.weak_entity();
        // Enter and leaving the field apply what was typed.
        let on_input = window.subscribe(&input, cx, move |_, e: &InputEvent, window, cx| {
            let keep = match e {
                InputEvent::PressEnter { .. } => Some(true),
                InputEvent::Blur => Some(false),
                InputEvent::Change => {
                    me.update(cx, |this, cx| this.typed = this.typing(window, cx))
                        .ok();
                    None
                }
                _ => None,
            };
            if let Some(refocus) = keep {
                me.update(cx, |this, cx| this.commit(refocus, window, cx))
                    .ok();
            }
        });
        // Before the field's own keys and the app's shortcuts: Up and Down step, Escape drops what was typed, and
        // Run (Ctrl+Enter) must find the typed count kept.
        let me = cx.weak_entity();
        let keys = cx.intercept_keystrokes(move |e, window, cx| {
            let handled = me
                .update(cx, |this, cx| {
                    this.key(e.keystroke.key.as_str(), e.keystroke.modifiers, window, cx)
                })
                .unwrap_or(false);
            if handled {
                cx.stop_propagation();
            }
        });
        // The Run state follows the jobs (bridge) and Run Until Cancelled and the count (shell).
        let watch = vec![
            cx.observe(shell, |_, _, cx| cx.notify()),
            cx.observe(&bridge, |_, _, cx| cx.notify()),
            on_input,
            keys,
        ];
        Self {
            shell: shell.downgrade(),
            canvas,
            bridge,
            input,
            drag: None,
            eaten: false,
            entering: false,
            typed: false,
            hold: 0,
            _watch: watch,
        }
    }

    fn shell_do(&self, cx: &mut Context<Self>, f: impl FnOnce(&mut Shell, &mut Context<Shell>)) {
        if let Some(shell) = self.shell.upgrade() {
            shell.update(cx, f);
        }
    }

    fn count(&self, cx: &App) -> u32 {
        self.shell.upgrade().map_or(1, |s| s.read(cx).run_count(cx))
    }

    fn typing(&self, window: &Window, cx: &App) -> bool {
        self.input.read(cx).focus_handle(cx).is_focused(window)
    }

    /// Run > Run Count…: the keyboard goes to the field with its number selected.
    pub fn focus_count(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        crate::numeric::focus_all(&self.input, window, cx);
    }

    fn show(&self, count: u32, window: &mut Window, cx: &mut Context<Self>) {
        self.input
            .update(cx, |s, cx| s.set_value(count.to_string(), window, cx));
    }

    /// Applies what is typed (an unreadable text goes back to the count), and gives the keyboard back to the canvas
    /// when asked to.
    fn commit(&mut self, refocus: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.typed = false;
        let typed = self.input.read(cx).value();
        let was = self.count(cx);
        let now = parse_count(&typed).unwrap_or(was);
        if now != was {
            self.shell_do(cx, |s, cx| s.set_run_count(now, cx));
        }
        if typed.as_ref() != now.to_string() {
            self.show(now, window, cx);
        }
        if refocus {
            let focus = self.canvas.read(cx).focus_handle(cx);
            window.focus(&focus, cx);
        }
        cx.notify();
    }

    /// `by` steps from the typed number (or the count); the field shows the result.
    fn bump(&mut self, by: i64, window: &mut Window, cx: &mut Context<Self>) {
        let from = parse_count(&self.input.read(cx).value())
            .filter(|_| self.typing(window, cx))
            .unwrap_or_else(|| self.count(cx));
        let to = stepped(from, by);
        if to != self.count(cx) {
            self.shell_do(cx, |s, cx| s.set_run_count(to, cx));
        }
        self.show(to, window, cx);
        if self.typing(window, cx) {
            crate::numeric::focus_all(&self.input, window, cx);
        }
        cx.notify();
    }

    /// The field's keys, while it has the keyboard; true when handled here.
    fn key(
        &mut self,
        key: &str,
        m: Modifiers,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.typing(window, cx) {
            return false;
        }
        if m.control || m.platform {
            // A shortcut of the app (Run, Save, Undo...): it finds the typed count kept. The field's own editing
            // keys stay the field's.
            if ![
                "a",
                "c",
                "v",
                "x",
                "y",
                "z",
                "left",
                "right",
                "up",
                "down",
                "home",
                "end",
                "backspace",
                "delete",
            ]
            .contains(&key)
            {
                self.commit(false, window, cx);
            }
            return false;
        }
        let by = if m.shift { 10 } else { 1 };
        match key {
            "up" if !m.alt => self.bump(by, window, cx),
            "down" if !m.alt => self.bump(-by, window, cx),
            "escape" => {
                let n = self.count(cx);
                self.show(n, window, cx);
                let focus = self.canvas.read(cx).focus_handle(cx);
                window.focus(&focus, cx);
            }
            _ => return false,
        }
        true
    }

    /// A press of minus or plus: one step now, and more while it is held.
    fn press_step(&mut self, up: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.bump(if up { 1 } else { -1 }, window, cx);
        self.hold += 1;
        let token = self.hold;
        cx.spawn_in(window, async move |this, cx| {
            cx.background_executor().timer(HOLD_DELAY).await;
            loop {
                let again = this
                    .update_in(cx, |this, window, cx| {
                        let go = this.hold == token;
                        if go {
                            this.bump(if up { 1 } else { -1 }, window, cx);
                        }
                        go
                    })
                    .unwrap_or(false);
                if !again {
                    break;
                }
                cx.background_executor().timer(HOLD_REPEAT).await;
            }
        })
        .detach();
    }

    fn release_step(&mut self) {
        self.hold += 1;
    }

    fn drag_move(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        if self.drag.as_mut().is_some_and(|d| d.follow(at)) {
            cx.notify();
        }
    }

    /// Let go: a drag snaps to the nearest place it may take and keeps it; the click it would make is eaten.
    fn drag_end(&mut self, _at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(d) = self.drag.take() else { return };
        self.eaten = d.moved;
        if d.moved {
            let sz = pill_size(self.canvas.read(cx).run_dock().vertical());
            let center = d.center(sz);
            self.canvas.update(cx, |c, cx| {
                let dock = c.nearest_run_dock(center);
                c.set_run_dock(dock, cx);
            });
        }
        cx.notify();
    }

    /// The more button's Run menu, beside the widget.
    fn open_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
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
            bar.update(cx, |bar, cx| bar.open_run_menu(anchor, window, cx))
        });
    }
}

impl Render for RunWidget {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let canvas = self.canvas.read(cx);
        let dock = canvas.run_dock();
        let Some((rect, vertical)) = canvas.run_widget_rect(dock) else {
            return div().into_any_element();
        };
        let dragging = self.drag.filter(|d| d.moved);
        // Offsets from the dock's place (the canvas puts this view there).
        let offset = dragging.map_or(point(Pixels::ZERO, Pixels::ZERO), |d| {
            d.at - d.grab - rect.origin
        });
        let sz = pill_size(vertical);
        let targets: Vec<(bool, Bounds<Pixels>)> = match dragging {
            Some(d) => {
                let near = canvas.nearest_run_dock(d.center(sz));
                RunDock::ALL
                    .into_iter()
                    .filter(|p| canvas.run_dock_offered(*p))
                    .filter_map(|p| canvas.run_widget_rect(p).map(|(r, _)| (p == near, r)))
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
        // The field shows the count unless somebody is typing in it.
        if !self.typing(window, cx) {
            if self.typed {
                cx.defer_in(window, |this, window, cx| this.commit(false, window, cx));
            } else if self.input.read(cx).value().as_ref() != count.to_string() {
                self.show(count, window, cx);
            }
        }
        // While its runs go, the main button is Stop: it cancels the running job, the rest of the batch and
        // Run Until Cancelled (Queue Another Run is in the more menu).
        let running = state.live > 0 || state.until;
        let tip = match (engine, running, state.until) {
            (false, _, _) => "No engine is attached".to_owned(),
            (true, true, true) => {
                format!("Stop (Ctrl+.): running until cancelled, run {until_runs}")
            }
            (true, true, false) => format!("Stop all (Ctrl+.): {} queued or running", state.all),
            (true, false, _) if count == 1 => "Run (Ctrl+Enter)".to_owned(),
            (true, false, _) => format!("Run ×{count} (Ctrl+Enter)"),
        };
        let (fill, glyph) = match (running, engine) {
            (true, _) => (theme::color(ColorRole::Error), Icon::Stop),
            (false, true) => (theme::color(ColorRole::Foreground), Icon::Play),
            (false, false) => (
                theme::color(ColorRole::Foreground).opacity(pill::DISABLED_ALPHA),
                Icon::Play,
            ),
        };
        let button = scaled(pill::BUTTON);
        let run = slot(if running {
            "run-widget-stop"
        } else {
            "run-widget-run"
        })
        .size(button)
        .rounded(theme::px_radius(Radius::Small))
        .bg(fill)
        .child(
            icon(glyph, Size::Icon, ColorRole::Canvas)
                .size(scaled(pill::ICON))
                .text_color(theme::color(ColorRole::Canvas)),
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
        let ink = theme::color(ColorRole::Foreground);
        let step_button =
            |id: &'static str, glyph: Icon, up: bool, tip: &'static str, cx: &mut Context<Self>| {
                let dim = !up && count <= 1;
                hover(slot(id))
                    .child(
                        icon(glyph, Size::Icon, ColorRole::Foreground)
                            .size(scaled(pill::ICON))
                            .text_color(if dim {
                                ink.opacity(pill::DISABLED_ALPHA)
                            } else {
                                ink
                            }),
                    )
                    .tooltip(move |window, cx| Tooltip::new(tip).build(window, cx))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                            this.eaten = false;
                            cx.stop_propagation();
                            this.press_step(up, window, cx);
                        }),
                    )
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _: &MouseUpEvent, _, _| this.release_step()),
                    )
                    .on_mouse_up_out(
                        MouseButton::Left,
                        cx.listener(|this, _: &MouseUpEvent, _, _| this.release_step()),
                    )
            };
        let minus = step_button(
            "run-widget-minus",
            Icon::Minus,
            false,
            "One fewer run (hold to repeat)",
            cx,
        );
        let plus = step_button(
            "run-widget-plus",
            Icon::Plus,
            true,
            "One more run (hold to repeat)",
            cx,
        );
        let more = hover(slot("run-widget-menu"))
            .child(
                icon(Icon::MoreVertical, Size::Icon, ColorRole::Foreground)
                    .size(scaled(pill::ICON))
                    .text_color(ink),
            )
            .tooltip(|window, cx| Tooltip::new("Run menu").build(window, cx))
            .on_click(cx.listener(|this, _, window, cx| this.open_menu(window, cx)));
        let font = tk::font(TypeRole::Value);
        let field = div()
            .id("run-widget-count")
            .flex_none()
            .when(vertical, |d| d.w(button).h(scaled(pill::FIELD_TALL)))
            .when(!vertical, |d| {
                d.w(scaled(pill::FIELD)).h(scaled(pill::STEP))
            })
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(Radius::Small))
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .tooltip(|window, cx| {
                Tooltip::new(format!(
                    "Run count, 1 to {} (type, scroll or use the arrow keys)",
                    graft_graph::MAX_RUN_COUNT
                ))
                .build(window, cx)
            })
            .debug_selector(|| "run-count".into())
            // The first press selects the number, so typing replaces it; a press in a field that has the keyboard
            // places the cursor.
            .capture_any_mouse_down(cx.listener(|this, e: &MouseDownEvent, window, cx| {
                this.entering = e.button == MouseButton::Left && !this.typing(window, cx);
            }))
            .capture_any_mouse_up(cx.listener(|this, _: &MouseUpEvent, window, cx| {
                if std::mem::take(&mut this.entering) {
                    // After the field has had the release too.
                    cx.defer_in(window, |this, window, cx| this.focus_count(window, cx));
                }
            }))
            // It never starts a drag of the widget.
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| {
                let dy = match e.delta {
                    ScrollDelta::Lines(d) => d.y,
                    ScrollDelta::Pixels(d) => f32::from(d.y) / f32::from(window.line_height()),
                };
                if dy.abs() >= 0.5 {
                    this.bump(if dy > 0.0 { 1 } else { -1 }, window, cx);
                }
            }))
            .child(
                Input::new(&self.input)
                    .appearance(false)
                    .aria_label("Run count")
                    .h_full()
                    .px(Pixels::ZERO)
                    .py(Pixels::ZERO)
                    .text_align(TextAlign::Center)
                    .font_family(font.family)
                    .text_size(scaled(font.size))
                    .line_height(scaled(font.line_height)),
            );
        let divider = div()
            .flex_none()
            .bg(theme::color(ColorRole::Divider))
            .when(vertical, |d| {
                d.w(scaled(pill::ICON))
                    .h(scaled(pill::DIVIDER))
                    .my(scaled(pill::SEPARATION - pill::GAP))
            })
            .when(!vertical, |d| {
                d.h(scaled(pill::ICON))
                    .w(scaled(pill::DIVIDER))
                    .mx(scaled(pill::SEPARATION - pill::GAP))
            });
        let origin = rect.origin;
        let card = div()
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
            .p(scaled(pill::PAD))
            .gap(scaled(pill::GAP))
            .rounded(theme::px_radius(Radius::Medium))
            .bg(theme::color(ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(ColorRole::Border))
            .elevation(Elevation::Popup)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    this.eaten = false;
                    this.drag = Some(Press::new(e.position, origin));
                    cx.notify();
                }),
            )
            .child(run)
            .child(divider)
            .child(minus)
            .child(field)
            .child(plus)
            .child(more);
        let mut root = div().size_full().relative();
        for (lit, r) in targets {
            let at = r.origin - rect.origin;
            let accent = theme::color(ColorRole::Accent);
            root = root.child(
                div()
                    .absolute()
                    .left(at.x)
                    .top(at.y)
                    .w(r.size.width)
                    .h(r.size.height)
                    .rounded(theme::px_radius(Radius::Medium))
                    .border_2()
                    .border_color(if lit {
                        accent
                    } else {
                        theme::color(ColorRole::Border).opacity(pill::TARGET_ALPHA * 2.0)
                    })
                    .bg(accent.opacity(if lit { pill::TARGET_ALPHA } else { 0.0 })),
            );
        }
        root.child(card)
            .children(
                self.drag
                    .is_some()
                    .then(|| tracker(cx.weak_entity(), RunWidget::drag_move, RunWidget::drag_end)),
            )
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::{TypeRole, parse_count, pill, stepped, tk};

    #[test]
    fn a_typed_count_is_a_whole_number_held_to_the_limit() {
        let max = graft_graph::MAX_RUN_COUNT;
        assert_eq!(parse_count("7"), Some(7));
        assert_eq!(parse_count(" 250 "), Some(250));
        assert_eq!(parse_count("0"), Some(1));
        assert_eq!(parse_count("007"), Some(7));
        assert_eq!(parse_count(&max.to_string()), Some(max));
        assert_eq!(parse_count(&(max + 1).to_string()), Some(max));
        assert_eq!(parse_count("99999999999999999999999"), Some(max));
        for bad in ["", "  ", "abc", "1.5", "-3", "4x", "٣"] {
            assert_eq!(parse_count(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn minus_and_plus_stay_inside_one_and_the_limit() {
        let max = graft_graph::MAX_RUN_COUNT;
        assert_eq!((stepped(1, -1), stepped(2, -1), stepped(1, 1)), (1, 1, 2));
        assert_eq!(
            (
                stepped(max, 1),
                stepped(max - 1, 1),
                stepped(5, 10),
                stepped(5, -10)
            ),
            (max, max, 15, 1)
        );
    }

    #[test]
    fn the_widget_does_not_change_width_with_the_count() {
        // The field has one fixed length for 1 to 9999.
        assert!(pill::MAX_DIGITS as u32 >= graft_graph::MAX_RUN_COUNT.to_string().len() as u32);
        let digits =
            pill::MAX_DIGITS as f32 * tk::canvas::MONO_ADVANCE * tk::font(TypeRole::Value).size;
        assert!(
            digits < pill::FIELD_TALL.max(pill::BUTTON),
            "four digits fit the field"
        );
    }
}
