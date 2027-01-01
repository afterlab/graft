//! The Run row as it is drawn: Run, minus, the count, plus and the Run menu; the list of counts; and the hints of the
//! buttons without a word, which stand outside the card so that they never cover it.

use gpui_kit::component::input::Input;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{
    self as tk, ColorRole, Radius, Size, Space, TypeRole, canvas::run_pill as pill,
};

use super::state::{Act, Phase};
use super::{Frame, Hint, RunWidget, card, count, glyph};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, scaled};

impl RunWidget {
    fn run_button(&self, vertical: bool, short: bool, cx: &mut Context<Self>) -> Stateful<Div> {
        let on = self.runs_now();
        let word = if self.adds() { "Add" } else { "Run" };
        let (fill, ink) = match on {
            true => (tk::color(ColorRole::Foreground), ColorRole::Canvas),
            false => (tk::color(ColorRole::Field), ColorRole::Muted),
        };
        let towards = tk::color(ColorRole::Canvas);
        let label = match (self.adds(), self.endless, self.state.count) {
            (_, true, _) => "Run until stopped".to_owned(),
            (true, _, n) => format!("Add {n} to the queue"),
            (false, _, 1) => "Run".to_owned(),
            (false, _, n) => format!("Run {n} times"),
        };
        let small = tk::font(TypeRole::UiSmallStrong);
        self.button("run-widget-run", label, &self.row_focus[0])
            .bg(theme::hsla(fill))
            .text_color(theme::color(ink))
            .type_role(TypeRole::Title)
            .map(|d| match vertical {
                true => d
                    .w(scaled(pill::COUNT_STEP))
                    .h(scaled(pill::RUN_TALL))
                    .flex_col()
                    .gap(scaled(pill::RUN_GAP_TALL)),
                false => d
                    .w(scaled(if short { pill::RUN_SHORT } else { pill::RUN }))
                    .h(scaled(pill::RUN_HEIGHT))
                    .gap(scaled(pill::RUN_GAP)),
            })
            .when(on, |d| {
                d.hover(|s| s.bg(theme::hsla(fill.mix(towards, pill::RUN_HOVER))))
                    .active(|s| s.bg(theme::hsla(fill.mix(towards, pill::RUN_PRESSED))))
            })
            .child(glyph(Icon::PlayFilled, pill::GLYPH, theme::color(ink)))
            .when(vertical, |d| {
                d.child(
                    div()
                        .text_size(scaled(small.size))
                        .line_height(scaled(pill::RUN_LINE_TALL))
                        .child(word),
                )
            })
            .when(!vertical && !short, |d| d.child(word))
            .on_click(cx.listener(|this, _, window, cx| {
                if std::mem::take(&mut this.eaten) {
                    return;
                }
                match this.state.phase {
                    Phase::Blocked { .. } => this.act(Act::ShowBlocker, window, cx),
                    Phase::NoEngine { .. } => {}
                    _ => this.press_run(window, cx),
                }
            }))
    }

    /// Minus, plus and the more button.
    pub(super) fn quiet_button(
        &self,
        id: &'static str,
        name: &'static str,
        focus: &FocusHandle,
        hint: Hint,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        self.button(id, name, focus)
            .hover(|s| s.bg(theme::color(ColorRole::Field)))
            .active(|s| s.bg(theme::hsla(tk::menu_highlight(true))))
            .on_hover(cx.listener(move |this, over: &bool, _, cx| this.hover(hint, *over, cx)))
    }

    fn step_button(&self, up: bool, vertical: bool, cx: &mut Context<Self>) -> Stateful<Div> {
        let (id, name, sign, hint, focus) = match up {
            true => (
                "run-widget-plus",
                "Twice as many runs",
                Icon::Plus,
                Hint::Plus,
                2,
            ),
            false => (
                "run-widget-minus",
                "Half as many runs",
                Icon::Minus,
                Hint::Minus,
                1,
            ),
        };
        let limit = if up { graft_graph::MAX_RUN_COUNT } else { 1 };
        let ink = theme::color(ColorRole::Foreground);
        let ink = match self.state.count == limit {
            true => ink.opacity(pill::DISABLED_ALPHA),
            false => ink,
        };
        let (high, size) = match vertical {
            true => (pill::STEP_TALL, pill::ICON_TALL),
            false => (pill::COUNT_STEP, pill::ICON),
        };
        self.quiet_button(id, name, &self.row_focus[focus], hint, cx)
            .w(scaled(pill::COUNT_STEP))
            .h(scaled(high))
            .child(glyph(sign, size, ink))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                    this.eaten = false;
                    window.prevent_default();
                    cx.stop_propagation();
                    this.hush();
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
            // Enter and Space; the mouse stepped when it went down.
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                if matches!(e, ClickEvent::Keyboard(_)) {
                    this.change(if up { count::more } else { count::fewer }, window, cx);
                }
            }))
    }

    fn count_field(
        &self,
        vertical: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let font = tk::font(TypeRole::Value);
        let typing = self.typing(window, cx);
        let digits = if vertical { font.size } else { pill::DIGITS };
        let edge = match (self.too_many, typing) {
            (true, _) => theme::color(ColorRole::Error),
            (false, true) => theme::color(ColorRole::Accent),
            _ => theme::color(ColorRole::Accent).opacity(0.0),
        };
        div()
            .id("run-widget-count")
            .debug_selector(|| "run-widget-count".to_owned())
            .relative()
            .map(|d| match vertical {
                true => d
                    .flex_none()
                    .w(scaled(pill::COUNT_STEP))
                    .h(scaled(pill::FIELD_TALL)),
                false => d.flex_1().min_w_0().h(scaled(pill::FIELD_HEIGHT)),
            })
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(Radius::Small))
            .border_1()
            .border_color(edge)
            .bg(theme::color(ColorRole::Field))
            .when(!typing, |d| {
                d.hover(|s| s.bg(theme::hsla(tk::menu_highlight(false))))
            })
            .on_hover(cx.listener(|this, over: &bool, _, cx| {
                if !this.list {
                    this.hover(Hint::Count, *over, cx)
                }
            }))
            // A press in the field types; it never starts a drag of the widget.
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| {
                let dy = match e.delta {
                    ScrollDelta::Lines(d) => d.y,
                    ScrollDelta::Pixels(d) => f32::from(d.y) / f32::from(window.line_height()),
                };
                if dy.abs() >= 0.5 {
                    let by = if e.modifiers.shift { 10 } else { 1 };
                    let by = if dy > 0.0 { by } else { -by };
                    this.change(|n| count::stepped(n, by), window, cx);
                }
                cx.stop_propagation();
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
                    .font_weight(FontWeight(f32::from(font.weight)))
                    .text_size(scaled(digits))
                    .line_height(scaled(font.line_height)),
            )
            // The first click selects the whole number, so typing replaces it.
            .when(!typing, |d| {
                d.child(
                    div()
                        .id("run-widget-count-cover")
                        .absolute()
                        .inset_0()
                        .cursor_text()
                        .when(self.endless, |d| {
                            d.rounded(theme::px_radius(Radius::Small))
                                .bg(theme::color(ColorRole::Field))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(glyph(
                                    Icon::Repeat,
                                    pill::ICON,
                                    theme::color(ColorRole::Foreground),
                                ))
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                window.prevent_default();
                                cx.stop_propagation();
                                this.focus_count(window, cx);
                            }),
                        ),
                )
            })
    }

    pub(super) fn row(
        &self,
        vertical: bool,
        short: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let more = self
            .quiet_button(
                "run-widget-menu",
                "Run menu",
                &self.row_focus[3],
                Hint::Menu,
                cx,
            )
            .child(glyph(
                Icon::MoreVertical,
                pill::ICON,
                theme::color(ColorRole::Foreground),
            ))
            .on_click(cx.listener(|this, _, window, cx| {
                if !std::mem::take(&mut this.eaten) {
                    this.open_menu(window, cx)
                }
            }));
        let run = self.run_button(vertical, short, cx);
        let (minus, plus) = (
            self.step_button(false, vertical, cx),
            self.step_button(true, vertical, cx),
        );
        let field = self.count_field(vertical, window, cx);
        let row = div().flex().items_center().gap(scaled(pill::GAP));
        if vertical {
            return row
                .size_full()
                .flex_col()
                .p(scaled(pill::PAD))
                .child(run)
                .child(div().flex_none().h(scaled(pill::APART_TALL)))
                .child(plus)
                .child(field)
                .child(minus)
                .child(more.w(scaled(pill::COUNT_STEP)).h(scaled(pill::STEP_TALL)));
        }
        let divider = div()
            .flex_none()
            .w(scaled(pill::HAIRLINE))
            .h(scaled(pill::DIVIDER))
            .mx(scaled(pill::DIVIDER_MARGIN))
            .bg(theme::color(ColorRole::Divider));
        row.w_full()
            .h(scaled(pill::ROW))
            .flex_none()
            .px(scaled(pill::PAD))
            .child(run)
            .child(div().flex_none().w(scaled(pill::APART)))
            .child(minus)
            .child(field)
            .child(plus)
            .child(divider)
            .child(more.w(scaled(pill::MORE)).h(scaled(pill::RUN_HEIGHT)))
    }

    /// The list of counts, or what is wrong with the typed one.
    pub(super) fn count_list(&self, cx: &mut Context<Self>) -> AnyElement {
        let note = |text: SharedString, role: ColorRole| {
            div()
                .px(theme::px_space(Space::Xs))
                .type_role(TypeRole::UiSmall)
                .text_color(theme::color(role))
                .child(text)
        };
        let head = match self.too_many {
            true => note(
                format!("At most {}", graft_graph::MAX_RUN_COUNT).into(),
                ColorRole::Error,
            ),
            false => note("Number of runs".into(), ColorRole::Muted),
        };
        let card = card()
            .id("run-widget-list")
            .debug_selector(|| "run-widget-list".to_owned())
            .occlude()
            .w_full()
            .flex()
            .flex_col()
            .p(theme::px_space(Space::S))
            .gap(theme::px_space(Space::Gutter))
            .child(crate::tip::popover("run-widget-list-mark"))
            .child(head);
        if !self.list {
            return card.into_any_element();
        }
        let cell = |id: ElementId| {
            div()
                .id(id)
                .h(scaled(pill::LIST_CELL))
                .flex()
                .items_center()
                .rounded(theme::px_radius(Radius::Small))
                .cursor_pointer()
                // The field keeps the keyboard until the click is done.
                .on_mouse_down(MouseButton::Left, |_, window, cx| {
                    window.prevent_default();
                    cx.stop_propagation();
                })
        };
        let places = count::places(self.state.last);
        let cells = places.into_iter().enumerate().map(|(i, n)| {
            let now = n == self.state.count && !self.endless;
            let fill = match now {
                true => theme::hsla(tk::selection_wash()),
                false => theme::color(ColorRole::Field),
            };
            cell(ElementId::NamedInteger("run-widget-place".into(), i as u64))
                .debug_selector(move || format!("run-widget-place-{i}"))
                .flex_1()
                .justify_center()
                .bg(fill)
                .when(!now, |d| {
                    d.hover(|s| s.bg(theme::hsla(tk::menu_highlight(true))))
                })
                .type_role(TypeRole::Value)
                .child(n.to_string())
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.too_many = false;
                    this.set_count(n, cx);
                    this.show(n, window, cx);
                    this.commit(true, window, cx);
                }))
        });
        let endless = cell("run-widget-endless".into())
            .debug_selector(|| "run-widget-endless".to_owned())
            .w_full()
            .px(theme::px_space(Space::Xs))
            .gap(theme::px_space(Space::S))
            .when(self.endless, |d| d.bg(theme::hsla(tk::selection_wash())))
            .hover(|s| s.bg(theme::color(ColorRole::Field)))
            .child(icon(Icon::Repeat, Size::IconSmall, ColorRole::Foreground))
            .child("Until stopped")
            .on_click(cx.listener(|this, _, window, cx| {
                this.show(this.state.count, window, cx);
                this.commit(true, window, cx);
                this.endless = true;
                cx.notify();
            }));
        card.child(div().flex().gap(theme::px_space(Space::Xs)).children(cells))
            .child(endless)
            .into_any_element()
    }

    pub(super) fn hint_element(&self, hint: Hint, frame: &Frame) -> AnyElement {
        let label = card()
            .rounded(theme::px_radius(Radius::Small))
            .px(theme::px_space(Space::S))
            .py(theme::px_space(Space::Xxs))
            .type_role(TypeRole::UiSmall)
            .map(|d| match hint {
                Hint::Line => d
                    .debug_selector(|| "run-widget-whole".to_owned())
                    .max_w(if frame.vertical {
                        frame.deck_length
                    } else {
                        frame.size.width
                    })
                    .child(
                        self.deck
                            .as_ref()
                            .map(|d| d.plain_line())
                            .unwrap_or_default(),
                    ),
                _ => d.whitespace_nowrap().child(hint.text()),
            });
        let (strip, gap) = (scaled(pill::HINT_STRIP), scaled(pill::HINT_GAP));
        let along = self.middle_of(hint, frame);
        let base = div().absolute().flex();
        let deck = self.extent.deck.get();
        if frame.vertical && !matches!(hint, Hint::Deck(..) | Hint::Line) {
            let high = scaled(pill::STEP_TALL);
            let beyond = frame.size.width + gap;
            return base
                .top(along - high / 2.0)
                .h(high)
                .items_center()
                .map(|d| {
                    if frame.rightwards {
                        d.left(beyond)
                    } else {
                        d.right(beyond)
                    }
                })
                .child(label)
                .into_any_element();
        }
        // Over the button's middle; the ones at the end of the card end with it, so that no hint leaves the canvas.
        let ends = matches!(hint, Hint::Menu | Hint::Deck(..) | Hint::Line);
        if frame.vertical {
            let below = deck + scaled(2.0 * pill::HAIRLINE) + gap;
            // The deck's end away from the column, or its end at the column.
            let end = match frame.rightwards {
                true => -(scaled(pill::BESIDE) + frame.deck_length),
                false => frame.size.width + scaled(pill::BESIDE),
            };
            return base.top(below).right(end).child(label).into_any_element();
        }
        let beyond = frame.size.height + deck + gap;
        base.map(|d| match ends {
            true => d.right(Pixels::ZERO),
            false => d.w(strip).justify_center().left(along - strip / 2.0),
        })
        .map(|d| match frame.up {
            true => d.bottom(beyond),
            false => d.top(beyond),
        })
        .child(label)
        .into_any_element()
    }

    /// Where a button's middle is: along the row or the column, or along the deck.
    pub(super) fn middle_of(&self, hint: Hint, frame: &Frame) -> Pixels {
        let line = pill::HAIRLINE;
        let start = line + pill::PAD;
        if frame.vertical {
            let plus = start + pill::RUN_TALL + pill::APART_TALL + 2.0 * pill::GAP;
            let field = plus + pill::STEP_TALL + pill::GAP;
            let minus = field + pill::FIELD_TALL + pill::GAP;
            let menu = minus + pill::STEP_TALL + pill::GAP;
            return scaled(match hint {
                Hint::Plus => plus + pill::STEP_TALL / 2.0,
                Hint::Count => field + pill::FIELD_TALL / 2.0,
                Hint::Minus => minus + pill::STEP_TALL / 2.0,
                _ => menu + pill::STEP_TALL / 2.0,
            });
        }
        let run = if frame.short {
            pill::RUN_SHORT
        } else {
            pill::RUN
        };
        let minus = start + run + pill::APART + 2.0 * pill::GAP;
        let menu = start + pill::MORE;
        let divider = pill::HAIRLINE + 2.0 * pill::DIVIDER_MARGIN;
        let plus = menu + 2.0 * pill::GAP + divider + pill::COUNT_STEP;
        let field = (minus + pill::COUNT_STEP + pill::GAP, plus + pill::GAP);
        match hint {
            Hint::Minus => scaled(minus + pill::COUNT_STEP / 2.0),
            Hint::Plus => frame.size.width - scaled(plus - pill::COUNT_STEP / 2.0),
            Hint::Menu => frame.size.width - scaled(menu - pill::MORE / 2.0),
            _ => (scaled(field.0) + frame.size.width - scaled(field.1)) / 2.0,
        }
    }
}
