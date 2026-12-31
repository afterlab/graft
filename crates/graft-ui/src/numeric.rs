//! Numbers typed where a slider shows them. The quiet text beside a slider (or in a row of a repeat-rows input,
//! or the compare view's opacity) turns into a [`NumberEdit`] while somebody types: what is typed stays a draft until
//! Enter or until the field is left, and Escape drops it. The value is kept as typed, between a slider's steps too;
//! only the limits hold it.

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use std::cell::Cell;
use std::rc::Rc;

use crate::theme::{self, StyledExt, rem_size, rem_space};

/// The most decimals a resting number shows; its field shows all of them.
const SHOWN_DECIMALS: usize = 4;
/// The step Shift+Up and Shift+Down take, in steps.
const BIG_STEP: f64 = 10.0;

/// The number a text stands for: a point or a comma as the decimal sign, both minus signs, no words.
pub(crate) fn parse(text: &str) -> Option<f64> {
    let t = text.trim().replace(',', ".").replace('\u{2212}', "-");
    let plain = t
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'));
    t.parse::<f64>().ok().filter(|v| plain && v.is_finite())
}

/// The whole number a text stands for ("7" and "7.0", not "7.5").
pub(crate) fn parse_whole(text: &str) -> Option<i64> {
    let t = text.trim().replace('\u{2212}', "-");
    let whole = |v: f64| (v.fract() == 0.0 && v.abs() < 9.0e15).then_some(v as i64);
    t.parse().ok().or_else(|| parse(&t).and_then(whole))
}

/// The decimals a step needs (0.05 and 0.25 → two, 1 → none).
pub(crate) fn decimals(step: f64) -> usize {
    if !step.is_finite() || step <= 0.0 {
        return SHOWN_DECIMALS;
    }
    let whole = |d: &usize| {
        let scaled = step * 10f64.powi(*d as i32);
        scaled >= 1.0 - 1e-9 && (scaled - scaled.round()).abs() < 1e-6 * scaled
    };
    (0..SHOWN_DECIMALS).find(whole).unwrap_or(SHOWN_DECIMALS)
}

/// Whether a printed number is the value (but for the noise of adding steps up).
fn says(text: &str, v: f64, step: f64) -> bool {
    text.parse::<f64>()
        .is_ok_and(|s| (s - v).abs() <= step.abs() * 1e-6)
}

/// Print a number with as many decimals as its step needs.
pub(crate) fn fixed(v: f64, step: f64) -> String {
    format!("{v:.0$}", decimals(step))
}

/// A number at rest: the decimals of its step, and more (up to four) where they would hide some of it.
pub(crate) fn shown(v: f64, step: f64) -> String {
    let least = decimals(step);
    let print = |d: usize| format!("{v:.d$}");
    (least..SHOWN_DECIMALS)
        .map(print)
        .find(|t| says(t, v, step))
        .unwrap_or_else(|| print(SHOWN_DECIMALS.max(least)))
}

/// A number as its field shows it: the decimals of its step, or every digit when that would hide some, because
/// typing starts from what the field shows.
pub(crate) fn exact(v: f64, step: f64) -> String {
    let text = fixed(v, step);
    if says(&text, v, step) {
        text
    } else {
        v.to_string()
    }
}

/// `v` plus `by` without the noise of binary fractions (0.537 + 0.01 is 0.547).
pub(crate) fn add(v: f64, by: f64) -> f64 {
    let places = |v: f64| format!("{v}").split_once('.').map_or(0, |(_, d)| d.len());
    let scale = 10f64.powi(places(v).max(places(by)).min(12) as i32);
    let sum = v + by;
    let clean = (sum * scale).round() / scale;
    if clean.is_finite() { clean } else { sum }
}

/// `v` on the nearest step, printed decimals only (7 steps of 0.05 are 0.35).
pub(crate) fn snap(v: f64, step: f64) -> f64 {
    if step.is_nan() || step <= 0.0 {
        return v;
    }
    let on = (v / step).round() * step;
    let clean = fixed(on, step).parse().unwrap_or(on);
    if (clean - on).abs() <= step * 1e-6 {
        clean
    } else {
        on
    }
}

/// What a number may be, and how far an arrow key takes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Range {
    /// The hard limits (infinite where there is none).
    pub min: f64,
    pub max: f64,
    pub step: f64,
}

impl Range {
    pub fn hold(&self, v: f64) -> f64 {
        v.max(self.min).min(self.max)
    }

    /// The limit `v` is past.
    fn past(&self, v: f64) -> Option<SharedString> {
        match () {
            _ if v < self.min => Some(format!("Minimum {}", shown(self.min, self.step)).into()),
            _ if v > self.max => Some(format!("Maximum {}", shown(self.max, self.step)).into()),
            _ => None,
        }
    }

    /// "0 to 1", for a tooltip.
    pub fn words(&self) -> Option<String> {
        let n = |v: f64| v.to_string();
        // A whole number as large as an input can hold is no limit anybody set.
        let set = |v: f64| v.abs() < crate::canvas::model::SEED_MAX as f64;
        match (set(self.min), set(self.max)) {
            (true, true) => Some(format!("{} to {}", n(self.min), n(self.max))),
            (true, false) => Some(format!("{} or more", n(self.min))),
            (false, true) => Some(format!("{} or less", n(self.max))),
            (false, false) => None,
        }
    }
}

/// What the person at a number field asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Ask {
    /// Enter, or a shortcut of the app.
    Keep,
    /// Escape.
    Drop,
    /// Another control or Tab has the keyboard now: what was typed is kept.
    Leave,
    /// The arrow keys: so many steps.
    Step(f64),
}

/// What a field holds when it closes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Typed {
    /// Nobody typed: nothing is written.
    Untouched,
    Number(f64),
    /// Past a limit: the limit, and the limit in words.
    Held(f64, SharedString),
    Unreadable(SharedString),
}

pub(crate) type Asked = Rc<dyn Fn(Ask, &mut Window, &mut App)>;

/// A number being typed.
pub(crate) struct NumberEdit {
    input: Entity<InputState>,
    range: Range,
    start: f64,
    align: TextAlign,
    edited: Rc<Cell<bool>>,
    asked: Asked,
    _events: Subscription,
    _keys: Subscription,
}

/// Keys that work inside a field together with Ctrl (or Cmd).
const FIELD_KEYS: &[&str] = &[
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
];

impl NumberEdit {
    /// Opens the field over `value` with the whole text selected.
    pub fn open(
        value: f64,
        range: Range,
        align: TextAlign,
        asked: Asked,
        window: &mut Window,
        cx: &mut App,
    ) -> Self {
        let text = exact(value, range.step);
        let input = cx.new(|cx| InputState::new(window, cx).default_value(text));
        let edited = Rc::new(Cell::new(false));
        let typed = edited.clone();
        let events = window.subscribe(&input, cx, move |_, e: &InputEvent, window, _| {
            if matches!(e, InputEvent::Change) {
                typed.set(true);
                window.refresh();
            }
        });
        // Before the field's own keys and the app's shortcuts: Run, Save or Undo must find the typed value kept.
        let (field, on) = (input.downgrade(), asked.clone());
        let keys = cx.intercept_keystrokes(move |e, window, cx| {
            let Some(field) = field.upgrade() else { return };
            if !field.read(cx).focus_handle(cx).is_focused(window) {
                return;
            }
            let (key, m) = (e.keystroke.key.as_str(), e.keystroke.modifiers);
            if m.control || m.platform {
                if !FIELD_KEYS.contains(&key) {
                    on(Ask::Keep, window, cx);
                }
                return;
            }
            let by = if m.shift { BIG_STEP } else { 1.0 };
            let ask = match key {
                "enter" => Ask::Keep,
                "escape" => Ask::Drop,
                "up" if !m.alt => Ask::Step(by),
                "down" if !m.alt => Ask::Step(-by),
                _ => return,
            };
            on(ask, window, cx);
            cx.stop_propagation();
        });
        focus_all(&input, window, cx);
        Self {
            input,
            range,
            start: value,
            align,
            edited,
            asked,
            _events: events,
            _keys: keys,
        }
    }

    /// The keyboard is still in the field; its owner closes it (`Ask::Leave`) once it is not. Another window in
    /// front does not count: a number may be copied from there.
    pub fn has_focus(&self, window: &Window, cx: &App) -> bool {
        self.input.read(cx).focus_handle(cx).is_focused(window)
    }

    /// The number the text stands for now, if it is one, held in its limits.
    pub fn draft(&self, cx: &App) -> Option<f64> {
        parse(&self.input.read(cx).value()).map(|v| self.range.hold(v))
    }

    pub fn typed(&self, cx: &App) -> Typed {
        if !self.edited.get() {
            return Typed::Untouched;
        }
        let text = self.input.read(cx).value();
        match parse(&text) {
            None if text.trim().is_empty() => Typed::Untouched,
            None => Typed::Unreadable(text),
            Some(v) => match self.range.past(v) {
                Some(limit) => Typed::Held(self.range.hold(v), limit),
                None => Typed::Number(v),
            },
        }
    }

    /// `n` steps up (or down) from what the field holds, as typed text.
    pub fn step(&self, n: f64, window: &mut Window, cx: &mut App) {
        let from = self.draft(cx).unwrap_or(self.start);
        let to = self.range.hold(add(from, n * self.range.step));
        self.edited.set(true);
        self.show(to, window, cx);
    }

    /// The value changed elsewhere while nobody typed: the field follows.
    pub fn follow(&mut self, value: f64, window: &mut Window, cx: &mut App) {
        if !self.edited.get() && value != self.start {
            self.start = value;
            self.show(value, window, cx);
        }
    }

    fn show(&self, value: f64, window: &mut Window, cx: &mut App) {
        let text = exact(value, self.range.step);
        self.input.update(cx, |s, cx| {
            s.set_value(text, window, cx);
            s.select_all(window, cx);
        });
        window.refresh();
    }

    #[cfg(test)]
    pub fn text(&self, cx: &App) -> String {
        self.input.read(cx).value().to_string()
    }

    /// The characters of the text (the field grows with them).
    pub fn chars(&self, cx: &App) -> usize {
        self.input.read(cx).value().chars().count()
    }

    /// The field, over the number it stands in for: `least` wide, wider (to the left, up to `most`) for a longer
    /// text, with the limit under it while the text is past one. Widths are design px.
    pub fn element(&self, label: SharedString, least: f32, most: f32, cx: &App) -> AnyElement {
        let font = tk::font(TypeRole::Value);
        let (pad, line) = (tk::space(Space::Xxs), tk::size(Size::Hairline));
        // A hairline and a padding at each end, and room for the cursor.
        let around = 2.0 * (pad + line) + 2.0 * line;
        let out = overhang(self.align);
        let width =
            (text_width(self.chars(cx)) + around).clamp((least + 2.0 * out).min(most), most);
        let asked = self.asked.clone();
        let past = self
            .edited
            .get()
            .then(|| parse(&self.input.read(cx).value()).and_then(|v| self.range.past(v)))
            .flatten();
        // In a frame of its own (a whole number) the field fills it; else it lies over the text, which stays where the
        // resting number had it.
        let framed = self.align == TextAlign::Left;
        let field = div().absolute().top_0().h(rem_size(Size::NodeControl));
        let field = if framed {
            field.left_0().right_0()
        } else {
            field
                .right(theme::rem_of(-out))
                .w(theme::rem_of(width))
                .rounded(theme::rem_of(tk::canvas::NODE_CONTROL_RADIUS))
                .bg(theme::color(ColorRole::Field))
                .border_1()
                .border_color(theme::color(ColorRole::Accent))
        };
        field
            .flex()
            .items_center()
            .occlude()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            // The field's own menu would take the keyboard, and with it close the field.
            .capture_any_mouse_down(|e, _, cx| {
                if e.button == MouseButton::Right {
                    cx.stop_propagation();
                }
            })
            .on_mouse_down_out(move |_, window, cx| asked(Ask::Leave, window, cx))
            .child(
                Input::new(&self.input)
                    .appearance(false)
                    .aria_label(label)
                    .h(rem_size(Size::NodeControl))
                    .px(rem_space(if framed { Space::Xs } else { Space::Xxs }))
                    .py(Pixels::ZERO)
                    .text_align(self.align)
                    .font_family(font.family)
                    .text_size(theme::rem_of(font.size))
                    .line_height(theme::rem_of(font.line_height)),
            )
            .children(past.map(limit_note))
            .into_any_element()
    }
}

/// How far a field reaches past the place of its number, in design px: bare text (on the right) gets its border and
/// padding around it, a number in a cell or a frame of its own keeps to that.
fn overhang(align: TextAlign) -> f32 {
    if align == TextAlign::Right {
        tk::space(Space::Xxs) + tk::size(Size::Hairline)
    } else {
        0.0
    }
}

/// A field's outline around a resting number, where the open field has its border.
pub(crate) fn outline(align: TextAlign) -> Div {
    let out = theme::rem_of(-overhang(align));
    div()
        .absolute()
        .top_0()
        .bottom_0()
        .left(out)
        .right(out)
        .rounded(theme::rem_of(tk::canvas::NODE_CONTROL_RADIUS))
        .border_1()
        .border_color(theme::color(ColorRole::BorderHover))
}

/// The limit a typed number is past, under its field.
fn limit_note(text: SharedString) -> impl IntoElement {
    let note = div()
        .mt(theme::px_space(Space::Xxs))
        .px(theme::px_space(Space::Xs))
        .rounded(theme::px_radius(Radius::Small))
        .bg(theme::color(ColorRole::SurfaceRaised))
        .border_1()
        .border_color(theme::color(ColorRole::Border))
        .type_role(TypeRole::UiSmall)
        .text_color(theme::color(ColorRole::Foreground))
        .whitespace_nowrap()
        .child(text);
    div()
        .absolute()
        .right_0()
        .top(relative(1.))
        .child(deferred(anchored().anchor(Anchor::TopRight).child(note)).with_priority(8))
}

/// The design width of `chars` characters of a number.
pub(crate) fn text_width(chars: usize) -> f32 {
    (chars as f32 * tk::canvas::MONO_ADVANCE * tk::font(TypeRole::Value).size).ceil()
}

/// Focuses a field with its whole text selected. The selection is made again once the field has been laid out (the
/// frame after it opens), so the highlight shows from the start.
pub(crate) fn focus_all(input: &Entity<InputState>, window: &mut Window, cx: &mut App) {
    input.update(cx, |s, cx| {
        s.focus(window, cx);
        s.select_all(window, cx);
    });
    let input = input.clone();
    window.on_next_frame(move |window, cx| input.update(cx, |s, cx| s.select_all(window, cx)));
}

#[cfg(test)]
mod tests {
    use super::{add, decimals, exact, parse, parse_whole, shown, snap};

    #[test]
    fn numbers_are_read_as_people_write_them() {
        for (text, v) in [
            ("0.537", 0.537),
            ("0,537", 0.537),
            (" -2,5 ", -2.5),
            ("\u{2212}3", -3.0),
            (".5", 0.5),
            ("7.", 7.0),
            ("1e-3", 0.001),
        ] {
            assert_eq!(parse(text), Some(v), "{text}");
        }
        for text in [
            "", "abc", "1.2.3", "1,234.5", "inf", "NaN", "--1", "5 px", "1e999",
        ] {
            assert_eq!(parse(text), None, "{text}");
        }
        assert_eq!(
            ["7", "7.0", "7,0", "\u{2212}7", "7.5", "x"].map(parse_whole),
            [Some(7), Some(7), Some(7), Some(-7), None, None]
        );
        assert_eq!(
            parse_whole("9007199254740993"),
            Some(9_007_199_254_740_993),
            "no detour through a float"
        );
    }

    #[test]
    fn a_resting_number_shows_enough_to_tell() {
        assert_eq!(
            [1.0, 0.5, 0.25, 0.05, 0.01, 0.0005, 2.5, 8.0].map(decimals),
            [0, 1, 2, 2, 2, 4, 1, 0]
        );
        for (v, step, text) in [
            (0.5, 0.01, "0.50"),
            (0.537, 0.01, "0.537"),
            (0.35000000000000003, 0.05, "0.35"),
            (0.123456789, 0.01, "0.1235"),
            (-1024.125, 1.0, "-1024.125"),
            (3.0, 1.0, "3"),
        ] {
            assert_eq!(shown(v, step), text);
        }
        assert_eq!(
            (exact(0.123456789, 0.01), exact(0.5, 0.01)),
            ("0.123456789".to_owned(), "0.50".to_owned())
        );
    }

    #[test]
    fn steps_leave_no_noise() {
        assert_eq!(
            (add(0.1, 0.2), add(0.537, 0.01), add(0.537, -0.1)),
            (0.3, 0.547, 0.437)
        );
        assert_eq!(
            (
                snap(0.349, 0.05),
                snap(0.26, 0.25),
                snap(7.4, 1.0),
                snap(0.3, 0.0)
            ),
            (0.35, 0.25, 7.0, 0.3)
        );
    }
}
