//! Graft-owned rem-only node controls: every length is a token in rems, so a control at canvas zoom
//! z is exactly the zoom-1 control scaled by z. Text entry inside number, seed and text fields is
//! gpui-kit's `Input` with its paddings and height overridden in rems.

use gpui_kit::component::input::{Input, InputState, Textarea, TextareaState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{RowCtx, WidgetState, focused, has_breaks, id, stepped, tall_text};
use super::number::{Spot, field_value, slider_value};
use crate::canvas::model::{SeedMode, Value, WidgetKind, slider_frac};
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_radius, rem_size, rem_space};

pub fn control(row: RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    match row.kind {
        WidgetKind::Slider { min, max, .. } => slider(&row, *min, *max, window, cx).into_any_element(),
        WidgetKind::Toggle => toggle(&row).into_any_element(),
        WidgetKind::Select { .. } => select_trigger(&row).into_any_element(),
        WidgetKind::Text { .. } if tall_text(row.kind, row.value) => super::rich::text_area(&row, window, cx),
        WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Text { .. } => text_like(&row, window, cx).into_any_element(),
        WidgetKind::Abc => super::abc::control(&row, window, cx),
        WidgetKind::Lyrics { .. } => super::lyrics::control(&row, window, cx),
        WidgetKind::Caption => super::caption::control(&row, window, cx),
        WidgetKind::Variable => super::publish::variable(&row, window, cx),
        WidgetKind::Fields => super::publish::fields(&row),
        WidgetKind::Asset { .. } => super::asset::control(&row, window, cx),
        _ => super::rich::control(&row, window, cx),
    }
}

/// The shared field frame: control height, field fill, hairline border (Accent while focused).
pub(super) fn field(is_focused: bool) -> Div {
    let border = if is_focused { ColorRole::Accent } else { ColorRole::Border };
    div()
        .flex_1()
        .min_w_0()
        .h(rem_size(Size::NodeControl))
        .flex()
        .items_center()
        .rounded(theme::rem_of(tk::canvas::NODE_CONTROL_RADIUS))
        .bg(theme::color(ColorRole::Field))
        .border_1()
        .border_color(theme::color(border))
        .overflow_hidden()
}

fn slider(row: &RowCtx, min: f64, max: f64, window: &Window, cx: &mut App) -> impl IntoElement {
    // While its number is typed the track shows what it would become.
    let value = row.actions.numbers.draft(Spot::slider(row.key), cx).unwrap_or_else(|| row.value.as_f64());
    let frac = slider_frac(value, min, max);
    let (key, down, tracks) = (row.key, row.actions.slider_down.clone(), row.actions.tracks.clone());
    let handle = rem_size(Size::SliderHandle);
    let track = div()
        .id(id("slider", key))
        .flex_1()
        .min_w_0()
        .h(rem_size(Size::NodeControl))
        .relative()
        .flex()
        .items_center()
        .cursor_pointer()
        .child(
            div()
                .w_full()
                .h(rem_size(Size::SliderTrack))
                .rounded(rem_radius(Radius::Full))
                .bg(theme::color(ColorRole::Field))
                .child(div().h_full().w(relative(frac)).rounded(rem_radius(Radius::Full)).bg(theme::color(ColorRole::Accent))),
        )
        .child(
            // The handle travels over the track minus its own width, so it never leaves the track.
            div().absolute().top_0().bottom_0().left_0().right(handle).child(
                div()
                    .absolute()
                    .left(relative(frac))
                    .top(rem_of_half(Size::NodeControl, Size::SliderHandle))
                    .size(handle)
                    .rounded(rem_radius(Radius::Full))
                    .bg(theme::color(ColorRole::Foreground)),
            ),
        )
        .child(canvas(move |b, _, _| tracks.borrow_mut().insert(key, b), |_, _, _, _| {}).absolute().size_full())
        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
            down(key, e.position, window, cx);
            cx.stop_propagation();
        });
    let value = slider_value(row, window, cx);
    div().flex_1().min_w_0().flex().items_center().gap(rem_space(Space::Xs)).child(track).child(value)
}

/// Half the difference of two sizes, in rems (centres a smaller item in a taller row).
fn rem_of_half(outer: Size, inner: Size) -> Rems {
    theme::rem_of((tk::size(outer) - tk::size(inner)) / 2.0)
}

fn toggle(row: &RowCtx) -> impl IntoElement {
    let on = *row.value == Value::Bool(true);
    let (key, set) = (row.key, row.actions.set.clone());
    let fill = if on { ColorRole::Accent } else { ColorRole::Field };
    let knob = div().size(rem_size(Size::ToggleKnob)).rounded(rem_radius(Radius::Full)).bg(theme::color(ColorRole::Foreground));
    let track = div()
        .w(rem_size(Size::ToggleTrackWidth))
        .h(rem_size(Size::ToggleTrackHeight))
        .px(rem_of_half(Size::ToggleTrackHeight, Size::ToggleKnob))
        .rounded(rem_radius(Radius::Full))
        .bg(theme::color(fill))
        .flex()
        .items_center()
        .when(on, |d| d.justify_end())
        .child(knob);
    div()
        .id(id("toggle", key))
        .flex_1()
        .h(rem_size(Size::NodeControl))
        .flex()
        .items_center()
        .cursor_pointer()
        .child(track)
        .on_click(move |_, window, cx| set(key, Value::Bool(!on), window, cx))
}

fn select_trigger(row: &RowCtx) -> impl IntoElement {
    let chosen = matches!(row.value, Value::Choice(_));
    let (key, open) = (row.key, row.actions.open_menu.clone());
    let label = row.value.display(Some(row.kind));
    field(row.actions.menu_open.get() == Some(key))
        .id(id("select", key))
        .px(rem_space(Space::Xs))
        .gap(rem_space(Space::Xs))
        .cursor_pointer()
        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
        .child(div().flex_1().min_w_0().truncate().type_role_rem(TypeRole::Value).when(!chosen, |d| d.text_color(theme::color(ColorRole::Muted))).child(label))
        .child(icon_rem(Icon::CaretDown, Size::IconSmall, ColorRole::Muted))
        .on_click(move |_, window, cx| open(key, window, cx))
}

fn step_button(row: &RowCtx, glyph: Icon, dir: f64) -> impl IntoElement {
    let (key, set, kind, value) = (row.key, row.actions.set.clone(), row.kind.clone(), row.value.clone());
    div()
        .id(id(if dir < 0.0 { "step-down" } else { "step-up" }, key))
        .w(rem_size(Size::NodeStepButton))
        .h_full()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        .child(icon_rem(glyph, Size::IconSmall, ColorRole::Muted))
        .on_click(move |_, window, cx| set(key, stepped(&kind, &value, dir), window, cx))
}

/// The seed mode trigger: the glyph of the current mode; a click opens the list of the three modes.
fn mode_button(row: &RowCtx) -> impl IntoElement {
    let (key, open) = (row.key, row.actions.open_menu.clone());
    let (glyph, mode_tip) = match row.row.seed_mode {
        SeedMode::Fixed => (Icon::Lock, "Seed after each run: fixed (click to change)"),
        SeedMode::Random => (Icon::Shuffle, "Seed after each run: random (click to change)"),
        SeedMode::Increment => (Icon::SortUp, "Seed after each run: increment (click to change)"),
    };
    let lit = row.actions.menu_open.get() == Some(key);
    div()
        .id(id("seed-mode", key))
        .w(rem_size(Size::NodeStepButton))
        .h_full()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        .child(icon_rem(glyph, Size::IconSmall, if lit { ColorRole::Accent } else { ColorRole::Muted }))
        .tooltip(move |window, cx| gpui_kit::component::tooltip::Tooltip::new(mode_tip).build(window, cx))
        .on_click(move |_, window, cx| open(key, window, cx))
}

fn randomize_button(row: &RowCtx) -> impl IntoElement {
    let (key, set) = (row.key, row.actions.set.clone());
    div()
        .id(id("seed-random", key))
        .w(rem_size(Size::NodeStepButton))
        .h_full()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .child(icon_rem(Icon::Bolt, Size::IconSmall, ColorRole::Muted))
        .tooltip(|window, cx| gpui_kit::component::tooltip::Tooltip::new("New random seed").build(window, cx))
        .on_click(move |_, window, cx| set(key, Value::Int(fresh_seed()), window, cx))
}

fn fresh_seed() -> i64 {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut x = nanos ^ 0x9e37_79b9_7f4a_7c15;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    (x >> 12) as i64
}

/// gpui-kit's Input inside a rem frame: its own paddings, height and text size replaced by tokens.
pub(super) fn rem_input(state: &Entity<InputState>, role: TypeRole) -> Input {
    let f = tk::font(role);
    Input::new(state)
        .appearance(false)
        .h(rem_size(Size::NodeControl))
        .px(rem_space(Space::Xs))
        .py(Pixels::ZERO)
        .font_family(f.family)
        .text_size(theme::rem_of(f.size))
        .line_height(theme::rem_of(f.line_height))
}

/// One control line of a text whose line breaks and tabs must survive typing (a path, a colour).
pub(super) fn rem_line(state: &Entity<TextareaState>, role: TypeRole) -> Textarea {
    let f = tk::font(role);
    Textarea::new(state)
        .appearance(false)
        .bordered(false)
        .size_full()
        .px(rem_space(Space::Xs))
        .py(theme::rem_of((tk::size(Size::NodeControl) - f.line_height).max(0.0) / 2.0))
        .font_family(f.family)
        .text_size(theme::rem_of(f.size))
        .line_height(theme::rem_of(f.line_height))
}

/// A paste of several lines into a one-line text: the field would drop the line breaks, so the new
/// text is set as a whole and the row turns into a field that shows them. Anything else (one line,
/// with or without a line break at its end) is left to the field.
fn paste_lines(row: &RowCtx, state: &Entity<InputState>) -> impl Fn(&ClipboardItem, &mut Window, &mut App) -> bool + 'static {
    let (key, set, state) = (row.key, row.actions.set.clone(), state.clone());
    move |item, window, cx| {
        let Some(pasted) = item.text().filter(|t| has_breaks(t.trim_end_matches(['\n', '\r']))) else { return false };
        let (text, at) = {
            let s = state.read(cx);
            (s.value(), s.selected_range())
        };
        let next = format!("{}{pasted}{}", &text[..at.start], &text[at.end..]);
        set(key, Value::Text(next.into()), window, cx);
        true
    }
}

pub(super) fn text_like(row: &RowCtx, window: &mut Window, cx: &mut App) -> impl IntoElement {
    let spot = Spot::slider(row.key);
    let numbers = &row.actions.numbers;
    let is_focused = row.state.as_ref().is_some_and(|s| focused(s, window, cx)) || numbers.is_open(spot) || numbers.rested(window) == Some(spot);
    let frame = field(is_focused);
    match row.kind {
        WidgetKind::Number { .. } => {
            let number = field_value(row, window, cx);
            return frame.child(step_button(row, Icon::Minus, -1.0)).child(number).child(step_button(row, Icon::Plus, 1.0)).into_any_element();
        }
        WidgetKind::Seed => {
            let number = field_value(row, window, cx);
            return frame.child(number).child(mode_button(row)).child(randomize_button(row)).into_any_element();
        }
        _ => {}
    }
    let state = match row.state.clone() {
        Some(WidgetState::Input(state)) => state,
        Some(WidgetState::Area(state)) => return frame.child(div().flex_1().min_w_0().h_full().child(rem_line(&state, TypeRole::Ui))).into_any_element(),
        _ => return frame.into_any_element(),
    };
    match row.kind {
        WidgetKind::Text { .. } => {
            let list = super::rich::names_in(row, &super::text_field::TextField::Line(state.clone()), window, cx);
            frame.child(div().flex_1().min_w_0().child(rem_input(&state, TypeRole::Ui).on_paste(paste_lines(row, &state)))).children(list).into_any_element()
        }
        _ => frame.child(div().flex_1().min_w_0().child(rem_input(&state, TypeRole::Ui))).into_any_element(),
    }
}
