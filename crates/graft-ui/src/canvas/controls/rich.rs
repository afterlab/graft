//! Node-row controls beyond the basic five, all rem-sized like the rem set: a prompt text area
//! with weight highlighting, a colour swatch with a hex field, file pick and drop, the mask
//! painter launch, a curve plot and the model trigger. They set values through the row's actions
//! or ask the canvas view for something (`RowAct`).

use gpui_kit::component::input::Textarea;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::rem::{field, rem_input, text_like};
use super::{RowAct, RowCtx, WidgetState, focused, id};
use crate::canvas::curve;
use crate::canvas::model::{Value, WidgetKind};
use crate::canvas::{prompt, rows};
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_size, rem_space};

pub fn control(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    match row.kind {
        WidgetKind::Prompt => prompt_area(row, window, cx),
        WidgetKind::Color => color(row, window, cx),
        WidgetKind::File { .. } => file(row, window, cx),
        WidgetKind::Mask { .. } => mask(row),
        WidgetKind::Curve { .. } => curve_plot(row),
        WidgetKind::Model { .. } => model_trigger(row),
        _ => div().into_any_element(),
    }
}

fn text_of(value: &Value) -> SharedString {
    match value {
        Value::Text(t) => t.clone(),
        other => other.display(None),
    }
}

/// The multi-line prompt field: the editable text area while it holds focus, the highlighted text
/// otherwise (a click on it puts the cursor in).
fn prompt_area(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else { return div().into_any_element() };
    let text = text_of(row.value);
    let font = tk::font(tk::canvas::NODE_LABEL_TYPE);
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    let border = if is_focused { ColorRole::Accent } else { ColorRole::Border };
    let frame = div()
        .w_full()
        .h(rem_of(rows::prompt_field(&text, row.width)))
        .flex_none()
        .rounded(rem_of(tk::canvas::NODE_CONTROL_RADIUS))
        .bg(theme::color(ColorRole::Field))
        .border_1()
        .border_color(theme::color(border))
        .overflow_hidden();
    if is_focused {
        let live = state.read(cx).value();
        let counted = !row.row.port.name.as_str().starts_with("t5");
        let hint = prompt::syntax_hint(&live);
        let count = counted.then(|| prompt::clip_token_count(&live)).filter(|n| *n > 0);
        let edit = state.clone();
        let notes = (hint.is_some() || count.is_some()).then(|| {
            let ink = |warn: bool| theme::color(if warn { ColorRole::Warn } else { ColorRole::Faint });
            div()
                .absolute()
                .bottom_0()
                .right_0()
                .px(rem_space(Space::Xs))
                .flex()
                .gap(rem_space(Space::Xs))
                .type_role_rem(TypeRole::UiSmall)
                .bg(theme::color(ColorRole::Field))
                .children(hint.map(|h| div().text_color(ink(true)).child(h)))
                .children(count.map(|n| {
                    let over = n > prompt::CLIP_CHUNK;
                    let text = if over { format!("{n} tokens, {} chunks of {}", n.div_ceil(prompt::CLIP_CHUNK), prompt::CLIP_CHUNK) } else { format!("{n} / {}", prompt::CLIP_CHUNK) };
                    div().text_color(ink(false)).child(text)
                }))
        });
        return frame
            .relative()
            .on_key_down(move |e, window, cx| {
                let up = match e.keystroke.key.as_str() {
                    "up" => true,
                    "down" => false,
                    _ => return,
                };
                if !e.keystroke.modifiers.control || e.keystroke.modifiers.alt || e.keystroke.modifiers.shift {
                    return;
                }
                cx.stop_propagation();
                edit.update(cx, |s, cx| {
                    let text = s.value();
                    let Some((replace, with, select)) = prompt::reweight(&text, s.selected_range(), up) else { return };
                    s.set_selected_range(replace, cx);
                    s.replace(with, window, cx);
                    s.set_selected_range(select, cx);
                });
            })
            .child(
                Textarea::new(&state)
                    .appearance(false)
                    .bordered(false)
                    .size_full()
                    .px(rem_space(Space::Xs))
                    .py(rem_space(Space::Xs))
                    .font_family(font.family)
                    .text_size(rem_of(font.size))
                    .line_height(rem_of(font.line_height)),
            )
            .children(notes)
            .into_any_element();
    }
    let (key, act) = (row.key, row.actions.act.clone());
    let body = if text.is_empty() {
        div().text_color(theme::color(ColorRole::Faint)).child("Type a prompt").into_any_element()
    } else {
        StyledText::new(text.clone()).with_highlights(prompt::highlights(&text)).into_any_element()
    };
    frame
        .id(id("prompt", key))
        .px(rem_space(Space::Xs))
        .py(rem_space(Space::Xs))
        .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
        .cursor_text()
        .child(body)
        .on_click(move |_, window, cx| act(RowAct::EditPrompt(key), window, cx))
        .into_any_element()
}

/// `#RRGGBB` or `#RRGGBBAA` as a colour.
pub fn parse_hex(text: &str) -> Option<Hsla> {
    let digits = text.trim().strip_prefix('#')?;
    if !(digits.len() == 6 || digits.len() == 8) || !digits.is_ascii() {
        return None;
    }
    let channel = |i: usize| u8::from_str_radix(&digits[i..i + 2], 16).ok().map(|v| f32::from(v) / 255.0);
    let a = if digits.len() == 8 { channel(6)? } else { 1.0 };
    Some(theme::hsla(tk::Rgba { r: channel(0)?, g: channel(2)?, b: channel(4)?, a }))
}

fn color(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let swatch = div()
        .size(rem_size(Size::NodeColorSwatch))
        .flex_none()
        .rounded(rem_radius(Radius::Small))
        .border_1()
        .border_color(theme::color(ColorRole::BorderHover))
        .bg(parse_hex(&text_of(row.value)).unwrap_or_else(|| theme::color(ColorRole::Field)));
    div()
        .flex_1()
        .min_w_0()
        .flex()
        .items_center()
        .gap(rem_space(Space::Xs))
        .child(swatch)
        .child(text_like(row, window, cx))
        .into_any_element()
}

/// A path field with a browse button (the dialog; dropping a file on the card does the same). Out of
/// focus it shows the file's name, cut from the start; a click on it edits the whole path.
fn file(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Input(state)) = row.state.clone() else { return field(false).into_any_element() };
    let is_focused = focused(&WidgetState::Input(state.clone()), window, cx);
    let (key, act) = (row.key, row.actions.act.clone());
    let edit = act.clone();
    let path = text_of(row.value);
    let text = if is_focused {
        rem_input(&state, TypeRole::Value).into_any_element()
    } else {
        let name = if path.is_empty() { div().text_color(theme::color(ColorRole::Faint)).child("Choose a file") } else { file_name(leaf(&path)) };
        div()
            .id(id("file-name", key))
            .h(rem_size(Size::NodeControl))
            .flex()
            .items_center()
            .px(rem_space(Space::Xs))
            .cursor_text()
            .type_role_rem(TypeRole::Value)
            .child(name)
            .on_click(move |_, window, cx| edit(RowAct::EditPrompt(key), window, cx))
            .into_any_element()
    };
    let browse = div()
        .id(id("browse", key))
        .w(rem_size(Size::NodeStepButton))
        .h_full()
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
        .child(icon_rem(Icon::FolderOpen, Size::IconSmall, ColorRole::Muted))
        .on_click(move |_, window, cx| act(RowAct::PickFile(key), window, cx));
    field(is_focused).child(div().flex_1().min_w_0().child(text)).child(browse).into_any_element()
}

/// The last path component of a file value (its folder shows in the hover card).
pub fn leaf(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// A model's name: its file name without the folder or the extension ("my-sdxl-model").
pub fn model_name(path: &str) -> &str {
    let name = leaf(path);
    name.rsplit_once('.').filter(|(stem, ext)| !stem.is_empty() && ext.len() <= 12).map_or(name, |(stem, _)| stem)
}

/// A file name on one line that loses its start when it does not fit ("…pred-v2.safetensors").
fn file_name(name: &str) -> Div {
    div().min_w_0().overflow_hidden().whitespace_nowrap().text_ellipsis_start().child(name.to_owned())
}

/// The small chip beside a model's name: its architecture, or "missing" when the file is not installed.
fn chip(text: SharedString) -> Div {
    div()
        .flex_none()
        .px(rem_space(Space::Xs))
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(ColorRole::SurfaceRaised))
        .text_color(theme::color(ColorRole::Muted))
        .type_role_rem(TypeRole::UiSmall)
        .child(text)
}

/// The button that opens the mask painter on this node's image.
fn mask(row: &RowCtx) -> AnyElement {
    let text = text_of(row.value);
    let label: SharedString = if text.is_empty() { "Paint mask".into() } else { leaf(&text).to_owned().into() };
    let (key, act) = (row.key, row.actions.act.clone());
    field(false)
        .id(id("mask", key))
        .px(rem_space(Space::Xs))
        .gap(rem_space(Space::Xs))
        .cursor_pointer()
        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
        .child(icon_rem(Icon::Edit, Size::IconSmall, ColorRole::Muted))
        .child(div().flex_1().min_w_0().truncate().type_role_rem(TypeRole::Value).child(label))
        .on_click(move |_, window, cx| act(RowAct::PaintMask(key), window, cx))
        .into_any_element()
}

/// The model trigger: the chosen model's name (no folder or extension; cut from the start like a file name, so
/// its end stays visible), its architecture as a
/// small chip ("missing" instead when the file is not installed: the compact level paints the same), a caret.
fn model_trigger(row: &RowCtx) -> AnyElement {
    let name = text_of(row.value);
    let (key, act) = (row.key, row.actions.act.clone());
    let label = if name.is_empty() {
        div().flex_1().min_w_0().truncate().text_color(theme::color(ColorRole::Faint)).child("Choose a model")
    } else {
        // A model that is not installed keeps its name, muted (the hover card has Download and Locate).
        let ink = if row.row.unavailable { ColorRole::Faint } else { ColorRole::Foreground };
        file_name(model_name(&name)).flex_1().text_color(theme::color(ink))
    };
    let note = if row.row.unavailable { Some("missing".into()) } else { row.row.badge.clone() };
    field(false)
        .id(id("model", key))
        .px(rem_space(Space::Xs))
        .gap(rem_space(Space::Xs))
        .cursor_pointer()
        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
        .type_role_rem(TypeRole::Value)
        .child(label)
        .children(note.map(chip))
        .child(icon_rem(Icon::CaretDown, Size::IconSmall, ColorRole::Muted))
        .on_click(move |_, window, cx| act(RowAct::PickModel(key), window, cx))
        .into_any_element()
}

/// The channel chips of an RGB curve (shown in the caption line); `None` for a master-only curve.
pub fn curve_channels(row: &RowCtx) -> Option<AnyElement> {
    let WidgetKind::Curve { rgb: true } = row.kind else { return None };
    let (key, act) = (row.key, row.actions.act.clone());
    let current = row.actions.curve_channel.borrow().get(&key).copied().unwrap_or(0);
    let chips = curve::CHANNELS.iter().enumerate().map(|(i, name)| {
        let act = act.clone();
        let on = i == current;
        div()
            .id(ElementId::NamedInteger("curve-channel".into(), (u64::from(key.0) << 24) | (u64::from(key.1) << 8) | i as u64))
            .px(rem_space(Space::Xs))
            .rounded(rem_radius(Radius::Small))
            .cursor_pointer()
            .type_role_rem(TypeRole::UiSmallStrong)
            .text_color(theme::color(if on { ColorRole::Foreground } else { ColorRole::Faint }))
            .when(on, |d| d.bg(theme::color(ColorRole::Field)))
            .child(name.chars().next().unwrap_or('m').to_ascii_uppercase().to_string())
            .on_click(move |_, window, cx| act(RowAct::CurveChannel(key, i), window, cx))
    });
    Some(div().flex().gap(rem_space(Space::Xxs)).children(chips).into_any_element())
}

/// The ink of a curve channel.
fn channel_color(channel: usize) -> ColorRole {
    match channel {
        1 => ColorRole::Label(1),
        2 => ColorRole::Label(4),
        3 => ColorRole::Label(6),
        _ => ColorRole::Accent,
    }
}

/// The curve plot: grid, the diagonal, the curve and its points. A press goes to the canvas view
/// (`RowAct::CurveDown`), which edits the points and commits once on release.
fn curve_plot(row: &RowCtx) -> AnyElement {
    let key = row.key;
    let channel = row.actions.curve_channel.borrow().get(&key).copied().unwrap_or(0);
    let points = curve::parse(&text_of(row.value), curve::CHANNELS[channel.min(curve::CHANNELS.len() - 1)]);
    let (tracks, act) = (row.actions.tracks.clone(), row.actions.act.clone());
    let ink = theme::color(channel_color(channel));
    let (grid, base, dot) = (theme::color(ColorRole::Border), theme::color(ColorRole::BorderHover), theme::color(ColorRole::Foreground));
    let plot = canvas(
        move |bounds, _, _| {
            tracks.borrow_mut().insert(key, bounds);
            bounds
        },
        move |_, bounds, window, _| paint_curve(window, bounds, &points, ink, grid, base, dot),
    )
    .size_full();
    div()
        .id(id("curve", key))
        .w_full()
        .h(rem_size(Size::NodeCurveHeight))
        .flex_none()
        .rounded(rem_of(tk::canvas::NODE_CONTROL_RADIUS))
        .bg(theme::color(ColorRole::Field))
        .overflow_hidden()
        .cursor_crosshair()
        .child(plot)
        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
            act(RowAct::CurveDown(key, e.position, e.click_count), window, cx);
            cx.stop_propagation();
        })
        .into_any_element()
}

fn paint_curve(window: &mut Window, bounds: Bounds<Pixels>, points: &curve::Points, ink: Hsla, grid: Hsla, base: Hsla, dot: Hsla) {
    let scale = f32::from(bounds.size.height) / tk::size(Size::NodeCurveHeight);
    let line = px(tk::size(Size::Hairline) * scale.max(1.0));
    let to_screen = |p: [f32; 2]| point(bounds.origin.x + bounds.size.width * p[0], bounds.origin.y + bounds.size.height * (1.0 - p[1]));
    let mut stroke = |a: [f32; 2], b: [f32; 2], color: Hsla, width: Pixels| {
        let mut path = PathBuilder::stroke(width);
        path.move_to(to_screen(a));
        path.line_to(to_screen(b));
        if let Ok(path) = path.build() {
            window.paint_path(path, color);
        }
    };
    for i in 1..tk::canvas::CURVE_GRID {
        let t = i as f32 / tk::canvas::CURVE_GRID as f32;
        stroke([t, 0.0], [t, 1.0], grid, line);
        stroke([0.0, t], [1.0, t], grid, line);
    }
    stroke([0.0, 0.0], [1.0, 1.0], base, line);
    let samples = curve::sample(points, tk::canvas::CURVE_SAMPLES);
    let mut path = PathBuilder::stroke(px(tk::size(Size::WireWidthEmphasis) * scale));
    path.move_to(to_screen(samples[0]));
    for s in &samples[1..] {
        path.line_to(to_screen(*s));
    }
    if let Ok(path) = path.build() {
        window.paint_path(path, ink);
    }
    let d = px(tk::size(Size::NodeCurvePoint) * scale);
    for p in points {
        let c = to_screen(*p);
        let r = Bounds::new(point(c.x - d / 2.0, c.y - d / 2.0), size(d, d));
        window.paint_quad(quad(r, Corners::all(d / 2.0), dot, Edges::all(line), ink, BorderStyle::Solid));
    }
}
