//! Node-row controls beyond the basic five, all rem-sized like the rem set: a prompt text area
//! with weight highlighting, a colour swatch with a hex field, file pick and drop, the mask
//! painter launch, a curve plot and the model trigger. They set values through the row's actions
//! or ask the canvas view for something (`RowAct`).

use gpui_kit::component::input::{Textarea, TextareaState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_registry::sidecar;
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};
use std::rc::Rc;

use super::rem::{field, rem_input, rem_line, text_like};
use super::{RowAct, RowCtx, WidgetState, focused, id};
use crate::canvas::curve;
use crate::canvas::model::{Value, WidgetKind};
use crate::canvas::{prompt, rows};
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space, rem_of, rem_radius, rem_size, rem_space};

pub fn control(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    match row.kind {
        WidgetKind::Prompt => prompt_area(row, window, cx),
        WidgetKind::Color => color(row, window, cx),
        WidgetKind::File { .. } | WidgetKind::Folder { .. } => file(row, window, cx),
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

/// The frame of a field several lines tall, as high as its text needs.
fn area_frame(text: &str, width: f32, is_focused: bool) -> Div {
    let border = if is_focused { ColorRole::Accent } else { ColorRole::Border };
    div()
        .w_full()
        .h(rem_of(rows::prompt_field(text, width)))
        .flex_none()
        .rounded(rem_of(tk::canvas::NODE_CONTROL_RADIUS))
        .bg(theme::color(ColorRole::Field))
        .border_1()
        .border_color(theme::color(border))
        .overflow_hidden()
}

/// The editable text of such a field.
fn area_input(state: &Entity<TextareaState>) -> Textarea {
    let font = tk::font(tk::canvas::NODE_LABEL_TYPE);
    Textarea::new(state)
        .appearance(false)
        .bordered(false)
        .size_full()
        .px(rem_space(Space::Xs))
        .py(rem_space(Space::Xs))
        .font_family(font.family)
        .text_size(rem_of(font.size))
        .line_height(rem_of(font.line_height))
}

/// Such a field without focus: its text as `body`, and a click puts the cursor in.
fn area_text(row: &RowCtx, frame: Div, body: AnyElement) -> AnyElement {
    let (key, act) = (row.key, row.actions.act.clone());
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

/// A plain text several lines tall: no weights, completions or token count.
pub(super) fn text_area(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else { return div().into_any_element() };
    let text = text_of(row.value);
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    let frame = area_frame(&text, row.width, is_focused);
    if is_focused { frame.child(area_input(&state)).into_any_element() } else { area_text(row, frame, div().child(text).into_any_element()) }
}

/// The multi-line prompt field: the editable text area while it holds focus, the highlighted text
/// otherwise (a click on it puts the cursor in).
fn prompt_area(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else { return div().into_any_element() };
    let text = text_of(row.value);
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    let frame = area_frame(&text, row.width, is_focused);
    if is_focused {
        let live = state.read(cx).value();
        let counted = !row.row.port.name.as_str().starts_with("t5");
        let hint = prompt::syntax_hint(&live);
        let count = counted.then(|| prompt::clip_token_count(&live)).filter(|n| *n > 0);
        let popup = completion_popup(row, &state, &live, cx);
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
            .child(area_input(&state))
            .children(notes)
            .children(popup)
            .into_any_element();
    }
    let body = if text.is_empty() {
        div().text_color(theme::color(ColorRole::Faint)).child("Type a prompt").into_any_element()
    } else {
        StyledText::new(text.clone()).with_highlights(prompt::highlights(&text)).into_any_element()
    };
    area_text(row, frame, body)
}

/// Completions listed at once.
const COMPLETE_LIMIT: usize = 8;
/// Trigger words shown on the preview card.
const CARD_WORDS: usize = 8;

/// The completion list of the focused prompt field (one at a time in the app): what it completes,
/// the matching candidates and the highlighted one. Keys reach it before the text area's own
/// bindings (a keystroke interceptor), so Tab, Enter, the arrows and Escape work the list while it
/// shows (Enter only for an explicit `embedding:`, `__` or `<lora:`).
struct Open {
    area: WeakEntity<TextareaState>,
    area_id: EntityId,
    completion: prompt::Completion,
    items: Vec<prompt::Candidate>,
    highlight: usize,
    sources: Rc<prompt::Sources>,
}

#[derive(Default)]
struct PromptPopup {
    open: Option<Open>,
    /// Escape closed the list of this field's completion starting at this byte offset.
    dismissed: Option<(EntityId, usize)>,
    hooked: bool,
}

impl Global for PromptPopup {}

/// Inputs that never complete: lyrics and ABC scores are not prompts.
fn completes(port: &str) -> bool {
    let p = port.to_ascii_lowercase();
    !(p.contains("lyric") || p.contains("abc"))
}

/// The candidates that match a completion, best first.
fn matches(c: &prompt::Completion, list: &[prompt::Candidate]) -> Vec<prompt::Candidate> {
    let pool: Vec<usize> = (0..list.len()).filter(|i| c.kind != prompt::Complete::LoraName || prompt::starts_part(&c.query, &list[*i].name)).collect();
    let ranked = prompt::rank(&c.query, pool.iter().map(|i| list[*i].name.as_str()), COMPLETE_LIMIT);
    let items: Vec<prompt::Candidate> = ranked.into_iter().map(|r| list[pool[r]].clone()).collect();
    // An embedding already typed in full has nothing to add.
    let done = c.kind == prompt::Complete::Embedding && items.len() == 1 && items[0].name.eq_ignore_ascii_case(&c.query);
    if done { Vec::new() } else { items }
}

/// Updates the completion list for the focused prompt field and returns it to draw (under the field).
fn completion_popup(row: &RowCtx, state: &Entity<TextareaState>, text: &str, cx: &mut App) -> Option<AnyElement> {
    hook(cx);
    let sources = row.actions.prompt.clone();
    let area_id = state.entity_id();
    let sel = state.read(cx).selected_range();
    let found = (sources.enabled() && sel.is_empty() && completes(row.row.port.name.as_str())).then(|| prompt::completion_at(text, sel.end)).flatten();
    let g = cx.default_global::<PromptPopup>();
    let Some(c) = found.filter(|c| g.dismissed != Some((area_id, c.replace.start))) else {
        if g.open.as_ref().is_some_and(|o| o.area_id == area_id) {
            g.open = None;
            sources.forget();
        }
        return None;
    };
    let same = g.open.as_ref().filter(|o| o.area_id == area_id && o.completion.replace.start == c.replace.start && o.completion.kind == c.kind);
    let kept = same.and_then(|o| o.items.get(o.highlight)).map(|i| i.name.clone());
    if same.is_none() {
        sources.forget();
        g.dismissed = None;
    }
    let items = matches(&c, &sources.candidates(c.kind));
    if items.is_empty() {
        g.open = None;
        return None;
    }
    let highlight = kept.and_then(|k| items.iter().position(|i| i.name == k)).unwrap_or(0);
    let element = popup_list(&c, &items, highlight);
    g.open = Some(Open { area: state.downgrade(), area_id, completion: c, items, highlight, sources });
    Some(element)
}

/// The keystroke interceptor, set once.
fn hook(cx: &mut App) {
    let g = cx.default_global::<PromptPopup>();
    if std::mem::replace(&mut g.hooked, true) {
        return;
    }
    cx.intercept_keystrokes(|e, window, cx| {
        let Some(open) = cx.try_global::<PromptPopup>().and_then(|g| g.open.as_ref()) else { return };
        let Some(area) = open.area.upgrade() else { return };
        if !area.read(cx).focus_handle(cx).is_focused(window) {
            return;
        }
        let m = &e.keystroke.modifiers;
        if m.control || m.alt || m.platform || m.shift || m.function {
            return;
        }
        let n = open.items.len();
        match e.keystroke.key.as_str() {
            "up" | "down" => {
                let down = e.keystroke.key == "down";
                if let Some(o) = cx.global_mut::<PromptPopup>().open.as_mut() {
                    o.highlight = if down { (o.highlight + 1) % n } else { (o.highlight + n - 1) % n };
                }
                area.update(cx, |_, cx| cx.notify());
            }
            // A plain word that starts a LoRA name takes only Tab (Enter still starts a new line).
            "enter" if open.completion.kind == prompt::Complete::LoraName => return,
            "tab" | "enter" => {
                if !accept(None, window, cx) {
                    return;
                }
            }
            "escape" => {
                let g = cx.global_mut::<PromptPopup>();
                if let Some(o) = g.open.take() {
                    g.dismissed = Some((o.area_id, o.completion.replace.start));
                    o.sources.forget();
                }
                area.update(cx, |_, cx| cx.notify());
            }
            _ => return,
        }
        cx.stop_propagation();
    })
    .detach();
}

/// Puts the highlighted candidate (or candidate `pick`) in place of what was typed, as one edit of
/// the field (one undo step). False when the text moved on since the list was drawn.
fn accept(pick: Option<usize>, window: &mut Window, cx: &mut App) -> bool {
    let Some(open) = cx.try_global::<PromptPopup>().and_then(|g| g.open.as_ref()) else { return false };
    let Some(area) = open.area.upgrade() else { return false };
    let Some(item) = open.items.get(pick.unwrap_or(open.highlight)).cloned() else { return false };
    let c = open.completion.clone();
    let (text, sel) = {
        let s = area.read(cx);
        (s.value().to_string(), s.selected_range())
    };
    if !sel.is_empty() || prompt::completion_at(&text, sel.end).as_ref() != Some(&c) {
        return false;
    }
    let lora = matches!(c.kind, prompt::Complete::LoraTag | prompt::Complete::LoraName);
    let words = item.path.as_deref().filter(|_| lora).map(|p| sidecar::read_cached(p).trigger_words()).unwrap_or_default();
    let insert = prompt::insertion(&c, &item.name, &words, &text);
    if let Some(o) = cx.global_mut::<PromptPopup>().open.take() {
        o.sources.forget();
    }
    area.update(cx, |s, cx| {
        s.set_selected_range(c.replace.clone(), cx);
        s.replace(insert, window, cx);
    });
    true
}

/// The list under the field (window type scale, so it reads at every zoom), and a card for the
/// highlighted LoRA or embedding: its preview image, base model and trigger words.
fn popup_list(c: &prompt::Completion, items: &[prompt::Candidate], highlight: usize) -> AnyElement {
    let title = match c.kind {
        prompt::Complete::Embedding => "Embeddings",
        prompt::Complete::Wildcard => "Wildcard banks",
        prompt::Complete::LoraTag => "LoRAs: inserts the tag and trigger words",
        prompt::Complete::LoraName => "LoRAs: Tab inserts the tag and trigger words",
    };
    let rows = items.iter().enumerate().map(|(i, item)| {
        let lit = i == highlight;
        div()
            .id(ElementId::NamedInteger("prompt-complete".into(), i as u64))
            .h(px_size(Size::Control))
            .px(px_space(Space::S))
            .flex()
            .items_center()
            .rounded(px_radius(Radius::Small))
            .cursor_pointer()
            .when(lit, |d| d.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .child(div().flex_1().min_w_0().truncate().child(item.name.clone()))
            .on_mouse_down(MouseButton::Left, move |_, window, cx| {
                accept(Some(i), window, cx);
                cx.stop_propagation();
            })
    });
    let list = div()
        .w(px_size(Size::MenuMinWidth))
        .flex()
        .flex_col()
        .child(div().px(px_space(Space::S)).pb(px_space(Space::Xxs)).type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Faint)).child(title))
        .children(rows);
    let card = items.get(highlight).and_then(|i| i.path.as_deref()).map(|path| {
        let info = sidecar::read_cached(path);
        let words = info.trigger_words();
        let image = info.preview.clone().map(|p| {
            div()
                .size(px_size(Size::ImageThumbnail))
                .flex_none()
                .rounded(px_radius(Radius::Small))
                .overflow_hidden()
                .bg(theme::color(ColorRole::Field))
                .child(img(p).size_full().object_fit(ObjectFit::Cover))
        });
        let line = |text: String, ink: ColorRole| div().type_role(TypeRole::UiSmall).text_color(theme::color(ink)).child(text);
        div()
            .w(px_size(Size::MenuMinWidth))
            .p(px_space(Space::S))
            .flex()
            .flex_col()
            .gap(px_space(Space::Xs))
            .border_l_1()
            .border_color(theme::color(ColorRole::Border))
            .children(image)
            .children(info.base_model.clone().map(|b| line(b, ColorRole::Accent)))
            .child(if words.is_empty() {
                line("No trigger words".into(), ColorRole::Faint)
            } else {
                line(words.iter().take(CARD_WORDS).cloned().collect::<Vec<_>>().join(", "), ColorRole::Muted)
            })
    });
    let body = div()
        .id("prompt-complete-list")
        .occlude()
        .p(px_space(Space::Xxs))
        .flex()
        .rounded(px_radius(Radius::Medium))
        .bg(theme::color(ColorRole::SurfaceRaised))
        .border_1()
        .border_color(theme::color(ColorRole::Border))
        .elevation(Elevation::Popup)
        .type_role(TypeRole::Ui)
        .text_color(theme::color(ColorRole::Foreground))
        .child(list)
        .children(card)
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_scroll(|_, _, cx| cx.stop_propagation());
    div()
        .absolute()
        .left_0()
        .top(relative(1.))
        .child(deferred(anchored().snap_to_window_with_margin(px_space(Space::S)).child(body)).with_priority(9))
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
/// focus it shows the file's name, cut from the start; a click on it edits the whole path. A folder field shows
/// the whole path, or faint the folder used while it is empty.
fn file(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(state) = row.state.clone() else { return field(false).into_any_element() };
    let is_focused = focused(&state, window, cx);
    let (key, act) = (row.key, row.actions.act.clone());
    let edit = act.clone();
    let path = text_of(row.value);
    let text = if let (true, WidgetState::Input(state)) = (is_focused, &state) {
        rem_input(state, TypeRole::Value).into_any_element()
    } else if let (true, WidgetState::Area(state)) = (is_focused, &state) {
        div().h(rem_size(Size::NodeControl)).child(rem_line(state, TypeRole::Value)).into_any_element()
    } else {
        let name = match row.kind {
            WidgetKind::Folder { usual } if path.is_empty() => file_name(usual).text_color(theme::color(ColorRole::Faint)),
            WidgetKind::Folder { .. } => file_name(&path),
            _ if path.is_empty() => div().text_color(theme::color(ColorRole::Faint)).child("Choose a file"),
            _ => file_name(leaf(&path)),
        };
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
pub(super) fn chip(text: SharedString) -> Div {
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
/// small chip ("missing" instead when the file is not installed: the compact level paints the same), a caret. An open
/// slot that nothing fits says what it needs.
fn model_trigger(row: &RowCtx) -> AnyElement {
    let name = text_of(row.value);
    let (key, act) = (row.key, row.actions.act.clone());
    let label = if name.is_empty() {
        div().flex_1().min_w_0().truncate().text_color(theme::color(ColorRole::Faint)).child("Choose a model")
    } else if let Some(needs) = &row.row.needs {
        div().flex_1().min_w_0().truncate().text_color(theme::color(ColorRole::Muted)).child(needs.clone())
    } else {
        // A model that is not installed keeps its name, muted (the hover card has Download and Locate).
        let ink = if row.row.unavailable { ColorRole::Faint } else { ColorRole::Foreground };
        file_name(model_name(&name)).flex_1().text_color(theme::color(ink))
    };
    // "needs ..." says that the file is missing: the field's whole width names what it is.
    let note = match (&row.row.needs, row.row.unavailable) {
        (Some(_), _) => None,
        (None, true) => Some("missing".into()),
        (None, false) => row.row.badge.clone(),
    };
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
