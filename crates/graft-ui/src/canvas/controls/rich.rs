//! Node-row controls beyond the basic five, all rem-sized like the rem set: a prompt text area
//! with weight highlighting, a colour swatch with a hex field, file pick and drop, the mask
//! painter launch, a curve plot and the model trigger. They set values through the row's actions
//! or ask the canvas view for something (`RowAct`).

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Textarea, TextareaState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_registry::sidecar;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use super::text_field::{TextField, WeakField};
use super::rem::{field, rem_input, rem_line, text_like};
use super::{RowAct, chips, RowCtx, WidgetState, focused, id};
use crate::canvas::curve;
use crate::canvas::model::{Value, WidgetKind};
use crate::assets_tab::at_list;
use crate::canvas::{prompt, rows};
use crate::icons::{Icon, icon_rem};
use crate::pick_list::{Item, PickList};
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
    area_box(is_focused).h(rem_of(rows::prompt_field(text, width))).flex_none()
}

/// The box of such a field, whatever its height.
fn area_box(is_focused: bool) -> Div {
    let border = if is_focused { ColorRole::Accent } else { ColorRole::Border };
    div()
        .w_full()
        .rounded(rem_of(tk::canvas::NODE_CONTROL_RADIUS))
        .bg(theme::color(ColorRole::Field))
        .border_1()
        .border_color(theme::color(border))
        .overflow_hidden()
}

/// The kit's inset left and right of the text in an editable field several lines tall, whatever the zoom.
fn area_inset() -> Pixels {
    gpui_kit::component::Size::XSmall.input_px()
}

/// What the kit's editor keeps free on the right for the cursor, past its inset.
const CURSOR_ROOM: Pixels = px(10.0);

/// The height of a line of text in whole pixels, as the kit's editor draws it: lines at rest stand where it has them.
fn whole_line(row: &RowCtx, role: TypeRole) -> Pixels {
    px((tk::font(role).line_height * row.actions.zoom.get()).round())
}

/// The editable text of a field several lines tall. Its insets are those of [`area_rest`], so nothing moves when the
/// cursor goes in. A paste is an undo step of its own.
pub(super) fn area_input(row: &RowCtx, state: &Entity<TextareaState>, role: TypeRole) -> Textarea {
    let font = tk::font(role);
    let step = row.actions.step.clone();
    Textarea::new(state)
        .appearance(false)
        .bordered(false)
        .xsmall()
        .size_full()
        .px(Pixels::ZERO)
        .py(rem_space(Space::Xs))
        .font_family(font.family)
        .text_size(rem_of(font.size))
        .line_height(whole_line(row, role))
        .on_paste(move |_, _, _| {
            step.set(true);
            false
        })
}

/// Such a field without focus: its text, and a click puts the cursor where it lands. Where the text goes on below the
/// field, its last line fades and shows three dots. An empty field shows `hint`.
pub(super) fn area_rest(row: &RowCtx, frame: Div, name: &'static str, role: TypeRole, text: StyledText, hint: Option<&'static str>) -> AnyElement {
    let (key, act) = (row.key, row.actions.act.clone());
    let (layout, whole) = (text.layout().clone(), text.layout().clone());
    let words = text_of(row.value);
    let line = tk::font(role).line_height + tk::space(Space::Xs);
    let empty = hint.is_some();
    let more = canvas(
        move |at, _, _| (!empty && whole.bounds().bottom() > at.bottom()).then_some(at),
        |_, cut, window, _| {
            if let Some(at) = cut {
                paint_more(at, window);
            }
        },
    );
    frame
        .id(id(name, key))
        .relative()
        .pl(area_inset())
        .pr(area_inset() + CURSOR_ROOM)
        .py(rem_space(Space::Xs))
        .type_role_rem(role)
        .line_height(whole_line(row, role))
        .cursor_text()
        .children(hint.map(|h| div().text_color(theme::color(ColorRole::Faint)).child(h)))
        .child(match named_places(row, &text_of(row.value)) {
            places if places.is_empty() => text.into_any_element(),
            places => InteractiveText::new(id("named-text", key), text)
                .tooltip(move |at, window, cx| {
                    let told = places.iter().find(|p| p.0.contains(&at))?.1.clone();
                    Some(crate::popup::tooltip(told, window, cx))
                })
                .into_any_element(),
        })
        .child(more.absolute().left_0().bottom_0().w_full().h(rem_of(line)))
        .on_click(move |e, window, cx| {
            let at = if empty { 0 } else { cursor_at(&layout, &words, e.position()) };
            act(RowAct::EditText(key, at, e.click_count() > 1), window, cx);
        })
        .into_any_element()
}

/// The place in `text`, laid out as `layout`, where a click at `at` puts the cursor: between the two characters it is
/// nearest to.
pub(super) fn cursor_at(layout: &gpui_kit::TextLayout, text: &str, at: Point<Pixels>) -> usize {
    let near = match layout.index_for_position(at) {
        Ok(i) => i,
        Err(i) => return i,
    };
    let Some(next) = text.get(near..).and_then(|t| t.chars().next()).map(|c| near + c.len_utf8()) else { return near };
    match (layout.position_for_index(near), layout.position_for_index(next)) {
        (Some(a), Some(b)) if a.y == b.y && at.x > (a.x + b.x) / 2.0 => next,
        _ => near,
    }
}

/// The fade over a cut text's last line, and its three dots.
fn paint_more(at: Bounds<Pixels>, window: &mut Window) {
    let field = theme::color(ColorRole::Field);
    window.paint_quad(fill(at, linear_gradient(180.0, linear_color_stop(field.opacity(0.0), 0.0), linear_color_stop(field, 0.8))));
    let dot = at.size.height * 0.15;
    let y = at.bottom() - dot * 2.0;
    for i in 1..=3 {
        let dots = Bounds { origin: point(at.right() - dot * 2.0 * (i as f32 + 0.5), y), size: size(dot, dot) };
        window.paint_quad(fill(dots, theme::color(ColorRole::Muted)).corner_radii(dot / 2.0));
    }
}

/// What the names of assets do in a field that is written in: they are coloured, and the list opens at an "@" (or at
/// what else a prompt completes). Returns the list to draw.
pub(super) fn names_in(row: &RowCtx, field: &TextField, window: &Window, cx: &mut App) -> Vec<AnyElement> {
    let text = field.text(cx);
    if row.row.names {
        let marks = prompt::name_highlights(&text, &row.actions.prompt.names(), &row.row.wrong_names());
        field.decorate(marks, cx);
    }
    let tip = tip_in(row, field, &text, window, cx);
    let list = field.is_focused(window, cx).then(|| completion_popup(row, field, &text, cx)).flatten();
    tip.into_iter().chain(list).collect()
}

/// Where the names with a chip stand in `text`, each with what it says.
fn named_places(row: &RowCtx, text: &str) -> Vec<(std::ops::Range<usize>, SharedString)> {
    let Some(named) = &row.row.named else { return Vec::new() };
    let uses = graft_types::asset_names::find_names(text, &row.actions.prompt.names());
    let of = |m: graft_types::asset_names::NameUse| Some((m.range, chips::tip(named.chips.iter().find(|c| c.name.as_ref() == m.name)?).into()));
    uses.into_iter().filter(|m| !m.escaped).filter_map(of).collect()
}

/// What the name under the pointer says, over a field that is written in. It takes no press.
fn tip_in(row: &RowCtx, field: &TextField, text: &str, window: &Window, cx: &App) -> Option<AnyElement> {
    let places = named_places(row, text);
    if places.is_empty() {
        return None;
    }
    let ranges: Vec<_> = places.iter().map(|p| p.0.clone()).collect();
    let now = field.over(ranges.iter().cloned(), window.mouse_position(), cx);
    let (view, field) = (window.current_view(), field.clone());
    let sheet = div().id(("name-tip", now.map_or(0, |n| n + 1))).absolute().inset_0();
    let sheet = sheet.on_mouse_move(move |e, _, cx| {
        if field.over(ranges.iter().cloned(), e.position, cx) != now {
            cx.notify(view);
        }
    });
    let told = now.map(|n| places[n].1.clone());
    Some(sheet.when_some(told, |s, told| s.tooltip(move |window, cx| crate::popup::tooltip(told.clone(), window, cx))).into_any_element())
}

/// A plain text several lines tall: no weights and no token count.
pub(super) fn text_area(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else { return div().into_any_element() };
    let text = text_of(row.value);
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    let frame = area_frame(&text, row.width, is_focused);
    if is_focused {
        let list = names_in(row, &TextField::Area(state.clone()), window, cx);
        return frame.child(area_input(row, &state, tk::canvas::NODE_LABEL_TYPE)).children(list).into_any_element();
    }
    let names = row.actions.prompt.names();
    let marks = if row.row.names { prompt::name_highlights(&text, &names, &row.row.wrong_names()) } else { Vec::new() };
    area_rest(row, frame, "prompt", tk::canvas::NODE_LABEL_TYPE, StyledText::new(text).with_highlights(marks), None)
}

/// The multi-line prompt field: the editable text area while it holds focus, the highlighted text
/// otherwise (a click on it puts the cursor in).
fn prompt_area(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else { return div().into_any_element() };
    let text = text_of(row.value);
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    prompt_body(row, area_frame(&text, row.width, is_focused), state, is_focused, window, cx)
}

/// The same field as tall as the larger editor gives it.
pub(crate) fn large_prompt(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else { return div().into_any_element() };
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    let frame = area_box(is_focused).flex_1().min_h_0();
    prompt_body(row, frame, state, is_focused, window, cx)
}

fn prompt_body(row: &RowCtx, frame: Div, state: Entity<TextareaState>, is_focused: bool, window: &Window, cx: &mut App) -> AnyElement {
    let text = text_of(row.value);
    let names = row.actions.prompt.names();
    if is_focused {
        let popup = names_in(row, &TextField::Area(state.clone()), window, cx);
        let edit = state.clone();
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
                    let Some((replace, with, select)) = prompt::reweight(&text, s.selected_range(), up, &names) else { return };
                    s.set_selected_range(replace, cx);
                    s.replace(with, window, cx);
                    s.set_selected_range(select, cx);
                });
            })
            .child(area_input(row, &state, tk::canvas::NODE_LABEL_TYPE))
            .children(popup)
            .into_any_element();
    }
    let hint = text.is_empty().then_some("Type a prompt");
    area_rest(row, frame, "prompt", tk::canvas::NODE_LABEL_TYPE, StyledText::new(text.clone()).with_highlights(prompt::highlights(&text, &names, &row.row.wrong_names())), hint)
}

/// What the caption line of a prompt says while it is edited: a mistake in its weights, and its length in tokens.
pub fn prompt_notes(row: &RowCtx, window: &Window, cx: &App) -> Option<AnyElement> {
    let (WidgetKind::Prompt, Some(WidgetState::Area(state))) = (row.kind, &row.state) else { return None };
    if !focused(&WidgetState::Area(state.clone()), window, cx) {
        return None;
    }
    let live = state.read(cx).value();
    let counted = !row.row.port.name.as_str().starts_with("t5");
    let hint = prompt::syntax_hint(&live);
    let count = counted.then(|| prompt::clip_token_count(&live)).filter(|n| *n > 0);
    if hint.is_none() && count.is_none() {
        return None;
    }
    let ink = |warn: bool| theme::color(if warn { ColorRole::Warn } else { ColorRole::Muted });
    let count = count.map(|n| {
        let over = n > prompt::CLIP_CHUNK;
        let text = if over { format!("{n} tokens, {} chunks of {}", n.div_ceil(prompt::CLIP_CHUNK), prompt::CLIP_CHUNK) } else { format!("{n} / {}", prompt::CLIP_CHUNK) };
        div().flex_none().text_color(ink(false)).child(text)
    });
    let hint = hint.map(|h| div().min_w_0().truncate().text_color(ink(true)).child(h));
    Some(div().debug_selector(|| "prompt-notes".into()).min_w_0().flex().gap(rem_space(Space::Xs)).type_role_rem(TypeRole::UiSmall).children(hint).children(count).into_any_element())
}

/// The best matches a completion lists.
const COMPLETE_LIMIT: usize = 500;
/// Trigger words shown on the preview card.
const CARD_WORDS: usize = 8;

/// The completion list of the focused prompt field (one at a time in the app): what it completes,
/// the matching candidates and the shared list that shows them. Keys reach it before the text area's own
/// bindings (a keystroke interceptor), so Tab, Enter, the arrows, Page Up and Down and Escape work the list while it
/// shows (Enter only for an explicit `@`, `embedding:`, `__` or `<lora:`).
struct Open {
    area: WeakField,
    area_id: EntityId,
    completion: prompt::Completion,
    items: Vec<prompt::Candidate>,
    /// The assets of an "@", instead of `items`, and the library they were found in.
    found: at_list::Found,
    library: u64,
    list: Entity<PickList>,
    sources: Rc<prompt::Sources>,
    /// See `RowActions::step`.
    step: Rc<std::cell::Cell<bool>>,
}

#[derive(Default)]
struct PromptPopup {
    open: Option<Open>,
    /// Escape closed the list of this field's completion starting at this byte offset.
    dismissed: Option<(EntityId, usize)>,
    /// The name a pick wrote last: it needs no list until another letter is written.
    written: Option<(EntityId, usize, String)>,
    /// The Right arrow asked for the files of a name, so the first of them is highlighted.
    files: bool,
    hooked: bool,
    /// What stands beside each file a list names, read off the window's thread when the list opens; no drawing asks the disk.
    notes: HashMap<PathBuf, Arc<sidecar::ModelInfo>>,
}

impl Global for PromptPopup {}

/// Inputs that never complete: lyrics and ABC scores are not prompts.
pub(crate) fn completes(port: &str) -> bool {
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

/// Updates the completion list for the focused field and returns it to draw (at the word being typed). The list of an
/// "@" is always there; the others are for prompts, while Preferences has them on.
fn completion_popup(row: &RowCtx, state: &TextField, text: &str, cx: &mut App) -> Option<AnyElement> {
    hook(cx);
    let sources = row.actions.prompt.clone();
    let area_id = state.id();
    let sel = state.selection(cx);
    let others = matches!(row.kind, WidgetKind::Prompt) && sources.enabled() && completes(row.row.port.name.as_str());
    let wanted = |c: &prompt::Completion| if c.kind == prompt::Complete::Asset { row.row.names } else { others };
    let found = sel.is_empty().then(|| prompt::completion_at(text, sel.end)).flatten().filter(wanted);
    let g = cx.default_global::<PromptPopup>();
    // The "@" that Escape was pressed at is gone: the next one there is another word.
    if g.dismissed.is_some_and(|(id, at)| id == area_id && found.is_none() && !text.get(at..).is_some_and(|t| t.starts_with('@'))) && row.row.names {
        g.dismissed = None;
    }
    let Some(c) = found.filter(|c| g.dismissed != Some((area_id, c.replace.start))) else {
        if g.open.as_ref().is_some_and(|o| o.area_id == area_id) {
            g.open = None;
            sources.forget();
        }
        return None;
    };
    let same = g.open.take().filter(|o| o.area_id == area_id && o.completion.replace.start == c.replace.start && o.completion.kind == c.kind);
    if same.is_none() {
        sources.forget();
        g.dismissed = None;
    }
    if c.kind == prompt::Complete::Asset {
        return asset_popup(row, state, c, same, cx);
    }
    let items = matches(&c, &sources.candidates(c.kind));
    if items.is_empty() {
        return None;
    }
    let at = state.place(c.replace.start, cx);
    let list = match same {
        Some(open) => {
            let moved = open.list.read(cx).trigger() != at;
            let changed = !open.items.iter().map(|i| &i.name).eq(items.iter().map(|i| &i.name));
            if moved || changed {
                open.list.update(cx, |list, cx| {
                    list.set_trigger(at, cx);
                    if changed {
                        list.set_items(rows_of(&items), cx);
                    }
                });
            }
            open.list
        }
        None => {
            let list = PickList::beside_text(title_of(c.kind), rows_of(&items), at, cx, |pick, window, cx| match pick {
                Some(i) => {
                    if !accept(i, window, cx) {
                        cx.global_mut::<PromptPopup>().open = None;
                    }
                }
                None => dismiss(cx),
            });
            list.update(cx, |list, _| {
                list.set_note(title_of(c.kind));
                list.set_aside(|i, _, cx| {
                    let path = cx.try_global::<PromptPopup>()?.open.as_ref()?.items.get(i)?.path.clone()?;
                    Some(card(cx.global::<PromptPopup>().notes.get(&path)?))
                });
            });
            read_notes(sources.candidates(c.kind).iter().filter_map(|i| i.path.clone()).collect(), &list, cx);
            list
        }
    };
    let element = list.clone().into_any_element();
    cx.global_mut::<PromptPopup>().open = Some(Open { area: state.downgrade(), area_id, completion: c, items, found: Default::default(), library: 0, list, sources, step: row.actions.step.clone() });
    Some(element)
}

/// Reads what stands beside these files, as the LoRA picker does, and then draws the list again. What was read before
/// stays until then.
fn read_notes(paths: Vec<PathBuf>, list: &Entity<PickList>, cx: &mut App) {
    if paths.is_empty() {
        return;
    }
    let list = list.downgrade();
    cx.spawn(async move |cx| {
        let read = async move {
            let notes = sidecar::read_all(&paths);
            paths.into_iter().zip(notes).collect::<HashMap<_, _>>()
        };
        let notes = cx.background_executor().spawn(read).await;
        cx.update(|cx| {
            cx.default_global::<PromptPopup>().notes.extend(notes);
            list.update(cx, |_, cx| cx.notify()).ok();
        });
    })
    .detach();
}

/// The list of an "@": the assets, or the files of one behind "@mira.".
fn asset_popup(row: &RowCtx, field: &TextField, c: prompt::Completion, same: Option<Open>, cx: &mut App) -> Option<AnyElement> {
    let (area_id, at) = (field.id(), field.place(c.replace.start, cx));
    let library = at_list::serial(cx);
    let g = cx.default_global::<PromptPopup>();
    g.files &= c.query.contains('.');
    let asked = g.files;
    if g.written.as_ref().is_some_and(|(id, start, name)| (*id, *start) == (area_id, c.replace.start) && *name == c.query) {
        return None;
    }
    g.written = None;
    let open = match same {
        // Nothing was written since: the list only follows its place.
        Some(open) if open.library == library && open.completion == c => {
            open.list.update(cx, |list, cx| list.set_trigger(at, cx));
            open
        }
        same => {
            let found = at_list::find(&c.query, cx);
            if found.done() || (found.rows.is_empty() && !c.query.is_empty()) {
                return None;
            }
            let quiet = found.may_end_here() && !asked;
            let foot = at_list::foot(c.query.split('.').next().unwrap_or_default(), write_new(field, c.replace.start));
            let (list, before) = match same {
                Some(open) => (open.list, Some(open.found)),
                None => (asset_list(at, cx), None),
            };
            list.update(cx, |list, cx| {
                list.set_trigger(at, cx);
                list.set_quiet(quiet);
                list.set_note(found.note());
                list.set_foot(foot);
                if before.is_none_or(|b| !b.same(&found)) {
                    list.renew(found.items());
                }
                cx.notify();
            });
            let sources = row.actions.prompt.clone();
            Open { area: field.downgrade(), area_id, completion: c, items: Vec::new(), found, library, list, sources, step: row.actions.step.clone() }
        }
    };
    let element = open.list.clone().into_any_element();
    cx.global_mut::<PromptPopup>().open = Some(open);
    Some(element)
}

fn asset_list(at: Bounds<Pixels>, cx: &mut App) -> Entity<PickList> {
    let list = PickList::beside_text("Assets", Vec::new(), at, cx, |pick, window, cx| match pick {
        Some(i) => {
            if !accept(i, window, cx) {
                cx.global_mut::<PromptPopup>().open = None;
            }
        }
        None => dismiss(cx),
    });
    list.update(cx, |list, _| {
        list.set_empty(at_list::EMPTY);
        list.on_more(open_files);
    });
    list
}

/// The Right arrow on an asset: its name and a dot are written, and the list goes on with its files.
fn open_files(pick: usize, window: &mut Window, cx: &mut App) {
    let Some(open) = cx.try_global::<PromptPopup>().and_then(|g| g.open.as_ref()) else { return };
    let (Some(field), Some(asset)) = (open.area.upgrade(), open.found.rows.get(pick)) else { return };
    let (range, text) = (open.completion.replace.clone(), format!("{}.", asset.text()));
    if !current(open, &field, cx) {
        return;
    }
    cx.global_mut::<PromptPopup>().files = true;
    field.replace(range, text, window, cx);
}

/// Writes the name of an asset that was just made in place of the word at `start`, and goes back to the text.
fn write_new(field: &TextField, start: usize) -> impl Fn(&str, &mut Window, &mut App) + 'static {
    let field = field.downgrade();
    move |name, window, cx| {
        let Some(field) = field.upgrade() else { return };
        let text = field.text(cx);
        let Some(word) = text.get(start..).and_then(|t| t.strip_prefix('@')) else { return };
        let end = word.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(word.len());
        field.focus(window, cx);
        cx.default_global::<PromptPopup>().written = Some((field.id(), start, name.to_owned()));
        field.replace(start..start + 1 + end, format!("@{name}"), window, cx);
    }
}

fn rows_of(items: &[prompt::Candidate]) -> Vec<Item> {
    items.iter().map(|i| Item::new(i.name.clone())).collect()
}

fn title_of(kind: prompt::Complete) -> &'static str {
    match kind {
        prompt::Complete::Embedding => "Embeddings",
        prompt::Complete::Wildcard => "Wildcard banks",
        prompt::Complete::LoraTag => "LoRAs: inserts the tag and trigger words",
        prompt::Complete::LoraName => "LoRAs: Tab inserts the tag and trigger words",
        prompt::Complete::Asset => "Assets",
    }
}

/// Whether a completion list is open: Escape closes it before it leaves the field.
pub(crate) fn completing(cx: &App) -> bool {
    cx.try_global::<PromptPopup>().is_some_and(|g| g.open.is_some())
}

/// Whether that list lies at this place of the window.
pub(crate) fn list_covers(at: Point<Pixels>, cx: &App) -> bool {
    cx.try_global::<PromptPopup>().and_then(|g| g.open.as_ref()).is_some_and(|o| o.list.read(cx).covers(at))
}

/// Escape: this completion stays closed until another one starts.
fn dismiss(cx: &mut App) {
    let g = cx.global_mut::<PromptPopup>();
    if let Some(o) = g.open.take() {
        g.dismissed = Some((o.area_id, o.completion.replace.start));
        o.sources.forget();
        if let Some(field) = o.area.upgrade() {
            field.redraw(cx);
        }
    }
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
        // The keys that end a word of an input method are its own.
        if !area.is_focused(window, cx) || e.keystroke.modifiers.shift || area.composing(cx) {
            return;
        }
        // A plain word that starts a LoRA name takes only Tab (Enter still starts a new line).
        let enter = e.keystroke.key == "enter";
        if enter && open.completion.kind == prompt::Complete::LoraName {
            return;
        }
        // The text moved on since the list was drawn: the key is the field's.
        if (enter || e.keystroke.key == "tab") && !current(open, &area, cx) {
            return;
        }
        let list = open.list.clone();
        if list.update(cx, |list, cx| list.key(&e.keystroke, window, cx)) {
            cx.stop_propagation();
        }
    })
    .detach();
}

/// Whether the text still asks for the completion the list was drawn for.
fn current(open: &Open, area: &TextField, cx: &App) -> bool {
    let sel = area.selection(cx);
    sel.is_empty() && prompt::completion_at(&area.text(cx), sel.end).as_ref() == Some(&open.completion)
}

/// Puts candidate `pick` in place of what was typed, as one edit of the field (one undo step). False when the
/// text moved on since the list was drawn.
fn accept(pick: usize, window: &mut Window, cx: &mut App) -> bool {
    let Some(open) = cx.try_global::<PromptPopup>().and_then(|g| g.open.as_ref()) else { return false };
    let Some(area) = open.area.upgrade() else { return false };
    let item = match open.found.rows.get(pick) {
        Some(asset) => Some(prompt::Candidate { name: asset.text(), path: None }),
        None => open.items.get(pick).cloned(),
    };
    let Some(item) = item else { return false };
    let (c, step) = (open.completion.clone(), open.step.clone());
    if !current(open, &area, cx) {
        return false;
    }
    let text = area.text(cx);
    let lora = matches!(c.kind, prompt::Complete::LoraTag | prompt::Complete::LoraName);
    let words = item.path.as_deref().filter(|_| lora).map(|p| sidecar::read_cached(p).trigger_words()).unwrap_or_default();
    let insert = prompt::insertion(&c, &item.name, &words, &text);
    let g = cx.global_mut::<PromptPopup>();
    if let Some(o) = g.open.take() {
        o.sources.forget();
    }
    if c.kind == prompt::Complete::Asset {
        g.written = Some((area.id(), c.replace.start, insert[1..].to_owned()));
    }
    step.set(true);
    area.replace(c.replace, insert, window, cx);
    true
}

/// The card of the highlighted LoRA or embedding: its preview image, base model and trigger words.
fn card(info: &sidecar::ModelInfo) -> AnyElement {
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
        .debug_selector(|| "completion-card".into())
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
        .on_click({
            let act = act.clone();
            move |_, window, cx| act(RowAct::PickFile(key), window, cx)
        });
    // A folder is no file of an asset.
    let assets = (!matches!(row.kind, WidgetKind::Folder { .. })).then(|| {
        div()
            .id(id("from-assets", key))
            .debug_selector(move || format!("from-assets-{}-{}", key.0, key.1))
            .role(Role::Button)
            .aria_label("From Assets…")
            .tooltip(|window, cx| crate::popup::tooltip("From Assets…", window, cx))
            .w(rem_size(Size::NodeStepButton))
            .h_full()
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .child(icon_rem(Icon::Assets, Size::IconSmall, ColorRole::Muted))
            .on_click(move |_, window, cx| act(RowAct::FromAssets(key), window, cx))
    });
    field(is_focused).child(div().flex_1().min_w_0().child(text)).children(assets).child(browse).into_any_element()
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
    let coming = row.row.coming;
    let lacks = if coming { ColorRole::Muted } else { ColorRole::Warn };
    let label = if name.is_empty() {
        div().flex_1().min_w_0().truncate().text_color(theme::color(ColorRole::Faint)).child("Choose a model")
    } else if let Some(waits) = row.row.waits() {
        div().flex_1().min_w_0().truncate().text_color(theme::color(lacks)).child(waits)
    } else {
        // A model that is not installed keeps its name (the hover card has Locate too).
        let ink = if row.row.unavailable { lacks } else { ColorRole::Foreground };
        file_name(model_name(&name)).flex_1().text_color(theme::color(ink))
    };
    // "needs ..." says that the file is missing: the field's whole width names what it is.
    let note = match (&row.row.needs, row.row.unavailable) {
        (Some(_), _) => None,
        (None, true) => Some(if coming { "on its way" } else { "missing" }.into()),
        (None, false) => row.row.badge.clone(),
    };
    let absent = !name.is_empty() && (row.row.needs.is_some() || row.row.unavailable);
    let sign = if coming { Icon::Download } else { Icon::Warning };
    let download = row.download.filter(|_| !coming).map(|n| {
        let act = act.clone();
        div()
            .id(id("model-download", key))
            .debug_selector(|| "model-download".into())
            .size(rem_size(Size::Icon))
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .rounded(rem_radius(Radius::Small))
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .role(Role::Button)
            .aria_label("Download this model")
            .child(icon_rem(Icon::Download, Size::IconSmall, ColorRole::Foreground))
            .tooltip(|window, cx| crate::tip::Tooltip::new("Download this model").build(window, cx))
            .on_click(move |_, window, cx| {
                cx.stop_propagation();
                act(RowAct::Download(key.0, n), window, cx);
            })
    });
    field(false)
        .id(id("model", key))
        .px(rem_space(Space::Xs))
        .gap(rem_space(Space::Xs))
        .cursor_pointer()
        .hover(|s| s.border_color(theme::color(ColorRole::BorderHover)))
        .type_role_rem(TypeRole::Value)
        .children(absent.then(|| icon_rem(sign, Size::IconSmall, lacks)))
        .child(label)
        .children(note.map(chip))
        .children(download)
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