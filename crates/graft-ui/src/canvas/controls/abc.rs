//! The ABC score input (`abc_score` widget on a `String` port): the lead sheet drawn from the text as
//! it is typed, the text itself (edited like a prompt: one undo entry per visit), a sine audition from
//! the cursor's bar, and the structure check's first problem. A click on a note puts the cursor on its
//! text; the note under the cursor is marked on the sheet.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use gpui_kit::component::input::Textarea;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::{Key, RowAct, RowCtx, WidgetState, focused, id};
use crate::canvas::model::Value;
use crate::icons::{Icon, icon_rem};
use crate::media::still::abc::{self, Audition, score};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_size, rem_space};

/// The tallest the sheet gets in a card before it scrolls (design px).
const MAX_SHEET: f32 = 40.0 * score::S;
/// Source lines shown before the text scrolls.
const MAX_SOURCE_LINES: usize = 8;
/// Parsed texts kept (several ABC inputs on a canvas).
const CACHE: usize = 8;

type Parsed = (Rc<score::Score>, Rc<score::Sheet>);

thread_local! {
    static PARSED: RefCell<Vec<(SharedString, f32, Parsed)>> = const { RefCell::new(Vec::new()) };
    /// The audition playing, and the input it belongs to.
    static PLAYING: RefCell<Option<(Key, Audition)>> = const { RefCell::new(None) };
}

/// Width of the control: the card less its row insets.
fn inner(node_width: f32) -> f32 {
    node_width - 2.0 * tk::space(Space::M)
}

fn parsed(text: &SharedString, width: f32) -> Parsed {
    PARSED.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(i) = c
            .iter()
            .position(|(t, w, _)| t == text && (*w - width).abs() < 0.5)
        {
            let hit = c.remove(i);
            let out = hit.2.clone();
            c.push(hit);
            return out;
        }
        let score = Rc::new(abc::parse(text));
        let sheet = Rc::new(score::layout(&score, width));
        if c.len() >= CACHE {
            c.remove(0);
        }
        c.push((text.clone(), width, (score.clone(), sheet.clone())));
        (score, sheet)
    })
}

fn mono_line() -> f32 {
    tk::font(TypeRole::Value).line_height
}

fn pad() -> f32 {
    tk::space(Space::Xs)
}

fn source_height(text: &str) -> f32 {
    text.lines().count().clamp(1, MAX_SOURCE_LINES) as f32 * mono_line() + 2.0 * pad()
}

fn bar_height() -> f32 {
    tk::size(Size::NodeControl)
}

fn issue_height(score: &score::Score) -> f32 {
    if score.issues.is_empty() {
        0.0
    } else {
        tk::font(TypeRole::UiSmall).line_height + pad()
    }
}

/// The control's height under its caption (graph units) for `text` in a card `node_width` wide.
pub fn height(text: &SharedString, node_width: f32) -> f32 {
    let (score, sheet) = parsed(text, inner(node_width));
    bar_height()
        + pad()
        + sheet.height.min(MAX_SHEET)
        + pad()
        + issue_height(&score)
        + source_height(text)
}

/// The height a new node's ABC input gets (no text yet).
pub fn empty_height(node_width: f32) -> f32 {
    height(&SharedString::default(), node_width)
}

fn text_of(value: &Value) -> SharedString {
    match value {
        Value::Text(t) => t.clone(),
        other => other.display(None),
    }
}

/// Start (or stop) the audition of `key`'s score, from the bar of event `from`.
fn toggle(key: Key, score: &score::Score, from: Option<u32>) -> Option<String> {
    PLAYING.with(|p| {
        let mut p = p.borrow_mut();
        if p.as_ref().is_some_and(|(k, _)| *k == key) {
            *p = None;
            return None;
        }
        match Audition::start(score, from) {
            Ok(a) => {
                *p = Some((key, a));
                None
            }
            Err(e) => {
                *p = None;
                Some(e)
            }
        }
    })
}

/// The notes of `key` sounding now (and keep frames coming while they do).
fn sounding(key: Key, window: &mut Window) -> Option<Vec<u32>> {
    PLAYING.with(|p| {
        let mut p = p.borrow_mut();
        let (k, a) = p.as_ref()?;
        if a.done() {
            *p = None;
            return None;
        }
        (*k == key).then(|| {
            window.request_animation_frame();
            a.sounding()
        })
    })
}

/// Put the cursor on `range` of the text and focus it.
fn select(
    state: &Entity<gpui_kit::component::input::TextareaState>,
    range: std::ops::Range<usize>,
    window: &mut Window,
    cx: &mut App,
) {
    state.update(cx, |s, cx| s.set_selected_range(range, cx));
    let handle = state.read(cx).focus_handle(cx);
    window.focus(&handle, cx);
}

pub fn control(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else {
        return div().into_any_element();
    };
    let key = row.key;
    let text = text_of(row.value);
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    let (score, sheet) = parsed(&text, inner(row.width));
    let cursor = is_focused
        .then(|| score.event_at_offset(state.read(cx).cursor()))
        .flatten();
    let playing = sounding(key, window);
    let mut marks: Vec<(u32, Hsla)> = cursor
        .map(|id| (id, abc::mark_selected()))
        .into_iter()
        .collect();
    marks.extend(
        playing
            .iter()
            .flatten()
            .map(|id| (*id, abc::mark_sounding())),
    );

    // Audition and summary.
    let errors = score.errors();
    let status = (!score.issues.is_empty()).then(|| {
        let (n, role) = if errors > 0 {
            (errors, ColorRole::Error)
        } else {
            (score.issues.len(), ColorRole::Warn)
        };
        let noun = if errors > 0 { "problem" } else { "warning" };
        div()
            .flex_none()
            .type_role_rem(TypeRole::UiSmallStrong)
            .text_color(theme::color(role))
            .child(format!("{n} {noun}{}", if n == 1 { "" } else { "s" }))
    });
    let play_score = score.clone();
    let side = rem_size(Size::NodeControl);
    let (glyph, glyph_ink) = if playing.is_some() {
        (Icon::Stop, ColorRole::OnAccent)
    } else {
        (Icon::Play, ColorRole::Foreground)
    };
    let bar = div()
        .w_full()
        .h(rem_of(bar_height()))
        .flex_none()
        .flex()
        .items_center()
        .gap(rem_space(Space::Xs))
        .child(
            div()
                .id(id("abc-play", key))
                .flex_none()
                .size(side)
                .flex()
                .items_center()
                .justify_center()
                .rounded(rem_radius(Radius::Small))
                .bg(theme::color(if playing.is_some() {
                    ColorRole::Accent
                } else {
                    ColorRole::Field
                }))
                .hover(|s| s.bg(theme::color(ColorRole::BorderHover)))
                .cursor_pointer()
                .child(icon_rem(glyph, Size::IconSmall, glyph_ink))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(move |_, window, cx| {
                    if let Some(e) = toggle(key, &play_score, cursor) {
                        tracing::warn!("ABC audition: {e}");
                    }
                    window.refresh();
                    cx.stop_propagation();
                }),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .type_role_rem(TypeRole::UiSmall)
                .text_color(theme::color(ColorRole::Muted))
                .child(score.summary()),
        )
        .children(status);

    // The sheet: a press selects the note's text.
    let bounds: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
    let (hit_sheet, hit_bounds, hit_score, hit_state) =
        (sheet.clone(), bounds.clone(), score.clone(), state.clone());
    let sheet_view = div()
        .id(id("abc-sheet", key))
        .w_full()
        .h(rem_of(sheet.height.min(MAX_SHEET)))
        .flex_none()
        .overflow_y_scroll()
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(ColorRole::Surface))
        .child(
            div()
                .w_full()
                .h(rem_of(sheet.height))
                .child(abc::sheet_canvas(sheet.clone(), marks, None, bounds)),
        )
        .on_mouse_down(MouseButton::Left, move |e, window, cx| {
            if let Some(ev) = abc::hit(&hit_sheet, hit_bounds.get(), e.position)
                .and_then(|id| hit_score.event(id))
            {
                select(&hit_state, ev.src.clone(), window, cx);
            }
            cx.stop_propagation();
        });

    // The first problem; a click selects its text.
    let issue = score.issues.first().map(|i| {
        let (range, st) = (i.src.clone(), state.clone());
        div()
            .id(id("abc-issue", key))
            .w_full()
            .h(rem_of(tk::font(TypeRole::UiSmall).line_height))
            .flex_none()
            .flex()
            .items_center()
            .truncate()
            .cursor_pointer()
            .type_role_rem(TypeRole::UiSmall)
            .text_color(theme::color(if i.error {
                ColorRole::Error
            } else {
                ColorRole::Warn
            }))
            .child(i.message.clone())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(move |_, window, cx| select(&st, range.clone(), window, cx))
    });

    // The text: the editable area while focused, the first lines otherwise.
    let font = tk::font(TypeRole::Value);
    let border = if is_focused {
        ColorRole::Accent
    } else {
        ColorRole::Border
    };
    let frame = div()
        .w_full()
        .h(rem_of(source_height(&text)))
        .flex_none()
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(ColorRole::Field))
        .border_1()
        .border_color(theme::color(border))
        .overflow_hidden();
    let source = if is_focused {
        frame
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
            .into_any_element()
    } else {
        let act = row.actions.act.clone();
        let body: AnyElement = if text.is_empty() {
            div()
                .text_color(theme::color(ColorRole::Faint))
                .child("Type or paste ABC")
                .into_any_element()
        } else {
            let shown: String = text
                .lines()
                .take(MAX_SOURCE_LINES)
                .collect::<Vec<_>>()
                .join("\n");
            div().whitespace_nowrap().child(shown).into_any_element()
        };
        frame
            .id(id("abc-source", key))
            .px(rem_space(Space::Xs))
            .py(rem_space(Space::Xs))
            .type_role_rem(TypeRole::Value)
            .cursor_text()
            .child(body)
            .on_click(move |_, window, cx| act(RowAct::EditPrompt(key), window, cx))
            .into_any_element()
    };

    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(rem_space(Space::Xs))
        .child(bar)
        .child(sheet_view)
        .children(issue)
        .child(source)
        .into_any_element()
}
