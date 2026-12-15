//! The lyrics input (\`lyrics\` widget on a \`String\` port): section tags (\`[Verse]\`, \`[Chorus 2]\`) on their
//! own lines are highlighted and listed as an outline (a click puts the cursor on the tag), tags the music
//! models do not read or that share a line with words are warned about, an insert-section strip puts a
//! tag line at the cursor, and the character, line and estimated token counts are shown against the
//! model's limits. Line breaks are kept exactly; the text is edited like a prompt (one undo entry per visit).

use std::cell::Cell;
use std::ops::Range;

use gpui_kit::component::input::{Textarea, TextareaState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::{Key, RowAct, RowCtx, WidgetState, focused, id};
use crate::canvas::model::{Value, WidgetKind};
use crate::canvas::prompt;
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_size, rem_space};

/// Lines the field shows at least, and at most before it scrolls.
const MIN_LINES: usize = 6;
const MAX_LINES: usize = 40;

/// The section tags the insert strip offers, in song order.
pub const INSERT: [&str; 8] = [
    "Intro",
    "Verse",
    "Pre-Chorus",
    "Chorus",
    "Bridge",
    "Instrumental",
    "Solo",
    "Outro",
];

/// Section names the lyric models read (ACE-Step, YuE, MiniMax Music), normalised (see [\`normalise\`]).
const KNOWN: &[&str] = &[
    "intro",
    "verse",
    "pre chorus",
    "prechorus",
    "chorus",
    "post chorus",
    "hook",
    "refrain",
    "bridge",
    "breakdown",
    "break",
    "build",
    "build up",
    "buildup",
    "drop",
    "interlude",
    "instrumental",
    "inst",
    "solo",
    "guitar solo",
    "piano solo",
    "outro",
    "end",
    "fade out",
    "fadeout",
    "rap",
    "spoken",
    "spoken word",
    "transition",
    "choir",
    "ad lib",
    "silence",
];

thread_local! {
    /// The input whose bar shows the insert strip instead of the outline.
    static INSERTING: Cell<Option<Key>> = const { Cell::new(None) };
}

/// A section tag on its own line.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    /// The tag as written, without the brackets.
    pub name: String,
    /// Byte range of the tag (brackets included).
    pub range: Range<usize>,
    pub known: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Issue {
    pub range: Range<usize>,
    pub message: String,
}

/// What the check finds in a lyrics text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Analysis {
    pub sections: Vec<Section>,
    pub issues: Vec<Issue>,
    pub lines: usize,
    pub chars: usize,
    /// An estimate: no tokenizer runs in the app.
    pub tokens: usize,
    /// Tags that share a line with other text or another tag (byte ranges), drawn in the warning ink.
    pub misplaced: Vec<Range<usize>>,
}

/// A tag's section name, lower case, without its number, voice note or dashes: "Verse 2: male" → "verse".
pub fn normalise(tag: &str) -> String {
    let cut = tag.find([':', '(', '|']).map_or(tag, |i| &tag[..i]);
    let cut = cut.split(" - ").next().unwrap_or(cut);
    let words: Vec<String> = cut
        .split(|c: char| c.is_whitespace() || c == '-' || c == '_')
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect();
    let mut words = words;
    while words
        .last()
        .is_some_and(|w| w.chars().all(|c| c.is_ascii_digit()))
    {
        words.pop();
    }
    if let Some(last) = words.last_mut() {
        // "Verse1"
        let trimmed = last
            .trim_end_matches(|c: char| c.is_ascii_digit())
            .to_owned();
        if !trimmed.is_empty() {
            *last = trimmed;
        }
    }
    words.join(" ")
}

pub fn is_known(tag: &str) -> bool {
    KNOWN.contains(&normalise(tag).as_str())
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xac00..=0xd7af | 0xf900..=0xfaff)
}

/// A rough token count for BPE tokenizers: about one token per four letters of a word, one per CJK
/// character, one per punctuation mark and line break.
pub fn estimate_tokens(text: &str) -> usize {
    let (mut n, mut word) = (0usize, 0usize);
    let flush = |n: &mut usize, word: &mut usize| {
        if *word > 0 {
            *n += word.div_ceil(4);
            *word = 0;
        }
    };
    for c in text.chars() {
        if is_cjk(c) {
            flush(&mut n, &mut word);
            n += 1;
        } else if c.is_alphanumeric() || c == '\'' {
            word += 1;
        } else {
            flush(&mut n, &mut word);
            if c == '\n' || !c.is_whitespace() {
                n += 1;
            }
        }
    }
    flush(&mut n, &mut word);
    n
}

/// Section tags, misplaced and unknown tags, and the counts of \`text\`.
pub fn analyse(text: &str) -> Analysis {
    let mut a = Analysis {
        lines: if text.is_empty() {
            0
        } else {
            text.split('\n').count()
        },
        chars: text.chars().count(),
        tokens: estimate_tokens(text),
        ..Analysis::default()
    };
    let mut at = 0;
    for line in text.split('\n') {
        let start = at;
        at += line.len() + 1;
        // Every bracket pair on the line, and an opening bracket left unclosed.
        let mut tags = Vec::new();
        let mut from = 0;
        while let Some(open) = line[from..].find('[').map(|i| from + i) {
            match line[open..].find(']').map(|i| open + i) {
                Some(close) => {
                    tags.push(open..close + 1);
                    from = close + 1;
                }
                None => {
                    a.issues.push(Issue {
                        range: start + open..start + line.len(),
                        message: "\"[\" without \"]\"".into(),
                    });
                    break;
                }
            }
        }
        if tags.is_empty() {
            continue;
        }
        let alone = tags.len() == 1 && line.trim() == &line[tags[0].clone()];
        for r in tags {
            let inner = line[r.start + 1..r.end - 1].trim();
            let range = start + r.start..start + r.end;
            if alone {
                let known = is_known(inner);
                if inner.is_empty() {
                    a.issues.push(Issue {
                        range: range.clone(),
                        message: "empty section tag \"[]\"".into(),
                    });
                } else if !known {
                    a.issues.push(Issue {
                        range: range.clone(),
                        message: format!("unknown section tag [{inner}]"),
                    });
                }
                a.sections.push(Section {
                    name: inner.to_owned(),
                    range,
                    known,
                });
            } else {
                a.issues.push(Issue {
                    range: range.clone(),
                    message: format!("[{inner}] is not on its own line"),
                });
                a.misplaced.push(range);
            }
        }
    }
    a.issues.sort_by_key(|i| i.range.start);
    a
}

/// Ink for tags, warnings and plain text, as highlight runs over \`text\`.
fn highlights(a: &Analysis) -> Vec<(Range<usize>, HighlightStyle)> {
    let strong = Some(FontWeight(f32::from(
        tk::font(TypeRole::UiSmallStrong).weight,
    )));
    let mut out: Vec<(Range<usize>, HighlightStyle)> = a
        .sections
        .iter()
        .map(|s| {
            let ink = if s.known {
                ColorRole::Accent
            } else {
                ColorRole::Warn
            };
            (
                s.range.clone(),
                HighlightStyle {
                    color: Some(theme::color(ink)),
                    font_weight: strong,
                    ..HighlightStyle::default()
                },
            )
        })
        .chain(a.misplaced.iter().map(|r| {
            let underline = Some(UnderlineStyle {
                thickness: px(tk::size(Size::Hairline)),
                color: Some(theme::color(ColorRole::Warn)),
                wavy: true,
            });
            (
                r.clone(),
                HighlightStyle {
                    color: Some(theme::color(ColorRole::Warn)),
                    underline,
                    ..HighlightStyle::default()
                },
            )
        }))
        .collect();
    out.sort_by_key(|(r, _)| r.start);
    out
}

fn line() -> f32 {
    tk::font(tk::canvas::NODE_LABEL_TYPE).line_height
}

fn pad() -> f32 {
    tk::space(Space::Xs)
}

fn small_line() -> f32 {
    tk::font(TypeRole::UiSmall).line_height
}

/// Lines the field shows for \`text\` in a card \`node_width\` wide (wrapped like a prompt).
fn field_lines(text: &str, node_width: f32) -> usize {
    let inner = node_width - 2.0 * tk::space(Space::M) - 2.0 * pad();
    let per_line = (inner
        / (tk::font(tk::canvas::NODE_LABEL_TYPE).size * tk::canvas::PROSE_ADVANCE))
        .floor()
        .max(1.0) as usize;
    prompt::wrap(text, per_line)
        .len()
        .clamp(MIN_LINES, MAX_LINES)
}

fn field_height(text: &str, node_width: f32) -> f32 {
    field_lines(text, node_width) as f32 * line() + 2.0 * pad()
}

/// The control's height under its caption (graph units) for \`text\` in a card \`node_width\` wide.
pub fn height(text: &str, node_width: f32) -> f32 {
    let a = analyse(text);
    let issue = if a.issues.is_empty() {
        0.0
    } else {
        small_line() + pad()
    };
    tk::size(Size::NodeControl)
        + pad()
        + field_height(text, node_width)
        + pad()
        + issue
        + small_line()
}

fn text_of(value: &Value) -> SharedString {
    match value {
        Value::Text(t) => t.clone(),
        other => other.display(None),
    }
}

/// Put the cursor on \`range\` of the text and focus it.
fn select(state: &Entity<TextareaState>, range: Range<usize>, window: &mut Window, cx: &mut App) {
    state.update(cx, |s, cx| s.set_selected_range(range, cx));
    let handle = state.read(cx).focus_handle(cx);
    window.focus(&handle, cx);
}

/// Where a new tag line goes and what is inserted there: before the cursor's line when the text has
/// focus (a blank line takes the tag), else at the end after a blank line.
pub fn insertion(text: &str, cursor: Option<usize>, tag: &str) -> (usize, String) {
    let tag = format!("[{tag}]");
    match cursor {
        Some(at) => {
            let at = at.min(text.len());
            let start = text[..at].rfind('\n').map_or(0, |i| i + 1);
            let end = text[start..].find('\n').map_or(text.len(), |i| start + i);
            // A blank line takes the tag; else the tag goes on a new line above the cursor's line.
            if text[start..end].trim().is_empty() {
                (start, tag)
            } else {
                (start, tag + "\n")
            }
        }
        None => {
            let sep = if text.is_empty() || text.ends_with("\n\n") {
                ""
            } else if text.ends_with('\n') {
                "\n"
            } else {
                "\n\n"
            };
            (text.len(), format!("{sep}{tag}\n"))
        }
    }
}

fn insert(
    state: &Entity<TextareaState>,
    has_focus: bool,
    tag: &str,
    window: &mut Window,
    cx: &mut App,
) {
    let (text, cursor) = {
        let s = state.read(cx);
        (s.value(), has_focus.then(|| s.cursor()))
    };
    let (at, with) = insertion(&text, cursor, tag);
    state.update(cx, |s, cx| {
        s.set_selected_range(at..at, cx);
        s.insert(with, window, cx);
    });
    let handle = state.read(cx).focus_handle(cx);
    window.focus(&handle, cx);
}

fn chip(label: SharedString, ink: ColorRole) -> Div {
    div()
        .flex_none()
        .h(rem_size(Size::NodeControl))
        .flex()
        .items_center()
        .px(rem_space(Space::Xs))
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(ColorRole::Field))
        .hover(|s| s.bg(theme::color(ColorRole::BorderHover)))
        .cursor_pointer()
        .type_role_rem(TypeRole::UiSmallStrong)
        .text_color(theme::color(ink))
        .whitespace_nowrap()
        .child(label)
}

fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// "5 sections · 24 lines · 812 / 4,096 chars · ≈210 tokens", and whether a limit is passed.
pub fn counts(a: &Analysis, max_chars: Option<u32>, max_tokens: Option<u32>) -> (String, bool) {
    let plural = |n: usize, one: &str| format!("{n} {one}{}", if n == 1 { "" } else { "s" });
    let mut parts = vec![plural(a.sections.len(), "section"), plural(a.lines, "line")];
    let mut over = false;
    match max_chars {
        Some(m) => {
            over |= a.chars > m as usize;
            parts.push(format!(
                "{} / {} chars",
                thousands(a.chars),
                thousands(m as usize)
            ));
        }
        None => parts.push(format!("{} chars", thousands(a.chars))),
    }
    match max_tokens {
        Some(m) => {
            over |= a.tokens > m as usize;
            parts.push(format!(
                "≈{} / {} tokens",
                thousands(a.tokens),
                thousands(m as usize)
            ));
        }
        None => parts.push(format!("≈{} tokens", thousands(a.tokens))),
    }
    (parts.join(" · "), over)
}

pub fn control(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Area(state)) = row.state.clone() else {
        return div().into_any_element();
    };
    let WidgetKind::Lyrics {
        max_chars,
        max_tokens,
    } = row.kind
    else {
        return div().into_any_element();
    };
    let key = row.key;
    let is_focused = focused(&WidgetState::Area(state.clone()), window, cx);
    // While typing, the live text (the model catches up a frame later).
    let text = if is_focused {
        state.read(cx).value()
    } else {
        text_of(row.value)
    };
    let a = analyse(&text);
    let inserting = INSERTING.with(|i| i.get() == Some(key));

    // The bar: the outline (a click selects the tag), or the insert strip; the toggle at the right.
    let strip: Vec<AnyElement> = if inserting {
        INSERT
            .iter()
            .enumerate()
            .map(|(i, tag)| {
                let st = state.clone();
                chip((*tag).into(), ColorRole::Foreground)
                    .id(ElementId::NamedInteger(
                        "lyrics-insert".into(),
                        (u64::from(key.0) << 24) | (u64::from(key.1) << 8) | i as u64,
                    ))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_click(move |_, window, cx| {
                        insert(&st, is_focused, tag, window, cx);
                        INSERTING.with(|i| i.set(None));
                        cx.stop_propagation();
                    })
                    .into_any_element()
            })
            .collect()
    } else if a.sections.is_empty() {
        vec![
            div()
                .type_role_rem(TypeRole::UiSmall)
                .text_color(theme::color(ColorRole::Faint))
                .child("No sections yet")
                .into_any_element(),
        ]
    } else {
        a.sections
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let (st, range) = (state.clone(), s.range.clone());
                chip(
                    s.name.clone().into(),
                    if s.known {
                        ColorRole::Accent
                    } else {
                        ColorRole::Warn
                    },
                )
                .id(ElementId::NamedInteger(
                    "lyrics-section".into(),
                    (u64::from(key.0) << 24) | (u64::from(key.1) << 8) | (i as u64 & 0xff),
                ))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(move |_, window, cx| {
                    select(&st, range.clone(), window, cx);
                    cx.stop_propagation();
                })
                .into_any_element()
            })
            .collect()
    };
    let toggle = div()
        .id(id("lyrics-add", key))
        .flex_none()
        .size(rem_size(Size::NodeControl))
        .flex()
        .items_center()
        .justify_center()
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(if inserting {
            ColorRole::Accent
        } else {
            ColorRole::Field
        }))
        .hover(|s| s.bg(theme::color(ColorRole::BorderHover)))
        .cursor_pointer()
        .child(icon_rem(
            if inserting { Icon::Close } else { Icon::Plus },
            Size::IconSmall,
            if inserting {
                ColorRole::OnAccent
            } else {
                ColorRole::Foreground
            },
        ))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_click(move |_, window, cx| {
            INSERTING.with(|i| i.set(if inserting { None } else { Some(key) }));
            window.refresh();
            cx.stop_propagation();
        });
    let bar = div()
        .w_full()
        .h(rem_size(Size::NodeControl))
        .flex_none()
        .flex()
        .items_center()
        .gap(rem_space(Space::Xs))
        .child(
            div()
                .id(id("lyrics-strip", key))
                .flex_1()
                .min_w_0()
                .h_full()
                .flex()
                .items_center()
                .gap(rem_space(Space::Xxs))
                .overflow_x_scroll()
                .children(strip),
        )
        .child(toggle);

    // The text: the editable area while focused, the highlighted text otherwise.
    let font = tk::font(tk::canvas::NODE_LABEL_TYPE);
    let frame = div()
        .w_full()
        .h(rem_of(field_height(&text_of(row.value), row.width)))
        .flex_none()
        .rounded(rem_of(tk::canvas::NODE_CONTROL_RADIUS))
        .bg(theme::color(ColorRole::Field))
        .border_1()
        .border_color(theme::color(if is_focused {
            ColorRole::Accent
        } else {
            ColorRole::Border
        }))
        .overflow_hidden();
    let field = if is_focused {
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
        let body = if text.is_empty() {
            div()
                .text_color(theme::color(ColorRole::Faint))
                .child("Type or paste lyrics; [Verse], [Chorus] on their own lines")
                .into_any_element()
        } else {
            StyledText::new(text.clone())
                .with_highlights(highlights(&a))
                .into_any_element()
        };
        frame
            .id(id("lyrics-text", key))
            .px(rem_space(Space::Xs))
            .py(rem_space(Space::Xs))
            .type_role_rem(tk::canvas::NODE_LABEL_TYPE)
            .cursor_text()
            .child(body)
            .on_click(move |_, window, cx| act(RowAct::EditPrompt(key), window, cx))
            .into_any_element()
    };

    // The first warning (a click selects its text), then the counts.
    let issue = a.issues.first().map(|i| {
        let (range, st) = (i.range.clone(), state.clone());
        let more = a.issues.len() - 1;
        let message = if more > 0 {
            format!("{} (+{more} more)", i.message)
        } else {
            i.message.clone()
        };
        div()
            .id(id("lyrics-issue", key))
            .w_full()
            .h(rem_of(small_line()))
            .flex_none()
            .truncate()
            .cursor_pointer()
            .type_role_rem(TypeRole::UiSmall)
            .text_color(theme::color(ColorRole::Warn))
            .child(message)
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_click(move |_, window, cx| select(&st, range.clone(), window, cx))
    });
    let (count, over) = counts(&a, *max_chars, *max_tokens);
    let count = div()
        .w_full()
        .h(rem_of(small_line()))
        .flex_none()
        .truncate()
        .type_role_rem(TypeRole::UiSmall)
        .text_color(theme::color(if over {
            ColorRole::Warn
        } else {
            ColorRole::Faint
        }))
        .when(over, |d| {
            d.font_weight(FontWeight(f32::from(
                tk::font(TypeRole::UiSmallStrong).weight,
            )))
        })
        .child(count);

    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(rem_space(Space::Xs))
        .child(bar)
        .child(field)
        .children(issue)
        .child(count)
        .into_any_element()
}
