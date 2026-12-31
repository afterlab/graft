//! The structured music caption (\`structured_caption\` widget on a \`String\` port): a form of genre,
//! subgenre, BPM, key, scale, time signature, vocals, timbre, instruments, arrangement, mood, language and
//! duration whose value is the composed caption, one \`Label: value\` line per filled field in a fixed
//! order (key and scale share the \`Key:\` line, duration is in seconds). A caption written by hand reads
//! back into the fields (labels case-insensitive, a few aliases); lines the form does not know are kept
//! after its own. The composed text shows under the form as it will be sent.

use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};

use super::rem::{field, rem_input};
use super::{RowCtx, WidgetState, id};
use crate::canvas::model::Value;
use crate::theme::{self, StyledExt, rem_of, rem_radius, rem_size, rem_space};

/// The form's fields: label, placeholder.
pub const FIELDS: [(&str, &str); 13] = [
    ("Genre", "pop, synthwave"),
    ("Subgenre", "darkwave"),
    ("BPM", "120"),
    ("Key", "A"),
    ("Scale", "minor"),
    ("Time signature", "4/4"),
    ("Vocals", "female"),
    ("Timbre", "breathy, warm"),
    ("Instruments", "synth, drum machine, bass"),
    ("Arrangement", "quiet intro, big chorus"),
    ("Mood", "nostalgic"),
    ("Language", "English"),
    ("Duration", "30"),
];

const GENRE: usize = 0;
const BPM: usize = 2;
const KEY: usize = 3;
const SCALE: usize = 4;
const TIME: usize = 5;
const DURATION: usize = 12;

/// How the form lays out: field indices per row (cells share a row equally).
const ROWS: [&[usize]; 6] = [&[0, 1], &[2, 3, 4, 5], &[6, 7], &[8], &[9], &[10, 11, 12]];

/// Short labels for cells in a crowded row.
fn short(i: usize) -> &'static str {
    match i {
        TIME => "Time",
        DURATION => "Seconds",
        _ => FIELDS[i].0,
    }
}

const SCALES: &[&str] = &[
    "major",
    "minor",
    "natural minor",
    "harmonic minor",
    "melodic minor",
    "dorian",
    "phrygian",
    "lydian",
    "mixolydian",
    "locrian",
    "pentatonic",
    "major pentatonic",
    "minor pentatonic",
    "blues",
    "chromatic",
    "whole tone",
];

pub type Fields = [String; 13];

fn is_note(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some('A'..='G' | 'a'..='g'))
        && matches!(c.as_str(), "" | "#" | "b" | "♯" | "♭")
}

/// The field a caption line's label names (aliases included).
fn field_of(label: &str) -> Option<usize> {
    let l = label.trim().to_lowercase();
    let i = match l.as_str() {
        "genre" | "genres" | "style" => 0,
        "subgenre" | "sub-genre" | "sub genre" => 1,
        "bpm" | "tempo" => BPM,
        "key" | "keyscale" | "key scale" => KEY,
        "scale" | "mode" => SCALE,
        "time signature" | "time" | "meter" | "timesignature" => TIME,
        "vocals" | "vocal" | "voice" | "vocal gender" | "singer" => 6,
        "timbre" | "vocal timbre" => 7,
        "instruments" | "instrument" | "instrumentation" => 8,
        "arrangement" | "structure" => 9,
        "mood" | "moods" | "emotion" => 10,
        "language" | "lang" => 11,
        "duration" | "length" => DURATION,
        _ => return None,
    };
    Some(i)
}

/// The fields a caption names, and the lines that are not fields (kept as written).
pub fn parse(text: &str) -> (Fields, Vec<String>) {
    let mut f: Fields = Default::default();
    let mut extra = Vec::new();
    for line in text.lines() {
        let Some(i) = line
            .split_once(':')
            .and_then(|(l, v)| field_of(l).map(|i| (i, v.trim())))
            .filter(|(i, v)| f[*i].is_empty() && !(*i == KEY && v.is_empty()))
        else {
            if !line.trim().is_empty() {
                extra.push(line.to_owned());
            }
            continue;
        };
        let (i, v) = i;
        match i {
            KEY => {
                let (note, rest) = v
                    .split_once(char::is_whitespace)
                    .map_or((v, ""), |(a, b)| (a, b.trim()));
                if is_note(note) {
                    f[KEY] = note.to_owned();
                    if f[SCALE].is_empty() {
                        f[SCALE] = rest.to_owned();
                    }
                } else if f[SCALE].is_empty() {
                    f[SCALE] = v.to_owned();
                }
            }
            DURATION => {
                let n = v
                    .trim_end_matches("seconds")
                    .trim_end_matches("sec")
                    .trim_end_matches('s')
                    .trim();
                f[DURATION] = if n.parse::<f64>().is_ok() {
                    n.to_owned()
                } else {
                    v.to_owned()
                };
            }
            _ => f[i] = v.to_owned(),
        }
    }
    (f, extra)
}

/// The caption the fields make: one \`Label: value\` line per filled field, then \`extra\`.
pub fn compose(f: &Fields, extra: &[String]) -> String {
    let mut lines = Vec::new();
    for (i, (label, _)) in FIELDS.iter().enumerate() {
        let v = f[i].trim();
        match i {
            SCALE => {}
            KEY => {
                let key = [v, f[SCALE].trim()]
                    .iter()
                    .filter(|s| !s.is_empty())
                    .copied()
                    .collect::<Vec<_>>()
                    .join(" ");
                if !key.is_empty() {
                    lines.push(format!("Key: {key}"));
                }
            }
            _ if v.is_empty() => {}
            DURATION if v.parse::<f64>().is_ok() => lines.push(format!("Duration: {v} s")),
            _ => lines.push(format!("{label}: {v}")),
        }
    }
    lines.extend(extra.iter().cloned());
    lines.join("\n")
}

/// The first field that does not read as the music models expect it.
pub fn problem(f: &Fields) -> Option<String> {
    let bpm = f[BPM].trim();
    if !bpm.is_empty()
        && !bpm
            .parse::<f64>()
            .is_ok_and(|b| (20.0..=300.0).contains(&b))
    {
        return Some(format!("BPM \"{bpm}\" is not a tempo between 20 and 300"));
    }
    let key = f[KEY].trim();
    if !key.is_empty() && !is_note(key) {
        return Some(format!("key \"{key}\" is not a note name (C, F#, Bb)"));
    }
    let scale = f[SCALE].trim();
    if !scale.is_empty() && !SCALES.contains(&scale.to_lowercase().as_str()) {
        return Some(format!(
            "scale \"{scale}\" is not one the models know (major, minor, dorian …)"
        ));
    }
    let time = f[TIME].trim();
    let meter = time.split_once('/').is_some_and(|(a, b)| {
        a.trim().parse::<u8>().is_ok_and(|a| a > 0)
            && matches!(b.trim(), "1" | "2" | "4" | "8" | "16")
    });
    if !time.is_empty() && !meter {
        return Some(format!("time signature \"{time}\" is not like 4/4 or 6/8"));
    }
    let d = f[DURATION].trim();
    let mmss = d.split_once(':').is_some_and(|(m, s)| {
        m.parse::<u32>().is_ok() && s.len() == 2 && s.parse::<u8>().is_ok_and(|s| s < 60)
    });
    if !d.is_empty() && !mmss && !d.parse::<f64>().is_ok_and(|s| s > 0.0) {
        return Some(format!("duration \"{d}\" is not seconds or m:ss"));
    }
    if f.iter().all(|v| v.trim().is_empty()) {
        return None;
    }
    f[GENRE]
        .trim()
        .is_empty()
        .then(|| "no genre: the models lean on it most".to_owned())
}

/// The user changed a field (typed, pasted); setting the caption from code stays silent.
pub struct FormChanged;

/// The form's fields, one text input each, and the caption they were last loaded from.
pub struct Form {
    inputs: Vec<Entity<InputState>>,
    _changes: Vec<Subscription>,
    /// The text the fields were loaded from, and the fields it reads as: while the fields still hold
    /// those, the form's value is that text as written (a hand-written caption is not rewritten).
    base: SharedString,
    base_fields: Fields,
    extra: Vec<String>,
}

impl EventEmitter<FormChanged> for Form {}

impl Form {
    pub fn new(text: &SharedString, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let (fields, extra) = parse(text);
        let inputs = FIELDS
            .iter()
            .zip(&fields)
            .map(|((_, hint), v)| {
                cx.new(|cx| {
                    InputState::new(window, cx)
                        .placeholder(*hint)
                        .default_value(v.clone())
                })
            })
            .collect::<Vec<_>>();
        let _changes = inputs
            .iter()
            .map(|input| {
                cx.subscribe(input, |_, _, e: &InputEvent, cx| {
                    if matches!(e, InputEvent::Change) {
                        cx.emit(FormChanged);
                    }
                })
            })
            .collect();
        Self {
            inputs,
            _changes,
            base: text.clone(),
            base_fields: fields,
            extra,
        }
    }

    fn fields(&self, cx: &App) -> Fields {
        std::array::from_fn(|i| self.inputs[i].read(cx).value().to_string())
    }

    /// The caption the form holds now.
    pub fn text(&self, cx: &App) -> SharedString {
        let f = self.fields(cx);
        if f == self.base_fields {
            self.base.clone()
        } else {
            compose(&f, &self.extra).into()
        }
    }

    /// Load a caption (undo, redo, an edit from elsewhere).
    pub fn set_text(&mut self, text: &SharedString, window: &mut Window, cx: &mut Context<Self>) {
        let (fields, extra) = parse(text);
        for (input, v) in self.inputs.iter().zip(&fields) {
            if input.read(cx).value().as_ref() != v.as_str() {
                input.update(cx, |s, cx| s.set_value(v.clone(), window, cx));
            }
        }
        self.base = text.clone();
        self.base_fields = fields;
        self.extra = extra;
    }

    pub fn focused(&self, window: &Window, cx: &App) -> bool {
        self.inputs
            .iter()
            .any(|s| s.read(cx).focus_handle(cx).is_focused(window))
    }

    /// The field after (or before) the one with the cursor.
    pub fn beside(&self, back: bool, window: &Window, cx: &App) -> Option<FocusHandle> {
        let handles: Vec<FocusHandle> = self.inputs.iter().map(|s| s.read(cx).focus_handle(cx)).collect();
        let here = handles.iter().position(|h| h.is_focused(window))?;
        let next = if back { here.checked_sub(1)? } else { here + 1 };
        handles.get(next).cloned()
    }

    pub fn first_focus(&self, cx: &App) -> FocusHandle {
        self.inputs[0].read(cx).focus_handle(cx)
    }
}

fn label_line() -> f32 {
    tk::font(TypeRole::UiSmall).line_height
}

fn pad() -> f32 {
    tk::space(Space::Xs)
}

/// Lines of the composed preview.
fn preview_lines(text: &str) -> usize {
    text.lines().count().clamp(1, FIELDS.len() + 2)
}

/// The control's height under its caption (graph units) for the caption \`text\`.
pub fn height(text: &str, _node_width: f32) -> f32 {
    let (fields, _) = parse(text);
    let cell = label_line() + tk::size(Size::NodeControl);
    let form = ROWS.len() as f32 * (cell + pad()) - pad();
    let issue = if problem(&fields).is_some() {
        label_line() + pad()
    } else {
        0.0
    };
    form + pad() + preview_lines(text) as f32 * label_line() + 2.0 * pad() + issue
}

pub fn control(row: &RowCtx, window: &mut Window, cx: &mut App) -> AnyElement {
    let Some(WidgetState::Form(form)) = row.state.clone() else {
        return div().into_any_element();
    };
    let key = row.key;
    let inputs = form.read(cx).inputs.clone();
    let rows = ROWS.iter().map(|cells| {
        let crowded = cells.len() > 2;
        div()
            .w_full()
            .flex()
            .gap(rem_space(Space::Xs))
            .children(cells.iter().map(|&i| {
                let state = &inputs[i];
                let has_focus = state.read(cx).focus_handle(cx).is_focused(window);
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .h(rem_of(label_line()))
                            .truncate()
                            .type_role_rem(TypeRole::UiSmall)
                            .text_color(theme::color(if has_focus {
                                ColorRole::Foreground
                            } else {
                                ColorRole::Muted
                            }))
                            .child(if crowded { short(i) } else { FIELDS[i].0 }),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(rem_size(Size::NodeControl))
                            .flex_none()
                            .flex()
                            .child(
                                field(has_focus).child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .child(rem_input(state, TypeRole::Value)),
                                ),
                            ),
                    )
            }))
    });
    let text = match row.value {
        Value::Text(t) => t.clone(),
        other => other.display(None),
    };
    let (fields, _) = parse(&text);
    let issue = problem(&fields).map(|p| {
        div()
            .w_full()
            .h(rem_of(label_line()))
            .flex_none()
            .truncate()
            .type_role_rem(TypeRole::UiSmall)
            .text_color(theme::color(ColorRole::Warn))
            .child(p)
    });
    let preview = div()
        .id(id("caption-preview", key))
        .w_full()
        .h(rem_of(
            preview_lines(&text) as f32 * label_line() + 2.0 * pad(),
        ))
        .flex_none()
        .px(rem_space(Space::Xs))
        .py(rem_space(Space::Xs))
        .rounded(rem_radius(Radius::Small))
        .bg(theme::color(ColorRole::Surface))
        .overflow_hidden()
        .type_role_rem(TypeRole::UiSmall)
        .text_color(theme::color(if text.is_empty() {
            ColorRole::Faint
        } else {
            ColorRole::Muted
        }))
        .whitespace_nowrap()
        .child(if text.is_empty() {
            SharedString::from("The caption appears here as it will be sent")
        } else {
            text
        });
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(rem_space(Space::Xs))
        .children(rows)
        .child(preview)
        .children(issue)
        .into_any_element()
}
