//! Prompt text: weight highlighting and wrapping. `(word:1.2)` and `(word)` raise the weight,
//! `[word]` lowers it, `<tag:...>` is a tag, and nesting multiplies. The highlighted text is what
//! a prompt field shows while it is not being edited; the same wrap estimate sizes the field.

use gpui_kit::*;
use leaxer_tokens::{self as tk, ColorRole, TypeRole};
use std::ops::Range;

/// What a stretch of a prompt is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    /// Weight above 1.
    Up,
    /// Weight below 1.
    Down,
    /// An angle-bracket tag (`<lora:name:0.8>`).
    Tag,
}

/// The default weight one level of `(` `)` or `[` `]` applies.
const STEP: f32 = 1.1;

/// Matching bracket pairs: (open, close, weight), where `close` is the index after the bracket.
fn pairs(text: &str) -> Vec<(usize, usize, f32)> {
    let mut stack: Vec<(usize, char)> = Vec::new();
    let mut out = Vec::new();
    let mut escaped = false;
    for (i, c) in text.char_indices() {
        if std::mem::take(&mut escaped) {
            continue;
        }
        match c {
            '\\' => escaped = true,
            '(' | '[' | '<' => stack.push((i, c)),
            ')' | ']' | '>' => {
                let want = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '<',
                };
                if let Some(at) = stack.iter().rposition(|(_, o)| *o == want) {
                    let (open, kind) = stack.remove(at);
                    stack.truncate(at);
                    let inner = &text[open + 1..i];
                    let weight = match kind {
                        '(' => explicit(inner).unwrap_or(STEP),
                        '[' => 1.0 / STEP,
                        _ => 1.0,
                    };
                    out.push((open, i + 1, if kind == '<' { f32::NAN } else { weight }));
                }
            }
            _ => {}
        }
    }
    out
}

/// `1.2` in `word:1.2`.
fn explicit(inner: &str) -> Option<f32> {
    let (_, tail) = inner.rsplit_once(':')?;
    tail.trim().parse().ok().filter(|w: &f32| w.is_finite() && *w > 0.0)
}

/// Non-overlapping marked ranges of `text` (byte ranges, in order).
pub fn marks(text: &str) -> Vec<(Range<usize>, Mark)> {
    let pairs = pairs(text);
    let mut weight = vec![1.0f32; text.len()];
    let mut tag = vec![false; text.len()];
    for (open, close, w) in &pairs {
        if w.is_nan() {
            tag[*open..*close].iter_mut().for_each(|t| *t = true);
        } else {
            weight[*open..*close].iter_mut().for_each(|x| *x *= w);
        }
    }
    let mark_at = |i: usize| -> Option<Mark> {
        if tag[i] {
            Some(Mark::Tag)
        } else if weight[i] > 1.001 {
            Some(Mark::Up)
        } else if weight[i] < 0.999 {
            Some(Mark::Down)
        } else {
            None
        }
    };
    let mut out: Vec<(Range<usize>, Mark)> = Vec::new();
    for (i, c) in text.char_indices() {
        let Some(m) = mark_at(i) else { continue };
        match out.last_mut() {
            Some((r, last)) if *last == m && r.end == i => r.end = i + c.len_utf8(),
            _ => out.push((i..i + c.len_utf8(), m)),
        }
    }
    out
}

/// The ink of a mark.
pub fn mark_color(mark: Mark) -> Hsla {
    match mark {
        Mark::Up => crate::theme::color(tk::canvas::WEIGHT_UP),
        Mark::Down => crate::theme::color(tk::canvas::WEIGHT_DOWN),
        Mark::Tag => crate::theme::color(ColorRole::Label(5)),
    }
}

/// The text with its weight marks as highlights, to draw with `StyledText`.
pub fn highlights(text: &str) -> Vec<(Range<usize>, HighlightStyle)> {
    marks(text)
        .into_iter()
        .map(|(range, mark)| {
            let strong = matches!(mark, Mark::Up);
            let weight = strong.then(|| FontWeight(f32::from(tk::font(TypeRole::UiSmallStrong).weight)));
            (range, HighlightStyle { color: Some(mark_color(mark)), font_weight: weight, ..HighlightStyle::default() })
        })
        .collect()
}

/// The text broken into lines of at most `per_line` characters (words stay whole unless one is
/// longer than a line); paragraph breaks are kept.
pub fn wrap(text: &str, per_line: usize) -> Vec<String> {
    let per_line = per_line.max(1);
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        let mut used = 0;
        for word in paragraph.split_whitespace() {
            let mut word = word.to_owned();
            let mut w = word.chars().count();
            if used > 0 && used + 1 + w > per_line {
                lines.push(std::mem::take(&mut line));
                used = 0;
            }
            while w > per_line {
                let head: String = word.chars().take(per_line).collect();
                lines.push(head);
                word = word.chars().skip(per_line).collect();
                w -= per_line;
            }
            if used > 0 {
                line.push(' ');
                used += 1;
            }
            line.push_str(&word);
            used += w;
        }
        lines.push(line);
    }
    lines
}
