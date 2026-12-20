//! Size rules (contract §10): every height comes from tokens and file metadata, in design px, so the
//! canvas can ask `preferred_height(width)` without reading layout back.

use graft_tokens as tk;

use super::{
    item::{Full, Item, StillLayout},
    text::{self, MAX_LINES},
    value::ValueData,
};
use crate::media::kind::MediaKind;

pub fn line(role: tk::TypeRole) -> f32 {
    tk::font(role).line_height
}

pub fn pad() -> f32 {
    tk::space(tk::Space::Xs)
}

/// A tree or table row.
pub fn row_height() -> f32 {
    line(tk::TypeRole::Value) + tk::space(tk::Space::Xxs) * 2.0
}

pub fn caption_height() -> f32 {
    line(tk::TypeRole::UiSmall) + tk::space(tk::Space::Xxs) * 2.0
}

/// A picture of unknown size is shown square until the decoder reports it.
fn picture_height(item: &Item, layout: &StillLayout, width: f32) -> f32 {
    let aspect = item.dims().map_or(1.0, |(w, h)| w as f32 / h as f32);
    (width / aspect).min(layout.max_height)
}

/// The text card's lines as drawn at `width`: each logical line wraps at the value font's monospace
/// advance (the card wraps long lines), counted up to the rows the view shows before it scrolls.
fn text_height(item: &Item, layout: &StillLayout, width: f32) -> f32 {
    let cap = layout.view_rows();
    let (rows, more) = match &item.full {
        Full::Text(t) => {
            (rows_of(&t.lines, width, cap), t.more > 0)
        }
        _ => {
            let est = text::estimate_lines(item.bytes);
            (est.min(MAX_LINES), est > MAX_LINES)
        }
    };
    let shown = rows.clamp(1, cap);
    let footer = more;
    pad() * 2.0
        + shown as f32 * line(tk::TypeRole::Value)
        + if footer { caption_height() } else { 0.0 }
}

/// Rows of the value font `lines` take when they wrap at `width`, counted up to `cap`.
fn rows_of(lines: &[String], width: f32, cap: usize) -> usize {
    let per_line = chars_per_line(width - pad() * 2.0, tk::TypeRole::Value, tk::canvas::MONO_ADVANCE);
    let mut rows = 0;
    for line in lines {
        rows += wrapped_lines(line, per_line);
        if rows >= cap {
            break;
        }
    }
    rows
}

/// The text a node is writing: as tall as its lines, up to the rows the view shows before it scrolls.
pub fn writing_height(lines: &[String], layout: &StillLayout, width: f32) -> f32 {
    let cap = layout.view_rows();
    pad() * 2.0 + rows_of(lines, width, cap).clamp(1, cap) as f32 * line(tk::TypeRole::Value)
}

fn json_height(item: &Item, layout: &StillLayout) -> f32 {
    let rows = match &item.full {
        Full::Json(t) => t.initial_rows,
        _ => 3,
    };
    let footer = match &item.full {
        Full::Json(t) if t.hidden > 0 => caption_height(),
        _ => 0.0,
    };
    pad() * 2.0 + rows.clamp(1, layout.view_rows()) as f32 * row_height() + footer
}

/// Characters of `role` that fit in `width` at `advance` em per glyph (at least one).
fn chars_per_line(width: f32, role: tk::TypeRole, advance: f32) -> usize {
    (width / (tk::font(role).size * advance)).max(1.0) as usize
}

/// Lines `text` takes when wrapped at `per_line` characters: greedy wrapping at spaces; a word
/// longer than a line takes as many lines as it needs; an empty line is one line.
fn wrapped_lines(text: &str, per_line: usize) -> usize {
    let (mut lines, mut used) = (1, 0);
    for word in text.split(' ') {
        let len = word.chars().count();
        if len > per_line {
            lines += usize::from(used > 0) + len.div_ceil(per_line) - 1;
            used = len - (len.div_ceil(per_line) - 1) * per_line;
        } else if used == 0 {
            used = len;
        } else if used + 1 + len <= per_line {
            used += 1 + len;
        } else {
            lines += 1;
            used = len;
        }
    }
    lines
}

/// Wrapped lines of the summary at `width` with the average glyph width of the UI font, at most four.
fn summary_lines(summary: &str, width: f32) -> usize {
    const AVG_GLYPH: f32 = 0.58;
    wrapped_lines(summary, chars_per_line(width, tk::TypeRole::Ui, AVG_GLYPH)).clamp(1, 4)
}

/// Header (type chip, two summary lines), the value block and the meta table.
pub fn value_height(v: Option<&ValueData>, layout: &StillLayout, width: f32) -> f32 {
    let gap = tk::space(tk::Space::S);
    let summary_lines = v.map_or(2, |v| summary_lines(&v.summary, width - pad() * 2.0));
    let head = pad() * 2.0
        + line(tk::TypeRole::UiSmallStrong)
        + gap
        + line(tk::TypeRole::Ui) * summary_lines as f32;
    let Some(v) = v else {
        return head + gap + row_height();
    };
    let value = if v.value_lines() > 0 {
        gap + v.value_lines() as f32 * line(tk::TypeRole::Value)
    } else {
        0.0
    };
    let meta_rows = v.meta.len() + usize::from(v.meta_more > 0);
    let meta = if meta_rows > 0 {
        gap + meta_rows as f32 * row_height()
    } else {
        0.0
    };
    (head + value + meta).min(if layout.dock {
        f32::MAX
    } else {
        layout.max_height
    })
}

/// Height of the item's view without its caption.
pub fn body_height(item: &Item, layout: &StillLayout, width: f32) -> f32 {
    match item.kind {
        k if k.is_picture() => picture_height(item, layout, width),
        MediaKind::Text if super::abc::is_abc(&item.source) => super::abc::preferred_height(item, layout, width),
        MediaKind::Text => text_height(item, layout, width),
        MediaKind::Json => json_height(item, layout),
        MediaKind::Value => value_height(
            match &item.full {
                Full::Value(v) => Some(v),
                _ => None,
            },
            layout,
            width,
        ),
        _ => pad() * 2.0 + row_height() * 2.0,
    }
}

/// The line under a picture: size in the dock, and the notes masks and latent previews carry.
pub fn caption(item: &Item, layout: &StillLayout) -> Option<String> {
    let dims = item
        .dims()
        .filter(|_| layout.dock)
        .map(|(w, h)| format!("{w} \u{d7} {h}"));
    let note = match (item.kind, layout.dock) {
        (MediaKind::Mask, false) => Some("Mask, white = masked"),
        (MediaKind::Mask, true) => Some("Mask, white = masked (tinted)"),
        (MediaKind::LatentPreview, false) => Some("Approximate latent preview"),
        (MediaKind::LatentPreview, true) => {
            Some("Approximate latent preview (fast decode, no VAE)")
        }
        _ => None,
    };
    match (dims, note) {
        (Some(d), Some(n)) => Some(format!("{d}  \u{b7}  {n}")),
        (Some(d), None) if item.kind.is_picture() => Some(d),
        (None, Some(n)) => Some(n.to_owned()),
        _ => None,
    }
}

pub fn item_height(item: &Item, layout: &StillLayout, width: f32) -> f32 {
    let caption = if caption(item, layout).is_some() {
        caption_height()
    } else {
        0.0
    };
    body_height(item, layout, width) + caption
}

/// Height of the strip under a list's large item: tiles plus the selection border and gap.
pub fn strip_height() -> f32 {
    tk::size(tk::Size::ImageThumbnail) + tk::space(tk::Space::Xs) + tk::space(tk::Space::Xxs) * 2.0
}
