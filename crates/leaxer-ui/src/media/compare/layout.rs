//! Sizes of a compare view (contract §10): every height comes from tokens, the files' metadata and the
//! mode, in design px, so a host can ask `preferred_height(width)` and never read layout back.

use leaxer_tokens as tk;

/// One line of controls or text under the picture. The same list sizes the view and draws it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Modes,
    /// Previous / next pair of a batch.
    Batch,
    Gain,
    /// Difference numbers (two lines).
    Stats,
    Opacity,
    /// Size difference note (two lines).
    Mismatch,
    Scrub,
    Transport,
}

fn caption_lines(lines: f32) -> f32 {
    tk::font(tk::TypeRole::UiSmall).line_height * lines + tk::space(tk::Space::Xxs) * 2.0
}

impl Row {
    pub fn height(self) -> f32 {
        match self {
            Row::Stats | Row::Mismatch => caption_lines(2.0),
            Row::Scrub => tk::size(tk::Size::SliderHandle),
            _ => tk::size(tk::Size::NodeControl),
        }
    }
}

pub fn gap() -> f32 {
    tk::space(tk::Space::Xs)
}

/// Height of the controls block: its padding, the rows and the gaps between them.
pub fn rows_height(rows: &[Row]) -> f32 {
    if rows.is_empty() {
        return 0.0;
    }
    let sum: f32 = rows.iter().map(|r| r.height()).sum();
    gap() * 2.0 + sum + gap() * rows.len().saturating_sub(1) as f32
}

/// A picture box that fits `aspect` into `width`, no taller than `max_height`.
pub fn fit(aspect: f32, width: f32, max_height: f32) -> (f32, f32) {
    let w = width.min(max_height * aspect);
    (w, w / aspect)
}
