//! Where each part of a node card sits, from tokens and the node's content: the title band,
//! output rows, input rows (some taller than one row: a prompt, a curve, an image preview), the
//! "Advanced" fold row and the error band. `Slots` is computed once per node (`relayout`) and
//! read by geometry, painting, hit-testing and the card, so they always agree.

use leaxer_tokens::{self as tk, Size, Space};

use super::model::{CanvasNode, FileKind, InputRow, Value, WidgetKind};

/// A part of the card: top relative to the node's top, and height (graph units).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Span {
    pub top: f32,
    pub height: f32,
}

/// Positions of the parts of one card.
#[derive(Clone, Debug, Default)]
pub struct Slots {
    /// Per input: its span, or `None` while it is folded away.
    pub inputs: Vec<Option<Span>>,
    /// The fold row ("Advanced"), present when some unlinked input is advanced.
    pub fold: Option<Span>,
    /// How many inputs the closed fold hides.
    pub hidden: usize,
    /// The media slot under the rows (a preview, a compare view, a loader's file).
    pub media: Option<Span>,
    /// The error band under the rows.
    pub issues: Option<Span>,
    pub height: f32,
}

pub fn row() -> f32 {
    tk::size(Size::NodeRow)
}

fn title() -> f32 {
    tk::size(Size::NodeTitleBand)
}

/// Height of the text of one line at the row-label role.
pub fn line() -> f32 {
    tk::font(tk::canvas::NODE_LABEL_TYPE).line_height
}

/// Padding above and below a prompt's text inside its field.
fn field_pad() -> f32 {
    tk::space(Space::Xs)
}

/// Lines a prompt text wraps to in a card of this width, clamped to the prompt's line range
/// (estimated from the average glyph advance: geometry never reads the layout back).
pub fn prompt_lines(text: &str, node_width: f32) -> usize {
    let inner = node_width - 2.0 * tk::space(Space::M) - 2.0 * tk::space(Space::Xs);
    let per_line = (inner / (tk::font(tk::canvas::NODE_LABEL_TYPE).size * tk::canvas::PROSE_ADVANCE)).floor().max(1.0) as usize;
    super::prompt::wrap(text, per_line).len().clamp(tk::canvas::PROMPT_MIN_LINES, tk::canvas::PROMPT_MAX_LINES)
}

/// A prompt field's height for its text.
pub fn prompt_field(text: &str, node_width: f32) -> f32 {
    prompt_lines(text, node_width) as f32 * line() + 2.0 * field_pad()
}

/// The height of the first line of an input row: the label line, where its socket sits. A prompt
/// and a curve put a caption line above a full-width control.
pub fn first_line(row: &InputRow) -> f32 {
    if captioned(row) { tk::size(Size::NodeCaption) } else { self::row() }
}

/// Whether the control sits under a caption line instead of beside the label.
pub fn captioned(row: &InputRow) -> bool {
    matches!(row.widget, Some(WidgetKind::Prompt | WidgetKind::Curve { .. })) && !row.linked
}

/// Height of one input row.
pub fn input_height(row: &InputRow, node_width: f32) -> f32 {
    let gap = tk::space(Space::Xs);
    if row.linked {
        return self::row();
    }
    match &row.widget {
        Some(WidgetKind::Prompt) => {
            let text = match &row.value {
                Value::Text(t) => t.as_ref(),
                _ => "",
            };
            first_line(row) + prompt_field(text, node_width) + gap
        }
        Some(WidgetKind::Curve { .. }) => first_line(row) + tk::size(Size::NodeCurveHeight) + gap,
        Some(WidgetKind::File { kind: FileKind::Image, .. }) if has_text(&row.value) => self::row() + tk::size(Size::NodeImagePreview) + gap,
        _ => self::row(),
    }
}

fn has_text(v: &Value) -> bool {
    matches!(v, Value::Text(t) if !t.is_empty())
}

/// Space above and below the media slot's content.
pub fn media_pad() -> f32 {
    tk::space(Space::Xs)
}

/// The error band's height: the message lines and the action buttons.
pub fn issue_height() -> f32 {
    2.0 * tk::space(Space::S) + tk::canvas::ISSUE_LINES as f32 * line() + tk::space(Space::Xs) + tk::size(Size::NodeControl)
}

/// Computes the node's slots and stores them.
pub fn relayout(node: &mut CanvasNode) {
    node.slots = compute(node);
}

pub fn compute(node: &CanvasNode) -> Slots {
    let mut slots = Slots { inputs: vec![None; node.inputs.len()], ..Slots::default() };
    if node.collapsed {
        slots.height = title();
        return slots;
    }
    let mut y = title() + node.outputs.len() as f32 * row();
    let place = |slots: &mut Slots, y: &mut f32, i: usize| {
        let height = input_height(&node.inputs[i], node.width);
        slots.inputs[i] = Some(Span { top: *y, height });
        *y += height;
    };
    let foldable = |r: &InputRow| r.advanced && !r.linked;
    for (i, r) in node.inputs.iter().enumerate() {
        if !foldable(r) {
            place(&mut slots, &mut y, i);
        }
    }
    let advanced: Vec<usize> = (0..node.inputs.len()).filter(|i| foldable(&node.inputs[*i])).collect();
    if !advanced.is_empty() {
        slots.fold = Some(Span { top: y, height: row() });
        y += row();
        if node.fold_open {
            for i in &advanced {
                place(&mut slots, &mut y, *i);
            }
        } else {
            slots.hidden = advanced.len();
        }
    }
    if node.media.is_some() && node.media_height > 0.0 {
        let height = node.media_height + 2.0 * media_pad();
        slots.media = Some(Span { top: y, height });
        y += height;
    }
    if !node.issues.is_empty() {
        slots.issues = Some(Span { top: y, height: issue_height() });
        y += issue_height();
    }
    slots.height = super::snap::round_up(y + tk::space(Space::S));
    slots
}
