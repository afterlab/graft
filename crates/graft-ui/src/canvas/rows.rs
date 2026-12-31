//! Where each part of a node card sits, from tokens and the node's content: the title band,
//! output rows, input rows (some taller than one row: a prompt, a curve, an image preview), the
//! "Advanced" fold row and the media slot. `Slots` is computed once per node (`relayout`) and
//! read by geometry, painting, hit-testing and the card, so they always agree.

use graft_tokens::{self as tk, Size, Space};

use super::model::{CanvasNode, InputRow, Value, WidgetKind};

/// A part of the card: top relative to the node's top, and height (graph units).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Span {
    pub top: f32,
    pub height: f32,
}

/// Positions of the parts of one card.
#[derive(Clone, Debug, Default)]
pub struct Slots {
    /// Where the first output row starts.
    pub outputs: f32,
    /// Per input: its span, or `None` while it is folded away.
    pub inputs: Vec<Option<Span>>,
    /// The fold row ("Advanced"), present when some unlinked input is advanced.
    pub fold: Option<Span>,
    /// How many inputs the closed fold hides.
    pub hidden: usize,
    /// The media slot under the rows (a preview, a compare view, a loader's file).
    pub media: Option<Span>,
    /// Where the media slot starts (under the rows and the fold), with or without a slot.
    pub media_top: f32,
    /// The content's height before rounding to the grid (no hand-set height).
    pub content: f32,
    pub height: f32,
    /// The height of the rows a saved layout does not count on: "+" rows and parts past the minimum
    /// (`clearance` pushes the nodes under them down).
    pub extra: f32,
    /// How much taller the texts make the rows than empty ones would be. A layout may have been saved with them
    /// (`clearance`).
    pub text: f32,
}

pub fn row() -> f32 {
    tk::size(Size::NodeRow)
}

fn title() -> f32 {
    tk::size(Size::NodeTitleBand)
}

/// Where the body's rows start: under the header and its hairline, after the body's top padding.
pub fn body_top() -> f32 {
    title() + tk::canvas::NODE_BODY_PAD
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
    let per_line = (inner
        / (tk::font(tk::canvas::NODE_LABEL_TYPE).size * tk::canvas::PROSE_ADVANCE))
        .floor()
        .max(1.0) as usize;
    super::prompt::wrap(text, per_line)
        .len()
        .clamp(tk::canvas::PROMPT_MIN_LINES, tk::canvas::PROMPT_MAX_LINES)
}

/// A prompt field's height for its text.
pub fn prompt_field(text: &str, node_width: f32) -> f32 {
    prompt_lines(text, node_width) as f32 * line() + 2.0 * field_pad()
}

/// The height of the first line of an input row: the label line, where its socket sits. An input
/// with a control puts a caption line above its full-width control.
pub fn first_line(row: &InputRow) -> f32 {
    if captioned(row) && matches!(row.widget, Some(WidgetKind::Asset { .. })) && row.bare {
        0.0
    } else if captioned(row) {
        tk::size(Size::NodeCaption)
    } else {
        self::row()
    }
}

/// Whether the row has a control, which sits full width under the label (its caption line). A linked
/// input shows only its socket and label.
pub fn captioned(row: &InputRow) -> bool {
    row.widget.is_some() && !row.linked
}

/// Whether the row's label carries the required mark: an input the node cannot run without that a
/// link or a picked file or model has to fill (inputs with a plain constant always have one).
pub fn required(row: &InputRow) -> bool {
    !row.port.optional
        && (!captioned(row)
            || matches!(
                row.widget,
                Some(WidgetKind::File { .. } | WidgetKind::Mask { .. } | WidgetKind::Model { .. } | WidgetKind::Asset { .. })
            ))
}

/// Whether the row says it is empty: a part whose control would otherwise look like it holds a value
/// (an off switch, a slider at its start). An empty field shows that by itself.
pub fn says_empty(row: &InputRow) -> bool {
    row.empty && captioned(row) && matches!(row.widget, Some(WidgetKind::Toggle | WidgetKind::Slider { .. } | WidgetKind::Select { .. }))
}

/// Height of a control under its caption line, for a widget kind.
pub fn control_height(kind: &WidgetKind, value: &Value, node_width: f32) -> f32 {
    if super::controls::tall_text(kind, value) {
        let text = match value {
            Value::Text(t) => t.as_ref(),
            _ => "",
        };
        return prompt_field(text, node_width);
    }
    match kind {
        WidgetKind::Curve { .. } => tk::size(Size::NodeCurveHeight),
        WidgetKind::Abc => {
            let text = match value {
                Value::Text(t) => t.clone(),
                _ => gpui_kit::SharedString::default(),
            };
            super::controls::abc::height(&text, node_width)
        }
        WidgetKind::Lyrics { .. } => {
            super::controls::lyrics::height(&value.display(None), node_width)
        }
        WidgetKind::Asset { view } => super::asset_node::layout(view.as_deref(), node_width - 2.0 * tk::space(Space::M)).1,
        WidgetKind::Caption => super::controls::caption::height(&value.display(None), node_width),
        WidgetKind::Rows { columns, list, .. } => {
            let text = match value {
                Value::Text(t) => t.as_ref(),
                _ => "",
            };
            super::controls::repeat_rows::height(text, *list, columns)
        }
        _ => tk::size(Size::NodeControl),
    }
}

/// Height of one input row: the label line, and for an input with a control the control under it
/// and the gap to the next row.
pub fn input_height(row: &InputRow, node_width: f32) -> f32 {
    match row.widget.as_ref().filter(|_| captioned(row)) {
        Some(kind) => {
            first_line(row) + control_height(kind, &row.value, node_width) + tk::space(Space::Xs) + names_height(row, node_width)
        }
        None => self::row() + note_height(row),
    }
}

/// The line under the label of a wired input.
fn note_height(row: &InputRow) -> f32 {
    row.note.as_ref().map_or(0.0, |_| tk::font(tk::TypeRole::UiSmall).line_height + tk::space(Space::Xs))
}

/// What the names under a text take: they are there while the text has them, so a saved layout does not count on them.
pub fn names_height(row: &InputRow, node_width: f32) -> f32 {
    super::names::height(row.named.as_ref().filter(|_| captioned(row)), node_width - 2.0 * tk::space(Space::M))
}

/// How much taller its text makes an input row.
fn text_growth(row: &InputRow, node_width: f32) -> f32 {
    match (row.widget.as_ref().filter(|_| captioned(row)), &row.value) {
        (Some(kind), Value::Text(t)) if !t.is_empty() => {
            (control_height(kind, &row.value, node_width) - control_height(kind, &Value::Text("".into()), node_width)).max(0.0)
        }
        _ => 0.0,
    }
}

/// Space above and below the media slot's content.
pub fn media_pad() -> f32 {
    tk::space(Space::Xs)
}

/// Computes the node's slots and stores them.
pub fn relayout(node: &mut CanvasNode) {
    node.slots = compute(node);
}

/// Whether the node resizes in height as well as width: it has a media slot (preview and output
/// nodes, compares, and every loader, image loaders included). Other nodes follow their content, also while they stream.
pub fn resizes_height(node: &CanvasNode) -> bool {
    node.media.as_ref().is_some_and(|m| *m != super::model::MediaSpec::Live)
}

/// The smallest picture area a hand-set height leaves a media slot, with the slot's own rows.
fn min_fill(node: &CanvasNode) -> f32 {
    node.media_overhead + tk::size(Size::NodePreviewMin)
}

/// The media slot's content height that the node's hand-set height leaves under its rows (never
/// less than the slot's rows and `NodePreviewMin`); `None` without a hand-set height or a slot.
pub fn media_fill(node: &CanvasNode) -> Option<f32> {
    let h = node
        .height
        .filter(|_| resizes_height(node) && !node.collapsed)?;
    let room = h - node.slots.media_top - 2.0 * media_pad() - tk::space(Space::S);
    Some(room.max(min_fill(node)))
}

/// The shortest a node resizing in height may be: its rows and, for a media node, the slot's rows
/// and `NodePreviewMin`.
pub fn min_height(node: &CanvasNode) -> f32 {
    let media = resizes_height(node).then(|| min_fill(node));
    super::snap::round_up(layout(node, media).content)
}

pub fn compute(node: &CanvasNode) -> Slots {
    let slots = layout(node, None);
    match node.height {
        Some(h) if !node.collapsed => {
            let mut slots = slots;
            slots.height = super::snap::round_up(slots.height.max(h));
            slots
        }
        _ => slots,
    }
}

/// The card's parts with the media slot's content at `media` (else `node.media_height`).
fn layout(node: &CanvasNode, media: Option<f32>) -> Slots {
    let mut slots = Slots {
        inputs: vec![None; node.inputs.len()],
        ..Slots::default()
    };
    if node.collapsed {
        slots.height = title();
        slots.content = title();
        return slots;
    }
    let outputs = node.outputs.len() as f32 * row();
    slots.outputs = body_top();
    let mut y = body_top() + if node.outputs_last { 0.0 } else { outputs };
    let place = |slots: &mut Slots, y: &mut f32, i: usize| {
        let height = input_height(&node.inputs[i], node.width);
        if node.inputs[i].grown {
            slots.extra += height;
        } else {
            slots.text += text_growth(&node.inputs[i], node.width);
            slots.extra += names_height(&node.inputs[i], node.width) + note_height(&node.inputs[i]);
        }
        slots.inputs[i] = Some(Span { top: *y, height });
        *y += height;
    };
    let foldable = |r: &InputRow| r.advanced && !r.linked;
    for (i, r) in node.inputs.iter().enumerate() {
        if !foldable(r) {
            place(&mut slots, &mut y, i);
        }
    }
    let advanced: Vec<usize> = (0..node.inputs.len())
        .filter(|i| foldable(&node.inputs[*i]))
        .collect();
    if !advanced.is_empty() {
        slots.fold = Some(Span {
            top: y,
            height: row(),
        });
        y += row();
        if node.fold_open {
            for i in &advanced {
                place(&mut slots, &mut y, *i);
            }
        } else {
            slots.hidden = advanced.len();
        }
    }
    if node.outputs_last {
        slots.outputs = y;
        y += outputs;
    }
    slots.media_top = y;
    let media_height = media.unwrap_or(node.media_height);
    // A run preview takes the slot of a node that has none (`geometry::preview_rect`).
    let shown = if node.media.is_some() {
        media_height
    } else {
        node.preview
    };
    if shown > 0.0 {
        let height = shown + 2.0 * media_pad();
        slots.media = Some(Span { top: y, height });
        y += height;
    }
    slots.content = y + tk::space(Space::S);
    slots.height = super::snap::round_up(slots.content);
    slots
}
