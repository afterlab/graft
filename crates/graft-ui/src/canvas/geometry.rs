//! Node geometry from tokens. Socket and row positions are computed here and never read back from
//! layout, so wires, hit-testing and painted levels of detail agree with the widget cards exactly.

use gpui_kit::*;
use graft_tokens::{self as tk, Size, Space, TypeRole};

use super::controls::RowAct;
use super::model::{CanvasGraph, CanvasNode, InputRow, Reroute, RowEdit, Side, Socket, WidgetKind, float_range};
use super::rows::{self, Span};
use crate::numeric;

pub fn title_band() -> f32 {
    tk::size(Size::NodeTitleBand)
}

pub fn row_height() -> f32 {
    tk::size(Size::NodeRow)
}

pub fn node_height(node: &CanvasNode) -> f32 {
    node.slots.height
}

pub fn node_bounds(node: &CanvasNode) -> Bounds<f32> {
    Bounds { origin: node.pos, size: size(node.width, node_height(node)) }
}

/// A reroute dot's square, centred on its position.
pub fn reroute_bounds(r: &Reroute) -> Bounds<f32> {
    let d = tk::size(Size::NodeRerouteDot);
    Bounds { origin: point(r.pos.x - d / 2.0, r.pos.y - d / 2.0), size: size(d, d) }
}

/// What the minimap shows of a scope: every node, frame and reroute united; `None` for an empty one. A fitted view shows
/// the notes too (`CanvasView::content_bounds`).
pub fn content_bounds(graph: &CanvasGraph) -> Option<Bounds<f32>> {
    let nodes = graph.nodes.iter().map(node_bounds);
    let frames = graph.frames.iter().map(|f| f.bounds);
    let reroutes = graph.reroutes.iter().map(reroute_bounds);
    nodes.chain(frames).chain(reroutes).reduce(|a, b| a.union(&b))
}

/// Vertical centre of output row `index`.
pub fn output_y(node: &CanvasNode, index: usize) -> f32 {
    node.pos.y + node.slots.outputs + index as f32 * row_height() + row_height() / 2.0
}

/// The header's horizontal padding, at both ends.
pub fn header_pad() -> f32 {
    tk::space(Space::M)
}

/// Where the title starts (from the node's left): after the collapse chevron and its gap.
pub fn title_left() -> f32 {
    header_pad() + tk::size(Size::IconSmall) + tk::space(Space::S)
}

/// The room the header's right end takes (from the node's right edge): the info icon of a node with a
/// description and the mark of a locked, warned or unavailable one, each with its gap, and the padding.
pub fn header_tail(node: &CanvasNode) -> f32 {
    let gap = tk::space(Space::S);
    let info = if node.summary.is_empty() { 0.0 } else { tk::size(Size::Icon) + gap };
    let mark = if node.marked() { tk::size(Size::IconSmall) + gap } else { 0.0 };
    header_pad() + info + mark
}

/// A square of side `side` centred on `(x, y)` (graph units).
fn square(x: f32, y: f32, side: f32) -> Bounds<f32> {
    Bounds { origin: point(x - side / 2.0, y - side / 2.0), size: size(side, side) }
}

/// The collapse chevron at the header's left (its press area; the glyph is `IconSmall` inside it).
pub fn chevron_rect(node: &CanvasNode) -> Bounds<f32> {
    square(node.pos.x + header_pad() + tk::size(Size::IconSmall) / 2.0, node.pos.y + title_band() / 2.0, tk::size(Size::Icon))
}

/// The info icon at the header's right end, for a node with a description.
pub fn info_rect(node: &CanvasNode) -> Option<Bounds<f32>> {
    let side = tk::size(Size::Icon);
    (!node.summary.is_empty()).then(|| square(node.pos.x + node.width - header_pad() - side / 2.0, node.pos.y + title_band() / 2.0, side))
}

/// Centre of the lock (or missing-plugin) glyph: left of the info icon.
pub fn lock_center(node: &CanvasNode) -> Point<f32> {
    let gap = tk::space(Space::S);
    let info = if node.summary.is_empty() { 0.0 } else { tk::size(Size::Icon) + gap };
    point(node.pos.x + node.width - header_pad() - info - tk::size(Size::IconSmall) / 2.0, node.pos.y + title_band() / 2.0)
}

/// The reset-to-default button at the right end of a changed input's caption line (shown on hover).
pub fn reset_rect(node: &CanvasNode, input: usize) -> Option<Bounds<f32>> {
    let row = &node.inputs[input];
    // A part that can go shows its remove button there instead.
    let span = input_span(node, input).filter(|_| !node.collapsed && row.changed && rows::captioned(row) && !row.port.removable())?;
    let side = tk::size(Size::Icon);
    Some(square(node.pos.x + node.width - row_inset() - side / 2.0, node.pos.y + span.top + rows::first_line(row) / 2.0, side))
}

/// The row of a port (graph units, the card's whole width): its label line. `None` while it is folded away.
pub fn row_rect(node: &CanvasNode, side: Side, index: usize) -> Option<Bounds<f32>> {
    if node.collapsed {
        return None;
    }
    let (top, height) = match side {
        Side::Output => (node.slots.outputs + index as f32 * row_height(), row_height()),
        Side::Input => (input_span(node, index)?.top, rows::first_line(&node.inputs[index])),
    };
    Some(Bounds { origin: point(node.pos.x, node.pos.y + top), size: size(node.width, height) })
}

/// Hover button `n` of a row, counted from the end away from its socket.
fn row_button(node: &CanvasNode, side: Side, index: usize, n: f32) -> Option<Bounds<f32>> {
    let row = row_rect(node, side, index)?;
    let button = tk::size(Size::Icon);
    let inset = row_inset() + button / 2.0 + n * (button + tk::space(Space::Xs));
    let x = if side == Side::Input { node.pos.x + node.width - inset } else { node.pos.x + inset };
    Some(square(x, row.center().y, button))
}

/// The remove button of a part or a subgraph socket (shown on hover).
pub fn remove_rect(node: &CanvasNode, side: Side, index: usize) -> Option<Bounds<f32>> {
    row_button(node, side, index, 0.0).filter(|_| node.port(side, index).is_some_and(|p| p.removable()))
}

/// The menu button of a subgraph socket, beside its remove button (shown on hover).
pub fn more_rect(node: &CanvasNode, side: Side, index: usize) -> Option<Bounds<f32>> {
    row_button(node, side, index, 1.0).filter(|_| node.port(side, index).is_some_and(|p| p.edit == RowEdit::Socket))
}

/// What a press at graph point `p` does to a row: its remove or menu button, or the "+" row (clear of its
/// socket by `reach`, where a wire starts).
pub fn row_act_at(node: &CanvasNode, ix: u32, p: Point<f32>, reach: f32) -> Option<RowAct> {
    node.ports().find_map(|(side, i, port)| {
        let s = Socket { node: ix, side, index: i as u16 };
        let on = |b: Option<Bounds<f32>>| b.is_some_and(|b| b.contains(&p));
        let socket = socket_anchor(node, side, i);
        if on(remove_rect(node, side, i)) {
            Some(RowAct::Remove(s))
        } else if on(more_rect(node, side, i)) {
            Some(RowAct::SocketMenu(s))
        } else if port.adds().is_some() && on(row_rect(node, side, i)) && (socket.x - p.x).hypot(socket.y - p.y) > reach {
            Some(RowAct::Add(s))
        } else {
            None
        }
    })
}

/// The row (its label line) at graph point `p`.
pub fn row_at(node: &CanvasNode, p: Point<f32>) -> Option<(Side, usize)> {
    node.ports().map(|(side, i, _)| (side, i)).find(|(side, i)| row_rect(node, *side, *i).is_some_and(|r| r.contains(&p)))
}

/// The span of input `input` (`None` while folded away).
pub fn input_span(node: &CanvasNode, input: usize) -> Option<Span> {
    node.slots.inputs.get(input).copied().flatten()
}

/// Whether input `input` shows a row (a folded-away input has no socket either).
pub fn input_visible(node: &CanvasNode, input: usize) -> bool {
    !node.collapsed && input_span(node, input).is_some()
}

/// Whether input `input` has a socket: a shown row that is not a flow node's body select.
pub fn has_socket(node: &CanvasNode, input: usize) -> bool {
    input_visible(node, input) && node.inputs[input].body.is_none() && !node.inputs[input].bare
}

/// Vertical centre of an input's label line, where its socket sits (the fold row for an input
/// folded away, so a stray anchor stays on the card).
pub fn input_y(node: &CanvasNode, input: usize) -> f32 {
    match input_span(node, input) {
        Some(s) => node.pos.y + s.top + rows::first_line(&node.inputs[input]) / 2.0,
        None => node.pos.y + node.slots.fold.map_or(title_band(), |f| f.top + f.height / 2.0),
    }
}

/// Where a socket's dot sits: on the card edge, centred on its row (on the title band when the node
/// is collapsed).
pub fn socket_anchor(node: &CanvasNode, side: Side, index: usize) -> Point<f32> {
    if node.collapsed {
        let x = if side == Side::Output { node.pos.x + node.width } else { node.pos.x };
        return point(x, node.pos.y + title_band() / 2.0);
    }
    match side {
        Side::Output => point(node.pos.x + node.width, output_y(node, index)),
        Side::Input => point(node.pos.x, input_y(node, index)),
    }
}

pub fn anchor(nodes: &[CanvasNode], socket: Socket) -> Point<f32> {
    socket_anchor(&nodes[socket.node as usize], socket.side, socket.index as usize)
}

/// Horizontal inset of row content from the card edge.
pub fn row_inset() -> f32 {
    tk::space(Space::M)
}

/// The widget area of an input row (full width under its label), in graph units: (left, right).
pub fn widget_span(node: &CanvasNode) -> (f32, f32) {
    (node.pos.x + row_inset(), node.pos.x + node.width - row_inset())
}

/// The narrowest card whose seed field shows every digit of the largest seed: the digits at the
/// value font, the input's left padding and caret room, the mode and randomise buttons and the
/// field's hairlines must fit the widget area (the row minus its insets).
pub fn seed_min_width() -> f32 {
    let f = tk::font(TypeRole::Value);
    let digits = tk::canvas::SEED_DIGITS as f32 * tk::canvas::MONO_ADVANCE * f.size;
    let field = digits + 2.0 * tk::space(Space::Xs) + 2.0 * tk::size(Size::NodeStepButton) + 2.0 * tk::size(Size::Hairline);
    field + 2.0 * row_inset()
}

/// The narrowest a node may be: `NodeMinWidth`, wide enough for a seed field when it has one, and
/// `NodeMediaMinWidth` with a media slot (its transport fits).
pub fn min_width(node: &CanvasNode) -> f32 {
    let base = tk::size(Size::NodeMinWidth);
    let has_seed = node.inputs.iter().any(|r| matches!(r.widget, Some(WidgetKind::Seed)));
    let base = if has_seed { base.max(seed_min_width()) } else { base };
    if node.media.is_some() { base.max(tk::size(Size::NodeMediaMinWidth)) } else { base }
}

/// Estimated width of `text` at `role` (average prose advance: geometry never reads layout back).
fn text_width(text: &str, role: TypeRole) -> f32 {
    text.chars().count() as f32 * tk::font(role).size * tk::canvas::PROSE_ADVANCE
}

/// The narrowest a resize may make the node: `min_width`, and room for its content: the title with the
/// header's chevron and icons, each output label and the longest word of each input label (so no label
/// is cut mid-word). The content part never asks for more than the default `NodeCardWidth`.
pub fn resize_min_width(node: &CanvasNode) -> f32 {
    let title = text_width(&node.title, tk::canvas::NODE_TITLE_TYPE) + title_left() + header_tail(node);
    let outputs = node.outputs.iter().map(|p| text_width(&p.label, tk::canvas::NODE_LABEL_TYPE) + 2.0 * row_inset());
    let word = |label: &str| label.split_whitespace().map(|w| text_width(w, tk::canvas::NODE_LABEL_TYPE)).fold(0.0, f32::max);
    let inputs = node.inputs.iter().map(|r| word(&r.port.label) + 2.0 * row_inset());
    let content = outputs.chain(inputs).fold(title, f32::max).min(tk::size(Size::NodeCardWidth));
    super::snap::round_up(min_width(node).max(content))
}

/// The media slot's width: the card less its padding on both sides.
pub fn media_width(node: &CanvasNode) -> f32 {
    (node.width - 2.0 * tk::space(Space::S)).max(0.0)
}

/// The control of input `input` (graph units): beside the label for most inputs, full width under
/// the caption for a prompt or a curve; the first line only for a file input (its preview sits
/// below). Painted fields, option-list anchors, hit-testing and probes all start here.
pub fn control_rect(node: &CanvasNode, input: usize) -> Bounds<f32> {
    let span = input_span(node, input).unwrap_or_default();
    let top = node.pos.y + span.top;
    let row = &node.inputs[input];
    if rows::captioned(row) {
        let (l, r) = (node.pos.x + row_inset(), node.pos.x + node.width - row_inset());
        let t = top + rows::first_line(row);
        let names = rows::names_height(row, node.width);
        return Bounds::from_corners(point(l, t), point(r, top + span.height - tk::space(Space::Xs) - names));
    }
    let (left, right) = widget_span(node);
    let y = top + row_height() / 2.0;
    let h = tk::size(Size::NodeControl);
    Bounds::from_corners(point(left, y - h / 2.0), point(right, y + h / 2.0))
}

/// The label of input `input` (graph units): left of the control, or the caption line over a full
/// width control. Ctrl+click on it resets the input.
pub fn label_rect(node: &CanvasNode, input: usize) -> Bounds<f32> {
    let span = input_span(node, input).unwrap_or_default();
    let top = node.pos.y + span.top;
    let row = &node.inputs[input];
    let left = node.pos.x + row_inset();
    let right = if rows::captioned(row) { node.pos.x + node.width - row_inset() } else { widget_span(node).0 };
    Bounds::from_corners(point(left, top), point(right, top + rows::first_line(row).min(span.height)))
}

/// The media slot's content (graph units): the card's width less its padding, under the rows.
/// `None` when the node has nothing in its slot (or is collapsed).
pub fn media_rect(node: &CanvasNode) -> Option<Bounds<f32>> {
    let span = node.slots.media.filter(|_| !node.collapsed)?;
    let width = media_width(node);
    let left = node.pos.x + tk::space(Space::S);
    let top = node.pos.y + span.top + rows::media_pad();
    Some(Bounds { origin: point(left, top), size: size(width, node.media_height) })
}

/// The run preview of a node without a media slot (the Sampler's latent preview), where a slot's content sits.
pub fn preview_rect(node: &CanvasNode) -> Option<Bounds<f32>> {
    let r = media_rect(node).filter(|_| node.media.is_none() && node.preview > 0.0)?;
    Some(Bounds { origin: r.origin, size: size(r.size.width, node.preview) })
}

/// The height a `width` x `height` px preview takes in the node's slot: the slot's width, its aspect kept.
pub fn preview_height(node: &CanvasNode, width: u32, height: u32) -> f32 {
    media_width(node) * height as f32 / width.max(1) as f32
}

/// The fold row as bounds (graph units).
pub fn fold_rect(node: &CanvasNode) -> Option<Bounds<f32>> {
    node.slots.fold.map(|s| span_bounds(node, s))
}

fn span_bounds(node: &CanvasNode, s: Span) -> Bounds<f32> {
    Bounds { origin: point(node.pos.x, node.pos.y + s.top), size: size(node.width, s.height) }
}

/// The width of the number beside a slider: room for the ends of its range and for the value as it shows, so it is
/// never cut and the track keeps its length while the slider is dragged. `span` is the control's width.
pub fn slider_number_width(row: &InputRow, span: f32) -> f32 {
    let Some(WidgetKind::Slider { min, max, step, .. }) = &row.widget else { return tk::size(Size::NodeSliderValue) };
    let (lo, hi) = float_range(*min, *max);
    let texts = [numeric::fixed(lo, *step), numeric::fixed(hi, *step), numeric::shown(row.value.as_f64(), *step)];
    let chars = texts.iter().map(|t| t.chars().count()).max().unwrap_or(0);
    // The track keeps a third of the row, however long the number is.
    numeric::text_width(chars).max(tk::size(Size::NodeSliderValue)).min(span * 2.0 / 3.0)
}

/// The track of slider row `input` inside the widget area: the number sits at its right.
pub fn slider_track_span(node: &CanvasNode, input: usize) -> (f32, f32) {
    let (left, right) = widget_span(node);
    (left, right - slider_number_width(&node.inputs[input], right - left) - tk::space(Space::Xs))
}

/// The number beside a slider on a card.
pub fn slider_number_rect(node: &CanvasNode, input: usize) -> Option<Bounds<f32>> {
    let row = node.inputs.get(input).filter(|r| rows::captioned(r) && matches!(r.widget, Some(WidgetKind::Slider { .. })))?;
    let b = input_visible(node, input).then(|| control_rect(node, input))?;
    let left = b.right() - slider_number_width(row, b.size.width);
    Some(Bounds::from_corners(point(left, b.top()), b.bottom_right()))
}
