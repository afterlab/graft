//! Node geometry from tokens. Socket and row positions are computed here and never read back from
//! layout, so wires, hit-testing and painted levels of detail agree with the widget cards exactly.

use gpui_kit::*;
use leaxer_tokens::{self as tk, Size, Space, TypeRole};

use super::model::{CanvasGraph, CanvasNode, Reroute, Side, Socket, WidgetKind};

pub fn title_band() -> f32 {
    tk::size(Size::NodeTitleBand)
}

pub fn row_height() -> f32 {
    tk::size(Size::NodeRow)
}

/// Rows below the title band: outputs first, then inputs.
pub fn row_count(node: &CanvasNode) -> usize {
    node.outputs.len() + node.inputs.len()
}

pub fn node_height(node: &CanvasNode) -> f32 {
    if node.collapsed {
        return title_band();
    }
    title_band() + row_count(node) as f32 * row_height() + tk::space(Space::S)
}

pub fn node_bounds(node: &CanvasNode) -> Bounds<f32> {
    Bounds { origin: node.pos, size: size(node.width, node_height(node)) }
}

/// A reroute dot's square, centred on its position.
pub fn reroute_bounds(r: &Reroute) -> Bounds<f32> {
    let d = tk::size(Size::NodeRerouteDot);
    Bounds { origin: point(r.pos.x - d / 2.0, r.pos.y - d / 2.0), size: size(d, d) }
}

/// The scope's content: every node, frame and reroute united; `None` for an empty scope. Fit and
/// the minimap both use this one definition.
pub fn content_bounds(graph: &CanvasGraph) -> Option<Bounds<f32>> {
    let nodes = graph.nodes.iter().map(node_bounds);
    let frames = graph.frames.iter().map(|f| f.bounds);
    let reroutes = graph.reroutes.iter().map(reroute_bounds);
    nodes.chain(frames).chain(reroutes).reduce(|a, b| a.union(&b))
}

/// Top of a row (0 = first output row) in graph units.
pub fn row_top(node: &CanvasNode, row: usize) -> f32 {
    node.pos.y + title_band() + row as f32 * row_height()
}

pub fn input_row(node: &CanvasNode, input: usize) -> usize {
    node.outputs.len() + input
}

/// Where a socket's dot sits: on the card edge, centred on its row (on the title band when the node
/// is collapsed).
pub fn socket_anchor(node: &CanvasNode, side: Side, index: usize) -> Point<f32> {
    if node.collapsed {
        let x = if side == Side::Output { node.pos.x + node.width } else { node.pos.x };
        return point(x, node.pos.y + title_band() / 2.0);
    }
    let (x, row) = match side {
        Side::Output => (node.pos.x + node.width, index),
        Side::Input => (node.pos.x, input_row(node, index)),
    };
    point(x, row_top(node, row) + row_height() / 2.0)
}

pub fn anchor(nodes: &[CanvasNode], socket: Socket) -> Point<f32> {
    socket_anchor(&nodes[socket.node as usize], socket.side, socket.index as usize)
}

/// Horizontal inset of row content from the card edge.
pub fn row_inset() -> f32 {
    tk::space(Space::M)
}

/// The widget area of an input row (right of the label), in graph units: (left, right).
pub fn widget_span(node: &CanvasNode) -> (f32, f32) {
    let inner = node.width - 2.0 * row_inset();
    let label = inner * tk::canvas::LABEL_SHARE;
    let left = node.pos.x + row_inset() + label + tk::space(Space::S);
    (left, node.pos.x + node.width - row_inset())
}

/// The narrowest card whose seed field shows every digit of the largest seed: the digits at the
/// value font, the input's left padding and caret room, the randomise button and the field's
/// hairlines must fit the widget area (the row minus insets, label share and label gap).
pub fn seed_min_width() -> f32 {
    let f = tk::font(TypeRole::Value);
    let digits = tk::canvas::SEED_DIGITS as f32 * tk::canvas::MONO_ADVANCE * f.size;
    let field = digits + 2.0 * tk::space(Space::Xs) + tk::size(Size::NodeStepButton) + 2.0 * tk::size(Size::Hairline);
    (field + tk::space(Space::S)) / (1.0 - tk::canvas::LABEL_SHARE) + 2.0 * row_inset()
}

/// The narrowest a node may be: `NodeMinWidth`, and wide enough for a seed field when it has one.
pub fn min_width(node: &CanvasNode) -> f32 {
    let base = tk::size(Size::NodeMinWidth);
    let has_seed = node.inputs.iter().any(|r| matches!(r.widget, Some(WidgetKind::Seed)));
    if has_seed { base.max(seed_min_width()) } else { base }
}

/// The control of input row `input` (graph units): the widget span, `NodeControl` tall, centred
/// on its row. Painted fields, option-list anchors and probes all start here.
pub fn control_rect(node: &CanvasNode, input: usize) -> Bounds<f32> {
    let (left, right) = widget_span(node);
    let y = row_top(node, input_row(node, input)) + row_height() / 2.0;
    let h = tk::size(Size::NodeControl);
    Bounds::from_corners(point(left, y - h / 2.0), point(right, y + h / 2.0))
}

/// A slider's track inside the widget area: the value cell sits at its right.
pub fn slider_track_span(node: &CanvasNode) -> (f32, f32) {
    let (left, right) = widget_span(node);
    (left, right - tk::size(Size::NodeSliderValue) - tk::space(Space::Xs))
}
