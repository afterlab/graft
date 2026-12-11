//! Node geometry from tokens. Socket and row positions are computed here and never read back from
//! layout, so wires, hit-testing and painted levels of detail agree with the widget cards exactly.

use gpui_kit::*;
use leaxer_tokens::{self as tk, Size, Space};

use super::model::{CanvasNode, Side, Socket};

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
    title_band() + row_count(node) as f32 * row_height() + tk::space(Space::S)
}

pub fn node_bounds(node: &CanvasNode) -> Bounds<f32> {
    Bounds { origin: node.pos, size: size(node.width, node_height(node)) }
}

/// Top of a row (0 = first output row) in graph units.
pub fn row_top(node: &CanvasNode, row: usize) -> f32 {
    node.pos.y + title_band() + row as f32 * row_height()
}

pub fn input_row(node: &CanvasNode, input: usize) -> usize {
    node.outputs.len() + input
}

/// Where a socket's dot sits: on the card edge, centred on its row.
pub fn socket_anchor(node: &CanvasNode, side: Side, index: usize) -> Point<f32> {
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

/// A slider's track inside the widget area: the value cell sits at its right.
pub fn slider_track_span(node: &CanvasNode) -> (f32, f32) {
    let (left, right) = widget_span(node);
    (left, right - tk::size(Size::NodeSliderValue) - tk::space(Space::Xs))
}
