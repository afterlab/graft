//! The crop of a `crop` input: the hint sits on the node's `x` input, and its `y`, `width` and `height`
//! inputs complete the rectangle (pixels of the image). The region editor (`bbox`) draws it as one box
//! in frame fractions; a change writes the inputs that changed as one edit (one undo step), each kept
//! on its own step and bounds.

use gpui_kit::*;
use graft_graph::{EditOp, Transaction};

use super::Key;
use super::bbox::Rect;
use crate::canvas::commit::in_ref;
use crate::canvas::model::{CanvasNode, Value, WidgetKind, float_range};
use crate::canvas::values;
use crate::canvas::view::CanvasView;

const SIBLINGS: [&str; 3] = ["y", "width", "height"];

/// The index of the node's input named `name` and its value.
fn input<'a>(node: &'a CanvasNode, name: &str) -> Option<(usize, &'a Value)> {
    node.inputs
        .iter()
        .position(|r| r.port.name.as_ref() == name)
        .map(|i| (i, &node.inputs[i].value))
}

/// The crop as frame fractions, from `x` (the hinted input's value) and the node's `y`, `width`, `height`.
pub(super) fn rect_of(x: &Value, node: &CanvasNode, dims: (f32, f32)) -> Option<Rect> {
    let [y, w, h] = SIBLINGS.map(|n| input(node, n).map(|(_, v)| v.as_f64() as f32));
    let (x, y, w, h) = (x.as_f64() as f32, y?, w?, h?);
    // With from center, x and y are the box's centre (the node takes width // 2 off them).
    let (x, y) = if centred(node) {
        (x - (w / 2.0).floor(), y - (h / 2.0).floor())
    } else {
        (x, y)
    };
    let (dw, dh) = (dims.0.max(1.0), dims.1.max(1.0));
    Some([
        (x / dw).clamp(0.0, 1.0),
        (y / dh).clamp(0.0, 1.0),
        ((x + w) / dw).clamp(0.0, 1.0),
        ((y + h) / dh).clamp(0.0, 1.0),
    ])
}

/// The node reads x and y as the box's centre (its `from_center` toggle is on).
fn centred(node: &CanvasNode) -> bool {
    input(node, "from_center").is_some_and(|(_, v)| *v == Value::Bool(true))
}

/// A frame that holds the current crop when the image size is unknown (at least 1024 a side).
pub(super) fn fallback_dims(node: &CanvasNode) -> (f32, f32) {
    let get = |n: &str| input(node, n).map_or(0.0, |(_, v)| v.as_f64() as f32);
    ((get("x") + get("width")).max(1024.0), (get("y") + get("height")).max(1024.0))
}

/// A pixel value held to an input's step (from its minimum) and bounds.
fn fit(kind: Option<&WidgetKind>, v: f32) -> i64 {
    let (min, max, step) = match kind {
        Some(WidgetKind::Number { min, max, step, .. } | WidgetKind::Crop { min, max, step, .. }) => (*min, *max, *step),
        _ => (f64::MIN, f64::MAX, 1.0),
    };
    let (lo, hi) = float_range(min, max);
    let step = if step.is_finite() && step >= 1.0 { step } else { 1.0 };
    let snapped = (f64::from(v) / step).round() * step;
    snapped.clamp(lo.max(i64::MIN as f64), hi.min(i64::MAX as f64)).round() as i64
}

impl CanvasView {
    /// Writes the crop `r` (frame fractions of `dims` pixels) into x, y, width and height: one
    /// transaction with a `SetInput` per unlinked input whose value changes.
    pub(super) fn crop_commit(&mut self, key: Key, r: Rect, dims: (f32, f32), cx: &mut Context<Self>) {
        let (ops, label) = {
            let graph = self.shared.graph.borrow();
            let Some(node) = graph.nodes.get(key.0 as usize) else { return };
            let (dw, dh) = dims;
            let rows = [
                Some((key.1 as usize, &node.inputs[key.1 as usize].value)),
                input(node, "y"),
                input(node, "width"),
                input(node, "height"),
            ];
            let kind = |i: usize| node.inputs[i].widget.as_ref();
            let w = rows[2].map(|(i, _)| fit(kind(i), (r[2] - r[0]) * dw)).unwrap_or(0);
            let h = rows[3].map(|(i, _)| fit(kind(i), (r[3] - r[1]) * dh)).unwrap_or(0);
            // The corner after the size is snapped, kept inside the image where it can be.
            let (left, top) = ((r[0] * dw).min(dw - w as f32).max(0.0), (r[1] * dh).min(dh - h as f32).max(0.0));
            let (left, top) = if centred(node) {
                (left + (w / 2) as f32, top + (h / 2) as f32)
            } else {
                (left, top)
            };
            let x = fit(kind(key.1 as usize), left);
            let y = rows[1].map(|(i, _)| fit(kind(i), top)).unwrap_or(0);
            let scope = self.editor.scope().clone();
            let ops: Vec<EditOp> = rows
                .iter()
                .zip([x, y, w, h])
                .filter_map(|(row, v)| {
                    let (i, current) = (*row)?;
                    let input_row = &node.inputs[i];
                    if input_row.linked || *current == Value::Int(v) {
                        return None;
                    }
                    let kind = input_row.widget.as_ref()?;
                    Some(EditOp::SetInput {
                        scope: scope.clone(),
                        to: in_ref(&graph, key.0, i as u16),
                        value: values::to_json(kind, &Value::Int(v), None),
                    })
                })
                .collect();
            self.log(format_args!("crop {}: {x}, {y}, {w}x{h}", node.id));
            (ops, format!("Crop {}", node.title))
        };
        if !ops.is_empty()
            && self
                .transact(
                    Transaction {
                        ops,
                        label: Some(label),
                        coalesce: None,
                    },
                    cx,
                )
                .is_none()
        {
            self.notice("The crop could not be set");
        }
    }
}
