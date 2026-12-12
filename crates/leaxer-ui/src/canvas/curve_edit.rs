//! Editing a curve input on its node: a press picks a control point or adds one, dragging moves it
//! (the view-model only, like a slider), and releasing commits one edit; a double press on an inner
//! point removes it. Escape puts the document's curve back.

use gpui_kit::*;
use leaxer_tokens as tk;

use super::controls::Key;
use super::curve::{self, Points};
use super::gesture::Gesture;
use super::model::{Value, WidgetKind};
use super::view::CanvasView;

/// A drag in progress on one curve point.
#[derive(Clone, Debug)]
pub struct CurveDrag {
    pub key: Key,
    pub channel: usize,
    pub index: usize,
    /// The curve text when the press began (the document's).
    pub start: Value,
}

fn text_of(v: &Value) -> String {
    match v {
        Value::Text(t) => t.to_string(),
        _ => String::new(),
    }
}

impl CanvasView {
    fn curve_state(&self, key: Key) -> Option<(Bounds<Pixels>, String, usize)> {
        let track = self.actions.tracks.borrow().get(&key).copied()?;
        let graph = self.shared.graph.borrow();
        let row = graph.nodes.get(key.0 as usize)?.inputs.get(key.1 as usize)?;
        let WidgetKind::Curve { rgb } = row.widget.as_ref()? else { return None };
        let channel = self.actions.curve_channel.borrow().get(&key).copied().unwrap_or(0);
        Some((track, text_of(&row.value), if *rgb { channel } else { 0 }))
    }

    /// The plot position of a pointer, in 0..1 with y up.
    fn plot_point(track: Bounds<Pixels>, at: Point<Pixels>) -> [f32; 2] {
        let x = f32::from(at.x - track.origin.x) / f32::from(track.size.width).max(1.0);
        let y = 1.0 - f32::from(at.y - track.origin.y) / f32::from(track.size.height).max(1.0);
        [x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)]
    }

    fn set_curve_text(&mut self, key: Key, text: String, cx: &mut Context<Self>) {
        if let Some(row) = self.shared.graph.borrow_mut().nodes.get_mut(key.0 as usize).and_then(|n| n.inputs.get_mut(key.1 as usize)) {
            row.value = Value::Text(text.into());
        }
        cx.notify();
    }

    pub(super) fn begin_curve(&mut self, key: Key, at: Point<Pixels>, clicks: usize, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
        self.end_coalescing();
        let Some((track, text, channel)) = self.curve_state(key) else { return };
        let name = curve::CHANNELS[channel];
        let mut points: Points = curve::parse(&text, name);
        let p = Self::plot_point(track, at);
        let grab = tk::canvas::CURVE_GRAB * self.viewport.zoom;
        let reach = [grab / f32::from(track.size.width).max(1.0), grab / f32::from(track.size.height).max(1.0)];
        let index = match curve::nearest(&points, p, reach) {
            Some(i) if clicks >= 2 => {
                if curve::remove(&mut points, i) {
                    let value = Value::Text(curve::with_channel(&text, name, &points).into());
                    self.commit_value(key, value, false, cx);
                }
                return;
            }
            Some(i) => i,
            None => curve::insert(&mut points, p),
        };
        curve::move_to(&mut points, index, p);
        self.set_curve_text(key, curve::with_channel(&text, name, &points), cx);
        self.gesture = Gesture::Curve(CurveDrag { key, channel, index, start: Value::Text(text.into()) });
    }

    pub(super) fn drag_curve(&mut self, drag: &CurveDrag, at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some((track, text, _)) = self.curve_state(drag.key) else { return };
        let name = curve::CHANNELS[drag.channel];
        let mut points = curve::parse(&text, name);
        if drag.index < points.len() {
            curve::move_to(&mut points, drag.index, Self::plot_point(track, at));
            self.set_curve_text(drag.key, curve::with_channel(&text, name, &points), cx);
        }
    }

    /// Released: one edit when the curve changed, nothing when it is back where it began.
    pub(super) fn finish_curve(&mut self, drag: CurveDrag, cx: &mut Context<Self>) {
        let now = self.curve_state(drag.key).map(|(_, text, _)| Value::Text(text.into()));
        match now {
            Some(value) if value != drag.start => self.commit_value(drag.key, value, false, cx),
            _ => self.refresh(cx),
        }
    }
}
