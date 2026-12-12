//! The canvas view-model: what the canvas draws, in graph units, projected from one scope of the
//! core session's document (`project`). It is rebuilt from the snapshot after every edit and never
//! owns graph semantics; transient gesture state (a drag's offset) is applied to a copy and thrown
//! away on release or Escape.

use gpui_kit::*;
use leaxer_tokens::{SocketRole, SocketShape};
use std::rc::Rc;

/// One socket: its name, the palette role and shape of its type, and whether it is optional.
#[derive(Clone, Debug)]
pub struct PortSpec {
    pub name: SharedString,
    pub role: SocketRole,
    pub shape: SocketShape,
    pub optional: bool,
    /// The socket's type once its variables are bound (palette filters on wire drops).
    pub ty: Option<leaxer_types::Type>,
}

/// The largest seed value: seeds are unsigned 53-bit integers (`types.md`, `Seed`).
pub const SEED_MAX: i64 = (1 << 53) - 1;

/// The widget an input shows while it is not linked.
#[derive(Clone, Debug)]
pub enum WidgetKind {
    Slider { min: f64, max: f64, step: f64 },
    Number { min: f64, max: f64, step: f64, integer: bool },
    Toggle,
    Select { options: Rc<[SharedString]> },
    Seed,
    Text,
}

impl WidgetKind {
    pub fn name(&self) -> &'static str {
        match self {
            WidgetKind::Slider { .. } => "slider",
            WidgetKind::Number { .. } => "number",
            WidgetKind::Toggle => "toggle",
            WidgetKind::Select { .. } => "select",
            WidgetKind::Seed => "seed",
            WidgetKind::Text => "text",
        }
    }
}

/// A constant input value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Float(f64),
    Int(i64),
    Bool(bool),
    Choice(usize),
    Text(SharedString),
}

impl Value {
    /// The value as the canvas prints it (painted LOD, value cells, probe log).
    pub fn display(&self, kind: Option<&WidgetKind>) -> SharedString {
        match (self, kind) {
            (Value::Float(v), Some(WidgetKind::Slider { step, .. } | WidgetKind::Number { step, .. })) => {
                format_step(*v, *step).into()
            }
            (Value::Float(v), _) => format!("{v:.2}").into(),
            (Value::Int(v), _) => v.to_string().into(),
            (Value::Bool(v), _) => if *v { "on" } else { "off" }.into(),
            (Value::Choice(i), Some(WidgetKind::Select { options })) => options.get(*i).cloned().unwrap_or_default(),
            (Value::Choice(i), _) => i.to_string().into(),
            (Value::Text(s), _) => s.clone(),
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Value::Float(v) => *v,
            Value::Int(v) => *v as f64,
            Value::Bool(v) => f64::from(u8::from(*v)),
            Value::Choice(i) => *i as f64,
            Value::Text(s) => s.parse().unwrap_or_default(),
        }
    }
}

/// A float widget's bounds with `lo <= hi`, so `f64::clamp` never panics: an unreadable (NaN)
/// bound is open, and a maximum below the minimum pins the widget to its minimum (`int_range` in
/// `controls` does the same for whole numbers). `plugin-manifest.md` promises no ordering.
pub fn float_range(min: f64, max: f64) -> (f64, f64) {
    let lo = if min.is_nan() { f64::MIN } else { min };
    let hi = if max.is_nan() { f64::MAX } else { max };
    (lo, hi.max(lo))
}

/// Where a value sits on a slider's track, 0..=1 (0 when the bounds leave no travel).
pub fn slider_frac(value: f64, min: f64, max: f64) -> f32 {
    let (lo, hi) = float_range(min, max);
    let frac = (value - lo) / (hi - lo);
    if frac.is_finite() { frac.clamp(0.0, 1.0) as f32 } else { 0.0 }
}

/// The slider value at track position `frac` (0..=1), snapped to the step and kept in bounds.
pub fn slider_value(frac: f32, min: f64, max: f64, step: f64) -> f64 {
    let (lo, hi) = float_range(min, max);
    let span = hi - lo;
    let v = if span.is_finite() { lo + f64::from(frac.clamp(0.0, 1.0)) * span } else { lo.max(0.0).min(hi) };
    let snapped = if step > 0.0 { (v / step).round() * step } else { v };
    snapped.clamp(lo, hi)
}

/// Print a number with as many decimals as its step needs (0.05 → two, 1 → none).
pub fn format_step(v: f64, step: f64) -> String {
    let decimals = if step >= 1.0 { 0 } else { (-step.log10()).ceil().clamp(0.0, 4.0) as usize };
    format!("{v:.decimals$}")
}

#[derive(Clone, Debug)]
pub struct InputRow {
    pub port: PortSpec,
    pub widget: Option<WidgetKind>,
    pub value: Value,
}

#[derive(Clone, Debug)]
pub struct CanvasNode {
    pub id: SharedString,
    pub title: SharedString,
    /// The subgraph this node calls (a group), opened as a tab.
    pub call: Option<SharedString>,
    /// Bypassed or muted nodes are drawn dimmed.
    pub dimmed: bool,
    /// Collapsed: only the title band shows; every socket sits on it.
    pub collapsed: bool,
    /// Node colour: a label colour 1..=8 tinting the title band and body.
    pub label: Option<u8>,
    /// Locked (pinned): the node refuses moves and deletes and shows a lock glyph.
    pub locked: bool,
    /// Top-left corner in graph units.
    pub pos: Point<f32>,
    pub width: f32,
    pub outputs: Vec<PortSpec>,
    pub inputs: Vec<InputRow>,
}

/// An output socket (`out`) of node `node`, or an input socket (`input`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Socket {
    pub node: u32,
    pub side: Side,
    pub index: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    Input,
    Output,
}

/// A link, identified by its destination; `route` lists the reroute dots it passes through.
#[derive(Clone, Debug)]
pub struct Wire {
    pub from: (u32, u16),
    pub to: (u32, u16),
    pub role: SocketRole,
    pub route: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Reroute {
    pub id: SharedString,
    pub pos: Point<f32>,
    pub role: SocketRole,
}

/// A visual group: title, label colour (1..=8) and rectangle in graph units.
#[derive(Clone, Debug)]
pub struct Frame {
    pub id: SharedString,
    pub bounds: Bounds<f32>,
    pub title: SharedString,
    pub label: u8,
}

#[derive(Clone, Debug, Default)]
pub struct CanvasGraph {
    pub nodes: Vec<CanvasNode>,
    pub wires: Vec<Wire>,
    pub reroutes: Vec<Reroute>,
    pub frames: Vec<Frame>,
    /// Per node, per input: the wire feeding it (an input with a link shows no widget).
    linked: Vec<Vec<Option<u32>>>,
}

impl CanvasGraph {
    /// A graph over these parts. Nodes narrower than they may be (`geometry::min_width`: a seed
    /// field must show all its digits) are widened, so every later geometry call agrees.
    pub fn new(mut nodes: Vec<CanvasNode>, wires: Vec<Wire>, reroutes: Vec<Reroute>, frames: Vec<Frame>) -> Self {
        for node in &mut nodes {
            node.width = node.width.max(super::geometry::min_width(node));
        }
        let mut linked: Vec<Vec<Option<u32>>> = nodes.iter().map(|n| vec![None; n.inputs.len()]).collect();
        for (i, w) in wires.iter().enumerate() {
            linked[w.to.0 as usize][w.to.1 as usize] = Some(i as u32);
        }
        Self { nodes, wires, reroutes, frames, linked }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn input_link(&self, node: u32, input: u16) -> Option<u32> {
        self.linked[node as usize][input as usize]
    }

    /// Whether an output feeds at least one wire (unconnected optional sockets are dimmed).
    pub fn output_used(&self, node: u32, output: u16) -> bool {
        self.wires.iter().any(|w| w.from == (node, output))
    }

    pub fn find(&self, id: &str) -> Option<u32> {
        self.nodes.iter().position(|n| n.id.as_ref() == id).map(|i| i as u32)
    }

    /// Every wire leaving output `output` of node `node`.
    pub fn wires_from(&self, node: u32, output: u16) -> impl Iterator<Item = u32> + '_ {
        self.wires.iter().enumerate().filter(move |(_, w)| w.from == (node, output)).map(|(i, _)| i as u32)
    }

    pub fn find_reroute(&self, id: &str) -> Option<u32> {
        self.reroutes.iter().position(|r| r.id.as_ref() == id).map(|i| i as u32)
    }

    pub fn find_frame(&self, id: &str) -> Option<u32> {
        self.frames.iter().position(|f| f.id.as_ref() == id).map(|i| i as u32)
    }
}
