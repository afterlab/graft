//! The synthetic canvas fixture: 1,200 nodes and 1,800 wires laid out in 40 columns (or any other number of nodes), with reroutes,
//! frames and a widget-showcase node, generated deterministically. It drives the canvas evidence
//! (screenshots per zoom, interaction at each zoom, frame-time readings while panning, gestures on
//! a large graph); `fixture_doc` turns it into a graph document and a node manifest, so it is
//! edited through the core session like any other graph.

use gpui_kit::*;
use graft_tokens::{self as tk, Size, SocketRole, SocketShape, Space};
use std::rc::Rc;

use super::geometry;
use super::model::{CanvasGraph, CanvasNode, Frame, InputRow, PortSpec, Reroute, Value, Wire, WidgetKind};

pub const NODES: usize = 1200;
/// Three wires for every two nodes.
fn wires_of(nodes: usize) -> usize {
    nodes * 3 / 2
}
/// Rows of a fixture of `nodes` nodes: four columns for every three (30 rows in 40 columns at 1,200).
fn rows_of(nodes: usize) -> usize {
    ((nodes as f32 * 0.75).sqrt().round() as usize).max(1)
}
/// Where the showcase node sits (column, row): mid-graph, so every zoom shows neighbours.
const SHOWCASE_AT: (usize, usize) = (20, 14);
pub const SHOWCASE_ID: &str = "n_showcase";
/// The bounds-check node sits below the showcase: widgets whose manifest bounds are unordered,
/// hold no whole number or are unreadable, and a seed on a card made at the minimum width.
const BOUNDS_AT: (usize, usize) = (20, 15);
pub const BOUNDS_ID: &str = "n_bounds";
/// Frames group blocks of this many columns × rows (every other block, checkerboard).
const FRAME_BLOCK: (usize, usize) = (5, 6);

/// Column and row pitch (graph units): the tallest template (Sampler: one output row and ten input
/// rows) plus the row gap, so rows line up across columns.
fn pitch() -> (f32, f32) {
    let tallest = tk::size(Size::NodeTitleBand) + 11.0 * tk::size(Size::NodeRow) + tk::space(Space::S);
    (tk::size(Size::NodeCardWidth) + tk::size(Size::NodeColumnGap), tallest + tk::size(Size::NodeRowGap))
}

/// Extra space before each block of columns and rows, so a frame's title band and padding fit.
fn block_gap() -> (f32, f32) {
    let pad = tk::space(Space::L);
    (2.0 * pad, geometry::title_band() + 2.0 * pad)
}

/// Top-left of the slot at (column, row).
fn slot(col: usize, row: usize) -> Point<f32> {
    let ((px_, py), (gx, gy)) = (pitch(), block_gap());
    point(col as f32 * px_ + (col / FRAME_BLOCK.0) as f32 * gx, row as f32 * py + (row / FRAME_BLOCK.1) as f32 * gy)
}

/// Deterministic xorshift, so every run draws the same fixture.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn port(name: &'static str, role: SocketRole) -> PortSpec {
    let shape = match role {
        SocketRole::Seed => SocketShape::NotchedCircle,
        SocketRole::Opaque | SocketRole::File => SocketShape::Square,
        _ => SocketShape::Circle,
    };
    PortSpec { name: name.into(), label: crate::display::port(name, None).into(), role, shape, optional: false, ty: None, edit: Default::default() }
}

fn list(name: &'static str, role: SocketRole) -> PortSpec {
    PortSpec { shape: SocketShape::Ring, ..port(name, role) }
}

fn optional(p: PortSpec) -> PortSpec {
    PortSpec { optional: true, ..p }
}

fn linked(p: PortSpec) -> InputRow {
    InputRow::new(p, None, Value::Int(0))
}

fn widget(p: PortSpec, widget: WidgetKind, value: Value) -> InputRow {
    InputRow::new(p, Some(widget), value)
}

fn options(items: &[&'static str]) -> WidgetKind {
    WidgetKind::Select { options: items.iter().map(|s| SharedString::from(*s)).collect::<Rc<[_]>>() }
}

fn slider(min: f64, max: f64, step: f64) -> WidgetKind {
    WidgetKind::Slider { min, max, step, limits: (min, max) }
}

fn int(min: f64, max: f64, step: f64) -> WidgetKind {
    WidgetKind::Number { min, max, step, integer: true }
}

const SAMPLERS: &[&str] = &["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_3m_sde", "uni_pc", "heun", "lcm"];
const SCHEDULERS: &[&str] = &["normal", "karras", "exponential", "sgm_uniform", "simple", "beta"];
// Placeholder file names only; the fixture never names files from a real model folder.
const CHECKPOINTS: &[&str] = &["sdxl-base.safetensors", "sdxl-vpred.safetensors", "sdxl-alt.safetensors"];

type Template = (&'static str, Vec<PortSpec>, Vec<InputRow>);

fn template(kind: usize, rng: &mut Rng) -> Template {
    use SocketRole as R;
    let seed = Value::Int((rng.next() >> 20) as i64);
    match kind {
        0 => ("Load Checkpoint", vec![port("model", R::Model), port("clip", R::Clip), port("vae", R::Vae)], vec![
            widget(port("ckpt", R::ModelFile), options(CHECKPOINTS), Value::Choice(rng.below(CHECKPOINTS.len()))),
        ]),
        1 => ("LoRA", vec![port("model", R::Model), port("clip", R::Clip)], vec![
            linked(port("model", R::Model)),
            linked(port("clip", R::Clip)),
            widget(port("lora", R::ModelFile), options(&["lora-a.safetensors", "locon-b.safetensors"]), Value::Choice(0)),
            widget(port("strength", R::Float), slider(-2.0, 2.0, 0.05), Value::Float(0.8)),
        ]),
        2 => ("Text Encode", vec![port("conditioning", R::Conditioning)], vec![
            linked(port("clip", R::Clip)),
            widget(port("text", R::String), WidgetKind::Text { multiline: false }, Value::Text("a lighthouse at dusk, (volumetric light:1.2)".into())),
        ]),
        3 => ("Empty Latent", vec![port("latent", R::Latent)], vec![
            widget(port("width", R::Int), int(64.0, 4096.0, 64.0), Value::Int(1024)),
            widget(port("height", R::Int), int(64.0, 4096.0, 64.0), Value::Int(1024)),
            widget(port("batch", R::Int), int(1.0, 64.0, 1.0), Value::Int(1)),
        ]),
        4 => ("Sampler", vec![port("latent", R::Latent)], vec![
            linked(port("model", R::Model)),
            linked(port("positive", R::Conditioning)),
            linked(port("negative", R::Conditioning)),
            linked(port("latent", R::Latent)),
            widget(port("seed", R::Seed), WidgetKind::Seed, seed),
            widget(port("steps", R::Int), int(1.0, 150.0, 1.0), Value::Int(28)),
            widget(port("cfg", R::Float), slider(0.0, 20.0, 0.5), Value::Float(6.5)),
            widget(port("sampler", R::String), options(SAMPLERS), Value::Choice(rng.below(SAMPLERS.len()))),
            widget(port("scheduler", R::String), options(SCHEDULERS), Value::Choice(rng.below(SCHEDULERS.len()))),
            widget(port("denoise", R::Float), slider(0.0, 1.0, 0.01), Value::Float(1.0)),
        ]),
        5 => ("VAE Decode", vec![port("image", R::Image)], vec![linked(port("samples", R::Latent)), linked(port("vae", R::Vae))]),
        6 => ("Save Image", vec![], vec![
            linked(list("images", R::Image)),
            widget(port("prefix", R::String), WidgetKind::Text { multiline: false }, Value::Text("graft".into())),
            widget(port("embed", R::Bool), WidgetKind::Toggle, Value::Bool(true)),
        ]),
        7 => ("Upscale Image", vec![port("image", R::Image)], vec![
            linked(port("image", R::Image)),
            widget(port("scale", R::Float), slider(1.0, 4.0, 0.25), Value::Float(2.0)),
            widget(port("method", R::String), options(&["lanczos", "bicubic", "nearest"]), Value::Choice(0)),
        ]),
        8 => ("Grow Mask", vec![port("mask", R::Mask)], vec![
            linked(port("mask", R::Mask)),
            widget(port("pixels", R::Int), int(-64.0, 64.0, 1.0), Value::Int(8)),
            widget(port("feather", R::Float), slider(0.0, 64.0, 1.0), Value::Float(4.0)),
        ]),
        9 => ("Float Math", vec![port("result", R::Float)], vec![
            widget(optional(port("a", R::Float)), slider(0.0, 10.0, 0.1), Value::Float(1.5)),
            widget(optional(port("b", R::Float)), slider(0.0, 10.0, 0.1), Value::Float(2.0)),
            widget(port("op", R::String), options(&["add", "multiply", "power"]), Value::Choice(1)),
        ]),
        10 => ("Switch", vec![port("image", R::Image)], vec![
            widget(port("select", R::Bool), WidgetKind::Toggle, Value::Bool(false)),
            linked(optional(port("on_true", R::Image))),
            linked(optional(port("on_false", R::Image))),
        ]),
        11 => ("Primitives", vec![port("int", R::Int), port("float", R::Float), port("text", R::String), port("seed", R::Seed)], vec![
            widget(port("int", R::Int), int(0.0, 100.0, 1.0), Value::Int(12)),
            widget(port("float", R::Float), slider(0.0, 1.0, 0.01), Value::Float(0.35)),
            widget(port("seed", R::Seed), WidgetKind::Seed, seed),
        ]),
        12 => ("Detect", vec![port("detections", R::Opaque)], vec![
            linked(port("image", R::Image)),
            widget(port("detector", R::ModelFile), options(&["detector-bbox.pt", "detector-segm.pt"]), Value::Choice(0)),
            widget(port("threshold", R::Float), slider(0.0, 1.0, 0.01), Value::Float(0.35)),
        ]),
        _ => ("Make List", vec![list("items", R::String)], vec![
            linked(optional(port("a", R::String))),
            linked(optional(port("b", R::String))),
        ]),
    }
}

const TEMPLATES: usize = 14;

fn showcase() -> Template {
    use SocketRole as R;
    ("Widget showcase", vec![port("value", R::Float)], vec![
        widget(port("slider", R::Float), slider(0.0, 1.0, 0.01), Value::Float(0.42)),
        widget(port("number", R::Int), int(0.0, 100.0, 1.0), Value::Int(28)),
        widget(port("toggle", R::Bool), WidgetKind::Toggle, Value::Bool(true)),
        widget(port("select", R::String), options(SAMPLERS), Value::Choice(2)),
        widget(port("seed", R::Seed), WidgetKind::Seed, Value::Int(123_456_789)),
        widget(port("text", R::String), WidgetKind::Text { multiline: false }, Value::Text("hello".into())),
    ])
}

fn number(min: f64, max: f64, step: f64) -> WidgetKind {
    WidgetKind::Number { min, max, step, integer: false }
}

/// Edge cases the controls must survive (typing, stepping and dragging pin to what the bounds
/// allow), on a card asked for at `NodeMinWidth` that the seed field widens.
fn bounds_check() -> Template {
    use SocketRole as R;
    ("Bounds check", vec![], vec![
        widget(port("inv_slider", R::Float), slider(1.0, 0.0, 0.05), Value::Float(0.5)),
        widget(port("inv_float", R::Float), number(1.0, 0.0, 0.1), Value::Float(0.5)),
        widget(port("no_whole", R::Int), int(0.5, 0.7, 1.0), Value::Int(0)),
        widget(port("nan_min", R::Float), number(f64::NAN, 10.0, 0.5), Value::Float(2.0)),
        widget(port("big_seed", R::Seed), WidgetKind::Seed, Value::Int(super::model::SEED_MAX)),
    ])
}

/// Build a fixture of `count` nodes. Columns stack their nodes top-down with the row gap; links run from earlier
/// columns to later ones, every non-widget input first, then widget inputs, until there are enough wires.
pub fn build(count: usize) -> CanvasGraph {
    let rows = rows_of(count);
    let mut rng = Rng(0x5eed_1ea4_e12c_a7a5);
    let width = tk::size(Size::NodeCardWidth);
    let mut nodes = Vec::with_capacity(count);
    let mut grid: Vec<Vec<u32>> = (0..count).step_by(rows).map(|first| vec![0; rows.min(count - first)]).collect();
    for (col, column) in grid.iter_mut().enumerate() {
        for (row, cell) in column.iter_mut().enumerate() {
            let (id, (title, outputs, inputs), width) = match (col, row) {
                SHOWCASE_AT => (SHOWCASE_ID.to_string(), showcase(), width),
                BOUNDS_AT => (BOUNDS_ID.to_string(), bounds_check(), tk::size(Size::NodeMinWidth)),
                _ => (format!("n_{:04}", nodes.len()), template(rng.below(TEMPLATES), &mut rng), width),
            };
            *cell = nodes.len() as u32;
            let mut node = CanvasNode { id: id.into(), title: title.into(), pos: slot(col, row), width, outputs, inputs, ..CanvasNode::default() };
            super::rows::relayout(&mut node);
            nodes.push(node);
        }
    }
    // The showcase and bounds-check nodes keep every widget: no wire feeds them.
    let skip: Vec<u32> = [SHOWCASE_AT, BOUNDS_AT].iter().filter_map(|(c, r)| grid.get(*c)?.get(*r).copied()).collect();
    let (wires, reroutes) = link(&nodes, &grid, &skip, &mut rng);
    let frames = frames(&nodes, &grid);
    CanvasGraph::new(nodes, wires, reroutes, frames)
}

fn link(nodes: &[CanvasNode], grid: &[Vec<u32>], skip: &[u32], rng: &mut Rng) -> (Vec<Wire>, Vec<Reroute>) {
    // (priority, tiebreak, wire); priority 0 = an input without a widget.
    let mut candidates: Vec<(u8, u64, Wire)> = Vec::new();
    for col in 1..grid.len() {
        for row in 0..grid[col].len() {
            let to = grid[col][row];
            if skip.contains(&to) {
                continue;
            }
            for (i, input) in nodes[to as usize].inputs.iter().enumerate() {
                if let Some(from) = source(nodes, grid, col, row, input.port.role, rng) {
                    let wire = Wire { from, to: (to, i as u16), role: input.port.role, route: Vec::new() };
                    candidates.push((u8::from(input.widget.is_some()), rng.next(), wire));
                }
            }
        }
    }
    candidates.sort_by_key(|(p, t, _)| (*p, *t));
    let mut wires: Vec<Wire> = candidates.into_iter().take(wires_of(nodes.len())).map(|(_, _, w)| w).collect();
    wires.sort_by_key(|w| (w.to.0, w.to.1));
    let mut reroutes = Vec::new();
    let pitch = pitch().0;
    for (i, w) in wires.iter_mut().enumerate() {
        let (a, b) = (&nodes[w.from.0 as usize], &nodes[w.to.0 as usize]);
        // Long links get a reroute dot in the column gap after the source (every third one).
        if b.pos.x - a.pos.x > pitch * 1.5 && i % 3 == 0 {
            let x = a.pos.x + a.width + tk::size(Size::NodeColumnGap) / 2.0;
            let y = (geometry::socket_anchor(a, super::model::Side::Output, w.from.1 as usize).y
                + geometry::socket_anchor(b, super::model::Side::Input, w.to.1 as usize).y)
                / 2.0;
            w.route.push(reroutes.len() as u32);
            reroutes.push(Reroute { id: format!("r_{:04}", reroutes.len()).into(), pos: point(x, y), role: w.role });
        }
    }
    (wires, reroutes)
}

/// An output of `role` in one of the three previous columns, near the same row.
fn source(nodes: &[CanvasNode], grid: &[Vec<u32>], col: usize, row: usize, role: SocketRole, rng: &mut Rng) -> Option<(u32, u16)> {
    let mut found = Vec::new();
    for back in 1..=3.min(col) {
        let column = &grid[col - back];
        for &ix in &column[row.saturating_sub(3).min(column.len())..(row + 4).min(column.len())] {
            for (o, p) in nodes[ix as usize].outputs.iter().enumerate() {
                if p.role == role {
                    found.push((ix, o as u16));
                }
            }
        }
        if !found.is_empty() {
            break;
        }
    }
    (!found.is_empty()).then(|| found[rng.below(found.len())])
}

fn frames(nodes: &[CanvasNode], grid: &[Vec<u32>]) -> Vec<Frame> {
    let (bw, bh) = FRAME_BLOCK;
    let pad = tk::space(Space::L);
    let mut out = Vec::new();
    for bx in 0..grid.len() / bw {
        for by in 0..grid[0].len() / bh {
            if (bx + by) % 2 == 1 {
                continue;
            }
            let members = (bx * bw..(bx + 1) * bw).flat_map(|c| grid[c].iter().skip(by * bh).take(bh).copied());
            let mut bounds: Option<Bounds<f32>> = None;
            for ix in members {
                let b = geometry::node_bounds(&nodes[ix as usize]);
                bounds = Some(bounds.map_or(b, |acc| acc.union(&b)));
            }
            let Some(b) = bounds else { continue };
            let top = geometry::title_band() + pad;
            let rect = Bounds::from_corners(point(b.origin.x - pad, b.origin.y - top), point(b.right() + pad, b.bottom() + pad));
            let label = ((bx + by) % 8 + 1) as u8;
            out.push(Frame { id: format!("f_{:02}", out.len()).into(), bounds: rect, title: format!("Stage {} · block {}", bx + 1, by + 1).into(), label, locked: false, mode: Default::default(), grown: 0.0 });
        }
    }
    out
}
