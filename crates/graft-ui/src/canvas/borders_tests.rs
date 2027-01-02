//! The border of a card, drawn in a real (test) window and sampled pixel by pixel: one border of one colour
//! and one thickness along all four sides and around the corners, whatever the card shows, at the zooms and
//! display scales people use.

use super::model::Side;
use super::stage::Stage;
use super::view::CanvasView;
use super::{geometry, project};
use gpui_kit::{BorderStyle, Hsla, Rgba, TestAppContext, px, size};
use graft_engine::{JobId, NodeRunState, OutputKind, OutputRecord, RunEvent};
use graft_graph::{ChangeSet, GraphDoc, Item, Scope, SelectOp};
use graft_tokens::{self as tk, ColorRole};
use graft_types::NodeId;
use serde_json::json;

const PHASES: [&str; 10] = ["idle", "queued", "steps", "sweep", "cached", "done", "failed", "cancelled", "skipped", "waiting"];
const KINDS: [&str; 5] = ["plain", "muted", "bypassed", "locked", "collapsed"];
const ZOOMS: [f32; 5] = [0.45, 0.6, 1.0, 1.5, 2.0];
const SCALES: [f32; 3] = [1.0, 1.5, 2.0];
/// Cards stand this far apart (graph units), so a glow never reaches a neighbour's border.
const PITCH: [f32; 2] = [420.0, 340.0];

fn id(phase: &str, kind: &str) -> String {
    format!("n_{phase}_{kind}")
}

/// One card per phase and kind, all in one document.
fn sheet() -> GraphDoc {
    let (mut nodes, mut places) = (serde_json::Map::new(), serde_json::Map::new());
    for (x, phase) in PHASES.iter().enumerate() {
        for (y, kind) in KINDS.iter().enumerate() {
            let mode = match *kind {
                "muted" => "muted",
                "bypassed" => "bypass",
                _ => "active",
            };
            nodes.insert(id(phase, kind), json!({"type": "graft.std@1.0/StringConcat", "mode": mode, "inputs": {"parts.0": {"value": "a"}}}));
            places.insert(id(phase, kind), json!({"pos": [x as f32 * PITCH[0], y as f32 * PITCH[1]], "collapsed": *kind == "collapsed"}));
        }
    }
    let mut doc = GraphDoc::new("Borders");
    doc.nodes = serde_json::from_value(nodes.into()).unwrap();
    doc.layout = serde_json::from_value(json!({"root": {"nodes": places}})).unwrap();
    doc
}

fn run_events(phase: &str, node: String) -> Vec<RunEvent> {
    let job = JobId("job".into());
    let state = |state| RunEvent::NodeState { job: job.clone(), node: node.clone(), state };
    let running = |step, total| NodeRunState::Running { step, total, activity: String::new() };
    match phase {
        "idle" => Vec::new(),
        "queued" => vec![state(NodeRunState::Queued)],
        "steps" => vec![state(running(12, 28))],
        "sweep" => vec![state(running(0, 0))],
        "cached" => vec![state(NodeRunState::Cached)],
        "done" => vec![state(NodeRunState::Done { ms: 1 })],
        "failed" => vec![state(NodeRunState::Failed { message: "it broke".into() })],
        "cancelled" => vec![state(NodeRunState::Cancelled)],
        "skipped" => vec![state(NodeRunState::Skipped)],
        _ => {
            let record = OutputRecord {
                job: job.clone(),
                node: node.clone(),
                port: "images".into(),
                index: 0,
                path: "candidate.png".into(),
                mime: "image/png".into(),
                bytes: 1,
                width: Some(8),
                height: Some(8),
                duration_ms: None,
                kind: OutputKind::Preview,
                manifest: Default::default(),
                meta: Default::default(),
                text: None,
                removed: false,
            };
            vec![RunEvent::NodeOutputs { job: job.clone(), node: node.clone(), outputs: vec![record] }, state(NodeRunState::Skipped)]
        }
    }
}

type Px = [f32; 3];

fn near(a: Px, b: Px) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 2.5 / 255.0)
}

fn over(under: Px, ink: Hsla) -> Px {
    let c = Rgba::from(ink);
    [c.r, c.g, c.b].iter().zip(under).map(|(c, u)| c * ink.a + u * (1.0 - ink.a)).collect::<Vec<_>>().try_into().unwrap()
}

/// One filled or bordered box of the frame, in device pixels.
#[derive(Clone, Copy)]
struct Shape {
    rect: [f32; 4],
    mask: [f32; 4],
    radii: [f32; 4],
    widths: [f32; 4],
    fill: Option<Hsla>,
    border: Hsla,
    dashed: bool,
}

/// What the window drew: its boxes in order (text, icons and shadows are left out).
struct Frame(Vec<Shape>);

impl Frame {
    /// The boxes that can show in `card` or as far from it as its border is looked at: the same colours there, from a fiftieth of them.
    fn around(&self, card: &Card) -> Frame {
        let far = card.reach.0 as f32 + 2.0;
        let [l, t, r, b] = card.rect;
        let meets = |s: &[f32; 4]| s[0] < r + far && s[2] > l - far && s[1] < b + far && s[3] > t - far;
        Frame(self.0.iter().filter(|s| meets(&s.rect) && meets(&s.mask)).copied().collect())
    }

    /// The colour of the device pixel whose corner is `(x, y)`.
    fn at(&self, x: f32, y: f32) -> Px {
        let (x, y) = (x + 0.5, y + 0.5);
        let inside = |r: &[f32; 4]| x > r[0] && x < r[2] && y > r[1] && y < r[3];
        let mut out = [0.0; 3];
        for s in self.0.iter().filter(|s| inside(&s.rect) && inside(&s.mask)) {
            let [l, t, r, b] = s.rect;
            let (left, top) = (x - l < r - x, y - t < b - y);
            let radius = s.radii[match (left, top) {
                (true, true) => 0,
                (false, true) => 1,
                (false, false) => 2,
                (true, false) => 3,
            }];
            let (dx, dy) = (if left { x - l } else { r - x }, if top { y - t } else { b - y });
            let (wx, wy) = (if left { s.widths[3] } else { s.widths[1] }, if top { s.widths[0] } else { s.widths[2] });
            let (edge, round) = if dx < radius && dy < radius {
                (radius - (radius - dx).hypot(radius - dy), true)
            } else {
                (dx.min(dy), false)
            };
            if edge < 0.0 {
                continue;
            }
            if let Some(fill) = s.fill {
                out = over(out, fill);
            }
            let bordered = if round { edge < wx.max(wy) } else { dx < wx || dy < wy };
            // A dash is two widths long, the gap after it one.
            let along = if dy < wy { x - l } else { y - t };
            let gap = s.dashed && (along / wx.max(1.0)).rem_euclid(3.0) >= 2.0;
            if bordered && !gap {
                out = over(out, s.border);
            }
        }
        out
    }
}

/// The sheet in a window, with a run behind it.
fn open(cx: &mut TestAppContext) -> Stage<'_> {
    let mut stage = Stage::open(sheet(), None, cx);
    stage.act(|v, _, cx| {
        for phase in PHASES {
            for kind in KINDS {
                for e in run_events(phase, id(phase, kind)) {
                    v.runs.apply(&e);
                }
            }
        }
        v.refresh(cx);
    });
    stage
}

/// Shows the whole sheet at `zoom` on a display of `scale`, off the pixel grid by a fraction.
fn look(stage: &mut Stage, zoom: f32, scale: f32) {
    let area = [PHASES.len() as f32 * PITCH[0], KINDS.len() as f32 * PITCH[1]];
    stage.cx.simulate_scale_factor_change(scale);
    stage.cx.simulate_resize(size(px(area[0] * zoom + 400.0), px(area[1] * zoom + 400.0)));
    // The canvas keeps its content in place when it changes size: let it, before the view is set.
    stage.settle();
    stage.look([area[0] / 2.0 - 37.3, area[1] / 2.0 - 41.7], zoom);
}

fn frame(stage: &mut Stage) -> Frame {
    stage.settle();
    let quads = stage.cx.update(|window, _| window.painted_quads());
    Frame(
        quads
            .iter()
            .map(|q| {
                let corners = |b: &gpui_kit::Bounds<gpui_kit::ScaledPixels>| [b.left(), b.top(), b.right(), b.bottom()].map(|v| v.0);
                let (c, w) = (&q.corner_radii, &q.border_widths);
                let rect = corners(&q.bounds);
                let most = ((rect[2] - rect[0]).min(rect[3] - rect[1]) / 2.0).max(0.0);
                Shape {
                    rect,
                    mask: corners(&q.content_mask.bounds),
                    radii: [c.top_left, c.top_right, c.bottom_right, c.bottom_left].map(|r| r.0.min(most)),
                    widths: [w.top, w.right, w.bottom, w.left].map(|v| v.0),
                    fill: q.background.as_solid().filter(|c| c.a > 0.0),
                    border: q.border_color,
                    dashed: q.border_style == BorderStyle::Dashed,
                }
            })
            .collect(),
    )
}

/// The edge of a card in device pixels, its sockets' places left out.
struct Card {
    rect: [f32; 4],
    radius: f32,
    /// Device pixels that belong to the border at most, outside and inside the edge.
    reach: (i32, i32),
    /// Heights on the left and right side near which a socket sits.
    sockets: [Vec<f32>; 2],
    unit: f32,
    /// The progress bar's rows.
    bar: [f32; 2],
    /// A collapsed running card: the bar lies along its bottom border.
    ends_in_bar: bool,
}

impl Card {
    fn of(v: &CanvasView, node: &str, scale: f32) -> Self {
        let running = ["steps", "sweep"].iter().any(|p| node.contains(p));
        let graph = v.shared.graph.borrow();
        let n = &graph.nodes[graph.find(node).unwrap() as usize];
        let canvas = v.shared.bounds.get().unwrap();
        let r = v.viewport.rect_to_screen(geometry::node_bounds(n), canvas);
        let unit = v.viewport.zoom * scale;
        let device = |p: gpui_kit::Pixels| (f32::from(p) * scale).round();
        let side = |s: Side| {
            let count = if s == Side::Input { n.inputs.len() } else { n.outputs.len() };
            (0..count).map(|i| device(v.viewport.to_screen(geometry::socket_anchor(n, s, i), canvas).y)).collect()
        };
        let band = f32::from(r.top()) * scale + geometry::title_band() * unit;
        Card {
            rect: [r.left(), r.top(), r.right(), r.bottom()].map(device),
            radius: tk::canvas::NODE_RADIUS * unit,
            // One pixel past the widest border: what is inside it there is the card, whatever it shows.
            reach: ((8.0 * unit).ceil() as i32 + 8, (2.0 * scale).max((tk::activity::ACTIVE_EDGE * unit).max(scale).round() / 2.0).ceil() as i32 + 1),
            sockets: [side(Side::Input), side(Side::Output)],
            unit,
            bar: [band - (tk::activity::PROGRESS_HEIGHT + tk::activity::ACTIVE_EDGE) * unit - 3.0 * scale, band + 2.0],
            ends_in_bar: n.collapsed && running,
        }
    }

    /// The colours across the edge at a place along side `s` (0 left, 1 top, 2 right, 3 bottom), from the
    /// outside in.
    fn across(&self, f: &Frame, s: usize, along: f32) -> Vec<Px> {
        (-self.reach.0..self.reach.1)
            .map(|d| {
                let d = d as f32;
                match s {
                    0 => f.at(self.rect[0] + d, along),
                    1 => f.at(along, self.rect[1] + d),
                    2 => f.at(self.rect[2] - 1.0 - d, along),
                    _ => f.at(along, self.rect[3] - 1.0 - d),
                }
            })
            .collect()
    }

    /// Places along side `s`, clear of the corners, the sockets and the progress bar's rows.
    fn places(&self, s: usize) -> Vec<f32> {
        let (from, to) = if s % 2 == 0 { (self.rect[1], self.rect[3]) } else { (self.rect[0], self.rect[2]) };
        let clear = self.radius + 4.0;
        let socket = 9.0 * self.unit + 3.0;
        let steps = 48;
        (0..=steps)
            .map(|i| (from + clear + (to - from - 2.0 * clear - 1.0) * i as f32 / steps as f32).floor())
            .filter(|_| s != 3 || !self.ends_in_bar)
            .filter(|at| s % 2 == 1 || (self.sockets[s / 2].iter().all(|y| (y - at).abs() > socket) && (*at < self.bar[0] || *at > self.bar[1])))
            .collect()
    }
}

/// The border in a profile: the pixels between the canvas outside and the fill inside.
fn border_of(profile: &[Px], canvas: Px) -> (usize, Vec<Px>) {
    let inside = *profile.last().unwrap();
    let Some(from) = profile.iter().position(|c| !near(*c, canvas)) else { return (0, Vec::new()) };
    let to = profile.iter().rposition(|c| !near(*c, inside)).map_or(from, |i| i + 1);
    (from, profile[from..to.max(from)].to_vec())
}

/// What is wrong with the border of `node`, if anything. `rings`: how many colours it may have from the
/// outside in (a running card that is selected wears the selection around its own outline).
fn fault(f: &Frame, card: &Card, rings: usize) -> Option<String> {
    let f = &f.around(card);
    let canvas = over([0.0; 3], crate::theme::color(ColorRole::Canvas));
    let seen: Vec<(usize, f32, usize, Vec<Px>)> = (0..4)
        .flat_map(|s| card.places(s).into_iter().map(move |at| (s, at)))
        .map(|(s, at)| {
            let (from, border) = border_of(&card.across(f, s, at), canvas);
            (s, at, from, border)
        })
        .collect();
    let (_, _, from, border) = seen.iter().find(|(s, ..)| *s == 3).or(seen.first())?.clone();
    if border.is_empty() {
        return Some("no border at all".into());
    }
    let mut colours = border.clone();
    colours.dedup_by(|a, b| near(*a, *b));
    if colours.len() > rings {
        return Some(format!("{} colours side by side in a border {} px thick", colours.len(), border.len()));
    }
    let same = |b: &[Px]| b.len() == border.len() && b.iter().zip(&border).all(|(a, b)| near(*a, *b));
    let side = ["left", "top", "right", "bottom"];
    if let Some((s, at, start, b)) = seen.iter().find(|(_, _, start, b)| *start != from || !same(b)) {
        let along = if s % 2 == 0 { at - card.rect[1] } else { at - card.rect[0] };
        return Some(format!("the {} side is {} px at {along} px along it (from {start}), the bottom {} px (from {from})", side[*s], b.len(), border.len()));
    }
    // Around each corner the same colours come in the same order, and nothing else shows outside them.
    let corners = [(0, 1, 1.0, 1.0), (2, 1, -1.0, 1.0), (2, 3, -1.0, -1.0), (0, 3, 1.0, -1.0)];
    for (x, y, dx, dy) in corners.into_iter().filter(|c| c.1 == 1 || !card.ends_in_bar) {
        let line: Vec<Px> = (-card.reach.0..(card.radius + 2.0) as i32 + card.reach.1 / 2)
            .map(|d| {
                let d = d as f32;
                let at = |edge: f32, dir: f32| if dir > 0.0 { edge + d } else { edge - 1.0 - d };
                f.at(at(card.rect[x], dx), at(card.rect[y], dy))
            })
            .collect();
        let (_, b) = border_of(&line, canvas);
        let mut order = b.clone();
        order.dedup_by(|a, b| near(*a, *b));
        let fits = order.len() == colours.len() && order.iter().zip(&colours).all(|(a, b)| near(*a, *b));
        // A diagonal step is 1.41 px: the count of a ring t thick is t / 1.41, give or take one.
        let want = border.len() as f32 / std::f32::consts::SQRT_2;
        if !fits || (b.len() as f32 - want).abs() > 1.8 {
            return Some(format!("a corner ({} {}) shows {} px in {} colours, the sides {} px in {}", side[x], side[y], b.len(), order.len(), border.len(), colours.len()));
        }
    }
    None
}

/// Every card of the sheet, as drawn now.
fn faults(stage: &mut Stage, what: &str, zoom: f32, scale: f32, selected: bool) -> Vec<String> {
    let frame = frame(stage);
    let mut out = Vec::new();
    for phase in PHASES {
        for kind in KINDS {
            let card = stage.view.read_with(stage.cx, |v, _| Card::of(v, &id(phase, kind), scale));
            let running = matches!(phase, "steps" | "sweep");
            if let Some(why) = fault(&frame, &card, if running && selected { 3 } else { 1 }) {
                out.push(format!("{phase} {kind}{what} at zoom {zoom}, scale {scale}: {why}"));
            }
        }
    }
    out
}

#[track_caller]
fn none(faults: Vec<String>) {
    assert!(faults.is_empty(), "{} borders are wrong, the first:\n{}", faults.len(), faults.iter().take(25).cloned().collect::<Vec<_>>().join("\n"));
}

#[gpui_kit::test]
fn every_card_has_one_even_border(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let nodes = |v: &CanvasView| v.shared.graph.borrow().nodes.iter().filter(|n| !project::is_fixed(&n.id)).map(|n| NodeId::new(n.id.as_ref())).collect::<Vec<_>>();
    let mut wrong = Vec::new();
    for scale in SCALES {
        for zoom in ZOOMS {
            look(&mut stage, zoom, scale);
            for (what, selected, agent) in [("", false, false), (" selected", true, false), (" edited by an agent", false, true), (" selected and edited by an agent", true, true)] {
                stage.view.update(stage.cx, |v, cx| {
                    let all = nodes(v);
                    let items = all.iter().map(|id| Item::Node(Scope::Root, id.clone())).collect();
                    v.select(if selected { SelectOp::Set(items) } else { SelectOp::Clear }, cx);
                    v.agent = Default::default();
                    if agent {
                        v.agent.mark(&ChangeSet { nodes_added: all.into_iter().map(|id| (Scope::Root, id)).collect(), ..Default::default() });
                    }
                });
                wrong.extend(faults(&mut stage, what, zoom, scale, selected));
            }
        }
    }
    none(wrong);
}

#[gpui_kit::test]
fn the_border_stays_even_under_the_pointer(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    let mut wrong = Vec::new();
    for (zoom, scale) in [(0.45, 1.0), (0.6, 1.5), (1.0, 1.0), (1.5, 1.5), (2.0, 2.0)] {
        look(&mut stage, zoom, scale);
        for phase in PHASES {
            stage.view.update(stage.cx, |v, cx| {
                let ix = v.shared.graph.borrow().find(&id(phase, "plain"));
                v.hover.node = ix;
                cx.notify();
            });
            let frame = frame(&mut stage);
            let card = stage.view.read_with(stage.cx, |v, _| Card::of(v, &id(phase, "plain"), scale));
            wrong.extend(fault(&frame, &card, 1).map(|why| format!("{phase} hovered at zoom {zoom}, scale {scale}: {why}")));
        }
    }
    none(wrong);
}

/// The progress bar runs from the border's inside on the left to its inside on the right.
#[gpui_kit::test]
fn the_progress_bar_meets_the_border(cx: &mut TestAppContext) {
    let mut stage = open(cx);
    for scale in SCALES {
        for zoom in ZOOMS {
            look(&mut stage, zoom, scale);
            let frame = frame(&mut stage);
            for kind in KINDS {
                let card = stage.view.read_with(stage.cx, |v, _| Card::of(v, &id("steps", kind), scale));
                let band = if kind == "collapsed" { card.rect[3] } else { card.rect[1] + geometry::title_band() * card.unit };
                let y = (band - tk::activity::PROGRESS_HEIGHT * card.unit / 2.0).floor();
                // Along the bar's middle row every pixel inside the border is the bar or its track, not the header.
                let header = frame.at(card.rect[0] + (40.0 * card.unit).floor(), (card.rect[1] + 8.0 * card.unit).floor());
                let inset = if kind == "collapsed" { (card.radius * 0.8).ceil() } else { 0.0 };
                for d in 0..(16.0 * card.unit) as i32 {
                    let d = d as f32 + inset;
                    for x in [card.rect[0] + d, card.rect[2] - 1.0 - d] {
                        assert!(!near(frame.at(x, y), header), "{kind} at zoom {zoom}, scale {scale}: the bar stops {d} px from the side");
                    }
                }
            }
        }
    }
}
