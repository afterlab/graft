//! What the minimap shows and how it is drawn: every frame, wire and node of the scope on screen, and what each node
//! does in a run. `Plan` holds all of it in map pixels and is made once per change of the graph, of a node's state or of
//! the map's size; a frame of a pan only draws it again with the view's frame in another place. The map is always the
//! whole content, so nothing on it moves while the view does. The card around it is `map_card`.

use gpui_kit::*;
use graft_tokens::activity::ActivityPhase;
use graft_tokens::{self as tk, ColorRole, Rgba, SocketRole, canvas::minimap as mm};
use std::cell::RefCell;
use std::collections::HashSet;

use super::activity::Activity;
use super::geometry;
use super::model::{CanvasGraph, Side, Socket};
use crate::theme::{self, scaled, ui_scale};

/// What a block looks like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// It never ran: grey, with a stripe in the colour of its first output.
    Plain(Option<SocketRole>),
    /// The colour the user gave it.
    Label(u8),
    /// It waits, or its run ended before it.
    Waiting,
    Cached,
    Done,
    Cancelled,
    /// With the whole percent it has done.
    Running(u8),
    Failed,
}

impl Look {
    /// Every node's look, in the order of the graph.
    pub fn of_all(graph: &CanvasGraph, activity: &Activity) -> Vec<Look> {
        let look = |(ix, node): (usize, &super::model::CanvasNode)| match activity.nodes.get(&(ix as u32)) {
            Some(v) => match v.phase {
                ActivityPhase::Queued | ActivityPhase::Skipped => Look::Waiting,
                ActivityPhase::Running => Look::Running((v.frac.unwrap_or(0.0) * 100.0) as u8),
                ActivityPhase::Cached => Look::Cached,
                ActivityPhase::Done => Look::Done,
                ActivityPhase::Failed => Look::Failed,
                ActivityPhase::Cancelled => Look::Cancelled,
            },
            None if node.failed() => Look::Failed,
                // A run is on the map and has not come here.
                None if !activity.nodes.is_empty() => Look::Waiting,
            None => node.label.map_or(Look::Plain(node.outputs.first().map(|o| o.role)), Look::Label),
        };
        graph.nodes.iter().enumerate().map(look).collect()
    }

    /// Drawn over the dimming, and a click on it goes there.
    pub fn stands_out(self) -> bool {
        matches!(self, Look::Running(_) | Look::Failed)
    }

    fn ink(self) -> Rgba {
        let over = |role: ColorRole, share: f32| tk::color(ColorRole::SurfaceSunken).mix(tk::color(role), share);
        let clear = tk::high_contrast();
        match self {
            Look::Plain(_) => over(ColorRole::Muted, mm::REST),
            Look::Label(l) => tk::color(ColorRole::Label(l)),
            Look::Waiting => tk::color(ColorRole::Field),
            Look::Cached => over(ColorRole::Label(5), if clear { 1.0 } else { mm::CACHED }),
            Look::Done => over(ColorRole::Ok, if clear { 1.0 } else { mm::DONE }),
            Look::Cancelled => over(ColorRole::Warn, if clear { 1.0 } else { mm::DONE }),
            Look::Running(_) => over(ColorRole::AccentHover, mm::TO_DO),
            Look::Failed => tk::color(ColorRole::Error),
        }
    }
}

/// One direction of the graph with its long empty stretches folded to `FOLD`.
#[derive(Clone, Debug, PartialEq)]
struct Axis {
    /// Places in the graph and where they are once folded, both from low to high. Past the ends nothing is folded.
    knots: Vec<(f32, f32)>,
}

impl Axis {
    /// `taken`: from where to where each thing reaches.
    fn new(from: f32, to: f32, mut taken: Vec<(f32, f32)>) -> Self {
        taken.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut knots, mut end, mut out) = (vec![(from, 0.0)], from, 0.0);
        for (a, b) in taken.into_iter().chain([(to, to)]) {
            if a - end > mm::FOLD {
                knots.extend([(end, end - from - out), (a, end - from - out + mm::FOLD)]);
                out += a - end - mm::FOLD;
            }
            end = end.max(b);
        }
        knots.push((end, end - from - out));
        Self { knots }
    }

    fn length(&self) -> f32 {
        self.knots.last().map_or(0.0, |k| k.1)
    }

    fn fold(&self, v: f32) -> f32 {
        Self::between(self.knots.iter().copied(), v)
    }

    fn unfold(&self, v: f32) -> f32 {
        Self::between(self.knots.iter().map(|(a, b)| (*b, *a)), v)
    }

    fn between(knots: impl Iterator<Item = (f32, f32)>, v: f32) -> f32 {
        let mut before: Option<(f32, f32)> = None;
        for (a, b) in knots {
            match before {
                None if v <= a => return b + v - a,
                Some((a0, b0)) if v <= a => return if a > a0 { b0 + (v - a0) * (b - b0) / (a - a0) } else { b },
                _ => before = Some((a, b)),
            }
        }
        before.map_or(v, |(a, b)| b + v - a)
    }
}

/// Between two places on the map (px from its corner) and the graph.
#[derive(Clone, Debug, PartialEq)]
struct Map {
    scale: f32,
    origin: Point<f32>,
    x: Axis,
    y: Axis,
}

impl Map {
    /// The whole of `world` in the middle of a map of `size`, never larger than `SCALE_MAX`. `taken`: what is in it.
    fn new(world: Bounds<f32>, taken: &[Bounds<f32>], size: gpui_kit::Size<f32>) -> Self {
        let x = Axis::new(world.left(), world.right(), taken.iter().map(|b| (b.left(), b.right())).collect());
        let y = Axis::new(world.top(), world.bottom(), taken.iter().map(|b| (b.top(), b.bottom())).collect());
        let pad = 2.0 * mm::PAD * ui_scale();
        let (w, h) = ((size.width - pad).max(1.0), (size.height - pad).max(1.0));
        let scale = (w / x.length().max(1.0)).min(h / y.length().max(1.0)).min(mm::SCALE_MAX * ui_scale());
        let origin = point((size.width - x.length() * scale) / 2.0, (size.height - y.length() * scale) / 2.0);
        Self { scale, origin, x, y }
    }

    fn place(&self, p: Point<f32>) -> Point<f32> {
        point(self.origin.x + self.x.fold(p.x) * self.scale, self.origin.y + self.y.fold(p.y) * self.scale)
    }

    fn graph_at(&self, p: Point<f32>) -> Point<f32> {
        point(self.x.unfold((p.x - self.origin.x) / self.scale), self.y.unfold((p.y - self.origin.y) / self.scale))
    }

    fn rect(&self, b: Bounds<f32>) -> Bounds<f32> {
        Bounds::from_corners(self.place(b.origin), self.place(b.bottom_right()))
    }
}

struct Block {
    at: Bounds<f32>,
    look: Look,
}

/// What a plan was made for.
#[derive(Clone, Debug, PartialEq)]
pub struct Made {
    pub generation: u64,
    /// The size of the map.
    pub size: gpui_kit::Size<Pixels>,
    pub looks: std::rc::Rc<Vec<Look>>,
}

/// Shapes in window pixels with their colours.
type Shapes = Vec<(gpui_kit::Path, Rgba)>;

/// The map of one scope.
pub struct Plan {
    pub made: Made,
    map: Map,
    content: Bounds<f32>,
    frames: Vec<(Bounds<f32>, u8)>,
    wires: Vec<[Point<f32>; 4]>,
    blocks: Vec<Block>,
    /// Running and failed nodes.
    top: Vec<u32>,
    /// The wires, and the blocks of a large workflow by their look, as shapes at the place the map was drawn last.
    shapes: RefCell<Option<(Point<Pixels>, Shapes)>>,
}

fn least(b: Bounds<f32>) -> Bounds<f32> {
    let side = mm::BLOCK_MIN * ui_scale();
    Bounds::new(b.origin, size(b.size.width.max(side), b.size.height.max(side)))
}

impl Plan {
    /// `content`: everything the scope holds; `notes`: its notes with their colours.
    pub fn new(graph: &CanvasGraph, content: Bounds<f32>, notes: Vec<(Bounds<f32>, u8)>, made: Made) -> Self {
        let frames: Vec<(Bounds<f32>, u8)> = graph.frames.iter().map(|f| (f.bounds, f.label)).chain(notes).collect();
        let taken: Vec<Bounds<f32>> = graph.nodes.iter().map(geometry::node_bounds).chain(frames.iter().map(|f| f.0)).collect();
        let map = Map::new(content, &taken, size(f32::from(made.size.width), f32::from(made.size.height)));
        let blocks: Vec<Block> = graph.nodes.iter().zip(made.looks.iter()).map(|(n, look)| Block { at: least(map.rect(geometry::node_bounds(n))), look: *look }).collect();
        let few = graph.nodes.len() <= mm::WIRE_NODES;
        let curve = |w: &super::model::Wire| {
            let end = |(node, index): (u32, u16), side| map.place(geometry::anchor(&graph.nodes, Socket { node, side, index }));
            let (a, b) = (end(w.from, Side::Output), end(w.to, Side::Input));
            let bend = ((b.x - a.x).abs() / 2.0).max(4.0 * ui_scale());
            [a, point(a.x + bend, a.y), point(b.x - bend, b.y), b]
        };
        Self {
            content,
            frames: frames.into_iter().map(|(b, l)| (map.rect(b), l)).collect(),
            wires: graph.wires.iter().filter(|_| few).map(curve).collect(),
            top: (0..blocks.len() as u32).filter(|i| blocks[*i as usize].look.stands_out()).collect(),
            blocks,
            map,
            made,
            shapes: RefCell::default(),
        }
    }

    /// The graph point that is `by` map pixels from where the map shows `from`.
    pub fn moved(&self, from: Point<f32>, by: Point<f32>) -> Point<f32> {
        let to = self.map.graph_at(self.map.place(from) + by);
        // A move along one side leaves the other exactly as it is.
        point(if by.x == 0.0 { from.x } else { to.x }, if by.y == 0.0 { from.y } else { to.y })
    }

    /// The graph point under a place on the map.
    pub fn graph_at(&self, p: Point<f32>) -> Point<f32> {
        self.map.graph_at(p)
    }

    /// The node under a place on the map; a running or failed one with some room around it.
    pub fn node_at(&self, p: Point<f32>) -> Option<u32> {
        let near = |i: &u32, room: f32| self.blocks[*i as usize].at.dilate(room * ui_scale()).contains(&p);
        let top = self.top.iter().rev().find(|i| near(i, 2.0) || self.mark(**i).is_some_and(|m| m.contains(&p)));
        top.copied().or_else(|| (0..self.blocks.len() as u32).rev().find(|i| near(i, 0.5)))
    }

    pub fn look(&self, node: u32) -> Option<Look> {
        self.blocks.get(node as usize).map(|b| b.look)
    }

    /// Where the map shows a node.
    #[cfg(test)]
    pub fn block(&self, node: u32) -> Bounds<f32> {
        self.blocks[node as usize].at
    }

    /// The disc with a cross on the corner of a failed node.
    fn mark(&self, node: u32) -> Option<Bounds<f32>> {
        let b = self.blocks.get(node as usize).filter(|b| b.look == Look::Failed)?;
        let d = mm::MARK * ui_scale();
        Some(Bounds::new(point(b.at.right() - d / 2.0, b.at.top() - d / 2.0), size(d, d)))
    }

    /// The frame around what the canvas shows; none when that is everything. It never leaves the map.
    pub fn view(&self, visible: Bounds<f32>) -> Option<Bounds<f32>> {
        if visible.contains(&self.content.origin) && visible.contains(&self.content.bottom_right()) {
            return None;
        }
        let edge = 2.0 * ui_scale();
        let (w, h) = (f32::from(self.made.size.width), f32::from(self.made.size.height));
        let r = self.map.rect(visible);
        let part = |from: f32, to: f32, least: f32, room: f32| {
            let least = least * ui_scale();
            let (from, to) = (from.clamp(edge, room - edge), to.clamp(edge, room - edge));
            let from = from.min(room - edge - least);
            (from.max(edge), (to - from).max(least))
        };
        let (x, w) = part(r.left(), r.right(), mm::VIEW_MIN[0], w);
        let (y, h) = part(r.top(), r.bottom(), mm::VIEW_MIN[1], h);
        Some(Bounds::new(point(x, y), size(w, h)))
    }

    /// The nodes that run and that failed.
    pub fn count(&self, what: fn(Look) -> bool) -> usize {
        self.blocks.iter().filter(|b| what(b.look)).count()
    }

    fn many(&self) -> bool {
        self.blocks.len() > mm::SINGLE_NODES
    }

    fn shapes_at(&self, at: Point<Pixels>) -> Shapes {
        let to = |p: Point<f32>| point(at.x + px(p.x), at.y + px(p.y));
        let mut out = Vec::new();
        if !self.wires.is_empty() {
            let mut path = PathBuilder::stroke(theme::px_size(tk::Size::Hairline));
            for [a, b, c, d] in &self.wires {
                path.move_to(to(*a));
                path.cubic_bezier_to(to(*d), to(*b), to(*c));
            }
            let share = if tk::high_contrast() { mm::WIRE_CLEAR } else { mm::WIRE };
            out.extend(path.build().ok().map(|p| (p, tk::color(ColorRole::Muted).with_alpha(share))));
        }
        if self.many() {
            let mut inks: Vec<(Rgba, PathBuilder)> = Vec::new();
            for b in self.blocks.iter().filter(|b| !b.look.stands_out()) {
                let ink = b.look.ink();
                let i = inks.iter().position(|(i, _)| *i == ink).unwrap_or_else(|| {
                    inks.push((ink, PathBuilder::fill()));
                    inks.len() - 1
                });
                let (a, c) = (to(b.at.origin), to(b.at.bottom_right()));
                inks[i].1.add_polygon(&[a, point(c.x, a.y), c, point(a.x, c.y)], true);
            }
            out.extend(inks.into_iter().filter_map(|(ink, path)| Some((path.build().ok()?, ink))));
        }
        out
    }

    /// Draws the map in `area`. `view`: the frame around what the canvas shows, and whether it is held.
    pub fn paint(&self, window: &mut Window, area: Bounds<Pixels>, view: Option<(Bounds<f32>, bool)>, selected: &HashSet<u32>) {
        let to = |b: Bounds<f32>| Bounds::new(point(area.left() + px(b.left()), area.top() + px(b.top())), size(px(b.size.width), px(b.size.height)));
        let flat = |window: &mut Window, b: Bounds<f32>, round: f32, ink: Rgba, line: f32, edge: Rgba| {
            window.paint_quad(quad(to(b), Corners::all(scaled(round)), theme::hsla(ink), Edges::all(scaled(line)), theme::hsla(edge), BorderStyle::Solid));
        };
        for (b, label) in &self.frames {
            let ink = tk::color(ColorRole::Label(*label));
            flat(window, *b, 2.0, ink.with_alpha(mm::FRAME_FILL), 1.0, ink.with_alpha(mm::FRAME_LINE));
        }
        let mut kept = self.shapes.borrow_mut();
        if kept.as_ref().is_none_or(|(at, _)| *at != area.origin) {
            *kept = Some((area.origin, self.shapes_at(area.origin)));
        }
        for (path, ink) in kept.iter().flat_map(|(_, shapes)| shapes) {
            window.paint_path(path.clone(), theme::hsla(*ink));
        }
        if !self.many() {
            for b in self.blocks.iter().filter(|b| !b.look.stands_out()) {
                self.paint_block(window, b, &flat);
            }
        }
        if let Some((view, _)) = view {
            // Around the frame, not over the card's round corners.
            let all = Bounds::new(point(0.0, 0.0), size(f32::from(area.size.width), f32::from(area.size.height))).dilate(-mm::PAD * ui_scale() / 2.0);
            let shade = tk::color(ColorRole::SurfaceSunken).with_alpha(if self.many() || self.wires.is_empty() && self.blocks.len() > mm::WIRE_NODES { mm::DIM_MANY } else { mm::DIM });
            let sides = [
                Bounds::from_corners(all.origin, point(all.right(), view.top())),
                Bounds::from_corners(point(all.left(), view.bottom()), all.bottom_right()),
                Bounds::from_corners(point(all.left(), view.top()), point(view.left(), view.bottom())),
                Bounds::from_corners(point(view.right(), view.top()), point(all.right(), view.bottom())),
            ];
            for side in sides.into_iter().filter(|s| s.size.width > 0.0 && s.size.height > 0.0) {
                window.paint_quad(fill(to(side), theme::hsla(shade)));
            }
        }
        for i in &self.top {
            self.paint_block(window, &self.blocks[*i as usize], &flat);
        }
        let none = tk::color(ColorRole::Accent).with_alpha(0.0);
        for i in selected {
            let Some(b) = self.blocks.get(*i as usize) else { continue };
            // Outside the ring of a running one.
            let rings = if matches!(b.look, Look::Running(_)) { 2.0 } else { 1.0 };
            let room = rings * (mm::RING_GAP + mm::RING) * ui_scale();
            flat(window, b.at.dilate(room), mm::VIEW_RADIUS, none, mm::RING, tk::color(ColorRole::AccentHover));
        }
        if let Some((view, held)) = view {
            let clear = held || tk::high_contrast();
            let ink = tk::color(ColorRole::Foreground).with_alpha(if clear { 1.0 } else { mm::VIEW_ALPHA });
            flat(window, view, mm::VIEW_RADIUS, none, if held { mm::VIEW_LINE_HELD } else { mm::VIEW_LINE }, ink);
        }
        for i in &self.top {
            let Some(mark) = self.mark(*i) else { continue };
            flat(window, mark, mm::MARK / 2.0, tk::color(ColorRole::Error), mm::RING, tk::color(ColorRole::SurfaceSunken));
            let (c, arm) = (to(mark).center(), scaled(mm::MARK_ARM));
            let mut cross = PathBuilder::stroke(scaled(mm::RING));
            for down in [arm, -arm] {
                cross.move_to(point(c.x - arm, c.y - down));
                cross.line_to(point(c.x + arm, c.y + down));
            }
            if let Ok(cross) = cross.build() {
                window.paint_path(cross, theme::hsla(tk::color(ColorRole::CanvasWhite)));
            }
        }
    }

    fn paint_block(&self, window: &mut Window, b: &Block, flat: &impl Fn(&mut Window, Bounds<f32>, f32, Rgba, f32, Rgba)) {
        let from = mm::STRIPE_FROM.map(|v| v * ui_scale());
        let round = if b.at.size.width > from[0] { mm::BLOCK_RADIUS } else { 0.0 };
        let ink = b.look.ink();
        let none = ink.with_alpha(0.0);
        match b.look {
            Look::Waiting => {
                let edge = if tk::high_contrast() { ColorRole::Foreground } else { ColorRole::BorderHover };
                flat(window, b.at, round, ink, mm::THIN, tk::color(edge));
            }
            Look::Plain(Some(role)) if b.at.size.width >= from[0] && b.at.size.height >= from[1] => {
                flat(window, b.at, round, ink, 0.0, none);
                let stripe = Bounds::new(b.at.origin, size(b.at.size.width, mm::STRIPE * ui_scale()));
                flat(window, stripe, 1.0, tk::socket(role), 0.0, none);
            }
            Look::Running(percent) => {
                flat(window, b.at, round, ink, 0.0, none);
                let done = Bounds::new(b.at.origin, size(b.at.size.width * f32::from(percent) / 100.0, b.at.size.height));
                let lit = tk::color(ColorRole::AccentHover);
                if percent > 0 {
                    flat(window, done, 1.0, lit, 0.0, none);
                }
                flat(window, b.at.dilate((mm::RING_GAP + mm::RING) * ui_scale()), mm::VIEW_RADIUS, none, mm::RING, lit);
            }
            _ => flat(window, b.at, round, ink, 0.0, none),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Block, Look, Made, Map, Plan, least, mm};
    use gpui_kit::{Bounds, point, px, size};
    use std::cell::RefCell;

    fn plan(nodes: &[(f32, f32)]) -> Plan {
        let content = Bounds::from_corners(point(0.0, 0.0), point(4000.0, 1400.0));
        let map = Map::new(content, &[content], size(238.0, 140.0));
        let blocks = nodes.iter().map(|(x, y)| Block { at: least(map.rect(Bounds::new(point(*x, *y), size(275.0, 400.0)))), look: Look::Plain(None) }).collect();
        let made = Made { generation: 0, size: size(px(238.0), px(140.0)), looks: Default::default() };
        Plan { made, map, content, frames: Vec::new(), wires: Vec::new(), blocks, top: Vec::new(), shapes: RefCell::default() }
    }

    #[test]
    fn everything_in_view_has_no_frame() {
        let p = plan(&[]);
        assert_eq!(p.view(Bounds::from_corners(point(-100.0, -100.0), point(5000.0, 2000.0))), None);
        assert!(p.view(Bounds::from_corners(point(100.0, -100.0), point(5000.0, 2000.0))).is_some());
    }

    #[test]
    fn the_frame_never_leaves_the_map_and_never_gets_too_small() {
        let p = plan(&[]);
        let map = Bounds::new(point(0.0, 0.0), size(238.0, 140.0));
        for (x, y, w) in [(1000.0, 500.0, 1000.0), (-9000.0, -9000.0, 500.0), (90_000.0, 90_000.0, 500.0), (2000.0, 700.0, 10.0), (3990.0, 1390.0, 5.0)] {
            let r = p.view(Bounds::new(point(x, y), size(w, w))).unwrap();
            assert!(map.contains(&r.origin) && map.contains(&r.bottom_right()), "{r:?}");
            assert!(r.size.width >= mm::VIEW_MIN[0] && r.size.height >= mm::VIEW_MIN[1], "{r:?}");
        }
    }

    #[test]
    fn a_small_workflow_stays_small() {
        let all = Bounds::new(point(0.0, 0.0), size(275.0, 200.0));
        let map = Map::new(all, &[all], size(238.0, 140.0));
        assert_eq!(map.scale, mm::SCALE_MAX);
        assert_eq!(map.place(point(137.5, 100.0)), point(119.0, 70.0), "in the middle");
    }

    #[test]
    fn far_apart_nodes_stay_large_enough_to_read() {
        let node = |x: f32, y: f32| Bounds::new(point(x, y), size(275.0, 400.0));
        // Two groups, 9,000 units one under the other, and one node far to the right.
        let all = [node(0.0, 0.0), node(400.0, 0.0), node(0.0, 9400.0), node(400.0, 9400.0), node(8000.0, 9400.0)];
        let content = Bounds::from_corners(point(0.0, 0.0), point(8275.0, 9800.0));
        let map = Map::new(content, &all, size(238.0, 140.0));
        for b in all {
            let at = map.rect(b);
            assert!(at.size.width >= 12.0 && at.size.height >= 18.0, "{at:?}");
            let back = map.graph_at(at.center());
            assert!((back.x - b.center().x).abs() < 1.0 && (back.y - b.center().y).abs() < 1.0, "{back:?}");
        }
        // Order stays, also in the empty stretch, and past the content nothing is folded.
        let y = |v: f32| map.place(point(0.0, v)).y;
        assert!(y(400.0) < y(3000.0) && y(3000.0) < y(9000.0) && y(9000.0) < y(9400.0));
        assert!((map.graph_at(map.place(point(-500.0, 12_000.0))).y - 12_000.0).abs() < 2.0);
    }

    #[test]
    fn a_place_on_the_map_is_a_place_in_the_graph() {
        let p = plan(&[(0.0, 0.0), (3000.0, 500.0)]);
        let c = p.block(1).center();
        assert_eq!((p.node_at(c), p.node_at(point(1.0, 1.0))), (Some(1), None));
        let g = p.graph_at(c);
        assert!((g.x - 3137.5).abs() < 0.1 && (g.y - 700.0).abs() < 0.1, "{g:?}");
    }
}
