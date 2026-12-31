//! Living wires: which wires show data on the move, and since when. While a node runs, dashes flow along the wires
//! that feed it; when it finished, a pulse travels along the wires it feeds. A Set and its Gets, and a bypassed
//! node, hand through what comes in, so both follow them. Nothing here draws (`live` does) and time comes in from
//! outside.

use gpui_kit::*;
use graft_graph::Scope;
use graft_tokens::activity::{self as act, ActivityPhase};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::time::{Duration, Instant};

use super::activity::Activity;
use super::model::{CanvasGraph, Side, Socket};
use super::runpaths;
use super::wires::{self, Shape, WireStyle};

/// Nodes that finished and were not looked at yet, at most (nobody looks while the window is hidden).
const FINISHED_KEPT: usize = 256;

/// The course of a wire, measured, in graph units.
pub struct Track {
    points: Vec<Point<f32>>,
    /// How far along the wire each point is.
    at: Vec<f32>,
    pub bounds: Bounds<f32>,
}

impl Track {
    fn new(points: Vec<Point<f32>>) -> Self {
        let mut at = vec![0.0; points.len()];
        let (mut min, mut max) = (points[0], points[0]);
        for i in 1..points.len() {
            let (a, b) = (points[i - 1], points[i]);
            at[i] = at[i - 1] + (b.x - a.x).hypot(b.y - a.y);
            min = point(min.x.min(b.x), min.y.min(b.y));
            max = point(max.x.max(b.x), max.y.max(b.y));
        }
        Self { points, at, bounds: Bounds::from_corners(min, max) }
    }

    pub fn length(&self) -> f32 {
        self.at.last().copied().unwrap_or(0.0)
    }

    /// The place `s` along the wire.
    pub fn place(&self, s: f32) -> Point<f32> {
        let i = self.at.partition_point(|a| *a <= s).clamp(1, self.at.len() - 1);
        let (from, to) = (self.at[i - 1], self.at[i]);
        let t = if to > from { ((s - from) / (to - from)).clamp(0.0, 1.0) } else { 0.0 };
        let (a, b) = (self.points[i - 1], self.points[i]);
        point(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
    }

    /// The stretch from `from` to `to` along the wire as a line (none where it is not on the wire).
    pub fn stretch(&self, from: f32, to: f32) -> Vec<Point<f32>> {
        let (from, to) = (from.max(0.0), to.min(self.length()));
        if from >= to {
            return Vec::new();
        }
        let inner = self.at.partition_point(|a| *a <= from)..self.at.partition_point(|a| *a < to);
        let mut line = vec![self.place(from)];
        line.extend_from_slice(&self.points[inner]);
        line.push(self.place(to));
        line
    }
}

struct Flow {
    since: Instant,
    /// When its node stopped running: the dashes fade.
    until: Option<Instant>,
    wires: Vec<u32>,
}

/// A pulse on its way along one wire, named by the input it ends in (wire numbers change with the graph).
struct Travel {
    to: (SharedString, SharedString),
    start: Instant,
    time: Duration,
}

/// Which graph the wire numbers belong to, and how its wires are drawn.
type Drawn = (u64, WireStyle);

#[derive(Default)]
pub struct Living {
    scope: Option<Scope>,
    drawn: Option<Drawn>,
    tracks: HashMap<u32, Rc<Track>>,
    /// The wires leaving each node.
    leaving: HashMap<u32, Vec<u32>>,
    /// Per running node (its id): the dashes on the wires that feed it.
    flows: HashMap<SharedString, Flow>,
    travels: Vec<Travel>,
    /// The engine paths of the nodes that finished since the last look.
    finished: Vec<(String, Instant)>,
    /// Groups a node inside finished in, until the whole group is done.
    inside: HashMap<SharedString, Instant>,
    /// When each node last sent a pulse, and when the last one on its way to it arrives.
    sent: HashMap<SharedString, Instant>,
    arrives: HashMap<SharedString, Instant>,
}

/// The wire an input's card hands through to `wire`: a bypassed node passes its first linked input that fits on.
fn handed(graph: &CanvasGraph, node: u32, role: graft_tokens::SocketRole) -> Option<u32> {
    let n = &graph.nodes[node as usize];
    if !n.bypassed {
        return None;
    }
    (0..n.inputs.len()).filter_map(|i| graph.input_link(node, i as u16)).find(|w| graph.wires[*w as usize].role == role)
}

/// The wires that feed `node`, back to the nodes that made the data.
fn feeding(graph: &CanvasGraph, node: u32) -> Vec<u32> {
    let into = |node: u32| (0..graph.nodes[node as usize].inputs.len()).filter_map(move |i| graph.input_link(node, i as u16));
    let mut open: Vec<u32> = into(node).collect();
    let mut found = Vec::new();
    while let Some(w) = open.pop() {
        if found.contains(&w) {
            continue;
        }
        found.push(w);
        let wire = &graph.wires[w as usize];
        open.extend(graph.named.iter().filter(|(_, get)| *get == wire.from.0).flat_map(|(set, _)| into(*set)));
        open.extend(handed(graph, wire.from.0, wire.role));
    }
    found.sort_unstable();
    found
}

impl Living {
    /// A node reported that it finished (its engine path). A cached node never does.
    pub fn finish(&mut self, path: &str, now: Instant) {
        if self.finished.len() < FINISHED_KEPT {
            self.finished.push((path.to_owned(), now));
        }
    }

    #[cfg(test)]
    pub fn waiting(&self) -> usize {
        self.finished.len()
    }

    /// A new run starts: what the last one left behind sends nothing any more.
    pub fn new_run(&mut self) {
        self.finished.clear();
        self.inside.clear();
        self.arrives.clear();
        self.sent.clear();
    }

    /// Takes in what the run shows now. `prefixes`: the paths the nodes on screen run under.
    pub fn update(&mut self, now: Instant, scope: &Scope, graph: &CanvasGraph, drawn: Drawn, activity: &Activity, prefixes: impl FnOnce() -> Vec<String>) {
        if self.scope.as_ref() != Some(scope) {
            *self = Self { scope: Some(scope.clone()), ..Self::default() };
        }
        let redrawn = self.drawn != Some(drawn);
        if redrawn {
            self.drawn = Some(drawn);
            self.tracks.clear();
            self.leaving.clear();
            for (i, w) in graph.wires.iter().enumerate() {
                self.leaving.entry(w.from.0).or_default().push(i as u32);
            }
        }
        let running: HashSet<u32> = activity.nodes.iter().filter(|(_, v)| v.phase == ActivityPhase::Running).map(|(ix, _)| *ix).collect();
        for &ix in &running {
            let id = &graph.nodes[ix as usize].id;
            match self.flows.get_mut(id) {
                Some(flow) if flow.until.is_none() => {}
                _ => {
                    self.flows.insert(id.clone(), Flow { since: now, until: None, wires: feeding(graph, ix) });
                }
            }
        }
        self.flows.retain(|id, flow| {
            let ix = graph.find(id);
            if redrawn {
                flow.wires = ix.map(|ix| feeding(graph, ix)).unwrap_or_default();
            }
            if !ix.is_some_and(|ix| running.contains(&ix)) {
                flow.until.get_or_insert(now);
            }
            flow.until.is_none_or(|until| now < until + act::FLOW_FADE)
        });
        self.travels.retain(|t| now < t.start + t.time);
        self.send_pulses(now, graph, activity, prefixes);
    }

    fn send_pulses(&mut self, now: Instant, graph: &CanvasGraph, activity: &Activity, prefixes: impl FnOnce() -> Vec<String>) {
        let finished = std::mem::take(&mut self.finished);
        if !finished.is_empty() {
            let prefixes = prefixes();
            for (path, at) in finished {
                // What finished while nobody looked is old news.
                if now.saturating_duration_since(at) > act::TRAVEL_LAG {
                    continue;
                }
                let Some(ix) = runpaths::locate(&prefixes, graph.nodes.iter().map(|n| &*n.id), &path).and_then(|id| graph.find(id)) else { continue };
                let node = &graph.nodes[ix as usize];
                if node.call.is_some() {
                    self.inside.insert(node.id.clone(), at);
                } else {
                    self.send(ix, at, graph);
                }
            }
        }
        // A group is done when everything in it is.
        let done: Vec<(SharedString, u32)> = self
            .inside
            .keys()
            .filter_map(|id| Some((id.clone(), graph.find(id)?)))
            .filter(|(_, ix)| activity.nodes.get(ix).is_some_and(|v| v.phase == ActivityPhase::Done))
            .collect();
        for (id, ix) in done {
            if let Some(at) = self.inside.remove(&id) {
                self.send(ix, at, graph);
            }
        }
    }

    /// One pulse along each wire out of `node`, which finished at `at`.
    fn send(&mut self, node: u32, at: Instant, graph: &CanvasGraph) {
        let id = &graph.nodes[node as usize].id;
        if self.sent.get(id).is_some_and(|last| at.saturating_duration_since(*last) < act::TRAVEL_REST) {
            return;
        }
        self.sent.insert(id.clone(), at);
        let start = self.arrives.get(id).map_or(at, |arrives| (*arrives).clamp(at, at + act::TRAVEL_LAG));
        let mut open: Vec<(u32, Instant)> = self.leaving.get(&node).into_iter().flatten().map(|w| (*w, start)).collect();
        let mut seen = HashSet::new();
        while let Some((w, start)) = open.pop() {
            if self.travels.len() >= act::TRAVEL_WIRES || !seen.insert(w) {
                continue;
            }
            let wire = &graph.wires[w as usize];
            let length = self.track(graph, w).length();
            let time = Duration::from_secs_f32((length + act::TRAVEL_TAIL) / act::TRAVEL_SPEED).clamp(act::TRAVEL_MIN, act::TRAVEL_MAX);
            let there = start + time.mul_f32(length / (length + act::TRAVEL_TAIL));
            let to = &graph.nodes[wire.to.0 as usize];
            self.travels.push(Travel { to: (to.id.clone(), to.inputs[wire.to.1 as usize].port.name.clone()), start, time });
            let known = self.arrives.entry(to.id.clone()).or_insert(there);
            *known = (*known).max(there);
            // A Set hands it to its Gets, a bypassed node to its outputs that carry the same.
            for (_, get) in graph.named.iter().filter(|(set, _)| *set == wire.to.0) {
                open.extend(self.leaving.get(get).into_iter().flatten().map(|w| (*w, there)));
            }
            if handed(graph, wire.to.0, wire.role) == Some(w) {
                let on = self.leaving.get(&wire.to.0).into_iter().flatten();
                open.extend(on.filter(|next| graph.wires[**next as usize].role == wire.role).map(|w| (*w, there)));
            }
        }
    }

    pub fn track(&mut self, graph: &CanvasGraph, wire: u32) -> Rc<Track> {
        let style = self.drawn.map(|d| d.1).unwrap_or_default();
        self.tracks
            .entry(wire)
            .or_insert_with(|| Rc::new(Track::new(wires::sample(&wires::points(graph, &graph.wires[wire as usize]), Shape { style, simple: false }))))
            .clone()
    }

    /// The wires with dashes, each once.
    pub fn flowing(&self) -> Vec<u32> {
        let mut wires: Vec<u32> = self.flows.values().flat_map(|f| f.wires.iter().copied()).collect();
        wires.sort_unstable();
        wires.dedup();
        wires
    }

    /// The outputs that feed a running node now.
    pub fn sources(&self, graph: &CanvasGraph) -> HashSet<Socket> {
        let wires = self.flows.values().filter(|f| f.until.is_none()).flat_map(|f| &f.wires);
        wires.filter_map(|w| graph.wires.get(*w as usize)).map(|w| Socket { node: w.from.0, side: Side::Output, index: w.from.1 }).collect()
    }

    /// How visible the dashes on `wire` are (0 to 1); at once there and gone when nothing may move.
    pub fn strength(&self, wire: u32, now: Instant, still: bool) -> f32 {
        let share = |since: Instant| (now.saturating_duration_since(since).as_secs_f32() / act::FLOW_FADE.as_secs_f32()).min(1.0);
        let of = |f: &Flow| match (still, f.until) {
            (true, None) => 1.0,
            (true, Some(_)) => 0.0,
            // Gone from where it had come to.
            (false, Some(until)) => (until.saturating_duration_since(f.since).as_secs_f32() / act::FLOW_FADE.as_secs_f32()).min(1.0) * (1.0 - share(until)),
            (false, None) => share(f.since),
        };
        self.flows.values().filter(|f| f.wires.contains(&wire)).map(of).fold(0.0, f32::max)
    }

    /// The pulses under way: their wire and how far along their time they are (0 to 1).
    pub fn travelling(&self, graph: &CanvasGraph, now: Instant) -> Vec<(u32, f32)> {
        let on = |t: &Travel| {
            let node = graph.find(&t.to.0)?;
            let input = graph.nodes[node as usize].inputs.iter().position(|r| r.port.name == t.to.1)?;
            graph.input_link(node, input as u16)
        };
        let under_way = self.travels.iter().filter(|t| now >= t.start && now < t.start + t.time);
        under_way.filter_map(|t| Some((on(t)?, (now - t.start).as_secs_f32() / t.time.as_secs_f32()))).collect()
    }

    /// When the next pulse sets off that has not yet.
    pub fn next_start(&self, now: Instant) -> Option<Instant> {
        self.travels.iter().map(|t| t.start).filter(|start| *start > now).min()
    }
}
