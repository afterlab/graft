//! How a workflow is arranged, for those who cannot see it: where its nodes and frames are, and what is wrong with that.

use super::groups::{Rect, holds, loose, on};
use super::{Arrange, Tidy, tidy};
use crate::{EditOp, FrameMode, GraphDoc, Scope};
use graft_types::{FrameId, NodeId};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Problems named of one scope; more are only counted.
const MOST: usize = 20;
/// A link this long (graph units, edge to edge: about four columns) that also runs behind so many cards it has nothing to
/// do with and across so many other links is hard to follow. It is only called wrong when laying the workflow out by its
/// links would make it `SHORTER` times as short: in a large workflow some links are long whatever one does.
const LONG: f32 = 1_600.0;
const BEHIND: usize = 2;
const ACROSS: usize = 4;
const SHORTER: f32 = 2.0;

/// The arrangement of one scope.
#[derive(Clone, Debug, Default, PartialEq, Serialize, schemars::JsonSchema)]
pub struct Arrangement {
    pub scope: String,
    /// Each node's x, y, width and height as its card is drawn.
    pub nodes: BTreeMap<NodeId, [f32; 4]>,
    pub frames: Vec<PlacedFrame>,
    /// What is wrong, worst first; empty when it is tidy.
    pub issues: Vec<Issue>,
    /// Issues beyond those listed.
    #[serde(skip_serializing_if = "is_none")]
    pub more_issues: usize,
}

fn is_none(n: &usize) -> bool {
    *n == 0
}

#[derive(Clone, Debug, PartialEq, Serialize, schemars::JsonSchema)]
pub struct PlacedFrame {
    pub id: FrameId,
    pub title: String,
    /// x, y, width, height.
    pub rect: [f32; 4],
    pub color: String,
    /// The nodes in it, those in frames inside it too.
    pub nodes: Vec<NodeId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub locked: bool,
    /// Only when its nodes are bypassed or muted by it.
    #[serde(skip_serializing_if = "FrameMode::is_active")]
    pub mode: FrameMode,
}

#[derive(Clone, Debug, PartialEq, Serialize, schemars::JsonSchema)]
pub struct Issue {
    pub kind: IssueKind,
    /// In words, with the ids.
    pub what: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum IssueKind {
    /// Two cards, or a card and a note, lie on each other.
    NodesOverlap,
    /// Two frames lie on each other and neither holds the other.
    FramesOverlap,
    /// A card sticks out of a frame.
    HalfInFrame,
    EmptyFrame,
    LongWire,
}

/// The places of one scope and what is wrong with them. `size` as for [`tidy`](super::tidy).
pub fn look(doc: &GraphDoc, scope: &Scope, size: &dyn Fn(&NodeId) -> [f32; 2]) -> Arrangement {
    let none = Default::default();
    let layout = doc.scope_layout(scope).unwrap_or(&none);
    let ids = doc.scope_nodes(scope).into_iter().flat_map(|n| n.keys());
    let ids: BTreeSet<NodeId> = ids.cloned().collect();
    let loose = loose(&ids, layout, size);
    let nodes: BTreeMap<NodeId, Rect> = ids
        .iter()
        .map(|id| {
            let p = (layout.nodes.get(id).map(|l| l.pos))
                .or_else(|| loose.get(id).copied())
                .unwrap_or_default();
            let s = size(id);
            (id.clone(), [p[0], p[1], s[0], s[1]])
        })
        .collect();
    let frames: Vec<PlacedFrame> = (layout.frames.iter())
        .map(|(id, f)| PlacedFrame {
            id: id.clone(),
            title: f.title.clone(),
            rect: f.rect,
            color: f.color.as_str().to_owned(),
            nodes: (nodes.iter())
                .filter(|(_, r)| f.holds([r[0], r[1]]))
                .map(|(id, _)| id.clone())
                .collect(),
            locked: f.locked,
            mode: f.mode,
        })
        .collect();

    let mut issues = Vec::new();
    let mut say = |kind, what| issues.push(Issue { kind, what });
    // From the left: a card is only held against those that begin before it ends.
    let mut cards: Vec<(String, Rect)> =
        (nodes.iter()).map(|(id, r)| (id.to_string(), *r)).collect();
    cards.extend((layout.notes.iter()).map(|(id, n)| (format!("the note {id}"), n.rect)));
    cards.sort_by(|a, b| a.1[0].total_cmp(&b.1[0]).then_with(|| a.0.cmp(&b.0)));
    for (i, (a, r)) in cards.iter().enumerate() {
        let near = cards[i + 1..]
            .iter()
            .take_while(|(_, o)| o[0] < r[0] + r[2]);
        for (b, _) in near.filter(|(_, o)| on(*r, *o)) {
            say(IssueKind::NodesOverlap, format!("{a} and {b} overlap"));
        }
    }
    let name = |f: &PlacedFrame| format!("{} {:?}", f.id, f.title);
    for (i, a) in frames.iter().enumerate() {
        for b in &frames[i + 1..] {
            if on(a.rect, b.rect) && !holds(a.rect, b.rect) && !holds(b.rect, a.rect) {
                let what = format!("the frames {} and {} overlap", name(a), name(b));
                say(IssueKind::FramesOverlap, what);
            }
        }
        for (id, r) in &nodes {
            if on(a.rect, *r) && !holds(a.rect, *r) {
                let what = format!("{id} lies half in the frame {}", name(a));
                say(IssueKind::HalfInFrame, what);
            }
        }
        let notes = layout.notes.values();
        let any = a.nodes.is_empty()
            && !nodes.values().any(|r| on(a.rect, *r))
            && !notes.into_iter().any(|n| on(a.rect, n.rect));
        if any {
            let what = format!("the frame {} is empty", name(a));
            say(IssueKind::EmptyFrame, what);
        }
    }
    for what in long_wires(doc, scope, &nodes, size) {
        say(IssueKind::LongWire, what);
    }
    issues.sort_by_key(|i| i.kind);
    let more_issues = issues.len().saturating_sub(MOST);
    issues.truncate(MOST);
    Arrangement {
        scope: scope.to_string(),
        nodes,
        frames,
        issues,
        more_issues,
    }
}

type Point = [f32; 2];

fn long_wires(
    doc: &GraphDoc,
    scope: &Scope,
    nodes: &BTreeMap<NodeId, Rect>,
    size: &dyn Fn(&NodeId) -> [f32; 2],
) -> Vec<String> {
    // Several links between the same two nodes are one line to the eye.
    let pairs: BTreeSet<(&NodeId, &NodeId)> = (doc.links(scope))
        .filter_map(|(to, from)| {
            let (a, _) = nodes.get_key_value(&from.node)?;
            let (b, _) = nodes.get_key_value(&to.node)?;
            (a != b).then_some((a, b))
        })
        .collect();
    let line = |a: &NodeId, b: &NodeId| -> (Point, Point) { ends(nodes[a], nodes[b]) };
    let wires: Vec<_> = (pairs.iter()).map(|(a, b)| (*a, *b, line(a, b))).collect();
    let mut out = Vec::new();
    for (a, b, (p, q)) in &wires {
        let length = (q[0] - p[0]).hypot(q[1] - p[1]);
        if length < LONG {
            continue;
        }
        let behind = (nodes.iter())
            .filter(|(id, r)| id != a && id != b && through(*p, *q, **r))
            .count();
        let across = (wires.iter())
            .filter(|(c, d, _)| c != a && c != b && d != a && d != b)
            .filter(|(.., (r, s))| cross(*p, *q, *r, *s))
            .count();
        if behind >= BEHIND && across >= ACROSS {
            out.push((*a, *b, length, behind, across));
        }
    }
    if out.is_empty() {
        return Vec::new();
    }
    let ask = Tidy {
        layout: Some(Arrange::default()),
        ..Tidy::default()
    };
    // Where the nodes would stand in Graft's own layout.
    let mut at: BTreeMap<&NodeId, Rect> = nodes.iter().map(|(id, r)| (id, *r)).collect();
    let tidy = tidy(doc, scope, &ask, size);
    for op in tidy.into_iter().flat_map(|t| t.ops) {
        let EditOp::MoveNodes { ids, delta, .. } = op else {
            continue;
        };
        for id in &ids {
            if let Some((_, r)) = at.iter_mut().find(|(n, _)| **n == id) {
                (r[0], r[1]) = (r[0] + delta[0], r[1] + delta[1]);
            }
        }
    }
    let best = |a: &NodeId, b: &NodeId| {
        let (p, q) = ends(at[a], at[b]);
        (q[0] - p[0]).hypot(q[1] - p[1])
    };
    out.retain(|(a, b, length, ..)| *length > SHORTER * best(a, b));
    out.into_iter()
        .map(|(a, b, _, behind, across)| {
            format!(
                "the link from {a} to {b} is long, runs behind {behind} nodes and crosses {across} links"
            )
        })
        .collect()
}

/// A link between two cards, from edge to edge.
fn ends(a: Rect, b: Rect) -> (Point, Point) {
    ([a[0] + a[2], a[1] + a[3] / 2.0], [b[0], b[1] + b[3] / 2.0])
}

/// Whether the line from `p` to `q` passes through a rectangle.
fn through(p: Point, q: Point, r: Rect) -> bool {
    let (mut from, mut to) = (0.0_f32, 1.0_f32);
    for axis in 0..2 {
        let d = q[axis] - p[axis];
        let (lo, hi) = (r[axis] - p[axis], r[axis] + r[axis + 2] - p[axis]);
        if d.abs() < 1e-6 {
            if lo > 0.0 || hi < 0.0 {
                return false;
            }
            continue;
        }
        let (a, b) = (lo / d, hi / d);
        (from, to) = (from.max(a.min(b)), to.min(a.max(b)));
    }
    from < to
}

fn cross(a: Point, b: Point, c: Point, d: Point) -> bool {
    let side = |p: Point, q: Point, r: Point| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
}
