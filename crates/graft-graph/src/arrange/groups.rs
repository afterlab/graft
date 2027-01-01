//! What belongs together when a workflow is arranged: nodes, the frames round them, the notes in those frames and the
//! reroutes of their links. [`Work`] holds the arrangement while it changes; the edit is the difference at the end.

use super::{
    Arrange, FRAME_COLORS, FrameChange, FrameWhat, Laid, Links, StagesAs, Tidied, by_links,
    column_gap, corner, frame_head, frame_id, frame_pad, order_columns, row_gap, snap, snap_up,
};
use crate::{EditOp, Extra, Frame, FrameMode, GraphDoc, Scope, ScopeLayout};
use graft_tokens::{self as tk, Size};
use graft_types::{FrameId, InPortRef, NodeId, NoteId, RerouteId, TokenName};
use std::collections::{BTreeMap, BTreeSet};

/// x, y, width, height.
pub(super) type Rect = [f32; 4];
type Ids = BTreeSet<NodeId>;

/// Whether two places share some ground; edges that touch do not.
pub(super) fn on(a: Rect, b: Rect) -> bool {
    a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]
}

/// Whether `a` holds all of `b`.
pub(super) fn holds(a: Rect, b: Rect) -> bool {
    b[0] >= a[0] && b[1] >= a[1] && b[0] + b[2] <= a[0] + a[2] && b[1] + b[3] <= a[1] + a[3]
}

pub(super) fn union(a: Rect, b: Rect) -> Rect {
    let (x, y) = (a[0].min(b[0]), a[1].min(b[1]));
    let (r, d) = (
        (a[0] + a[2]).max(b[0] + b[2]),
        (a[1] + a[3]).max(b[1] + b[3]),
    );
    [x, y, r - x, d - y]
}

/// The frame round some content, on the grid.
fn around(r: Rect) -> Rect {
    let (x, y) = (
        snap_down(r[0]) - frame_pad(),
        snap_down(r[1]) - frame_head(),
    );
    let (right, bottom) = (snap_up(r[0] + r[2]), snap_up(r[1] + r[3]));
    [x, y, right + frame_pad() - x, bottom + frame_pad() - y]
}

fn snap_down(v: f32) -> f32 {
    -snap_up(-v)
}

fn shifted(r: Rect, d: [f32; 2]) -> Rect {
    [r[0] + d[0], r[1] + d[1], r[2], r[3]]
}

/// Where the canvas draws the nodes that have no place: in a column right of the others.
pub(super) fn loose(
    nodes: &Ids,
    layout: &ScopeLayout,
    size: &dyn Fn(&NodeId) -> [f32; 2],
) -> BTreeMap<NodeId, [f32; 2]> {
    let placed = nodes.iter().filter_map(|id| {
        let (p, s) = (layout.nodes.get(id)?.pos, size(id));
        Some([p[0], p[1], s[0], s[1]])
    });
    let mut at = placed.reduce(union).map_or([0.0, 0.0], |r| {
        [r[0] + r[2] + tk::size(Size::NodeColumnGap), r[1]]
    });
    let without = nodes.iter().filter(|id| !layout.nodes.contains_key(*id));
    let mut out = BTreeMap::new();
    for id in without {
        out.insert(id.clone(), at);
        at[1] += size(id)[1] + tk::size(Size::NodeRowGap);
    }
    out
}

/// The mark of a frame that is a stage, kept in the document: another staging replaces it, and never a frame the user made.
const STAGE: &str = "stage";

fn staged(mut extra: Extra) -> Extra {
    extra.insert(STAGE.into(), true.into());
    extra
}

/// Graft 0.1.4 and before made frames of stages without the mark: their ids come from their titles.
fn is_stage(id: &FrameId, f: &Frame) -> bool {
    match f.extra.get(STAGE) {
        Some(mark) => *mark == true,
        None => *id == frame_id(&f.title, &ScopeLayout::default()),
    }
}

/// Whether a note belongs to a frame: its corner is in it, and not only on the edge.
fn begins_in(note: Rect, f: &Frame) -> bool {
    f.holds([note[0], note[1]]) && on(note, f.rect)
}

/// How far `what` goes, straight down or straight right, to be clear of everything in `there`: the shorter way.
fn clear(what: &[Rect], there: &[Rect]) -> [f32; 2] {
    let way = |axis: usize, gap: f32| {
        let mut d = [0.0, 0.0];
        // Each turn passes one of them for good.
        while let Some(far) = what
            .iter()
            .flat_map(|w| {
                let w = shifted(*w, d);
                let hit = there.iter().filter(move |t| on(w, **t));
                hit.map(move |t| t[axis] + t[axis + 2] + gap - w[axis])
            })
            .reduce(f32::max)
        {
            d[axis] += snap_up(far).max(super::grid());
        }
        d
    };
    let (down, right) = (way(1, row_gap()), way(0, column_gap()));
    if down[1] <= right[0] { down } else { right }
}

/// The frames that stand one in the other or apart, and what each held when the work began.
#[derive(Default)]
struct Tree {
    held: BTreeMap<FrameId, Ids>,
    parent: BTreeMap<FrameId, Option<FrameId>>,
}

impl Tree {
    fn new(frames: impl Iterator<Item = (FrameId, Ids, f32)>) -> Self {
        // The widest first: what a frame stands in comes before it.
        let mut all: Vec<(FrameId, Ids, f32)> = frames.collect();
        all.sort_by(|a, b| {
            let by = b.1.len().cmp(&a.1.len());
            by.then(b.2.total_cmp(&a.2)).then(a.0.cmp(&b.0))
        });
        let mut tree = Self::default();
        for (i, (id, held, _)) in all.iter().enumerate() {
            let outer = all[..i].iter().rev().find(|(_, h, _)| h.is_superset(held));
            tree.parent
                .insert(id.clone(), outer.map(|(id, ..)| id.clone()));
            tree.held.insert(id.clone(), held.clone());
        }
        tree
    }

    fn inside(&self, of: Option<&FrameId>) -> Vec<FrameId> {
        let all = self.parent.iter().filter(|(_, p)| p.as_ref() == of);
        all.map(|(id, _)| id.clone()).collect()
    }

    /// The nodes of a frame, or of all, that no frame inside it holds.
    fn own(&self, of: Option<&FrameId>, all: &Ids) -> Ids {
        let mut own = of.map_or(all, |id| &self.held[id]).clone();
        for id in self.inside(of) {
            own.retain(|n| !self.held[&id].contains(n));
        }
        own
    }
}

/// A piece of a layout, from its own corner: a node, or a frame with all in it.
#[derive(Clone, Default)]
struct Piece {
    size: [f32; 2],
    /// In reading order.
    nodes: Vec<(NodeId, [f32; 2])>,
    frames: Vec<(FrameId, Rect)>,
    notes: Vec<(NoteId, [f32; 2])>,
    /// The places of the pieces it was put together from.
    parts: Vec<Rect>,
}

impl Piece {
    fn take(&mut self, other: Piece, at: [f32; 2]) {
        let moved = |p: [f32; 2]| [p[0] + at[0], p[1] + at[1]];
        self.nodes
            .extend(other.nodes.into_iter().map(|(id, p)| (id, moved(p))));
        self.notes
            .extend(other.notes.into_iter().map(|(id, p)| (id, moved(p))));
        self.frames
            .extend(other.frames.into_iter().map(|(id, r)| (id, shifted(r, at))));
        self.parts
            .push([at[0], at[1], other.size[0], other.size[1]]);
    }
}

/// What a layout where the nodes are goes by.
struct Plan {
    /// The nodes it may move.
    free: Ids,
    tree: Tree,
    rank: BTreeMap<NodeId, usize>,
    homes: BTreeMap<NoteId, FrameId>,
}

pub(super) struct Work<'a> {
    doc: &'a GraphDoc,
    scope: &'a Scope,
    pub size: &'a dyn Fn(&NodeId) -> [f32; 2],
    before: ScopeLayout,
    pub now: ScopeLayout,
    links: Links,
    pub nodes: Ids,
    /// Why a frame went or stayed.
    pub why: BTreeMap<FrameId, String>,
    /// Where the canvas drew the nodes that had no place of their own and got one here.
    drawn: BTreeMap<NodeId, [f32; 2]>,
}

impl<'a> Work<'a> {
    pub fn new(doc: &'a GraphDoc, scope: &'a Scope, size: &'a dyn Fn(&NodeId) -> [f32; 2]) -> Self {
        let before = doc.scope_layout(scope).cloned().unwrap_or_default();
        let links = doc
            .links(scope)
            .map(|(to, from)| (from.node.clone(), to.node));
        Self {
            doc,
            scope,
            size,
            now: before.clone(),
            before,
            links: links.collect(),
            nodes: (doc.scope_nodes(scope).into_iter())
                .flat_map(|n| n.keys().cloned())
                .collect(),
            why: BTreeMap::new(),
            drawn: BTreeMap::new(),
        }
    }

    /// Gives those of `ids` that have no place the one where the canvas draws them.
    pub fn place_as_drawn(&mut self, ids: &[NodeId]) {
        for (id, at) in loose(&self.nodes, &self.now, self.size) {
            if ids.contains(&id) {
                self.put(&id, at);
                self.drawn.insert(id, at);
            }
        }
    }

    fn pos(&self, id: &NodeId) -> [f32; 2] {
        self.now.nodes.get(id).map_or([0.0, 0.0], |l| l.pos)
    }

    pub fn rect(&self, id: &NodeId) -> Rect {
        let (p, s) = (self.pos(id), (self.size)(id));
        [p[0], p[1], s[0], s[1]]
    }

    fn put(&mut self, id: &NodeId, pos: [f32; 2]) {
        self.now.nodes.entry(id.clone()).or_default().pos = pos;
    }

    /// The nodes a frame holds: by the corner of their cards, as its mode does.
    pub fn held(&self, id: &FrameId) -> Ids {
        let Some(f) = self.now.frames.get(id) else {
            return Ids::new();
        };
        let there = |n: &&NodeId| self.now.nodes.get(*n).is_some_and(|l| f.holds(l.pos));
        self.nodes.iter().filter(there).cloned().collect()
    }

    pub fn notes_in(&self, id: &FrameId) -> Vec<NoteId> {
        let Some(f) = self.now.frames.get(id) else {
            return Vec::new();
        };
        let notes = self.now.notes.iter();
        let there = notes.filter(|(_, n)| begins_in(n.rect, f));
        there.map(|(id, _)| id.clone()).collect()
    }

    /// The innermost frame of each note, among these.
    fn homes(&self, frames: &Tree) -> BTreeMap<NoteId, FrameId> {
        let mut out = BTreeMap::new();
        for (id, note) in &self.now.notes {
            let all = frames.parent.keys().map(|f| (f, &self.now.frames[f]));
            let least = all
                .filter(|(_, f)| begins_in(note.rect, f))
                .min_by(|a, b| a.1.area().total_cmp(&b.1.area()));
            out.extend(least.map(|(f, _)| (id.clone(), f.clone())));
        }
        out
    }

    fn locked(&self, id: &NodeId) -> bool {
        let own = self.now.nodes.get(id).is_some_and(|l| l.locked);
        own || (self.now.frames_of(id).iter()).any(|(_, f)| f.locked)
    }

    pub fn drop_frame(&mut self, id: &FrameId, why: impl Into<String>) {
        if self.now.frames.remove(id).is_some() {
            self.why.insert(id.clone(), why.into());
        }
    }

    // ----- moves -----

    /// Puts nodes at these places. A frame whose nodes all go by one step goes with them; one whose nodes all go their own
    /// ways is fitted to them, or goes when that would cut through something else. One that keeps some of its nodes stays,
    /// with room for those that moved inside it.
    pub fn follow(&mut self, place: &BTreeMap<NodeId, [f32; 2]>) {
        if place.is_empty() {
            return;
        }
        let frames: Vec<FrameId> = self.now.frames.keys().cloned().collect();
        let held: BTreeMap<FrameId, Ids> =
            (frames.iter()).map(|f| (f.clone(), self.held(f))).collect();
        let notes: BTreeMap<FrameId, Vec<NoteId>> = (frames.iter())
            .map(|f| (f.clone(), self.notes_in(f)))
            .collect();
        let steps: BTreeMap<&NodeId, [f32; 2]> = (place.iter())
            .map(|(id, to)| (id, [to[0] - self.pos(id)[0], to[1] - self.pos(id)[1]]))
            .collect();
        for (id, to) in place {
            self.put(id, *to);
        }
        let mut carried = BTreeSet::new();
        let mut fitted = Vec::new();
        for (id, held) in &held {
            let gone = held.iter().filter(|n| steps.contains_key(n)).count();
            if gone == 0 {
                continue;
            }
            let frame = self.now.frames[id].clone();
            if frame.locked {
                self.why.insert(id.clone(), "it is locked".into());
                continue;
            }
            if gone < held.len() {
                let still: Vec<Rect> = (held.iter())
                    .filter(|n| frame.holds(self.pos(n)))
                    .map(|n| self.rect(n))
                    .collect();
                let all = still.into_iter().reduce(union);
                let room = all.map(around).filter(|r| !holds(frame.rect, *r));
                // Only what sticks out needs room; the frame keeps the size it was given otherwise.
                let out = all.is_some_and(|r| !holds(frame.rect, r));
                if let Some(r) = room.filter(|_| out) {
                    let wide = union(frame.rect, r);
                    if !self.cuts(id, held, wide) {
                        self.now
                            .frames
                            .entry(id.clone())
                            .and_modify(|f| f.rect = wide);
                    }
                }
                continue;
            }
            let mut all = held.iter().map(|n| steps[n]);
            let first = all.next().unwrap_or_default();
            if all.all(|d| (d[0] - first[0]).abs() < 1e-3 && (d[1] - first[1]).abs() < 1e-3) {
                self.now
                    .frames
                    .entry(id.clone())
                    .and_modify(|f| f.rect = shifted(f.rect, first));
                for n in &notes[id] {
                    if carried.insert(n.clone()) {
                        let note = self.now.notes.get_mut(n).expect("read above");
                        note.rect = shifted(note.rect, first);
                    }
                }
            } else if let Some(r) = held.iter().map(|n| self.rect(n)).reduce(union) {
                self.now
                    .frames
                    .entry(id.clone())
                    .and_modify(|f| f.rect = around(r));
                fitted.push(id.clone());
            }
        }
        // Inner frames were fitted before they counted for the outer ones: once more, the small ones first.
        fitted.sort_by_key(|id| held[id].len());
        for id in &fitted {
            let inner = fitted.iter().filter(|o| {
                *o != id && held[*o].is_subset(&held[id]) && held[*o].len() < held[id].len()
            });
            let all = inner.map(|o| self.now.frames[o].rect);
            let all = all.chain(held[id].iter().map(|n| self.rect(n)));
            if let Some(r) = all.reduce(union) {
                self.now
                    .frames
                    .entry(id.clone())
                    .and_modify(|f| f.rect = around(r));
            }
        }
        for id in &fitted {
            let rect = self.now.frames[id].rect;
            if self.now.frames[id].mode.is_active() && self.cuts(id, &held[id], rect) {
                self.drop_frame(id, "its nodes were moved apart, with others between them");
            }
        }
    }

    /// Whether a frame of these nodes at `rect` would lie on a node that is not its own, or cut through another frame.
    fn cuts(&self, id: &FrameId, own: &Ids, rect: Rect) -> bool {
        let other = self.nodes.iter().filter(|n| !own.contains(n));
        other.into_iter().any(|n| on(rect, self.rect(n)))
            || (self.now.frames.iter()).any(|(o, f)| {
                o != id && on(rect, f.rect) && !holds(rect, f.rect) && !holds(f.rect, rect)
            })
    }

    // ----- layouts -----

    /// The frames that hold something, without those that cut through one another: the better fitting one stays, and a
    /// bypassed or muted one before any other.
    fn frames(&self) -> (Vec<(FrameId, Ids)>, Vec<FrameId>) {
        let mut all: Vec<(FrameId, Ids, usize)> = (self.now.frames.iter())
            .map(|(id, f)| {
                let held = self.held(id);
                let whole = held.iter().filter(|n| holds(f.rect, self.rect(n)));
                let whole = whole.count() * 100 / held.len().max(1);
                (id.clone(), held, whole)
            })
            .filter(|(_, held, _)| !held.is_empty())
            .collect();
        let first = |id: &FrameId| {
            let f = &self.now.frames[id];
            (f.locked, !f.mode.is_active())
        };
        all.sort_by(|a, b| {
            let by = first(&b.0).cmp(&first(&a.0)).then(b.2.cmp(&a.2));
            by.then(b.1.len().cmp(&a.1.len())).then(a.0.cmp(&b.0))
        });
        let (mut kept, mut crossed): (Vec<(FrameId, Ids)>, _) = (Vec::new(), Vec::new());
        for (id, held, _) in all {
            let apart = |(_, k): &(FrameId, Ids)| {
                k.is_disjoint(&held) || k.is_subset(&held) || k.is_superset(&held)
            };
            match kept.iter().all(apart) {
                true => kept.push((id, held)),
                false => crossed.push(id),
            }
        }
        (kept, crossed)
    }

    fn tree(&self, frames: &[(FrameId, Ids)]) -> Tree {
        let area = |id: &FrameId| self.now.frames[id].area();
        Tree::new((frames.iter()).map(|(id, held)| (id.clone(), held.clone(), area(id))))
    }

    /// What a layout of these nodes has to do with frames that cross others or hold nothing. `whole`: every node is in it.
    fn clean(&mut self, crossed: &[FrameId], nodes: &Ids, whole: bool) {
        for id in crossed {
            let f = &self.now.frames[id];
            if f.mode.is_active() && !f.locked && (whole || !self.held(id).is_disjoint(nodes)) {
                self.drop_frame(id, "it cut through other frames");
            }
        }
        if whole {
            for id in self.empty() {
                self.drop_frame(&id, "it held nothing");
            }
        }
    }

    /// The frames with nothing in them that may go.
    fn empty(&self) -> Vec<FrameId> {
        let all = self.now.frames.iter().filter(|(_, f)| !f.locked);
        let none = all.filter(|(id, _)| self.held(id).is_empty() && self.notes_in(id).is_empty());
        none.map(|(id, _)| id.clone()).collect()
    }

    /// Of these nodes those that may move; frames that are locked are named.
    fn free(&self, nodes: &Ids, out: &mut Tidied) -> Ids {
        for (id, f) in self.now.frames.iter().filter(|(_, f)| f.locked) {
            if nodes.iter().any(|n| f.holds(self.pos(n))) {
                out.locked_frames.push(id.clone());
            }
        }
        (nodes.iter().filter(|n| !self.locked(n)).cloned()).collect()
    }

    /// The nodes in columns by their links, each where it is now: inside the frame that holds it, and a frame whose nodes are
    /// all among them as one piece.
    pub fn in_place(&mut self, nodes: &[NodeId], out: &mut Tidied) {
        let asked: Ids = nodes.iter().cloned().collect();
        let whole = asked == self.nodes;
        let free = self.free(&asked, out);
        let (kept, crossed) = self.frames();
        self.clean(&crossed, &asked, whole);
        let tree = self.tree(&kept);
        let rank = nodes.iter().enumerate().map(|(i, n)| (n.clone(), i));
        let plan = Plan {
            free,
            rank: rank.collect(),
            homes: self.homes(&tree),
            tree,
        };
        let mut laid = Vec::new();
        self.contain(None, &plan, whole, &mut laid);
        if whole {
            self.float(&plan.homes, &BTreeSet::new());
        }
        out.stages.push(Laid {
            nodes: laid,
            ..Laid::default()
        });
    }

    fn contain(&mut self, of: Option<&FrameId>, plan: &Plan, whole: bool, laid: &mut Vec<NodeId>) {
        let Plan {
            free,
            tree,
            rank,
            homes,
        } = plan;
        let (mut pieces, mut old) = (Vec::new(), Vec::new());
        let mut there: Vec<Rect> = Vec::new();
        let mut grown = Vec::new();
        for id in tree.inside(of) {
            let held = &tree.held[&id];
            if held.is_subset(free) {
                let r = self.now.frames[&id].rect;
                old.push([r[0], r[1]]);
                pieces.push(self.framed(&id, tree, rank, homes));
            } else if !held.is_disjoint(free) {
                self.contain(Some(&id), plan, false, laid);
                grown.push(id);
            } else {
                there.push(self.now.frames[&id].rect);
            }
        }
        let own = tree.own(of, &self.nodes);
        for id in &own {
            match free.contains(id) {
                true => {
                    // A node that had no place yet says nothing about where the others were.
                    old.extend(self.now.nodes.get(id).map(|l| l.pos));
                    pieces.push(self.card(id));
                }
                false => there.push(self.rect(id)),
            }
        }
        if !whole {
            let notes = self.now.notes.iter();
            there.extend(
                notes
                    .filter(|(id, _)| homes.get(*id) == of)
                    .map(|(_, n)| n.rect),
            );
        }
        if of.is_none() {
            there.extend(self.hollow(whole));
        }
        // A frame that grew goes where it has room, with all in it.
        for id in grown {
            let rect = self.now.frames[&id].rect;
            let d = clear(&[rect], &there);
            if d != [0.0, 0.0] && !tree.held[&id].iter().any(|n| self.locked(n)) {
                self.carry(&id, d);
            }
            there.push(self.now.frames[&id].rect);
        }
        if !pieces.is_empty() {
            let mut piece = self.row(vec![pieces], rank).remove(0);
            let mut at = corner(old.into_iter()).unwrap_or_default().map(snap);
            if let Some(id) = of {
                let r = self.now.frames[id].rect;
                at[0] = at[0].max(snap_up(r[0] + frame_pad()));
                at[1] = at[1].max(snap_up(r[1] + frame_head()));
            }
            let parts: Vec<Rect> = piece.parts.iter().map(|r| shifted(*r, at)).collect();
            let d = clear(&parts, &there);
            at = [at[0] + d[0], at[1] + d[1]];
            laid.extend(piece.nodes.iter().map(|(id, _)| id.clone()));
            self.write(std::mem::take(&mut piece), at);
        }
        if let Some(id) = of {
            self.fit(id, &tree.held[id]);
        }
    }

    /// The frames that hold no node: they stand in the way, the empty ones of a whole layout are gone already.
    fn hollow(&self, whole: bool) -> Vec<Rect> {
        let all = self.now.frames.iter();
        let none = all.filter(|(id, f)| self.held(id).is_empty() && (f.locked || !whole));
        none.map(|(_, f)| f.rect).collect()
    }

    /// The stages side by side or one below the other.
    pub fn by_stage(&mut self, stages: &[(String, Vec<NodeId>)], a: &Arrange, out: &mut Tidied) {
        let asked: Ids = stages.iter().flat_map(|(_, ids)| ids).cloned().collect();
        let whole = asked == self.nodes;
        let free = self.free(&asked, out);
        let of: Vec<Ids> = (stages.iter())
            .map(|(_, ids)| ids.iter().filter(|n| free.contains(n)).cloned().collect())
            .collect();
        let named = |i: usize| a.frames && !stages[i].0.is_empty();
        let (kept, crossed) = self.frames();
        let mut all = kept.clone();
        // One that crosses another may still be the frame of a stage.
        all.extend(crossed.iter().map(|id| (id.clone(), self.held(id))));

        // Which frame each stage takes over: the one that holds most of it, unless nodes outside the stages are in it.
        let mut takes: Vec<(bool, usize, usize, usize, FrameId)> = Vec::new();
        for (id, held) in &all {
            let f = &self.now.frames[id];
            if f.locked || !held.is_subset(&free) {
                continue;
            }
            for (i, own) in of.iter().enumerate().filter(|(i, _)| named(*i)) {
                let same = held == own;
                let common = held.intersection(own).count();
                if common == 0 || !(same || f.mode.is_active()) {
                    continue;
                }
                let alone = |o: &(FrameId, Ids)| o.0 == *id || o.1.is_disjoint(own);
                if same || 2 * common > own.len() || all.iter().all(alone) {
                    takes.push((same, common, held.len(), i, id.clone()));
                }
            }
        }
        let mode = |id: &FrameId| self.now.frames[id].mode.is_active();
        takes.sort_by(|a, b| {
            let by = b.0.cmp(&a.0).then(mode(&a.4).cmp(&mode(&b.4)));
            let by = by.then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2));
            by.then(a.3.cmp(&b.3)).then(a.4.cmp(&b.4))
        });
        let mut taken: BTreeMap<usize, FrameId> = BTreeMap::new();
        for (.., i, id) in takes {
            if !taken.contains_key(&i) && !taken.values().any(|t| *t == id) {
                taken.insert(i, id);
            }
        }

        // The other frames: inside one stage they go along; round nodes that stay they stay; else their nodes went apart.
        let mut inside = Vec::new();
        let mut left = Vec::new();
        for (id, held) in all {
            let f = &self.now.frames[&id];
            if f.locked || taken.values().any(|t| *t == id) || held.is_disjoint(&free) {
                continue;
            }
            let active = f.mode.is_active();
            let home = of.iter().position(|own| held.is_subset(own));
            let again = home.is_some_and(|i| named(i) && held == of[i]);
            match home {
                _ if active && crossed.contains(&id) => {
                    self.drop_frame(&id, "it cut through other frames");
                }
                Some(_) if active && again => {
                    self.drop_frame(&id, "another frame is round the same nodes");
                }
                Some(i) if active && named(i) && is_stage(&id, f) => {
                    self.drop_frame(
                        &id,
                        "it was a stage before, and its nodes are in another one now",
                    );
                }
                Some(_) => inside.push((id, held)),
                None if !held.is_subset(&free) => left.push((id, &held - &free)),
                None if active => self.drop_frame(&id, "its nodes went into different stages"),
                // Its nodes would run in another way: the layout is refused.
                None => {}
            }
        }
        self.clean(&[], &asked, whole);

        let tree = self.tree(&inside);
        let homes = {
            let took: Vec<(FrameId, Ids)> = (taken.iter())
                .map(|(i, f)| (f.clone(), of[*i].clone()))
                .collect();
            // A note in a frame that stays, stays with it.
            let stay = kept.iter().filter(|(id, held)| {
                let own = |(f, _): &(FrameId, Ids)| f == id;
                self.now.frames.contains_key(id)
                    && !held.is_subset(&free)
                    && !inside.iter().chain(&took).any(own)
            });
            let stay: Vec<(FrameId, Ids)> = stay.cloned().collect();
            let all = [inside.as_slice(), took.as_slice(), stay.as_slice()].concat();
            self.homes(&self.tree(&all))
        };
        let mut rank = BTreeMap::new();
        for (_, ids) in stages {
            rank.extend(ids.iter().enumerate().map(|(i, n)| (n.clone(), i)));
        }
        let mut pieces = Vec::new();
        for own in &of {
            let roots = tree.inside(None).into_iter();
            let roots: Vec<FrameId> = roots.filter(|f| tree.held[f].is_subset(own)).collect();
            let alone = own
                .iter()
                .filter(|n| !roots.iter().any(|f| tree.held[f].contains(*n)));
            let mut all: Vec<Piece> = alone.map(|n| self.card(n)).collect();
            all.extend(roots.iter().map(|f| self.framed(f, &tree, &rank, &homes)));
            pieces.push(all);
        }
        // The place they had, with their frames.
        let places = free.iter().filter_map(|n| self.now.nodes.get(n));
        let old = taken.values().chain(tree.parent.keys());
        let old = old.map(|f| [self.now.frames[f].rect[0], self.now.frames[f].rect[1]]);
        let origin = corner(places.map(|l| l.pos).chain(old)).unwrap_or_default();
        let mut at = origin.map(snap);
        let any = (0..stages.len()).any(named);
        let rows = a.stages_as == StagesAs::Rows;
        let mut bands: Vec<(Piece, [f32; 2], Option<Rect>)> = Vec::new();
        for (i, mut piece) in self.row(pieces, &rank).into_iter().enumerate() {
            let full = !piece.nodes.is_empty();
            let framed = named(i) && full;
            if let Some(f) = taken.get(&i).filter(|_| framed) {
                self.add_notes(&mut piece, f, &homes);
            }
            // As rows every stage keeps the room of a frame at its side, as columns over it, so that the bands line up.
            let pad = if framed || (rows && any) {
                frame_pad()
            } else {
                0.0
            };
            let head = if framed || (!rows && any) {
                frame_head()
            } else {
                0.0
            };
            let inner = [at[0] + pad, at[1] + head];
            let size = [
                pad + piece.size[0] + pad,
                head + piece.size[1] + if framed { frame_pad() } else { 0.0 },
            ];
            let frame = framed.then_some([at[0], at[1], size[0], size[1]]);
            if full {
                match rows {
                    true => at[1] = snap_up(at[1] + size[1] + column_gap()),
                    false => at[0] = snap_up(at[0] + size[0] + column_gap()),
                }
            }
            bands.push((piece, inner, frame));
        }

        // Clear of what stays.
        let mut there: Vec<Rect> = (self.nodes.iter())
            .filter(|n| !free.contains(n))
            .map(|n| self.rect(n))
            .collect();
        for (id, rest) in &left {
            if self.now.frames[id].mode.is_active() {
                self.fit(id, rest);
            }
        }
        let gone: BTreeSet<&FrameId> = taken.values().chain(tree.parent.keys()).collect();
        for (id, f) in &self.now.frames {
            let hollow = self.held(id).is_empty() && !f.locked;
            if !gone.contains(id) && !hollow {
                there.push(f.rect);
            }
        }
        if !whole {
            let free = self
                .now
                .notes
                .iter()
                .filter(|(n, _)| !homes.contains_key(*n));
            there.extend(free.map(|(_, n)| n.rect));
        }
        let places: Vec<Rect> = (bands.iter())
            .flat_map(|(piece, at, frame)| match frame {
                Some(r) => vec![*r],
                None => piece.parts.iter().map(|r| shifted(*r, *at)).collect(),
            })
            .collect();
        let d = clear(&places, &there);
        let places: Vec<Rect> = places.into_iter().map(|r| shifted(r, d)).collect();
        for id in self.empty() {
            if places.iter().any(|r| on(*r, self.now.frames[&id].rect)) {
                self.drop_frame(&id, "it held nothing");
            }
        }

        let mut colors = (self.now.frames.len()..).map(|i| FRAME_COLORS[i % FRAME_COLORS.len()]);
        for (i, (piece, at, frame)) in bands.into_iter().enumerate() {
            let name = &stages[i].0;
            let mut stage = Laid {
                name: name.clone(),
                nodes: piece.nodes.iter().map(|(id, _)| id.clone()).collect(),
                frame: None,
            };
            self.write(piece, [at[0] + d[0], at[1] + d[1]]);
            if let Some(rect) = frame {
                let rect = shifted(rect, d);
                let id = match taken.get(&i) {
                    Some(id) => id.clone(),
                    None => frame_id(name, &self.now),
                };
                // One that is gone as the frame of other nodes may come back as the frame of these.
                let was = self.before.frames.get(&id).filter(|f| f.mode.is_active());
                let frame = match self.now.frames.get(&id).or(was) {
                    Some(f) => Frame {
                        rect,
                        title: name.clone(),
                        extra: staged(f.extra.clone()),
                        ..f.clone()
                    },
                    None => Frame {
                        rect,
                        title: name.clone(),
                        color: TokenName::new(colors.next().unwrap_or("label1")),
                        locked: false,
                        mode: FrameMode::Active,
                        extra: staged(Default::default()),
                    },
                };
                self.now.frames.insert(id.clone(), frame);
                stage.frame = Some(id);
            } else if named(i) {
                // A locked frame round exactly this stage is its frame.
                let all: Ids = stages[i].1.iter().cloned().collect();
                let mut locked = self.now.frames.iter().filter(|(_, f)| f.locked);
                let same = locked.find(|(id, _)| self.held(id) == all);
                stage.frame = same.map(|(id, _)| id.clone());
            }
            out.stages.push(stage);
        }
        if whole {
            let stages = out.stages.iter().filter_map(|s| s.frame.clone()).collect();
            self.float(&homes, &stages);
        }
    }

    /// Notes that no frame with nodes held, and frames with nothing but notes: out of the way of the cards.
    fn float(&mut self, homes: &BTreeMap<NoteId, FrameId>, stages: &BTreeSet<FrameId>) {
        let mut there: Vec<Rect> = self.nodes.iter().map(|n| self.rect(n)).collect();
        let mut only = Vec::new();
        for (id, f) in &self.now.frames {
            // By what the workflow had: a note may lie where a frame came to stand just now.
            let was = self.before.frames.get(id);
            let hollow = was
                .is_some_and(|w| !self.before.nodes.values().any(|n| w.holds(n.pos)) && !f.locked);
            match hollow && !stages.contains(id) {
                true => only.push(id.clone()),
                false => there.push(f.rect),
            }
        }
        let mut with = BTreeSet::new();
        for id in only {
            let frame = self.now.frames[&id].clone();
            let d = clear(&[frame.rect], &there);
            let notes = self.now.notes.iter_mut();
            // A note goes with one frame.
            let own = notes.filter(|(n, note)| {
                !homes.contains_key(*n) && !with.contains(*n) && begins_in(note.rect, &frame)
            });
            let mut own: Vec<_> = own.collect();
            for (_, note) in &mut own {
                note.rect = shifted(note.rect, d);
            }
            let own: Vec<NoteId> = own.into_iter().map(|(n, _)| n.clone()).collect();
            if own.is_empty() {
                self.drop_frame(&id, "it held nothing");
                continue;
            }
            with.extend(own);
            let to = shifted(frame.rect, d);
            self.now.frames.entry(id).and_modify(|f| f.rect = to);
            there.push(to);
        }
        for (id, note) in &mut self.now.notes {
            if !with.contains(id) && !homes.contains_key(id) {
                note.rect = shifted(note.rect, clear(&[note.rect], &there));
                there.push(note.rect);
            }
        }
    }

    fn card(&self, id: &NodeId) -> Piece {
        Piece {
            size: (self.size)(id),
            nodes: vec![(id.clone(), [0.0, 0.0])],
            ..Piece::default()
        }
    }

    /// A frame with all in it, laid out by its links.
    fn framed(
        &self,
        id: &FrameId,
        tree: &Tree,
        rank: &BTreeMap<NodeId, usize>,
        homes: &BTreeMap<NoteId, FrameId>,
    ) -> Piece {
        let own = tree.own(Some(id), &self.nodes);
        let mut pieces: Vec<Piece> = own.iter().map(|n| self.card(n)).collect();
        let inner = tree.inside(Some(id));
        pieces.extend(inner.iter().map(|f| self.framed(f, tree, rank, homes)));
        let mut inside = self.row(vec![pieces], rank).remove(0);
        self.add_notes(&mut inside, id, homes);
        let size = [
            inside.size[0] + 2.0 * frame_pad(),
            frame_head() + inside.size[1] + frame_pad(),
        ];
        let mut out = Piece {
            size,
            frames: vec![(id.clone(), [0.0, 0.0, size[0], size[1]])],
            ..Piece::default()
        };
        out.take(inside, [frame_pad(), frame_head()]);
        out
    }

    /// The notes of a frame in a row under what it holds.
    fn add_notes(&self, piece: &mut Piece, id: &FrameId, homes: &BTreeMap<NoteId, FrameId>) {
        let notes = self.now.notes.iter();
        let notes: Vec<_> = notes.filter(|(n, _)| homes.get(*n) == Some(id)).collect();
        let (mut x, top) = (0.0, snap_up(piece.size[1] + row_gap()));
        for (id, note) in notes {
            piece.notes.push((id.clone(), [x, top]));
            let right = snap_up(x + note.rect[2]);
            piece.size[0] = piece.size[0].max(right);
            piece.size[1] = piece.size[1].max(snap_up(top + note.rect[3]));
            x = snap_up(right + row_gap());
        }
    }

    /// The pieces of each stage in columns by the links among them, from the stage's own corner.
    fn row(&self, stages: Vec<Vec<Piece>>, rank: &BTreeMap<NodeId, usize>) -> Vec<Piece> {
        // A piece goes by its first node.
        let mut of: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        let mut all: BTreeMap<NodeId, Piece> = BTreeMap::new();
        let mut cols = Vec::new();
        for pieces in stages {
            let mut set = Ids::new();
            for piece in pieces {
                let Some((key, _)) = piece.nodes.first().cloned() else {
                    continue;
                };
                of.extend(piece.nodes.iter().map(|(n, _)| (n.clone(), key.clone())));
                set.insert(key.clone());
                all.insert(key, piece);
            }
            cols.push(set);
        }
        let links: Links = (self.links.iter())
            .filter_map(|(a, b)| Some((of.get(a)?.clone(), of.get(b)?.clone())))
            .collect();
        let tall = |id: &NodeId| all[id].size[1] + row_gap();
        let first = |id: &NodeId| {
            let all = all[id].nodes.iter().filter_map(|(n, _)| rank.get(n));
            all.min().copied()
        };
        let mut cols: Vec<Vec<Vec<NodeId>>> = (cols.iter())
            .map(|set| {
                let mut cols = match set.is_empty() {
                    true => Vec::new(),
                    false => by_links(&links, set, &tall),
                };
                for col in &mut cols {
                    col.sort_by_key(|id| (first(id), id.clone()));
                }
                cols
            })
            .collect();
        order_columns(&links, &mut cols);
        let stage = |cols: Vec<Vec<NodeId>>| {
            let (mut out, mut x, mut bottom) = (Piece::default(), 0.0, 0.0_f32);
            for col in cols {
                let (mut y, mut wide) = (0.0, 0.0_f32);
                for id in col {
                    let piece = all[&id].clone();
                    let size = piece.size;
                    out.take(piece, [x, y]);
                    wide = wide.max(size[0]);
                    bottom = bottom.max(snap_up(y + size[1]));
                    y = snap_up(y + size[1] + row_gap());
                }
                out.size = [x + wide, bottom];
                x = snap_up(x + wide + column_gap());
            }
            out.size[0] = snap_up(out.size[0]);
            out
        };
        cols.into_iter().map(stage).collect()
    }

    fn write(&mut self, piece: Piece, at: [f32; 2]) {
        for (id, p) in piece.nodes {
            self.put(&id, [p[0] + at[0], p[1] + at[1]]);
        }
        for (id, r) in piece.frames {
            self.now
                .frames
                .entry(id)
                .and_modify(|f| f.rect = shifted(r, at));
        }
        for (id, p) in piece.notes {
            self.now.notes.entry(id).and_modify(|n| {
                (n.rect[0], n.rect[1]) = (p[0] + at[0], p[1] + at[1]);
            });
        }
    }

    /// A frame round these nodes, the frames that hold only some of them and the notes in it.
    pub fn fit(&mut self, id: &FrameId, own: &Ids) -> bool {
        let inner = (self.now.frames.iter()).filter(|(o, f)| {
            let held = self.held(o);
            *o != id
                && f.area() < self.now.frames[id].area()
                && !held.is_empty()
                && held.is_subset(own)
        });
        let notes = self.notes_in(id);
        let all = (own.iter().map(|n| self.rect(n)))
            .chain(inner.map(|(_, f)| f.rect))
            .chain(notes.iter().map(|n| self.now.notes[n].rect));
        let Some(r) = all.reduce(union) else {
            return false;
        };
        self.now
            .frames
            .entry(id.clone())
            .and_modify(|f| f.rect = around(r));
        true
    }

    /// A frame by a step, with the nodes, frames and notes in it.
    pub fn carry(&mut self, id: &FrameId, d: [f32; 2]) {
        if d == [0.0, 0.0] {
            return;
        }
        let (held, notes) = (self.held(id), self.notes_in(id));
        let rect = self.now.frames[id].rect;
        for n in &held {
            let p = self.pos(n);
            self.put(n, [p[0] + d[0], p[1] + d[1]]);
        }
        for n in notes {
            self.now
                .notes
                .entry(n)
                .and_modify(|n| n.rect = shifted(n.rect, d));
        }
        for (o, f) in &mut self.now.frames {
            if o == id || (holds(rect, f.rect) && !f.locked) {
                f.rect = shifted(f.rect, d);
            }
        }
    }

    // ----- the end -----

    /// Reroutes go with their links: by the step both ends made, else, in a new layout, between the ends again.
    fn reroute(&mut self, laid_out: bool) {
        let step = |id: &NodeId| {
            let (a, b) = (self.before.nodes.get(id)?.pos, self.now.nodes.get(id)?.pos);
            Some([b[0] - a[0], b[1] - a[1]])
        };
        let mut to: BTreeMap<RerouteId, [f32; 2]> = BTreeMap::new();
        for (key, via) in &self.now.routes {
            let Ok(end) = key.parse::<InPortRef>() else {
                continue;
            };
            let Some(from) = self.doc.link_source(self.scope, &end) else {
                continue;
            };
            let (a, b) = (step(&from.node), step(&end.node));
            let both = match (a, b) {
                (Some(a), Some(b)) if a != b => None,
                (a, b) => a.or(b),
            };
            for (i, id) in via.iter().enumerate() {
                let Some(at) = self.now.reroutes.get(id).filter(|_| !to.contains_key(id)) else {
                    continue;
                };
                match both {
                    Some([0.0, 0.0]) => {}
                    Some(d) => {
                        to.insert(id.clone(), [at[0] + d[0], at[1] + d[1]]);
                    }
                    None if laid_out => {
                        let (a, b) = (self.rect(&from.node), self.rect(&end.node));
                        let half = column_gap() / 2.0;
                        let part = (i + 1) as f32 / via.len() as f32;
                        let (x0, x1) = (a[0] + a[2] + half, b[0] - half);
                        let (y0, y1) = (a[1] + frame_head(), b[1] + frame_head());
                        let mut p = [x0 + (x1 - x0) * part, y0 + (y1 - y0) * part];
                        // Over a card that lies between, not on it.
                        let dot = |p: [f32; 2]| [p[0] - 1.0, p[1] - 1.0, 2.0, 2.0];
                        while let Some(r) =
                            (self.nodes.iter().map(|n| self.rect(n))).find(|r| on(dot(p), *r))
                        {
                            p[1] = r[1] - row_gap() / 2.0;
                        }
                        to.insert(id.clone(), p);
                    }
                    None => {}
                }
            }
        }
        self.now.reroutes.extend(to);
    }

    /// The edit: what differs from the arrangement there was, and what it says of the frames.
    pub fn finish(&mut self, laid_out: bool, out: &mut Tidied) {
        self.reroute(laid_out);
        let scope = || self.scope.clone();
        let mut steps: BTreeMap<[u32; 2], Vec<NodeId>> = BTreeMap::new();
        for (id, l) in &self.now.nodes {
            let was = self.before.nodes.get(id).map(|l| l.pos);
            let from = was.unwrap_or_default();
            let delta = [l.pos[0] - from[0], l.pos[1] - from[1]];
            if delta.iter().all(|d| d.abs() < 1e-3) && was.is_some() {
                continue;
            }
            // A place written down where the node was drawn already is no move.
            if self.drawn.get(id) != Some(&l.pos) {
                out.moved.push(id.clone());
            }
            steps
                .entry(delta.map(f32::to_bits))
                .or_default()
                .push(id.clone());
        }
        out.ops
            .extend(steps.into_iter().map(|(delta, ids)| EditOp::MoveNodes {
                scope: scope(),
                ids,
                delta: delta.map(f32::from_bits),
            }));
        for (id, p) in &self.now.reroutes {
            let was = self.before.reroutes[id];
            if was != *p {
                out.ops.push(EditOp::MoveReroutes {
                    scope: scope(),
                    ids: vec![id.clone()],
                    delta: [p[0] - was[0], p[1] - was[1]],
                });
            }
        }
        for (id, note) in &self.now.notes {
            if self.before.notes.get(id) != Some(note) {
                out.ops.push(EditOp::UpdateNote {
                    scope: scope(),
                    id: id.clone(),
                    note: note.clone(),
                });
            }
        }
        self.frame_changes(out);
    }

    fn frame_changes(&self, out: &mut Tidied) {
        let scope = || self.scope.clone();
        let why = |id: &FrameId| self.why.get(id).cloned();
        let gone: Vec<FrameId> = (self.before.frames.keys())
            .filter(|id| !self.now.frames.contains_key(*id))
            .cloned()
            .collect();
        for id in &gone {
            out.frames.push(FrameChange {
                id: id.clone(),
                title: self.before.frames[id].title.clone(),
                what: FrameWhat::Removed,
                was: None,
                why: why(id),
            });
        }
        if !gone.is_empty() {
            out.ops.push(EditOp::RemoveFrames {
                scope: scope(),
                ids: gone,
            });
        }
        for (id, f) in &self.now.frames {
            let was = self.before.frames.get(id);
            let what = match was {
                None => FrameWhat::Added,
                Some(w) if w == f => {
                    // It did not change; if it was in the way of what was asked, that is said.
                    let why = match out.locked_frames.contains(id) {
                        true => Some("it is locked, and so are its nodes' places".to_owned()),
                        false => why(id),
                    };
                    if why.is_some() {
                        out.frames.push(FrameChange {
                            id: id.clone(),
                            title: f.title.clone(),
                            what: FrameWhat::Kept,
                            was: None,
                            why,
                        });
                    }
                    continue;
                }
                Some(w) if w.rect == f.rect => FrameWhat::Changed,
                Some(w) if w.rect[2..] == f.rect[2..] => FrameWhat::Moved,
                Some(_) => FrameWhat::Fitted,
            };
            let mode = (!f.mode.is_active()).then(|| {
                let mode = f.mode.label().to_lowercase();
                format!("it is still {mode}, with the same nodes")
            });
            out.frames.push(FrameChange {
                id: id.clone(),
                title: f.title.clone(),
                what,
                was: was.filter(|w| w.title != f.title).map(|w| w.title.clone()),
                why: mode,
            });
            let frame = f.clone();
            out.ops.push(match was {
                Some(_) => EditOp::UpdateFrame {
                    scope: scope(),
                    id: id.clone(),
                    frame,
                },
                None => EditOp::AddFrame {
                    scope: scope(),
                    id: Some(id.clone()),
                    frame,
                },
            });
        }
    }
}
