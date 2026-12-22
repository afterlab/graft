//! Tidying a workflow's arrangement: nodes moved to a place or by a step, and a graph or a part of it laid out by
//! stage: the stages in columns from left to right, the nodes of a stage in rows, ordered to keep links short, a frame
//! for each named stage. Pure: it reads a document and gives the edit, which the caller sends as one transaction
//! ([`LABEL`]). Only layout ops come out of it (node moves, frames, the title of a workflow with no file yet), so links,
//! inputs, modes, node titles, the interface and subgraphs stay as they are; a move that would put a node into or out
//! of a bypassed or muted frame is refused, because the frame would change how it runs. The MCP tool
//! `tidy_workflow`, the assistant and the programs of other vendors (through the assistant's bridge) all send it.

use crate::{
    EditOp, Frame, FrameMode, GraphDoc, GraphMeta, Input, Node, NodeLayout, Scope, ScopeLayout,
};
use graft_tokens::{self as tk, Size, Space};
use graft_types::{FrameId, NodeId, NodeSpec, TokenName, Type, WidgetHint, docfile};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The undo step's name when the caller gives none.
pub const LABEL: &str = "Tidy the workflow";
/// The canvas grid: places snap to it.
const GRID: f32 = 25.0;
const COLUMN_GAP: f32 = 100.0;
const ROW_GAP: f32 = 50.0;
/// Room between a frame's edge and the nodes it holds, and above them for its title.
const FRAME_PAD: f32 = 25.0;
const FRAME_TITLE: f32 = 50.0;
/// The colours new frames take in turn.
const FRAME_COLORS: [&str; 8] = [
    "label1", "label2", "label3", "label4", "label5", "label6", "label7", "label8",
];

/// What to tidy in one scope. Moves and the layout name different nodes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Tidy {
    #[serde(default)]
    pub moves: Vec<Move>,
    #[serde(default)]
    pub layout: Option<Arrange>,
    /// The title of a workflow that has no file yet (the name its tab shows). A saved workflow's tab shows its
    /// file's name: that is renamed by its file, not here.
    #[serde(default)]
    pub title: Option<String>,
}

/// Nodes to another place: `to` puts the top-left corner of their group there (one node: that node), `by` moves
/// each by a step. Exactly one of the two.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Move {
    pub ids: Vec<NodeId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<[f32; 2]>,
}

/// A layout by stage, of the whole scope, of the nodes listed (a selection, laid out where it was) or of the stages
/// given.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Arrange {
    /// Only these nodes; the others stay. Not with `stages`, whose nodes are the ones laid out.
    #[serde(default)]
    pub nodes: Vec<NodeId>,
    /// The stages from left to right, each with its nodes. Left out, the links decide them: a node's stage is its
    /// distance from the sources.
    #[serde(default)]
    pub stages: Vec<Stage>,
    /// A frame around each named stage (default on).
    #[serde(default = "yes")]
    pub frames: bool,
}

impl Default for Arrange {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            stages: Vec::new(),
            frames: true,
        }
    }
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    /// The frame's title; empty: a stage without a frame.
    #[serde(default)]
    pub name: String,
    pub nodes: Vec<NodeId>,
}

/// The edit, and what it does in words.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Tidied {
    pub ops: Vec<EditOp>,
    /// The nodes that change place.
    pub moved: Vec<NodeId>,
    /// The stages as laid out, left to right.
    pub stages: Vec<Laid>,
    /// Nodes asked to move that are locked: they stay where they are.
    pub locked: Vec<NodeId>,
    /// Frames that hold exactly a stage but are locked: they stay where they are.
    pub locked_frames: Vec<FrameId>,
    /// The new title of a workflow with no file.
    pub title: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, schemars::JsonSchema)]
pub struct Laid {
    pub name: String,
    /// Top to bottom.
    pub nodes: Vec<NodeId>,
    /// Its frame: a new one, or the one that held exactly these nodes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameId>,
}

/// A node card's size in graph units, without the canvas to measure it, by the canvas's own rules (`graft-ui`
/// `canvas/rows.rs` and its controls), rounded up where a rule depends on what only the canvas knows: the hand-set
/// width and height, else the card's width, a row for each output, for each input not folded under "Advanced" its
/// row (a linked input, or one without a control) or its caption and control (a prompt, lyrics, a caption form, a
/// score, a curve or a table as tall as their text), the fold, and the smallest picture area for a node that shows
/// media. A node whose type is not known gets a row for each input it holds.
pub fn estimate_size(
    node: Option<&Node>,
    layout: Option<&NodeLayout>,
    spec: Option<&NodeSpec>,
) -> [f32; 2] {
    let width = snap_up(
        layout
            .and_then(|l| l.width)
            .unwrap_or_else(|| tk::size(Size::NodeCardWidth)),
    );
    let title = tk::size(Size::NodeTitleBand);
    if layout.is_some_and(|l| l.collapsed) {
        return [width, title];
    }
    let row = tk::size(Size::NodeRow);
    let hand_set = layout.and_then(|l| l.height).unwrap_or(0.0);
    let top = title + tk::canvas::NODE_BODY_PAD;
    let Some(spec) = spec else {
        let held = node.map_or(4, |n| n.inputs.len());
        return [
            width,
            snap_up((top + (held + 2) as f32 * row).max(hand_set)),
        ];
    };
    let xs = tk::space(Space::Xs);
    let label = tk::font(tk::canvas::NODE_LABEL_TYPE);
    let small = tk::font(tk::TypeRole::UiSmall).line_height;
    let caption = tk::size(Size::NodeCaption);
    let per_line = {
        let inner = width - 2.0 * tk::space(Space::M) - 2.0 * xs;
        (inner / (label.size * tk::canvas::PROSE_ADVANCE))
            .floor()
            .max(1.0) as usize
    };
    let lines = |text: &str, most: usize| {
        wrapped_lines(text, per_line).clamp(tk::canvas::PROMPT_MIN_LINES, most)
    };
    let control = |hint: Option<&WidgetHint>, text: &str| match hint {
        Some(WidgetHint::Prompt {}) => {
            lines(text, tk::canvas::PROMPT_MAX_LINES) as f32 * label.line_height + 2.0 * xs
        }
        Some(WidgetHint::Lyrics { .. }) => {
            tk::size(Size::NodeControl)
                + 4.0 * xs
                + lines(text, 40) as f32 * label.line_height
                + 2.0 * small
        }
        // Six rows of fields, the composed text and a line for a problem.
        Some(WidgetHint::StructuredCaption {}) => {
            6.0 * (small + tk::size(Size::NodeControl) + xs)
                + 4.0 * xs
                + (text.lines().count().clamp(1, 15) + 1) as f32 * small
        }
        Some(WidgetHint::RepeatRows { .. }) => {
            (text.lines().count() + 2) as f32 * label.line_height + tk::size(Size::NodeControl)
        }
        Some(WidgetHint::Curve { .. }) => tk::size(Size::NodeCurveHeight),
        Some(WidgetHint::AbcScore {}) => tk::size(Size::NodePreviewMax),
        _ => tk::size(Size::NodeControl),
    };
    let mut height = top + spec.outputs.len() as f32 * row;
    let (mut folded, mut media) = (false, spec.output_node || spec.view.is_some());
    for p in &spec.inputs {
        // A list input shows each part it holds.
        let parts: Vec<Option<&Input>> = match &p.variadic {
            Some(_) => {
                let prefix = format!("{}.", p.name);
                let held: Vec<_> = node
                    .into_iter()
                    .flat_map(|n| &n.inputs)
                    .filter(|(k, _)| k.as_str().starts_with(&prefix))
                    .map(|(_, v)| Some(v))
                    .collect();
                if held.is_empty() { vec![None] } else { held }
            }
            None => vec![node.and_then(|n| n.inputs.get(&p.name))],
        };
        for input in parts {
            let linked = matches!(input, Some(Input::Link { .. }));
            if p.advanced && !linked {
                folded = true;
                continue;
            }
            let ty = p.ty.concrete();
            let constant = p.widget.is_some() || ty.is_some_and(Type::is_constant_capable);
            if linked || p.link_only || !constant {
                height += row;
                continue;
            }
            let text = match input {
                Some(Input::Const { value }) => value.as_str().unwrap_or_default(),
                _ => "",
            };
            let hint = p.widget.as_ref();
            let multiline = hint.is_none() && p.constraints.multiline;
            let hint = if multiline {
                Some(&WidgetHint::Prompt {})
            } else {
                hint
            };
            height += caption + control(hint, text) + xs;
            media |= matches!(
                hint,
                Some(
                    WidgetHint::Image {}
                        | WidgetHint::Video {}
                        | WidgetHint::Audio {}
                        | WidgetHint::TextFile { .. }
                        | WidgetHint::File { .. }
                )
            ) || (hint.is_none() && matches!(ty, Some(Type::File(_))));
        }
    }
    if folded {
        height += row;
    }
    if media {
        height += tk::size(Size::NodePreviewMin) + 2.0 * xs;
    }
    [width, snap_up((height + tk::space(Space::S)).max(hand_set))]
}

/// The lines a text takes, broken at spaces (and inside a word longer than a line) and at its own line breaks.
fn wrapped_lines(text: &str, per_line: usize) -> usize {
    text.split('\n')
        .map(|para| {
            let (mut lines, mut used) = (1, 0);
            for word in para.split(' ') {
                let len = word.chars().count();
                let need = if used == 0 { len } else { used + 1 + len };
                if need <= per_line {
                    used = need;
                } else {
                    lines += usize::from(used > 0) + (len.max(1) - 1) / per_line;
                    used = (len - 1) % per_line + 1;
                }
            }
            lines
        })
        .sum()
}

/// The edit that tidies `scope` of `doc` as `t` asks. `size` gives a node card's width and height
/// ([`estimate_size`]). A refusal is a sentence for the caller.
pub fn tidy(
    doc: &GraphDoc,
    scope: &Scope,
    t: &Tidy,
    size: &dyn Fn(&NodeId) -> [f32; 2],
) -> Result<Tidied, String> {
    let nodes = doc
        .scope_nodes(scope)
        .ok_or_else(|| format!("there is no subgraph {scope}"))?;
    let layout = doc.scope_layout(scope).cloned().unwrap_or_default();
    let known = |id: &NodeId| match nodes.contains_key(id) {
        true => Ok(()),
        false => Err(format!("there is no node {id} in {scope}")),
    };
    let pos = |id: &NodeId| layout.nodes.get(id).map_or([0.0, 0.0], |l| l.pos);
    let is_locked = |id: &NodeId| layout.nodes.get(id).is_some_and(|l| l.locked);
    let mut out = Tidied::default();
    let mut place: BTreeMap<NodeId, [f32; 2]> = BTreeMap::new();

    for m in &t.moves {
        if m.ids.is_empty() {
            return Err("a move names the nodes it moves (ids)".into());
        }
        m.ids.iter().try_for_each(known)?;
        let (free, locked): (Vec<&NodeId>, Vec<&NodeId>) =
            m.ids.iter().partition(|id| !is_locked(id));
        out.locked.extend(locked.into_iter().cloned());
        let delta = match (m.to, m.by) {
            (Some(to), None) => {
                let corner = corner(free.iter().map(|id| pos(id))).unwrap_or(to);
                [to[0] - corner[0], to[1] - corner[1]]
            }
            (None, Some(by)) => by,
            _ => return Err("a move gives either to (a place) or by (a step), not both".into()),
        };
        if delta.iter().any(|d| !d.is_finite()) {
            return Err("a place is two finite numbers, x and y".into());
        }
        for id in free {
            let p = pos(id);
            if place
                .insert(id.clone(), [p[0] + delta[0], p[1] + delta[1]])
                .is_some()
            {
                return Err(format!("node {id} is moved twice"));
            }
        }
    }

    let mut after = layout.clone();
    let mut frames = Vec::new();
    if let Some(a) = &t.layout {
        let stages = stages_of(doc, scope, a, &layout)?;
        let laid: BTreeSet<&NodeId> = stages.iter().flat_map(|(_, s)| s).collect();
        laid.iter().try_for_each(|id| known(id))?;
        if let Some(id) = laid.iter().find(|id| place.contains_key(**id)) {
            return Err(format!(
                "node {id} is both moved and laid out: name it in one of them"
            ));
        }
        let held = |f: &Frame| -> BTreeSet<&NodeId> {
            let at = |id: &&NodeId| layout.nodes.get(*id).is_some_and(|l| f.holds(l.pos));
            nodes.keys().filter(at).collect()
        };
        // The place the nodes had: a selection is laid out where it was.
        let placed = laid
            .iter()
            .filter_map(|id| layout.nodes.get(*id).map(|l| l.pos));
        let origin = corner(placed).unwrap_or([0.0, 0.0]);
        let framed = |name: &str| a.frames && !name.is_empty();
        let any_frame = stages.iter().any(|(name, _)| framed(name));
        let pad = if any_frame { FRAME_PAD } else { 0.0 };
        let top = snap(
            origin[1]
                + if any_frame {
                    FRAME_PAD + FRAME_TITLE
                } else {
                    0.0
                },
        );
        let mut x = snap(origin[0] + pad);
        let mut used = BTreeSet::new();
        let mut colors = (layout.frames.len()..).map(|i| FRAME_COLORS[i % FRAME_COLORS.len()]);
        for (name, ids) in &stages {
            let free: Vec<&NodeId> = ids.iter().filter(|id| !is_locked(id)).collect();
            out.locked
                .extend(ids.iter().filter(|id| is_locked(id)).cloned());
            let width = free.iter().map(|id| size(id)[0]).fold(0.0, f32::max);
            let mut y = top;
            for id in &free {
                place.insert((*id).clone(), [x, y]);
                y = snap_up(y + size(id)[1] + ROW_GAP);
            }
            let mut stage = Laid {
                name: name.clone(),
                nodes: free.iter().map(|id| (*id).clone()).collect(),
                frame: None,
            };
            if framed(name) && !free.is_empty() {
                let rect = [
                    x - FRAME_PAD,
                    top - FRAME_PAD - FRAME_TITLE,
                    snap_up(width) + 2.0 * FRAME_PAD,
                    (y - ROW_GAP) - top + 2.0 * FRAME_PAD + FRAME_TITLE,
                ];
                let all: BTreeSet<&NodeId> = ids.iter().collect();
                let same = layout
                    .frames
                    .iter()
                    .find(|(fid, f)| !used.contains(*fid) && held(f) == all);
                let fid = match same {
                    Some((fid, f)) if f.locked => {
                        out.locked_frames.push(fid.clone());
                        fid.clone()
                    }
                    Some((fid, f)) => {
                        let frame = Frame {
                            rect,
                            title: name.clone(),
                            ..f.clone()
                        };
                        after.frames.insert(fid.clone(), frame.clone());
                        if frame != *f {
                            frames.push(EditOp::UpdateFrame {
                                scope: scope.clone(),
                                id: fid.clone(),
                                frame,
                            });
                        }
                        fid.clone()
                    }
                    None => {
                        let fid = frame_id(name, &after);
                        let frame = Frame {
                            rect,
                            title: name.clone(),
                            color: TokenName::new(colors.next().unwrap_or("label1")),
                            locked: false,
                            mode: FrameMode::Active,
                            extra: Default::default(),
                        };
                        after.frames.insert(fid.clone(), frame.clone());
                        frames.push(EditOp::AddFrame {
                            scope: scope.clone(),
                            id: Some(fid.clone()),
                            frame,
                        });
                        fid
                    }
                };
                used.insert(fid.clone());
                stage.frame = Some(fid);
            }
            out.stages.push(stage);
            if !free.is_empty() {
                x = snap_up(x + width + COLUMN_GAP + 2.0 * pad);
            }
        }
    }

    // The moves, one op for each step, then the frames that come round the nodes.
    let mut steps: BTreeMap<[u32; 2], Vec<NodeId>> = BTreeMap::new();
    for (id, to) in &place {
        let from = pos(id);
        let delta = [to[0] - from[0], to[1] - from[1]];
        after.nodes.entry(id.clone()).or_default().pos = *to;
        if delta.iter().all(|d| d.abs() < 1e-3) && layout.nodes.contains_key(id) {
            continue;
        }
        out.moved.push(id.clone());
        steps
            .entry(delta.map(f32::to_bits))
            .or_default()
            .push(id.clone());
    }
    out.ops = steps
        .into_iter()
        .map(|(delta, ids)| EditOp::MoveNodes {
            scope: scope.clone(),
            ids,
            delta: delta.map(f32::from_bits),
        })
        .chain(frames)
        .collect();
    modes_kept(&layout, &after, doc, scope)?;

    if let Some(title) = &t.title {
        let title = title.trim();
        if let Some(why) = docfile::name_problem(title) {
            return Err(why);
        }
        if title != doc.meta.title {
            out.ops.push(EditOp::SetMeta {
                meta: GraphMeta {
                    title: title.to_owned(),
                    ..doc.meta.clone()
                },
            });
        }
        out.title = Some(title.to_owned());
    }
    out.locked.sort();
    out.locked.dedup();
    Ok(out)
}

/// The stages a layout asks for, left to right, each top to bottom.
fn stages_of(
    doc: &GraphDoc,
    scope: &Scope,
    a: &Arrange,
    layout: &ScopeLayout,
) -> Result<Vec<(String, Vec<NodeId>)>, String> {
    let at = |id: &NodeId| layout.nodes.get(id).map_or([0.0, 0.0], |l| l.pos);
    let mut stages: Vec<(String, Vec<NodeId>)> = if a.stages.is_empty() {
        let set: BTreeSet<NodeId> = match a.nodes.is_empty() {
            true => doc
                .scope_nodes(scope)
                .into_iter()
                .flat_map(|n| n.keys().cloned())
                .collect(),
            false => a.nodes.iter().cloned().collect(),
        };
        by_links(doc, scope, &set)
            .into_iter()
            .map(|mut ids| {
                ids.sort_by(|x, y| {
                    let (p, q) = (at(x), at(y));
                    p[1].total_cmp(&q[1])
                        .then(p[0].total_cmp(&q[0]))
                        .then(x.cmp(y))
                });
                (String::new(), ids)
            })
            .collect()
    } else {
        if !a.nodes.is_empty() {
            return Err(
                "give stages or nodes, not both: the stages name the nodes they hold".into(),
            );
        }
        let mut seen = BTreeSet::new();
        for s in &a.stages {
            if s.nodes.is_empty() {
                return Err(format!("stage {:?} names no nodes", s.name));
            }
            if let Some(twice) = s.nodes.iter().find(|id| !seen.insert((*id).clone())) {
                return Err(format!("node {twice} is in two stages"));
            }
        }
        a.stages
            .iter()
            .map(|s| (s.name.trim().to_owned(), s.nodes.clone()))
            .collect()
    };
    order_rows(doc, scope, &mut stages);
    Ok(stages)
}

/// The nodes of `set` by their distance from the sources along the links among them (the longest way in); a node
/// that only feeds others stands just before the first of them.
fn by_links(doc: &GraphDoc, scope: &Scope, set: &BTreeSet<NodeId>) -> Vec<Vec<NodeId>> {
    let (preds, succs) = neighbours(doc, scope, set);
    let mut depth: BTreeMap<&NodeId, usize> = BTreeMap::new();
    let mut waiting: BTreeMap<&NodeId, usize> =
        set.iter().map(|id| (id, preds[id].len())).collect();
    let mut ready: Vec<&NodeId> = waiting
        .iter()
        .filter(|(_, n)| **n == 0)
        .map(|(id, _)| *id)
        .collect();
    while let Some(id) = ready.pop() {
        let d = preds[id]
            .iter()
            .filter_map(|p| depth.get(p))
            .map(|d| d + 1)
            .max()
            .unwrap_or(0);
        depth.insert(id, d);
        for s in &succs[id] {
            if let Some(left) = waiting.get_mut(s) {
                *left -= 1;
                if *left == 0 {
                    ready.push(s);
                }
            }
        }
    }
    // A saved document has no cycle; should one come, each of its nodes still gets a stage.
    for id in set {
        depth.entry(id).or_insert(0);
    }
    let firsts: Vec<(&NodeId, usize)> = set
        .iter()
        .filter(|id| preds[*id].is_empty() && !succs[*id].is_empty())
        .map(|id| {
            let first = succs[id].iter().map(|s| depth[s]).min().unwrap_or(1);
            (id, first.saturating_sub(1))
        })
        .collect();
    depth.extend(firsts);
    let mut stages: Vec<Vec<NodeId>> = Vec::new();
    for (id, d) in depth {
        if stages.len() <= d {
            stages.resize_with(d + 1, Vec::new);
        }
        stages[d].push(id.clone());
    }
    stages.retain(|s| !s.is_empty());
    stages
}

type Neighbours<'a> = BTreeMap<&'a NodeId, BTreeSet<&'a NodeId>>;

/// What feeds each node of `set` and what it feeds, among the nodes of the set.
fn neighbours<'a>(
    doc: &GraphDoc,
    scope: &Scope,
    set: &'a BTreeSet<NodeId>,
) -> (Neighbours<'a>, Neighbours<'a>) {
    let mut preds: Neighbours = set.iter().map(|id| (id, BTreeSet::new())).collect();
    let mut succs = preds.clone();
    for (to, from) in doc.links(scope) {
        let (Some(t), Some(f)) = (set.get(&to.node), set.get(&from.node)) else {
            continue;
        };
        if t != f {
            preds.entry(t).or_default().insert(f);
            succs.entry(f).or_default().insert(t);
        }
    }
    (preds, succs)
}

/// Orders the rows of each stage by where the nodes it is linked with stand (sweeps forward, back and forward
/// again), so links run short and cross little; the order given breaks ties.
fn order_rows(doc: &GraphDoc, scope: &Scope, stages: &mut [(String, Vec<NodeId>)]) {
    let set: BTreeSet<NodeId> = stages.iter().flat_map(|(_, s)| s.iter().cloned()).collect();
    let (preds, succs) = neighbours(doc, scope, &set);
    let stage_of: BTreeMap<NodeId, usize> = stages
        .iter()
        .enumerate()
        .flat_map(|(k, (_, s))| s.iter().map(move |id| (id.clone(), k)))
        .collect();
    let sweep = |stages: &mut [(String, Vec<NodeId>)], k: usize, forward: bool| {
        let row: BTreeMap<NodeId, f32> = stages
            .iter()
            .flat_map(|(_, s)| s.iter().enumerate().map(|(i, id)| (id.clone(), i as f32)))
            .collect();
        let side = |s: usize| if forward { s < k } else { s > k };
        let key = |i: usize, id: &NodeId| {
            let near = if forward { &preds[id] } else { &succs[id] };
            let rows: Vec<f32> = near
                .iter()
                .filter(|n| stage_of.get(**n).is_some_and(|s| side(*s)))
                .map(|n| row[*n])
                .collect();
            match rows.is_empty() {
                true => i as f32,
                false => rows.iter().sum::<f32>() / rows.len() as f32,
            }
        };
        let ids = &mut stages[k].1;
        let mut keyed: Vec<(f32, usize, NodeId)> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| (key(i, id), i, id.clone()))
            .collect();
        keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        *ids = keyed.into_iter().map(|(.., id)| id).collect();
    };
    let n = stages.len();
    for k in 1..n {
        sweep(stages, k, true);
    }
    for k in (0..n.saturating_sub(1)).rev() {
        sweep(stages, k, false);
    }
    for k in 1..n {
        sweep(stages, k, true);
    }
}

/// Moving nodes and frames never changes what a bypassed or muted frame does to a node.
fn modes_kept(
    before: &ScopeLayout,
    after: &ScopeLayout,
    doc: &GraphDoc,
    scope: &Scope,
) -> Result<(), String> {
    let (was, now) = (before.frame_modes(), after.frame_modes());
    let changed: Vec<String> = doc
        .scope_nodes(scope)
        .into_iter()
        .flat_map(|n| n.keys())
        .filter(|id| was.get(*id) != now.get(*id))
        .map(ToString::to_string)
        .collect();
    match changed.is_empty() {
        true => Ok(()),
        false => Err(format!(
            "this would move {} into or out of a bypassed or muted frame, which changes how they run; lay out \
             the nodes of that frame as one stage, or leave them out",
            changed.join(", ")
        )),
    }
}

/// `f_` and the stage's name in lower-case letters, digits and underscores, free in the scope.
fn frame_id(name: &str, layout: &ScopeLayout) -> FrameId {
    let slug: String = name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let mut slug = slug
        .split('_')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    if slug.is_empty() {
        slug = "stage".into();
    }
    slug.truncate(40);
    let base = format!("f_{slug}");
    std::iter::once(base.clone())
        .chain((2..).map(|n| format!("{base}_{n}")))
        .map(FrameId::new)
        .find(|id| !layout.frames.contains_key(id))
        .unwrap_or_else(|| FrameId::new(base))
}

/// The top-left corner of some places.
fn corner(places: impl Iterator<Item = [f32; 2]>) -> Option<[f32; 2]> {
    places.reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1])])
}

fn snap(v: f32) -> f32 {
    (v / GRID).round() * GRID
}

fn snap_up(v: f32) -> f32 {
    (v / GRID).ceil() * GRID
}
