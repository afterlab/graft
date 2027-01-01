//! Keep clear: a node whose media slot grew (a preview after a run, a loader's file), or whose list of
//! parts or whose prompt did, pushes the nodes under it down, so grown cards never land on the cards below them. Saved positions stay as they
//! are: the push is a display offset (`CanvasNode::shift`) recomputed from the saved layout whenever
//! a slot height changes, and a move or nudge of a pushed node commits where it was shown.
//!
//! The rule, per node in saved top-to-bottom order: every node above it that overlaps it
//! horizontally and was clear of it in the saved layout (its rows ended above this node's top) keeps
//! the saved gap between them, up to `NodeRowGap`, under its grown and pushed bottom. Nodes that
//! overlapped in the saved layout stay as they were. How tall a text was when the layout was saved is not known: a
//! node that is clear of the text as it is now was placed for it and stays where it is, one the text would cover was
//! placed for less of it and moves. A frame that held a grown or pushed node grows the
//! same way, so the node stays inside it, by whole grid cells (its bottom stays on the grid).

use graft_graph::{EditOp, Scope};
use graft_tokens::{self as tk, Size};
use graft_types::NodeId;

use super::geometry;
use super::model::{CanvasGraph, CanvasNode};

/// A node's saved geometry: left, right, top, and the bottom of its rows without the media slot and the
/// rows of a list past its minimum.
#[derive(Clone, Copy)]
struct Saved {
    left: f32,
    right: f32,
    top: f32,
    rows_bottom: f32,
    /// The height the texts add, over an empty node.
    text: f32,
}

impl Saved {
    /// The node's bottom as the layout had it above `limit`, the top of what lies below: with its texts, or without
    /// them where they would reach past it.
    fn bottom_above(&self, limit: f32) -> f32 {
        if self.rows_bottom <= limit { self.rows_bottom } else { self.rows_bottom - self.text }
    }
}

fn saved(node: &CanvasNode) -> Saved {
    let top = node.pos.y - node.shift;
    // A node sized by hand saved its height: only growth past it pushes.
    let bottom = match node.height {
        Some(h) => top + h.min(geometry::node_height(node)),
        None => top + geometry::node_height(node) - node.slots.media.map_or(0.0, |s| s.height) - node.slots.extra,
    };
    let text = if node.height.is_some() || node.collapsed { 0.0 } else { node.slots.text };
    Saved { left: node.pos.x, right: node.pos.x + node.width, top, rows_bottom: bottom, text }
}

/// For a transaction that moves `nodes`: the extra moves that land each pushed one where it was
/// shown (its saved position plus its push), so it does not jump when the push is recomputed.
pub fn settle(graph: &CanvasGraph, nodes: impl IntoIterator<Item = u32>, scope: &Scope) -> Vec<EditOp> {
    nodes
        .into_iter()
        .filter_map(|ix| graph.nodes.get(ix as usize))
        .filter(|n| n.shift > 0.01)
        .map(|n| EditOp::MoveNodes { scope: scope.clone(), ids: vec![NodeId::new(n.id.as_ref())], delta: [0.0, n.shift] })
        .collect()
}

/// A frame's saved rectangle (its bottom without growth).
#[derive(Clone, Copy)]
struct SavedFrame {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
}

impl SavedFrame {
    fn holds(&self, b: &Saved) -> bool {
        b.left >= self.left && b.right <= self.right && b.top >= self.top && b.bottom_above(self.bottom) <= self.bottom
    }

    /// The bottom the frame needs: its saved margin under each grown or pushed node it held, up to
    /// `gap`, and never above its saved bottom.
    fn shown_bottom(&self, base: &[Saved], pushers: &[(usize, f32)], gap: f32) -> f32 {
        pushers
            .iter()
            .filter(|(j, _)| self.holds(&base[*j]))
            .map(|(j, shown)| shown + (self.bottom - base[*j].bottom_above(self.bottom)).min(gap))
            .fold(self.bottom, f32::max)
    }
}

/// Recomputes every node's push and every frame's growth; true when anything moved.
pub fn keep_clear(graph: &mut CanvasGraph) -> bool {
    let gap = tk::size(Size::NodeRowGap);
    let base: Vec<Saved> = graph.nodes.iter().map(saved).collect();
    let frames: Vec<SavedFrame> = graph
        .frames
        .iter()
        .map(|f| {
            let (left, top) = (f.bounds.origin.x, f.bounds.origin.y);
            SavedFrame { left, right: left + f.bounds.size.width, top, bottom: top + f.bounds.size.height - f.grown }
        })
        .collect();
    let mut order: Vec<usize> = (0..base.len()).collect();
    order.sort_by(|a, b| base[*a].top.total_cmp(&base[*b].top).then(a.cmp(b)));
    let mut shift = vec![0.0f32; base.len()];
    // Nodes whose shown bottom is lower than their saved rows' bottom (only these can push, directly
    // or through a frame that held them): index and shown bottom.
    let mut pushers: Vec<(usize, f32)> = Vec::new();
    for &i in &order {
        let b = base[i];
        let mut s = 0.0f32;
        for &(j, bottom) in &pushers {
            let above = base[j];
            let d = b.top - above.bottom_above(b.top);
            if above.right <= b.left || b.right <= above.left || d < 0.0 {
                continue;
            }
            s = s.max(bottom + d.min(gap) - b.top);
        }
        // A frame wholly above the node (every node it held is placed already) keeps it clear too.
        if !pushers.is_empty() {
            for f in frames.iter().filter(|f| f.bottom <= b.top && f.right > b.left && b.right > f.left) {
                s = s.max(f.shown_bottom(&base, &pushers, gap) + (b.top - f.bottom).min(gap) - b.top);
            }
        }
        shift[i] = s;
        let bottom = b.top + s + geometry::node_height(&graph.nodes[i]);
        if bottom > b.rows_bottom - b.text + 0.5 {
            pushers.push((i, bottom));
        }
    }
    let mut changed = false;
    for (i, node) in graph.nodes.iter_mut().enumerate() {
        if (node.shift - shift[i]).abs() > 0.01 {
            node.pos.y = base[i].top + shift[i];
            node.shift = shift[i];
            changed = true;
        }
    }
    for (frame, saved) in graph.frames.iter_mut().zip(&frames) {
        let shown = saved.shown_bottom(&base, &pushers, gap);
        let grown = if shown > saved.bottom + 0.01 { super::snap::round_up(shown - saved.top) - (saved.bottom - saved.top) } else { 0.0 };
        if (frame.grown - grown).abs() > 0.01 {
            frame.bounds.size.height = saved.bottom - saved.top + grown;
            frame.grown = grown;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_graph::Scope;
    use crate::editor::{Catalog, Editor};
    use gpui_kit::Bounds;
    use std::collections::{HashMap, HashSet};
    use std::path::Path;

    /// Every .graft the app ships: templates, examples (plugin samples too) and the plugins' examples.
    fn shipped() -> (Vec<std::path::PathBuf>, Vec<std::path::PathBuf>) {
        fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|e| e == "graft") {
                    out.push(p);
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let packs: Vec<_> = std::fs::read_dir(root.join("python/plugins")).unwrap().flatten().map(|p| p.path()).collect();
        let mut files = Vec::new();
        walk(&root.join("examples"), &mut files);
        walk(&root.join("assets/templates"), &mut files);
        for p in &packs {
            walk(&p.join("examples"), &mut files);
        }
        files.sort();
        (files, packs)
    }

    /// Opens `file` and calls `each` with the projected canvas of the root and of every subgraph.
    fn each_scope(file: &Path, catalog: &std::sync::Arc<Catalog>, mut each: impl FnMut(&str, &Scope, &graft_graph::GraphDoc, &CanvasGraph)) {
        let name = file.canonicalize().unwrap().strip_prefix(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()).unwrap().to_string_lossy().into_owned();
        let doc: graft_graph::GraphDoc = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        let mut scopes = vec![Scope::Root];
        scopes.extend(doc.subgraphs.keys().map(|s| Scope::Subgraph(s.clone())));
        let mut editor = Editor::new(doc.clone(), catalog.clone());
        for scope in scopes {
            editor.open_scope(scope.clone());
            let graph = super::super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
            each(&name, &scope, &doc, &graph);
        }
    }

    /// What the tidy tool lays out (`graft_graph::arrange`, which sizes the cards without the canvas) has no node
    /// on another once the canvas draws it, and reads left to right: every link runs from its source's right edge to a
    /// node further right. Every shipped workflow, laid out by its links, its stages as rows and as columns.
    #[test]
    fn a_tidied_workflow_has_no_node_on_another() {
        use graft_graph::arrange::{self, Arrange, StagesAs, Tidy};
        let (files, packs) = shipped();
        let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
        assert!(problem.is_none(), "{problem:?}");
        let catalog = std::sync::Arc::new(catalog);
        let (mut bad, mut laid) = (Vec::new(), 0);
        for file in &files {
            let doc: graft_graph::GraphDoc = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
            let mut scopes = vec![Scope::Root];
            scopes.extend(doc.subgraphs.keys().map(|s| Scope::Subgraph(s.clone())));
            for (scope, how) in scopes.into_iter().flat_map(|s| [(s.clone(), StagesAs::Rows), (s, StagesAs::Columns)]) {
                let size = |id: &NodeId| {
                    let node = doc.node(&scope, id);
                    let spec = node.and_then(|n| catalog.resolve(&n.ty));
                    arrange::estimate_size(node, doc.scope_layout(&scope).and_then(|l| l.nodes.get(id)), spec.as_deref())
                };
                let ask = Tidy { moves: Vec::new(), layout: Some(Arrange { stages_as: how, ..Arrange::default() }), title: None, frames: Vec::new() };
                // A layout that would change what a bypassed or muted frame holds is refused; nothing to look at.
                let Ok(tidied) = arrange::tidy(&doc, &scope, &ask, &size) else { continue };
                let mut editor = Editor::new(doc.clone(), catalog.clone());
                editor.open_scope(scope.clone());
                let tx = graft_graph::Transaction { ops: tidied.ops, label: None, coalesce: None };
                editor.apply(tx).expect("the tidy applies");
                let graph = super::super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
                laid += 1;
                let nodes: Vec<_> = graph.nodes.iter().filter(|n| !super::super::project::is_fixed(&n.id)).collect();
                for (i, a) in nodes.iter().enumerate() {
                    for b in &nodes[i + 1..] {
                        if geometry::node_bounds(a).intersects(&geometry::node_bounds(b)) {
                            bad.push(format!("{} {scope:?} {how:?}: {} on {}", file.display(), a.id, b.id));
                        }
                    }
                }
                let card = |id: &NodeId| nodes.iter().find(|n| n.id.as_ref() == id.as_str());
                for (to, from) in doc.links(&scope) {
                    if let (Some(a), Some(b)) = (card(&from.node), card(&to.node))
                        && a.pos.x + a.width >= b.pos.x
                    {
                        bad.push(format!("{} {scope:?} {how:?}: {} -> {} runs right to left", file.display(), a.id, b.id));
                    }
                }
            }
        }
        assert!(laid > 400, "laid out only {laid} graphs");
        assert!(bad.is_empty(), "{} problems:\n{}", bad.len(), bad.join("\n"));
    }


    /// The workflows Start offers open clean: a gap between the cards, and no wire that runs on behind a card it does not
    /// belong to.
    #[test]
    fn what_start_offers_has_room_between_its_cards() {
        let (files, packs) = shipped();
        let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
        assert!(problem.is_none(), "{problem:?}");
        let catalog = std::sync::Arc::new(catalog);
        let mut offered: Vec<String> = vec!["sdxl-text-to-image".into()];
        for pack in &packs {
            let manifest = Catalog::read_manifest(&pack.join("graft-plugin.json")).expect("a manifest");
            let picks = manifest.cards.iter().filter(|c| c.pick);
            offered.extend(picks.filter_map(|c| c.template.clone()));
        }
        let gap = tk::size(Size::NodeRowGap);
        let (mut bad, mut seen) = (Vec::new(), 0);
        for file in files.iter().filter(|f| f.parent().is_some_and(|p| p.ends_with("templates")) && offered.iter().any(|o| f.file_stem().is_some_and(|s| s == o.as_str()))) {
            seen += 1;
            each_scope(file, &catalog, |name, scope, _, graph| {
                if *scope != Scope::Root {
                    return;
                }
                let bounds: Vec<Bounds<f32>> = graph.nodes.iter().map(geometry::node_bounds).collect();
                for (i, a) in bounds.iter().enumerate() {
                    for (k, b) in bounds.iter().enumerate().skip(i + 1) {
                        if a.dilate(gap - 0.5).intersects(b) {
                            bad.push(format!("{name}: {} and {} touch", graph.nodes[i].id, graph.nodes[k].id));
                        }
                    }
                }
                for w in &graph.wires {
                    let line = super::super::wires::sample(&super::super::wires::points(graph, w), super::super::wires::Shape { style: Default::default(), simple: false });
                    for (i, b) in bounds.iter().enumerate().filter(|(i, _)| ![w.from.0, w.to.0].contains(&(*i as u32))) {
                        if line.iter().any(|p| b.dilate(-2.0).contains(p)) {
                            bad.push(format!("{name}: {} to {} runs behind {}", graph.nodes[w.from.0 as usize].id, graph.nodes[w.to.0 as usize].id, graph.nodes[i].id));
                        }
                    }
                }
            });
        }
        assert!(seen > 8, "only {seen} of {offered:?}");
        assert!(bad.is_empty(), "{} problems:\n{}", bad.len(), bad.join("\n"));
    }

    /// A template on the canvas, with the cards' real sizes: the 23 nodes of h3-regenerate-2k in three named stages, as rows and as columns. Every link inside a stage runs from its source's right edge
    /// to a node further right, no card is on another, each frame wraps exactly its stage, and as rows each stage is a
    /// band wider than tall, the bands one below the other.
    #[test]
    fn a_template_reads_left_to_right_on_the_canvas() {
        use graft_graph::arrange::{self, Arrange, Stage, StagesAs, Tidy};
        let (_, packs) = shipped();
        let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
        assert!(problem.is_none(), "{problem:?}");
        let catalog = std::sync::Arc::new(catalog);
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/templates/h3-regenerate-2k.graft");
        let doc: graft_graph::GraphDoc = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        let scope = Scope::Root;
        let size = |id: &NodeId| {
            let node = doc.node(&scope, id);
            let spec = node.and_then(|n| catalog.resolve(&n.ty));
            arrange::estimate_size(node, doc.scope_layout(&scope).and_then(|l| l.nodes.get(id)), spec.as_deref())
        };
        let st = |n: &str, ids: &[&str]| Stage { name: n.into(), nodes: ids.iter().map(|i| NodeId::new(*i)).collect() };
        let stages = vec![
            st("First pass", &["n_model", "n_te", "n_seed", "n_latent", "n_pos", "n_lora", "n_keep", "n_shift", "n_sample"]),
            st("Upscale", &["n_vae", "n_split1", "n_clip1", "n_up", "n_upclip", "n_encode", "n_join"]),
            st("Refine and save", &["n_avae", "n_refine", "n_split", "n_decode", "n_adecode", "n_clip", "n_save"]),
        ];
        for how in [StagesAs::Rows, StagesAs::Columns] {
            let ask = Tidy { moves: Vec::new(), layout: Some(Arrange { stages: stages.clone(), stages_as: how, ..Arrange::default() }), title: None, frames: Vec::new() };
            let t = arrange::tidy(&doc, &scope, &ask, &size).unwrap();
            let mut editor = Editor::new(doc.clone(), catalog.clone());
            editor.apply(graft_graph::Transaction { ops: t.ops, label: None, coalesce: None }).unwrap();
            let after = editor.doc().clone();
            let graph = super::super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
            let card = |id: &NodeId| graph.nodes.iter().find(|n| n.id.as_ref() == id.as_str()).unwrap();
            let frames = &after.scope_layout(&scope).unwrap().frames;
            let mut bands = Vec::new();
            for laid in &t.stages {
                for (to, from) in doc.links(&scope).filter(|(to, from)| laid.nodes.contains(&to.node) && laid.nodes.contains(&from.node)) {
                    let (a, b) = (card(&from.node), card(&to.node));
                    assert!(a.pos.x + a.width < b.pos.x, "{how:?}: {} -> {} runs right to left", a.id, b.id);
                }
                let f = frames[laid.frame.as_ref().unwrap()].rect;
                for n in &graph.nodes {
                    let b = geometry::node_bounds(n);
                    let inside = b.origin.x >= f[0] && b.origin.y >= f[1] && b.origin.x + b.size.width <= f[0] + f[2] && b.origin.y + b.size.height <= f[1] + f[3];
                    assert_eq!(inside, laid.nodes.iter().any(|id| id.as_str() == n.id.as_ref()), "{how:?}: {} and frame {}", n.id, laid.name);
                }
                if how == StagesAs::Rows {
                    assert!(f[2] > f[3], "{how:?}: {} is a band wider than tall: {f:?}", laid.name);
                }
                bands.push(f);
            }
            for pair in bands.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                match how {
                    StagesAs::Rows => assert!(a[1] + a[3] < b[1], "{how:?}: one band below the other: {a:?} {b:?}"),
                    StagesAs::Columns => assert!(a[0] + a[2] < b[0], "{how:?}: one band right of the other: {a:?} {b:?}"),
                }
            }
            for (i, a) in graph.nodes.iter().enumerate() {
                for b in &graph.nodes[i + 1..] {
                    assert!(!geometry::node_bounds(a).intersects(&geometry::node_bounds(b)), "{how:?}: {} on {}", a.id, b.id);
                }
            }
        }
    }

    /// Every shipped workflow opens tidy: each node has a saved position (nothing is left to the
    /// canvas's stacked column), no node lies on another (saved positions leave room for the height
    /// its nodes have now: a node that gains inputs grows), and a link never runs backwards (its
    /// source is left of its target), so the graph reads left to right.
    #[test]
    fn shipped_workflows_open_without_overlaps() {
        let (files, packs) = shipped();
        assert!(files.len() > 200, "found only {} shipped graphs", files.len());
        let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
        assert!(problem.is_none(), "{problem:?}");
        let catalog = std::sync::Arc::new(catalog);
        let mut bad = Vec::new();
        for file in &files {
            each_scope(file, &catalog, |name, scope, doc, graph| {
                let layout = doc.scope_layout(scope);
                let nodes: Vec<_> = graph.nodes.iter().filter(|n| !super::super::project::is_fixed(&n.id)).collect();
                for n in &nodes {
                    if !layout.is_some_and(|l| l.nodes.contains_key(&NodeId::new(n.id.as_ref()))) {
                        bad.push(format!("{name} {scope:?}: {} has no saved position", n.id));
                    }
                }
                for (i, a) in graph.nodes.iter().enumerate() {
                    for b in &graph.nodes[i + 1..] {
                        if geometry::node_bounds(a).intersects(&geometry::node_bounds(b)) {
                            bad.push(format!("{name} {scope:?}: {} on {}", a.id, b.id));
                        }
                    }
                }
                // A graph laid out by hand in frames (rows that wrap) is read frame by frame, not by column.
                let framed = layout.is_some_and(|l| !l.frames.is_empty());
                for (to, from) in doc.links(scope).filter(|_| !framed) {
                    let (a, b) = (graph.nodes.iter().find(|n| n.id.as_ref() == from.node.as_str()), graph.nodes.iter().find(|n| n.id.as_ref() == to.node.as_str()));
                    if let (Some(a), Some(b)) = (a, b)
                        && a.pos.x + a.width > b.pos.x + 0.5
                        && !super::super::project::is_fixed(&a.id)
                        && !super::super::project::is_fixed(&b.id)
                    {
                        bad.push(format!("{name} {scope:?}: link {} to {} runs backwards", a.id, b.id));
                    }
                }
            });
        }
        assert!(bad.is_empty(), "{} problems:\n{}", bad.len(), bad.join("\n"));
    }
}
