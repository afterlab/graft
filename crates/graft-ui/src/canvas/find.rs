//! Edit > Find Node… (Ctrl+F): the palette in find mode lists the nodes and frames of the graph on screen,
//! matched on their title, then their type; Enter (or a click) centres the view on the pick and
//! selects it.

use gpui_kit::*;
use graft_graph::{Item, SelectOp};
use graft_types::{FrameId, NodeId};

use super::geometry;
use super::palette::fuzzy;
use super::model::{CanvasNode, Frame, WidgetKind};
use super::project::is_fixed;
use super::view::CanvasView;
use super::viewport::Viewport;

/// What a find row goes to.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    Node(NodeId),
    Frame(FrameId),
}

impl Target {
    fn as_str(&self) -> &str {
        match self {
            Target::Node(id) => id.as_str(),
            Target::Frame(id) => id.as_str(),
        }
    }
}

/// One node or frame of the graph on screen in the find list.
#[derive(Clone, Debug)]
pub struct Found {
    pub id: Target,
    pub title: String,
    /// The node type's title, or "Frame" (shown muted when it differs from the title).
    pub kind: String,
    /// What sets it apart from others of its kind: the start of its prompt, its model, or the frame it is in.
    pub hint: String,
}

/// The entries of `found` matching `query`, best first; all of them in graph order for an empty query.
pub fn rank(found: &[Found], query: &str) -> Vec<usize> {
    if query.trim().is_empty() {
        return (0..found.len()).collect();
    }
    let mut scored: Vec<(i32, usize)> = found
        .iter()
        .enumerate()
        .filter_map(|(i, f)| [fuzzy(query, &f.title).map(|v| v + 5), fuzzy(query, &f.kind).map(|v| v - 5), fuzzy(query, f.id.as_str()).map(|v| v - 10)].into_iter().flatten().max().map(|v| (v, i)))
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(found[a.1].title.cmp(&found[b.1].title)));
    scored.into_iter().map(|(_, i)| i).collect()
}

/// What is in a node that another of its kind does not have: the start of its prompt, its model, or else the frame it
/// stands in.
fn hint(node: &CanvasNode, frames: &[Frame]) -> String {
    let written = |wanted: fn(&WidgetKind) -> bool| {
        let row = node.inputs.iter().filter(|r| r.widget.as_ref().is_some_and(wanted));
        row.map(|r| r.value.display(r.widget.as_ref())).map(|v| v.split_whitespace().collect::<Vec<_>>().join(" ")).find(|v| !v.is_empty())
    };
    let inside = || frames.iter().find(|f| f.bounds.contains(&node.pos)).map(|f| f.title.to_string());
    written(|k| matches!(k, WidgetKind::Prompt)).or_else(|| written(|k| matches!(k, WidgetKind::Model { .. })).filter(|file| !file.contains('*'))).or_else(inside).unwrap_or_default()
}

impl CanvasView {
    /// Edit > Find Node…: the palette over the nodes and frames of the scope on screen.
    pub(super) fn open_find(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let found = self.findable();
        let at = self.drop_point();
        self.open_list(at, None, Some(found), window, cx);
    }

    /// The nodes of the scope on screen, then its frames.
    pub(super) fn findable(&self) -> Vec<Found> {
        let doc = self.editor.doc();
        let nodes = doc.scope_nodes(self.editor.scope());
        let graph = self.shared.graph.borrow();
        let frames = graph.frames.iter().map(|f| Found { id: Target::Frame(FrameId::new(f.id.as_ref())), title: f.title.to_string(), kind: "Frame".into(), hint: String::new() });
        graph
            .nodes
            .iter()
            .filter(|n| !is_fixed(&n.id))
            .map(|n| {
                let id = NodeId::new(n.id.as_ref());
                let kind = nodes.and_then(|m| m.get(&id)).and_then(|d| self.editor.instance_spec(&doc, d)).map(|s| crate::display::title(&s.title)).unwrap_or_default();
                Found { id: Target::Node(id), title: n.title.to_string(), kind, hint: hint(n, &graph.frames) }
            })
            .chain(frames)
            .collect()
    }

    /// The middle of a found node or frame (graph units).
    pub(super) fn found_centre(&self, id: &Target) -> Option<Point<f32>> {
        let graph = self.shared.graph.borrow();
        match id {
            Target::Node(id) => graph.find(id.as_str()).map(|i| geometry::node_bounds(&graph.nodes[i as usize]).center()),
            Target::Frame(id) => graph.frames.iter().find(|f| f.id.as_ref() == id.as_str()).map(|f| f.bounds.center()),
        }
    }

    /// The view with a node in the middle of what the Run widget and the minimap leave free, at a zoom it can be read at
    /// and is whole at.
    fn view_of(&self, ix: u32) -> Option<Viewport> {
        let canvas = self.shared.bounds.get()?;
        let r = geometry::node_bounds(self.shared.graph.borrow().nodes.get(ix as usize)?);
        let fit = self.fit_clear(r, canvas);
        let zoom = self.viewport.zoom.max(graft_tokens::activity::REVEAL_MIN_ZOOM).min(fit.zoom.max(graft_tokens::zoom::LOD_COMPACT));
        let aside = |fit_at: f32, node_at: f32| node_at + (fit_at - node_at) * fit.zoom / zoom;
        Some(Viewport { center: point(aside(fit.center.x, r.center().x), aside(fit.center.y, r.center().y)), zoom })
    }

    /// The minimap goes to a node and selects it.
    pub(super) fn jump_to_node(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some(to) = self.view_of(ix) else { return };
        let id = self.shared.graph.borrow().nodes[ix as usize].id.clone();
        if !is_fixed(&id) {
            self.select(SelectOp::Set(vec![Item::Node(self.editor.scope().clone(), NodeId::new(id.as_ref()))]), cx);
        }
        self.jump(to, cx);
    }

    /// Centres the view on node `id` of the scope on screen, zoomed in to a readable level (out again
    /// when the node would not fit), and selects it.
    pub(super) fn show_node(&mut self, id: &NodeId, cx: &mut Context<Self>) {
        let ix = self.shared.graph.borrow().find(id.as_str());
        let Some(to) = ix.and_then(|ix| self.view_of(ix)) else { return };
        self.viewport = to;
        self.log(format_args!("find: showing {}", id.as_str()));
        self.select(SelectOp::Set(vec![Item::Node(self.editor.scope().clone(), id.clone())]), cx);
    }
}
