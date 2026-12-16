//! Edit > Find Node… (Ctrl+F): the palette in find mode lists the nodes and frames of the graph on screen,
//! matched on their title, then their type; Enter (or a click) centres the view on the pick and
//! selects it.

use gpui_kit::*;
use graft_graph::{Item, SelectOp};
use graft_types::{FrameId, NodeId};

use super::geometry;
use super::palette::fuzzy;
use super::project::is_fixed;
use super::view::CanvasView;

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
        let frames = graph.frames.iter().map(|f| Found { id: Target::Frame(FrameId::new(f.id.as_ref())), title: f.title.to_string(), kind: "Frame".into() });
        graph
            .nodes
            .iter()
            .filter(|n| !is_fixed(&n.id))
            .map(|n| {
                let id = NodeId::new(n.id.as_ref());
                let kind = nodes.and_then(|m| m.get(&id)).and_then(|d| self.editor.instance_spec(&doc, d)).map(|s| crate::display::title(&s.title)).unwrap_or_default();
                Found { id: Target::Node(id), title: n.title.to_string(), kind }
            })
            .chain(frames)
            .collect()
    }

    /// Centres the view on node `id` of the scope on screen, zoomed in to a readable level (out again
    /// when the node would not fit), and selects it.
    pub(super) fn show_node(&mut self, id: &NodeId, cx: &mut Context<Self>) {
        let ix = self.shared.graph.borrow().find(id.as_str());
        let (Some(ix), Some(canvas)) = (ix, self.shared.bounds.get()) else { return };
        let r = geometry::node_bounds(&self.shared.graph.borrow().nodes[ix as usize]);
        self.viewport.center = r.center();
        self.viewport.zoom = self.viewport.zoom.max(graft_tokens::activity::REVEAL_MIN_ZOOM);
        let fits = |z: f32| r.size.width * z <= f32::from(canvas.size.width) && r.size.height * z <= f32::from(canvas.size.height);
        while !fits(self.viewport.zoom) && self.viewport.zoom > graft_tokens::zoom::LOD_COMPACT {
            self.viewport.zoom *= 0.9;
        }
        self.log(format_args!("find: showing {}", id.as_str()));
        self.select(SelectOp::Set(vec![Item::Node(self.editor.scope().clone(), id.clone())]), cx);
    }
}
