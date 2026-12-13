//! Edit > Find Node… (Ctrl+F): the palette in find mode lists the nodes of the graph on screen,
//! matched on their title, then their type; Enter (or a click) centres the view on the pick and
//! selects it.

use gpui_kit::*;
use graft_graph::{Item, SelectOp};
use graft_types::NodeId;

use super::geometry;
use super::palette::fuzzy;
use super::project::is_fixed;
use super::view::CanvasView;

/// One node of the graph on screen in the find list.
#[derive(Clone, Debug)]
pub struct Found {
    pub id: NodeId,
    pub title: String,
    /// The node type's title (shown muted when it differs from the node's own).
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
    /// Edit > Find Node…: the palette over the nodes of the scope on screen.
    pub(super) fn open_find(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let nodes = doc.scope_nodes(self.editor.scope());
        let found: Vec<Found> = self
            .shared
            .graph
            .borrow()
            .nodes
            .iter()
            .filter(|n| !is_fixed(&n.id))
            .map(|n| {
                let id = NodeId::new(n.id.as_ref());
                let kind = nodes.and_then(|m| m.get(&id)).and_then(|d| self.editor.instance_spec(&doc, d)).map(|s| crate::display::title(&s.title)).unwrap_or_default();
                Found { id, title: n.title.to_string(), kind }
            })
            .collect();
        let at = self.drop_point();
        self.open_list(at, None, Some(found), window, cx);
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
