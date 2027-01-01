//! Tells the engine how the cards of the scope on screen are drawn (`EngineApi::card_views`): their sizes, how far one that
//! grew pushed the others down, and the pictures they show. The Assistant and programs outside see the workflow by it.

use graft_core::{CardView, DocId, ScopeView};
use graft_graph::Scope;
use graft_types::{FrameId, NodeId};
use std::collections::BTreeMap;
use std::path::PathBuf;

use super::geometry;
use super::gesture::Gesture;
use super::view::CanvasView;

/// What the engine was told last.
#[derive(Default)]
pub(super) struct Told {
    of: Option<(DocId, Scope, u64)>,
    view: ScopeView,
    pictures: Vec<(u32, PathBuf)>,
}

impl CanvasView {
    /// After the cards were placed: when something of them is new.
    pub(super) fn tell_cards(&mut self) {
        // Under the pointer they are on their way.
        if matches!(self.gesture, Gesture::Move(_) | Gesture::Resize(_)) {
            return;
        }
        let (Some(engine), Some(doc)) = (&self.engine, self.editor.doc_id()) else { return };
        let of = (doc.clone(), self.editor.scope().clone(), self.editor.revision());
        let pictures: BTreeMap<u32, PathBuf> = self.media_slots.pictures().into_iter().collect();
        let graph = self.shared.graph.borrow();
        let card = |(ix, node): (usize, &super::model::CanvasNode)| {
            let size = geometry::node_bounds(node).size;
            let picture = pictures.get(&(ix as u32)).cloned();
            (NodeId::new(node.id.as_ref()), CardView { size: Some([size.width, size.height]), down: node.shift, picture })
        };
        let view = ScopeView {
            nodes: graph.nodes.iter().enumerate().map(card).collect(),
            frames: graph.frames.iter().filter(|f| f.grown != 0.0).map(|f| (FrameId::new(f.id.as_ref()), f.grown)).collect(),
        };
        drop(graph);
        if self.told.of.as_ref() == Some(&of) && self.told.view == view {
            return;
        }
        engine.set_card_views(&of.0, &of.1, self.editor.doc(), view.clone());
        self.told = Told { of: Some(of), view, pictures: pictures.into_iter().collect() };
    }

    /// After the media were fed, which may change a picture and no size.
    pub(super) fn tell_pictures(&mut self) {
        if self.told.pictures != self.media_slots.pictures() {
            self.tell_cards();
        }
    }
}
