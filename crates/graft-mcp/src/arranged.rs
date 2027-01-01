//! Where the nodes and frames of a workflow are, as the user sees them: as the window drew the cards last, else with sizes
//! estimated from their rows.

use crate::call::Call;
use graft_core::{
    CardView, DocId, ScopeView,
    graph::{
        EditOp, GraphDoc, Scope,
        arrange::{
            self,
            look::{Arrangement, look},
        },
        assets::is_asset_node,
    },
    types::{NodeId, NodeSpec, NodeTypeRef},
};
use std::{collections::BTreeMap, sync::Arc};

/// What is known of the cards of some scopes.
pub(crate) struct Cards {
    drawn: BTreeMap<String, ScopeView>,
    pub specs: BTreeMap<NodeTypeRef, Arc<NodeSpec>>,
}

impl Cards {
    pub async fn of(c: &Call<'_>, doc: &DocId, graph: &GraphDoc, scopes: &[Scope]) -> Self {
        // An app of an earlier version does not know the question.
        let drawn = c.engine.card_views(doc.clone()).await.unwrap_or_default();
        let mut specs = BTreeMap::new();
        for scope in scopes {
            let nodes = (graph.scope_nodes(scope).into_iter()).flat_map(|n| n.values());
            for ty in nodes.map(|n| &n.ty) {
                if specs.contains_key(ty) || !matches!(ty, NodeTypeRef::Plugin { .. }) {
                    continue;
                }
                if let Ok(spec) = c.engine.describe_node(ty.clone()).await {
                    specs.insert(ty.clone(), Arc::new(spec));
                }
            }
        }
        let drawn = drawn.0;
        Self { drawn, specs }
    }

    pub fn drawn(&self, scope: &Scope, id: &NodeId) -> Option<&CardView> {
        self.drawn.get(&scope.to_string())?.nodes.get(id)
    }

    /// A card's rows, and its size as the user sees it.
    pub fn card(&self, graph: &GraphDoc, scope: &Scope, id: &NodeId) -> arrange::Card {
        let node = graph.node(scope, id);
        let spec = node.and_then(|n| self.specs.get(&n.ty)).map(Arc::as_ref);
        let size = self.drawn(scope, id).and_then(|d| d.size);
        if let Some(spec) = spec.filter(|_| node.is_some_and(|n| is_asset_node(&n.ty))) {
            return arrange::asset_card(graph, scope, id, spec, size);
        }
        let layout = graph.scope_layout(scope).and_then(|l| l.nodes.get(id));
        let mut card = arrange::card(node, layout, spec, Some(&graph.assets));
        if let Some(size) = size {
            card.size = size;
        }
        card
    }

    pub fn look(&self, graph: &GraphDoc, scope: &Scope) -> Arrangement {
        let (graph, _) = self.settled(graph, scope, true);
        look(&graph, scope, &|id| self.card(&graph, scope, id).size)
    }

    /// The workflow with everything where it is drawn: a card that grew pushes those below it down without an edit. With the
    /// edit that saves it so, which no locked node or frame is part of; `all`: they are where they are drawn too.
    pub fn settled(&self, graph: &GraphDoc, scope: &Scope, all: bool) -> (GraphDoc, Vec<EditOp>) {
        let (mut graph, mut ops) = (graph.clone(), Vec::new());
        let Some(view) = self.drawn.get(&scope.to_string()) else {
            return (graph, ops);
        };
        if view.frames.is_empty() && view.nodes.values().all(|n| n.down == 0.0) {
            return (graph, ops);
        }
        let layout = graph.scope_layout_mut(scope);
        for (id, card) in view.nodes.iter().filter(|(_, n)| n.down != 0.0) {
            let Some(l) = layout.nodes.get_mut(id).filter(|l| all || !l.locked) else {
                continue;
            };
            l.pos[1] += card.down;
            ops.push(EditOp::MoveNodes {
                scope: scope.clone(),
                ids: vec![id.clone()],
                delta: [0.0, card.down],
            });
        }
        for (id, taller) in &view.frames {
            let Some(f) = layout.frames.get_mut(id).filter(|f| all || !f.locked) else {
                continue;
            };
            f.rect[3] += taller;
            ops.push(EditOp::UpdateFrame {
                scope: scope.clone(),
                id: id.clone(),
                frame: f.clone(),
            });
        }
        (graph, ops)
    }
}
