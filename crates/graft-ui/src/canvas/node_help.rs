//! ND: the canvas side of node help and subgraph publishing (the pages and the pack are in `crate::help`).

use super::*;
use graft_graph::Scope;

impl CanvasView {
    /// The first selected node's type.
    pub(super) fn selected_type(&self) -> Option<graft_types::NodeTypeRef> {
        let id = self.selected_nodes().into_iter().next()?;
        self.editor
            .doc()
            .scope_nodes(self.editor.scope())?
            .get(&id)
            .map(|n| n.ty.clone())
    }

    /// Opens the help page of the selected node, or says there is none.
    pub(super) fn node_help(&mut self, cx: &mut Context<Self>) {
        let Some(ty) = self.selected_type() else {
            self.notice("Select a node to see its help");
            return;
        };
        let title = self
            .editor
            .catalog()
            .resolve(&ty)
            .map_or_else(|| ty.to_string(), |s| s.title.clone());
        match crate::help::node_page(self.editor.catalog(), &ty) {
            Some(page) => {
                if let Err(e) = crate::help::show_page(&title, &page, cx) {
                    self.notice(e);
                }
            }
            None => self.notice(format!("{title} has no help page")),
        }
    }

    /// Whether the selected node ships a help page (the node menu shows its row only then).
    pub(super) fn has_node_help(&self) -> bool {
        self.selected_type()
            .is_some_and(|ty| crate::help::node_page(self.editor.catalog(), &ty).is_some())
    }

    /// Publishes the open subgraph, or the one the selected subgraph node calls, to the user's node pack.
    pub(super) fn publish_subgraph(&mut self, cx: &mut Context<Self>) {
        let id = match self.editor.scope() {
            Scope::Subgraph(id) => Some(id.clone()),
            Scope::Root => match self.selected_type() {
                Some(graft_types::NodeTypeRef::Subgraph(id)) => Some(id),
                _ => None,
            },
        };
        let Some(id) = id else {
            self.notice("Open a subgraph, or select a subgraph node, to publish it");
            return;
        };
        match crate::help::publish_subgraph(&self.editor.doc(), &id) {
            Ok(msg) => self.notice(msg),
            Err(e) => self.notice(format!("Could not publish: {e}")),
        }
        cx.notify();
    }
}
