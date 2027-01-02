//! What the publishing nodes' controls ask the canvas for: the saved variables (the list behind the Variable node's
//! caret, its chip) and the rows editor of HTTP request's fields.

use gpui_kit::*;
use graft_graph::{EditOp, Transaction};
use graft_types::{InPortRef, NodeId, PortName};

use super::controls::Key;
use super::events::{CanvasEvent, InputTarget};
use super::model::Value;
use super::view::CanvasView;

/// The wired value numbers ({0}, {1} …) the rows of a fields text use.
pub fn wired_numbers(text: &str) -> Vec<u32> {
    let Ok(serde_json::Value::Array(rows)) = serde_json::from_str::<serde_json::Value>(text) else { return Vec::new() };
    let mut out: Vec<u32> = rows
        .iter()
        .filter_map(|r| r.get("value").and_then(|v| v.as_str()))
        .filter_map(|v| v.strip_prefix('{')?.strip_suffix('}')?.parse::<u32>().ok())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

impl CanvasView {
    /// A workflow was read from this file (a picture, one of another program) and opens as a new one: if this machine
    /// never made or saved it, it is from elsewhere. A workflow file is told by the engine when it opens.
    pub fn flag_outside(&self, doc: &graft_graph::GraphDoc, file: &std::path::Path) {
        if let Some(engine) = &self.engine {
            engine.arrived_from(doc, file);
        }
    }

    #[cfg(test)]
    pub(crate) fn readable_for_test(&self, path: std::path::PathBuf) -> Option<std::path::PathBuf> {
        self.editor.readable(path)
    }

    /// The workflow on screen; files of assets that it may not read have no path.
    pub(crate) fn graph_to_show(&self) -> std::sync::Arc<graft_graph::GraphDoc> {
        self.editor.with(|s| s.to_show())
    }

    /// A bundle the engine unpacked and opened: its document is the tab.
    pub(crate) fn show_bundle(&mut self, doc: &graft_core::DocId, cx: &mut Context<Self>) {
        self.adopt_document(doc, cx);
        let Some(uid) = self.uid_of_doc(doc) else { return };
        if let Some(i) = self.tab_of(uid) {
            self.activate_workflow(i, cx);
        }
        if let Some(path) = self.editor_of(uid).and_then(crate::editor::Editor::path) {
            let title = self.workflow_title();
            cx.emit(CanvasEvent::PathUsed { path, title });
        }
    }

    /// Reads the saved variables off the UI thread; the Variable node's list and chip follow.
    pub fn refresh_variables(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        let vars = engine.variables();
        let cache = self.actions.variables.clone();
        crate::rt::call(
            cx,
            async move { vars.list().map(|l| l.iter().map(graft_core::VariableName::from).collect::<Vec<_>>()).unwrap_or_default() },
            move |_, names, cx| {
                if *cache.borrow() != names {
                    *cache.borrow_mut() = names;
                    cx.notify();
                }
            },
        );
    }

    /// The names the Variable node's list shows, one line each.
    pub(super) fn variable_options(&self) -> std::rc::Rc<[SharedString]> {
        self.actions
            .variables
            .borrow()
            .iter()
            .map(|v| SharedString::from(if v.secret { format!("{}  (secret)", v.name) } else { v.name.clone() }))
            .collect()
    }

    /// The name a pick of line `i` of that list stands for.
    pub(super) fn variable_name_at(&self, i: usize) -> Option<String> {
        self.actions.variables.borrow().get(i).map(|v| v.name.clone())
    }

    /// The rows editor of an HTTP request's fields (the shell opens it).
    pub(super) fn request_fields(&mut self, key: Key, cx: &mut Context<Self>) {
        let (Some(target), Some(row)) = (self.target_of(key), self.shared.graph.borrow().nodes.get(key.0 as usize).map(|n| (n.title.to_string(), n.inputs.get(key.1 as usize).map(|r| r.value.clone())))) else { return };
        let text = match row.1 {
            Some(Value::Text(t)) => t.to_string(),
            _ => String::new(),
        };
        self.log(format_args!("fields editor {}.{}", target.node, target.port));
        cx.emit(CanvasEvent::EditFields { target, node: row.0, text });
    }

    /// The rows editor saved: the fields text becomes one edit, and the wired value inputs the rows use are added
    /// in the same undo step.
    pub fn apply_fields(&mut self, target: &InputTarget, text: String, cx: &mut Context<Self>) {
        if self.key_of(target).is_none() {
            return;
        }
        let scope = self.editor.scope().clone();
        let id = NodeId::new(target.node.as_ref());
        // The wired value inputs the node stores now (the empty one a list input shows is not stored).
        let have = self
            .editor
            .doc()
            .scope_nodes(&scope)
            .and_then(|nodes| nodes.get(&id).map(|n| n.inputs.keys().filter(|k| k.base() == "values" && k.variadic_index().is_some()).count()))
            .unwrap_or(0);
        let need = wired_numbers(&text).last().map_or(0, |n| *n as usize + 1);
        let to = InPortRef { node: id.clone(), port: PortName::new(target.port.as_ref()) };
        let mut ops = vec![EditOp::SetInput { scope: scope.clone(), to, value: serde_json::Value::String(text) }];
        for _ in have..need {
            ops.push(EditOp::AddVariadicPort { scope: scope.clone(), id: id.clone(), port: PortName::new("values") });
        }
        let label = format!("Edit the fields of {}", self.node_title(&target.node));
        self.end_coalescing();
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }
}

#[cfg(test)]
mod tests {
    use super::wired_numbers;

    #[test]
    fn wired_rows_are_found_by_their_numbers() {
        let text = r#"[{"name":"a","value":"{1}","kind":"text"},{"name":"b","value":"x {0}","kind":"text"},{"name":"c","value":"{0}"},{"name":"d","value":"plain"}]"#;
        assert_eq!(wired_numbers(text), vec![0, 1]);
        assert!(wired_numbers("[]").is_empty());
        assert!(wired_numbers("nope").is_empty());
    }
}
