//! Locate: a node whose input names a file or a model that cannot be found offers Locate in its hover
//! card (and in the status line of a refused Run). A missing file is found by the engine's validation (`file.missing`, `file.hash_changed`
//! for a document it holds); Locate asks for the file and points the input at it (`locate_file`: a
//! saved document keeps a copy next to itself). A missing model opens the model picker.

use gpui_kit::*;
use graft_core::{EngineApi, FileTarget, GraphSource};
use graft_graph::{Origin, SpecSource as _};
use graft_types::{InPortRef, NodeId, PortName};
use std::collections::HashMap;

use super::model::{Issue, Locate};
use super::view::CanvasView;
use crate::rt;

/// The file diagnostics of the document on screen for the revision they were computed at.
#[derive(Default)]
pub(super) struct FileIssues {
    key: Option<(u64, u64)>,
    pending: bool,
    by_node: HashMap<String, Vec<Issue>>,
}

impl FileIssues {
    pub fn issues(&self) -> &HashMap<String, Vec<Issue>> {
        &self.by_node
    }
}

/// A dev preset for the Locate answer: the file the dialog would return (the headless compositor
/// has no file dialog).
static ANSWER: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

#[cfg(feature = "dev")]
pub fn preset_answer(path: std::path::PathBuf) {
    ANSWER.set(path).ok();
}

impl CanvasView {
    /// Asks the engine to validate the document once per revision (answers arrive later).
    pub(super) fn poll_file_issues(&mut self, cx: &mut Context<Self>) {
        let (Some(engine), Some(doc)) = (self.engine.clone(), self.editor.doc_id().cloned()) else { return };
        let key = (self.editor.uid(), self.editor.revision());
        if self.files.key == Some(key) || self.files.pending {
            return;
        }
        self.files.pending = true;
        let scope = self.editor.scope().clone();
        rt::call(
            cx,
            async move { engine.validate(GraphSource::Doc { doc }).await },
            move |view, answer, cx| {
                view.files.pending = false;
                view.files.key = Some(key);
                let mut by_node: HashMap<String, Vec<Issue>> = HashMap::new();
                for d in answer.map(|a| a.0).unwrap_or_default().into_iter().filter(|d| d.code.starts_with("file.") && d.scope == scope) {
                    let Some(node) = d.node else { continue };
                    let fix = d.fix.map(|tx| (SharedString::from(tx.label.clone().unwrap_or_else(|| "Use the found copy".into())), std::rc::Rc::new(tx)));
                    by_node.entry(node.to_string()).or_default().push(Issue {
                        error: false,
                        message: d.message.into(),
                        port: d.port.map(|p| p.to_string().into()),
                        fix,
                        kind: super::model::IssueKind::Unavailable,
                        locate: Some(Locate::File),
                        download: None,
                        install: false,
                    });
                }
                if by_node.len() != view.files.by_node.len() || by_node.iter().any(|(k, v)| view.files.by_node.get(k).is_none_or(|o| o.len() != v.len())) {
                    let old = std::mem::replace(&mut view.files.by_node, by_node);
                    let nodes: Vec<String> = old.into_keys().chain(view.files.by_node.keys().cloned()).collect();
                    view.show_issues_of(nodes.iter().map(String::as_str));
                }
                cx.notify();
            },
        );
    }

    /// The Locate button of node `ix`'s issue `n`.
    pub(super) fn locate(&mut self, ix: u32, n: usize, cx: &mut Context<Self>) {
        let (node, issue) = {
            let graph = self.shared.graph.borrow();
            let Some(node) = graph.nodes.get(ix as usize) else { return };
            let Some(issue) = node.issues.get(n).cloned() else { return };
            (node.id.to_string(), issue)
        };
        let Some(port) = issue.port.clone() else { return };
        let Some(key) = self.key_of(&super::events::InputTarget { node: node.clone().into(), port: port.clone() }) else { return };
        match issue.locate {
            Some(Locate::Model) => self.request_model(key, cx),
            Some(Locate::File) => self.locate_file(node, port.to_string(), key, cx),
            None => {}
        }
    }

    /// Where a picker for input `key` opens: under its field on the node. A field not fully on screen
    /// (Locate from the status line, a node near an edge) is brought into view first, as Find Node shows a node.
    pub(super) fn row_anchor(&mut self, key: super::controls::Key, cx: &mut Context<Self>) -> Option<Point<Pixels>> {
        let canvas = self.shared.bounds.get()?;
        let (id, field) = {
            let graph = self.shared.graph.borrow();
            let node = graph.nodes.get(key.0 as usize)?;
            (NodeId::new(node.id.as_ref()), super::geometry::control_rect(node, key.1 as usize))
        };
        let on_screen = |r: Bounds<Pixels>| r.left() >= canvas.left() && r.right() <= canvas.right() && r.top() >= canvas.top() && r.bottom() <= canvas.bottom();
        if !on_screen(self.viewport.rect_to_screen(field, canvas)) {
            self.show_node(&id, cx);
        }
        let r = self.viewport.rect_to_screen(field, canvas);
        Some(point(r.left(), r.bottom()))
    }

    #[cfg(test)]
    pub(crate) fn locate_for_test(&mut self, node: &str, port: &str, cx: &mut Context<Self>) {
        let target = super::events::InputTarget { node: node.to_owned().into(), port: port.to_owned().into() };
        let key = self.key_of(&target).expect("an input");
        self.locate_file(node.to_owned(), port.to_owned(), key, cx);
    }

    fn locate_file(&mut self, node: String, port: String, key: super::controls::Key, cx: &mut Context<Self>) {
        let at = (NodeId::new(node.as_str()), PortName::new(port.as_str()));
        let spec = self.editor.doc().node(self.editor.scope(), &at.0).and_then(|n| self.editor.catalog().spec(&n.ty));
        let folder = spec.is_some_and(|spec| graft_types::reach::reads_path(&spec, &at.1));
        let prompt = if folder { "Choose Folder" } else { "Locate" };
        let options = PathPromptOptions { files: !folder, directories: folder, multiple: false, prompt: Some(prompt.into()) };
        let preset = ANSWER.get().cloned();
        let picked = cx.prompt_for_paths(options);
        let (engine, doc) = (self.engine.clone(), self.editor.doc_id().cloned());
        let scope = self.editor.scope().clone();
        cx.spawn(async move |this, cx| {
            let path = match preset {
                Some(path) => path,
                None => {
                    let Ok(Ok(Some(paths))) = picked.await else { return };
                    let Some(path) = paths.into_iter().next() else { return };
                    path
                }
            };
            match (engine, doc) {
                (Some(engine), Some(doc)) => {
                    let target = FileTarget { scope, to: InPortRef { node: NodeId::new(node.as_str()), port: PortName::new(port.as_str()) }, index: None };
                    let answer = rt::spawn(async move { engine.locate_file(doc, target, path, Origin::Ui).await.map(|_| ()) });
                    let result = answer.recv().await;
                    this.update(cx, |view, cx| {
                        match result {
                            Ok(Ok(())) => view.notice("Located the file".to_owned()),
                            Ok(Err(e)) => view.notice(format!("Cannot locate the file: {e}")),
                            Err(_) => {}
                        }
                        view.files.key = None;
                        view.refresh(cx);
                    })
                    .ok();
                }
                _ => {
                    // No engine document: point the input at the file directly.
                    this.update(cx, |view, cx| {
                        view.commit_value(key, super::model::Value::Text(path.to_string_lossy().into_owned().into()), false, cx);
                    })
                    .ok();
                }
            }
        })
        .detach();
    }
}
