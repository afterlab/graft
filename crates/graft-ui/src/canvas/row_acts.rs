//! What a node card's controls ask the canvas view for: open or close the "Advanced" fold, locate or
//! download what an issue names, pick a model or a file, launch the mask painter, edit a prompt. Values themselves go through `commit_value`.

use gpui_kit::*;
use graft_graph::{EditOp, Transaction};
use graft_registry::ModelEntry;
use graft_types::{InPortRef, ModelRef, NodeId, PortName};
use std::path::PathBuf;

use super::controls::{Key, RowAct};
use super::events::{CanvasEvent, InputTarget};
use super::model::{Value, WidgetKind};
use super::view::CanvasView;

impl CanvasView {
    pub(super) fn target_of(&self, key: Key) -> Option<InputTarget> {
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(key.0 as usize)?;
        Some(InputTarget { node: node.id.clone(), port: node.inputs.get(key.1 as usize)?.port.name.clone() })
    }

    pub(super) fn key_of(&self, target: &InputTarget) -> Option<Key> {
        let graph = self.shared.graph.borrow();
        let ix = graph.find(&target.node)?;
        let input = graph.nodes[ix as usize].inputs.iter().position(|r| r.port.name == target.port)?;
        Some((ix, input as u16))
    }

    pub(super) fn row_act(&mut self, act: RowAct, window: &mut Window, cx: &mut Context<Self>) {
        match act {
            RowAct::Fold(ix) => self.toggle_fold(ix, cx),
            RowAct::Collapse(ix) => self.toggle_collapse_node(ix, cx),
            RowAct::Reset(key) => self.reset_input(key, cx),
            RowAct::Locate(ix, n) => self.locate(ix, n, cx),
            RowAct::Download(ix, n) => {
                let what = self.shared.graph.borrow().nodes.get(ix as usize).and_then(|node| node.issues.get(n)).and_then(|i| i.download.clone());
                if let Some((plugin, model)) = what {
                    self.log(format_args!("download {plugin}/{model}"));
                    cx.emit(CanvasEvent::DownloadModel { plugin: plugin.to_string(), model: model.to_string() });
                }
            }
            RowAct::PickModel(key) => self.request_model(key, cx),
            RowAct::PickFile(key) => self.pick_file(key, cx),
            RowAct::FromAssets(key) => self.take_from_assets(key, window, cx),
            RowAct::PaintMask(key) => self.request_mask(key, cx),
            RowAct::CurveDown(key, at, clicks) => self.begin_curve(key, at, clicks, window, cx),
            RowAct::CurveChannel(key, channel) => {
                self.actions.curve_channel.borrow_mut().insert(key, channel);
                cx.notify();
            }
            RowAct::Pose(key, act) => self.pose_act(key, act, window, cx),
            RowAct::Region(key, act) => self.region_act(key, act, window, cx),
            RowAct::EditPrompt(key) => {
                self.widgets.focus(key, window, cx);
                cx.notify();
            }
            RowAct::LargePrompt(key) => self.open_large_prompt(Some(key.0), window, cx),
            RowAct::EditText(key, at, word) => {
                self.widgets.focus_text(key, at, word, window, cx);
                cx.notify();
            }
            RowAct::PickRow(key, n) => self.request_row_model(key, n, cx),
            RowAct::Add(s) => self.add_at(s, window, cx),
            RowAct::Remove(s) => self.remove_at(s, window, cx),
            RowAct::SocketMenu(s) => self.open_socket_menu(s, window, cx),
            RowAct::EditNumber(spot) => self.edit_number(spot, window, cx),
            RowAct::EditFields(key) => self.request_fields(key, cx),
            RowAct::Name(key, act) => self.name_act(key, act, window, cx),
            RowAct::Refresh => cx.notify(),
        }
    }

    fn toggle_fold(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some(id) = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| n.id.to_string()) else { return };
        if !self.folds.remove(&id) {
            self.folds.insert(id.clone());
        }
        self.log(format_args!("fold {id} {}", if self.folds.contains(&id) { "open" } else { "closed" }));
        self.refresh(cx);
    }

    pub(super) fn apply_fix(&mut self, ix: u32, n: usize, cx: &mut Context<Self>) {
        let tx = self
            .shared
            .graph
            .borrow()
            .nodes
            .get(ix as usize)
            .and_then(|node| node.issues.get(n))
            .and_then(|issue| issue.fix.as_ref().map(|(_, tx)| (**tx).clone()));
        if let Some(tx) = tx {
            self.transact(tx, cx);
        }
    }

    /// The model picker for a model input, opening under the input's field (the node panned into view first).
    pub(super) fn request_model(&mut self, key: Key, cx: &mut Context<Self>) {
        let Some(at) = self.row_anchor(key, cx) else { return };
        let (Some(target), Some(row)) = (self.target_of(key), self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).cloned()) else { return };
        let Some(WidgetKind::Model { kind, folder, archs }) = row.widget else { return };
        let current = match &row.value {
            Value::Text(t) if !t.is_empty() => Some(t.to_string()),
            _ => None,
        };
        self.log(format_args!("model picker {}.{} kind={kind}", target.node, target.port));
        cx.emit(CanvasEvent::PickModel { target, kind: kind.to_string(), archs: archs.iter().map(|a| a.to_string()).collect(), folder, current, at });
    }

    /// The model picker for row `n` of a repeat-rows input (Z2); the pick edits that row.
    fn request_row_model(&mut self, key: Key, n: usize, cx: &mut Context<Self>) {
        let Some(at) = self.row_anchor(key, cx) else { return };
        let (Some(target), Some(row)) = (self.target_of(key), self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).cloned()) else { return };
        let Some((kind, current)) = crate::models::picker::row_request(&row, n) else { return };
        crate::models::picker::pending_row(target.clone(), n, cx);
        self.log(format_args!("model picker {}.{} row {n} kind={kind}", target.node, target.port));
        cx.emit(CanvasEvent::PickModel { target, kind, archs: Vec::new(), folder: false, current, at });
    }

    fn request_mask(&mut self, key: Key, cx: &mut Context<Self>) {
        let Some(target) = self.target_of(key) else { return };
        let graph = self.shared.graph.borrow();
        let node = &graph.nodes[key.0 as usize];
        let image_port = match &node.inputs[key.1 as usize].widget {
            Some(WidgetKind::Mask { image_port }) => image_port.clone(),
            _ => None,
        };
        let image = image_port
            .and_then(|port| node.inputs.iter().find(|r| r.port.name == port))
            .and_then(|r| match &r.value {
                Value::Text(p) if !p.is_empty() && !r.linked => Some(PathBuf::from(p.as_ref())),
                _ => None,
            });
        drop(graph);
        // Kept relative (a located or bundled input) it is relative to the document's folder.
        let image = image.and_then(|p| {
            let dir = self.workflow_folder().filter(|_| p.is_relative());
            self.editor.readable(dir.map_or(p.clone(), |dir| dir.join(&p)))
        });
        self.log(format_args!("mask painter {}.{}", target.node, target.port));
        cx.emit(CanvasEvent::PaintMask { target, image });
    }

    /// The file or folder dialog; the chosen path becomes one edit of the input.
    fn pick_file(&mut self, key: Key, cx: &mut Context<Self>) {
        let Some(target) = self.target_of(key) else { return };
        let folder = {
            let graph = self.shared.graph.borrow();
            let row = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize));
            matches!(row.and_then(|r| r.widget.as_ref()), Some(WidgetKind::Folder { .. }))
        };
        let options = PathPromptOptions { files: !folder, directories: folder, multiple: false, prompt: None };
        let picked = cx.prompt_for_paths(options);
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else { return };
            let Some(path) = paths.into_iter().next() else { return };
            this.update(cx, |view, cx| {
                if let Some(key) = view.key_of(&target) {
                    view.commit_value(key, Value::Text(path.to_string_lossy().into_owned().into()), false, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    /// A model chosen in the picker becomes the input's constant, one edit.
    pub fn apply_model(&mut self, target: &InputTarget, entry: &ModelEntry, cx: &mut Context<Self>) {
        // Z2: a pick for a row of a repeat-rows input edits that row (and the input's files).
        let row_ops = crate::models::picker::row_pick_ops(&self.shared.graph.borrow(), self.editor.scope(), target, entry, cx);
        if let Some(ops) = row_ops {
            let label = format!("Choose {} for {} · {}", entry.name, self.node_title(&target.node), target.port);
            self.end_coalescing();
            self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
            return;
        }
        let to = InPortRef { node: NodeId::new(target.node.as_ref()), port: PortName::new(target.port.as_ref()) };
        let model = ModelRef {
            sha256: entry.sha256.clone(),
            name: entry.name.clone(),
            kind: entry.detected.kind.clone(),
            arch: entry.detected.arch.clone(),
            size: Some(entry.size),
            folder: entry.is_folder(),
            sources: Vec::new(),
        };
        let Ok(value) = serde_json::to_value(&model) else { return };
        let label = format!("Choose {} for {} · {}", entry.name, self.node_title(&target.node), target.port);
        let mut ops = vec![EditOp::SetInput { scope: self.editor.scope().clone(), to, value }];
        // MI: the model's per-model defaults go to the samplers it feeds, in the same undo step.
        let scope = self.editor.scope();
        let loader = self.editor.doc().node(scope, &NodeId::new(target.node.as_ref())).map(|n| n.ty.clone());
        let from_0 = loader.is_some_and(|ty| graft_graph::counts_cfg_from_0(&ty));
        let defaults = crate::models::picker::default_ops(&self.shared.graph.borrow(), scope, &target.node, from_0, entry);
        ops.extend(defaults.ops);
        let tx = Transaction { ops, label: Some(label), coalesce: None };
        self.end_coalescing();
        if self.transact(tx, cx).is_some()
            && let Some(note) = defaults.note
        {
            self.notice(note);
        }
    }

    /// A model dropped on the canvas becomes its loader node at the drop point, one edit.
    pub(super) fn drop_loader(&mut self, request: &crate::models::LoaderRequest, at: Point<Pixels>, cx: &mut Context<Self>) {
        let p = self.graph_point(at);
        match request.transaction(self.editor.scope().clone(), None, [p.x, p.y]) {
            Ok(tx) => {
                self.end_coalescing();
                self.transact(tx, cx);
            }
            Err(e) => self.notice(format!("Cannot add a loader for {}: {e}", request.model.name)),
        }
    }

    pub(super) fn node_title(&self, id: &str) -> SharedString {
        let graph = self.shared.graph.borrow();
        graph.find(id).map(|ix| graph.nodes[ix as usize].title.clone()).unwrap_or_default()
    }
}
