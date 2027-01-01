//! The canvas's write path: every change is a transaction on the editor's session (one per gesture
//! or command, labelled for the history list), the selection is session state, and widget values
//! become `SetInput` edits (typing into a field coalesces into one history entry until a pause; a slider
//! drag moves only the view-model and commits once on release, so Escape leaves no entry). After
//! each change the scope is projected again; widget entities follow their rows by node id and port
//! name.

use gpui_kit::*;
use graft_graph::{Applied, CoalesceKey, EditOp, Input, Item, SelectOp, Transaction};
use graft_tokens::{self as tk, Size};
use graft_types::{Connectable, InPortRef, NodeId, OutPortRef, PortName};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

use super::controls::Key;
use super::events::CanvasEvent;
use super::geometry;
use super::gesture::Gesture;
use super::index::GridIndex;
use super::labels;
use super::model::{CanvasGraph, Side, Socket, Value, WidgetKind, slider_value};
use super::project::{self, ADD_SOCKET, is_fixed};
use super::values;
use super::view::CanvasView;
use super::wires;

/// The workflow before an edit.
struct Was {
    doc: std::sync::Arc<graft_graph::GraphDoc>,
    at: (u64, graft_graph::Scope),
    dirty: bool,
}

/// Every folder an output node saves into shows the folder an empty one stands for: the outputs folder of the
/// workflow's project, else the one of Preferences. A folder another node reads stands for none.
pub(super) fn show_save_folder(graph: &mut CanvasGraph, engine: Option<&graft_core::LocalEngine>, editor: &crate::editor::Editor) {
    let project = || graft_core::project::outputs_dir(editor.path()?.parent()?);
    let doc = editor.doc();
    let nodes = doc.scope_nodes(editor.scope());
    let reads = |id: &str| nodes.and_then(|n| n.get(&NodeId::new(id))).and_then(|n| editor.instance_spec(&doc, n)).is_some_and(|s| !s.output_node);
    // Merged and baked checkpoints go to `merges` inside it when the folder is empty.
    let merges = |id: &str| nodes.and_then(|n| n.get(&NodeId::new(id))).and_then(|n| editor.instance_spec(&doc, n)).is_some_and(|s| matches!(s.id.as_str(), "MergeCheckpoints" | "BakeLoRA"));
    let mut folder: Option<SharedString> = None;
    for node in graph.nodes.iter_mut().filter(|n| !reads(&n.id)) {
        let inside = merges(&node.id);
        for row in &mut node.inputs {
            if let Some(WidgetKind::Folder { usual }) = &mut row.widget {
                let shown = || project().or_else(|| Some(engine?.outputs_folder())).map_or_else(|| "Outputs folder".into(), |d| d.display().to_string().into());
                let base = folder.get_or_insert_with(shown).clone();
                *usual = if inside { std::path::Path::new(base.as_ref()).join("merges").display().to_string().into() } else { base };
            }
        }
    }
}

/// The undo step that typing into a field goes to. A pause, a paste, a cut, a completion and the change between
/// writing and deleting end it.
#[derive(Clone, Copy)]
pub struct Typing {
    pub key: Key,
    id: u64,
    last: std::time::Instant,
    deleting: bool,
    whole: bool,
}

/// How many recently added nodes keep their place on top.
const RAISED_MAX: usize = 256;

/// The session selection in view-model indices (current scope only), for drawing and gestures.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelView {
    pub nodes: HashSet<u32>,
    pub reroutes: HashSet<u32>,
    pub frames: HashSet<u32>,
    /// Selected links, as wire indices.
    pub links: HashSet<u32>,
}

/// The output port reference of a view-model socket.
pub fn out_ref(graph: &CanvasGraph, node: u32, index: u16) -> OutPortRef {
    let n = &graph.nodes[node as usize];
    OutPortRef { node: NodeId::new(n.id.as_ref()), port: PortName::new(n.outputs[index as usize].name.as_ref()) }
}

/// The input port reference of a view-model socket (also what identifies a link).
pub fn in_ref(graph: &CanvasGraph, node: u32, index: u16) -> InPortRef {
    let n = &graph.nodes[node as usize];
    InPortRef { node: NodeId::new(n.id.as_ref()), port: PortName::new(n.inputs[index as usize].port.name.as_ref()) }
}

fn item_text(item: &Item) -> String {
    match item {
        Item::Node(_, id) => id.to_string(),
        Item::Reroute(_, id) => format!("reroute {id}"),
        Item::Frame(_, id) => format!("frame {id}"),
        Item::Link(_, to) => format!("link {to}"),
    }
}

impl CanvasView {
    /// A probe line (`--probe`, development examples only).
    #[cfg_attr(not(feature = "dev"), allow(unused_variables))]
    pub(super) fn log(&self, args: fmt::Arguments) {
        #[cfg(feature = "dev")]
        if self.options.harness.probe {
            println!("{args}");
        }
    }

    /// A short message at the bottom of the canvas (refused edits, hints), also logged.
    pub(crate) fn notice(&mut self, msg: impl Into<SharedString>) {
        let msg = msg.into();
        self.log(format_args!("notice {msg}"));
        if let Some(held) = self.held_notices.as_mut() {
            if !held.contains(&msg) {
                held.push(msg);
            }
            return;
        }
        self.notice = Some(msg);
        self.notice_seq += 1;
        self.notice_due = true;
    }

    /// Start-up: notices raised from here on (files opened at launch) wait for [`Self::release_notices`].
    pub fn hold_notices(&mut self) {
        self.held_notices.get_or_insert_with(Vec::new);
    }

    /// The notices held during start-up, as one notice the toast shows once the window draws (its timer starts at
    /// the first frame), for longer than a usual toast.
    pub fn release_notices(&mut self, cx: &mut Context<Self>) {
        let held = self.held_notices.take().unwrap_or_default();
        if held.is_empty() {
            return;
        }
        let text: Vec<&str> = held.iter().map(|m| m.as_ref()).collect();
        self.notice(text.join(" "));
        self.notice_long = true;
        cx.notify();
    }

    // ----- items -----

    pub(super) fn node_item(&self, ix: u32) -> Option<Item> {
        let graph = self.shared.graph.borrow();
        let id = &graph.nodes.get(ix as usize)?.id;
        (!is_fixed(id)).then(|| Item::Node(self.editor.scope().clone(), NodeId::new(id.as_ref())))
    }

    pub(super) fn reroute_item(&self, ix: u32) -> Option<Item> {
        let graph = self.shared.graph.borrow();
        Some(Item::Reroute(self.editor.scope().clone(), graft_types::RerouteId::new(graph.reroutes.get(ix as usize)?.id.as_ref())))
    }

    pub(super) fn frame_item(&self, ix: u32) -> Option<Item> {
        let graph = self.shared.graph.borrow();
        Some(Item::Frame(self.editor.scope().clone(), graft_types::FrameId::new(graph.frames.get(ix as usize)?.id.as_ref())))
    }

    pub(super) fn link_item(&self, wire: u32) -> Option<Item> {
        let graph = self.shared.graph.borrow();
        let w = graph.wires.get(wire as usize)?;
        Some(Item::Link(self.editor.scope().clone(), in_ref(&graph, w.to.0, w.to.1)))
    }

    /// What `Connect` would answer for a wire between two sockets (`None`: never, same side or node). The
    /// "+" row of a subgraph's inputs or outputs card takes any wire, after every socket that fits.
    pub(super) fn connectable(&self, a: Socket, b: Socket) -> Option<Connectable> {
        if a.side == b.side || a.node == b.node {
            return None;
        }
        let graph = self.shared.graph.borrow();
        let (out, inp) = if a.side == Side::Output { (a, b) } else { (b, a) };
        let (from, to) = (out_ref(&graph, out.node, out.index), in_ref(&graph, inp.node, inp.index));
        drop(graph);
        if from.port.as_str() == ADD_SOCKET || to.port.as_str() == ADD_SOCKET {
            return self.new_socket(&from, &to).map(|_| Connectable::Maps);
        }
        Some(self.editor.can_connect(&from, &to))
    }

    // ----- selection -----

    fn sel_view(&self) -> SelView {
        let graph = self.shared.graph.borrow();
        let scope = self.editor.scope();
        let mut v = SelView::default();
        let mut wires: Option<HashMap<InPortRef, u32>> = None;
        for item in &self.editor.selection().items {
            match item {
                Item::Node(s, id) if s == scope => v.nodes.extend(graph.find(id.as_str())),
                Item::Reroute(s, id) if s == scope => v.reroutes.extend(graph.find_reroute(id.as_str())),
                Item::Frame(s, id) if s == scope => v.frames.extend(graph.find_frame(id.as_str())),
                Item::Link(s, to) if s == scope => {
                    let wires = wires.get_or_insert_with(|| graph.wires.iter().enumerate().map(|(i, w)| (in_ref(&graph, w.to.0, w.to.1), i as u32)).collect());
                    v.links.extend(wires.get(to));
                }
                _ => {}
            }
        }
        v
    }

    fn log_selection(&self) {
        let items: Vec<String> = self.editor.selection().items.iter().map(item_text).collect();
        self.log(format_args!("selection [{}]", items.join(", ")));
    }

    pub(super) fn select(&mut self, op: SelectOp, cx: &mut Context<Self>) {
        let before = self.editor.selection();
        // One thing at a time: what is selected, or the lit socket of a subgraph card.
        if !matches!(op, SelectOp::Clear) {
            self.socket = None;
        }
        self.editor.select(op);
        if self.editor.selection() != before {
            self.log_selection();
        }
        self.sel = self.sel_view();
        cx.notify();
    }

    // ----- transactions -----

    /// Applies one transaction; a refusal becomes a notice and the view shows the document again.
    pub(super) fn transact(&mut self, tx: Transaction, cx: &mut Context<Self>) -> Option<Applied> {
        let label = tx.label.clone().unwrap_or_else(|| "Edit".into());
        let before = self.editor.selection();
        let was = self.now();
        let result = self.editor.apply(tx);
        let applied = match result {
            Ok(applied) => {
                self.log_edit(&label);
                for d in &applied.diagnostics {
                    self.log(format_args!("diagnostic {} {}", d.code, d.message));
                }
                Some(applied)
            }
            Err(e) => {
                self.notice(format!("{label}: {e}"));
                None
            }
        };
        if !self.refresh_words(&was, cx) {
            self.refresh(cx);
        }
        if self.editor.selection() != before {
            self.log_selection();
        }
        applied
    }

    pub(super) fn log_edit(&self, label: &str) {
        let h = self.editor.history();
        self.log(format_args!("edit \"{label}\" rev={} history={} redo={}", self.editor.revision(), h.undo.len(), h.redo.len()));
    }

    pub(super) fn undo(&mut self, cx: &mut Context<Self>) {
        self.history_step(true, cx);
    }

    pub(super) fn redo(&mut self, cx: &mut Context<Self>) {
        self.history_step(false, cx);
    }

    /// The history list's click: `steps` undos (or redos) in one go.
    pub(super) fn history_jump(&mut self, undo: bool, steps: usize, cx: &mut Context<Self>) {
        for _ in 0..steps {
            self.history_step(undo, cx);
        }
    }

    fn history_step(&mut self, undo: bool, cx: &mut Context<Self>) {
        self.cancel_gesture(cx);
        self.end_coalescing();
        let before = self.editor.selection();
        let was = self.now();
        let done = if undo { self.editor.undo() } else { self.editor.redo() };
        match done {
            Some(_) => self.log_edit(if undo { "undo" } else { "redo" }),
            None => self.notice(if undo { "Nothing to undo" } else { "Nothing to redo" }),
        }
        if !self.refresh_words(&was, cx) {
            self.refresh(cx);
        }
        if self.editor.selection() != before {
            self.log_selection();
        }
    }

    /// Projects the current scope again (after an edit, undo, redo, a tab switch or a cancelled
    /// gesture). Widget entities follow their rows by node id and port name at the next frame.
    fn now(&self) -> Was {
        Was { doc: self.editor.doc(), at: (self.editor.revision(), self.editor.scope().clone()), dirty: self.editor.is_dirty() }
    }

    /// After an edit that changed only the words of one text: that row, its issues and the chips, instead of the whole
    /// workflow. False when it takes more than that.
    fn refresh_words(&mut self, was: &Was, cx: &mut Context<Self>) -> bool {
        let (doc, at) = (&*was.doc, &was.at);
        if self.seen != *at || self.issue_cache.0 != *at || self.editor.revision() == at.0 {
            return false;
        }
        let Some(words) = self.editor.with(|s| s.words_changed(doc)).filter(|w| w.scope == at.1) else { return false };
        let now = self.editor.doc();
        let assets = doc.assets != now.assets;
        let names = |n: &graft_graph::Node| {
            let named = n.inputs.get(&PortName::new(graft_graph::assets::NODE_NAME));
            named.is_some_and(|i| matches!(i, Input::Const { value } if value.as_str().is_some_and(|v| !v.is_empty())))
        };
        // An Asset node shows what its name means.
        if assets && now.nodes.values().any(|n| graft_graph::assets::is_asset_node(&n.ty) && names(n)) {
            return false;
        }
        let shared = self.shared.graph.clone();
        if !project::show_words(&self.editor, &mut shared.borrow_mut(), &words.to) {
            return false;
        }
        let key = (self.editor.revision(), at.1.clone());
        self.issue_cache.0 = key.clone();
        if words.was != words.is {
            self.exchange_issues(words.was, words.is);
            self.show_issues_of(words.nodes.iter().map(|(_, id)| id.as_str()));
        }
        if assets {
            self.actions.prompt.note_doc(&now);
        }
        let mut graph = std::mem::take(&mut *shared.borrow_mut());
        let mut moved = self.name_rows(&mut graph, cx);
        if let Some(node) = graph.find(words.to.node.as_str()).map(|ix| &mut graph.nodes[ix as usize]) {
            let high = node.slots.height;
            super::rows::relayout(node);
            moved |= node.slots.height != high;
        }
        if moved {
            super::clearance::keep_clear(&mut graph);
        }
        *shared.borrow_mut() = graph;
        // The field takes what an undo gave the text back.
        self.pending_rebind.get_or_insert_with(|| Box::new(Some));
        if moved {
            self.reindex();
        }
        self.seen = key;
        if self.editor.is_dirty() {
            self.keep_preview(self.editor.uid(), cx);
        }
        self.ask_names(cx);
        // The tabs show that it is not saved; the chat lists the assets it uses.
        if self.editor.is_dirty() != was.dirty || assets {
            cx.emit(CanvasEvent::WorkflowsChanged);
        }
        cx.notify();
        true
    }

    /// Marks these nodes anew with the issues they have now.
    pub(super) fn show_issues_of<'a>(&self, nodes: impl Iterator<Item = &'a str>) {
        let issues = self.issues_with_failures();
        let mut graph = self.shared.graph.borrow_mut();
        for id in nodes {
            if let Some(ix) = graph.find(id) {
                project::show_issues(&mut graph.nodes[ix as usize], issues.get(id).cloned().unwrap_or_default());
            }
        }
        project::show_coming(&mut graph, self.coming);
    }

    /// The models this workflow misses are being downloaded, or are not any more.
    pub(crate) fn set_coming(&mut self, coming: bool, cx: &mut Context<Self>) {
        if self.coming != coming {
            self.coming = coming;
            project::show_coming(&mut self.shared.graph.borrow_mut(), coming);
            cx.notify();
        }
    }

    /// Takes the issues of the diagnostics `was` away and puts those of `is` in their place.
    fn exchange_issues(&mut self, was: Vec<graft_graph::Diagnostic>, is: Vec<graft_graph::Diagnostic>) {
        let scope = self.editor.scope().clone();
        let old = project::issues_of(&self.editor, &scope, was);
        let new = project::issues_of(&self.editor, &scope, is);
        let all = &mut self.issue_cache.1;
        for (node, gone) in old {
            if let Some(list) = all.get_mut(&node) {
                list.retain(|i| !gone.iter().any(|g| (g.error, g.kind, &g.message, &g.port) == (i.error, i.kind, &i.message, &i.port)));
            }
        }
        for (node, more) in new {
            let list = all.entry(node).or_default();
            list.extend(more);
            list.sort_by_key(|i| !i.error);
        }
        all.retain(|_, list| !list.is_empty());
    }

    pub(super) fn refresh(&mut self, cx: &mut Context<Self>) {
        self.editor.prune_tabs();
        self.actions.prompt.note_doc(&self.editor.doc());
        let same_scope = self.seen.1 == *self.editor.scope();
        let old: Vec<(SharedString, Vec<SharedString>)> = if same_scope {
            self.shared.graph.borrow().nodes.iter().map(|n| (n.id.clone(), n.inputs.iter().map(|r| r.port.name.clone()).collect())).collect()
        } else {
            Vec::new()
        };
        if !same_scope {
            self.actions.numbers.forget();
        }
        let key = (self.editor.revision(), self.editor.scope().clone());
        if self.issue_cache.0 != key {
            self.issue_cache = (key, project::issues_by_node(&self.editor, self.editor.scope()));
        }
        // Nodes that were not there before (added, pasted, duplicated, restored) go on top.
        if same_scope {
            let doc = self.editor.doc();
            let before: HashSet<&str> = old.iter().map(|(id, _)| id.as_ref()).collect();
            let added: Vec<SharedString> = doc.scope_nodes(self.editor.scope()).into_iter().flat_map(|n| n.keys()).map(|id| SharedString::from(id.to_string())).filter(|id| !before.contains(id.as_ref() as &str)).collect();
            let fresh: HashSet<&SharedString> = added.iter().collect();
            self.raised.retain(|id| !fresh.contains(id));
            self.raised.extend(added);
            let excess = self.raised.len().saturating_sub(RAISED_MAX);
            self.raised.drain(..excess);
        }
        let mut graph = project::project(&self.editor, &self.folds, &self.issues_with_failures(), &self.raised);
        show_save_folder(&mut graph, self.engine.as_deref(), &self.editor);
        self.show_run_seeds(&mut graph);
        self.name_rows(&mut graph, cx);
        project::show_coming(&mut graph, self.coming);
        super::clearance::keep_clear(&mut graph);
        let mut remap: HashMap<Key, Key> = HashMap::new();
        for (oi, (id, ports)) in old.iter().enumerate() {
            let Some(ni) = graph.find(id) else { continue };
            for (op, name) in ports.iter().enumerate() {
                if let Some(np) = graph.nodes[ni as usize].inputs.iter().position(|r| r.port.name == *name) {
                    remap.insert((oi as u32, op as u16), (ni, np as u16));
                }
            }
        }
        let next: Box<dyn Fn(Key) -> Option<Key>> = match self.pending_rebind.take() {
            Some(prev) => Box::new(move |k| prev(k).and_then(|k| remap.get(&k).copied())),
            None => Box::new(move |k| remap.get(&k).copied()),
        };
        self.pending_rebind = Some(next);
        *self.shared.graph.borrow_mut() = graph;
        self.seen = (self.editor.revision(), self.editor.scope().clone());
        self.sel = self.sel_view();
        self.hover = Default::default();
        self.reindex();
        // An edit keeps the preview: the next one opens in a tab of its own.
        if self.editor.is_dirty() {
            self.keep_preview(self.editor.uid(), cx);
        }
        self.ask_names(cx);
        cx.emit(CanvasEvent::WorkflowsChanged);
        cx.notify();
    }

    /// Rebuilds the spatial indices from the view-model (after a projection or a drag step).
    pub(super) fn reindex(&mut self) {
        let graph = self.shared.graph.borrow();
        let nodes = GridIndex::build(graph.nodes.iter().map(geometry::node_bounds));
        let style = self.settings.wire_style;
        let bounds: Vec<Bounds<f32>> = graph.wires.iter().map(|w| wires::bounds(&wires::points(&graph, w), style)).collect();
        let wire_index = GridIndex::build(bounds.iter().copied());
        drop(graph);
        self.shared.nodes = Rc::new(nodes);
        self.shared.wires = Rc::new(wire_index);
        self.shared.wire_bounds = Rc::new(bounds);
        self.shared.generation.set(self.shared.generation.get() + 1);
        self.tell_cards();
    }

    // ----- widget values -----

    /// A value set by a control (step buttons, toggle, option pick, slider drag). During a drag of
    /// that row's slider the value only moves the view-model; `finish_slider` commits it.
    pub(super) fn set_value(&mut self, key: Key, value: Value, _: &mut Window, cx: &mut Context<Self>) {
        if !matches!(self.gesture, Gesture::Slider { key: k, .. } if k == key) {
            self.commit_value(key, value, false, cx);
            return;
        }
        let mut graph = self.shared.graph.borrow_mut();
        let Some(node) = graph.nodes.get_mut(key.0 as usize) else { return };
        let id = node.id.clone();
        let Some(row) = node.inputs.get_mut(key.1 as usize) else { return };
        let line = format!("value {id}.{} = {} (drag)", row.port.name, value.display(row.widget.as_ref()));
        row.value = value;
        drop(graph);
        self.log(format_args!("{line}"));
        cx.notify();
    }

    /// A slider press: remembers the row's value (the document's) and follows the pointer. The
    /// canvas takes focus, so Escape (cancel) and the editing keys reach it during the drag.
    pub(super) fn begin_slider(&mut self, key: Key, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.leave_number(window, cx);
        window.focus(&self.focus, cx);
        self.end_coalescing();
        let row = self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).map(|r| r.value.clone());
        let Some(start) = row else { return };
        self.gesture = Gesture::Slider { key, start };
        self.slide(key, at, window, cx);
    }

    /// A slider released: one `SetInput` when the value moved, none when it is back where it began.
    pub(super) fn finish_slider(&mut self, key: Key, start: Value, cx: &mut Context<Self>) {
        let row = self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).map(|r| r.value.clone());
        match row {
            Some(value) if value != start => self.commit_value(key, value, false, cx),
            _ => self.refresh(cx),
        }
    }

    /// Map a pointer x on a slider's track to its value (snapped to the step).
    pub(super) fn slide(&mut self, key: Key, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(track) = self.actions.tracks.borrow().get(&key).copied() else { return };
        let row = self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).cloned();
        let Some(row) = row else { return };
        let Some(WidgetKind::Slider { min, max, step, .. }) = row.widget else { return };
        let half = tk::size(Size::SliderHandle) * self.viewport.zoom / 2.0;
        let travel = (f32::from(track.size.width) - 2.0 * half).max(1.0);
        let v = slider_value((f32::from(at.x - track.origin.x) - half) / travel, min, max, step);
        if row.value != Value::Float(v) {
            self.set_value(key, Value::Float(v), window, cx);
        }
    }

    /// One `SetInput` for a row (a body select sets its prop instead); `coalesce`: typed, part of the current typing ([`Typing`]).
    pub(super) fn commit_value(&mut self, key: Key, value: Value, coalesce: bool, cx: &mut Context<Self>) {
        let body = self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).and_then(|r| r.body.clone());
        if let Some(ids) = body {
            let Value::Choice(i) = value else { return };
            return self.set_body(key, ids.get(i).cloned().unwrap_or_default(), cx);
        }
        let graph = self.shared.graph.borrow();
        let row = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize));
        // A select whose options are labels writes the text behind the picked label.
        let length = |v: &Value| if let Value::Text(t) = v { t.len() } else { 0 };
        let deleting = row.is_some_and(|r| length(&value) < length(&r.value));
        let kind = match (row.and_then(|r| r.picks.clone()), &value) {
            (Some(picks), Value::Choice(_)) => Some(super::model::WidgetKind::Select { options: picks }),
            _ => row.and_then(|r| r.widget.clone()),
        };
        let Some(kind) = kind else { return };
        let to = in_ref(&graph, key.0, key.1);
        let label = labels::edit(&graph, &to);
        self.log(format_args!("value {}.{} = {}", to.node, to.port, value.display(Some(&kind))));
        drop(graph);
        let doc = self.editor.doc();
        let previous = match doc.node(self.editor.scope(), &to.node).and_then(|n| n.inputs.get(&to.port)) {
            Some(Input::Const { value }) => Some(value.clone()),
            _ => None,
        };
        let json = values::to_json(&kind, &value, previous.as_ref());
        let coalesce = coalesce.then(|| {
            let (whole, now) = (self.actions.step.take(), cx.background_executor().now());
            let goes_on = |t: &Typing| t.key == key && !whole && !t.whole && t.deleting == deleting && now.duration_since(t.last) < tk::timing::TYPING_PAUSE;
            let id = match self.coalesce.filter(goes_on) {
                Some(t) => t.id,
                None => {
                    self.gesture_seq += 1;
                    self.gesture_seq
                }
            };
            self.coalesce = Some(Typing { key, id, last: now, deleting, whole });
            CoalesceKey(format!("{to}#{id}"))
        });
        let mut ops = vec![EditOp::SetInput { scope: self.editor.scope().clone(), to, value: json }];
        // Z2: a repeat-rows input keeps its files input in step; prompt <lora:…> tags add their files to the rows.
        let registry = self.engine.as_ref().map(|e| e.models());
        ops.extend(crate::models::picker::derived_ops(&self.shared.graph.borrow(), self.editor.scope(), key, &kind, &value, registry.as_deref()));
        let tx = Transaction { ops, label: Some(label), coalesce };
        self.transact(tx, cx);
    }

    /// A body select picked subgraph `id` (empty: none): one `SetNodeProps`. A Map also maps over the new
    /// body's first input unless its `over` still names inputs of that body.
    fn set_body(&mut self, key: Key, id: SharedString, cx: &mut Context<Self>) {
        let (to, label) = {
            let graph = self.shared.graph.borrow();
            let to = in_ref(&graph, key.0, key.1);
            let label = labels::edit(&graph, &to);
            (to, label)
        };
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let text = |s: &str| if s.is_empty() { serde_json::Value::Null } else { serde_json::json!(s) };
        let mut props = std::collections::BTreeMap::from([(to.port.to_string(), text(&id))]);
        let node = doc.node(&scope, &to.node);
        let spec = node.and_then(|n| self.editor.catalog().resolve(&n.ty));
        if spec.as_deref().and_then(graft_graph::flow::FlowKind::of) == Some(graft_graph::flow::FlowKind::Map) {
            let body = doc.subgraphs.get(&graft_types::SubgraphId::new(id.as_ref()));
            let takes = |p: &PortName| body.is_some_and(|b| b.inputs.iter().any(|i| &i.name == p));
            let mut over: Vec<PortName> = node.map(|n| graft_graph::flow::map_over(&n.props)).unwrap_or_default().into_iter().filter(takes).collect();
            if over.is_empty() {
                over.extend(body.and_then(|b| b.inputs.first()).map(|i| i.name.clone()));
            }
            let over: Vec<String> = over.iter().map(ToString::to_string).collect();
            props.insert("over".into(), if over.is_empty() { serde_json::Value::Null } else { serde_json::json!(over) });
        }
        self.log(format_args!("body {}.{} = {id}", to.node, to.port));
        self.transact(Transaction { ops: vec![EditOp::SetNodeProps { scope, id: to.node, props }], label: Some(label), coalesce: None }, cx);
    }

    /// Ends a typing visit: the next value change is a new history entry.
    pub(super) fn end_coalescing(&mut self) {
        self.coalesce = None;
        self.editor.end_coalescing();
    }
}
