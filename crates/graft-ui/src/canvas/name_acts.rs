//! The names of assets in the texts on screen: the engine is asked what a run would send of them, a moment after the last
//! edit and never while a key is pressed, and what a chip's buttons do. Every change of the workflow is one undo step.

use gpui_kit::*;
use graft_core::{AssetsExt as _, CacheMode, EngineApi as _, RunRequest, RunTargets};
use graft_graph::assets::AssetTable;
use graft_graph::{AssetReport, EditOp, Origin, Transaction};
use graft_types::asset_names::{free_name, name_key, unknown_names};
use graft_types::{AssetBinding, AssetId, FileInput, FileSource, InPortRef, NewAsset, NodeId, PortName};
use std::collections::HashMap;
use std::rc::Rc;

use super::asset_node;
use super::assets::{bind, name_in};
use super::controls::number::Spot;
use super::controls::{Key, NameAct, chips, rich};
use super::events::InputTarget;
use super::model::{CanvasGraph, Value, WidgetKind};
use super::names::{self, Names, Source, Way};
use super::project::is_fixed;
use super::rows;
use super::view::CanvasView;
use crate::assets_tab::{after, at_list, dialog, import, open_page, picker};

/// What a workflow looked like when it was asked about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    revision: u64,
    library: u64,
}

struct Known {
    of: Stamp,
    /// None: the workflow names nothing, or the engine could not say.
    report: Option<Rc<AssetReport>>,
}

/// What the engine said of the open workflows.
#[derive(Default)]
pub(super) struct Reports {
    known: HashMap<u64, Known>,
    /// The next question, or the one on its way: a new edit starts over.
    asking: Option<Task<()>>,
}

/// The text of a row that may name assets.
fn text_of(row: &super::model::InputRow) -> Option<&str> {
    match &row.value {
        Value::Text(t) if row.names && t.contains('@') && rows::captioned(row) => Some(t),
        _ => None,
    }
}

impl CanvasView {
    /// The chips are right again after each change of the library.
    pub(super) fn follow_names(&mut self, cx: &mut Context<Self>) {
        at_list::on_change(cx, |this, cx| this.ask_names(cx));
        self.ask_names(cx);
    }

    /// Where the workflow on screen is, once it has a file.
    pub(crate) fn workflow_folder(&self) -> Option<std::path::PathBuf> {
        Some(self.editor.path()?.parent()?.to_owned())
    }

    fn name_stamp(&self, cx: &App) -> Stamp {
        Stamp { revision: self.editor.revision(), library: at_list::serial(cx) }
    }

    /// Gives every text of `graph` its chips; true when one changed. What a chip said before stays until more is known.
    pub(super) fn name_rows(&self, graph: &mut CanvasGraph, cx: &App) -> bool {
        let folder = self.workflow_folder();
        let known = self.named.known.get(&self.editor.uid());
        let settled = known.is_some_and(|k| k.of == self.name_stamp(cx));
        let library = at_list::all_names(cx);
        let table = self.actions.prompt.names();
        let doc = self.editor.with(|s| s.to_show());
        let from = Source {
            table: &doc.assets,
            known: &table,
            report: known.and_then(|k| k.report.as_deref()),
            settled,
            folder: folder.as_deref(),
            library: Some(&*library).filter(|_| settled && !rich::completing(cx)),
        };
        let shown = self.shared.graph.try_borrow().ok();
        let mut changed = false;
        for node in graph.nodes.iter_mut().filter(|n| !is_fixed(&n.id)) {
            let mut new = false;
            for i in 0..node.inputs.len() {
                if let Some(WidgetKind::Asset { view: Some(view) }) = &node.inputs[i].widget {
                    let here = |n: &&graft_graph::NodeAsset| n.scope == *self.editor.scope() && n.node.as_str() == node.id.as_ref() && n.asset.name == view.name.as_ref() && n.asset.version == view.version;
                    let library = self.engine.as_ref().map(|e| e.asset_library().get(&view.id));
                    let own_files = doc.assets.get(view.name.as_ref()).is_some_and(|b| !b.files.is_empty() && b.files.iter().all(|f| f.path.is_some()));
                    let known = library.map(|asset| view.looked_up(asset.as_ref(), own_files));
                    let said = from.report.and_then(|r| r.nodes.iter().find(here));
                    let told = said.map(|said| view.told(said)).or(known);
                    if let Some(told) = told.filter(|t| *t != **view) {
                        node.inputs[i].widget = Some(WidgetKind::Asset { view: Some(Rc::new(told)) });
                        new = true;
                    }
                    continue;
                }
                let row = &node.inputs[i];
                let named = text_of(row).and_then(|text| {
                    let at = InPortRef { node: NodeId::new(node.id.as_ref()), port: PortName::new(row.port.name.as_ref()) };
                    let old = shown.as_ref().and_then(|g| {
                        let old = &g.nodes[g.find(&node.id)? as usize];
                        old.inputs.iter().find(|r| r.port.name == row.port.name)?.named.clone()
                    });
                    names::names_of(text, self.editor.scope(), &at, &from, old.or_else(|| row.named.clone()).as_deref())
                });
                if named != row.named {
                    node.inputs[i].named = named;
                    new = true;
                }
            }
            if new {
                rows::relayout(node);
                changed = true;
            }
        }
        changed
    }

    /// Asks the engine what a run would send, a moment after the last edit.
    pub(super) fn ask_names(&mut self, cx: &mut Context<Self>) {
        let (uid, now) = (self.editor.uid(), self.name_stamp(cx));
        if self.named.known.get(&uid).is_some_and(|k| k.of == now) {
            return;
        }
        let open: Vec<u64> = self.open_uids().collect();
        self.named.known.retain(|uid, _| open.contains(uid));
        self.named.asking = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(graft_tokens::timing::NAMES_SETTLE).await;
            // A name that is still being written is no typing mistake yet.
            while cx.update(|cx| rich::completing(cx)) {
                cx.background_executor().timer(graft_tokens::timing::NAMES_SETTLE).await;
            }
            let Ok(asked) = this.update(cx, |v, cx| {
                let source = (v.editor.uid() == uid && !v.editor.doc().assets.is_empty()).then(|| v.validate_source());
                (v.name_stamp(cx), v.engine.clone().zip(source))
            }) else {
                return;
            };
            let (of, question) = asked;
            let mut report = None;
            if let Some((engine, source)) = question {
                let request = RunRequest {
                    source,
                    inputs: Default::default(),
                    set: Vec::new(),
                    targets: RunTargets::default(),
                    count: 1,
                    priority: 0,
                    approvals: Vec::new(),
                    cache: CacheMode::default(),
                    hold: Default::default(),
                    values: Default::default(),
                    origin: Origin::Ui,
                };
                let answer = crate::rt::spawn(async move { engine.asset_report(request).await });
                report = answer.recv().await.ok().and_then(Result::ok).map(Rc::new);
            }
            this.update(cx, |v, cx| {
                v.named.known.insert(uid, Known { of, report });
                v.show_names(cx);
            })
            .ok();
        }));
    }

    /// Shows what is known now, without projecting the workflow again.
    fn show_names(&mut self, cx: &mut Context<Self>) {
        let shared = self.shared.graph.clone();
        // The rows keep what they said before: it is in them.
        let mut graph = std::mem::take(&mut *shared.borrow_mut());
        let changed = self.name_rows(&mut graph, cx);
        if changed && !matches!(self.gesture, super::gesture::Gesture::Move(_) | super::gesture::Gesture::Resize(_)) {
            super::clearance::keep_clear(&mut graph);
        }
        *shared.borrow_mut() = graph;
        if changed {
            self.reindex();
            cx.notify();
        }
    }

    // ----- the keyboard -----

    /// Where Tab stops under the text `key`.
    pub(super) fn name_stops(&self, key: Key) -> Vec<Spot> {
        let acts = self.name_presses(key).into_iter().enumerate();
        acts.filter(|(_, act)| act.is_some()).map(|(n, _)| chips::stop(key, n)).collect()
    }

    /// What each part under the text `key`, or of an Asset node, does.
    fn name_presses(&self, key: Key) -> Vec<Option<NameAct>> {
        let graph = self.shared.graph.borrow();
        let node = &graph.nodes[key.0 as usize];
        let width = node.width - 2.0 * graft_tokens::space(graft_tokens::Space::M);
        let row = &node.inputs[key.1 as usize];
        match (&row.widget, &row.named) {
            (Some(WidgetKind::Asset { view }), _) => asset_node::layout(view.as_deref(), width).0.iter().map(|(part, _)| part.act()).collect(),
            (_, Some(named)) => names::layout(named, width).0.iter().map(|(part, _)| part.act(named)).collect(),
            _ => Vec::new(),
        }
    }

    /// Enter or Space on a part under a text; false for a stop that is none.
    pub(super) fn press_name(&mut self, spot: Spot, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some((chips::STOPS, n)) = spot.cell else { return false };
        if let Some(act) = self.name_presses(spot.key).into_iter().nth(n as usize).flatten() {
            self.name_act(spot.key, act, window, cx);
        }
        true
    }

    // ----- what the buttons do -----

    pub(super) fn name_act(&mut self, key: Key, act: NameAct, window: &mut Window, cx: &mut Context<Self>) {
        let (Some(target), Some(row)) = (self.target_of(key), self.input_row(key)) else { return };
        if let NameAct::Own(way) = &act {
            return self.own_way(target, &row, way, window, cx);
        }
        let Some(named) = row.named else { return };
        match act {
            NameAct::Own(_) => {}
            NameAct::Details(i) => {
                let Some(chip) = named.chips.get(i).cloned() else { return };
                super::name_dialogs::details(&cx.entity(), target, chip, named.gets.clone(), window, cx);
            }
            NameAct::Gets => {
                if let Some(gets) = &named.gets {
                    super::name_dialogs::gets(gets.clone(), window, cx);
                }
            }
            NameAct::Meant => self.write_meant(key, &named, cx),
            NameAct::Way(i, way) => {
                if let Some(chip) = named.chips.get(i) {
                    self.name_way(&target, &chip.name.clone(), &way, window, cx);
                }
            }
        }
    }

    /// A button of an Asset node, or of a socket that takes a whole asset.
    fn own_way(&mut self, target: InputTarget, row: &super::model::InputRow, way: &Way, window: &mut Window, cx: &mut Context<Self>) {
        let view = match &row.widget {
            Some(WidgetKind::Asset { view }) => view.clone(),
            _ => return,
        };
        match (way, &view) {
            // One that is gone is replaced wherever the workflow names it; else only this node changes.
            (Way::Choose, Some(view)) if view.missing => self.name_way(&target, &view.name.clone(), way, window, cx),
            (Way::Choose, _) => {
                let me = cx.entity().downgrade();
                picker::choose("Choose an asset", None, window, cx, move |id, _, cx| {
                    me.update(cx, |v, cx| v.give_asset(&target, &id, cx)).ok();
                });
            }
            (_, Some(view)) => self.name_way(&target, &view.name.clone(), way, window, cx),
            _ => {}
        }
    }

    /// The asset `id` for the input at `target`: the Asset node takes it, a socket gets an Asset node for it.
    pub(super) fn give_asset(&mut self, target: &InputTarget, id: &AssetId, cx: &mut Context<Self>) {
        let Some(asset) = self.engine.as_ref().and_then(|e| e.asset_library().get(id)) else {
            return after::failed("It is not in the library any more", cx);
        };
        let Some(key) = self.key_of(target) else { return };
        let row = self.input_row(key);
        if !row.is_some_and(|r| r.bare) {
            return self.wire_asset(target, &asset, "asset", None, cx);
        }
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let node = NodeId::new(target.node.as_ref());
        let name = name_in(&doc, &asset);
        let mut ops = Vec::new();
        if !doc.assets.contains_key(&name) {
            ops.push(bind(&name, &asset, asset.current));
        }
        let mut set = |port: &str, value: &str| {
            let to = InPortRef { node: node.clone(), port: PortName::new(port) };
            ops.push(EditOp::SetInput { scope: scope.clone(), to, value: value.into() });
        };
        set("asset", &name);
        // The files of another asset have other names.
        let chosen = doc.node(&scope, &node).map(|n| n.inputs.clone()).unwrap_or_default();
        for port in ["picture", "video", "sound", "text", "file"] {
            if matches!(chosen.get(&PortName::new(port)), Some(graft_graph::Input::Const { value }) if value.as_str().is_some_and(|v| !v.is_empty())) {
                set(port, "");
            }
        }
        self.name_step(format!("Choose @{name}"), ops, cx);
    }

    /// "Did you mean @mira?": yes.
    fn write_meant(&mut self, key: Key, named: &Names, cx: &mut Context<Self>) {
        let (Some(meant), Some(Value::Text(text))) = (&named.meant, self.input_row(key).map(|r| r.value)) else { return };
        let library = at_list::all_names(cx);
        let mut out = text.to_string();
        let words = unknown_names(&text, &library).into_iter().filter(|(_, w)| *w == meant.word.as_ref());
        for (range, _) in words.collect::<Vec<_>>().into_iter().rev() {
            out.replace_range(range, &format!("@{}", meant.name));
        }
        self.end_coalescing();
        self.commit_value(key, Value::Text(out.into()), false, cx);
    }

    /// What helps with the name `name` in the text at `target`.
    pub(super) fn name_way(&mut self, target: &InputTarget, name: &str, way: &Way, window: &mut Window, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let Some(binding) = doc.assets.get(name).cloned() else { return };
        let me = cx.entity().downgrade();
        let name = name.to_owned();
        match way {
            Way::Import => import::choose(window, cx),
            Way::Open => open_page(binding.id, window, cx),
            Way::Choose => picker::choose(format!("Instead of @{name}"), None, window, cx, move |id, _, cx| {
                me.update(cx, |v, cx| v.swap_name(&name, &id, cx)).ok();
            }),
            Way::Describe => dialog::edit(binding.id.clone(), window, cx, move |_, _, cx| {
                // The text wants the words that were just written.
                me.update(cx, |v, cx| v.newest_version(&name, cx)).ok();
            }),
            Way::Version(_) => self.newest_version(&name, cx),
            Way::NewName(new) => self.call_it(&name, new, &binding, cx),
            Way::Keep => self.keep_asset(name, binding, cx),
            Way::Plain => {
                let at = InPortRef { node: NodeId::new(target.node.as_ref()), port: PortName::new(target.port.as_ref()) };
                let ops = doc.asset_as_words(self.editor.scope(), &at, &name);
                self.name_step(format!("Write @{name} as plain words"), ops, cx);
            }
        }
    }

    pub(super) fn name_step(&mut self, label: String, ops: Vec<EditOp>, cx: &mut Context<Self>) {
        if ops.is_empty() {
            return;
        }
        self.end_coalescing();
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    /// The workflow takes the current version of what it calls `name`.
    pub(super) fn newest_version(&mut self, name: &str, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let asset = doc.assets.get(name).zip(self.engine.as_ref()).and_then(|(b, e)| e.asset_library().get(&b.id));
        let Some(asset) = asset else {
            return after::failed("It is not in the library any more", cx);
        };
        self.name_step(format!("Use version {} of @{name}", asset.current), vec![bind(name, &asset, asset.current)], cx);
    }

    /// Everything that is called `name` here is the asset `id` from now on.
    pub(super) fn swap_name(&mut self, name: &str, id: &AssetId, cx: &mut Context<Self>) {
        let Some(asset) = self.engine.as_ref().and_then(|e| e.asset_library().get(id)) else {
            return after::failed("It is not in the library any more", cx);
        };
        let there = self.editor.doc().assets.iter().find(|(_, b)| b.id == *id).map(|(n, b)| (n.clone(), b.clone()));
        let (to, binding) = match there {
            Some(there) => there,
            None => {
                let Some(binding) = asset.binding(asset.current) else { return };
                (asset.name.clone(), binding)
            }
        };
        self.call_it(name, &to, &binding, cx);
    }

    /// `name` becomes `to`, or the next free name when the workflow means another asset by that.
    fn call_it(&mut self, name: &str, to: &str, binding: &AssetBinding, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let to = free_for(&doc.assets, name, to, &binding.id);
        self.name_step(format!("Use @{to} for @{name}"), doc.swap_asset(name, &to, binding), cx);
    }

    /// "Add to Assets": the files the workflow brought along become an asset of the library, and the name means that one.
    fn keep_asset(&mut self, name: String, binding: AssetBinding, cx: &mut Context<Self>) {
        let (Some(engine), Some(folder)) = (self.engine.clone(), self.workflow_folder()) else { return };
        let file = |f: &graft_types::BoundFile| {
            let path = self.editor.readable(folder.join(f.path.as_ref()?))?;
            let mut input = FileInput::of(FileSource::Path { path, link: false });
            input.label = Some(f.label.clone());
            input.said = f.extra.get("said").and_then(|s| s.as_str()).map(str::to_owned);
            Some(input)
        };
        let files: Option<Vec<FileInput>> = binding.files.iter().map(file).collect();
        let Some(files) = files else {
            return after::failed(format!("Not every file of @{name} came with the workflow"), cx);
        };
        let uid = self.editor.uid();
        crate::rt::call(
            cx,
            async move {
                let new = NewAsset {
                    name: engine.assets().free_name(&name).await?,
                    kind: Some(binding.kind),
                    files,
                    called: binding.called.unwrap_or_default(),
                    description: binding.description.unwrap_or_default(),
                    loras: binding.loras,
                    ..NewAsset::default()
                };
                Ok::<_, graft_core::CoreError>((name, engine.assets().add(new).await?))
            },
            move |v, added, cx| match added {
                Ok((name, change)) => {
                    if v.editor.uid() == uid {
                        let asset = &change.asset;
                        v.name_step(format!("Add @{name} to Assets"), vec![bind(&name, asset, asset.current)], cx);
                    }
                    after::added(&[change], cx);
                }
                Err(e) => after::failed(format!("Not added: {}", crate::assets_tab::words::failure(&e)), cx),
            },
        );
    }
}

/// `to`, or the next free name when `table` means another asset by it. The name it replaces is free.
fn free_for(table: &AssetTable, from: &str, to: &str, id: &AssetId) -> String {
    let taken = |key: &str| table.iter().any(|(n, b)| name_key(n) == key && n != from && b.id != *id);
    if taken(&name_key(to)) { free_name(to, taken) } else { to.to_owned() }
}
