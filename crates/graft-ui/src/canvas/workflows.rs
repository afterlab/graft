//! Workflow tabs: one open document per tab, each with its own editor (session, undo history and
//! selection), viewport, subgraph views and folds. The active workflow's state lives in the
//! canvas fields; the others are parked here and swapped in when their tab is chosen. New, Open,
//! Save and Save As, close (a workflow with unsaved changes asks for a second close), reorder and
//! next/previous.

use gpui_kit::*;
use graft_graph::{GraphDoc, Scope};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::agent::AgentMarks;
use super::controls::WidgetCache;
use super::events::CanvasEvent;
use super::runinfo::RunLog;
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::editor::{Editor, MAX_GRAPH_BYTES, read_bounded};

/// One tab, as the tab row shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowInfo {
    pub title: String,
    /// Unsaved changes (the dot).
    pub dirty: bool,
    pub active: bool,
}

/// The state of a workflow that is not the one on screen.
pub(super) struct Parked {
    editor: Editor,
    viewport: Viewport,
    views: HashMap<Scope, Viewport>,
    folds: HashSet<String>,
    /// What the engine reported for this workflow's runs, and the nodes an agent just edited.
    runs: RunLog,
    agent: AgentMarks,
}

/// The parked workflows by tab position (the active tab's slot is empty) and which tab is active.
#[derive(Default)]
pub(super) struct Workflows {
    parked: Vec<Option<Parked>>,
    active: usize,
    /// A close the user asked for on a workflow with unsaved changes; asking again closes it.
    close_armed: Option<usize>,
}

impl Workflows {
    pub(super) fn single() -> Self {
        Self { parked: vec![None], active: 0, close_armed: None }
    }
}

impl CanvasView {
    /// Plugins were installed, updated or removed: every workflow types against the engine's new
    /// registry, so nodes of a plugin installed just now draw (and validate) at once.
    pub(super) fn plugins_changed(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = &self.engine else { return };
        let catalog = Arc::new(self.editor.catalog().with_registry(engine.registry()));
        self.editor.set_catalog(catalog.clone());
        for parked in self.flows.parked.iter_mut().flatten() {
            parked.editor.set_catalog(catalog.clone());
        }
        // The issues were worked out against the old specs.
        self.issue_cache.0.0 = u64::MAX;
        self.refresh(cx);
        cx.notify();
    }

    /// A workflow's editor: its document lives in the engine's document table when an engine is
    /// attached (one engine document per tab), else in the editor.
    pub(super) fn make_editor(&self, doc: GraphDoc, path: Option<PathBuf>) -> Editor {
        let catalog = self.editor.catalog().clone();
        match &self.engine {
            Some(engine) => Editor::in_engine(engine, doc, path, catalog),
            None => {
                let mut editor = Editor::new(doc, catalog);
                if let Some(path) = path {
                    editor.mark_saved(path);
                }
                editor
            }
        }
    }

    /// The editor of the workflow with this number, on screen or parked.
    fn editor_of(&self, uid: u64) -> Option<&Editor> {
        if self.editor.uid() == uid {
            return Some(&self.editor);
        }
        self.flows.parked.iter().flatten().map(|p| &p.editor).find(|e| e.uid() == uid)
    }

    /// The document of the workflow with this number.
    pub(super) fn doc_of(&self, uid: u64) -> Option<Arc<GraphDoc>> {
        self.editor_of(uid).map(Editor::doc)
    }

    /// Every open workflow's document, the one on screen first.
    pub(super) fn open_docs(&self) -> impl Iterator<Item = Arc<GraphDoc>> + '_ {
        std::iter::once(&self.editor).chain(self.flows.parked.iter().flatten().map(|p| &p.editor)).map(Editor::doc)
    }

    /// The workflow whose engine document is `doc`.
    pub(super) fn uid_of_doc(&self, doc: &graft_core::DocId) -> Option<u64> {
        std::iter::once(&self.editor).chain(self.flows.parked.iter().flatten().map(|p| &p.editor)).find(|e| e.doc_id() == Some(doc)).map(Editor::uid)
    }

    /// The run log and agent marks of the workflow with this number.
    pub(super) fn state_of(&mut self, uid: u64) -> Option<(&mut RunLog, &mut AgentMarks)> {
        if self.editor.uid() == uid {
            return Some((&mut self.runs, &mut self.agent));
        }
        self.flows.parked.iter_mut().flatten().find(|p| p.editor.uid() == uid).map(|p| (&mut p.runs, &mut p.agent))
    }

    /// The tab position of the workflow with this number.
    pub(super) fn tab_of(&self, uid: u64) -> Option<usize> {
        (0..self.flows.parked.len()).find(|&i| if i == self.flows.active { self.editor.uid() == uid } else { self.flows.parked[i].as_ref().is_some_and(|p| p.editor.uid() == uid) })
    }

    /// A workflow's run log is gone (its tab closed): its preview images leave the GPU atlas.
    fn forget_runs(&mut self, mut log: RunLog) {
        log.release_all();
        self.parked_retired.extend(log.take_retired());
    }
}

/// A tab's title: the file name without extension, else the graph title, else "Untitled".
pub(super) fn title_of(editor: &Editor) -> String {
    if let Some(stem) = editor.path().and_then(|p| graft_types::docfile::stem(p)) {
        return stem;
    }
    let doc = editor.doc();
    if doc.meta.title.is_empty() || doc.meta.title == "Untitled" { "Untitled".to_owned() } else { doc.meta.title.clone() }
}

impl CanvasView {
    /// The open workflows, in tab order.
    pub fn workflows(&self) -> Vec<WorkflowInfo> {
        let w = &self.flows;
        (0..w.parked.len())
            .map(|i| {
                let editor = if i == w.active { Some(&self.editor) } else { w.parked[i].as_ref().map(|p| &p.editor) };
                WorkflowInfo {
                    title: editor.map(title_of).unwrap_or_default(),
                    dirty: editor.is_some_and(|e| e.is_dirty()),
                    active: i == w.active,
                }
            })
            .collect()
    }

    /// The active workflow's title (the window title).
    pub fn workflow_title(&self) -> String {
        title_of(&self.editor)
    }

    fn changed(&mut self, cx: &mut Context<Self>) {
        self.flows.close_armed = None;
        cx.emit(CanvasEvent::WorkflowsChanged);
        cx.notify();
    }

    /// Makes workflow `i` the one on screen.
    pub fn activate_workflow(&mut self, i: usize, cx: &mut Context<Self>) {
        if i == self.flows.active || i >= self.flows.parked.len() {
            return;
        }
        let Some(next) = self.flows.parked[i].take() else { return };
        self.cancel_gesture(cx);
        self.close_popups();
        let parked = Parked {
            editor: std::mem::replace(&mut self.editor, next.editor),
            viewport: std::mem::replace(&mut self.viewport, next.viewport),
            views: std::mem::replace(&mut self.views, next.views),
            folds: std::mem::replace(&mut self.folds, next.folds),
            runs: std::mem::replace(&mut self.runs, next.runs),
            agent: std::mem::replace(&mut self.agent, next.agent),
        };
        let from = self.flows.active;
        self.flows.parked[from] = Some(parked);
        self.flows.active = i;
        self.editor.activate();
        self.after_swap(cx);
        self.log(format_args!("workflow {}", title_of(&self.editor)));
    }

    /// The state that belongs to the old document is dropped; the view-model is projected again.
    fn after_swap(&mut self, cx: &mut Context<Self>) {
        self.widgets = WidgetCache::default();
        self.activity_cache = None;
        self.issue_cache.0 = (u64::MAX, Scope::Root);
        self.refresh(cx);
        self.pending_rebind = None;
        self.changed(cx);
    }

    fn close_popups(&mut self) {
        self.menu = None;
        self.palette = None;
        self.context = None;
        self.rename = None;
    }

    /// The workflow on screen and its title (the plugin install prompt asks about it).
    pub fn current_workflow(&self) -> (Arc<GraphDoc>, String) {
        (self.editor.doc(), self.workflow_title())
    }

    /// Adds a workflow after the active one and shows it. A lone untouched blank workflow is replaced.
    pub fn open_workflow(&mut self, doc: GraphDoc, path: Option<PathBuf>, cx: &mut Context<Self>) {
        if let Some(p) = &path
            && let Some(i) = self.position_of(p)
        {
            self.activate_workflow(i, cx);
            return;
        }
        if !doc.requires.plugins.is_empty() {
            let title = path.as_ref().and_then(|p| graft_types::docfile::stem(p)).unwrap_or_else(|| if doc.meta.title.is_empty() { "This workflow".into() } else { doc.meta.title.clone() });
            cx.emit(CanvasEvent::WorkflowOpened { graph: Arc::new(doc.clone()), title });
        }
        let editor = self.make_editor(doc, path);
        self.show_editor(editor, cx);
    }

    /// A document another client opened in the engine (an MCP agent's open_document) becomes a tab of its own.
    pub(super) fn adopt_document(&mut self, doc: &graft_core::DocId, cx: &mut Context<Self>) {
        if self.uid_of_doc(doc).is_some() {
            return;
        }
        let Some(engine) = self.engine.clone() else { return };
        let Some(editor) = Editor::attach(&engine, doc.clone(), self.editor.catalog().clone()) else { return };
        self.log(format_args!("document {doc:?} opened by another client: shown as a tab"));
        self.show_editor(editor, cx);
    }

    /// Shows every engine document that has no tab yet (documents opened before the window).
    pub fn adopt_open_documents(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        for doc in engine.document_ids() {
            self.adopt_document(&doc, cx);
        }
    }

    /// Adds an editor after the active one and shows it. A lone untouched blank workflow is replaced.
    fn show_editor(&mut self, editor: Editor, cx: &mut Context<Self>) {
        let blank_alone = self.flows.parked.len() == 1 && !self.editor.is_dirty() && self.editor.path().is_none() && self.shared.graph.borrow().is_empty();
        let saved = editor.doc().scope_layout(editor.scope()).and_then(|l| l.viewport);
        let fresh = Parked {
            viewport: saved.map_or_else(Viewport::default, |v| Viewport { center: point(v.center[0], v.center[1]), zoom: v.zoom.clamp(0.1, 4.0) }),
            editor,
            views: HashMap::new(),
            folds: HashSet::new(),
            runs: RunLog::default(),
            agent: AgentMarks::default(),
        };
        self.pending_fit = saved.is_none();
        if blank_alone {
            let old = std::mem::take(&mut self.runs);
            self.forget_runs(old);
            self.agent = AgentMarks::default();
            self.editor = fresh.editor;
            self.editor.activate();
            self.viewport = fresh.viewport;
            self.views.clear();
            self.folds.clear();
            self.after_swap(cx);
            return;
        }
        let at = self.flows.active + 1;
        self.flows.parked.insert(at, Some(fresh));
        if self.flows.active >= at {
            self.flows.active += 1;
        }
        self.activate_workflow(at, cx);
        self.pending_fit = saved.is_none();
    }

    fn position_of(&self, path: &Path) -> Option<usize> {
        let w = &self.flows;
        (0..w.parked.len()).find(|&i| {
            let editor = if i == w.active { Some(&self.editor) } else { w.parked[i].as_ref().map(|p| &p.editor) };
            editor.and_then(|e| e.path()).is_some_and(|p| p == path)
        })
    }

    /// A blank workflow in a new tab.
    pub fn new_workflow(&mut self, cx: &mut Context<Self>) {
        self.open_workflow(GraphDoc::new("Untitled"), None, cx);
    }

    /// Closes workflow `i`; with unsaved changes the first request only warns. The last workflow
    /// closed leaves a blank one.
    pub fn close_workflow(&mut self, i: usize, cx: &mut Context<Self>) {
        let infos = self.workflows();
        let Some(info) = infos.get(i) else { return };
        if info.dirty && self.flows.close_armed != Some(i) {
            self.flows.close_armed = Some(i);
            self.notice(format!("{} has unsaved changes. Close it again to discard them, or save with Ctrl+S.", info.title));
            cx.notify();
            return;
        }
        if infos.len() == 1 {
            let old = std::mem::take(&mut self.runs);
            self.forget_runs(old);
            self.agent = AgentMarks::default();
            self.editor = self.make_editor(GraphDoc::new("Untitled"), None);
            self.editor.activate();
            self.viewport = Viewport::default();
            self.views.clear();
            self.folds.clear();
            self.pending_fit = false;
            self.after_swap(cx);
            return;
        }
        if i == self.flows.active {
            let to = if i + 1 < infos.len() { i + 1 } else { i - 1 };
            self.activate_workflow(to, cx);
        }
        if let Some(gone) = self.flows.parked.remove(i) {
            self.forget_runs(gone.runs);
        }
        if self.flows.active > i {
            self.flows.active -= 1;
        }
        self.changed(cx);
    }

    /// Closes workflow `i` whatever its unsaved state (another client closed its document).
    pub(super) fn close_workflow_forced(&mut self, i: usize, cx: &mut Context<Self>) {
        self.flows.close_armed = Some(i);
        self.close_workflow(i, cx);
    }

    /// Preview images held by the workflows that are not on screen.
    pub(super) fn flows_previews(&self) -> usize {
        self.flows.parked.iter().flatten().map(|p| p.runs.previews_alive()).sum()
    }

    /// Drags tab `from` to position `to`.
    pub fn move_workflow(&mut self, from: usize, to: usize, cx: &mut Context<Self>) {
        let n = self.flows.parked.len();
        if from >= n || to >= n || from == to {
            return;
        }
        let slot = self.flows.parked.remove(from);
        self.flows.parked.insert(to, slot);
        let a = self.flows.active;
        self.flows.active = if a == from {
            to
        } else if from < a && to >= a {
            a - 1
        } else if from > a && to <= a {
            a + 1
        } else {
            a
        };
        self.changed(cx);
    }

    /// Ctrl+Tab and Ctrl+Shift+Tab.
    pub fn step_workflow(&mut self, forward: bool, cx: &mut Context<Self>) {
        let n = self.flows.parked.len();
        if n > 1 {
            let i = if forward { (self.flows.active + 1) % n } else { (self.flows.active + n - 1) % n };
            self.activate_workflow(i, cx);
        }
    }

    pub fn close_active_workflow(&mut self, cx: &mut Context<Self>) {
        self.close_workflow(self.flows.active, cx);
    }

    /// Reads a graph file into a new tab; says why when it cannot.
    pub fn open_workflow_path(&mut self, path: PathBuf, cx: &mut Context<Self>) -> bool {
        let loaded = read_bounded(&path, MAX_GRAPH_BYTES, "a graph").and_then(|t| GraphDoc::load(&t).map_err(|e| format!("{}: {e}", path.display())));
        match loaded {
            Ok(doc) => {
                cx.emit(CanvasEvent::PathUsed { path: path.clone(), title: doc.meta.title.clone() });
                self.open_workflow(doc, Some(path), cx);
                true
            }
            Err(e) => {
                self.notice(format!("Could not open the graph: {e}"));
                cx.notify();
                false
            }
        }
    }

    /// File > Open: pick a graph file (or several).
    pub fn open_dialog(&mut self, cx: &mut Context<Self>) {
        let chosen = crate::file_dialog::open_files(crate::file_dialog::Purpose::OpenGraph, true, &self.workflow_dir(), cx);
        cx.spawn(async move |this, cx| {
            if let Some(paths) = chosen.await {
                this.update(cx, |view, cx| {
                    for path in paths {
                        view.open_workflow_path(path, cx);
                    }
                })
                .ok();
            }
        })
        .detach();
    }

    /// File > Save: write to the document's file, or ask for one.
    pub fn save_workflow(&mut self, cx: &mut Context<Self>) {
        match self.editor.path() {
            Some(path) => self.write_to(path, cx),
            None => self.save_workflow_as(cx),
        }
    }

    /// The folder file dialogs start in: the active workflow's, or the working directory when it has no file.
    pub fn workflow_dir(&self) -> PathBuf {
        self.editor.path().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
    }

    pub fn save_workflow_as(&mut self, cx: &mut Context<Self>) {
        let dir = self.workflow_dir();
        let name = format!("{}{}", title_of(&self.editor), graft_types::docfile::SUFFIX);
        let chosen = crate::file_dialog::save_file(crate::file_dialog::Purpose::SaveWorkflow, &dir, &name, cx);
        cx.spawn(async move |this, cx| {
            if let Some(path) = chosen.await {
                this.update(cx, |view, cx| view.write_to(path, cx)).ok();
            }
        })
        .detach();
    }

    fn write_to(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        // A file named `.graft.json` (or `.leaxer.json`) is saved as `.graft`; the old file stays.
        let path = graft_types::docfile::save_path(&path);
        // The plugins it uses are recorded as installed now (source, version, commit).
        let text = match &self.engine {
            Some(engine) => {
                let mut doc = (*self.editor.doc()).clone();
                engine.stamp_requires(&mut doc);
                doc.to_json_pretty()
            }
            None => self.editor.doc().to_json_pretty(),
        };
        let tmp = path.with_extension("graft.tmp");
        match std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, &path)) {
            Ok(()) => {
                self.log(format_args!("saved {}", path.display()));
                cx.emit(CanvasEvent::PathUsed { path: path.clone(), title: self.editor.doc().meta.title.clone() });
                self.editor.mark_saved(path);
                self.changed(cx);
            }
            Err(e) => {
                self.notice(format!("Could not save {}: {e}", path.display()));
                cx.notify();
            }
        }
    }

    /// A message at the bottom of the canvas (the shell reports file problems here).
    pub fn tell(&mut self, msg: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.notice(msg);
        cx.notify();
    }

    /// The active document, for export and the engine.
    pub fn active_graph(&self) -> Arc<GraphDoc> {
        self.editor.doc()
    }
}
