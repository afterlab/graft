//! Workflow tabs: one open document per tab, each with its own editor (session, undo history and
//! selection), viewport, subgraph views and folds. The active workflow's state lives in the
//! canvas fields; the others are parked here and swapped in when their tab is chosen. New, Open,
//! Save and Save As (the file is written off the UI thread). What a tab can do beside that (preview,
//! pin, close several, reopen, back and forward, rename, duplicate) is in `tab_commands`.

use gpui_kit::*;
use graft_graph::{GraphDoc, Scope};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::agent::AgentMarks;
use super::controls::WidgetCache;
use super::events::CanvasEvent;
use super::runinfo::RunLog;
use super::tab_book::{TabBook, tell_apart};
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::editor::{Editor, MAX_GRAPH_BYTES, read_bounded};

/// One tab, as the tab row shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowInfo {
    /// The workflow's number while it is open.
    pub uid: u64,
    pub title: String,
    /// The folder that tells it from an open workflow of the same name.
    pub folder: Option<String>,
    pub path: Option<PathBuf>,
    /// Unsaved changes (the dot).
    pub dirty: bool,
    pub active: bool,
    pub pinned: bool,
    /// The next single click in the Workflows panel takes its place.
    pub preview: bool,
    pub activity: TabActivity,
    /// It is the file of a template of the user's own, opened to change the template.
    pub template: bool,
    /// The document in the engine, for the chat that works on it.
    pub doc: Option<graft_core::DocId>,
}

impl WorkflowInfo {
    /// The title where nothing else tells two of one name apart: "Poster (client a)".
    pub fn full_name(&self) -> String {
        match &self.folder {
            Some(folder) => format!("{} ({folder})", self.title),
            None => self.title.clone(),
        }
    }
}

/// What a workflow's runs do, as its tab shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TabActivity {
    Idle,
    /// A run waits in the queue.
    Queued,
    /// It waits because the queue is paused: by somebody, or while the disk is short of room.
    Paused,
    Running,
    /// A run failed and the workflow was not looked at since.
    Failed,
}

/// The state of a workflow that is not the one on screen.
pub(super) struct Parked {
    pub(super) editor: Editor,
    viewport: Viewport,
    views: HashMap<Scope, Viewport>,
    folds: HashSet<String>,
    /// What the engine reported for this workflow's runs, and the nodes an agent just edited.
    pub(super) runs: RunLog,
    agent: AgentMarks,
    /// Not fitted yet: it was parked before its first frame (tabs opened together), so it fits when shown.
    fit_pending: bool,
}

/// The parked workflows by tab position (the active tab's slot is empty) and which tab is active.
#[derive(Default)]
pub(super) struct Workflows {
    pub(super) parked: Vec<Option<Parked>>,
    pub(super) active: usize,
    /// The folder a workflow was last opened from or saved to (file dialogs start there).
    pub(super) last_dir: Option<PathBuf>,
    /// The copy Duplicate made last and the folder of its original, where its Save dialog starts.
    pub(super) beside: Option<(u64, PathBuf)>,
    /// The order of use, the visits, the pins, the preview and the closed tabs.
    pub(super) book: TabBook,
    /// The newest picture each made since Graft was started.
    pub(super) made: HashMap<u64, PathBuf>,
    /// Workflows whose file is being written now.
    pub(super) writing: HashSet<u64>,
}

impl Workflows {
    pub(super) fn single() -> Self {
        Self { parked: vec![None], ..Self::default() }
    }
}

/// A title nobody chose: empty, "Untitled" or "Untitled 2", "Untitled 3"...
fn is_untitled(title: &str) -> bool {
    title.is_empty() || title == "Untitled" || title.strip_prefix("Untitled ").is_some_and(|n| n.parse::<u32>().is_ok())
}

impl CanvasView {
    /// Plugins were installed, updated or removed: every workflow types against the engine's new
    /// registry, so nodes of a plugin installed just now draw (and validate) at once.
    pub(super) fn plugins_changed(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = &self.engine else { return };
        let catalog = Arc::new(self.editor.catalog().with_registry(engine.registry()));
        self.take_catalog(catalog, cx);
    }

    /// The node types are others now.
    pub(super) fn take_catalog(&mut self, catalog: Arc<crate::editor::Catalog>, cx: &mut Context<Self>) {
        self.editor.set_catalog(catalog.clone());
        for parked in self.flows.parked.iter_mut().flatten() {
            parked.editor.set_catalog(catalog.clone());
        }
        // Add Node lists the node types by their place in the catalog.
        self.drop_context();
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
    pub(super) fn editor_of(&self, uid: u64) -> Option<&Editor> {
        if self.editor.uid() == uid {
            return Some(&self.editor);
        }
        self.flows.parked.iter().flatten().map(|p| &p.editor).find(|e| e.uid() == uid)
    }

    /// The document of the workflow with this number.
    pub(crate) fn doc_of(&self, uid: u64) -> Option<Arc<GraphDoc>> {
        self.editor_of(uid).map(Editor::doc)
    }

    /// Every open workflow's document, the one on screen first.
    pub(super) fn open_docs(&self) -> impl Iterator<Item = Arc<GraphDoc>> + '_ {
        std::iter::once(&self.editor).chain(self.flows.parked.iter().flatten().map(|p| &p.editor)).map(Editor::doc)
    }

    /// The number of every open workflow, the one on screen first.
    pub(super) fn open_uids(&self) -> impl Iterator<Item = u64> + '_ {
        std::iter::once(self.editor.uid()).chain(self.flows.parked.iter().flatten().map(|p| p.editor.uid()))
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
    pub(crate) fn tab_of(&self, uid: u64) -> Option<usize> {
        (0..self.flows.parked.len()).find(|&i| if i == self.flows.active { self.editor.uid() == uid } else { self.flows.parked[i].as_ref().is_some_and(|p| p.editor.uid() == uid) })
    }

    /// The editor of a workflow that is not on screen.
    pub(super) fn parked_editor(&mut self, uid: u64) -> Option<&mut Editor> {
        self.flows.parked.iter_mut().flatten().map(|p| &mut p.editor).find(|e| e.uid() == uid)
    }

    /// A workflow's run log is gone (its tab closed): its preview images leave the GPU atlas.
    pub(super) fn forget_runs(&mut self, mut log: RunLog) {
        log.release_all();
        self.parked_retired.extend(log.take_retired());
        self.hold_shown();
    }

    /// The previews the open workflows show stay on the disk.
    pub(super) fn hold_shown(&self) {
        let Some(engine) = &self.engine else { return };
        let logs = self.flows.parked.iter().flatten().map(|p| &p.runs).chain([&self.runs]);
        let files: Vec<PathBuf> = logs.flat_map(RunLog::shown_files).cloned().collect();
        engine.hold_files("canvas", &files);
    }
}

/// A tab's title: the title of a shipped example, else the file name without extension, else the graph title,
/// else "Untitled" (see `display_name`).
pub(super) fn title_of(editor: &Editor) -> String {
    let path = editor.path();
    let shipped = path.as_deref().is_some_and(crate::start::templates::is_shipped);
    crate::start::templates::display_name(path.as_deref(), &editor.doc().meta.title, shipped)
}

impl CanvasView {
    /// The open workflows, in tab order.
    pub fn workflows(&self) -> Vec<WorkflowInfo> {
        let w = &self.flows;
        let editors: Vec<&Editor> = (0..w.parked.len()).filter_map(|i| self.editor_at(i)).collect();
        let names: Vec<(String, Option<PathBuf>)> = editors.iter().map(|e| (title_of(e), e.path())).collect();
        let folders = tell_apart(&names);
        let templates = self.templates_folder();
        let is_template = |path: &PathBuf| templates.as_deref().is_some_and(|dir| graft_core::templates::own::is_in(dir, path));
        (editors.into_iter().zip(names).zip(folders))
            .map(|((editor, (title, path)), folder)| {
                let uid = editor.uid();
                let template = path.as_ref().is_some_and(is_template);
                WorkflowInfo {
                    uid,
                    title,
                    folder: if template { Some("template".into()) } else { folder },
                    path,
                    template,
                    dirty: editor.is_dirty(),
                    active: uid == self.editor.uid(),
                    pinned: w.book.is_pinned(uid),
                    preview: w.book.is_preview(uid) && !editor.is_dirty(),
                    doc: editor.doc_id().cloned(),
                    activity: match self.owners.live(uid) {
                        Some(activity) => activity,
                        None if w.book.has_failed(uid) => TabActivity::Failed,
                        None => TabActivity::Idle,
                    },
                }
            })
            .collect()
    }

    /// The editor of tab `i`.
    pub(super) fn editor_at(&self, i: usize) -> Option<&Editor> {
        if i == self.flows.active { Some(&self.editor) } else { self.flows.parked.get(i)?.as_ref().map(|p| &p.editor) }
    }

    /// The active workflow's title (the window title).
    pub fn workflow_title(&self) -> String {
        title_of(&self.editor)
    }

    /// The file of the workflow on screen (none: never saved) and its title.
    pub fn current_file(&self) -> (Option<PathBuf>, String) {
        (self.editor.path(), self.workflow_title())
    }

    pub(super) fn changed(&mut self, cx: &mut Context<Self>) {
        cx.emit(CanvasEvent::WorkflowsChanged);
        cx.notify();
    }

    /// Makes workflow `i` the one on screen: a visit, which Back returns from.
    pub fn activate_workflow(&mut self, i: usize, cx: &mut Context<Self>) {
        if let Some(uid) = self.show_workflow(i, cx) {
            self.flows.book.visit(uid);
        }
    }

    /// Puts workflow `i` on screen and gives its number; the caller notes how it got there (a visit, a step back).
    pub(super) fn show_workflow(&mut self, i: usize, cx: &mut Context<Self>) -> Option<u64> {
        if i == self.flows.active || i >= self.flows.parked.len() {
            return None;
        }
        self.cancel_gesture(cx);
        // What was typed and not read yet belongs to the workflow that leaves the screen.
        self.keep_typed(cx);
        let next = self.flows.parked[i].take()?;
        self.close_popups();
        let parked = Parked {
            editor: std::mem::replace(&mut self.editor, next.editor),
            viewport: std::mem::replace(&mut self.viewport, next.viewport),
            views: std::mem::replace(&mut self.views, next.views),
            folds: std::mem::replace(&mut self.folds, next.folds),
            runs: std::mem::replace(&mut self.runs, next.runs),
            agent: std::mem::replace(&mut self.agent, next.agent),
            fit_pending: std::mem::replace(&mut self.pending_fit, next.fit_pending),
        };
        let from = self.flows.active;
        self.flows.parked[from] = Some(parked);
        self.flows.active = i;
        self.editor.activate();
        self.after_swap(cx);
        self.log(format_args!("workflow {}", title_of(&self.editor)));
        let uid = self.editor.uid();
        if self.flows.book.take_unchecked(uid) && !self.flows.book.is_preview(uid) {
            Self::check_plugins(&self.editor.doc(), self.editor.path().as_deref(), cx);
        }
        Some(uid)
    }

    /// The state that belongs to the old document is dropped; the view-model is projected again.
    pub(super) fn after_swap(&mut self, cx: &mut Context<Self>) {
        self.widgets = WidgetCache::default();
        self.activity_cache = None;
        // A copy has the same ids: nothing on screen goes along to it.
        *self.shared.graph.borrow_mut() = Default::default();
        self.hover = Default::default();
        self.living = Default::default();
        self.issue_cache.0 = (u64::MAX, Scope::Root);
        self.refresh(cx);
        self.pending_rebind = None;
        self.changed(cx);
    }

    fn close_popups(&mut self) {
        self.menu = None;
        self.actions.menu_open.set(None);
        self.palette = None;
        self.context = None;
        self.rename = None;
    }

    /// The workflow on screen and its title (the plugin install prompt asks about it).
    pub fn current_workflow(&self) -> (Arc<GraphDoc>, String) {
        (self.editor.doc(), self.workflow_title())
    }

    /// Adds a workflow at the end of the tab row and shows it. A lone untouched blank workflow is replaced.
    pub fn open_workflow(&mut self, doc: GraphDoc, path: Option<PathBuf>, cx: &mut Context<Self>) {
        let path = path.map(graft_types::docfile::canonical);
        if let Some(p) = &path
            && let Some(i) = self.position_of(p)
        {
            self.activate_workflow(i, cx);
            self.keep_preview(self.editor.uid(), cx);
            return;
        }
        Self::check_plugins(&doc, path.as_deref(), cx);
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
        Self::check_plugins(&editor.doc(), editor.path().as_deref(), cx);
        // A copy stands beside what it was made of and is saved beside it, as the tab's Duplicate does.
        let from = engine.copied_from(doc).and_then(|d| self.uid_of_doc(&d));
        match from {
            None => self.show_editor(editor, cx),
            Some(from) => {
                let path = self.editor_of(from).and_then(Editor::path);
                self.flows.beside = path.as_deref().and_then(Path::parent).map(|dir| (editor.uid(), dir.to_path_buf()));
                self.add_editor(editor, cx);
                if let Some(at) = self.tab_of(from) {
                    self.move_workflow(self.flows.active, at + 1, cx);
                    self.order_pins();
                }
                self.changed(cx);
            }
        }
        cx.emit(CanvasEvent::DocumentArrived);
    }

    /// A workflow that records plugins: the shell checks them (and offers to install what is missing).
    pub(super) fn check_plugins(doc: &GraphDoc, path: Option<&Path>, cx: &mut Context<Self>) {
        if doc.requires.plugins.is_empty() {
            return;
        }
        let title = path.and_then(graft_types::docfile::stem).unwrap_or_else(|| if doc.meta.title.is_empty() { "This workflow".into() } else { doc.meta.title.clone() });
        cx.emit(CanvasEvent::WorkflowOpened { graph: Arc::new(doc.clone()), title });
    }

    /// Shows every engine document that has no tab yet (documents opened before the window).
    pub fn adopt_open_documents(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        for doc in engine.document_ids() {
            self.adopt_document(&doc, cx);
        }
    }

    /// The only tab is a blank workflow nobody touched (a new one replaces it).
    pub(super) fn blank_alone(&self) -> bool {
        self.flows.parked.len() == 1 && !self.editor.is_dirty() && self.editor.path().is_none() && self.shared.graph.borrow().is_empty()
    }

    /// The state of a workflow that was not on screen yet, at the view its document was saved with.
    pub(super) fn parked(editor: Editor) -> Parked {
        let saved = editor.doc().scope_layout(editor.scope()).and_then(|l| l.viewport.clone());
        Parked {
            viewport: saved.map_or_else(Viewport::default, |v| Viewport { center: point(v.center[0], v.center[1]), zoom: v.zoom.clamp(0.1, 4.0) }),
            editor,
            views: HashMap::new(),
            folds: HashSet::new(),
            runs: RunLog::default(),
            agent: AgentMarks::default(),
            fit_pending: true,
        }
    }

    /// `editor` takes the place of the workflow on screen, whose state is dropped.
    pub(super) fn replace_active(&mut self, editor: Editor, cx: &mut Context<Self>) {
        let fresh = Self::parked(editor);
        self.gesture = super::gesture::Gesture::Idle;
        let old = std::mem::take(&mut self.runs);
        self.forget_runs(old);
        self.agent = AgentMarks::default();
        let gone = std::mem::replace(&mut self.editor, fresh.editor);
        self.editor.activate();
        self.viewport = fresh.viewport;
        self.views.clear();
        self.folds.clear();
        self.close_popups();
        self.flows.book.land(self.editor.uid());
        self.flows.book.forget(gone.uid());
        self.after_swap(cx);
    }

    /// Adds an editor at the end of the tab row and shows it. A lone untouched blank workflow is replaced.
    pub(super) fn show_editor(&mut self, editor: Editor, cx: &mut Context<Self>) {
        if self.blank_alone() {
            self.pending_fit = true;
            self.replace_active(editor, cx);
            return;
        }
        self.add_editor(editor, cx);
    }

    /// [`Self::show_editor`] that leaves a blank workflow where it is.
    fn add_editor(&mut self, editor: Editor, cx: &mut Context<Self>) {
        self.pending_fit = true;
        self.flows.parked.push(Some(Self::parked(editor)));
        self.activate_workflow(self.flows.parked.len() - 1, cx);
        self.pending_fit = true;
    }

    pub(super) fn position_of(&self, path: &Path) -> Option<usize> {
        (0..self.flows.parked.len()).find(|&i| self.editor_at(i).and_then(|e| e.path()).is_some_and(|p| p == path))
    }

    /// A blank workflow in a new tab, named "Untitled", "Untitled 2", "Untitled 3"... (the first name no tab
    /// has). A lone untouched blank workflow stays as it is.
    pub fn new_workflow(&mut self, cx: &mut Context<Self>) {
        if self.blank_alone() {
            return;
        }
        let taken: HashSet<String> = self.workflows().into_iter().map(|w| w.title).collect();
        let title = std::iter::once("Untitled".to_owned()).chain((2..).map(|n| format!("Untitled {n}"))).find(|t| !taken.contains(t)).unwrap_or_default();
        self.open_workflow(GraphDoc::new(&title), None, cx);
    }

    /// The workflow in tab `i`.
    pub(super) fn uid_at(&self, i: usize) -> Option<u64> {
        self.editor_at(i).map(Editor::uid)
    }

    /// The workflows with unsaved changes (number and title), in tab order.
    pub fn dirty_workflows(&self) -> Vec<(u64, String)> {
        self.workflows().into_iter().filter(|w| w.dirty).map(|w| (w.uid, w.full_name())).collect()
    }

    /// Preview images held by the workflows that are not on screen.
    #[cfg(feature = "dev")]
    pub(super) fn flows_previews(&self) -> usize {
        self.flows.parked.iter().flatten().map(|p| p.runs.previews_alive()).sum()
    }

    /// Moves tab `from` to position `to`.
    pub(super) fn move_workflow(&mut self, from: usize, to: usize, cx: &mut Context<Self>) {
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

    /// The document in a graph file, or why it cannot be read.
    pub(super) fn read_graph(path: &Path) -> Result<GraphDoc, String> {
        read_bounded(path, MAX_GRAPH_BYTES, "a workflow").and_then(|t| GraphDoc::load(&t).map_err(|e| format!("{}: {e}", path.display())))
    }

    /// Reads a graph file into a new tab; says why when it cannot.
    pub fn open_workflow_path(&mut self, path: PathBuf, cx: &mut Context<Self>) -> bool {
        let path = graft_types::docfile::canonical(path);
        // Open already: its tab comes on screen, also when the file is gone by now.
        if let Some(i) = self.position_of(&path) {
            self.activate_workflow(i, cx);
            self.keep_preview(self.editor.uid(), cx);
            cx.emit(CanvasEvent::PathUsed { path, title: self.editor.doc().meta.title.clone() });
            return true;
        }
        match Self::read_graph(&path) {
            Ok(doc) => {
                if !self.is_template(&path) {
                    self.flows.last_dir = path.parent().map(Path::to_path_buf);
                }
                cx.emit(CanvasEvent::PathUsed { path: path.clone(), title: doc.meta.title.clone() });
                self.flag_outside(&doc);
                self.open_workflow(doc, Some(path), cx);
                true
            }
            Err(e) => {
                // A ComfyUI file is converted (seam: lane UIQ's importer), not a parse error.
                if self.open_comfy_file(&path, cx) {
                    cx.notify();
                    return true;
                }
                self.notice(format!("Could not open the workflow: {e}"));
                cx.notify();
                false
            }
        }
    }

    /// File > Save: the workflow on screen.
    pub fn save_workflow(&mut self, cx: &mut Context<Self>) {
        self.save_uid(self.editor.uid(), cx).detach();
    }

    /// File > Save As: the workflow on screen, to a file the user picks.
    pub fn save_workflow_as(&mut self, cx: &mut Context<Self>) {
        self.save_uid_as(self.editor.uid(), cx).detach();
    }

    /// The folder file dialogs start in: the active workflow's, else the one a workflow was last opened
    /// from or saved to, else the workflows folder, else the home folder.
    pub fn workflow_dir(&self) -> PathBuf {
        self.home_of(&self.editor)
            .or_else(|| self.flows.last_dir.clone())
            .or_else(|| self.engine.as_ref().map(|e| e.workflows_folder()).filter(|d| d.is_dir()))
            .or_else(std::env::home_dir)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
    }

    /// Where Save asks first for workflow `uid`: its own folder, the original's for a copy, else the workflows
    /// folder, which is made now.
    pub(crate) fn save_dir(&self, uid: u64) -> PathBuf {
        let own = self.editor_of(uid).and_then(|e| self.home_of(e));
        let beside = || self.flows.beside.clone().filter(|(copy, _)| *copy == uid).map(|(_, dir)| dir);
        let kept = || {
            let dir = self.engine.as_ref()?.workflows_folder();
            match std::fs::create_dir_all(&dir) {
                Ok(()) => Some(dir),
                Err(e) => {
                    tracing::warn!("the workflows folder {}: {e}", dir.display());
                    None
                }
            }
        };
        own.or_else(beside).or_else(kept).unwrap_or_else(|| self.workflow_dir())
    }

    /// The folder of the last workflow used before this start (the shell reads it from the recent list).
    pub fn set_last_dir(&mut self, dir: Option<PathBuf>) {
        self.flows.last_dir = dir;
    }

    /// Saves workflow `uid` to its file, or asks where first (its tab comes on screen, so it is clear
    /// which workflow the dialog names). Resolves whether the file was written.
    pub fn save_uid(&mut self, uid: u64, cx: &mut Context<Self>) -> Task<bool> {
        if uid == self.editor.uid() {
            self.keep_typed(cx);
        }
        match self.editor_of(uid).map(Editor::path) {
            Some(Some(path)) => self.write_uid(uid, path, cx),
            Some(None) => {
                if let Some(i) = self.tab_of(uid) {
                    self.activate_workflow(i, cx);
                }
                self.save_uid_as(uid, cx)
            }
            None => Task::ready(false),
        }
    }

    fn save_uid_as(&mut self, uid: u64, cx: &mut Context<Self>) -> Task<bool> {
        let Some(editor) = self.editor_of(uid) else { return Task::ready(false) };
        let name = format!("{}{}", title_of(editor), graft_types::docfile::SUFFIX);
        let chosen = crate::file_dialog::save_file(crate::file_dialog::Purpose::SaveWorkflow, &self.save_dir(uid), &name, cx);
        cx.spawn(async move |this, cx| {
            let Some(path) = chosen.await else { return false };
            match this.update(cx, |view, cx| view.write_uid(uid, path, cx)) {
                Ok(write) => write.await,
                Err(_) => false,
            }
        })
    }

    /// Writes workflow `uid` to `path` off the UI thread; the tab is marked saved once the file is there.
    fn write_uid(&mut self, uid: u64, path: PathBuf, cx: &mut Context<Self>) -> Task<bool> {
        // A file named `.graft.json` is saved as `.graft`; the old file stays.
        let path = graft_types::docfile::save_path(&path);
        let Some(editor) = self.editor_of(uid) else { return Task::ready(false) };
        let (revision, mut doc) = (editor.revision(), (*editor.doc()).clone());
        // An untitled workflow is named after its file, so the file and the recent list agree.
        if is_untitled(&doc.meta.title)
            && let Some(stem) = graft_types::docfile::stem(&path)
        {
            doc.meta.title = stem;
        }
        // The plugins it uses are recorded as installed now (source, version, commit).
        if let Some(engine) = &self.engine {
            engine.stamp_requires(&mut doc);
            crate::models::downloads::stamp_models(engine, &mut doc);
        }
        let (title, text, target) = (doc.meta.title.clone(), doc.to_json_pretty(), path.clone());
        self.flows.writing.insert(uid);
        let write = cx.background_executor().spawn(async move {
            // The folder may have gone to the trash while the workflow was open.
            if let Some(dir) = target.parent() {
                std::fs::create_dir_all(dir)?;
            }
            graft_types::fs_util::write_atomic(&target, text.as_bytes())
        });
        cx.spawn(async move |this, cx| {
            let written = write.await;
            match this.update(cx, |view, cx| view.written(uid, path, title, revision, written, cx)) {
                Ok(next) => next.await,
                Err(_) => false,
            }
        })
    }

    /// A write finished. An edit made while it ran is written too, so "saved" is true of what is on screen.
    fn written(&mut self, uid: u64, path: PathBuf, title: String, revision: graft_graph::Revision, result: std::io::Result<()>, cx: &mut Context<Self>) -> Task<bool> {
        self.flows.writing.remove(&uid);
        if let Err(e) = result {
            self.notice(format!("Could not save {}: {e}", path.display()));
            cx.notify();
            return Task::ready(false);
        }
        let Some(editor) = self.editor_of(uid) else { return Task::ready(true) };
        if editor.revision() != revision {
            return self.write_uid(uid, path, cx);
        }
        editor.with(|s| s.mark_saved(path.clone()));
        editor.forget_recovery();
        // Saved here: it is this machine's own workflow now.
        if let Some(engine) = &self.engine {
            engine.publish_trust().saved(&editor.doc().id);
        }
        self.keep_preview(uid, cx);
        if !self.is_template(&path) {
            self.flows.last_dir = path.parent().map(Path::to_path_buf);
        }
        self.log(format_args!("saved {}", path.display()));
        cx.emit(CanvasEvent::PathUsed { path, title });
        if uid == self.editor.uid() {
            self.refresh(cx); // saved into a project: its outputs folder is the one save nodes show
        }
        self.changed(cx);
        Task::ready(true)
    }

    /// A message at the bottom of the canvas (the shell reports file problems here).
    pub fn tell(&mut self, msg: impl Into<SharedString>, cx: &mut Context<Self>) {
        self.notice(msg);
        cx.notify();
    }

    /// The message on the canvas now, for the tests.
    #[cfg(test)]
    pub(crate) fn notice_text(&self) -> Option<String> {
        self.notice.as_ref().map(ToString::to_string)
    }

    /// The active document, for export and the engine.
    pub fn active_graph(&self) -> Arc<GraphDoc> {
        self.editor.doc()
    }
}
