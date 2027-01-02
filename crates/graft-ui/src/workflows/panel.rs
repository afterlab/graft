//! The Workflows panel's state: the tree as it is on disk, what is open and selected, the search, the name field,
//! and what the commands do.

use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::component::input::{InputEvent, InputState};
use gpui_kit::*;
use graft_core::project;
use graft_types::docfile;
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::files;
use super::folds::{self, Folds};
use super::scan::{self, Entry, Found, Root};
use super::watch::Watch;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasView, name_problem, renamed};
use crate::panels::PanelKind;

/// A burst of changes on disk is read once.
const SETTLE: Duration = Duration::from_millis(150);

/// What is selected: a row of the recent files, or one of the tree. A file can be in both.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    /// The heading of the recent files.
    Recents,
    Recent(PathBuf),
    Tree(PathBuf),
}

impl Pick {
    pub fn path(&self) -> &Path {
        match self {
            Pick::Recents => Path::new(""),
            Pick::Recent(path) | Pick::Tree(path) => path,
        }
    }
}

/// One line of the panel.
#[derive(Clone, Debug)]
pub(super) enum Line {
    /// The heading of the recent files.
    Recent { count: usize, open: bool },
    /// A folder at the top of the tree.
    Root {
        root: Root,
        count: usize,
        open: bool,
    },
    Folder {
        path: PathBuf,
        name: String,
        depth: usize,
        open: bool,
    },
    /// A workflow; `note` is the folder it is in where that is not plain.
    File {
        pick: Pick,
        name: String,
        depth: usize,
        note: Option<String>,
    },
    /// Words in the place of an empty folder's rows.
    Words(&'static str),
}

impl Line {
    pub fn pick(&self) -> Option<Pick> {
        match self {
            Line::Root { root, .. } => Some(Pick::Tree(root.path.clone())),
            Line::Folder { path, .. } => Some(Pick::Tree(path.clone())),
            Line::File { pick, .. } => Some(pick.clone()),
            Line::Recent { .. } => Some(Pick::Recents),
            Line::Words(_) => None,
        }
    }
}

/// The name field in the place of a row's name.
pub(super) struct Rename {
    pub path: PathBuf,
    pub input: Entity<InputState>,
    _follow: Subscription,
}

pub struct WorkflowsPanel {
    pub(super) focus: FocusHandle,
    bridge: Entity<EngineBridge>,
    graph: Entity<CanvasView>,
    found: Found,
    /// Every workflow in the tree, open or not, while a search is on.
    all: Option<Vec<PathBuf>>,
    folds: Folds,
    /// The file on screen, and the folders above it: open while it is.
    current: Option<PathBuf>,
    held: Vec<PathBuf>,
    pub(super) query: String,
    search: Option<Entity<InputState>>,
    pub(super) selected: Option<Pick>,
    pub(super) rename: Option<Rename>,
    pub(super) scroll: UniformListScrollHandle,
    watch: Option<Watch>,
    /// The newest read: an older one that ends later is dropped.
    reads: u64,
    subscriptions: Vec<Subscription>,
    /// The interface's folder and the workflows folder where the tests have them, without an engine.
    #[cfg(test)]
    places: Option<(PathBuf, PathBuf)>,
}

impl EventEmitter<PanelEvent> for WorkflowsPanel {}

impl WorkflowsPanel {
    pub fn new(
        bridge: Entity<EngineBridge>,
        graph: Entity<CanvasView>,
        cx: &mut Context<Self>,
    ) -> Self {
        let folders = cx.subscribe(
            &bridge,
            |this: &mut Self, _, event: &crate::bridge::BridgeEvent, cx| {
                if matches!(&*event.0, graft_core::EngineEvent::FoldersChanged) {
                    this.reload(cx);
                }
            },
        );
        let mut panel = Self {
            focus: cx.focus_handle(),
            folds: Folds::load(ui_dir(&bridge, cx)),
            bridge,
            graph,
            found: Found::default(),
            all: None,
            current: None,
            held: Vec::new(),
            query: String::new(),
            search: None,
            selected: None,
            rename: None,
            scroll: UniformListScrollHandle::new(),
            watch: None,
            reads: 0,
            subscriptions: vec![folders],
            #[cfg(test)]
            places: None,
        };
        // The tests read by hand: the watcher's own thread would make them depend on time.
        if !cfg!(test) {
            panel.start_watch(cx);
        }
        panel.reload(cx);
        panel
    }

    fn start_watch(&mut self, cx: &mut Context<Self>) {
        let (tx, changes) = async_channel::bounded(1);
        self.watch = Watch::new(move || {
            tx.try_send(()).ok();
        });
        cx.spawn(async move |this, cx| {
            while changes.recv().await.is_ok() {
                cx.background_executor().timer(SETTLE).await;
                let _ = changes.try_recv();
                if this.update(cx, |panel, cx| panel.reload(cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    /// The workflows folder of Preferences.
    pub(super) fn own(&self, cx: &App) -> Option<PathBuf> {
        #[cfg(test)]
        if let Some((_, own)) = &self.places {
            return Some(own.clone());
        }
        Some(docfile::canonical(
            self.bridge.read(cx).engine()?.workflows_folder(),
        ))
    }

    /// Where the interface keeps its files.
    fn ui_dir(&self, cx: &App) -> Option<PathBuf> {
        #[cfg(test)]
        if let Some((ui, _)) = &self.places {
            return Some(ui.clone());
        }
        ui_dir(&self.bridge, cx)
    }

    /// Reads the recent files and the open folders again (off the UI thread).
    pub fn reload(&mut self, cx: &mut Context<Self>) {
        let (Some(ui_dir), Some(own)) = (self.ui_dir(cx), self.own(cx)) else {
            return;
        };
        self.reads += 1;
        let (read, folds, held, search) = (
            self.reads,
            self.folds.clone(),
            self.held.clone(),
            self.searching(),
        );
        cx.spawn(async move |this, cx| {
            let found = cx.background_executor().spawn(async move {
                let found = scan::load(&ui_dir, &own, &folds, &held);
                let all = search.then(|| {
                    let mut all: Vec<PathBuf> = found
                        .roots
                        .iter()
                        .flat_map(|r| scan::walk(&r.path))
                        .collect();
                    all.extend(found.recent.iter().map(|(path, ..)| path.clone()));
                    all.sort_by_cached_key(|p| docfile::stem(p).unwrap_or_default().to_lowercase());
                    all.dedup();
                    all
                });
                (found, all)
            });
            let (found, all) = found.await;
            this.update(cx, |panel, cx| {
                if panel.reads == read {
                    (panel.found, panel.all) = (found, all);
                    if let Some(watch) = &mut panel.watch {
                        watch.follow(&panel.found);
                    }
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    fn searching(&self) -> bool {
        !self.query.trim().is_empty()
    }

    fn is_open(&self, dir: &Path) -> bool {
        let top = self.found.roots.iter().any(|r| r.path == dir);
        self.held.iter().any(|d| d == dir) || self.folds.is_open(&folds::dir(dir), top)
    }

    /// The panel as it is drawn.
    pub(super) fn lines(&self) -> Vec<Line> {
        if self.searching() {
            return self.matches();
        }
        let mut lines = Vec::new();
        let recent = &self.found.recent;
        if !recent.is_empty() {
            let open = self.folds.is_open(folds::RECENT, true);
            lines.push(Line::Recent {
                count: recent.len(),
                open,
            });
            lines.extend(
                recent
                    .iter()
                    .filter(|_| open)
                    .map(|(path, name, note)| Line::File {
                        pick: Pick::Recent(path.clone()),
                        name: name.clone(),
                        depth: 1,
                        note: note.clone(),
                    }),
            );
        }
        for root in &self.found.roots {
            let count = self.found.dirs.get(&root.path).map_or(0, Vec::len);
            let open = self.is_open(&root.path);
            lines.push(Line::Root {
                root: root.clone(),
                count,
                open,
            });
            if open && count == 0 {
                lines.push(Line::Words(match root.own {
                    true => "Workflows you save appear here.",
                    false => "No workflows in this folder.",
                }));
            } else if open {
                self.below(&root.path, 1, &mut lines);
            }
        }
        lines
    }

    fn below(&self, dir: &Path, depth: usize, lines: &mut Vec<Line>) {
        for e in self.found.dirs.get(dir).into_iter().flatten() {
            let Entry { path, name, folder } = e.clone();
            if !folder {
                lines.push(Line::File {
                    pick: Pick::Tree(path),
                    name,
                    depth,
                    note: None,
                });
                continue;
            }
            let open = self.is_open(&path);
            lines.push(Line::Folder {
                path: path.clone(),
                name,
                depth,
                open,
            });
            if open {
                self.below(&path, depth + 1, lines);
            }
        }
    }

    /// The workflows a search finds, by name or folder, in closed folders too.
    fn matches(&self) -> Vec<Line> {
        let words: Vec<&str> = self.query.split_whitespace().collect();
        let line = |path: &PathBuf| {
            let top = self
                .found
                .roots
                .iter()
                .find_map(|r| Some((r, path.strip_prefix(&r.path).ok()?.parent()?)));
            let folder = match top {
                Some((root, below)) => Path::new(&root.name).join(below),
                None => path.parent()?.file_name()?.into(),
            };
            let name = docfile::stem(path)?;
            let text = format!("{} {name}", folder.display()).to_lowercase();
            // The last folder says most, and fits.
            let note = folder.file_name()?.to_string_lossy().into_owned();
            let pick = if top.is_some() {
                Pick::Tree(path.clone())
            } else {
                Pick::Recent(path.clone())
            };
            words
                .iter()
                .all(|w| text.contains(w))
                .then_some(Line::File {
                    pick,
                    name,
                    depth: 0,
                    note: Some(note),
                })
        };
        self.all.iter().flatten().filter_map(line).collect()
    }

    /// Opens or closes a folder, or the recent files.
    pub(super) fn fold(&mut self, key: &str, open: bool, cx: &mut Context<Self>) {
        self.held.retain(|d| folds::dir(d) != key);
        self.folds.set(key, open);
        self.reload(cx);
        cx.notify();
    }

    pub(super) fn select(&mut self, pick: Pick, cx: &mut Context<Self>) {
        self.selected = Some(pick);
        cx.notify();
    }

    /// Scrolls the selected row into view.
    fn reveal_selected(&mut self, how: ScrollStrategy) {
        let at = |l: &Line| l.pick().is_some() && l.pick() == self.selected;
        if let Some(ix) = self.lines().iter().position(at) {
            self.scroll.scroll_to_item(ix, how);
        }
    }

    /// The workflow on screen changed: its row is selected and the folders above it are open while it is there.
    /// What the user closed comes back with the next workflow.
    pub fn set_current(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        if self.current == path {
            return;
        }
        self.current = path;
        self.show_current(cx);
        self.reload(cx);
    }

    fn show_current(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.current.clone() else {
            self.held.clear();
            return;
        };
        let own = self.own(cx);
        let tops = || self.found.roots.iter().map(|r| &r.path).chain(&own);
        let top = tops().find(|top| path.starts_with(top)).cloned();
        self.held = match &top {
            Some(top) => path
                .ancestors()
                .skip(1)
                .take_while(|d| d.starts_with(top))
                .map(Path::to_path_buf)
                .collect(),
            None => Vec::new(),
        };
        // A click on a recent file leaves the mark there.
        if self.selected.as_ref().is_none_or(|s| s.path() != path) {
            self.selected = Some(if top.is_some() {
                Pick::Tree(path)
            } else {
                Pick::Recent(path)
            });
        }
        // After the folders were read.
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(SETTLE).await;
            this.update(cx, |panel, _| {
                panel.reveal_selected(ScrollStrategy::Nearest)
            })
            .ok();
        })
        .detach();
    }

    /// The keys of a file tree. False for a key it has no use for.
    pub(super) fn key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let lines = self.lines();
        let rows: Vec<(usize, Pick)> = lines
            .iter()
            .enumerate()
            .filter_map(|(ix, l)| Some((ix, l.pick()?)))
            .collect();
        let at = rows
            .iter()
            .position(|(_, p)| Some(p) == self.selected.as_ref());
        let line = at.map(|at| &lines[rows[at].0]);
        let folder = match line {
            Some(Line::Recent { open, .. }) => Some((folds::RECENT.to_owned(), *open)),
            Some(Line::Root { root, open, .. }) => Some((folds::dir(&root.path), *open)),
            Some(Line::Folder { path, open, .. }) => Some((folds::dir(path), *open)),
            _ => None,
        };
        let go = match key {
            "up" => at.map_or(0, |at| at.saturating_sub(1)),
            "down" => at.map_or(0, |at| (at + 1).min(rows.len() - 1)),
            "home" => 0,
            "end" => rows.len().saturating_sub(1),
            "left" | "right" | "enter" => match folder {
                Some((fold, open)) if key == "enter" || open == (key == "left") => {
                    self.fold(&fold, !open, cx);
                    return true;
                }
                // Right on an open folder goes in, left goes to the folder around.
                Some(_) if key == "right" => at.map_or(0, |at| (at + 1).min(rows.len() - 1)),
                _ if key == "right" => return true,
                _ if key == "left" => {
                    let above = match &self.selected {
                        Some(Pick::Recent(_)) => Some(Pick::Recents),
                        Some(pick) => pick.path().parent().map(|d| Pick::Tree(d.into())),
                        None => None,
                    };
                    match rows.iter().position(|(_, p)| Some(p) == above.as_ref()) {
                        Some(ix) => ix,
                        None => return true,
                    }
                }
                _ => {
                    if let Some(pick) = &self.selected {
                        open_file(pick.path(), false, window, cx);
                    }
                    return true;
                }
            },
            "f2" => {
                if let Some(path) = self.renameable() {
                    self.start_rename(path, window, cx);
                }
                return true;
            }
            "delete" => {
                if let Some(path) = self.renameable() {
                    self.trash(path, cx);
                }
                return true;
            }
            _ => return false,
        };
        if let Some((ix, pick)) = rows.into_iter().nth(go) {
            self.scroll.scroll_to_item(ix, ScrollStrategy::Nearest);
            self.select(pick, cx);
        }
        true
    }

    /// The selected file or folder of the tree; the folders at the top are not renamed or thrown away here.
    fn renameable(&self) -> Option<PathBuf> {
        match &self.selected {
            Some(Pick::Tree(path)) if !self.found.roots.iter().any(|r| r.path == *path) => {
                Some(path.clone())
            }
            _ => None,
        }
    }

    /// The folder New Workflow and New Folder of the header go to: the selected one, or the one around the selected
    /// file, else the workflows folder.
    pub(super) fn here(&self, cx: &App) -> Option<PathBuf> {
        match &self.selected {
            Some(Pick::Tree(path)) if self.found.dirs.contains_key(path) || path.is_dir() => {
                Some(path.clone())
            }
            Some(Pick::Tree(path)) => path.parent().map(Path::to_path_buf),
            _ => self.own(cx),
        }
    }

    /// The search field, made on first render (it needs a window).
    pub(super) fn search_state(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(state) = &self.search {
            return state.clone();
        }
        let state = cx.new(|cx| InputState::new(window, cx).placeholder("Search workflows"));
        self.subscriptions
            .push(cx.subscribe(&state, |this, state, event: &InputEvent, cx| {
                if matches!(event, InputEvent::Change) {
                    this.set_query(&state.read(cx).value().to_string(), cx);
                }
            }));
        self.search = Some(state.clone());
        state
    }

    pub(super) fn set_query(&mut self, query: &str, cx: &mut Context<Self>) {
        let before = self.searching();
        self.query = query.to_lowercase();
        self.scroll.scroll_to_item(0, ScrollStrategy::Top);
        // The whole tree is read once, when a search starts.
        if before != self.searching() {
            self.reload(cx);
        }
        cx.notify();
    }

    /// Whether the search still reads the tree.
    pub(super) fn looking(&self) -> bool {
        self.searching() && self.all.is_none()
    }

    fn say(&self, text: String, cx: &mut Context<Self>) {
        self.graph.update(cx, |g, cx| g.tell(text, cx));
    }

    // ----- files and folders -----

    /// Reads `dir` at once, so a row just made can be named or marked.
    fn show(&mut self, dir: &Path, path: PathBuf, cx: &mut Context<Self>) {
        self.folds.set(&folds::dir(dir), true);
        self.found
            .dirs
            .insert(dir.to_path_buf(), scan::read_dir(dir));
        self.select(Pick::Tree(path), cx);
        self.reveal_selected(ScrollStrategy::Nearest);
        self.reload(cx);
    }

    pub(super) fn new_folder(&mut self, dir: &Path, window: &mut Window, cx: &mut Context<Self>) {
        match files::new_folder(dir) {
            Ok(path) => {
                self.show(dir, path.clone(), cx);
                self.start_rename(path, window, cx);
            }
            Err(e) => self.say(e, cx),
        }
    }

    /// An empty workflow in `dir`, open in a tab, with its name field open here.
    pub(super) fn new_workflow(&mut self, dir: &Path, window: &mut Window, cx: &mut Context<Self>) {
        match files::new_workflow(dir) {
            Ok(path) => {
                self.show(dir, path.clone(), cx);
                open_file(&path, false, window, cx);
                // Opening it gives the canvas the keyboard first.
                let me = cx.entity();
                window.defer(cx, move |window, cx| {
                    me.update(cx, |this, cx| this.start_rename(path, window, cx));
                });
            }
            Err(e) => self.say(e, cx),
        }
    }

    pub(super) fn duplicate(&mut self, file: &Path, cx: &mut Context<Self>) {
        let trust = self.bridge.read(cx).engine().map(|e| e.publish_trust());
        match (files::duplicate(file, trust.as_ref()), file.parent()) {
            (Ok(path), Some(dir)) => self.show(dir, path, cx),
            (Err(e), _) => self.say(e, cx),
            _ => {}
        }
    }

    /// Opens the name field in the row of `path`, its whole text selected.
    pub(super) fn start_rename(
        &mut self,
        path: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let name = match path.is_dir() {
            true => path.file_name().map(|n| n.to_string_lossy().into_owned()),
            false => docfile::stem(&path),
        };
        let input =
            cx.new(|cx| InputState::new(window, cx).default_value(name.unwrap_or_default()));
        crate::numeric::focus_all(&input, window, cx);
        let follow = cx.subscribe_in(&input, window, |this, _, event: &InputEvent, window, cx| {
            // Leaving the field takes the name, like Enter; going to another window does not leave it.
            if matches!(event, InputEvent::Blur) && window.is_window_active() {
                this.finish_rename(true, false, window, cx);
            }
        });
        self.rename = Some(Rename {
            path,
            input,
            _follow: follow,
        });
        cx.notify();
    }

    /// Closes the name field, with or without taking the name. A name that cannot be used is said, and the field
    /// stays open for another one when Enter asked.
    pub(super) fn finish_rename(
        &mut self,
        take: bool,
        focus: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(rename) = self.rename.take() else {
            return;
        };
        cx.notify();
        if take {
            let name = rename.input.read(cx).value().trim().to_string();
            let to = match rename.path.is_dir() {
                true => rename.path.with_file_name(&name),
                false => renamed(&rename.path, &name),
            };
            let done = match name_problem(&name) {
                Some(why) => Err(why),
                None => self.move_to(&rename.path, &to, cx),
            };
            if let Err(why) = done {
                self.say(why, cx);
                if focus {
                    self.rename = Some(rename);
                    return;
                }
            }
        }
        if focus {
            window.focus(&self.focus, cx);
        }
    }

    /// Moves what was dragged into the folder `dir`.
    pub(super) fn drop_into(&mut self, dir: &Path, path: &Path, cx: &mut Context<Self>) {
        if let Some(name) = path.file_name()
            && let Err(e) = self.move_to(path, &dir.join(name), cx)
        {
            self.say(e, cx);
        }
    }

    fn move_to(&mut self, from: &Path, to: &Path, cx: &mut Context<Self>) -> Result<(), String> {
        if from == to {
            return Ok(());
        }
        self.graph.update(cx, |g, cx| g.move_files(from, to, cx))?;
        if let Some(dir) = to.parent() {
            if to.is_dir() && self.is_open(from) {
                self.folds.set(&folds::dir(to), true);
            }
            self.found.dirs.remove(from);
            if let Some(old) = from.parent() {
                self.found
                    .dirs
                    .insert(old.to_path_buf(), scan::read_dir(old));
            }
            self.show(dir, to.to_path_buf(), cx);
        }
        Ok(())
    }

    pub(super) fn trash(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let gone = path.clone();
        let done = cx
            .background_executor()
            .spawn(async move { crate::viewer::trash::to_trash(&[gone]) });
        cx.spawn(async move |this, cx| {
            let done = done.await;
            this.update(cx, |this, cx| {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                match done {
                    Ok(()) => {
                        this.say(format!("Moved {name} to the trash."), cx);
                        this.graph.update(cx, |g, cx| g.files_trashed(&path, cx));
                        this.reload(cx);
                    }
                    Err(e) => this.say(format!("Could not move {name} to the trash: {e}"), cx),
                }
            })
            .ok();
        })
        .detach();
    }

    /// The file manager at a workflow or a folder.
    pub(super) fn reveal(&mut self, path: &Path, cx: &mut Context<Self>) {
        match graft_types::fs_util::canonicalize(path) {
            Ok(path) if path.is_dir() => cx.open_with_system(&path),
            Ok(path) => cx.reveal_path(&path),
            Err(e) => self.say(format!("Cannot show {}: {e}", path.display()), cx),
        }
    }

    // ----- the folders at the top -----

    /// Open Folder…: a folder chosen in the system dialog joins the tree.
    pub fn choose_folder(&mut self, cx: &mut Context<Self>) {
        let picked = crate::folders::pick(cx);
        cx.spawn(async move |this, cx| {
            let picked = picked.await;
            this.update(cx, |this, cx| match picked {
                Ok(Some(dir)) => this.open_folder(&dir, cx),
                Ok(None) => {}
                Err(e) => this.say(e, cx),
            })
            .ok();
        })
        .detach();
    }

    pub(super) fn open_folder(&mut self, dir: &Path, cx: &mut Context<Self>) {
        let Some(ui_dir) = self.ui_dir(cx) else {
            return;
        };
        let dir = docfile::canonical(dir);
        let listed = match self.own(cx).as_ref() == Some(&dir) {
            true => Ok(()),
            false => project::register(&ui_dir, &dir),
        };
        match listed {
            Ok(()) => {
                self.folds.set(&folds::dir(&dir), true);
                self.select(Pick::Tree(dir), cx);
                self.reload(cx);
            }
            Err(e) => self.say(format!("Could not open {}: {e}", dir.display()), cx),
        }
    }

    /// Remove from Sidebar: the folder is only forgotten.
    pub(super) fn forget_folder(&mut self, dir: &Path, cx: &mut Context<Self>) {
        if let Some(ui_dir) = self.ui_dir(cx)
            && let Err(e) = project::forget(&ui_dir, dir)
        {
            self.say(
                format!("Could not remove {} from the sidebar: {e}", dir.display()),
                cx,
            );
        }
        self.reload(cx);
    }

    /// Keep Outputs in This Folder: its workflows save into its own outputs folder, or where Preferences say.
    pub(super) fn keep_outputs(&mut self, dir: &Path, on: bool, cx: &mut Context<Self>) {
        let done = match on {
            true => project::create(dir, "")
                .map(|p| format!("Outputs go to {}", p.path.join(project::OUTPUTS).display())),
            false => {
                project::unmark(dir).map(|()| "Outputs go to the folder in Preferences.".to_owned())
            }
        };
        self.say(
            done.unwrap_or_else(|e| format!("Could not change {}: {e}", dir.display())),
            cx,
        );
        self.graph.update(cx, |g, cx| g.folders_changed(cx));
        self.reload(cx);
    }

    #[cfg(test)]
    pub(crate) fn renaming(&self) -> bool {
        self.rename.is_some()
    }

    #[cfg(test)]
    pub(crate) fn stand_in(&mut self, ui: PathBuf, own: PathBuf, cx: &mut Context<Self>) {
        self.folds = Folds::load(Some(ui.clone()));
        self.places = Some((ui, own));
        self.reload(cx);
    }

    /// The rows as text, two spaces for each level, for the tests.
    #[cfg(test)]
    pub(super) fn drawn(&self) -> Vec<String> {
        let text = |l: Line| match l {
            Line::Recent { count, .. } => format!("Recent {count}"),
            Line::Root { root, open, .. } => {
                format!("{} {}", if open { "v" } else { ">" }, root.name)
            }
            Line::Folder {
                name, depth, open, ..
            } => format!(
                "{}{} {name}",
                "  ".repeat(depth),
                if open { "v" } else { ">" }
            ),
            Line::File {
                name, depth, note, ..
            } => {
                format!(
                    "{}{name}{}",
                    "  ".repeat(depth),
                    note.map(|n| format!(" ({n})")).unwrap_or_default()
                )
            }
            Line::Words(words) => format!("  {words}"),
        };
        self.lines().into_iter().map(text).collect()
    }
}

/// Shows a workflow file: in the preview tab, or in a tab that stays.
pub(super) fn open_file(path: &Path, preview: bool, window: &mut Window, cx: &mut App) {
    let path = path.to_path_buf();
    let action: Box<dyn Action> = match preview {
        true => Box::new(crate::actions::PreviewWorkflow { path }),
        false => Box::new(crate::actions::OpenRecent { path }),
    };
    window.dispatch_action(action, cx);
}

/// Where the interface keeps its files.
fn ui_dir(bridge: &Entity<EngineBridge>, cx: &App) -> Option<PathBuf> {
    Some(bridge.read(cx).engine()?.config.ui_folder())
}

impl Focusable for WorkflowsPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for WorkflowsPanel {
    fn panel_name(&self) -> &'static str {
        PanelKind::Workflows.name()
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for WorkflowsPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        PanelKind::Workflows.title()
    }
}
