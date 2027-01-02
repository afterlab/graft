//! Unsaved work after a crash, through the real window with an engine: the tabs come back as they were, the line
//! says so once, Discard, and what must not come back.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use graft_core::{Config, LocalEngine};
use graft_graph::GraphDoc;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use super::Shell;
use super::layout_tests::Dir;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView, CloseTabs, WorkflowInfo};
use crate::editor::{Catalog, Editor};
use crate::layout_store::LayoutStore;

/// One start of the app on the data folder of `dir`.
struct Session<'a> {
    engine: Arc<LocalEngine>,
    shell: Entity<Shell>,
    canvas: Entity<CanvasView>,
    cx: &'a mut VisualTestContext,
}

impl<'a> Session<'a> {
    fn start(dir: &Dir, cx: &'a mut TestAppContext) -> Self {
        // Offline: the setup plan asks no package server how large its downloads are.
        std::fs::write(dir.0.join("network.toml"), "offline = true\n").expect("settings");
        let config = Config {
            data_dir: dir.0.clone(),
            network_file: Some(dir.0.join("network.toml")),
            outputs_dir: dir.0.join("out"),
            ..Config::defaults()
        };
        let engine = LocalEngine::start(config, true).expect("an engine");
        engine.tidy_recovery(None);
        cx.executor().allow_parking();
        cx.update(|cx| {
            gpui_kit::init(cx);
            crate::theme::apply(cx);
            crate::actions::install(cx);
            crate::mounts::install(cx);
        });
        let (mut shell, own) = (None, engine.clone());
        let (_, cx) = cx.add_window_view(|window, cx| {
            let (_, events) = async_channel::unbounded();
            let bridge = cx.new(|cx| EngineBridge::new(Some(own), Some(events), cx));
            let store = LayoutStore::in_data_dir(&dir.0);
            let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
            shell = Some(view.clone());
            Root::new(view, window, cx)
        });
        let shell = shell.expect("the window made its shell");
        let canvas = shell.read_with(cx, |s, _| s.panels.graph().clone());
        let mut session = Self {
            engine,
            shell,
            canvas,
            cx,
        };
        session.act(|s, _, cx| s.restore_tabs(cx));
        session
    }

    fn act<R>(
        &mut self,
        f: impl FnOnce(&mut Shell, &mut gpui_kit::Window, &mut gpui_kit::Context<Shell>) -> R,
    ) -> R {
        let out = self.shell.update_in(self.cx, f);
        self.cx.run_until_parked();
        out
    }

    fn canvas<R>(
        &mut self,
        f: impl FnOnce(&mut CanvasView, &mut gpui_kit::Context<CanvasView>) -> R,
    ) -> R {
        let out = self.canvas.update(self.cx, f);
        self.cx.run_until_parked();
        out
    }

    fn open(&mut self, path: PathBuf) {
        self.canvas(|c, cx| assert!(c.open_workflow_path(path, cx)));
    }

    /// A new workflow with a name, in no file.
    fn new_workflow(&mut self, title: &str) {
        let doc = GraphDoc::new(title);
        self.canvas(|c, cx| c.open_workflow(doc, None, cx));
        self.edit(title);
    }

    /// An edit of the workflow called `title`: one more node.
    fn edit(&mut self, title: &str) {
        let at = self.tabs().iter().position(|t| t.title == title);
        self.canvas(|c, cx| {
            c.activate_workflow(at.expect("its tab"), cx);
            c.add_a_text_for_test(cx);
        });
    }

    fn tabs(&mut self) -> Vec<WorkflowInfo> {
        self.canvas.read_with(self.cx, |c, _| c.workflows())
    }

    /// The row as it reads: the active tab in brackets, "*" unsaved, "^" pinned, then how many nodes it has.
    fn row(&mut self) -> String {
        let tabs = self.canvas.read_with(self.cx, |c, _| {
            let nodes = |w: &WorkflowInfo| c.nodes_for_test(w.uid);
            c.workflows()
                .into_iter()
                .map(|w| (nodes(&w), w))
                .collect::<Vec<_>>()
        });
        let text = tabs.into_iter().map(|(nodes, w)| {
            let mark = |on: bool, m: &'static str| if on { m } else { "" };
            let (pin, star) = (mark(w.pinned, "^"), mark(w.dirty, "*"));
            let text = format!("{pin}{}{star}{nodes}", w.title);
            if w.active { format!("[{text}]") } else { text }
        });
        text.collect::<Vec<_>>().join(" ")
    }

    fn line(&mut self) -> Option<String> {
        self.canvas.read_with(self.cx, |c, _| c.recovered_line())
    }

    /// The process is killed: what was written down is all there is.
    fn crash(mut self) {
        self.act(|s, _, cx| s.write_tabs(cx));
        self.engine.write_recovery();
    }

    /// The window goes and lets go of every document, as at the end of `run_with`.
    fn end(self) {
        for doc in self.engine.document_ids() {
            self.engine.release_document(&doc).expect("it is open");
        }
    }
}

/// How many documents the recovery folder holds.
fn copies(dir: &Dir) -> usize {
    std::fs::read_dir(dir.0.join("recovery")).map_or(0, |read| read.count())
}

fn workflow(dir: &Dir, name: &str) -> PathBuf {
    let path = dir.0.join(format!("{name}.graft"));
    std::fs::write(&path, GraphDoc::new(name).to_json_pretty()).expect("written");
    graft_types::docfile::canonical(path)
}

/// a, poster (changed), sketch (new, pinned), b, draft (new, on screen).
fn crashed(dir: &Dir, cx: &mut TestAppContext) -> PathBuf {
    let [a, poster, b] = ["a", "poster", "b"].map(|n| workflow(dir, n));
    let mut s = Session::start(dir, cx);
    assert_eq!(s.line(), None, "a first start has nothing to say");
    for path in [a, poster.clone()] {
        s.open(path);
    }
    s.new_workflow("sketch");
    s.open(b);
    s.new_workflow("draft");
    s.edit("poster");
    s.edit("draft");
    assert_eq!(s.row(), "a0 poster*1 sketch*1 b0 [draft*2]");
    s.crash();
    poster
}

#[gpui_kit::test]
fn the_tabs_come_back_as_they_were_and_the_line_says_so(cx: &mut TestAppContext) {
    let dir = Dir::new("recovered");
    let poster = crashed(&dir, cx);
    let before = std::fs::read(&poster).expect("a file");
    let mut s = Session::start(&dir, cx);
    assert_eq!(s.row(), "a0 poster*1 sketch*1 b0 [draft*2]");
    let path = s.tabs()[1].path.clone();
    assert_eq!(path.as_deref(), Some(poster.as_path()));
    let line = s.line().expect("a line");
    let says = "Unsaved work from last time is open again: poster, sketch, draft.";
    assert_eq!(line, says);
    assert_eq!(std::fs::read(&poster).expect("a file"), before);
    // Nothing is asked, and ignoring it loses nothing: it all comes back after the next crash.
    assert!(s.shell.read_with(s.cx, |s, _| s.unsaved.is_none()));
    s.crash();
    let mut s = Session::start(&dir, cx);
    assert_eq!(s.row(), "a0 poster*1 sketch*1 b0 [draft*2]");
    // What was edited or saved since is ordinary work: the line is about the others.
    s.edit("draft");
    let line = s.line().expect("a line");
    assert!(!line.contains("draft") && line.contains("poster"), "{line}");
    s.canvas(|c, cx| c.close_recovered_line(cx));
    assert_eq!(s.line(), None);
    assert_eq!(s.row(), "a0 poster*1 sketch*1 b0 [draft*3]");
}

#[gpui_kit::test]
fn discard_shows_the_files_again_and_can_be_taken_back(cx: &mut TestAppContext) {
    let dir = Dir::new("recovered-discard");
    crashed(&dir, cx);
    let mut s = Session::start(&dir, cx);
    s.edit("sketch");
    s.canvas(|c, cx| c.discard_recovered(cx));
    assert_eq!(s.row(), "a0 poster0 [sketch*2] b0", "new edits stay");
    assert_eq!(s.line(), None);
    s.canvas(|c, cx| c.reopen_closed(cx));
    s.canvas(|c, cx| c.reopen_closed(cx));
    let row = s.row();
    assert!(row.contains("draft*2") && row.contains("poster*1"), "{row}");
    for title in ["draft", "poster"] {
        let tabs = s.tabs();
        let tab = tabs.iter().find(|t| t.title == title && t.dirty);
        let uid = tab.expect("the reopened tab").uid;
        s.canvas(|c, cx| c.close_forced(&[uid], cx));
    }
    s.crash();
    let mut s = Session::start(&dir, cx);
    assert_eq!(s.row(), "a0 poster0 [sketch*2] b0", "only what was left");
}

#[gpui_kit::test]
fn a_tab_closed_with_discard_and_quit_with_discard_stay_gone(cx: &mut TestAppContext) {
    let dir = Dir::new("recovered-gone");
    crashed(&dir, cx);
    let mut s = Session::start(&dir, cx);
    let draft = s.tabs()[4].uid;
    s.act(|s, w, cx| s.close_workflows(CloseTabs::This, Some(draft), w, cx));
    assert!(s.shell.read_with(s.cx, |s, _| s.unsaved.is_some()), "asked");
    s.act(|s, w, cx| s.unsaved_discard(w, cx));
    assert_eq!(copies(&dir), 2);
    s.act(|s, w, cx| s.request_quit(w, cx));
    s.act(|s, w, cx| s.unsaved_discard(w, cx));
    assert_eq!(copies(&dir), 0);
    s.engine.write_recovery();
    s.end();
    assert_eq!(copies(&dir), 0, "the end of the window writes nothing");
    let mut s = Session::start(&dir, cx);
    assert_eq!((s.row().as_str(), s.line()), ("a0 [poster0] b0", None));
}

#[gpui_kit::test]
fn a_window_that_goes_with_the_desktop_session_keeps_the_work(cx: &mut TestAppContext) {
    let dir = Dir::new("recovered-logout");
    let mut s = Session::start(&dir, cx);
    s.new_workflow("draft");
    s.end();
    // An editor that is dropped does the same.
    let engine = Session::start(&dir, cx).engine;
    let doc = GraphDoc::new("dropped");
    let catalog = Catalog::over(engine.registry(), Vec::new());
    let editor = Editor::in_engine(&engine, doc, None, Arc::new(catalog));
    editor.with(|s| s.mark_unsaved());
    drop(editor);
    assert_eq!(copies(&dir), 2);
    let mut s = Session::start(&dir, cx);
    let row = s.row();
    assert!(
        row.contains("draft*1") && row.contains("dropped*0"),
        "{row}"
    );
    assert!(s.line().is_some());
}

#[gpui_kit::test]
fn saving_removes_the_copy_at_once(cx: &mut TestAppContext) {
    let dir = Dir::new("recovered-saved");
    let poster = workflow(&dir, "poster");
    let mut s = Session::start(&dir, cx);
    s.open(poster);
    s.edit("poster");
    s.engine.write_recovery();
    assert_eq!(copies(&dir), 1);
    let uid = s.tabs()[0].uid;
    s.canvas(|c, cx| c.save_uid(uid, cx).detach());
    assert_eq!(s.row(), "[poster1]");
    assert_eq!(copies(&dir), 0);
}

#[gpui_kit::test]
fn a_file_saved_later_keeps_its_tab_and_the_line_says_which_is_which(cx: &mut TestAppContext) {
    let dir = Dir::new("recovered-newer");
    let poster = crashed(&dir, cx);
    let mut other = GraphDoc::new("poster");
    other.meta.description = "changed elsewhere".into();
    std::fs::write(&poster, other.to_json_pretty()).expect("written");
    let later = SystemTime::now() + Duration::from_secs(60);
    let file = std::fs::File::options().write(true).open(&poster);
    file.and_then(|f| f.set_modified(later)).expect("its time");
    let mut s = Session::start(&dir, cx);
    let row = s.row();
    assert!(row.starts_with("a0 poster0 sketch*1 b0 [draft*2]"), "{row}");
    assert!(row.contains("poster (recovered)*1"), "{row}");
    let line = s.line().expect("a line");
    let says = "poster.graft was saved later and stays as it is; the unsaved work is in “poster (recovered)”.";
    assert!(line.contains(says), "{line}");
}

#[cfg(unix)]
#[gpui_kit::test]
fn work_that_cannot_be_kept_is_said_in_the_window(cx: &mut TestAppContext) {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("unkept");
    let mut s = Session::start(&dir, cx);
    s.new_workflow("sketch");
    let recovery = dir.0.join("recovery");
    std::fs::create_dir_all(&recovery).expect("a folder");
    let mode = |m: u32| std::fs::set_permissions(&recovery, PermissionsExt::from_mode(m));
    mode(0o555).expect("rights");
    s.engine.write_recovery();
    s.cx.run_until_parked();
    let shown = s.cx.update(|_, cx| crate::snack::shown(cx));
    mode(0o755).expect("rights");
    if std::fs::read_dir(&recovery).is_ok_and(|mut r| r.next().is_some()) {
        return; // root writes anywhere
    }
    let (text, _) = shown.expect("a message");
    assert!(
        text.contains("sketch") && text.contains("unsaved"),
        "{text}"
    );
}
