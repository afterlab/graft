//! The workflow tabs through the real window: the preview, pins, closing several with one question, reopening,
//! back and forward, the switcher, dragging, renaming, and the tabs of the last session. Nothing of it changes a
//! document.

use gpui_kit::{
    Entity, ExternalPaths, FileDropEvent, Focusable as _, Modifiers, MouseButton, TestAppContext,
    VisualTestContext, point, px, size,
};
use graft_core::EngineEvent;
use graft_engine::{JobId, JobStatus, RunEvent};
use graft_graph::GraphDoc;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

use super::Shell;
use super::layout_tests::{Dir, open};
use crate::actions;
use crate::canvas::{CanvasView, CloseTabs, TabActivity, WorkflowInfo};

/// A workflow with one text node.
fn doc(title: &str) -> GraphDoc {
    let text = json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a"}}});
    serde_json::from_value(
        json!({"format": "graft.graph", "version": 1, "id": title, "meta": {"title": title},
        "nodes": {"n_text": text}, "layout": {"root": {"nodes": {"n_text": {"pos": [0, 0]}}}}}),
    )
    .expect("a document")
}

struct Tabs<'a> {
    shell: Entity<Shell>,
    canvas: Entity<CanvasView>,
    events: super::layout_tests::Events,
    cx: &'a mut VisualTestContext,
}

impl<'a> Tabs<'a> {
    fn new(dir: &Dir, cx: &'a mut TestAppContext) -> Self {
        let (shell, events, cx) = open(&dir.0, cx);
        cx.simulate_resize(size(px(1600.0), px(1000.0)));
        let canvas = shell.read_with(cx, |s, _| s.panels.graph().clone());
        Self {
            shell,
            canvas,
            events,
            cx,
        }
    }

    fn files(&mut self, dir: &Dir, names: &[&str]) -> Vec<PathBuf> {
        let paths: Vec<PathBuf> = names.iter().map(|n| file(dir, n)).collect();
        for path in &paths {
            let path = path.clone();
            self.act(move |s, w, cx| s.open_file(path, w, cx));
        }
        paths
    }

    fn act<R>(
        &mut self,
        f: impl FnOnce(&mut Shell, &mut gpui_kit::Window, &mut gpui_kit::Context<Shell>) -> R,
    ) -> R {
        let out = self.shell.update_in(self.cx, f);
        self.cx.run_until_parked();
        out
    }

    fn keys(&mut self, keys: &str) {
        self.cx.simulate_keystrokes(keys);
        self.cx.run_until_parked();
    }

    fn all(&mut self) -> Vec<WorkflowInfo> {
        self.canvas.read_with(self.cx, |c, _| c.workflows())
    }

    /// The row as it reads: the active tab in brackets, "*" unsaved, "^" pinned, "~" preview.
    fn row(&mut self) -> String {
        let tab = |t: WorkflowInfo| {
            let mark = |on: bool, m: &str| if on { m.to_owned() } else { String::new() };
            let text = format!(
                "{}{}{}{}",
                mark(t.pinned, "^"),
                mark(t.preview, "~"),
                t.title,
                mark(t.dirty, "*")
            );
            if t.active { format!("[{text}]") } else { text }
        };
        self.all()
            .into_iter()
            .map(tab)
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn uid(&mut self, title: &str) -> u64 {
        let tabs = self.all();
        tabs.iter().find(|t| t.title == title).expect(title).uid
    }

    fn go(&mut self, title: &str) {
        let uid = self.uid(title);
        self.act(|s, w, cx| s.show_workflow(uid, w, cx));
    }

    fn close(&mut self, which: CloseTabs, title: &str) {
        let uid = self.uid(title);
        self.act(|s, w, cx| s.close_workflows(which, Some(uid), w, cx));
    }

    fn preview(&mut self, path: &std::path::Path) {
        let path = path.to_path_buf();
        self.cx.dispatch_action(actions::PreviewWorkflow { path });
        self.cx.run_until_parked();
    }

    /// Types into the field of the card on screen.
    fn edit(&mut self) {
        self.canvas.update(self.cx, |_, cx| cx.notify());
        self.cx.run_until_parked();
        let there = self
            .canvas
            .update_in(self.cx, |v, window, cx| v.focus_a_field(window, cx));
        assert!(there, "a card with a field is on screen");
        self.cx.run_until_parked();
        self.cx.simulate_input("b");
        self.cx.run_until_parked();
    }

    fn asks(&mut self) -> bool {
        self.shell.read_with(self.cx, |s, _| s.unsaved.is_some())
    }

    fn canvas_has_the_keyboard(&mut self) -> bool {
        let focus = self.canvas.read_with(self.cx, |c, cx| c.focus_handle(cx));
        self.shell
            .update_in(self.cx, |_, window, _| focus.is_focused(window))
    }

    fn run(&mut self, event: RunEvent) {
        self.events
            .try_send(EngineEvent::Run { run: event })
            .expect("the window listens");
        self.cx.run_until_parked();
    }
}

fn file(dir: &Dir, name: &str) -> PathBuf {
    let path = dir.0.join(format!("{name}.graft"));
    std::fs::create_dir_all(path.parent().expect("a folder")).expect("a folder");
    let stem = path
        .file_stem()
        .expect("a name")
        .to_string_lossy()
        .into_owned();
    std::fs::write(&path, doc(&stem).to_json_pretty()).expect("written");
    graft_types::docfile::canonical(path)
}

#[gpui_kit::test]
fn one_preview_until_it_is_used(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-preview");
    let mut t = Tabs::new(&dir, cx);
    let [a, b, c, d] = ["a", "b", "c", "d"].map(|n| file(&dir, n));
    t.preview(&a);
    assert_eq!(
        t.row(),
        "[~a]",
        "it takes the place of the untouched blank workflow"
    );
    t.preview(&b);
    assert_eq!(t.row(), "[~b]", "the next one replaces it");
    let before = std::fs::read(&b).expect("a file");
    t.edit();
    assert_eq!(t.row(), "[b*]", "an edit keeps it");
    t.preview(&c);
    assert_eq!(t.row(), "b* [~c]");
    // Opening it for good (the second click) keeps it.
    t.act(|s, w, cx| s.open_file(c.clone(), w, cx));
    t.preview(&d);
    assert_eq!(t.row(), "b* c [~d]");
    t.preview(&b);
    assert_eq!(
        t.row(),
        "[b*] c ~d",
        "an open file comes on screen in its own tab"
    );
    assert_eq!(
        std::fs::read(&b).expect("a file"),
        before,
        "nothing was written"
    );
}

#[gpui_kit::test]
fn text_typed_in_a_preview_is_kept_even_before_it_is_read(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-typed");
    let mut t = Tabs::new(&dir, cx);
    let [a, b] = ["a", "b"].map(|n| file(&dir, n));
    t.preview(&a);
    t.canvas.update(t.cx, |_, cx| cx.notify());
    t.cx.run_until_parked();
    // The text and the next click arrive before a frame was drawn.
    let shell = t.shell.clone();
    t.canvas.update_in(t.cx, |v, window, cx| {
        assert!(v.focus_a_field(window, cx));
        v.type_for_test("typed", window, cx);
    });
    shell.update_in(t.cx, |s, _, cx| {
        s.graph_do(cx, |c, cx| c.preview_workflow_path(b.clone(), cx))
    });
    t.cx.run_until_parked();
    assert_eq!(t.row(), "a* [~b]");
    t.go("a");
    let doc = t.canvas.read_with(t.cx, |c, _| c.active_graph());
    assert!(
        doc.to_json_pretty().contains("typed"),
        "{}",
        doc.to_json_pretty()
    );
}

#[gpui_kit::test]
fn a_template_previews_and_the_second_click_keeps_that_tab(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-template");
    let mut t = Tabs::new(&dir, cx);
    let click = |name: &str, preview| actions::OpenTemplate {
        graph: Arc::new(doc(name)),
        name: name.into(),
        preview,
    };
    t.cx.dispatch_action(click("one", true));
    t.cx.dispatch_action(click("two", true));
    t.cx.run_until_parked();
    assert_eq!(t.row(), "[~two]");
    t.cx.dispatch_action(click("two", false));
    t.cx.run_until_parked();
    assert_eq!(t.row(), "[two]");
    // The setting turns the single click off; opening still works.
    t.canvas.update(t.cx, |c, cx| {
        let mut settings = c.canvas_settings();
        settings.preview_tabs = false;
        c.set_canvas_settings(settings, cx).unwrap();
    });
    t.cx.dispatch_action(click("three", true));
    t.cx.run_until_parked();
    assert_eq!(t.row(), "[two]");
    t.cx.dispatch_action(click("three", false));
    t.cx.run_until_parked();
    assert_eq!(t.row(), "two [three]");
}

#[gpui_kit::test]
fn running_a_preview_keeps_it_and_its_tab_shows_the_run(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-run");
    let mut t = Tabs::new(&dir, cx);
    let [a, b] = ["a", "b"].map(|n| file(&dir, n));
    t.preview(&a);
    let uid = t.uid("a");
    t.canvas.update(t.cx, |c, _| c.begin_run(1));
    t.preview(&b);
    assert_eq!(t.row(), "a [~b]");
    let activity = |t: &mut Tabs| t.all().into_iter().find(|w| w.uid == uid).unwrap().activity;
    assert_eq!(activity(&mut t), TabActivity::Queued);
    let job = JobId("job".into());
    t.run(RunEvent::JobQueued {
        job: job.clone(),
        batch: None,
    });
    t.run(RunEvent::JobStarted { job: job.clone() });
    assert_eq!(activity(&mut t), TabActivity::Running);
    t.run(RunEvent::JobFinished {
        job,
        status: JobStatus::Failed,
        outputs: Vec::new(),
        error: None,
    });
    assert_eq!(
        activity(&mut t),
        TabActivity::Failed,
        "until it is looked at"
    );
    t.go("a");
    assert_eq!(activity(&mut t), TabActivity::Idle);
}

/// Closing a workflow leaves its runs alone; only the runs that were not queued yet do not come, and that is said.
#[gpui_kit::test]
fn run_until_cancelled_ends_with_its_tab(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-until");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b"]);
    let uid = t.uid("a");
    t.act(|s, _, _| s.until = Some(crate::batch::Until::of(uid)));
    t.close(CloseTabs::This, "b");
    assert!(t.shell.read_with(t.cx, |s, _| s.until.is_some()));
    t.files(&dir, &["b"]);
    t.close(CloseTabs::This, "a");
    assert!(t.shell.read_with(t.cx, |s, _| s.until.is_none()));
    let said = t.canvas.read_with(t.cx, |c, _| c.notice_for_test());
    assert!(said.is_some_and(|s| s.contains("Run Until Stopped ends")));
}

#[gpui_kit::test]
fn several_close_after_one_question_and_pinned_ones_stay(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-close");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b", "c", "d", "e"]);
    for name in ["b", "d"] {
        t.go(name);
        t.edit();
    }
    let pin = t.uid("e");
    t.act(|s, w, cx| s.pin_workflow(pin, w, cx));
    assert_eq!(t.row(), "^e a b* c [d*]");

    t.close(CloseTabs::Others, "c");
    assert!(t.asks());
    let titles = t
        .shell
        .read_with(t.cx, |s, _| s.unsaved.as_ref().unwrap().titles().to_vec());
    assert_eq!(titles, ["b", "d"], "one question for both");
    assert_eq!(t.row(), "^e a b* c [d*]", "nothing closed yet");
    t.keys("escape");
    assert!(!t.asks());
    assert_eq!(t.row(), "^e a b* c [d*]", "Cancel keeps all of them");
    assert!(t.canvas_has_the_keyboard());

    t.close(CloseTabs::Saved, "c");
    assert_eq!(t.row(), "^e b* [d*]", "saved ones close without a question");
    t.close(CloseTabs::Right, "b");
    assert!(t.asks());
    t.act(|s, w, cx| s.unsaved_discard(w, cx));
    assert_eq!(t.row(), "^e [b*]", "the one used before it comes on screen");
    assert!(t.canvas_has_the_keyboard());
    t.close(CloseTabs::All, "b");
    t.act(|s, w, cx| s.unsaved_discard(w, cx));
    assert_eq!(t.row(), "[^e]");
    // Close alone is about the tab itself, pinned or not; the last one leaves a blank workflow.
    t.keys("ctrl-w");
    assert_eq!(t.row(), "[Untitled]");
}

#[gpui_kit::test]
fn quitting_asks_about_text_that_was_just_typed(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-quit");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a"]);
    t.canvas.update(t.cx, |_, cx| cx.notify());
    t.cx.run_until_parked();
    t.canvas.update_in(t.cx, |v, window, cx| {
        assert!(v.focus_a_field(window, cx));
        v.type_for_test("typed", window, cx);
    });
    let closes = t
        .shell
        .update_in(t.cx, |s, w, cx| s.window_should_close(w, cx));
    assert!(!closes);
    assert!(t.asks());
}

#[gpui_kit::test]
fn a_closed_tab_comes_back_where_it_was(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-reopen");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b", "c"]);
    let pin = t.uid("a");
    t.act(|s, w, cx| s.pin_workflow(pin, w, cx));
    t.go("b");
    t.go("a");
    t.keys("ctrl-w");
    assert_eq!(t.row(), "[b] c", "the last used one comes on screen");
    t.close(CloseTabs::This, "b");
    assert_eq!(t.row(), "[c]");
    t.keys("ctrl-shift-t");
    assert_eq!(t.row(), "[b] c");
    t.keys("ctrl-shift-t");
    assert_eq!(t.row(), "[^a] b c");
    // One that never had a file comes back with its work, still unsaved.
    t.act(|s, _, cx| s.graph_do(cx, |c, cx| c.open_workflow(doc("loose"), None, cx)));
    t.edit();
    t.keys("ctrl-w");
    t.act(|s, w, cx| s.unsaved_discard(w, cx));
    assert_eq!(t.row(), "[^a] b c");
    t.keys("ctrl-shift-t");
    assert_eq!(t.row(), "^a b c [loose*]");
    // All of them in one go come back in their order.
    t.close(CloseTabs::Others, "a");
    t.act(|s, w, cx| s.unsaved_discard(w, cx));
    assert_eq!(t.row(), "[^a]");
    t.keys("ctrl-shift-t ctrl-shift-t ctrl-shift-t");
    assert_eq!(t.row(), "^a [b] c loose*");
}

#[gpui_kit::test]
fn back_forward_and_the_switcher(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-visits");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b", "c"]);
    t.go("a");
    assert_eq!(t.row(), "[a] b c");
    t.keys("ctrl-alt--");
    assert_eq!(t.row(), "a b [c]");
    t.keys("ctrl-alt--");
    assert_eq!(t.row(), "a [b] c");
    t.keys("ctrl-alt-_ ctrl-alt-_");
    assert_eq!(t.row(), "[a] b c");
    t.keys("ctrl-pagedown");
    assert_eq!(t.row(), "a [b] c");
    t.keys("alt-3");
    assert_eq!(t.row(), "a b [c]");
    t.keys("alt-9");
    assert_eq!(t.row(), "a b [c]", "there is no ninth tab");

    // Ctrl held: Tab once is the workflow used before, and letting go takes it.
    let ctrl = Modifiers {
        control: true,
        ..Modifiers::default()
    };
    t.cx.simulate_modifiers_change(ctrl);
    t.keys("ctrl-tab");
    assert_eq!(t.row(), "a b [c]", "nothing changes while the list is open");
    t.cx.simulate_modifiers_change(Modifiers::default());
    t.cx.run_until_parked();
    assert_eq!(t.row(), "a [b] c");
    assert!(t.canvas_has_the_keyboard());
    t.cx.simulate_modifiers_change(ctrl);
    t.keys("ctrl-tab ctrl-tab");
    t.cx.simulate_modifiers_change(Modifiers::default());
    t.cx.run_until_parked();
    assert_eq!(t.row(), "[a] b c", "two steps: the one used before that");
    // Escape stays where it was.
    t.cx.simulate_modifiers_change(ctrl);
    t.keys("ctrl-shift-tab escape");
    t.cx.simulate_modifiers_change(Modifiers::default());
    t.cx.run_until_parked();
    assert_eq!(t.row(), "[a] b c");
    assert!(t.canvas_has_the_keyboard());
}

/// More tabs than fit: the one the keys are at is always in view.
#[gpui_kit::test]
fn a_long_switcher_follows_the_keys(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-long");
    let mut t = Tabs::new(&dir, cx);
    let names: Vec<String> = (0..40).map(|i| format!("w{i}")).collect();
    t.files(&dir, &names.iter().map(String::as_str).collect::<Vec<_>>());
    t.cx.simulate_resize(size(px(1000.0), px(700.0)));
    t.cx.simulate_modifiers_change(Modifiers {
        control: true,
        ..Modifiers::default()
    });
    t.keys("ctrl-shift-tab");
    t.act(|_, _, cx| cx.notify());
    let last = t.cx.debug_bounds("switcher-39").expect("the last row");
    assert!(last.bottom() <= px(700.0), "{last:?}");
}

#[gpui_kit::test]
fn back_reads_a_replaced_preview_again(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-back-preview");
    let mut t = Tabs::new(&dir, cx);
    let [a, b, c] = ["a", "b", "c"].map(|n| file(&dir, n));
    for path in [&a, &b, &c] {
        t.preview(path);
    }
    t.keys("ctrl-alt--");
    assert_eq!(t.row(), "[~b]");
    t.keys("ctrl-alt--");
    assert_eq!(t.row(), "[~a]");
    t.keys("ctrl-alt-_ ctrl-alt-_");
    assert_eq!(t.row(), "[~c]");
}

#[gpui_kit::test]
fn the_tabs_of_the_last_session_come_back_untouched(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-session");
    let mut names = Vec::new();
    {
        let mut t = Tabs::new(&dir, cx);
        assert_eq!(
            t.act(|s, _, cx| s.restore_tabs(cx)),
            0,
            "a first start has none"
        );
        let paths = t.files(&dir, &["a", "b", "c", "x/a", "gone"]);
        names.extend(paths);
        let pin = t.uid("c");
        t.act(|s, w, cx| s.pin_workflow(pin, w, cx));
        let d = file(&dir, "d");
        t.preview(&d);
        t.go("b");
        t.act(|s, _, cx| s.graph_do(cx, |c, cx| c.open_workflow(doc("loose"), None, cx)));
        t.act(|s, _, cx| s.write_tabs(cx));
        names.push(d);
    }
    std::fs::remove_file(&names[4]).expect("the test's own file");
    names.remove(4);
    let before: Vec<Vec<u8>> = names
        .iter()
        .map(|p| std::fs::read(p).expect("a file"))
        .collect();

    let mut t = Tabs::new(&dir, cx);
    assert_eq!(t.act(|s, _, cx| s.restore_tabs(cx)), 5);
    assert_eq!(
        t.row(),
        "^c a [b] a ~d",
        "the loose one had no file, one file is gone"
    );
    let folders: Vec<Option<String>> = t.all().into_iter().map(|w| w.folder).collect();
    assert_eq!(
        folders[3].as_deref(),
        Some("x"),
        "two of one name show their folder"
    );
    assert!(folders[1].is_some() && folders[0].is_none());
    // Closing goes on by last use.
    t.keys("ctrl-w");
    assert_eq!(t.row(), "^c a a [~d]");
    t.go("c");
    let after: Vec<Vec<u8>> = names
        .iter()
        .map(|p| std::fs::read(p).expect("a file"))
        .collect();
    assert_eq!(before, after, "no file was written");
    assert!(t.all().iter().all(|w| !w.dirty), "and none is unsaved");
}

#[gpui_kit::test]
fn renaming_moves_the_file_and_keeps_the_work(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-rename");
    let mut t = Tabs::new(&dir, cx);
    let paths = t.files(&dir, &["a", "b"]);
    t.edit();
    let uid = t.uid("b");
    let before = std::fs::read(&paths[1]).expect("a file");
    let rename = |t: &mut Tabs, name: &str| {
        let name = name.to_owned();
        t.canvas
            .update(t.cx, |c, cx| c.rename_workflow(uid, &name, cx))
    };
    assert!(rename(&mut t, "a").is_err(), "another file has that name");
    assert!(rename(&mut t, "no/way").is_err());
    rename(&mut t, " final 2 ").expect("renamed");
    assert_eq!(t.row(), "a [final 2*]", "unsaved changes stay unsaved");
    let new = paths[1].with_file_name("final 2.graft");
    assert!(!paths[1].exists());
    assert_eq!(std::fs::read(&new).expect("the renamed file"), before);
    // Through the field in the tab: the whole name is selected, Enter takes the new one.
    t.cx.dispatch_action(actions::RenameWorkflow);
    t.cx.run_until_parked();
    t.cx.simulate_input("poster");
    t.keys("enter");
    assert_eq!(t.row(), "a [poster*]");
    assert!(t.canvas_has_the_keyboard());
    t.cx.dispatch_action(actions::RenameWorkflow);
    t.cx.run_until_parked();
    t.cx.simulate_input("other");
    t.keys("escape");
    assert_eq!(t.row(), "a [poster*]", "Escape keeps the name");
}

#[gpui_kit::test]
fn a_duplicate_is_a_workflow_of_its_own_that_asks_before_it_goes(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-duplicate");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b"]);
    t.go("a");
    let id = t.canvas.read_with(t.cx, |c, _| c.active_graph().id.clone());
    t.cx.dispatch_action(actions::DuplicateWorkflow);
    t.cx.run_until_parked();
    assert_eq!(t.row(), "a [a copy*] b");
    let copy = t.canvas.read_with(t.cx, |c, _| {
        (c.active_graph().id.clone(), c.current_file().0)
    });
    assert_ne!(copy.0, id);
    assert_eq!(copy.1, None, "nothing was written");
    t.keys("ctrl-w");
    assert!(t.asks());
}

#[gpui_kit::test]
fn dragging_moves_pins_and_keeps_tabs(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-drag");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b", "c"]);
    let d = file(&dir, "d");
    t.preview(&d);
    let pin = t.uid("a");
    t.act(|s, w, cx| s.pin_workflow(pin, w, cx));
    assert_eq!(t.row(), "^a b c [~d]");
    // Clicks and drags with the pointer, at the places the tabs were drawn at.
    let place = |t: &mut Tabs, title: &str| {
        let uid = t.uid(title);
        let workspace = t.shell.read_with(t.cx, |s, _| s.panels.workspace().clone());
        workspace.read_with(t.cx, |w, _| w.tab_place(uid).expect("drawn"))
    };
    let drag = |t: &mut Tabs, title: &str, to: gpui_kit::Point<gpui_kit::Pixels>| {
        let from = place(t, title).center();
        t.cx.simulate_mouse_down(from, MouseButton::Left, Modifiers::default());
        for at in [from + point(px(12.0), px(0.0)), to, to] {
            t.cx.simulate_mouse_move(at, MouseButton::Left, Modifiers::default());
        }
        t.cx.simulate_mouse_up(to, MouseButton::Left, Modifiers::default());
        t.cx.run_until_parked();
    };
    let before_c = place(&mut t, "c").left() + px(4.0);
    let y = place(&mut t, "c").center().y;
    drag(&mut t, "d", point(before_c, y));
    assert_eq!(
        t.row(),
        "^a b [d] c",
        "it lands where the line was, and is no preview any more"
    );
    let first = place(&mut t, "a").left() + px(4.0);
    drag(&mut t, "c", point(first, y));
    assert_eq!(t.row(), "^c ^a b [d]", "among the pinned ones it is pinned");
    let last = place(&mut t, "d").right() + px(40.0);
    drag(&mut t, "a", point(last, y));
    assert_eq!(t.row(), "^c b [d] a", "past them it is not");
    assert!(t.canvas_has_the_keyboard());
    // A click shows a tab; the middle button closes one.
    let b = place(&mut t, "b").center();
    t.cx.simulate_click(b, Modifiers::default());
    t.cx.run_until_parked();
    assert_eq!(t.row(), "^c [b] d a");
    let a = place(&mut t, "a").center();
    t.cx.simulate_mouse_down(a, MouseButton::Middle, Modifiers::default());
    t.cx.simulate_mouse_up(a, MouseButton::Middle, Modifiers::default());
    t.cx.run_until_parked();
    assert_eq!(t.row(), "^c [b] d");
}

#[gpui_kit::test]
fn the_row_works_from_the_keyboard(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-keys");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b", "c"]);
    let workspace = t.shell.read_with(t.cx, |s, _| s.panels.workspace().clone());
    let into_the_row = |t: &mut Tabs| {
        workspace.update_in(t.cx, |w, window, cx| w.focus_tabs(window, cx));
        t.cx.run_until_parked();
    };
    into_the_row(&mut t);
    t.keys("left left");
    assert_eq!(t.row(), "a b [c]", "the arrows only point");
    t.keys("enter");
    assert_eq!(t.row(), "[a] b c");
    assert!(t.canvas_has_the_keyboard());
    into_the_row(&mut t);
    t.keys("end menu escape");
    t.keys("enter");
    assert_eq!(
        t.row(),
        "a b [c]",
        "Escape in the menu goes back to the row"
    );
    into_the_row(&mut t);
    t.keys("home delete");
    assert_eq!(t.row(), "b [c]");
    // A press of the pointer does not bring the keyboard there: Delete is the canvas' then.
    let uid = t.uid("b");
    let b = workspace.read_with(t.cx, |w, _| w.tab_place(uid).expect("drawn"));
    t.cx.simulate_click(b.center(), Modifiers::default());
    t.cx.run_until_parked();
    t.keys("delete");
    assert_eq!(t.row(), "[b] c");
}

#[gpui_kit::test]
fn a_file_dropped_on_the_row_opens_where_it_was_dropped(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-drop");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "b"]);
    let c = file(&dir, "c");
    let uid = t.uid("b");
    let workspace = t.shell.read_with(t.cx, |s, _| s.panels.workspace().clone());
    let b = workspace.read_with(t.cx, |w, _| w.tab_place(uid).expect("drawn"));
    let position = point(b.left() + px(4.0), b.center().y);
    t.cx.simulate_event(FileDropEvent::Entered {
        position,
        paths: ExternalPaths(vec![c].into()),
    });
    t.cx.simulate_event(FileDropEvent::Pending { position });
    t.cx.simulate_event(FileDropEvent::Submit { position });
    t.cx.run_until_parked();
    assert_eq!(t.row(), "a [c] b");
}

/// After a key press nothing is under the pointer for the toolkit until the mouse moves; files dragged in from
/// the file manager are dropped all the same.
#[gpui_kit::test]
fn a_file_dropped_after_a_key_press_opens(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-drop-key");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a"]);
    let b = file(&dir, "b");
    let position = point(px(800.0), px(500.0));
    t.keys("shift-f");
    t.cx.simulate_event(FileDropEvent::Entered {
        position,
        paths: ExternalPaths(vec![b].into()),
    });
    t.cx.simulate_event(FileDropEvent::Pending { position });
    t.cx.simulate_event(FileDropEvent::Submit { position });
    t.cx.run_until_parked();
    assert_eq!(t.row(), "a [b]");
}

#[gpui_kit::test]
fn escape_closes_a_help_page(cx: &mut TestAppContext) {
    use crate::help;
    let dir = Dir::new("help-page");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a"]);
    let page = help::Page::Embedded("Reads a picture.");
    let shown =
        t.cx.update(|_, cx| help::show_page("Load Image", &page, cx));
    assert_eq!(shown, Ok(()));
    t.cx.run_until_parked();
    assert!(t.cx.update(|_, cx| help::is_open(cx)));
    t.keys("escape");
    assert!(!t.cx.update(|_, cx| help::is_open(cx)));
}

#[gpui_kit::test]
fn the_active_tab_is_always_in_view(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-many");
    let mut t = Tabs::new(&dir, cx);
    t.cx.simulate_resize(size(px(1000.0), px(700.0)));
    let names: Vec<String> = (0..24)
        .map(|i| format!("A workflow with a name {i}"))
        .collect();
    t.files(&dir, &names.iter().map(String::as_str).collect::<Vec<_>>());
    let in_view = |t: &mut Tabs, title: &str| {
        t.canvas.update(t.cx, |_, cx| cx.notify());
        t.cx.run_until_parked();
        let uid = t.uid(title);
        let workspace = t.shell.read_with(t.cx, |s, _| s.panels.workspace().clone());
        workspace.read_with(t.cx, |w, _| {
            let (tab, view) = (w.tab_place(uid).expect("drawn"), w.tab_view());
            tab.left() >= view.left() - px(1.0) && tab.right() <= view.right() + px(1.0)
        })
    };
    assert!(in_view(&mut t, &names[23]));
    assert!(!in_view(&mut t, &names[0]), "they do not all fit");
    t.keys("alt-1");
    assert!(in_view(&mut t, &names[0]));
    t.keys("ctrl-pageup");
    assert!(in_view(&mut t, &names[23]), "around the end of the row");
}

/// A workflow file whose graph title is not its file name.
fn titled_file(dir: &Dir, name: &str, title: &str) -> PathBuf {
    let path = dir.0.join(format!("{name}.graft"));
    std::fs::write(&path, doc(title).to_json_pretty()).expect("written");
    graft_types::docfile::canonical(path)
}

#[gpui_kit::test]
fn an_example_goes_by_its_title_and_your_file_by_its_file_name(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-names");
    let mut t = Tabs::new(&dir, cx);
    let examples = crate::start::templates::examples_dir().expect("the examples folder");
    let example = examples.join("sdxl-basic.graft");
    let shipped: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&example).expect("an example"))
            .expect("json");
    let title = shipped["meta"]["title"]
        .as_str()
        .expect("a title")
        .to_owned();
    assert!(
        !title.is_empty() && title != "sdxl-basic",
        "the example has a title of its own"
    );
    let before = std::fs::read(&example).expect("a file");
    let mine = titled_file(&dir, "poster", "Something else");
    t.act(|s, w, cx| s.open_file(example.clone(), w, cx));
    t.act(|s, w, cx| s.open_file(mine.clone(), w, cx));
    let names: Vec<(String, bool)> = t.all().into_iter().map(|w| (w.title, w.dirty)).collect();
    assert_eq!(
        names,
        [(title.clone(), false), ("poster".to_owned(), false)],
        "the example under its title, your file under its file name; opening marks nothing unsaved"
    );
    // The recent list, the start screen and the tab list read the same name.
    let recent = |path: &std::path::Path, graph_title: &str| {
        crate::start::templates::display_name(
            Some(path),
            graph_title,
            crate::start::templates::is_shipped(path),
        )
    };
    assert_eq!(recent(&example, &title), title);
    assert_eq!(recent(&mine, "Something else"), "poster");
    // A shipped file is not renamed from a tab.
    let uid = t.uid(&title);
    let said = t
        .canvas
        .update(t.cx, |c, cx| c.rename_workflow(uid, "mine", cx));
    assert!(said.is_err(), "the example keeps its file");
    assert!(example.is_file() && !examples.join("mine.graft").exists());
    assert_eq!(
        std::fs::read(&example).expect("a file"),
        before,
        "nothing was written"
    );
}

#[gpui_kit::test]
fn the_tab_menu_opens_below_the_row_and_its_file_commands_work(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-menu");
    let mut t = Tabs::new(&dir, cx);
    let paths = t.files(&dir, &["a", "b", "c"]);
    let uid = t.uid("b");
    let workspace = t.shell.read_with(t.cx, |s, _| s.panels.workspace().clone());
    let tab = workspace.read_with(t.cx, |w, _| w.tab_place(uid).expect("drawn"));
    let at = tab.center();
    t.cx.simulate_mouse_down(at, MouseButton::Right, Modifiers::default());
    t.cx.run_until_parked();
    let menu =
        t.cx.update(|_, cx| crate::popup::open_rect(cx))
            .expect("a menu is open");
    assert!(
        menu.top() >= tab.bottom(),
        "the menu starts at {:?}, under the row that ends at {:?}",
        menu.top(),
        tab.bottom()
    );
    // Copy Path puts the file's path on the clipboard and says nothing.
    assert!(t.cx.update(|w, cx| crate::popup::press("Copy Path", w, cx)));
    t.cx.run_until_parked();
    let copied =
        t.cx.update(|_, cx| cx.read_from_clipboard().and_then(|c| c.text()));
    assert_eq!(copied, Some(paths[1].display().to_string()));
    // Show in Folder is there for a saved workflow (the test platform has no file manager to hand it to).
    assert_eq!(t.canvas.read_with(t.cx, |c, _| c.notice_text()), None);
    assert!(t.all().iter().all(|w| !w.dirty), "nothing became unsaved");
}

#[gpui_kit::test]
fn a_double_click_on_a_preview_tab_keeps_it_open_untouched(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-double");
    let mut t = Tabs::new(&dir, cx);
    let a = file(&dir, "a");
    let before = std::fs::read(&a).expect("a file");
    t.preview(&a);
    assert_eq!(t.row(), "[~a]");
    let uid = t.uid("a");
    let workspace = t.shell.read_with(t.cx, |s, _| s.panels.workspace().clone());
    let at = workspace
        .read_with(t.cx, |w, _| w.tab_place(uid).expect("drawn"))
        .center();
    t.cx.simulate_event(gpui_kit::MouseDownEvent {
        position: at,
        modifiers: Modifiers::default(),
        button: MouseButton::Left,
        click_count: 2,
        first_mouse: false,
    });
    t.cx.simulate_event(gpui_kit::MouseUpEvent {
        position: at,
        modifiers: Modifiers::default(),
        button: MouseButton::Left,
        click_count: 2,
    });
    t.cx.run_until_parked();
    assert_eq!(t.row(), "[a]", "it stays open and is no preview any more");
    t.preview(&file(&dir, "b"));
    assert_eq!(t.row(), "a [~b]", "the next preview opens beside it");
    assert_eq!(
        std::fs::read(&a).expect("a file"),
        before,
        "nothing was written"
    );
}

#[gpui_kit::test]
fn tabs_follow_moved_files_with_their_unsaved_work(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-moved");
    let mut t = Tabs::new(&dir, cx);
    let root = graft_types::docfile::canonical(&dir.0);
    let paths = t.files(&dir, &["shots/a", "shots/b", "c"]);
    t.go("a");
    t.edit();
    let to = root.join("client");
    let from = paths[0].parent().expect("a folder").to_path_buf();
    let moved = t.canvas.update(t.cx, |c, cx| c.move_files(&from, &to, cx));
    t.cx.run_until_parked();
    assert_eq!(moved, Ok(()));
    assert_eq!(t.row(), "[a*] b c", "unsaved work stays unsaved");
    let files: Vec<_> = t.all().into_iter().filter_map(|w| w.path).collect();
    assert_eq!(
        files,
        [to.join("a.graft"), to.join("b.graft"), paths[2].clone()]
    );
    // The recent list too, and the name of a file that is there is refused.
    let recent = crate::start::RecentStore::in_dir(&dir.0.join("ui")).load();
    assert!(
        recent.iter().any(|r| r.path == to.join("a.graft")),
        "{recent:?}"
    );
    let taken = t.canvas.update(t.cx, |c, cx| {
        c.move_files(&to.join("a.graft"), &to.join("b.graft"), cx)
    });
    assert!(taken.is_err_and(|e| e.contains("is there already")));
    let inside = t
        .canvas
        .update(t.cx, |c, cx| c.move_files(&to, &to.join("in"), cx));
    assert!(inside.is_err() && to.is_dir());
    // Thrown away: the saved one closes, the one with unsaved work stays.
    std::fs::remove_dir_all(&to).expect("removed");
    t.canvas.update(t.cx, |c, cx| c.files_trashed(&to, cx));
    t.cx.run_until_parked();
    assert_eq!(t.row(), "[a*] c");
    // Saving it brings its folder back.
    let uid = t.uid("a");
    let saved = t.canvas.update(t.cx, |c, cx| c.save_uid(uid, cx));
    t.cx.run_until_parked();
    drop(saved);
    assert!(to.join("a.graft").is_file());
    assert_eq!(t.row(), "[a] c");
}

#[gpui_kit::test]
fn a_moved_workflow_finds_its_input_files(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-inputs");
    let mut t = Tabs::new(&dir, cx);
    let root = graft_types::docfile::canonical(&dir.0);
    let flow = |name: &str, bank: &str| {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("made");
        let node = json!({"type": "graft.std@1.0/RandomChoice", "inputs": {"bank_file": {"value": {"path": bank}}}});
        let doc: GraphDoc =
            serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": name,
            "meta": {"title": name}, "nodes": {"n_pick": node}}))
            .expect("a document");
        std::fs::write(&path, doc.to_json_pretty()).expect("written");
        path
    };
    let bank = |path: &std::path::Path| {
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("a file")).expect("json");
        doc["nodes"]["n_pick"]["inputs"]["bank_file"]["value"]["path"]
            .as_str()
            .expect("a path")
            .to_owned()
    };
    for (name, words) in [("set/words.txt", "a"), ("outside.txt", "b")] {
        std::fs::create_dir_all(root.join("set")).expect("made");
        std::fs::write(root.join(name), words).expect("written");
    }
    let (near, far) = (
        flow("set/near.graft", "words.txt"),
        flow("set/far.graft", "../outside.txt"),
    );
    t.act(|s, w, cx| s.open_file(near.clone(), w, cx));
    let go = |t: &mut Tabs, from: &std::path::Path, to: &std::path::Path| {
        let done = t.canvas.update(t.cx, |c, cx| c.move_files(from, to, cx));
        t.cx.run_until_parked();
        assert_eq!(done, Ok(()));
    };
    // A folder takes what is in it along; what is outside is named in full where the way to it changed.
    std::fs::create_dir(root.join("deep")).expect("made");
    let set = root.join("deep").join("set");
    go(&mut t, &root.join("set"), &set);
    assert_eq!(bank(&set.join("near.graft")), "words.txt");
    assert_eq!(
        bank(&set.join("far.graft")),
        root.join("outside.txt").display().to_string()
    );
    assert!(!far.exists());
    // One workflow on its own leaves the file behind.
    go(&mut t, &set.join("near.graft"), &root.join("near.graft"));
    let full = set.join("words.txt").display().to_string();
    assert_eq!(bank(&root.join("near.graft")), full);
    let open = t
        .canvas
        .read_with(t.cx, |c, _| c.active_graph())
        .to_json_pretty();
    assert!(
        open.contains(&serde_json::to_string(&full).expect("json")),
        "{open}"
    );
    assert_eq!(t.row(), "[near]", "and it is still saved");
}

#[gpui_kit::test]
fn looking_through_the_tree_leaves_the_keyboard_there(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-tree");
    let mut t = Tabs::new(&dir, cx);
    let a = graft_types::docfile::canonical(&file(&dir, "a"));
    t.act(|s, w, cx| s.show_panel(crate::panels::PanelKind::Workflows, w, cx));
    let panel = t.shell.read_with(t.cx, |s, _| s.panels.workflows().clone());
    let (ui, own) = (
        dir.0.join("ui"),
        a.parent().expect("a folder").to_path_buf(),
    );
    panel.update(t.cx, |p, cx| p.stand_in(ui, own, cx));
    let tree = t
        .shell
        .read_with(t.cx, |s, cx| s.panels.workflows().read(cx).focus_handle(cx));
    let focus = tree.clone();
    t.act(move |_, w, cx| w.focus(&focus, cx));
    t.preview(&a);
    assert_eq!(t.row(), "[~a]");
    assert!(t.act(move |_, w, _| tree.is_focused(w)));
    // Naming it there, and the keys after it.
    t.keys("f2");
    assert!(
        panel.read_with(t.cx, |p, _| p.renaming()),
        "F2 opens the name field"
    );
    t.cx.simulate_input("poster");
    t.keys("enter");
    assert_eq!(t.row(), "[~poster]");
    assert!(panel.update_in(t.cx, |p, w, cx| p.focus_handle(cx).is_focused(w)));
    let a = a.with_file_name("poster.graft");
    t.act(|s, w, cx| s.open_file(a, w, cx));
    assert!(t.canvas_has_the_keyboard(), "opening it goes to the canvas");
}

#[gpui_kit::test]
fn find_lists_the_frames_too(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-find");
    let mut t = Tabs::new(&dir, cx);
    let mut graph = serde_json::to_value(doc("a")).expect("json");
    graph["layout"]["root"]["frames"] =
        json!({"f_one": {"title": "Upscale", "rect": [-40, -80, 400, 300], "color": "label1"}});
    let graph: GraphDoc = serde_json::from_value(graph).expect("a document");
    t.act(|s, _, cx| s.graph_do(cx, |c, cx| c.open_workflow(graph, None, cx)));
    t.keys("ctrl-f");
    t.cx.simulate_input("upsc");
    t.cx.run_until_parked();
    t.canvas.update(t.cx, |_, cx| cx.notify());
    t.cx.run_until_parked();
    t.keys("enter");
    assert_eq!(t.canvas.read_with(t.cx, |c, _| c.frames_selected()), 1);
}

/// Where the tab of `uid`, its icon's place and the place of its last mark were drawn.
fn places(t: &mut Tabs, uid: u64) -> [gpui_kit::Bounds<gpui_kit::Pixels>; 3] {
    let workspace = t.shell.read_with(t.cx, |s, _| s.panels.workspace().clone());
    // Kept views draw nothing again by themselves: all of them do now.
    t.cx.update(|window, _| window.refresh());
    t.cx.run_until_parked();
    let tab = workspace.read_with(t.cx, |w, _| w.tab_place(uid).expect("drawn"));
    let mut part = |name: &str| {
        let selector: &'static str = format!("{name} {uid}").leak();
        t.cx.debug_bounds(selector).expect(selector)
    };
    [tab, part("tab-icon"), part("tab-end")]
}

#[gpui_kit::test]
fn a_tab_is_as_wide_and_as_even_in_every_state(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-even");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a", "a_name_far_too_long_for_one_tab_of_the_row"]);
    t.go("a");
    let uid = t.uid("a");
    let long = t.uid("a_name_far_too_long_for_one_tab_of_the_row");
    let first = places(&mut t, uid);
    let even = |[tab, icon, end]: [gpui_kit::Bounds<gpui_kit::Pixels>; 3], state: &str| {
        assert_eq!(
            icon.left() - tab.left(),
            tab.right() - end.right(),
            "{state}"
        );
        assert_eq!(icon.size, end.size, "{state}");
    };
    let same = |t: &mut Tabs, state: &str| {
        let now = places(t, uid);
        assert_eq!(now.map(|b| b.size), first.map(|b| b.size), "{state}");
        assert_eq!(
            now.map(|b| b.left() - now[0].left()),
            first.map(|b| b.left() - first[0].left()),
            "{state}"
        );
        even(now, state);
    };
    even(first, "idle, active");
    even(places(&mut t, long), "a long name, not active");
    t.edit();
    same(&mut t, "unsaved");
    t.cx.simulate_mouse_move(first[0].center(), None, Modifiers::default());
    t.cx.run_until_parked();
    same(&mut t, "under the pointer");
    t.canvas.update(t.cx, |c, _| c.begin_run(1));
    t.canvas.update(t.cx, |_, cx| cx.notify());
    t.cx.run_until_parked();
    same(&mut t, "waiting");
    let job = JobId("job".into());
    t.run(RunEvent::JobQueued {
        job: job.clone(),
        batch: None,
    });
    t.run(RunEvent::JobStarted { job: job.clone() });
    same(&mut t, "running");
    t.go("a_name_far_too_long_for_one_tab_of_the_row");
    t.run(RunEvent::JobFinished {
        job,
        status: JobStatus::Failed,
        outputs: Vec::new(),
        error: None,
    });
    same(&mut t, "failed");
    t.act(move |s, w, cx| s.pin_workflow(uid, w, cx));
    even(places(&mut t, uid), "pinned");
}

#[gpui_kit::test]
fn a_spinner_asks_for_pictures_only_while_a_workflow_runs(cx: &mut TestAppContext) {
    let dir = Dir::new("tabs-spin");
    let mut t = Tabs::new(&dir, cx);
    t.files(&dir, &["a"]);
    t.cx.update(|_, cx| cx.set_reduce_motion(false));
    let painted = |t: &mut Tabs| t.cx.update(|_, cx| crate::spinner::painted(cx));
    let wait = |t: &mut Tabs| {
        for _ in 0..10 {
            t.cx.executor()
                .advance_clock(graft_tokens::activity::SPIN_PACE);
            t.cx.run_until_parked();
        }
    };
    wait(&mut t);
    assert_eq!(painted(&mut t), 0, "nothing runs");
    t.canvas.update(t.cx, |c, _| c.begin_run(1));
    let job = JobId("job".into());
    t.run(RunEvent::JobQueued {
        job: job.clone(),
        batch: None,
    });
    t.run(RunEvent::JobStarted { job: job.clone() });
    let from = painted(&mut t);
    let layers = t.canvas.read_with(t.cx, |c, _| c.drawn_layers());
    wait(&mut t);
    assert!(painted(&mut t) >= from + 8, "it turns");
    assert_eq!(
        t.canvas.read_with(t.cx, |c, _| c.drawn_layers()),
        layers,
        "the canvas stands"
    );
    t.cx.update(|window, cx| {
        cx.set_reduce_motion(true);
        window.refresh();
    });
    wait(&mut t);
    let still = painted(&mut t);
    wait(&mut t);
    assert_eq!(painted(&mut t), still, "with reduced motion it stands");
    t.cx.update(|_, cx| cx.set_reduce_motion(false));
    t.run(RunEvent::JobFinished {
        job,
        status: JobStatus::Succeeded,
        outputs: Vec::new(),
        error: None,
    });
    wait(&mut t);
    let done = painted(&mut t);
    wait(&mut t);
    assert_eq!(painted(&mut t), done, "the run is over");
}
