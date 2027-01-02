//! Runs that are stopped and kept, resumed, also after Graft was closed, paused, taken back and looked at before they
//! start: the Run widget's buttons over a real engine. The runs ask a small web server that answers when the test says so.

use gpui_kit::{Modifiers, TestAppContext};
use graft_core::{QueueAction, graph::Origin};
use graft_engine::JobStatus;
use serde_json::{Value, json};
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::Shell;
use super::batch_tests::{ONCE, Stage, live, open_as, server, trust};
use super::layout_tests::Dir;

impl Stage<'_> {
    fn said(&mut self) -> String {
        self.shell.read_with(self.cx, said)
    }

    /// Waits until the deck says all of this.
    #[track_caller]
    fn says(&mut self, words: &str) {
        for _ in 0..1500 {
            self.cx.run_until_parked();
            self.cx.executor().advance_clock(Duration::from_millis(20));
            if self.said().contains(words) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("{words:?} is not said: {:?}", self.said());
    }

    #[track_caller]
    fn click(&mut self, what: &'static str) {
        self.cx.run_until_parked();
        let at = self.cx.debug_bounds(what);
        let at = at.unwrap_or_else(|| panic!("no {what}: {:?}", self.said()));
        self.cx.simulate_click(at.center(), Modifiers::none());
        self.cx.run_until_parked();
    }

    /// Lets the server answer when the stop has reached the engine: a run that gets its answer before is done, not held.
    fn answer_once_stopped(&mut self) {
        self.wait("the stop is there", |s, cx| {
            s.bridge.read(cx).board().jobs().any(|j| j.stopping)
        });
        self.answer.store(200, Ordering::SeqCst);
    }

    /// Lets the server answer until so many runs of this session ended well.
    fn finish(&mut self, ok: usize) {
        self.answer.store(200, Ordering::SeqCst);
        self.wait("they end well", |s, cx| {
            let done = |j: &&crate::runs::JobRun| j.status == JobStatus::Succeeded;
            live(s, cx) == 0 && s.bridge.read(cx).board().jobs().filter(done).count() == ok
        });
    }

    /// Closes Graft as Quit does.
    fn quit(mut self) {
        self.act(|s, _, cx| s.write_history(cx));
        let engine = self.engine.clone();
        engine.handle().block_on(engine.shutdown());
        self.cx.run_until_parked();
    }

    fn workflow(&mut self, dir: &Dir, name: &str, nodes: Value) {
        let graph = json!({"format": "graft.graph", "version": 1, "id": name, "nodes": nodes});
        let path = dir.0.join(format!("{name}.graft"));
        std::fs::write(&path, graph.to_string()).unwrap();
        self.act(|s, _, cx| {
            s.graph_do(cx, |c, cx| {
                c.open_workflow_path(path, cx);
            })
        });
        self.cx.run_until_parked();
    }
}

fn said(s: &Shell, cx: &gpui_kit::App) -> String {
    s.run_widget
        .as_ref()
        .map_or_else(String::new, |w| w.read(cx).said())
}

/// Rule 4 and 5: Stop asks, "All" ends one run and holds the rest, Resume brings all of them back into their count.
#[gpui_kit::test]
fn stop_all_holds_the_rest_and_resume_brings_it_back(cx: &mut TestAppContext) {
    let dir = Dir::new("held-resume");
    let mut s = open_as(&dir, &server(), false, cx);
    let jobs = s.run(5);
    s.says("Run 1 of 5");
    s.click("run-widget-stop");
    let asked = s.cx.update(|window, cx| crate::dialog::asked(window, cx));
    assert_eq!(asked.unwrap().0, "Stop run 1 of 5, or all 5 that are left?");
    assert_eq!(
        s.shell.read_with(s.cx, live),
        5,
        "nothing stops by one click"
    );
    s.click("ask-all");
    s.answer_once_stopped();
    s.says("5 runs left | Resume 5");
    assert_eq!(s.engine.held_runs().len(), 5);
    // Let go, and kept after all.
    s.click("run-widget-close");
    s.says("5 runs let go | Undo");
    s.click("run-widget-keep");
    s.says("Resume 5");
    // Twice: the second press finds nothing to resume.
    s.click("run-widget-resume");
    s.act(|s, _, cx| {
        let uid = s.panels.graph().read(cx).active_uid();
        s.resume_runs(uid, true, cx);
    });
    s.finish(5);
    s.says("5 runs done");
    assert!(s.engine.held_runs().is_empty());
    let first = jobs[0].clone();
    let batch = s.act(|s, _, cx| {
        let board = s.bridge.read(cx).board();
        assert_eq!(
            board.job(&first).map(|j| j.status),
            Some(JobStatus::Cancelled)
        );
        let mut of = board.jobs().filter_map(|j| Some(j.batch?.id));
        let id = of.next().unwrap();
        board.batch(id).unwrap().clone()
    });
    assert_eq!(
        (batch.total, batch.tally.ok, batch.tally.cancelled),
        (Some(5), 5, 0)
    );
}

/// Let go for good after its moment has passed.
#[gpui_kit::test]
fn held_runs_that_are_let_go_are_gone(cx: &mut TestAppContext) {
    let dir = Dir::new("held-gone");
    let mut s = open_as(&dir, &server(), false, cx);
    s.run(3);
    s.act(|s, _, cx| s.cancel_run(cx));
    s.answer_once_stopped();
    s.says("Resume 3");
    s.click("run-widget-close");
    s.says("let go");
    assert_eq!(s.engine.held_runs().len(), 3, "a crash now would keep them");
    s.cx.executor().advance_clock(Duration::from_secs(7));
    s.cx.run_until_parked();
    assert!(s.engine.held_runs().is_empty());
    s.says("New seed each run");
}

/// Rule 5 and test 11: Graft is closed with runs that go and wait. The next start holds them, starts none by itself, and
/// Resume goes on in the count and with the seeds they had.
#[gpui_kit::test]
fn runs_wait_for_resume_after_a_restart(cx: &mut TestAppContext) {
    let dir = Dir::new("held-restart");
    let server = server();
    let mut s = open_as(&dir, &server, false, cx);
    let jobs = s.run(6);
    s.act(|s, _, cx| s.cancel_jobs(&jobs[5..], cx));
    s.wait("one is removed", |s, cx| live(s, cx) == 5);
    // One is made, the next goes.
    s.answer.store(ONCE + 200, Ordering::SeqCst);
    s.says("2 of 6");
    s.wait("one goes", |s, cx| {
        let board = s.bridge.read(cx).board();
        board.jobs().any(|j| j.status == JobStatus::Running)
    });
    let left = s.shell.read_with(s.cx, live);
    assert_eq!(left, 4);
    let asks = s.act(|s, window, cx| !s.window_should_close(window, cx));
    assert!(asks, "Quit says what happens to them");
    let kept = s.act(|s, _, _| s.unsaved.as_ref().map(|u| (u.runs(), u.kept())));
    assert_eq!(kept, Some((4, 4)));
    s.quit();

    let mut s = open_as(&dir, &server, false, cx);
    s.says(&format!("Stopped at {}", 6 - left));
    s.says(&format!("{left} runs left | Resume {left}"));
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(s.shell.read_with(s.cx, live), 0, "nothing starts by itself");
    s.click("run-widget-resume");
    s.finish(left);
    let done = 5 - left;
    s.says("5 runs done");
    // One entry in the history, with every run of it.
    s.act(|s, _, cx| s.write_history(cx));
    let file = std::fs::read_to_string(dir.0.join("ui/run-history.json")).unwrap();
    let file: Value = serde_json::from_str(&file).unwrap();
    let batches = file["batches"].as_array().unwrap();
    assert_eq!(batches.len(), 1, "{batches:?}");
    let tally = &batches[0]["tally"];
    assert_eq!(
        (&tally["ok"], &tally["cancelled"]),
        (&json!(done + left), &json!(1))
    );
    assert!(s.engine.held_runs().is_empty());
}

/// A pause of the person: the run that goes ends, no other starts, whatever else happens, until they resume.
#[gpui_kit::test]
fn a_pause_lasts_until_it_is_resumed(cx: &mut TestAppContext) {
    let dir = Dir::new("held-pause");
    let mut s = open_as(&dir, &server(), false, cx);
    s.run(4);
    s.says("Run 1 of 4");
    s.click("run-widget-pause");
    s.says("Pauses after this run | Resume");
    s.answer.store(ONCE + 200, Ordering::SeqCst);
    s.says("Paused at 2 | 3 runs left | Resume");
    // An agent asks to go on, and more runs are added: they wait too, and can be taken back.
    let agent = Origin::Mcp { client: "a".into() };
    let asked = graft_core::EngineApi::queue(&*s.engine, QueueAction::Resume, agent);
    assert!(s.engine.handle().block_on(asked).is_err());
    s.act(|s, _, cx| {
        s.set_run_count(2, cx);
        s.run_graph(cx);
    });
    s.says("Paused at 2 | 2 added | Undo | Resume");
    s.click("run-widget-undo");
    s.says("Paused at 2 | 3 runs left");
    std::thread::sleep(Duration::from_millis(300));
    s.wait("three wait", |s, cx| live(s, cx) == 3);
    s.click("run-widget-resume");
    s.finish(4);
    s.says("4 runs done");
    // Paused with nothing left it still says so.
    s.act(|s, _, cx| s.pause_queue(cx));
    s.says("Paused | New runs wait | Resume");
    s.act(|s, window, cx| s.show_panel(crate::panels::PanelKind::Queue, window, cx));
    s.cx.run_until_parked();
    for place in ["status-paused", "queue-paused"] {
        assert!(s.cx.debug_bounds(place).is_some(), "{place}");
    }
    s.act(|s, _, cx| s.resume_queue(cx));
    s.wait("the queue goes", |s, cx| {
        s.bridge.read(cx).queue_pause().is_none()
    });
}

/// Rule 2 and test 6: what was added is taken back alone, and Stop here leaves the runs of others.
#[gpui_kit::test]
fn undo_takes_back_what_was_added(cx: &mut TestAppContext) {
    let dir = Dir::new("held-undo");
    let mut s = open_as(&dir, &server(), false, cx);
    s.run(3);
    s.run_more(2, 5);
    s.says("Run 1 of 5 | 2 added | Undo");
    s.click("run-widget-undo");
    s.says("Run 1 of 3");
    s.wait("three are left", |s, cx| live(s, cx) == 3);
    assert_eq!(
        s.act(|s, _, cx| s.bridge.read(cx).cancelled()),
        0,
        "no trace of them"
    );
    s.finish(3);
    s.says("3 runs done");
    // Another number of runs: what is known of them has the place of what is over.
    s.act(|s, _, cx| s.set_run_count(6, cx));
    s.says("New seed each run");
}

/// G7 and test 10.
#[gpui_kit::test]
fn until_stopped_ends_after_one_run_when_nothing_varies(cx: &mut TestAppContext) {
    let dir = Dir::new("held-until");
    let mut s = open_as(&dir, &server(), false, cx);
    let text = |mode: &str| {
        json!({
            "words": {"type": "graft.std@1.0/Wildcard", "inputs": {
                "text": {"value": "{a|b|c|d}"}, "seed": {"value": {"mode": mode, "value": 7}}}},
            "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "words:text"}}}
        })
    };
    s.workflow(&dir, "words", text("fixed"));
    s.act(|s, _, cx| s.set_run_count(12, cx));
    s.says("All 12 are the same | Vary the seed");
    s.act(|s, _, cx| s.run_until_cancelled(cx));
    s.says("Nothing varies | Stopped after 1 run | Vary the seed");
    std::thread::sleep(Duration::from_millis(200));
    s.cx.run_until_parked();
    let runs = s.act(|s, _, cx| s.bridge.read(cx).board().jobs().count());
    assert_eq!(runs, 1);
    // The same settings again: nothing new is made, and it says so.
    s.act(|s, _, cx| s.run_once(cx));
    s.says("Nothing new | Same as before | Vary the seed");
    assert_eq!(
        s.act(|s, _, cx| s.bridge.read(cx).board().jobs().count()),
        2,
        "once"
    );
    s.click("run-widget-vary");
    s.says("New seed each run");
    // One edit, which Undo takes back.
    s.act(|s, window, cx| s.focus_canvas(window, cx));
    s.cx.simulate_keystrokes("ctrl-z");
    s.says("All 12 are the same");
}

/// G9 and test 9: what is missing is said before Run is pressed, and goes when it is there.
#[gpui_kit::test]
fn a_workflow_that_cannot_run_says_so_before_it_is_run(cx: &mut TestAppContext) {
    let dir = Dir::new("held-blocked");
    let mut s = open_as(&dir, &server(), false, cx);
    s.workflow(
        &dir,
        "newer",
        json!({"send": {"type": "graft.std@1.0/NoSuchNode", "inputs": {}},
        "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "send:text"}}}}),
    );
    // Graft's own plugins are no plugins to install.
    s.says("Not in this Graft | NoSuchNode");
    s.workflow(
        &dir,
        "gone",
        json!({"send": {"type": "someone.pack@1.0/NoSuchNode", "inputs": {}},
        "show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "send:text"}}}}),
    );
    s.says("A plugin is missing");
    s.act(|s, _, cx| s.set_run_count(12, cx));
    s.says("A plugin is missing");
    // An empty one is no error until it is run.
    s.workflow(&dir, "empty", json!({}));
    s.wait("nothing is said", |s, cx| said(s, cx).is_empty());
    s.act(|s, _, cx| s.run_graph(cx));
    s.says("Nothing to run | add a Save or Preview node");
}

/// A held run whose workflow is in no tab is brought back all the same, and shows on no other workflow.
#[gpui_kit::test]
fn runs_of_a_closed_workflow_come_back(cx: &mut TestAppContext) {
    let dir = Dir::new("held-closed");
    let mut s = open_as(&dir, &server(), false, cx);
    s.run(3);
    s.act(|s, _, cx| s.cancel_run(cx));
    s.answer_once_stopped();
    s.says("Resume 3");
    s.workflow(&dir, "other", json!({}));
    let uid = s.act(|s, _, cx| s.panels.graph().read(cx).active_uid());
    s.act(|s, _, cx| {
        s.graph_do(cx, |c, cx| {
            let others: Vec<u64> = c.open_tabs().filter(|u| *u != uid).collect();
            c.close_forced(&others, cx);
        })
    });
    s.wait("nothing is said of them", |s, cx| said(s, cx).is_empty());
    // The Queue and the status bar name it as the Run widget does.
    let offered = |s: &mut Shell, _: &mut gpui_kit::Window, cx: &mut gpui_kit::Context<Shell>| {
        let bridge = s.bridge.read(cx);
        crate::runs::back_words(bridge.cancelled(), bridge.cancelled_held())
    };
    assert_eq!(s.act(offered), "Resume 3 Runs");
    s.act(|s, _, cx| {
        trust(s, cx);
        s.bring_back(cx)
    });
    s.finish(3);
    assert_eq!(s.said(), "");
}
