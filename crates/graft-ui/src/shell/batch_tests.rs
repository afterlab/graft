//! Batches in the real window over a real engine: what Cancel, Cancel Batch, Escape, Bring Back, Quit and Run Failed
//! Again do to a queue. The runs ask a small web server that answers when the test says so.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use graft_core::{Config, EngineApi as _, LocalEngine};
use graft_engine::{JobId, JobStatus};
use serde_json::json;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::Duration;

use super::Shell;
use super::layout_tests::Dir;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::layout_store::LayoutStore;

/// With a status: only the next request is answered.
pub(super) const ONCE: u16 = 1000;

/// Answers every request with the status, and not before there is one (0).
pub(super) fn server() -> (String, Arc<AtomicU16>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let status = Arc::new(AtomicU16::new(0));
    let answer = status.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let (mut stream, status) = (stream.unwrap(), answer.clone());
            std::thread::spawn(move || {
                let _ = stream.read(&mut [0; 4096]);
                let mut now = 0;
                while now == 0 {
                    std::thread::sleep(Duration::from_millis(5));
                    now = status.load(Ordering::SeqCst);
                    // One request only.
                    if now >= ONCE {
                        let last = Ordering::SeqCst;
                        let mine = status.compare_exchange(now, 0, last, last).is_ok();
                        now = if mine { now - ONCE } else { 0 };
                    }
                }
                let _ = write!(
                    stream,
                    "HTTP/1.1 {now} X\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
                );
            });
        }
    });
    (url, status)
}

pub(super) struct Stage<'a> {
    pub shell: Entity<Shell>,
    pub engine: Arc<LocalEngine>,
    pub answer: Arc<AtomicU16>,
    pub cx: &'a mut VisualTestContext,
}

/// The window with a workflow open that sends one request a run.
fn open<'a>(dir: &Dir, cx: &'a mut TestAppContext) -> Stage<'a> {
    open_as(dir, &server(), true, cx)
}

/// The same with the engine of the app itself, which keeps the runs that have not ended, unless it is `headless`.
pub(super) fn open_as<'a>(
    dir: &Dir,
    server: &(String, Arc<AtomicU16>),
    headless: bool,
    cx: &'a mut TestAppContext,
) -> Stage<'a> {
    let (url, answer) = server.clone();
    let config = Config {
        data_dir: dir.0.clone(),
        outputs_dir: dir.0.join("out"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, headless).expect("an engine");
    cx.executor().allow_parking();
    cx.update(|cx| {
        // The second start of a test is a window of the same app.
        if cx.has_global::<gpui_kit::component::Theme>() {
            return;
        }
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
        cx.set_reduce_motion(true);
    });
    let (own, mut shell) = (engine.clone(), None);
    let (_, cx) = cx.add_window_view(|window, cx| {
        let events = engine.subscribe();
        let bridge = cx.new(|cx| EngineBridge::new(Some(engine), Some(events), cx));
        let store = LayoutStore::in_data_dir(&dir.0);
        let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    let shell = shell.expect("a shell");
    let setup = shell.read_with(cx, |s, _| s.setup.clone());
    setup.update(cx, |s, cx| s.close(cx));
    let path = dir.0.join("portrait.graft");
    let text = "{a|b|c|d|e|f|g|h}".repeat(6);
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000bb",
        "nodes": {
            "n_path": {"type": "graft.std@1.0/Wildcard", "inputs": {"text": {"value": format!("/{text}")}}},
            "n_send": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": url},
                "method": {"value": "GET"}, "body": {"value": "none"}, "path": {"from": "n_path:text"}}}}});
    std::fs::write(&path, graph.to_string()).expect("a file");
    shell.update(cx, |s, cx| {
        s.graph_do(cx, |c, cx| {
            c.open_workflow_path(path, cx);
        })
    });
    cx.run_until_parked();
    Stage {
        shell,
        engine: own,
        answer,
        cx,
    }
}

impl Stage<'_> {
    #[track_caller]
    pub(super) fn wait(&mut self, what: &str, ok: impl Fn(&Shell, &gpui_kit::App) -> bool) {
        // By the clock, not by rounds: a runner with four processors needs up to a minute for 150 runs.
        let end = std::time::Instant::now() + Duration::from_secs(120);
        while std::time::Instant::now() < end {
            self.cx.run_until_parked();
            self.cx.executor().advance_clock(Duration::from_millis(100));
            if self.shell.read_with(self.cx, |s, cx| ok(s, cx)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let live = self.shell.read_with(self.cx, live);
        panic!("{what}: {live} runs live");
    }

    pub(super) fn act<R>(
        &mut self,
        f: impl FnOnce(&mut Shell, &mut gpui_kit::Window, &mut gpui_kit::Context<Shell>) -> R,
    ) -> R {
        let shell = self.shell.clone();
        shell.update_in(self.cx, f)
    }

    /// Runs the workflow this many times and waits until the first of them goes.
    pub(super) fn run(&mut self, count: u32) -> Vec<JobId> {
        self.run_more(count, count as usize)
    }

    /// The same while other runs go, `all` of them together.
    pub(super) fn run_more(&mut self, count: u32, all: usize) -> Vec<JobId> {
        self.act(|s, _, cx| {
            s.set_run_count(count, cx);
            trust(s, cx);
            s.run_graph(cx);
        });
        self.wait("the first goes, the others wait", |s, cx| {
            let board = s.bridge.read(cx).board();
            let going = board.jobs().filter(|j| j.status == JobStatus::Running);
            going.count() == 1 && board.live() == all
        });
        self.shell.read_with(self.cx, |s, cx| {
            let board = s.bridge.read(cx).board();
            board.live_jobs().map(|j| j.id.clone()).collect()
        })
    }
}

/// The person has said yes to the sites of this workflow.
pub(super) fn trust(s: &Shell, cx: &gpui_kit::App) {
    let (doc, _) = s.panels.graph().read(cx).current_workflow();
    let engine = s.bridge.read(cx).engine().cloned().unwrap();
    engine.publish_trust().allow(&doc, &|_| None);
}

pub(super) fn live(s: &Shell, cx: &gpui_kit::App) -> usize {
    s.bridge.read(cx).board().live()
}

#[gpui_kit::test]
fn cancel_stops_one_run_and_escape_none(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-cancel");
    let mut s = open(&dir, cx);
    let jobs = s.run(6);
    // How many runs were told to stop. The web server has not answered yet, so none has ended.
    let told = |s: &Shell, cx: &gpui_kit::App| {
        let board = s.bridge.read(cx).board();
        board.live_jobs().filter(|j| j.stopping).count()
    };
    s.act(|s, _, cx| s.escape_run(cx));
    // One that waits is gone at once, and the one that goes is told to stop; the four others stay.
    s.act(|s, _, cx| s.cancel_jobs(&jobs[1..2], cx));
    s.wait("the run is out of the queue", |s, cx| live(s, cx) == 5);
    s.act(|s, _, cx| s.cancel_jobs(&jobs[..1], cx));
    s.wait("the run is told to stop", |s, cx| told(s, cx) > 0);
    s.answer.store(200, Ordering::SeqCst);
    s.wait("all ended", |s, cx| live(s, cx) == 0);
    let ended = |s: &mut Stage, job: &JobId| {
        s.act(|s, _, cx| s.bridge.read(cx).board().job(job).map(|j| j.status))
    };
    let (ok, off) = (JobStatus::Succeeded, JobStatus::Cancelled);
    let all: Vec<JobStatus> = jobs.iter().filter_map(|j| ended(&mut s, j)).collect();
    assert_eq!(all, [off, off, ok, ok, ok, ok]);

    // Two batches go: Cancel Batch stops the first and leaves the second.
    s.answer.store(0, Ordering::SeqCst);
    let first = s.run(3);
    let both = s.run_more(2, 5);
    let (batch, now) = s.act(|s, _, cx| s.this_batch(cx).expect("a batch goes"));
    assert_eq!((now.running, now.waiting, now.total), (1, 2, Some(3)));
    s.act(|s, _, cx| s.cancel_batch(batch, cx));
    s.wait("the batch is told to stop", |s, cx| {
        told(s, cx) == 1 && live(s, cx) == 3
    });
    s.answer.store(200, Ordering::SeqCst);
    s.wait("all ended", |s, cx| live(s, cx) == 0);
    for job in &both {
        let status = if first.contains(job) { off } else { ok };
        assert_eq!(ended(&mut s, job), Some(status));
    }

    // Bring Back queues the three again, in the batch they were of.
    assert_eq!(s.act(|s, _, cx| s.bridge.read(cx).cancelled()), 3);
    s.act(|s, _, cx| s.bring_back(cx));
    s.wait("they end", |s, cx| {
        let tally = s.bridge.read(cx).board().batch(batch).map(|b| b.tally);
        live(s, cx) == 0 && tally.is_some_and(|t| (t.ok, t.cancelled) == (3, 0))
    });
    // What is left is the press before, which took one run out of the queue.
    assert_eq!(s.act(|s, _, cx| s.bridge.read(cx).cancelled()), 1);
}

#[gpui_kit::test]
fn quit_asks_while_runs_go_and_says_how_many(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-quit");
    let mut s = open(&dir, cx);
    let closes = |s: &mut Stage| s.act(|s, window, cx| s.window_should_close(window, cx));
    let jobs: Vec<String> = s.run(4).into_iter().map(|j| j.0).collect();
    assert!(!closes(&mut s), "the window stays");
    let asked = s.act(|s, _, _| s.unsaved.as_ref().map(|u| (u.titles().len(), u.runs())));
    assert_eq!(asked, Some((0, 4)));
    s.act(|s, window, cx| s.unsaved_cancel(window, cx));
    assert_eq!(s.shell.read_with(s.cx, live), 4, "Keep Running");
    // Quit writes the runs that end with Graft down as cancelled.
    s.act(|s, _, cx| s.write_history(cx));
    let file = std::fs::read_to_string(dir.0.join("ui/run-history.json")).unwrap();
    // One is listed, the one that went; the batch counts all.
    assert_eq!(file.matches("\"status\":\"cancelled\"").count(), 1);
    assert!(file.contains("\"cancelled\":4"), "{file}");
    // A chat that started them can tell of all four.
    let next = crate::queue::History::load(Some(&dir.0));
    assert_eq!(next.ends_of(&jobs).cancelled, 4);
    // The runs go on while the question is open, and it counts with them.
    assert!(!closes(&mut s), "it asks again");
    s.answer.store(200, Ordering::SeqCst);
    s.wait("the question knows that the runs have ended", |s, _| {
        s.unsaved.as_ref().is_some_and(|u| u.runs() == 0)
    });
    s.act(|s, window, cx| s.unsaved_cancel(window, cx));
    assert!(closes(&mut s), "nothing runs");
}

#[gpui_kit::test]
fn failed_runs_go_again_after_a_restart(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-again");
    let mut s = open(&dir, cx);
    s.answer.store(500, Ordering::SeqCst);
    s.act(|s, _, cx| {
        s.set_run_count(3, cx);
        trust(s, cx);
        s.run_graph(cx);
    });
    let kept = |s: &Shell, cx: &gpui_kit::App| {
        let panel = s.panels.queue().read(cx);
        let summary = panel.summary().filter(|q| q.tally.failed == 3)?;
        let first = JobId(summary.show.clone()?);
        (panel.kept(&[first]).1.len() == 1).then_some(())
    };
    s.wait("three failed and can go again", |s, cx| {
        kept(s, cx).is_some()
    });
    // As the next session reads it.
    s.act(|s, _, cx| s.write_history(cx));
    let history = crate::queue::History::load(Some(&dir.0));
    let failed: Vec<JobId> = (history.items().iter())
        .filter(|p| p.failed() && p.again.is_some())
        .map(|p| JobId(p.id.clone()))
        .collect();
    assert_eq!(failed.len(), 3);
    s.answer.store(200, Ordering::SeqCst);
    s.act(|s, _, cx| s.run_again(&failed, cx));
    s.wait("three succeed", |s, cx| {
        let board = s.bridge.read(cx).board();
        let done = board.jobs().filter(|j| j.status == JobStatus::Succeeded);
        done.count() == 3
    });
}

#[gpui_kit::test]
fn a_new_run_counts_from_the_start_in_the_status_bar(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-count-anew");
    let mut s = open(&dir, cx);
    let came_to = |s: &Shell, cx: &gpui_kit::App| {
        let summary = s.panels.queue().read(cx).summary();
        summary.map(|q| (q.tally.ok, q.tally.failed))
    };
    s.answer.store(500, Ordering::SeqCst);
    s.act(|s, _, cx| {
        s.set_run_count(3, cx);
        trust(s, cx);
        s.run_graph(cx);
    });
    s.wait("three failed", |s, cx| came_to(s, cx) == Some((0, 3)));
    s.answer.store(200, Ordering::SeqCst);
    s.act(|s, _, cx| s.run_graph(cx));
    s.wait("the new batch alone", |s, cx| {
        came_to(s, cx) == Some((3, 0))
    });
}

#[gpui_kit::test]
fn the_status_bar_does_not_blink_between_nodes_and_runs(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-steady");
    let mut s = open(&dir, cx);
    s.act(|s, _, cx| {
        s.set_run_count(30, cx);
        trust(s, cx);
        s.run_graph(cx);
    });
    // Named in the bar as it was drawn. The server answers only now: 30 quick runs could all be over before it.
    s.wait("a run is named", |s, _| s.status_seen.1.run.is_some());
    s.answer.store(200, Ordering::SeqCst);
    let blinks = std::cell::Cell::new(0);
    s.wait("all are done", |s, cx| {
        let live = s.bridge.read(cx).board().live();
        if live > 0 && s.run_shown(cx).is_none() {
            blinks.set(blinks.get() + 1);
        }
        live == 0
    });
    assert_eq!(blinks.get(), 0);
    s.act(|s, _, cx| assert!(s.run_shown(cx).is_none(), "and says nothing of it after"));
}

#[gpui_kit::test]
fn a_click_into_the_run_count_replaces_it(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-count");
    let mut s = open(&dir, cx);
    s.act(|s, _, cx| s.set_run_count(70, cx));
    s.cx.run_until_parked();
    let at =
        s.cx.debug_bounds("run-widget-count")
            .expect("the Run widget");
    s.cx.simulate_click(at.center(), Default::default());
    s.cx.run_until_parked();
    s.cx.simulate_input("380");
    s.cx.simulate_keystrokes("enter");
    s.cx.run_until_parked();
    assert_eq!(s.act(|s, _, cx| s.run_count(cx)), 380);
    // Leaving the field applies what was typed. The window is drawn before the field hears that it lost the keyboard.
    s.cx.simulate_click(at.center(), Default::default());
    s.cx.run_until_parked();
    s.cx.simulate_input("12");
    s.act(|s, window, cx| s.focus_canvas(window, cx));
    s.cx.run_until_parked();
    assert_eq!(s.act(|s, _, cx| s.run_count(cx)), 12);
}

#[gpui_kit::test]
fn a_batch_of_quick_runs_leaves_the_widget_on_run(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-quick");
    let mut s = open(&dir, cx);
    s.answer.store(200, Ordering::SeqCst);
    // More than the app remembers in full, and most of them end before it hears which jobs they are.
    s.act(|s, _, cx| {
        s.set_run_count(150, cx);
        trust(s, cx);
        s.run_graph(cx);
    });
    s.wait("all are done", |s, cx| {
        let summary = s.panels.queue().read(cx).summary();
        summary.is_some_and(|q| q.tally.ok == 150)
    });
    s.act(|s, _, cx| {
        assert_eq!(s.live_jobs(cx), 0);
        assert!(!s.stoppable(cx));
        let graph = s.panels.graph().read(cx);
        let idle = crate::canvas::TabActivity::Idle;
        assert!(graph.workflows().iter().all(|w| w.activity == idle));
    });
}

#[gpui_kit::test]
fn run_until_cancelled_alerts_once_at_its_end(cx: &mut TestAppContext) {
    let dir = Dir::new("batch-until");
    let mut s = open(&dir, cx);
    s.answer.store(200, Ordering::SeqCst);
    s.act(|s, _, cx| {
        trust(s, cx);
        s.run_until_cancelled(cx);
    });
    let runs = |s: &Shell| s.until.as_ref().map_or(0, |u| u.runs());
    s.wait("a few runs", |s, _| runs(s) >= 4);
    let alerts = || crate::notify::ALERTS.with_borrow(Vec::len);
    assert_eq!(alerts(), 0, "it goes on");
    s.act(|s, _, cx| s.cancel_run(cx));
    s.wait("it ends", |s, cx| live(s, cx) == 0 && !s.stoppable(cx));
    // The engine's last news of the batch may come after the runs have ended.
    s.wait("it says so", |_, _| alerts() > 0);
    s.cx.run_until_parked();
    assert_eq!(alerts(), 1);
}
