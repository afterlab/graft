//! The Queue panel in a window, fed with the engine's events.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext, px, size};
use graft_core::EngineEvent;
use graft_engine::{ErrorSummary, JobBatch, JobId, JobStatus, NodeRunState, RunEvent};

use super::QueuePanel;
use super::stages::Line;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView};
use crate::viewer::OutputsPanel;

struct Stage<'a> {
    panel: Entity<QueuePanel>,
    events: async_channel::Sender<EngineEvent>,
    cx: &'a mut VisualTestContext,
}

fn open(cx: &mut TestAppContext, width: f32) -> Stage<'_> {
    let (send, events) = async_channel::unbounded();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let mut made = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, Some(events), cx));
        let canvas = cx.new(|cx| CanvasView::with_engine(CanvasOptions::default(), None, cx));
        let outputs = cx.new(|cx| OutputsPanel::new(bridge.clone(), cx));
        let panel = cx.new(|cx| QueuePanel::new(bridge, canvas, outputs, cx));
        let focus = panel.read(cx).focus.clone();
        window.focus(&focus, cx);
        made = Some(panel.clone());
        Root::new(cx.new(|_| crate::dialog::Under(panel.into())), window, cx)
    });
    cx.simulate_resize(size(px(width), px(400.0)));
    let mut stage = Stage {
        panel: made.expect("the window made its panel"),
        events: send,
        cx,
    };
    stage.draw();
    stage
}

impl Stage<'_> {
    /// Twice: the panel measures itself in the first draw.
    fn draw(&mut self) {
        for _ in 0..2 {
            self.panel.update(self.cx, |_, cx| cx.notify());
            self.cx.run_until_parked();
        }
    }

    fn send(&mut self, run: RunEvent) {
        self.events
            .try_send(EngineEvent::Run { run })
            .expect("the bridge listens");
        self.draw();
    }

    fn storage(&mut self, paused: bool, removed: Vec<std::path::PathBuf>) {
        let mut state = graft_engine::StorageState::default();
        state.paused = paused.then(|| graft_engine::QueuePause {
            reason: graft_engine::PauseReason::DiskSpace,
            message: "Paused: disk space. 1 GB is free.".into(),
            folder: "/data".into(),
            free: 1,
            needed: 2,
            fault: None,
        });
        self.events
            .try_send(EngineEvent::Storage { state, removed })
            .expect("the bridge listens");
        self.draw();
    }

    fn queue(&mut self, name: &str) {
        self.send(RunEvent::JobQueued {
            job: job(name),
            batch: None,
        });
    }

    fn start(&mut self, name: &str) {
        self.send(RunEvent::JobStarted { job: job(name) });
    }

    fn node(&mut self, name: &str, node: &str, state: NodeRunState) {
        self.send(RunEvent::NodeState {
            job: job(name),
            node: node.into(),
            state,
        });
    }

    fn finish(&mut self, name: &str, error: Option<ErrorSummary>) {
        let status = match error {
            Some(_) => JobStatus::Failed,
            None => JobStatus::Succeeded,
        };
        self.send(RunEvent::JobFinished {
            job: job(name),
            status,
            outputs: Vec::new(),
            error,
        });
    }

    fn keys(&mut self, keys: &str) {
        self.cx.simulate_keystrokes(keys);
        self.cx.run_until_parked();
    }

    fn current(&mut self) -> String {
        let id = self.panel.read_with(self.cx, |p, _| p.current());
        id.expect("a job is selected").0
    }
}

fn job(name: &str) -> JobId {
    JobId(name.into())
}

#[gpui_kit::test]
fn a_job_is_in_one_stage_and_the_selection_stays(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    for name in ["a", "b", "c"] {
        s.queue(name);
    }
    s.start("a");
    s.panel.read_with(s.cx, |p, _| {
        assert_eq!(p.running, [job("a")]);
        assert_eq!(p.waiting, [vec![job("b")], vec![job("c")]]);
        assert_eq!(p.lines, [Line::UpNext, Line::Waiting(0), Line::Waiting(1)]);
    });
    assert_eq!(s.current(), "a", "the running job shows by itself");
    s.keys("down");
    assert_eq!(s.current(), "b");
    s.finish("a", None);
    s.start("b");
    s.queue("d");
    s.panel.read_with(s.cx, |p, _| {
        assert_eq!(p.running, [job("b")]);
        let today = Line::Day("Today".into());
        assert_eq!(
            p.lines,
            [
                Line::UpNext,
                Line::Waiting(0),
                Line::Waiting(1),
                Line::History,
                today,
                Line::Past(vec![0])
            ]
        );
    });
    assert_eq!(
        s.current(),
        "b",
        "the chosen job stays, now as the running one"
    );
    s.keys("down down down");
    assert_eq!(s.current(), "a", "past the waiting ones is the history");
    s.keys("down");
    assert_eq!(s.current(), "a", "there is no row below");
    s.keys("up");
    assert_eq!(s.current(), "d");
}

#[gpui_kit::test]
fn a_held_node_says_so_and_why_also_to_a_screen_reader(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    s.cx.simulate_accessibility_activation();
    s.queue("a");
    s.start("a");
    s.node("a", "n_make", NodeRunState::Done { ms: 40 });
    s.send(RunEvent::NodeHeld {
        job: job("a"),
        held: graft_graph::HeldNode {
            node: "n_send".into(),
            held: graft_graph::HeldFor::Requests,
            why: "It sends data to another computer".into(),
        },
    });
    s.node("a", "n_send", NodeRunState::Skipped);
    s.node("a", "n_show", NodeRunState::Skipped);
    s.finish("a", None);
    s.panel.read_with(s.cx, |p, cx| {
        let past = p.shown(cx).expect("the run is in the history");
        let states: Vec<&str> = past.nodes.iter().map(|n| n.state.as_str()).collect();
        assert_eq!(states, ["done", "held", "not run"]);
        assert_eq!(past.status, "succeeded");
        assert!(!past.computed, "its time is no estimate for a whole run");
        let parts = [crate::runs::Part::One(job("a"))];
        let runs = p.bridge.read(cx).board().together(&parts);
        assert!(
            runs.worked == 1 && runs.computed == 1,
            "the Run widget does not say that nothing is new"
        );
        // The history file keeps it.
        let kept = serde_json::to_string(&past).unwrap();
        let back: crate::queue::Past = serde_json::from_str(&kept).unwrap();
        assert_eq!(back.nodes[1].held, past.nodes[1].held);
    });
    s.draw();
    let tree = s.cx.update(|window, _| window.debug_a11y_tree_json());
    let tree = tree.expect("a tree");
    assert!(
        tree.contains("n_send: held. It sends data to another computer"),
        "{tree}"
    );
}

#[gpui_kit::test]
fn a_failed_run_keeps_its_node_error_and_timings(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    s.queue("a");
    s.start("a");
    s.node("a", "n_load", NodeRunState::Cached);
    s.node("a", "n_make", NodeRunState::Done { ms: 40 });
    let running = NodeRunState::Running {
        step: 0,
        total: 0,
        activity: String::new(),
    };
    s.node("a", "n_save", running);
    let message = "the folder cannot be written to".to_owned();
    s.node(
        "a",
        "n_save",
        NodeRunState::Failed {
            message: message.clone(),
        },
    );
    let error = ErrorSummary {
        node: Some("n_save".into()),
        kind: "io".into(),
        message: message.clone(),
        detail: Some("permission denied".into()),
        fix: None,
    };
    s.finish("a", Some(error));
    s.panel.read_with(s.cx, |p, cx| {
        let past = p.shown(cx).expect("the run is in the history");
        assert_eq!(past.failed_title(), Some("n_save"));
        assert_eq!(
            past.error_text(),
            format!("Workflow: n_save: {message}\n\npermission denied")
        );
        let states: Vec<&str> = past.nodes.iter().map(|n| n.state.as_str()).collect();
        assert_eq!(states, ["cached", "done", "failed"]);
        assert_eq!(past.nodes[0].start, None, "a cached node has no bar");
        assert_eq!(past.nodes[1].ms, Some(40));
        assert!(past.nodes[2].start.is_some() && past.nodes[2].ms.is_some());
    });
}

#[gpui_kit::test]
fn the_runs_of_a_batch_are_one_row(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    for (i, name) in ["a", "b", "c", "d"].into_iter().enumerate() {
        let batch = Some(JobBatch {
            first: job("a"),
            index: i as u32 + 1,
            total: 4,
        });
        s.send(RunEvent::JobQueued {
            job: job(name),
            batch,
        });
    }
    for name in ["a", "b"] {
        s.start(name);
        s.finish(name, None);
    }
    s.panel.read_with(s.cx, |p, _| {
        assert_eq!(p.waiting, [vec![job("c"), job("d")]]);
        assert_eq!(p.lines.last(), Some(&Line::Past(vec![0, 1])));
    });
    for name in ["c", "d"] {
        s.send(RunEvent::JobFinished {
            job: job(name),
            status: JobStatus::Cancelled,
            outputs: Vec::new(),
            error: None,
        });
    }
    s.panel.read_with(s.cx, |p, _| {
        assert!(p.waiting.is_empty());
        assert_eq!(p.history.items().len(), 2, "only runs that started");
    });
}

#[gpui_kit::test]
fn a_narrow_panel_shows_the_details_over_the_list(cx: &mut TestAppContext) {
    let mut s = open(cx, 500.0);
    s.queue("a");
    s.start("a");
    s.finish("a", None);
    let reading = |s: &mut Stage| s.panel.read_with(s.cx, |p, _| p.narrow() && p.reading);
    assert!(!reading(&mut s), "the list comes first");
    s.keys("enter");
    assert!(reading(&mut s));
    s.cx.simulate_resize(size(px(1200.0), px(400.0)));
    s.draw();
    assert!(
        !s.panel.read_with(s.cx, |p, _| p.narrow()),
        "a wide panel shows both"
    );
}

#[gpui_kit::test]
fn a_pause_is_said_above_the_waiting_jobs_and_goes(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    s.queue("a");
    s.storage(true, Vec::new());
    assert!(s.cx.debug_bounds("queue-paused").is_some());
    assert!(
        s.cx.debug_bounds("paused-storage").is_some(),
        "the way to the setting is beside the reason"
    );
    s.storage(false, Vec::new());
    assert!(s.cx.debug_bounds("queue-paused").is_none());
}

#[gpui_kit::test]
fn a_run_says_which_previews_are_no_longer_kept(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    s.queue("a");
    s.start("a");
    let path = |n: u32| std::path::PathBuf::from(format!("/tmp/session/a/{n}.png"));
    let record = |n| graft_engine::OutputRecord {
        job: job("a"),
        node: "preview".into(),
        port: "file".into(),
        index: n,
        path: path(n),
        mime: "image/png".into(),
        bytes: 1,
        width: None,
        height: None,
        duration_ms: None,
        kind: graft_engine::OutputKind::Preview,
        manifest: Default::default(),
        meta: Default::default(),
        text: None,
        removed: false,
    };
    s.send(RunEvent::JobFinished {
        job: job("a"),
        status: JobStatus::Succeeded,
        outputs: vec![record(0), record(1)],
        error: None,
    });
    assert!(s.cx.debug_bounds("previews-gone").is_none());
    s.storage(false, vec![path(0), "/tmp/session/other/1.png".into()]);
    assert!(s.cx.debug_bounds("previews-gone").is_some());
    s.panel.read_with(s.cx, |p, _| {
        assert_eq!(p.gone.len(), 1, "only those of listed runs are remembered");
    });
}

/// A batch of `total` runs named "b1", "b2" and so on; the first ones end as `ended` says.
fn batch(s: &mut Stage, total: u32, ended: &[JobStatus]) {
    let name = |i: u32| format!("b{i}");
    for index in 1..=total {
        s.send(RunEvent::JobQueued {
            job: job(&name(index)),
            batch: Some(JobBatch {
                first: job("b1"),
                index,
                total,
            }),
        });
    }
    for (index, status) in (1..).zip(ended) {
        s.start(&name(index));
        let error = (*status == JobStatus::Failed).then(|| ErrorSummary {
            node: None,
            kind: "io".into(),
            message: format!("no answer {index}"),
            detail: None,
            fix: None,
        });
        s.send(RunEvent::JobFinished {
            job: job(&name(index)),
            status: *status,
            outputs: Vec::new(),
            error,
        });
    }
}

/// What the panel and the app ask for by a click.
fn asked<A: gpui_kit::Action + Clone>(
    s: &mut Stage<'_>,
) -> std::rc::Rc<std::cell::RefCell<Vec<A>>> {
    let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let into = seen.clone();
    s.cx.update(|_, cx| {
        cx.on_action(move |a: &A, _| into.borrow_mut().push(a.clone()));
    });
    seen
}

/// A click on the button of this id.
fn press(s: &mut Stage, id: impl Into<String>) {
    let selector: &'static str = id.into().leak();
    let at = s.cx.debug_bounds(selector);
    let at = at.unwrap_or_else(|| panic!("{selector} is on screen"));
    s.cx.simulate_click(at.center(), Default::default());
    s.draw();
}

#[gpui_kit::test]
fn cancel_on_a_run_names_that_run_and_the_batch_is_another_button(cx: &mut TestAppContext) {
    use crate::actions::{CancelAllRuns, CancelBatch, CancelJobs};
    let mut s = open(cx, 1200.0);
    batch(&mut s, 12, &[JobStatus::Succeeded]);
    s.start("b2");
    let (one, all, every) = (
        asked::<CancelJobs>(&mut s),
        asked::<CancelBatch>(&mut s),
        asked::<CancelAllRuns>(&mut s),
    );
    press(&mut s, "cancel-b2");
    assert_eq!(
        one.borrow()
            .iter()
            .map(|a| a.jobs.clone())
            .collect::<Vec<_>>(),
        [[job("b2")]]
    );
    assert!(all.borrow().is_empty());
    let tag = s.panel.read_with(s.cx, |p, cx| {
        p.bridge
            .read(cx)
            .board()
            .job(&job("b2"))
            .unwrap()
            .batch
            .unwrap()
    });
    press(&mut s, format!("cancel-batch-{}", tag.id));
    assert_eq!(
        all.borrow().iter().map(|a| a.batch).collect::<Vec<_>>(),
        [tag.id]
    );
    assert_eq!(one.borrow().len(), 1);
    assert!(every.borrow().is_empty(), "nothing cancels everything");
}

/// Beside the list the card of a run has the buttons that stop it; where the details cover the list they have them.
#[gpui_kit::test]
fn the_buttons_that_stop_a_run_are_there_once(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    batch(&mut s, 12, &[JobStatus::Succeeded]);
    s.start("b2");
    let batch = s.panel.read_with(s.cx, |p, cx| {
        let run = p.bridge.read(cx).board().job(&job("b2")).cloned();
        run.and_then(|r| r.batch).expect("a batch").id
    });
    let on_card: &'static str = format!("cancel-batch-{batch}").leak();
    let shown = |s: &mut Stage| {
        [
            "cancel-b2",
            on_card,
            "details-cancel",
            "details-cancel-batch",
        ]
        .map(|id| s.cx.debug_bounds(id).is_some())
    };
    assert_eq!(s.current(), "b2");
    assert_eq!(shown(&mut s), [true, true, false, false]);
    s.cx.simulate_resize(size(px(420.0), px(400.0)));
    s.draw();
    s.keys("enter");
    assert_eq!(shown(&mut s), [false, false, true, true]);
}

#[gpui_kit::test]
fn clear_asks_before_it_removes_the_history(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    batch(&mut s, 2, &[JobStatus::Succeeded, JobStatus::Failed]);
    let kept = |s: &mut Stage| s.panel.read_with(s.cx, |p, _| p.history.items().len());
    press(&mut s, "Clear");
    assert_eq!(kept(&mut s), 2, "the question changes nothing");
    let (title, _) =
        s.cx.update(|window, cx| crate::dialog::asked(window, cx))
            .unwrap();
    assert_eq!(title, "Remove 2 runs from the history?");
    press(&mut s, "ask-cancel");
    assert_eq!(kept(&mut s), 2);
    press(&mut s, "Clear");
    press(&mut s, "ask-main");
    assert_eq!(kept(&mut s), 0);
}

#[gpui_kit::test]
fn a_batch_counts_all_its_runs_whatever_is_listed(cx: &mut TestAppContext) {
    use JobStatus::{Cancelled, Failed, Succeeded};
    let mut s = open(cx, 1200.0);
    batch(
        &mut s,
        6,
        &[Succeeded, Failed, Succeeded, Failed, Succeeded, Cancelled],
    );
    let of = |s: &mut Stage| {
        s.panel.read_with(s.cx, |p, _| {
            let past = p.history.find("b2").expect("the run is listed").clone();
            let batch = p.history.batch(&past.batch.as_ref().unwrap().key);
            (batch.count(), batch.tally)
        })
    };
    let tally = super::Tally {
        ok: 3,
        failed: 2,
        cancelled: 1,
    };
    assert_eq!(of(&mut s), (6, tally));
    s.panel.update(s.cx, |p, _| p.failed_only = true);
    s.draw();
    assert_eq!(of(&mut s), (6, tally), "the filter changes the list only");
    // The arrows of the details go through the failed runs.
    s.panel.update(s.cx, |p, cx| p.select(job("b2"), cx));
    s.draw();
    press(&mut s, "failed-after");
    assert_eq!(s.current(), "b4");
    press(&mut s, "failed-before");
    assert_eq!(s.current(), "b2");
}

#[gpui_kit::test]
fn a_batch_of_hundreds_keeps_the_error_on_screen(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    let mut ended = vec![JobStatus::Succeeded; 300];
    ended[16] = JobStatus::Failed;
    batch(&mut s, 300, &ended);
    s.panel.update(s.cx, |p, cx| p.select(job("b17"), cx));
    s.draw();
    let error =
        s.cx.debug_bounds("run-failure")
            .expect("the failure is drawn");
    assert!(error.top() < px(200.0), "{error:?}");
    let panel = s.panel.read_with(s.cx, |p, _| p.history.items().len());
    assert_eq!(panel, 300);
}

#[gpui_kit::test]
fn the_buttons_of_the_queue_work_with_the_keyboard(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    batch(&mut s, 2, &[JobStatus::Succeeded, JobStatus::Failed]);
    let asks = |s: &mut Stage| {
        let asked = s.cx.update(|window, cx| crate::dialog::asked(window, cx));
        asked.is_some_and(|(title, _)| title == "Remove 2 runs from the history?")
    };
    for _ in 0..12 {
        s.keys("tab enter");
        // A button is pressed when the key goes up.
        s.cx.simulate_event(gpui_kit::KeyUpEvent {
            keystroke: gpui_kit::Keystroke::parse("enter").unwrap(),
        });
        s.draw();
        if asks(&mut s) {
            return;
        }
    }
    panic!("Tab and Enter never reached Clear");
}

#[gpui_kit::test]
fn the_timeline_makes_only_the_lines_on_screen(cx: &mut TestAppContext) {
    const NODES: usize = 1500;
    let mut s = open(cx, 1200.0);
    s.queue("a");
    s.start("a");
    for n in 0..NODES {
        let run = RunEvent::NodeState {
            job: job("a"),
            node: format!("n{n}"),
            state: NodeRunState::Done { ms: 5 },
        };
        s.events
            .try_send(EngineEvent::Run { run })
            .expect("the bridge listens");
    }
    s.draw();
    let drawn = |s: &mut Stage| -> Vec<usize> {
        let mut line = |n: &usize| {
            let name: &'static str = Box::leak(format!("timeline-{n}").into_boxed_str());
            s.cx.debug_bounds(name).is_some()
        };
        (0..NODES).filter(|n| line(n)).collect()
    };
    let first = drawn(&mut s);
    assert_eq!(first.first(), Some(&0));
    assert!((5..60).contains(&first.len()), "{} lines", first.len());
    // The end is there for the wheel: the list is as long as all its lines.
    let at = s.cx.debug_bounds("timeline-1").unwrap().center();
    s.cx.simulate_event(gpui_kit::ScrollEvent {
        position: at,
        delta: gpui_kit::ScrollDelta::Pixels(gpui_kit::point(px(0.0), px(-1_000_000.0))),
        ..Default::default()
    });
    s.draw();
    let last = drawn(&mut s);
    assert_eq!(last.last(), Some(&(NODES - 1)));
    assert!((5..60).contains(&last.len()), "{} lines", last.len());
}

#[gpui_kit::test]
fn a_preview_does_not_draw_the_queue_again(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    s.queue("a");
    s.start("a");
    let drawn = std::rc::Rc::new(std::cell::Cell::new(0));
    let (count, panel) = (drawn.clone(), s.panel.clone());
    let _watch =
        s.cx.update(|_, cx| cx.observe(&panel, move |_, _| count.set(count.get() + 1)));
    let say = |s: &mut Stage, run: RunEvent| {
        s.events
            .try_send(EngineEvent::Run { run })
            .expect("the bridge listens");
        s.cx.run_until_parked();
        drawn.replace(0)
    };
    let preview = RunEvent::NodePreview {
        job: job("a"),
        node: "n".into(),
        step: 1,
        width: 1,
        height: 1,
        rgb: vec![9; 3],
    };
    let log = RunEvent::Log {
        level: "info".into(),
        source: "worker".into(),
        message: "hello".into(),
    };
    let step = RunEvent::NodeProgress {
        job: job("a"),
        node: "n".into(),
        step: 2,
        total: 8,
        activity: String::new(),
        message: None,
    };
    assert_eq!(say(&mut s, preview), 0);
    assert_eq!(say(&mut s, log), 0);
    assert!(say(&mut s, step) > 0, "a step is shown");
}

/// Left goes to the heading around a run and closes it, Right opens it and goes in; the chosen run stays.
#[gpui_kit::test]
fn the_stages_and_days_fold(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    for name in ["a", "b", "c"] {
        s.queue(name);
    }
    s.start("a");
    s.finish("a", None);
    s.start("b");
    let heading = |s: &mut Stage| s.panel.read_with(s.cx, |p, _| p.heading.clone());
    s.keys("down down");
    assert_eq!(s.current(), "a");
    let today = Line::Day("Today".into());
    s.keys("left");
    assert_eq!(heading(&mut s), Some(today.clone()));
    s.keys("left");
    s.panel.read_with(s.cx, |p, _| {
        assert_eq!(p.lines.last(), Some(&today), "its runs are folded away")
    });
    s.keys("left");
    assert_eq!(heading(&mut s), Some(Line::History));
    s.keys("left");
    s.panel.read_with(s.cx, |p, _| {
        assert_eq!(p.lines, [Line::UpNext, Line::Waiting(0), Line::History])
    });
    assert_eq!(s.current(), "a", "a fold does not change what is shown");
    // A closed heading is a stop of the arrow keys.
    s.keys("up");
    assert_eq!((heading(&mut s), s.current()), (None, "c".into()));
    s.keys("down right");
    assert_eq!(heading(&mut s), Some(Line::History));
    s.panel
        .read_with(s.cx, |p, _| assert_eq!(p.lines.last(), Some(&today)));
    let (stage, run) = ("queue:Up next", "queue:day:Today");
    let left = |s: &mut Stage, what: &'static str| s.cx.debug_bounds(what).expect(what).left();
    assert_eq!(left(&mut s, run) - left(&mut s, stage), crate::rows::step());
}

/// A small picture that is on screen stays when the store is full: the oldest off screen go.
#[gpui_kit::test]
fn the_small_pictures_on_screen_stay_when_there_are_too_many(cx: &mut TestAppContext) {
    let mut s = open(cx, 1200.0);
    let dir = std::env::temp_dir().join(format!("graft-queue-thumbs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = |n: usize| dir.join(format!("{n}.png"));
    for n in 0..5 {
        image::RgbImage::from_pixel(8, 8, image::Rgb([90, 140, 200]))
            .save(file(n))
            .unwrap();
    }
    let ask = |s: &mut Stage, numbers: std::ops::Range<usize>| {
        s.panel.update(s.cx, |p, cx| {
            for n in numbers {
                p.thumb(&file(n), cx);
            }
        });
        s.cx.run_until_parked();
    };
    // Five on screen in every draw, among them the first that were read.
    for round in 0..3 {
        s.draw();
        ask(&mut s, 0..5);
        ask(&mut s, 5 + round * 95..100 + round * 95);
    }
    s.draw();
    ask(&mut s, 0..5);
    s.panel.update(s.cx, |p, cx| {
        // More than the store holds.
        for n in 400..420 {
            p.thumb(&file(n), cx);
        }
        for n in 0..5 {
            assert!(
                p.thumb(&file(n), cx).is_some(),
                "the picture of {n} is on screen and was dropped"
            );
        }
        assert!(p.thumbs.len() <= 300, "{} kept", p.thumbs.len());
        assert!(
            p.thumbs.contains_key(&file(250)),
            "the newer ones off screen stay"
        );
        assert!(
            !p.thumbs.contains_key(&file(5)),
            "the oldest off screen went"
        );
    });
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The runs that ended get their batch in one pass over the history, however many they are.
#[gpui_kit::test]
fn the_history_is_gone_through_once_for_all_runs_of_a_batch(cx: &mut TestAppContext) {
    const LISTED: usize = 5000;
    const RUNS: usize = 30;
    let mut s = open(cx, 1200.0);
    batch(&mut s, RUNS as u32, &[JobStatus::Succeeded; RUNS]);
    let tagged = |s: &mut Stage| {
        s.panel.read_with(s.cx, |p, _| {
            let of = |n: usize| {
                p.history
                    .find(&format!("b{n}"))
                    .expect("listed")
                    .batch
                    .clone()
            };
            (1..=RUNS).map(of).collect::<Vec<_>>()
        })
    };
    let before = tagged(&mut s);
    assert!(before.iter().all(Option::is_some));
    s.panel.update(s.cx, |p, cx| {
        // Older runs, in front of those of the batch.
        for n in 0..LISTED - RUNS {
            p.history.record(crate::queue::Past {
                id: format!("old{n}"),
                ..Default::default()
            });
        }
        p.history.looked = 0;
        p.batches_changed(cx);
        assert!(
            p.history.looked <= LISTED,
            "{} runs looked at for {LISTED} listed",
            p.history.looked
        );
    });
    assert_eq!(tagged(&mut s), before, "the same list");
}
