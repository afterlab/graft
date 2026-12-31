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
        Root::new(panel, window, cx)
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
