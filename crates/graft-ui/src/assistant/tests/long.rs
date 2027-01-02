//! What a long chat and a chat beside a run cost: copies and redraws are counted.

use super::*;
use gpui_kit::{
    AnyElement, App, Context, IntoElement, ParentElement as _, Render, Styled as _, div,
};
use graft_core::EngineEvent;
use graft_engine::{JobId, JobStatus, NodeRunState, RunEvent};
use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::rc::Rc;

fn call(name: &str, jobs: Value, result: &str) -> Value {
    json!({"part": "tool", "name": name, "step": 0, "arguments": {}, "state": "done", "result": result,
        "pictures": [], "jobs": jobs, "seconds": 0.5})
}

fn turn(n: usize, parts: Vec<Value>) -> Value {
    json!({"entry": "turn", "id": format!("turn-{n}"), "draft": {"text": format!("Question {n}"), "pictures": [], "nodes": []},
        "model": "M", "parts": parts, "end": {"end": "answered"}, "changes": 0, "tokens": 0, "writing_seconds": 0.0})
}

impl Window<'_> {
    /// Shows a chat as its file has it.
    fn stored(&mut self, turns: Vec<Value>) {
        let graph = self.read(|p| p.shown.as_ref().map(|s| s.chat.head.graph.clone()));
        let id = uuid::Uuid::now_v7().to_string();
        let head = json!({"version": 1, "id": id, "graph": graph, "workflow": "w", "title": "long",
            "created": "2026-12-21T10:00:00Z", "updated": "2026-12-21T10:00:00Z"});
        let lines = std::iter::once(head).chain(turns).map(|l| format!("{l}\n"));
        let folder = self.dir.0.join("assistant/chats");
        std::fs::create_dir_all(&folder).expect("a folder");
        std::fs::write(
            folder.join(format!("{id}.jsonl")),
            lines.collect::<String>(),
        )
        .expect("a chat");
        self.act(|p, _, cx| p.open_chat(&id, cx));
        self.until("the chat", |p| {
            p.talk.as_ref().is_some_and(|t| t.chat_id() == id) && !p.rows.is_empty()
        });
        self.cx.executor().advance_clock(tk::chat::EVERY);
        self.cx.run_until_parked();
    }

    fn tell(&mut self, event: EngineEvent) {
        let bridge = self.read(|p| p.bridge.clone());
        bridge.update(self.cx, |b, cx| b.told(event, cx));
        self.cx.run_until_parked();
    }

    fn run(&mut self, run: RunEvent) {
        self.tell(EngineEvent::Run { run });
    }
}

#[gpui_kit::test]
fn a_drawn_row_copies_nothing_of_the_chat(cx: &mut TestAppContext) {
    let mut w = Window::open("copies", vec![script("", vec![Step::say("Yes.")])], cx);
    let calls = |n| {
        let calls = (0..8).map(|_| call("get_graph", json!([]), &"a result ".repeat(200)));
        turn(
            n,
            calls
                .chain([json!({"part": "text", "text": "So it is."})])
                .collect(),
        )
    };
    w.stored((0..30).map(calls).collect());
    assert!(w.read(|p| p.rows.len()) > 90);
    let copies = |w: &mut Window| w.read(|p| p.copies.get());
    let before = copies(&mut w);
    for _ in 0..10 {
        w.act(|_, _, cx| cx.notify());
    }
    assert_eq!(copies(&mut w) - before, 0, "drawn ten times");
    w.act(|p, _, cx| p.refresh(cx));
    assert_eq!(
        copies(&mut w) - before,
        1,
        "one for each change, which all rows share"
    );
}

#[gpui_kit::test]
fn a_chat_is_drawn_again_when_the_card_of_its_run_changes(cx: &mut TestAppContext) {
    let mut w = Window::open("follows", vec![script("", vec![Step::say("Yes.")])], cx);
    let on = format!("{} without this tool.", graft_assistant::GOES_ON);
    w.stored(vec![turn(0, vec![call("run", json!(["j"]), &on)])]);
    let (job, node) = (JobId("j".into()), "n_base".to_owned());
    let progress = |job: &JobId, step| RunEvent::NodeProgress {
        job: job.clone(),
        node: node.clone(),
        step,
        total: 20,
        activity: "Sampling".into(),
        message: None,
    };
    w.run(RunEvent::JobQueued {
        job: job.clone(),
        batch: None,
    });
    w.run(RunEvent::JobStarted { job: job.clone() });
    w.run(RunEvent::NodeState {
        job: job.clone(),
        node: node.clone(),
        state: NodeRunState::Running {
            step: 3,
            total: 20,
            activity: "Sampling".into(),
        },
    });
    // What the panel asks when it opens has been answered.
    w.until("the model", |p| p.model.is_some());
    let drawn = Rc::new(Cell::new(0));
    let (panel, count) = (w.panel.clone(), drawn.clone());
    let _watch =
        w.cx.update(|_, cx| cx.observe(&panel, move |_, _| count.set(count.get() + 1)));
    let other = JobId("other".into());
    for n in 0..10 {
        w.run(RunEvent::Log {
            level: "info".into(),
            source: "worker".into(),
            message: format!("line {n}"),
        });
        w.run(progress(&other, n));
        w.run(progress(&job, 3));
    }
    assert!(
        drawn.get() <= 1,
        "{} for 30 messages; the time may go on by a second",
        drawn.get()
    );
    let changes = |w: &mut Window, event: RunEvent, what: &str| {
        let before = drawn.get();
        w.run(event);
        assert!(drawn.get() > before, "{what}");
    };
    changes(&mut w, progress(&job, 4), "the next step");
    let end = RunEvent::JobFinished {
        job: job.clone(),
        status: JobStatus::Failed,
        outputs: Vec::new(),
        error: None,
    };
    changes(&mut w, end, "the end");
}

/// A part of the chat alone in a window, which counts how often it is drawn.
struct Alone {
    part: fn(&mut App) -> AnyElement,
    drawn: usize,
}

impl Render for Alone {
    fn render(&mut self, _: &mut gpui_kit::Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.drawn += 1;
        div().size_full().child((self.part)(cx))
    }
}

const FRAME: Duration = Duration::from_nanos(1_000_000_000 / 60);

/// A second of a display with 60 pictures.
fn second(cx: &mut VisualTestContext) {
    for _ in 0..60 {
        cx.executor().advance_clock(FRAME);
        cx.run_until_parked();
        cx.update(|window, cx| window.simulate_next_frame(cx));
        cx.run_until_parked();
    }
}

#[gpui_kit::test]
fn what_moves_in_the_chat_keeps_to_the_pace(cx: &mut TestAppContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
    });
    let parts: [(&str, fn(&mut App) -> AnyElement); 3] = [
        ("the mark of a chat at work", |_| {
            let mark = crate::icons::icon(
                crate::icons::Icon::Chat,
                tk::Size::IconSmall,
                tk::ColorRole::Accent,
            );
            crate::moving::pulse(mark).into_any_element()
        }),
        ("a live line", |_| {
            super::super::transcript::line(crate::icons::Icon::Clock, "Thinking about it", true)
                .into_any_element()
        }),
        ("grey shapes", |_| {
            super::super::transcript::skeleton().into_any_element()
        }),
    ];
    for (what, part) in parts {
        let (view, cx) = cx.add_window_view(|_, _| Alone { part, drawn: 0 });
        let mut drawn = |run: bool, still: bool| {
            cx.update(|window, cx| {
                cx.set_reduce_motion(still);
                crate::pace::set_run(run, cx);
                window.refresh();
            });
            second(cx);
            let before = view.read_with(cx, |v, _| v.drawn);
            second(cx);
            view.read_with(cx, |v, _| v.drawn) - before
        };
        let n = drawn(false, false);
        assert!(n >= 59, "{what}: {n} while the card is free");
        let n = drawn(true, false);
        assert!(
            (28..=31).contains(&n),
            "{what}: {n} beside a run on the card"
        );
        assert_eq!(drawn(true, true), 0, "{what}: with reduced motion");
        drawn(false, true);
    }
}

/// The whole window while an answer is written: its words, the line, the tab and the button move at the same moments.
#[gpui_kit::test]
fn beside_a_run_a_working_chat_draws_the_window_thirty_times_a_second(cx: &mut TestAppContext) {
    let mut w = Window::open(
        "beside-a-run",
        vec![script("", vec![slow(Step::say(&LONG.repeat(20)))])],
        cx,
    );
    w.cx.update(|_, cx| cx.set_reduce_motion(false));
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    let at: Rc<RefCell<BTreeSet<Instant>>> = Rc::default();
    let (panel, shell) = (w.panel.clone(), w.shell.clone());
    let note = || {
        let seen = at.clone();
        move |cx: &mut App| {
            let now = cx.background_executor().now();
            seen.borrow_mut().insert(now);
        }
    };
    let (of_panel, of_shell) = (note(), note());
    let _panel = (w.cx).update(|_, cx| cx.observe(&panel, move |_, cx| of_panel(cx)));
    let _shell = (w.cx).update(|_, cx| cx.observe(&shell, move |_, cx| of_shell(cx)));
    let drawn = |w: &mut Window, run: bool| {
        w.cx.update(|_, cx| crate::pace::set_run(run, cx));
        second(w.cx);
        at.borrow_mut().clear();
        second(w.cx);
        at.borrow().len()
    };
    let free = drawn(&mut w, false);
    let beside = drawn(&mut w, true);
    assert!(w.read(|p| p.running()), "it still writes");
    assert!(free >= 59, "{free} while the card is free");
    assert!(
        (28..=32).contains(&beside),
        "{beside} beside a run on the card"
    );
    w.keys("escape");
    w.ended();
}
