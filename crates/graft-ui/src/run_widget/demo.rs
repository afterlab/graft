//! The widget in every state it can have, made by hand: for the tests and the pictures (`dev_app --run-widget FILE`).

use gpui_kit::*;
use std::cell::RefCell;
use std::rc::Rc;

use super::act::RunActions;
use super::state::{Act, Live, Nothing, Phase, RunState, Share};
use super::{Hint, RunWidget};

/// Every made-up state by name, in the order of the design's table.
pub(crate) const SCENES: &[&str] = &[
    "ready",
    "count",
    "same",
    "room",
    "blocked",
    "python",
    "preparing",
    "one",
    "batch",
    "added",
    "stop",
    "stop-others",
    "stopping",
    "stopped",
    "let-go",
    "pausing",
    "paused",
    "paused-empty",
    "disk",
    "until",
    "until-stop",
    "done",
    "nothing",
    "repeats",
    "failed",
    "failed-one",
    "engine",
    "behind",
    "list",
    "too-many",
    "endless",
    "hint-stop",
    "hint-plus",
    "hint-menu",
];

/// Remembers what was pressed.
#[derive(Default)]
pub(super) struct Pressed(pub Rc<RefCell<Vec<Act>>>);

impl RunActions for Pressed {
    fn act(&self, act: Act, _: &mut Window, _: &mut App) {
        self.0.borrow_mut().push(act);
    }
}

fn state(name: &str) -> Option<RunState> {
    let share = |part: f32| Share::of(part, 298.0);
    let live = |done: u32, total: Option<u32>| Live {
        done,
        total,
        node: Some("Sampler".into()),
        doing: Some("step 12 of 30".into()),
        so_far: Some("2 h 54 min so far".into()),
        left: Some("about 5 h left".into()),
        share: share(0.36),
        ..Live::default()
    };
    let (count, phase) = match name {
        "ready" => (1, Phase::Ready),
        "count" => (
            12,
            Phase::Before {
                runs: 12,
                seeds: true,
                about: Some("about 15 min".into()),
                room: None,
            },
        ),
        "room" => (
            380,
            Phase::Before {
                runs: 380,
                seeds: true,
                about: None,
                room: Some(200),
            },
        ),
        "same" => (
            12,
            Phase::Same {
                runs: 12,
                seed: true,
            },
        ),
        "blocked" => (
            1,
            Phase::Blocked {
                title: "3 models are missing".into(),
                place: "Anima base and 2 more".into(),
                show: true,
                repair: false,
                coming: false,
            },
        ),
        "python" => (
            12,
            Phase::Waiting {
                runs: 12,
                setup: true,
            },
        ),
        "preparing" => (
            12,
            Phase::Live(Live {
                node: Some("Anima model".into()),
                doing: Some("loading".into()),
                so_far: Some("0:14".into()),
                left: None,
                share: Share::Unknown,
                ..live(0, Some(12))
            }),
        ),
        "one" => (
            1,
            Phase::Live(Live {
                left: Some("about 20 s left".into()),
                so_far: Some("0:14".into()),
                share: share(0.4),
                ..live(0, Some(1))
            }),
        ),
        "batch" | "hint-stop" => (
            380,
            Phase::Live(Live {
                failed: 1,
                ..live(136, Some(380))
            }),
        ),
        "added" => (
            12,
            Phase::Live(Live {
                left: Some("about 5.5 h left".into()),
                added: Some(12),
                share: share(0.35),
                ..live(136, Some(392))
            }),
        ),
        "stop" | "stop-others" => (
            12,
            Phase::Live(Live {
                share: share(0.35),
                others: if name == "stop" { 0 } else { 24 },
                ..live(136, Some(392))
            }),
        ),
        "stopping" => (
            12,
            Phase::Stopping {
                run: Some(137),
                since: "0:03".into(),
                share: share(0.35),
            },
        ),
        "stopped" => (
            12,
            Phase::Stopped {
                at: 137,
                left: 256,
                held: true,
                failed: 0,
                share: share(0.35),
            },
        ),
        "let-go" => (12, Phase::LetGo { runs: 256 }),
        "pausing" => (
            380,
            Phase::Live(Live {
                pausing: true,
                ..live(136, Some(380))
            }),
        ),
        "paused-empty" => (
            1,
            Phase::Paused {
                at: 1,
                left: 0,
                added: None,
                failed: 0,
                agent: false,
                fault: None,
                disk: None,
                share: Share::Unknown,
            },
        ),
        "nothing" | "repeats" => (
            12,
            Phase::Finished {
                runs: 12,
                took: "0.1 s".into(),
                nothing: Some(match name {
                    "nothing" => Nothing::Known { seed: true },
                    _ => Nothing::Repeats { seed: true },
                }),
            },
        ),
        "paused" | "disk" | "no-python" => (
            12,
            Phase::Paused {
                at: 137,
                left: 255,
                added: None,
                failed: 0,
                agent: false,
                fault: (name == "no-python").then_some(true),
                disk: (name == "disk").then(|| "1.8 GB".into()),
                share: share(0.35),
            },
        ),
        "until" | "until-stop" => (
            12,
            Phase::Live(Live {
                left: None,
                so_far: Some("39 min so far".into()),
                share: share(0.4),
                ..live(47, None)
            }),
        ),
        "done" => (
            380,
            Phase::Finished {
                runs: 380,
                took: "8 h 11 min".into(),
                nothing: None,
            },
        ),
        "failed" => (
            380,
            Phase::Failed {
                failed: 3,
                done: 377,
                cancelled: 0,
                why: None,
            },
        ),
        "failed-one" => (
            1,
            Phase::Failed {
                failed: 1,
                done: 0,
                cancelled: 0,
                why: Some("Out of memory while decoding the picture".into()),
            },
        ),
        "engine" => (1, Phase::NoEngine { stopped: true }),
        "behind" => (
            4,
            Phase::Live(Live {
                behind: true,
                so_far: None,
                left: None,
                share: Share::Unknown,
                ..live(0, Some(4))
            }),
        ),
        "list" | "too-many" | "endless" | "hint-plus" | "hint-menu" => (380, Phase::Ready),
        _ => return None,
    };
    Some(RunState {
        count,
        last: Some(380),
        phase,
    })
}

impl RunWidget {
    /// Shows a made-up state from now on: nothing of the app reaches the widget any more. The presses it takes.
    pub(crate) fn show_scene(
        &mut self,
        name: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Rc<RefCell<Vec<Act>>>> {
        let state = state(name)?;
        let pressed = Rc::default();
        self.actions = Rc::new(Pressed(Rc::clone(&pressed)));
        self.feed = None;
        self.hush();
        (self.asking, self.list, self.too_many, self.endless) = (false, false, false, false);
        self.pressed = None;
        self.to_canvas(window, cx);
        self.state = state;
        self.show(self.state.count, window, cx);
        self.changed(cx);
        match name {
            "stop" | "stop-others" | "until-stop" => self.ask_stop(window, cx),
            "list" => self.focus_count(window, cx),
            "too-many" => {
                self.focus_count(window, cx);
                self.input
                    .update(cx, |s, cx| s.set_value("73800", window, cx));
                self.too_many = true;
            }
            "endless" => self.endless = true,
            "hint-stop" => self.hint = Some(Hint::Deck("Stop")),
            "hint-plus" => self.hint = Some(Hint::Plus),
            "hint-menu" => self.hint = Some(Hint::Menu),
            _ => {}
        }
        cx.notify();
        Some(pressed)
    }

    /// `dev_app --run-widget FILE`: the file names a state and a place ("batch top_left") and is read again and again,
    /// so that one window makes every picture.
    #[cfg(feature = "dev")]
    pub(crate) fn follow_scenes(
        &mut self,
        file: std::path::PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        cx.spawn_in(window, async move |this, cx| {
            let mut last = String::new();
            loop {
                let text = std::fs::read_to_string(&file).unwrap_or_default();
                if text != last {
                    let mut words = text.split_whitespace();
                    let (scene, dock) = (words.next().unwrap_or("ready"), words.next());
                    let dock = dock.and_then(|d| serde_json::from_value(d.into()).ok());
                    let there = this.update_in(cx, |this, window, cx| {
                        if let Some(dock) = dock {
                            this.canvas.update(cx, |c, cx| c.set_run_dock(dock, cx));
                        }
                        if this.show_scene(scene, window, cx).is_none() {
                            eprintln!("run widget: {scene:?} is none of {SCENES:?}");
                        }
                    });
                    if there.is_err() {
                        break;
                    }
                    last = text;
                }
                cx.background_executor()
                    .timer(graft_tokens::timing::DEV_FEED_INTERVAL)
                    .await;
            }
        })
        .detach();
    }
}
