//! The widget driven through the real window: what stands where, what a press does, and how often it draws.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Duration;

use gpui_kit::component::Root;
use gpui_kit::{
    AppContext as _, Bounds, Entity, KeyUpEvent, Keystroke, Modifiers, Pixels, TestAppContext,
    VisualTestContext, point, px, size,
};
use graft_core::EngineEvent;
use graft_engine::{JobBatch, JobId, JobStatus, NodeRunState, RunEvent};

use super::demo::SCENES;
use super::state::{Act, Glyph, Phase};
use super::{Hint, RunWidget, pill};
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, RunBlock, RunDock};
use crate::layout_store::LayoutStore;
use crate::panels::PanelKind;
use crate::shell::Shell;

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

struct Bench<'a> {
    shell: Entity<Shell>,
    widget: Entity<RunWidget>,
    events: async_channel::Sender<EngineEvent>,
    cx: &'a mut VisualTestContext,
    _dir: Dir,
}

/// The window without an engine: the engine's events are the test's.
fn bench<'a>(name: &str, cx: &'a mut TestAppContext) -> Bench<'a> {
    let dir = Dir(std::env::temp_dir().join(format!("graft-run-{name}-{}", std::process::id())));
    std::fs::remove_dir_all(&dir.0).ok();
    std::fs::create_dir_all(dir.0.join("ui")).expect("a temporary folder");
    let (events, heard) = async_channel::unbounded();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
        // The deck stands at its full height at once; how it opens has its own test.
        cx.set_reduce_motion(true);
    });
    let mut shell = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, Some(heard), cx));
        let store = LayoutStore::in_data_dir(&dir.0);
        let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    let shell = shell.expect("the window made its shell");
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    cx.run_until_parked();
    let widget = shell
        .read_with(cx, |s, _| s.run_widget.clone())
        .expect("the widget");
    Bench {
        shell,
        widget,
        events,
        cx,
        _dir: dir,
    }
}

type Presses = Rc<RefCell<Vec<Act>>>;

impl Bench<'_> {
    fn scene(&mut self, name: &str) -> Presses {
        let presses = self
            .widget
            .update_in(self.cx, |w, window, cx| w.show_scene(name, window, cx));
        self.cx.run_until_parked();
        presses.unwrap_or_else(|| panic!("no state {name}"))
    }

    fn dock(&mut self, dock: RunDock) {
        self.shell.update(self.cx, |s, cx| {
            s.graph_do(cx, |c, cx| {
                // The minimap gives way: every place is the widget's.
                c.set_minimap_enabled(false, cx);
                c.set_controls_shown(false, cx);
                c.set_run_dock(dock, cx);
            })
        });
        self.cx.run_until_parked();
    }

    fn bounds(&mut self, what: &'static str) -> Option<Bounds<Pixels>> {
        self.cx.debug_bounds(what)
    }

    fn click(&mut self, what: &'static str) {
        let at = self
            .bounds(what)
            .unwrap_or_else(|| panic!("no {what}"))
            .center();
        self.cx.simulate_click(at, Modifiers::none());
        self.cx.run_until_parked();
    }

    /// A key going down and up again: a button answers when it goes up.
    fn press(&mut self, keys: &'static str) {
        for key in keys.split(' ') {
            self.cx.simulate_keystrokes(key);
            let keystroke = Keystroke::parse(key).unwrap();
            self.cx.simulate_event(KeyUpEvent { keystroke });
            self.cx.run_until_parked();
        }
    }

    fn wait(&mut self, time: Duration) {
        self.cx.executor().advance_clock(time);
        self.cx.run_until_parked();
    }

    fn count(&mut self) -> u32 {
        self.shell.read_with(self.cx, |s, cx| s.run_count(cx))
    }

    fn phase(&mut self) -> Phase {
        self.widget.read_with(self.cx, |w, _| w.state.phase.clone())
    }

    fn tell(&mut self, run: RunEvent) {
        self.events.send_blocking(EngineEvent::Run { run }).unwrap();
    }

    fn queue(&mut self, runs: u32) {
        for n in 1..=runs {
            self.tell(RunEvent::JobQueued {
                job: job(n),
                batch: (runs > 1).then(|| JobBatch {
                    first: job(1),
                    index: n,
                    total: runs,
                }),
            });
        }
    }

    fn finish(&mut self, n: u32, status: JobStatus) {
        self.tell(RunEvent::JobStarted { job: job(n) });
        self.tell(RunEvent::JobFinished {
            job: job(n),
            status,
            outputs: Vec::new(),
            error: None,
        });
    }
}

fn job(n: u32) -> JobId {
    JobId(format!("j{n}"))
}

/// One long run has no ended run to go by: the widget and the status bar say the sampler's own estimate.
#[gpui_kit::test]
fn one_long_run_says_the_time_left_of_its_sampler(cx: &mut TestAppContext) {
    let mut b = bench("one-long-run", cx);
    b.queue(1);
    b.tell(RunEvent::JobStarted { job: job(1) });
    let step = |step| RunEvent::NodeProgress {
        job: job(1),
        node: "sampler".into(),
        step,
        total: 40,
        activity: String::new(),
        message: None,
    };
    b.tell(step(1));
    b.wait(Duration::from_secs(1));
    // The board measures the pace on the real clock.
    std::thread::sleep(Duration::from_millis(600));
    b.tell(step(2));
    b.wait(Duration::from_secs(1));
    let said = match b.phase() {
        Phase::Live(live) => live.left.map(|l| l.to_string()),
        other => panic!("{other:?}"),
    };
    let bar = b.shell.read_with(b.cx, |s, cx| {
        s.run_shown(cx).and_then(|(segment, _)| segment.left)
    });
    assert!(
        said.as_deref().is_some_and(|l| l.ends_with("s left")),
        "{said:?}"
    );
    assert_eq!(said, bar);
}

/// A start of Python and a load of a model are said by name, in the widget and in the status bar.
#[gpui_kit::test]
fn a_worker_that_starts_and_a_model_that_loads_are_said(cx: &mut TestAppContext) {
    let mut b = bench("start-load", cx);
    b.queue(1);
    b.tell(RunEvent::JobStarted { job: job(1) });
    for (activity, words) in [("start", "Starting Python"), ("load", "loading")] {
        b.tell(RunEvent::NodeProgress {
            job: job(1),
            node: "sampler".into(),
            step: 0,
            total: 0,
            activity: activity.into(),
            message: None,
        });
        b.wait(Duration::from_secs(1));
        let doing = match b.phase() {
            Phase::Live(live) => live.doing.map(|d| d.to_string()),
            other => panic!("{other:?}"),
        };
        assert_eq!(doing.as_deref(), Some(words));
        let bar = b.shell.read_with(b.cx, |s, cx| s.run_shown(cx)).unwrap().0;
        assert!(bar.text.ends_with(words), "{}", bar.text);
    }
}

/// The Run button stands still: its place is the same in every state, in all eight places, and what is there never
/// stops anything.
#[gpui_kit::test]
fn run_never_moves_and_never_stops(cx: &mut TestAppContext) {
    let mut b = bench("place", cx);
    for dock in RunDock::ALL {
        b.dock(dock);
        b.scene("ready");
        let place = b.bounds("run-widget-run").expect("a Run button");
        for scene in SCENES {
            let presses = b.scene(scene);
            b.wait(Duration::from_millis(400));
            assert_eq!(b.bounds("run-widget-run"), Some(place), "{dock:?} {scene}");
            b.cx.simulate_click(place.center(), Modifiers::none());
            b.cx.run_until_parked();
            let want: &[Act] = match *scene {
                "blocked" => &[Act::ShowBlocker],
                // Nothing can run without an engine, and a number that is too large is not used.
                "engine" | "too-many" => &[],
                "endless" => &[Act::RunUntilStopped],
                _ => &[Act::Run],
            };
            assert_eq!(*presses.borrow(), want, "{dock:?} {scene}");
        }
    }
}

/// The deck grows away from the canvas edge and stays inside the canvas.
#[gpui_kit::test]
fn the_deck_grows_away_from_the_edge(cx: &mut TestAppContext) {
    let mut b = bench("deck", cx);
    for (w, h) in [(1600.0, 1000.0), (1100.0, 700.0)] {
        b.cx.simulate_resize(size(px(w), px(h)));
        for dock in RunDock::ALL {
            b.dock(dock);
            b.scene("batch");
            b.wait(Duration::from_millis(400));
            let run = b.bounds("run-widget-run").unwrap();
            let deck = b.bounds("run-widget-deck").unwrap();
            let canvas = b
                .shell
                .read_with(b.cx, |s, cx| s.panels.graph().read(cx).canvas_bounds())
                .unwrap();
            assert!(canvas.contains(&deck.origin), "{dock:?}");
            assert!(
                canvas.contains(&point(deck.right(), deck.bottom())),
                "{dock:?}"
            );
            match dock {
                RunDock::Left => assert!(deck.left() > run.right()),
                RunDock::Right => assert!(deck.right() < run.left()),
                _ if dock.grows_up() => assert!(deck.bottom() < run.top(), "{dock:?}"),
                _ => assert!(deck.top() > run.bottom(), "{dock:?}"),
            }
        }
    }
}

/// The deck opens in one short movement, and nothing but its height changes.
#[gpui_kit::test]
fn the_deck_opens_without_moving_the_row(cx: &mut TestAppContext) {
    let mut b = bench("opens", cx);
    b.cx.update(|_, cx| cx.set_reduce_motion(false));
    b.scene("ready");
    let run = b.bounds("run-widget-run");
    b.scene("batch");
    let mut heights = Vec::new();
    for _ in 0..12 {
        b.wait(Duration::from_millis(16));
        // The next frame, which the test's window does not ask for by itself.
        b.widget.update(b.cx, |_, cx| cx.notify());
        b.cx.update(|window, cx| window.draw(cx).clear(cx));
        heights.push(b.bounds("run-widget-deck").unwrap().size.height);
        assert_eq!(b.bounds("run-widget-run"), run);
    }
    assert!(heights.is_sorted(), "{heights:?}");
    let full = crate::theme::scaled(pill::DECK + pill::BAR);
    assert!(
        heights[0] > Pixels::ZERO && heights[0] < full,
        "{heights:?}"
    );
    assert_eq!(heights.last(), Some(&full));
}

#[gpui_kit::test]
fn a_double_click_on_run_is_one_press(cx: &mut TestAppContext) {
    let mut b = bench("double", cx);
    let presses = b.scene("batch");
    b.click("run-widget-run");
    b.click("run-widget-run");
    assert_eq!(*presses.borrow(), [Act::Run]);
    b.wait(Duration::from_secs(1));
    b.click("run-widget-run");
    assert_eq!(*presses.borrow(), [Act::Run, Act::Run]);
}

#[gpui_kit::test]
fn a_batch_never_stops_by_one_click(cx: &mut TestAppContext) {
    let mut b = bench("stop", cx);
    let presses = b.scene("batch");
    let (stop, run) = (b.bounds("run-widget-stop"), b.bounds("run-widget-run"));
    assert!(!stop.unwrap().intersects(&run.unwrap()));
    b.click("run-widget-stop");
    // In the middle of the window, whatever edge the widget is at.
    let at = b.bounds("ask").expect("a question").center();
    assert!(
        (at.x - px(800.0)).abs() < px(1.0) && (at.y - px(500.0)).abs() < px(1.0),
        "{at:?}"
    );
    // A second click in the same place is beside the question: it closes, and stops nothing.
    let same = stop.unwrap().center();
    b.cx.simulate_click(same, Modifiers::none());
    b.cx.run_until_parked();
    assert!(b.bounds("ask").is_none() && presses.borrow().is_empty());
    b.click("run-widget-stop");
    b.click("ask-main");
    assert_eq!(*presses.borrow(), [Act::StopThis]);
    b.click("run-widget-stop");
    b.click("ask-all");
    assert_eq!(*presses.borrow(), [Act::StopThis, Act::StopAll]);
}

/// The runs go on while the question is open: it counts with them, and goes when there is nothing left to choose.
#[gpui_kit::test]
fn the_question_of_stop_follows_the_runs(cx: &mut TestAppContext) {
    let mut b = bench("follows", cx);
    b.queue(3);
    b.wait(pill::EVERY);
    b.click("run-widget-stop");
    let title = |b: &mut Bench| {
        b.cx.update(|window, cx| crate::dialog::asked(window, cx))
            .map(|a| a.0)
    };
    assert_eq!(
        title(&mut b).as_deref(),
        Some("Stop run 1 of 3, or all 3 that are left?")
    );
    b.finish(1, JobStatus::Succeeded);
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    assert_eq!(
        title(&mut b).as_deref(),
        Some("Stop run 2 of 3, or all 2 that are left?")
    );
    b.finish(2, JobStatus::Succeeded);
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    assert_eq!(title(&mut b), None, "one run is left: nothing to choose");
}

#[gpui_kit::test]
fn one_run_stops_at_once(cx: &mut TestAppContext) {
    let mut b = bench("one", cx);
    let presses = b.scene("one");
    b.click("run-widget-stop");
    assert_eq!(*presses.borrow(), [Act::StopAll]);
}

#[gpui_kit::test]
fn the_keyboard_answers_stop(cx: &mut TestAppContext) {
    let mut b = bench("keys", cx);
    let presses = b.scene("batch");
    b.press("ctrl-.");
    assert!(presses.borrow().is_empty(), "the shortcut asks too");
    b.press("enter");
    assert_eq!(*presses.borrow(), [Act::StopThis]);
    b.press("ctrl-.");
    b.press("shift-tab enter");
    assert_eq!(*presses.borrow(), [Act::StopThis, Act::StopAll]);
    b.press("ctrl-.");
    b.press("escape");
    assert!(b.bounds("ask").is_none());
    assert_eq!(presses.borrow().len(), 2, "Escape stops nothing");
}

#[gpui_kit::test]
fn plus_doubles_and_goes_on_while_it_is_held(cx: &mut TestAppContext) {
    let mut b = bench("plus", cx);
    for want in [2, 4, 8] {
        b.click("run-widget-plus");
        assert_eq!(b.count(), want);
    }
    b.click("run-widget-minus");
    assert_eq!(b.count(), 4);
    let plus = b.bounds("run-widget-plus").unwrap().center();
    b.cx.simulate_mouse_down(plus, gpui_kit::MouseButton::Left, Modifiers::none());
    b.wait(pill::HOLD_DELAY);
    b.wait(pill::HOLD_REPEAT);
    b.cx.simulate_mouse_up(plus, gpui_kit::MouseButton::Left, Modifiers::none());
    assert_eq!(b.count(), 32, "the press, and two more while it is held");
    b.wait(Duration::from_secs(2));
    assert_eq!(b.count(), 32);
}

#[gpui_kit::test]
fn typing_replaces_the_number_and_too_many_is_refused(cx: &mut TestAppContext) {
    let mut b = bench("type", cx);
    b.shell.update(b.cx, |s, cx| s.set_run_count(70, cx));
    b.wait(pill::EVERY);
    b.click("run-widget-count");
    b.cx.simulate_input("380");
    b.cx.simulate_keystrokes("enter");
    b.cx.run_until_parked();
    assert_eq!(b.count(), 380);
    b.click("run-widget-count");
    b.cx.simulate_input("73800");
    b.cx.simulate_keystrokes("enter");
    b.cx.run_until_parked();
    assert_eq!(b.count(), 380, "not cut down to the limit");
    let field = |b: &mut Bench| {
        b.widget.read_with(b.cx, |w, cx| {
            (w.input.read(cx).value().to_string(), w.too_many)
        })
    };
    assert_eq!(field(&mut b), ("73800".to_owned(), true));
    b.cx.simulate_keystrokes("escape");
    b.cx.run_until_parked();
    assert_eq!(field(&mut b), ("380".to_owned(), false));
}

/// Going from button to button shows the hint of the one the pointer rests on.
#[gpui_kit::test]
fn each_button_without_a_word_says_what_it_does(cx: &mut TestAppContext) {
    let mut b = bench("hints", cx);
    for (button, hint) in [
        ("run-widget-minus", Some(Hint::Minus)),
        ("run-widget-plus", Some(Hint::Plus)),
        ("run-widget-count", Some(Hint::Count)),
        ("run-widget-menu", Some(Hint::Menu)),
        ("run-widget-run", None),
    ] {
        let at = b.bounds(button).unwrap().center();
        b.cx.simulate_mouse_move(at, None, Modifiers::none());
        assert_eq!(b.widget.read_with(b.cx, |w, _| w.hint), None, "{button}");
        b.wait(pill::HINT_DELAY);
        assert_eq!(b.widget.read_with(b.cx, |w, _| w.hint), hint, "{button}");
    }
}

/// Beside its two buttons the reason of a failure is cut: a rest on it shows all of it.
#[gpui_kit::test]
fn a_cut_reason_can_be_read_whole(cx: &mut TestAppContext) {
    let mut b = bench("reason", cx);
    b.scene("failed-one");
    b.wait(pill::EVERY);
    let at = b.bounds("run-widget-line").unwrap().center();
    b.cx.simulate_mouse_move(at, None, Modifiers::none());
    b.wait(pill::HINT_DELAY);
    let (whole, card) = (
        b.bounds("run-widget-whole").unwrap(),
        b.bounds("run-widget").unwrap(),
    );
    assert!(whole.bottom() <= card.top() && whole.size.width <= card.size.width);
}

#[gpui_kit::test]
fn the_list_sets_the_count_with_one_click(cx: &mut TestAppContext) {
    let mut b = bench("list", cx);
    b.click("run-widget-count");
    assert!(b.bounds("run-widget-list").is_some());
    b.click("run-widget-place-2");
    assert_eq!(b.count(), 10);
    assert!(b.bounds("run-widget-list").is_none(), "a pick closes it");
    let presses = b.scene("list");
    b.click("run-widget-endless");
    assert!(presses.borrow().is_empty(), "choosing starts nothing");
    b.click("run-widget-run");
    assert_eq!(*presses.borrow(), [Act::RunUntilStopped]);
}

#[gpui_kit::test]
fn a_running_batch_can_be_paused_and_stopped(cx: &mut TestAppContext) {
    let mut b = bench("real", cx);
    b.queue(12);
    b.tell(RunEvent::JobStarted { job: job(1) });
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    let glyphs = (b.widget).read_with(b.cx, |w, _| w.deck.as_ref().map(|d| d.glyphs.clone()));
    assert_eq!(glyphs, Some(vec![Glyph::Pause, Glyph::Stop]));
}

#[gpui_kit::test]
fn failures_are_said_whatever_the_last_run_did(cx: &mut TestAppContext) {
    let mut b = bench("failures", cx);
    b.queue(6);
    for n in 1..=6 {
        let failed = n == 2 || n == 4;
        b.finish(
            n,
            if failed {
                JobStatus::Failed
            } else {
                JobStatus::Succeeded
            },
        );
    }
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    let title = (b.widget).read_with(b.cx, |w, _| w.deck.as_ref().unwrap().title.to_string());
    assert_eq!(title, "2 failed");
    // Looked at in the Queue: the message has done its work.
    b.click("run-widget-show");
    b.wait(pill::EVERY);
    assert_eq!(b.phase(), Phase::Ready);
}

/// Between two runs of Run Until Stopped the deck, and Stop in it, stay where they are.
#[gpui_kit::test]
fn until_stopped_goes_on_between_two_runs(cx: &mut TestAppContext) {
    let mut b = bench("between", cx);
    b.shell.update(b.cx, |s, cx| {
        let uid = s.panels.graph().read(cx).active_uid();
        s.until = Some(crate::batch::Until::of(uid));
    });
    b.queue(1);
    // The engine's answer names the batch of the run.
    b.shell.update(b.cx, |s, cx| {
        let tag = crate::runs::BatchTag {
            id: 0,
            index: 1,
            total: None,
        };
        s.bridge.update(cx, |b, cx| b.tag_jobs(&[job(1)], tag, cx));
    });
    b.finish(1, JobStatus::Succeeded);
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    let live =
        |b: &mut Bench| matches!(b.phase(), Phase::Live(l) if l.done == 1 && l.total.is_none());
    assert!(live(&mut b), "{:?}", b.phase());
    assert!(b.bounds("run-widget-stop").is_some());
    b.shell.update(b.cx, |s, cx| {
        s.until = None;
        cx.notify();
    });
    b.wait(pill::EVERY);
    assert!(matches!(b.phase(), Phase::Finished { runs: 1, .. }));
}

/// The first run ever leaves the panels, and so the widget, where they are.
#[gpui_kit::test]
fn the_first_run_does_not_move_the_widget(cx: &mut TestAppContext) {
    let mut b = bench("first", cx);
    let place = b.bounds("run-widget-run");
    b.queue(1);
    b.tell(RunEvent::JobStarted { job: job(1) });
    b.cx.run_until_parked();
    b.wait(Duration::from_secs(1));
    assert!(matches!(b.phase(), Phase::Live(_)));
    assert_eq!(b.bounds("run-widget-run"), place);
    let queue = |s: &Shell, cx: &gpui_kit::App| s.panel_region_open(PanelKind::Queue, cx);
    assert!(!b.shell.read_with(b.cx, queue));
}

/// Neither does a Run that cannot start, which the log has as an error.
#[gpui_kit::test]
fn a_refused_run_does_not_move_the_widget(cx: &mut TestAppContext) {
    let mut b = bench("refused", cx);
    let place = b.bounds("run-widget-run");
    let said = |b: &mut Bench, source: &str| {
        b.tell(RunEvent::Log {
            level: "error".into(),
            source: source.into(),
            message: "Not run: Text needs a value".into(),
        });
        b.wait(Duration::from_secs(1));
        (b.shell).read_with(b.cx, |s, cx| s.panel_region_open(PanelKind::Log, cx))
    };
    assert!(!said(&mut b, "run"));
    assert_eq!(b.bounds("run-widget-run"), place);
    assert!(said(&mut b, "plugins"), "another error opens the Log");
}

/// What keeps the workflow from running stays when only the number of runs is changed.
#[gpui_kit::test]
fn another_count_keeps_the_blocker(cx: &mut TestAppContext) {
    let mut b = bench("blocker", cx);
    b.shell.update(b.cx, |s, cx| {
        let graph = s.panels.graph().read(cx);
        s.blocked = Some(RunBlock {
            text: "Sampler: Latent is not connected (+2 more)".into(),
            path: "n_1".into(),
            details: vec!["Sampler: Latent is not connected".into(); 3],
            action: None,
            stamp: (graph.active_uid(), graph.work_revision()),
        });
        cx.notify();
    });
    b.wait(pill::EVERY);
    let want = Phase::Blocked {
        title: "Latent is not connected".into(),
        place: "Sampler and 2 more".into(),
        show: true,
        repair: false,
        coming: false,
    };
    assert_eq!(b.phase(), want);
    b.click("run-widget-plus");
    b.wait(pill::EVERY);
    assert_eq!((b.count(), b.phase()), (2, want));
    b.events.send_blocking(EngineEvent::ModelsChanged).unwrap();
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    assert_eq!(
        b.phase(),
        Phase::Ready,
        "a model arrived: Run may be tried again"
    );
}

/// Rule 13 of the design: a thousand engine events a second make at most four redraws of the widget, in whichever
/// second one looks.
#[gpui_kit::test]
fn a_thousand_events_a_second_draw_it_four_times(cx: &mut TestAppContext) {
    let mut b = bench("redraw", cx);
    b.queue(380);
    b.tell(RunEvent::JobStarted { job: job(1) });
    b.cx.run_until_parked();
    let now = Rc::new(Cell::new(0u32));
    let drawn = Rc::new(RefCell::new(Vec::new()));
    let (at, seen, widget) = (now.clone(), drawn.clone(), b.widget.clone());
    let _watch =
        (b.cx).update(|_, cx| cx.observe(&widget, move |_, _| seen.borrow_mut().push(at.get())));
    for step in 0..3000u32 {
        now.set(step);
        b.tell(RunEvent::NodeProgress {
            job: job(1),
            node: "sampler".into(),
            step,
            total: 3000,
            activity: "sample".into(),
            message: None,
        });
        b.cx.run_until_parked();
        b.wait(Duration::from_millis(1));
    }
    let drawn = drawn.borrow();
    assert!(drawn.len() >= 6, "it keeps up: {drawn:?}");
    for from in drawn.iter() {
        let second = drawn.iter().filter(|t| (*from..from + 1000).contains(*t));
        assert!(second.count() <= 4, "{drawn:?}");
    }
    let doing = match b.phase() {
        Phase::Live(live) => live.doing,
        other => panic!("{other:?}"),
    };
    assert!(
        doing.is_some_and(|d| d.contains("of 3000")),
        "and it is up to date"
    );
}

/// Events that change nothing the widget shows do not draw it at all.
#[gpui_kit::test]
fn what_it_does_not_show_does_not_draw_it(cx: &mut TestAppContext) {
    let mut b = bench("quiet", cx);
    b.wait(pill::EVERY * 2);
    let notified = Rc::new(Cell::new(0));
    let (seen, widget) = (notified.clone(), b.widget.clone());
    let _watch = (b.cx).update(|_, cx| cx.observe(&widget, move |_, _| seen.set(seen.get() + 1)));
    for n in 0..200 {
        b.tell(RunEvent::Log {
            level: "info".into(),
            source: "engine".into(),
            message: format!("line {n}"),
        });
        b.tell(RunEvent::NodeState {
            job: job(9000),
            node: "x".into(),
            state: NodeRunState::Cached,
        });
        b.wait(Duration::from_millis(5));
    }
    assert_eq!(notified.get(), 0);
}

/// The queue waits for room on the disk: the widget says so with the free space and what is left, as the Queue and the
/// status bar do, and Stop still asks which runs.
#[gpui_kit::test]
fn a_pause_for_disk_space_is_said(cx: &mut TestAppContext) {
    let mut b = bench("disk", cx);
    b.queue(5);
    b.finish(1, JobStatus::Succeeded);
    let storage = |paused: bool| EngineEvent::Storage {
        state: graft_engine::StorageState {
            paused: paused.then(|| graft_engine::QueuePause {
                reason: graft_engine::PauseReason::DiskSpace,
                message: "Paused: disk space.".into(),
                folder: "/data".into(),
                free: 1_800_000_000,
                needed: 10_000_000_000,
                fault: None,
            }),
            ..Default::default()
        },
        removed: Vec::new(),
    };
    b.events.send_blocking(storage(true)).unwrap();
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    let (title, line) = b.widget.read_with(b.cx, |w, _| {
        let deck = w.deck.as_ref().expect("it says why nothing goes");
        (deck.title.to_string(), format!("{:?}", deck.line))
    });
    assert_eq!(title, "Paused, disk low");
    assert!(line.contains("1.8 GB free · 4 left"), "{line}");
    b.click("run-widget-stop");
    assert!(b.bounds("ask").is_some());
    b.press("escape");
    b.events.send_blocking(storage(false)).unwrap();
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    assert!(matches!(b.phase(), Phase::Live(l) if (l.done, l.total) == (1, Some(5))));
}

/// Cancelled in the Queue, not here: the widget has the numbers of the board all the same.
#[gpui_kit::test]
fn runs_cancelled_elsewhere_count_as_stopped(cx: &mut TestAppContext) {
    let mut b = bench("elsewhere", cx);
    b.queue(5);
    b.finish(1, JobStatus::Succeeded);
    b.tell(RunEvent::JobStarted { job: job(2) });
    b.cx.run_until_parked();
    b.shell.update(b.cx, |s, cx| {
        let jobs: Vec<JobId> = (2..=5).map(job).collect();
        s.bridge.update(cx, |b, cx| b.stopping(&jobs, cx));
        cx.notify();
    });
    b.wait(pill::EVERY);
    assert!(
        matches!(b.phase(), Phase::Stopping { run: Some(2), .. }),
        "{:?}",
        b.phase()
    );
    // Several went at once: with the second ended, the third is the one that stops.
    b.tell(RunEvent::JobStarted { job: job(3) });
    b.tell(RunEvent::JobFinished {
        job: job(2),
        status: JobStatus::Cancelled,
        outputs: Vec::new(),
        error: None,
    });
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    assert!(
        matches!(b.phase(), Phase::Stopping { run: Some(3), .. }),
        "{:?}",
        b.phase()
    );
    for n in 3..=5 {
        b.tell(RunEvent::JobFinished {
            job: job(n),
            status: JobStatus::Cancelled,
            outputs: Vec::new(),
            error: None,
        });
    }
    b.cx.run_until_parked();
    b.wait(pill::EVERY);
    assert!(
        matches!(b.phase(), Phase::Stopped { at: 2, left: 4, .. }),
        "{:?}",
        b.phase()
    );
}
