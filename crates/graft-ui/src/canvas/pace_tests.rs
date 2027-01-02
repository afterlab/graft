//! How often what moves on the canvas is drawn again, counted on a made-up clock: on displays of every speed, beside a run
//! that uses the graphics card, and where frames come late.

use super::parts_tests::{catalog, one};
use super::stage::Stage;
use gpui_kit::{DisplayId, TestAppContext};
use graft_engine::{JobId, JobStatus, NodeRunState, RunEvent};
use serde_json::json;
use std::time::Duration;

const SAMPLER: &str = "graft.core@1.0/Sampler";
const WORDS: &str = "graft.std@1.0/String";

fn open<'a>(ty: &str, cx: &'a mut TestAppContext) -> Stage<'a> {
    let doc = one(&ty.parse().expect("a type"), json!({}));
    let mut stage = Stage::open(doc, Some(catalog()), cx);
    stage.cx.update(|_, cx| cx.set_reduce_motion(false));
    stage.look([100.0, 100.0], 1.0);
    redraws(&mut stage, SECOND / 10, hertz(60));
    stage
}

fn tell(stage: &mut Stage, event: RunEvent) {
    stage.act(|v, _, cx| v.on_run_event(&event, None, cx));
}

fn state(stage: &mut Stage, state: NodeRunState) {
    tell(stage, RunEvent::NodeState { job: JobId("j".into()), node: "n_node".into(), state });
}

/// The one node runs.
fn run(stage: &mut Stage) {
    tell(stage, RunEvent::JobStarted { job: JobId("j".into()) });
    state(stage, NodeRunState::Running { step: 0, total: 0, activity: String::new() });
}

/// How often what moves is drawn in `time`, while the window gets a frame each `gap`.
fn redraws(stage: &mut Stage, time: Duration, gap: Duration) -> usize {
    let count = |stage: &Stage| stage.view.read_with(stage.cx, |v, _| v.moves);
    let before = count(stage);
    for _ in 0..(time.as_secs_f64() / gap.as_secs_f64()).round() as u32 {
        stage.cx.executor().advance_clock(gap);
        stage.cx.run_until_parked();
        stage.cx.update(|window, cx| window.simulate_next_frame(cx));
        stage.cx.run_until_parked();
    }
    count(stage) - before
}

const SECOND: Duration = Duration::from_secs(1);

fn hertz(n: u32) -> Duration {
    SECOND / n
}

/// The window is on a display of this speed; `told`: the system says so.
fn display(stage: &mut Stage, n: u32, told: bool) {
    stage.cx.simulate_display_refresh_interval_change(DisplayId::new(1), told.then(|| hertz(n)));
    stage.cx.run_until_parked();
}

#[gpui_kit::test]
fn a_slower_display_gets_every_refresh_within_a_second(cx: &mut TestAppContext) {
    for told in [true, false] {
        let mut stage = open(WORDS, cx);
        run(&mut stage);
        display(&mut stage, 144, told);
        redraws(&mut stage, SECOND, hertz(144));
        let fast = redraws(&mut stage, SECOND, hertz(144));
        assert!((71..=73).contains(&fast), "every second refresh at 144 Hz, not {fast} (told: {told})");
        display(&mut stage, 60, told);
        redraws(&mut stage, SECOND, hertz(60));
        let slow = redraws(&mut stage, SECOND, hertz(60));
        assert!((59..=61).contains(&slow), "every refresh at 60 Hz, not {slow} (told: {told})");
        display(&mut stage, 144, told);
        redraws(&mut stage, SECOND, hertz(144));
        let again = redraws(&mut stage, SECOND, hertz(144));
        assert!((71..=73).contains(&again), "and back, not {again} (told: {told})");
    }
}

#[gpui_kit::test]
fn beside_a_run_on_the_card_what_moves_is_drawn_thirty_times_a_second(cx: &mut TestAppContext) {
    for n in [60, 120, 144, 240] {
        let mut stage = open(SAMPLER, cx);
        display(&mut stage, n, true);
        assert_eq!(redraws(&mut stage, SECOND, hertz(n)), 0, "nothing moves at rest");
        run(&mut stage);
        let moved = redraws(&mut stage, SECOND, hertz(n));
        assert!((28..=31).contains(&moved), "{moved} redraws a second at {n} Hz");
        // The next node does not use the card.
        stage.act(|v, _, cx| v.open_workflow(one(&WORDS.parse().unwrap(), json!({})), None, cx));
        stage.look([100.0, 100.0], 1.0);
        state(&mut stage, NodeRunState::Done { ms: 1 });
        run_other(&mut stage);
        redraws(&mut stage, SECOND, hertz(n));
        let moved = redraws(&mut stage, SECOND, hertz(n));
        assert!((59..=73).contains(&moved), "{moved} redraws a second at {n} Hz once the card is free");
    }
}

/// A node of the workflow on screen that needs no card.
fn run_other(stage: &mut Stage) {
    let job = JobId("other".into());
    tell(stage, RunEvent::JobStarted { job: job.clone() });
    tell(stage, RunEvent::NodeState { job, node: "n_node".into(), state: NodeRunState::Running { step: 0, total: 0, activity: String::new() } });
}

/// Whatever tab is on screen, and until the run is over, however it ends.
#[gpui_kit::test]
fn a_run_of_another_tab_counts_until_it_ends(cx: &mut TestAppContext) {
    for status in [JobStatus::Succeeded, JobStatus::Failed, JobStatus::Cancelled] {
        let mut stage = open(SAMPLER, cx);
        run(&mut stage);
        stage.act(|v, _, cx| v.open_workflow(one(&WORDS.parse().unwrap(), json!({})), None, cx));
        stage.look([100.0, 100.0], 1.0);
        run_other(&mut stage);
        let moved = redraws(&mut stage, SECOND, hertz(60));
        assert!((28..=31).contains(&moved), "{moved} while the other one runs");
        tell(&mut stage, RunEvent::JobFinished { job: JobId("j".into()), status, outputs: Vec::new(), error: None });
        let moved = redraws(&mut stage, SECOND, hertz(60));
        assert!((59..=61).contains(&moved), "{moved} after it");
    }
}

/// Another program has the card: frames come late.
#[gpui_kit::test]
fn late_frames_slow_the_motion_until_two_good_seconds(cx: &mut TestAppContext) {
    let mut stage = open(WORDS, cx);
    run(&mut stage);
    let late = Duration::from_millis(80);
    redraws(&mut stage, SECOND / 2, late);
    let moved = redraws(&mut stage, SECOND / 2, hertz(60));
    assert!(moved >= 29, "{moved}: half a second of it is nothing yet");
    // At the slow pace a test window draws at once, so nothing is late there.
    redraws(&mut stage, SECOND * 6 / 5, late);
    let moved = redraws(&mut stage, SECOND, hertz(60));
    assert!((28..=31).contains(&moved), "{moved} in the first good second");
    redraws(&mut stage, SECOND * 2, hertz(60));
    let moved = redraws(&mut stage, SECOND, hertz(60));
    assert!((59..=61).contains(&moved), "{moved} after good ones");
}

#[gpui_kit::test]
fn with_reduced_motion_a_run_on_the_card_asks_for_no_frame(cx: &mut TestAppContext) {
    let mut stage = open(SAMPLER, cx);
    stage.cx.update(|_, cx| cx.set_reduce_motion(true));
    run(&mut stage);
    redraws(&mut stage, SECOND / 10, hertz(60));
    assert_eq!(redraws(&mut stage, SECOND, hertz(60)), 0);
    assert_eq!(stage.cx.update(|window, cx| window.simulate_next_frame(cx)), 0, "nothing waits for one");
}
