//! How often what moves is drawn again: with the display, or about 30 times a second while a run on this PC uses the
//! graphics card, or when frames come late. Each redraw of a moving part draws the whole window on the card, so at the
//! slow pace everything that moves does so at the same moments ([`next_beat`]).

use gpui_kit::*;
use graft_tokens::activity as act;
use std::collections::HashSet;
use std::time::{Duration, Instant};

/// Frames are judged by the second. A longer pause is none of theirs: nobody saw the window.
const SECOND: Duration = Duration::from_secs(1);
/// So many good seconds in a row bring the full pace back.
const GOOD: u32 = 2;

/// Why what moves has the pace it has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reason {
    /// The full pace: nothing speaks against it.
    #[default]
    Free,
    /// A run on this PC uses the graphics card.
    Run,
    /// Frames came late.
    Late,
}

impl Reason {
    /// As the frame log says it: about how many redraws a second, and why.
    pub fn words(self) -> &'static str {
        match self {
            Reason::Free => "pace=60 reason=free",
            Reason::Run => "pace=30 reason=run",
            Reason::Late => "pace=30 reason=late",
        }
    }
}

/// The frames of the second that is being judged.
struct Frames {
    since: Instant,
    last: Instant,
    all: u32,
    late: u32,
}

#[derive(Default)]
struct Pace {
    run: bool,
    late: bool,
    good: u32,
    frames: Option<Frames>,
    /// The beats of the slow pace count from here.
    start: Option<Instant>,
    /// The views to draw at the next beat.
    waiting: HashSet<EntityId>,
}

impl Global for Pace {}

impl Pace {
    fn reason(&self) -> Reason {
        match (self.run, self.late) {
            (true, _) => Reason::Run,
            (_, true) => Reason::Late,
            _ => Reason::Free,
        }
    }

    /// A frame of what moves was drawn, later than it should have been or not.
    fn seen(&mut self, now: Instant, late: bool) {
        let gone = |f: &Frames| now - f.last >= SECOND;
        if self.frames.as_ref().is_some_and(gone) {
            self.frames = None;
            return;
        }
        let new = Frames {
            since: now,
            last: now,
            all: 0,
            late: 0,
        };
        let f = self.frames.get_or_insert(new);
        f.last = now;
        f.all += 1;
        f.late += u32::from(late);
        if now - f.since < SECOND {
            return;
        }
        // One late frame now and then is no sign.
        let bad = f.late * 3 >= f.all;
        self.frames = None;
        self.good = if bad { 0 } else { self.good + 1 };
        self.late = bad || (self.late && self.good < GOOD);
    }

    /// How long until the next beat.
    fn wait(&mut self, now: Instant) -> Duration {
        let beat = act::MOTION_PACE_SLOW.as_nanos();
        let into = (now - *self.start.get_or_insert(now)).as_nanos() % beat;
        Duration::from_nanos((beat - into) as u64)
    }
}

pub fn reason(cx: &App) -> Reason {
    cx.try_global::<Pace>().map_or(Reason::Free, Pace::reason)
}

/// Whether what moves keeps to the beats of the slow pace.
pub fn slow(cx: &App) -> bool {
    reason(cx) != Reason::Free
}

fn change(cx: &mut App, f: impl FnOnce(&mut Pace)) {
    let pace = cx.default_global::<Pace>();
    let before = pace.reason();
    f(pace);
    let now = pace.reason();
    if now != before {
        crate::frames::paced(now);
    }
}

/// Whether a run on this PC uses the graphics card now.
pub fn set_run(run: bool, cx: &mut App) {
    if cx.try_global::<Pace>().is_some_and(|p| p.run) != run {
        change(cx, |p| p.run = run);
    }
}

/// A frame of what moves was drawn, `late` or in time.
pub fn seen(late: bool, cx: &mut App) {
    let now = cx.background_executor().now();
    change(cx, |p| p.seen(now, late));
}

/// Nothing moves any more: the second that began is not judged.
pub fn rest(cx: &mut App) {
    cx.default_global::<Pace>().frames = None;
}

/// At the slow pace, how long until the next beat: what changes anyway waits for it, and is drawn with the rest.
pub fn until_beat(cx: &mut App) -> Option<Duration> {
    let now = cx.background_executor().now();
    slow(cx).then(|| cx.default_global::<Pace>().wait(now))
}

/// Draws `view` again at the next beat, together with all others that wait for it; how long that is from now.
pub fn next_beat(view: EntityId, cx: &mut App) -> Duration {
    let now = cx.background_executor().now();
    let pace = cx.default_global::<Pace>();
    let wait = pace.wait(now);
    let first = pace.waiting.is_empty();
    pace.waiting.insert(view);
    if first {
        let timer = cx.background_executor().timer(wait);
        cx.spawn(async move |cx| {
            timer.await;
            cx.update(|cx| {
                for view in std::mem::take(&mut cx.default_global::<Pace>().waiting) {
                    cx.notify(view);
                }
            });
        })
        .detach();
    }
    wait
}

#[cfg(test)]
mod tests {
    use super::{Pace, Reason, next_beat, set_run};
    use gpui_kit::{
        AppContext as _, Context, IntoElement, ParentElement as _, Render, TestAppContext,
        VisualTestContext, Window, div, px,
    };
    use std::time::{Duration, Instant};

    /// The pace after `seconds` of frames each `ms` apart, late or not.
    fn after(pace: &mut Pace, now: &mut Instant, seconds: f32, ms: u64, late: bool) -> Reason {
        for _ in 0..(seconds * 1000.0) as u64 / ms {
            *now += Duration::from_millis(ms);
            pace.seen(*now, late);
        }
        pace.reason()
    }

    #[test]
    fn a_second_of_late_frames_slows_and_two_good_ones_bring_it_back() {
        let (mut pace, mut now) = (Pace::default(), Instant::now());
        assert_eq!(after(&mut pace, &mut now, 5.0, 16, false), Reason::Free);
        assert_eq!(after(&mut pace, &mut now, 2.1, 50, true), Reason::Late);
        assert_eq!(
            after(&mut pace, &mut now, 1.5, 33, false),
            Reason::Late,
            "one good second"
        );
        assert_eq!(
            after(&mut pace, &mut now, 2.0, 33, false),
            Reason::Free,
            "two"
        );
        // A run comes first, and ends as it found it.
        pace.run = true;
        assert_eq!(pace.reason(), Reason::Run);
        assert_eq!(after(&mut pace, &mut now, 2.1, 50, true), Reason::Run);
        pace.run = false;
        assert_eq!(pace.reason(), Reason::Late);
    }

    #[test]
    fn a_late_frame_now_and_then_or_a_window_nobody_saw_slows_nothing() {
        let (mut pace, mut now) = (Pace::default(), Instant::now());
        for _ in 0..40 {
            after(&mut pace, &mut now, 0.1, 50, true);
            assert_eq!(after(&mut pace, &mut now, 0.2, 16, false), Reason::Free);
        }
        for _ in 0..5 {
            assert_eq!(after(&mut pace, &mut now, 60.0, 60_000, true), Reason::Free);
        }
    }

    #[test]
    fn the_beats_are_thirty_a_second() {
        let (mut pace, start) = (Pace::default(), Instant::now());
        pace.wait(start);
        let at = |pace: &mut Pace, ms: u64| {
            let now = start + Duration::from_millis(ms);
            (now + pace.wait(now) - start).as_micros()
        };
        assert_eq!(
            [0, 20, 33, 34, 66, 990].map(|ms| at(&mut pace, ms)),
            [33_333, 33_333, 33_333, 66_666, 66_666, 999_990]
        );
    }

    struct Busy;

    impl Render for Busy {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().child(crate::spinner::spinner(px(16.0), gpui_kit::white()))
        }
    }

    /// A spinner turns at the same pace, at the moments the rest of the window moves.
    #[gpui_kit::test]
    fn a_spinner_keeps_to_the_beats(cx: &mut TestAppContext) {
        let (_, cx) = cx.add_window_view(|_, _| Busy);
        cx.update(|_, cx| cx.set_reduce_motion(false));
        cx.run_until_parked();
        let mut second = |run: bool| {
            cx.update(|window, cx| {
                set_run(run, cx);
                window.refresh();
            });
            cx.run_until_parked();
            let painted =
                |cx: &mut VisualTestContext| cx.update(|_, cx| crate::spinner::painted(cx));
            let before = painted(cx);
            for _ in 0..1000 {
                cx.executor().advance_clock(Duration::from_millis(1));
                cx.run_until_parked();
            }
            painted(cx) - before
        };
        let free = second(false);
        assert!(free > 70, "{free}");
        let run = second(true);
        assert!((29..=31).contains(&run), "{run}");
        let free = second(false);
        assert!(free > 70, "{free} once the run is over");
    }

    #[gpui_kit::test]
    fn all_that_waits_for_a_beat_is_drawn_at_once(cx: &mut TestAppContext) {
        let views = [cx.new(|_| 0), cx.new(|_| 0)];
        let told = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let _watch = views.clone().map(|view| {
            let told = told.clone();
            cx.update(|cx| {
                cx.observe(&view, move |_, cx| {
                    told.borrow_mut().push(cx.background_executor().now())
                })
            })
        });
        let wait =
            |cx: &mut TestAppContext, n: usize| cx.update(|cx| next_beat(views[n].entity_id(), cx));
        wait(cx, 0);
        cx.executor().advance_clock(Duration::from_millis(9));
        wait(cx, 1);
        wait(cx, 0);
        cx.executor().advance_clock(Duration::from_millis(50));
        cx.run_until_parked();
        let told = told.borrow();
        assert_eq!(told.len(), 2, "each of them once");
        assert_eq!(told[0], told[1]);
    }
}
