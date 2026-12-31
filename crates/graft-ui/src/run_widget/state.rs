//! What the Run widget shows, as plain data: where the runs of the workflow on screen stand ([`Phase`]) and the words
//! and buttons its deck has for that ([`deck`]). Nothing here reads the app, so every state can be made by hand.

use gpui_kit::SharedString;
use std::time::Duration;

/// All that is told to the widget from outside. It draws again only when this changes.
#[derive(Clone, Debug, PartialEq)]
pub struct RunState {
    /// How many runs the next press of Run queues.
    pub count: u32,
    /// The last number of runs used that the list of counts does not have by itself.
    pub last: Option<u32>,
    pub phase: Phase,
}

impl Default for RunState {
    fn default() -> Self {
        Self {
            count: 1,
            last: None,
            phase: Phase::Ready,
        }
    }
}

/// `Before`, `Same` and `Paused`, and `Stopped` with `held` runs, wait for an engine that tells them: only the made-up
/// states have them.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(not(any(test, feature = "dev")), allow(dead_code))]
pub enum Phase {
    /// Nothing to say: no deck.
    Ready,
    /// More than one run is asked for: what is known before they start.
    Before {
        about: Option<SharedString>,
    },
    /// More than one run is asked for and nothing varies between them.
    Same {
        runs: u32,
    },
    /// The workflow cannot run: what is missing, and where.
    Blocked {
        title: SharedString,
        place: SharedString,
    },
    /// The runs wait for the Python setup (`setup`), or for another answer.
    Waiting {
        runs: u32,
        setup: bool,
    },
    Live(Live),
    /// Stop was pressed; the engine has not ended the run yet.
    Stopping {
        run: Option<u32>,
        since: SharedString,
        share: Share,
    },
    /// Stopped with runs left: kept for Resume (`held`), or cancelled.
    Stopped {
        at: u32,
        left: u32,
        held: bool,
        share: Share,
    },
    Paused {
        at: u32,
        left: u32,
        /// The free space, when the engine paused because the disk is nearly full.
        disk: Option<SharedString>,
        share: Share,
    },
    Finished {
        runs: u32,
        took: SharedString,
    },
    /// `why`: the reason, when a single run failed.
    Failed {
        failed: u32,
        done: u32,
        cancelled: u32,
        why: Option<SharedString>,
    },
    /// `stopped`: there was an engine, and it went away.
    NoEngine {
        stopped: bool,
    },
}

/// Runs that go or wait.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Live {
    /// Runs that ended, the number of the one that goes, and all of them (none: run until stopped).
    pub done: u32,
    pub now: Option<u32>,
    pub total: Option<u32>,
    pub failed: u32,
    /// The node that works and what it does.
    pub node: Option<SharedString>,
    pub doing: Option<SharedString>,
    pub so_far: Option<SharedString>,
    pub left: Option<SharedString>,
    pub share: Share,
    /// Runs added a moment ago.
    pub added: Option<u32>,
    /// None of these runs has started: others go first.
    pub behind: bool,
    /// Run until stopped was told to end with this run.
    pub last: bool,
}

impl Live {
    /// The number of the run that goes now.
    pub fn at(&self) -> u32 {
        let next = self.now.unwrap_or(self.done + 1);
        self.total.map_or(next, |t| next.min(t.max(1)))
    }

    /// Runs not ended, the one that goes included.
    pub fn rest(&self) -> u32 {
        self.total.map_or(1, |t| t.saturating_sub(self.done).max(1))
    }

    /// Stop has to ask which runs.
    pub fn asks(&self) -> bool {
        self.rest() > 1 || (self.total.is_none() && !self.last)
    }

    fn place(&self) -> String {
        match self.total {
            Some(total) => format!("{} of {total}", self.at()),
            None => format!("Run {}", self.at()),
        }
    }
}

/// How much of the bar is full, in thousandths; none while nothing can be counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Share {
    #[default]
    Unknown,
    Part(u16),
}

impl Share {
    /// `part` of 1, no finer than the `pixels` the bar is long.
    pub fn of(part: f32, pixels: f32) -> Self {
        let pixels = pixels.max(1.0);
        let whole = (part.clamp(0.0, 1.0) * pixels).round() / pixels;
        Share::Part((whole * 1000.0).round() as u16)
    }

    pub fn part(self) -> Option<f32> {
        match self {
            Share::Part(p) => Some(f32::from(p) / 1000.0),
            Share::Unknown => None,
        }
    }
}

/// Everything the widget's buttons ask for, but for counting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Act {
    /// Queue the workflow on screen as often as the count says.
    Run,
    RunUntilStopped,
    /// End the run that goes; the next one starts.
    StopThis,
    /// End the run that goes and take back every run of this workflow that waits.
    StopAll,
    /// Run until stopped: this run is the last one.
    StopAfterThis,
    Pause,
    Resume,
    /// Give up the runs that are held.
    LetGo,
    /// Take back the runs that were added last.
    UndoAdd,
    VarySeed,
    /// Go to what keeps the workflow from running.
    ShowBlocker,
    SetUp,
    ShowFailed,
    RunFailedAgain,
    ShowResults,
    OpenOutputFolder,
    RestartEngine,
    /// The deck's message was read.
    Close,
}

/// The sign before the words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Done,
    Warn,
    Error,
}

/// A button with a word.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub act: Act,
    pub label: SharedString,
    pub play: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glyph {
    Pause,
    Stop,
    /// The cross; `None` closes the choice of Stop.
    Close(Option<Act>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    /// Muted words.
    Plain(SharedString),
    /// "3 failed": a click shows them.
    Failed(SharedString),
    Bright(SharedString),
    /// A word to click.
    Link(Act, SharedString),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar {
    pub share: Share,
    /// Grey: nothing goes on.
    pub held: bool,
}

/// The upper deck: its sign, its words, its buttons and the bar under it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Deck {
    pub mark: Option<Mark>,
    pub title: SharedString,
    /// The title is a quiet note.
    pub quiet: bool,
    pub time: Option<SharedString>,
    /// The time is an estimate of what is left (bright), and it can be switched to the time so far.
    pub time_left: bool,
    pub time_turns: bool,
    /// The second line; a deck without one is lower.
    pub line: Vec<Piece>,
    /// A click on the second line.
    pub line_act: Option<Act>,
    pub words: Vec<Word>,
    pub glyphs: Vec<Glyph>,
    pub bar: Option<Bar>,
}

fn runs(n: u32) -> String {
    match n {
        1 => "1 run".to_owned(),
        n => format!("{n} runs"),
    }
}

fn word(act: Act, label: impl Into<SharedString>) -> Word {
    Word {
        act,
        label: label.into(),
        play: false,
    }
}

/// The choice Stop gives for these runs: the first word is the milder one.
fn choice(phase: &Phase) -> Option<Deck> {
    let mut deck = Deck {
        title: "Stop".into(),
        glyphs: vec![Glyph::Close(None)],
        ..Deck::default()
    };
    match phase {
        Phase::Live(live) => {
            deck.line = vec![Piece::Plain(live.place().into())];
            deck.words = match live.total {
                Some(_) => vec![
                    word(Act::StopThis, "This run"),
                    word(Act::StopAll, format!("All {} left", live.rest())),
                ],
                None => vec![
                    word(Act::StopAfterThis, "After this run"),
                    word(Act::StopAll, "Now"),
                ],
            };
            deck.bar = Some(Bar {
                share: live.share,
                held: false,
            });
        }
        Phase::Waiting { runs: n, .. } => {
            deck.line = vec![Piece::Plain(format!("{} waiting", runs(*n)).into())];
            deck.words = vec![word(Act::StopAll, format!("All {n}"))];
        }
        Phase::Paused {
            at,
            left,
            share,
            disk: _,
        } => {
            deck.line = vec![Piece::Plain(format!("Paused at {at}").into())];
            deck.words = vec![word(Act::StopAll, format!("All {left} left"))];
            deck.bar = Some(Bar {
                share: *share,
                held: true,
            });
        }
        _ => return None,
    }
    Some(deck)
}

/// Stop asks which runs before it stops any.
pub fn stop_asks(phase: &Phase) -> bool {
    match phase {
        Phase::Live(live) => live.asks(),
        Phase::Waiting { runs, .. } => *runs > 1,
        Phase::Paused { left, .. } => *left > 1,
        _ => false,
    }
}

fn live_deck(live: &Live, so_far: bool) -> Deck {
    let one = live.total == Some(1);
    let title = match (one, live.behind) {
        (true, false) => "Running".to_owned(),
        (true, true) => "Waiting".to_owned(),
        // Before the first run has shown a step it reads as a start: "Run 1 of 12".
        (false, _) if live.done == 0 && live.share.part().is_none_or(|p| p == 0.0) => {
            match live.total {
                Some(total) => format!("Run 1 of {total}"),
                None => live.place(),
            }
        }
        _ => live.place(),
    };
    let mut line = Vec::new();
    if let Some(n) = live.added {
        line.push(Piece::Bright(format!("{n} added").into()));
        line.push(Piece::Link(Act::UndoAdd, "Undo".into()));
    } else {
        if live.failed > 0 {
            line.push(Piece::Failed(format!("{} failed", live.failed).into()));
        }
        let mut plain: Vec<SharedString> = Vec::new();
        match (live.total, live.last) {
            (_, true) => plain.push("Last run".into()),
            (None, false) => plain.push("Until stopped".into()),
            _ => {}
        }
        if live.behind {
            plain.push("Other runs go first".into());
        } else {
            plain.extend(live.node.clone());
            plain.extend(live.doing.clone());
        }
        if plain.is_empty() && line.is_empty() {
            plain.push("Getting ready".into());
        }
        line.extend(plain.into_iter().map(Piece::Plain));
    }
    let left = live.left.clone().filter(|_| !so_far);
    Deck {
        title: title.into(),
        time_left: left.is_some(),
        time_turns: live.left.is_some() && live.so_far.is_some(),
        time: left.or_else(|| live.so_far.clone()),
        line,
        glyphs: match one {
            true => vec![Glyph::Stop],
            false => vec![Glyph::Pause, Glyph::Stop],
        },
        bar: Some(Bar {
            share: live.share,
            held: live.behind,
        }),
        ..Deck::default()
    }
}

/// The deck for a phase: none when there is nothing to say. `stopping` opens the choice of Stop, `so_far` shows the
/// time so far in place of the time left. A button the app cannot serve (`can`) is not there.
pub fn deck(
    phase: &Phase,
    stopping: bool,
    so_far: bool,
    can: &dyn Fn(Act) -> bool,
) -> Option<Deck> {
    let mut deck = match stopping.then(|| choice(phase)).flatten() {
        Some(choice) => choice,
        None => words(phase, so_far)?,
    };
    deck.words.retain(|w| can(w.act));
    deck.glyphs.retain(|g| match g {
        Glyph::Pause => can(Act::Pause),
        Glyph::Stop => can(Act::StopAll),
        Glyph::Close(act) => act.is_none_or(can),
    });
    deck.line
        .retain(|p| !matches!(p, Piece::Link(act, _) if !can(*act)));
    deck.line_act = deck.line_act.filter(|a| can(*a));
    // Failures stay until they were looked at or run again; without the second button the cross closes them.
    if matches!(phase, Phase::Failed { .. }) && !can(Act::RunFailedAgain) {
        deck.glyphs.push(Glyph::Close(Some(Act::Close)));
    }
    Some(deck)
}

fn words(phase: &Phase, so_far: bool) -> Option<Deck> {
    let plain = |text: String| vec![Piece::Plain(text.into())];
    let resume = |label: String| Word {
        act: Act::Resume,
        label: label.into(),
        play: true,
    };
    let held = |share: &Share| {
        Some(Bar {
            share: *share,
            held: true,
        })
    };
    Some(match phase {
        Phase::Ready => return None,
        Phase::Before { about } => Deck {
            title: "New seed each run".into(),
            quiet: true,
            time: about.clone(),
            ..Deck::default()
        },
        Phase::Same { runs } => Deck {
            mark: Some(Mark::Warn),
            title: format!("All {runs} are the same").into(),
            words: vec![word(Act::VarySeed, "Vary the seed")],
            ..Deck::default()
        },
        Phase::Blocked { title, place } => Deck {
            mark: Some(Mark::Error),
            title: title.clone(),
            line: match place.is_empty() {
                true => Vec::new(),
                false => vec![Piece::Plain(place.clone())],
            },
            words: vec![word(Act::ShowBlocker, "Show")],
            ..Deck::default()
        },
        Phase::Waiting { runs: n, setup } => Deck {
            title: match setup {
                true => "Waiting for Python setup".into(),
                false => "Waiting for your answer".into(),
            },
            line: plain(match n {
                1 => "The run starts when it is ready".to_owned(),
                n => format!("{n} runs start when it is ready"),
            }),
            words: match setup {
                true => vec![word(Act::SetUp, "Set up")],
                false => Vec::new(),
            },
            glyphs: vec![Glyph::Stop],
            ..Deck::default()
        },
        Phase::Live(live) => live_deck(live, so_far),
        Phase::Stopping { run, since, share } => Deck {
            title: match run {
                Some(run) => format!("Stopping run {run}").into(),
                None => "Stopping".into(),
            },
            time: Some(since.clone()),
            line: plain("It ends after the current step".to_owned()),
            bar: held(share),
            ..Deck::default()
        },
        Phase::Stopped {
            at,
            left,
            held: kept,
            share,
        } => Deck {
            title: match (at, left) {
                (1, 0 | 1) => "Stopped".into(),
                _ => format!("Stopped at {at}").into(),
            },
            line: match (left, kept) {
                (0, _) | (1, false) => Vec::new(),
                (n, true) => plain(format!("{} left", runs(*n))),
                (n, false) => plain(format!("{} cancelled", runs(*n))),
            },
            words: match kept {
                true => vec![resume(format!("Resume {left}"))],
                false => Vec::new(),
            },
            glyphs: vec![Glyph::Close(Some(match kept {
                true => Act::LetGo,
                false => Act::Close,
            }))],
            bar: held(share),
            ..Deck::default()
        },
        Phase::Paused {
            at,
            left,
            disk,
            share,
        } => Deck {
            mark: disk.is_some().then_some(Mark::Warn),
            title: match disk {
                Some(_) => "Paused, disk low".into(),
                None => format!("Paused at {at}").into(),
            },
            line: plain(match disk {
                Some(free) => format!("{free} free · {left} left"),
                None => format!("{} left", runs(*left)),
            }),
            line_act: disk.is_some().then_some(Act::OpenOutputFolder),
            words: vec![resume("Resume".to_owned())],
            glyphs: vec![Glyph::Stop],
            bar: held(share),
            ..Deck::default()
        },
        Phase::Finished { runs: n, took } => Deck {
            mark: Some(Mark::Done),
            title: format!("{} done", runs(*n)).into(),
            time: Some(took.clone()),
            words: vec![word(Act::ShowResults, "Show")],
            ..Deck::default()
        },
        Phase::Failed {
            failed,
            done,
            cancelled,
            why,
        } => Deck {
            mark: Some(Mark::Error),
            title: match (failed, done + cancelled) {
                (1, 0) => "The run failed".into(),
                (n, _) => format!("{n} failed").into(),
            },
            line: match why {
                Some(why) if *failed == 1 && done + cancelled == 0 => {
                    vec![Piece::Plain(why.clone())]
                }
                _ if *cancelled > 0 => plain(format!("{done} done · {cancelled} cancelled")),
                _ => plain(format!("{done} done")),
            },
            words: vec![
                word(Act::ShowFailed, "Show"),
                match failed {
                    1 => word(Act::RunFailedAgain, "Run again"),
                    n => word(Act::RunFailedAgain, format!("Run {n} again")),
                },
            ],
            glyphs: Vec::new(),
            ..Deck::default()
        },
        Phase::NoEngine { stopped } => Deck {
            mark: Some(Mark::Error),
            title: match stopped {
                true => "The engine stopped".into(),
                false => "No engine is attached".into(),
            },
            words: vec![word(Act::RestartEngine, "Restart")],
            ..Deck::default()
        },
    })
}

/// "0:14", from ten minutes on "39 min", then "8 h 11 min".
pub fn clock(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..600 => format!("{}:{:02}", s / 60, s % 60),
        600..3600 => format!("{} min", s / 60),
        _ => hours(s / 60),
    }
}

fn hours(minutes: u64) -> String {
    match minutes % 60 {
        0 => format!("{} h", minutes / 60),
        m => format!("{} h {m} min", minutes / 60),
    }
}

/// How long something took: "0.4 s", "42 s", "3 min 10 s", "39 min", "8 h 11 min".
pub fn took(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0 => format!("{:.1} s", d.as_secs_f32()),
        1..60 => format!("{s} s"),
        60..600 if !s.is_multiple_of(60) => format!("{} min {} s", s / 60, s % 60),
        60..3600 => format!("{} min", s / 60),
        _ => hours(s / 60),
    }
}

/// An estimate, no finer than it is good for: to 5 s under a minute, to a minute under an hour, to 5 minutes under
/// two hours, then to half an hour.
pub fn about(d: Duration) -> String {
    let s = d.as_secs_f64();
    let to = |step: f64| ((s / step).round() * step) as u64;
    match s {
        s if s < 57.5 => format!("about {} s", to(5.0).max(5)),
        s if s < 3570.0 => format!("about {} min", to(60.0).max(60) / 60),
        s if s < 7200.0 => format!("about {}", hours(to(300.0) / 60)),
        _ => {
            let halves = to(1800.0) / 1800;
            match halves % 2 {
                0 => format!("about {} h", halves / 2),
                _ => format!("about {}.5 h", halves / 2),
            }
        }
    }
}

/// "about 40 min left": a rough time, the same words wherever it is said.
pub fn left(ms: u64) -> String {
    format!("{} left", about(Duration::from_millis(ms)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    fn batch(done: u32, total: u32) -> Phase {
        Phase::Live(Live {
            done,
            total: Some(total),
            share: Share::of(done as f32 / total as f32, 300.0),
            ..Live::default()
        })
    }

    fn all(_: Act) -> bool {
        true
    }

    fn labels(deck: &Deck) -> Vec<String> {
        deck.words.iter().map(|w| w.label.to_string()).collect()
    }

    #[test]
    fn stop_of_a_batch_asks_and_counts_the_run_that_goes() {
        let phase = batch(136, 392);
        assert!(stop_asks(&phase) && !stop_asks(&batch(0, 1)));
        let deck = deck(&phase, true, false, &all).unwrap();
        assert_eq!(labels(&deck), ["This run", "All 256 left"]);
        assert_eq!(deck.glyphs, [Glyph::Close(None)]);
        assert_eq!(deck.line, [Piece::Plain("137 of 392".into())]);
    }

    #[test]
    fn a_button_the_app_cannot_serve_is_not_there() {
        let phase = batch(136, 380);
        let without = deck(&phase, false, false, &|a| a != Act::Pause).unwrap();
        assert_eq!(without.glyphs, [Glyph::Stop]);
        let failed = Phase::Failed {
            failed: 3,
            done: 377,
            cancelled: 0,
            why: None,
        };
        let stopped = Phase::Failed {
            failed: 3,
            done: 10,
            cancelled: 7,
            why: None,
        };
        assert_eq!(
            deck(&stopped, false, false, &all).unwrap().line,
            [Piece::Plain("10 done · 7 cancelled".into())]
        );
        let shown = deck(&failed, false, false, &|a| a != Act::RunFailedAgain).unwrap();
        assert_eq!(labels(&shown), ["Show"]);
        assert_eq!(shown.glyphs, [Glyph::Close(Some(Act::Close))]);
        let shown = deck(&failed, false, false, &all).unwrap();
        assert_eq!(labels(&shown), ["Show", "Run 3 again"]);
        let mut live = Live {
            done: 136,
            total: Some(392),
            added: Some(12),
            ..Live::default()
        };
        let added = deck(&Phase::Live(live.clone()), false, false, &|a| {
            a != Act::UndoAdd
        });
        assert_eq!(added.unwrap().line, [Piece::Bright("12 added".into())]);
        live.added = None;
        assert_eq!((live.at(), live.rest()), (137, 256));
    }

    #[test]
    fn times_are_no_finer_than_they_are_good_for() {
        let s = Duration::from_secs;
        let texts = |f: fn(Duration) -> String, secs: &[u64]| -> Vec<String> {
            secs.iter().map(|n| f(s(*n))).collect()
        };
        assert_eq!(
            texts(about, &[1, 22, 58, 900, 3590, 5000, 18_100, 19_900]),
            [
                "about 5 s",
                "about 20 s",
                "about 1 min",
                "about 15 min",
                "about 1 h",
                "about 1 h 25 min",
                "about 5 h",
                "about 5.5 h"
            ]
        );
        assert_eq!(
            texts(clock, &[14, 599, 2345, 29_460]),
            ["0:14", "9:59", "39 min", "8 h 11 min"]
        );
        assert_eq!(
            texts(took, &[42, 190, 2345, 29_460]),
            ["42 s", "3 min 10 s", "39 min", "8 h 11 min"]
        );
    }

    #[test]
    fn the_bar_moves_by_whole_pixels() {
        assert_eq!(Share::of(0.3601, 298.0), Share::of(0.3602, 298.0));
        assert_ne!(Share::of(0.36, 298.0), Share::of(0.364, 298.0));
        assert_eq!(Share::of(2.0, 298.0).part(), Some(1.0));
    }
}
