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

#[derive(Clone, Debug, PartialEq)]
pub enum Phase {
    /// Nothing to say: no deck.
    Ready,
    /// More than one run is asked for: what is known before they start.
    Before {
        runs: u32,
        /// Each run gets another seed (else it is not known whether they differ).
        seeds: bool,
        about: Option<SharedString>,
        /// The disk has room for about so many of them only.
        room: Option<u32>,
    },
    /// More than one run is asked for and nothing varies between them.
    Same {
        runs: u32,
        /// There is a seed to vary.
        seed: bool,
    },
    /// The workflow cannot run: what is missing, and where.
    Blocked {
        title: SharedString,
        place: SharedString,
        /// There is a node, or a place that fixes it, to go to.
        show: bool,
        /// Graft's own parts are missing: the button repairs them.
        repair: bool,
        /// What is missing is on its way.
        coming: bool,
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
        failed: u32,
        share: Share,
    },
    /// Held runs were let go a moment ago: it can be undone.
    LetGo {
        runs: u32,
    },
    /// With nothing `left`, new runs wait too.
    Paused {
        at: u32,
        left: u32,
        added: Option<u32>,
        failed: u32,
        /// An agent paused the queue.
        agent: bool,
        /// The runs cannot go on: Python does not start (true), or two had the same error.
        fault: Option<bool>,
        /// The free space, when the engine paused because the disk is nearly full.
        disk: Option<SharedString>,
        share: Share,
    },
    Finished {
        runs: u32,
        took: SharedString,
        nothing: Option<Nothing>,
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

/// Why runs ended that made nothing new.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nothing {
    /// Every result was there from an earlier run.
    Known { seed: bool },
    /// Run until stopped ended after one run: the next would be the same.
    Repeats { seed: bool },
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
    /// The queue pauses when this run has ended.
    pub pausing: bool,
    /// Runs of other workflows, of agents and of the command line that go or wait.
    pub others: u32,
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
    /// The same for the runs of every workflow and of every client.
    StopEverything,
    /// Run until stopped: this run is the last one.
    StopAfterThis,
    Pause,
    Resume,
    /// Give up the runs that are held.
    LetGo,
    /// Keep them after all.
    KeepHeld,
    /// Take back the runs that were added last.
    UndoAdd,
    VarySeed,
    /// Go to what keeps the workflow from running.
    ShowBlocker,
    SetUp,
    ShowFailed,
    /// The run that shows why the queue stopped.
    ShowFault,
    RunFailedAgain,
    ShowResults,
    OpenOutputFolder,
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
    /// The same in fewer words, for the short card.
    pub brief: Option<SharedString>,
    pub play: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Glyph {
    Pause,
    Stop,
    /// The cross.
    Close(Act),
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
    /// The title in fewer words, for the short card of a narrow canvas.
    pub brief: Option<SharedString>,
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
        brief: None,
        play: false,
    }
}

impl Word {
    fn or(mut self, brief: impl Into<SharedString>) -> Self {
        self.brief = Some(brief.into());
        self
    }
}

/// What Stop asks when more than one run would end.
#[derive(Clone, Debug, PartialEq)]
pub struct StopAsks {
    pub title: String,
    pub text: String,
    /// The milder answer: the keyboard starts on it.
    pub main: (Act, String),
    /// The others, each with the name of its button.
    pub others: Vec<(&'static str, Act, String)>,
}

/// The question of Stop about these runs; none when one press is enough.
pub fn stop_question(phase: &Phase) -> Option<StopAsks> {
    if !stop_asks(phase) {
        return None;
    }
    let all = |n: u32| (Act::StopAll, format!("Stop All {n}"));
    let kept = "What the runs saved stays, and Resume brings back the ones that had not ended.";
    Some(match phase {
        Phase::Live(live) => {
            let (title, text, main, all) = match live.total {
                Some(total) => {
                    let n = live.rest();
                    (
                        format!(
                            "Stop run {} of {total}, or all {n} that are left?",
                            live.at()
                        ),
                        format!("After this run the next one starts. {kept}"),
                        (Act::StopThis, "Stop This Run".to_owned()),
                        all(n),
                    )
                }
                None => (
                    format!("Stop after run {}, or now?", live.at()),
                    "Until then it goes on by itself. What the runs saved stays.".to_owned(),
                    (Act::StopAfterThis, "Stop After This Run".to_owned()),
                    (Act::StopAll, "Stop Now".to_owned()),
                ),
            };
            let mut others = vec![("all", all.0, all.1)];
            let mut text = text;
            // The runs of the others only stop when they are named.
            if live.others > 0 {
                text.push_str(&format!(
                    " {} of other workflows or agents {} too: Stop Every Run ends those as well.",
                    runs(live.others),
                    if live.others == 1 {
                        "waits or goes"
                    } else {
                        "wait or go"
                    }
                ));
                others.insert(
                    0,
                    ("every", Act::StopEverything, "Stop Every Run".to_owned()),
                );
            }
            StopAsks {
                title,
                text,
                main,
                others,
            }
        }
        Phase::Waiting { runs: n, .. } => StopAsks {
            title: format!("Stop the {n} runs that wait?"),
            text: "None of them has started. Resume brings them back.".to_owned(),
            main: all(*n),
            others: Vec::new(),
        },
        Phase::Paused { left: n, .. } => StopAsks {
            title: format!("Stop the {n} runs that are left?"),
            text: kept.to_owned(),
            main: all(*n),
            others: Vec::new(),
        },
        _ => return None,
    })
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

/// "3 failed" and "8 runs left".
fn left_after(failed: u32, left: u32) -> Vec<Piece> {
    let failed = (failed > 0).then(|| Piece::Failed(format!("{failed} failed").into()));
    let left = Piece::Plain(format!("{} left", runs(left)).into());
    failed.into_iter().chain([left]).collect()
}

fn added(runs: u32) -> Vec<Piece> {
    vec![
        Piece::Bright(format!("{runs} added").into()),
        Piece::Link(Act::UndoAdd, "Undo".into()),
    ]
}

fn resume(label: String) -> Word {
    Word {
        act: Act::Resume,
        label: label.into(),
        brief: None,
        play: true,
    }
}

fn vary(seed: bool) -> Vec<Word> {
    match seed {
        true => vec![word(Act::VarySeed, "Vary the seed").or("Vary")],
        false => Vec::new(),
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
        line = added(n);
    } else if live.pausing {
        line.push(Piece::Bright("Pauses after this run".into()));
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
        // With a word beside them there is no room for the title and the time.
        time: left
            .or_else(|| live.so_far.clone())
            .filter(|_| !live.pausing),
        line,
        words: match live.pausing {
            true => vec![resume("Resume".to_owned())],
            false => Vec::new(),
        },
        glyphs: match one || live.pausing {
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

/// The deck for a phase: none when there is nothing to say. `so_far` shows the time so far in place of the time left.
pub fn deck(phase: &Phase, so_far: bool) -> Option<Deck> {
    let plain = |text: String| vec![Piece::Plain(text.into())];
    let held = |share: &Share| {
        Some(Bar {
            share: *share,
            held: true,
        })
    };
    Some(match phase {
        Phase::Ready => return None,
        Phase::Before {
            runs: n,
            seeds,
            about,
            room,
        } => Deck {
            mark: room.map(|_| Mark::Warn),
            title: match (room, seeds) {
                (Some(room), _) => format!("Disk: room for about {room} of {n}").into(),
                (None, true) => "New seed each run".into(),
                (None, false) => runs(*n).into(),
            },
            quiet: true,
            time: about.clone().filter(|_| room.is_none()),
            ..Deck::default()
        },
        Phase::Same { runs, seed } => Deck {
            mark: Some(Mark::Warn),
            title: format!("All {runs} are the same").into(),
            brief: Some("All the same".into()),
            words: vary(*seed),
            ..Deck::default()
        },
        Phase::Blocked {
            title,
            place,
            show,
            repair,
            coming,
        } => Deck {
            mark: (!coming).then_some(Mark::Error),
            title: title.clone(),
            line: match place.is_empty() {
                true => Vec::new(),
                false => vec![Piece::Plain(place.clone())],
            },
            words: match (show, repair) {
                (_, true) => vec![word(Act::ShowBlocker, "Repair")],
                (true, _) => vec![word(Act::ShowBlocker, "Show")],
                (false, _) => Vec::new(),
            },
            ..Deck::default()
        },
        Phase::Waiting { runs: n, setup } => Deck {
            brief: Some(
                if *setup {
                    "Python setup"
                } else {
                    "Your answer"
                }
                .into(),
            ),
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
            failed,
            share,
        } => Deck {
            title: match (at, left) {
                (1, 0 | 1) => "Stopped".into(),
                _ => format!("Stopped at {at}").into(),
            },
            brief: kept.then(|| format!("At {at}").into()),
            line: match (left, kept) {
                (0, _) | (1, false) => Vec::new(),
                (n, true) => left_after(*failed, *n),
                (n, false) => plain(format!("{} stopped", runs(*n))),
            },
            words: match kept {
                true => vec![resume(format!("Resume {left}"))],
                false => Vec::new(),
            },
            glyphs: vec![Glyph::Close(match kept {
                true => Act::LetGo,
                false => Act::Close,
            })],
            bar: held(share),
            ..Deck::default()
        },
        Phase::LetGo { runs: n } => Deck {
            title: format!("{} let go", runs(*n)).into(),
            quiet: true,
            words: vec![word(Act::KeepHeld, "Undo")],
            ..Deck::default()
        },
        Phase::Paused {
            at,
            left,
            added: new,
            failed,
            agent,
            fault,
            disk,
            share,
        } => Deck {
            mark: match fault {
                Some(_) => Some(Mark::Error),
                None => disk.is_some().then_some(Mark::Warn),
            },
            title: match disk {
                Some(_) => "Paused, disk low".into(),
                None if *fault == Some(true) => "Python won't start".into(),
                None if fault.is_some() => "Same error twice".into(),
                None if *left == 0 => "Paused".into(),
                None => format!("Paused at {at}").into(),
            },
            brief: match disk {
                Some(_) => Some("Disk low".into()),
                None if *fault == Some(true) => Some("No Python".into()),
                None if fault.is_some() => Some("Same error".into()),
                None if *left == 0 => None,
                None => Some(format!("At {at}").into()),
            },
            line: match (disk, new) {
                _ if fault.is_some() => vec![
                    Piece::Link(Act::ShowFault, "Show details".into()),
                    Piece::Plain(format!("{left} wait").into()),
                ],
                (Some(free), _) if *left == 0 => plain(format!("{free} free")),
                (Some(free), _) => plain(format!("{free} free · {left} left")),
                (None, Some(n)) => added(*n),
                (None, None) if *left == 0 => plain("New runs wait".to_owned()),
                (None, None) if *agent => plain(format!("By an agent · {} left", runs(*left))),
                (None, None) => left_after(*failed, *left),
            },
            line_act: disk.is_some().then_some(Act::OpenOutputFolder),
            words: vec![resume("Resume".to_owned())],
            glyphs: match left {
                0 => Vec::new(),
                _ => vec![Glyph::Stop],
            },
            bar: held(share).filter(|_| *left > 0),
            ..Deck::default()
        },
        Phase::Finished {
            runs: n,
            nothing: Some(why),
            ..
        } => {
            let (line, seed) = match why {
                Nothing::Known { seed } => ("Same as before".to_owned(), seed),
                Nothing::Repeats { seed } => (format!("Stopped after {}", runs(*n)), seed),
            };
            Deck {
                mark: Some(Mark::Warn),
                title: match why {
                    Nothing::Known { .. } => "Nothing new".into(),
                    Nothing::Repeats { .. } => "Nothing varies".into(),
                },
                line: plain(line),
                words: vary(*seed),
                glyphs: vec![Glyph::Close(Act::Close)],
                ..Deck::default()
            }
        }
        Phase::Finished { runs: n, took, .. } => Deck {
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
            brief: (failed + done + cancelled == 1).then(|| "Failed".into()),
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
                }
                .or("Again"),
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

/// "about 40 min left": a rough time, the same words wherever it is said. Near the end no number, for it would stand still.
pub fn left(ms: u64) -> String {
    match ms {
        0..7500 => "a few seconds left".into(),
        _ => format!("{} left", about(Duration::from_millis(ms))),
    }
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

    fn labels(deck: &Deck) -> Vec<String> {
        deck.words.iter().map(|w| w.label.to_string()).collect()
    }

    #[test]
    fn stop_of_a_batch_asks_and_counts_the_run_that_goes() {
        let phase = batch(136, 392);
        assert!(stop_asks(&phase) && !stop_asks(&batch(0, 1)));
        assert_eq!(stop_question(&batch(0, 1)), None);
        let asked = stop_question(&phase).unwrap();
        assert_eq!(
            asked.title,
            "Stop run 137 of 392, or all 256 that are left?"
        );
        assert_eq!(asked.main, (Act::StopThis, "Stop This Run".to_owned()));
        assert_eq!(
            asked.others,
            [("all", Act::StopAll, "Stop All 256".to_owned())]
        );
    }

    #[test]
    fn what_is_said_of_runs_that_failed_were_added_or_wait() {
        let failed = Phase::Failed {
            failed: 3,
            done: 377,
            cancelled: 0,
            why: None,
        };
        assert_eq!(
            labels(&deck(&failed, false).unwrap()),
            ["Show", "Run 3 again"]
        );
        let stopped = Phase::Failed {
            failed: 3,
            done: 10,
            cancelled: 7,
            why: None,
        };
        assert_eq!(
            deck(&stopped, false).unwrap().line,
            [Piece::Plain("10 done · 7 cancelled".into())]
        );
        let mut live = Live {
            done: 136,
            total: Some(392),
            added: Some(12),
            ..Live::default()
        };
        let added = |phase| {
            let line = deck(&phase, false).unwrap().line;
            let undo = Piece::Link(Act::UndoAdd, "Undo".into());
            line == [Piece::Bright("12 added".into()), undo]
        };
        assert!(added(Phase::Live(live.clone())));
        let paused = |left, added| Phase::Paused {
            at: 137,
            left,
            added,
            failed: 3,
            agent: false,
            fault: None,
            disk: None,
            share: Share::Unknown,
        };
        assert!(added(paused(256, Some(12))));
        let line = deck(&paused(256, None), false).unwrap().line;
        assert_eq!(
            line,
            [
                Piece::Failed("3 failed".into()),
                Piece::Plain("256 runs left".into())
            ]
        );
        // Nothing is left, and the queue is still paused: it says so, and there is nothing to stop.
        let empty = deck(&paused(0, None), false).unwrap();
        assert_eq!(
            (labels(&empty), empty.glyphs.len()),
            (vec!["Resume".to_owned()], 0)
        );
        live.added = None;
        assert_eq!((live.at(), live.rest()), (137, 256));
        live.pausing = true;
        let pausing = deck(&Phase::Live(live), false).unwrap();
        assert_eq!(
            (labels(&pausing), pausing.glyphs),
            (vec!["Resume".to_owned()], vec![Glyph::Stop])
        );
    }

    #[test]
    fn stop_names_the_runs_of_others_before_it_stops_them() {
        let live = |others| {
            Phase::Live(Live {
                done: 2,
                total: Some(12),
                others,
                ..Live::default()
            })
        };
        let acts = |others| -> Vec<Act> {
            let asked = stop_question(&live(others)).unwrap();
            assert_eq!(
                asked.text.contains("24 runs of other workflows"),
                others > 0
            );
            asked.others.iter().map(|o| o.1).collect()
        };
        assert_eq!(acts(0), [Act::StopAll]);
        assert_eq!(acts(24), [Act::StopEverything, Act::StopAll]);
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
            left(7_400),
            "a few seconds left",
            "no number that stands still"
        );
        assert_eq!(left(7_600), "about 10 s left");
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
