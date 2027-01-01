//! What the library, the panel and the picker say about sizes, licences and downloads: pure, so that a test can read it.
//! Every place takes its words from here.

use graft_core::{
    Fit, ModelCardInfo, Preparation, PrepareAction, PrepareFile, PrepareFileState, PrepareHelp,
    PrepareState,
};
use graft_tokens as tk;
use graft_types::{LicenseInfo, LicenseTerms, fs_util::size_label};
use jiff::tz::TimeZone;

/// How a model gets on with this PC: the library, the panel and Start all say it like this.
pub(crate) fn fit(fit: Fit) -> &'static str {
    match fit {
        Fit::Fits => "Fits your card",
        Fit::Slower => "Slower on your card",
        Fit::Processor => "Slow without a graphics card",
        Fit::NoCard => "Needs a graphics card",
    }
}

/// What is not here yet: "28 GB to download".
pub(crate) fn to_download(bytes: u64) -> String {
    format!("{} to download", size_label(bytes))
}

/// The size of a card's models. With `python` the Python parts come with the first of them, once, and its button counts
/// them: "12 GB and Python".
pub(crate) fn size_and_python(bytes: u64, python: bool) -> String {
    let size = size_label(bytes);
    if python {
        format!("{size} and Python")
    } else {
        size
    }
}

/// What the version of a model that is best for this PC brings: "int8, 14.6 GB". Another PC gets another version with
/// another size, so a card with several says which one it counts.
pub(crate) fn card_size(card: &ModelCardInfo, python: bool) -> String {
    let Some(best) = card.versions.get(card.recommended) else {
        return String::new();
    };
    let size = size_and_python(best.download_bytes, python);
    match card.versions.len() > 1 {
        true => format!("{}, {size}", best.label),
        false => size,
    }
}

/// "10 min left", "1 h 5 min left".
pub(crate) fn time_left(seconds: u64) -> String {
    let minutes = seconds.div_ceil(60);
    match minutes {
        0 | 1 if seconds < 60 => format!("{seconds} s left"),
        0..=59 => format!("{minutes} min left"),
        _ => match (minutes / 60, minutes % 60) {
            (hours, 0) => format!("{hours} h left"),
            (hours, minutes) => format!("{hours} h {minutes} min left"),
        },
    }
}

/// "9.3 GB of 40 GB · 48 MB/s · 10 min left"; a server that does not say how much it is leaves out the rest.
pub(crate) fn sizes(p: &Preparation) -> String {
    size_parts(p).join(" · ")
}

/// The same, one by one.
pub(crate) fn size_parts(p: &Preparation) -> Vec<String> {
    let mut files = p.files.iter().chain(&p.python);
    let unknown = files.any(|f| f.bytes == 0 && f.state != PrepareFileState::Done);
    let mut out = vec![match unknown || p.total_bytes == 0 {
        true => size_label(p.done_bytes),
        false => format!(
            "{} of {}",
            size_label(p.done_bytes),
            size_label(p.total_bytes)
        ),
    }];
    if p.state == PrepareState::Downloading {
        out.extend((p.bytes_per_sec > 0).then(|| format!("{}/s", size_label(p.bytes_per_sec))));
        out.extend(p.seconds_left.map(time_left));
    }
    out
}

/// How much of it is here, 0 to 1.
pub(crate) fn fraction(done: u64, total: u64) -> f32 {
    match total {
        0 => 0.0,
        total => (done as f64 / total as f64).min(1.0) as f32,
    }
}

/// The state column of a file, and its ink.
pub(crate) fn file_state(f: &PrepareFile) -> (String, tk::ColorRole) {
    match f.state {
        PrepareFileState::Waiting if f.done_bytes > 0 && f.bytes > 0 => (
            format!("{}%", percent(f.done_bytes, f.bytes)),
            tk::ColorRole::Muted,
        ),
        PrepareFileState::Waiting => ("Waiting".into(), tk::ColorRole::Muted),
        PrepareFileState::Downloading if f.bytes > 0 && f.done_bytes >= f.bytes => {
            ("Checking".into(), tk::ColorRole::Muted)
        }
        PrepareFileState::Downloading if f.bytes > 0 => (
            format!("{}%", percent(f.done_bytes, f.bytes)),
            tk::ColorRole::Muted,
        ),
        PrepareFileState::Downloading => (size_label(f.done_bytes), tk::ColorRole::Muted),
        PrepareFileState::Done => ("Done and checked".into(), tk::ColorRole::Ok),
        PrepareFileState::Failed => ("Stopped".into(), tk::ColorRole::Error),
    }
}

/// Never 100 before everything is here.
pub(crate) fn percent(done: u64, total: u64) -> u64 {
    match done >= total {
        true => 100,
        false => (done as u128 * 100 / total.max(1) as u128) as u64,
    }
}

/// A button of a download.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Press {
    Pause,
    Resume,
    Retry,
    Cancel,
    /// The page whose terms the user accepts there.
    Terms(String),
    Token,
    Folder,
    Network,
    Setup,
}

impl Press {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pause => "Pause",
            Self::Resume => "Resume",
            Self::Retry => "Retry",
            Self::Cancel => "Cancel",
            Self::Terms(_) => "Open the terms",
            Self::Token => "Add token…",
            Self::Folder => "Change folder…",
            Self::Network => "Network settings",
            Self::Setup => "Python setup",
        }
    }

    pub fn action(&self) -> Option<PrepareAction> {
        match self {
            Self::Pause => Some(PrepareAction::Pause),
            Self::Resume | Self::Retry => Some(PrepareAction::Resume),
            Self::Cancel => Some(PrepareAction::Cancel),
            _ => None,
        }
    }
}

/// How one download stands: the line under its name, its bar and its buttons, the main one first.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Standing {
    pub line: String,
    pub ink: tk::ColorRole,
    /// The ink of the bar; none when there is nothing to measure.
    pub bar: Option<tk::ColorRole>,
    pub presses: Vec<Press>,
}

pub(crate) fn standing(p: &Preparation) -> Standing {
    use tk::ColorRole as C;
    let say = |line: String, ink, bar, presses| Standing {
        line,
        ink,
        bar,
        presses,
    };
    match p.state {
        PrepareState::Downloading => {
            let line = running_line(p);
            say(
                line,
                C::Muted,
                Some(C::Accent),
                vec![Press::Pause, Press::Cancel],
            )
        }
        PrepareState::Paused if p.stopping => {
            say("Pausing".into(), C::Muted, Some(C::Muted), Vec::new())
        }
        PrepareState::Paused => {
            let presses = vec![Press::Resume, Press::Cancel];
            say("Paused".into(), C::Muted, Some(C::Muted), presses)
        }
        PrepareState::Finishing => {
            let line = "Filling in the models".into();
            say(line, C::Muted, Some(C::Accent), Vec::new())
        }
        PrepareState::Done => say("Installed".into(), C::Ok, None, Vec::new()),
        PrepareState::Cancelled => {
            let (line, ink) = match (p.stopping, p.removed_bytes, p.problems.first()) {
                // Nobody cancelled it: its record was unreadable at the start.
                (_, _, Some(why)) => (why.clone(), C::Warn),
                (true, ..) => ("Cancelling".into(), C::Muted),
                (_, 0, _) => ("Cancelled".into(), C::Muted),
                (_, bytes, _) => (
                    format!("Cancelled. {} were deleted", size_label(bytes)),
                    C::Muted,
                ),
            };
            say(line, ink, None, Vec::new())
        }
        PrepareState::Failed => {
            let mut files = p.files.iter().chain(&p.python);
            let problem = files.find_map(|f| f.problem.as_ref());
            let (line, help) = match problem {
                Some(p) => (p.message.clone(), Some(&p.help)),
                None => ("It stopped".into(), None),
            };
            // The card has a button for it: no chat is in sight.
            let line = line.replace(" (never type it into a chat)", "");
            let (ink, mut presses) = match help {
                Some(PrepareHelp::Token { page }) => {
                    (C::Warn, vec![Press::Token, Press::Terms(page.clone())])
                }
                Some(PrepareHelp::DownloadFolder) => (C::Error, vec![Press::Folder]),
                Some(PrepareHelp::Network) => (C::Error, vec![Press::Network]),
                Some(PrepareHelp::Setup) => (C::Error, vec![Press::Setup]),
                Some(PrepareHelp::Retry) | None => (C::Error, Vec::new()),
            };
            presses.extend([Press::Retry, Press::Cancel]);
            let bar = (p.done_bytes > 0).then_some(C::Muted);
            say(line, ink, bar, presses)
        }
    }
}

/// What happens now: a lost connection, the file on its way, whose turn it is.
fn running_line(p: &Preparation) -> String {
    let all: Vec<&PrepareFile> = p.files.iter().chain(&p.python).collect();
    let on: Vec<&&PrepareFile> = (all.iter())
        .filter(|f| f.state == PrepareFileState::Downloading)
        .collect();
    if let Some(note) = on.iter().find_map(|f| f.note.clone()) {
        return note;
    }
    match (on.first(), all.len()) {
        (None, _) => "Waits for the download before it".into(),
        (Some(f), 1) if f.bytes > 0 && f.done_bytes >= f.bytes => "Checking the file".into(),
        (Some(_), 1) => "Downloading".into(),
        (Some(f), n) => {
            let done = all.iter().filter(|f| f.state == PrepareFileState::Done);
            format!("{}, file {} of {n}", f.title, done.count() + 1)
        }
    }
}

/// "today, 14:02", "yesterday, 19:30", "Mon 14 Dec, 09:12".
pub(crate) fn ended(ms: u64, now_ms: u64, zone: &TimeZone) -> String {
    let day = crate::queue::day(ms / 1000, now_ms / 1000, zone);
    let day = match day.as_str() {
        "Today" | "Yesterday" => day.to_lowercase(),
        _ => day,
    };
    let at = jiff::Timestamp::from_millisecond(ms as i64).ok();
    let at = at.map(|t| {
        t.to_zoned_datetime(zone.clone())
            .strftime("%H:%M")
            .to_string()
    });
    match at {
        Some(at) => format!("{day}, {at}"),
        None => day,
    }
}

/// What a licence allows, on a card: the class in three words, else its sentence. The sentence stands on the page.
pub(crate) fn licence_short(l: &LicenseInfo) -> &str {
    match l.terms {
        Some(LicenseTerms::Free) => "Free, also for work",
        Some(LicenseTerms::Limits) => "Free with limits",
        Some(LicenseTerms::NonCommercial) => "Not for commercial use",
        None => l.sentence(),
    }
}

/// Whether the licence keeps something back that a person should know before the download, or nobody said that it does not.
pub(crate) fn has_limits(l: &LicenseInfo) -> bool {
    l.terms != Some(LicenseTerms::Free)
}

/// Two letters for a maker without a logo: "Black Forest Labs" is BF, "Lightricks" is LI, "Wan (Alibaba)" is WA.
pub(crate) fn initials(name: &str) -> String {
    let name = name.split('(').next().unwrap_or(name);
    let words: Vec<&str> = name
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let letters: String = match &words[..] {
        [] => "?".into(),
        [one] => one.chars().take(2).collect(),
        [a, b, ..] => a.chars().take(1).chain(b.chars().take(1)).collect(),
    };
    letters.to_uppercase()
}

/// The same label colour for the same maker, 1 to 8.
pub(crate) fn label_of(name: &str) -> tk::ColorRole {
    let sum = name
        .bytes()
        .fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b.into()));
    tk::ColorRole::Label((sum % 8) as u8 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_assistant::fake::prepare;
    use graft_core::PrepareProblem;

    #[test]
    fn each_state_has_one_line_and_its_buttons() {
        let all = prepare::progress();
        let of = |state| {
            let mut all = all.iter();
            all.find(|p| p.state == state).expect("an example").clone()
        };
        let running = standing(&of(PrepareState::Downloading));
        assert_eq!(running.presses, [Press::Pause, Press::Cancel]);
        let paused = of(PrepareState::Paused);
        assert_eq!(standing(&paused).presses, [Press::Resume, Press::Cancel]);
        // While the file is let go of there is nothing to press.
        let stopping = Preparation {
            stopping: true,
            ..paused
        };
        assert!(standing(&stopping).presses.is_empty());
        let mut failed = of(PrepareState::Failed);
        assert_eq!(standing(&failed).presses, [Press::Retry, Press::Cancel]);
        let page = "https://huggingface.co/a/b".to_owned();
        for f in failed.files.iter_mut().filter(|f| f.problem.is_some()) {
            f.problem = Some(PrepareProblem {
                help: PrepareHelp::Token { page: page.clone() },
                message: "Accept its terms, then store your token (never type it into a chat)."
                    .into(),
            });
        }
        let token = standing(&failed);
        assert_eq!(token.presses[..2], [Press::Token, Press::Terms(page)]);
        assert_eq!(token.line, "Accept its terms, then store your token.");
        let mut gone = of(PrepareState::Cancelled);
        gone.removed_bytes = 1_200_000_000;
        assert_eq!(standing(&gone).line, "Cancelled. 1.2 GB were deleted");
    }

    #[test]
    fn a_size_nobody_knows_is_not_made_up() {
        let mut p = prepare::progress()[1].clone();
        assert!(sizes(&p).contains(" of ") && sizes(&p).contains("/s · "));
        p.files[1].bytes = 0;
        p.seconds_left = None;
        assert!(!sizes(&p).contains(" of "), "{}", sizes(&p));
    }

    #[test]
    fn makers_have_two_letters_and_times_read_well() {
        let made = [
            "Black Forest Labs",
            "Lightricks",
            "Wan (Alibaba)",
            "Tongyi-MAI",
            "",
        ];
        assert_eq!(made.map(initials), ["BF", "LI", "WA", "TM", "?"]);
        assert_eq!(label_of("Krea"), label_of("Krea"));
        assert_eq!(time_left(30), "30 s left");
        assert_eq!(time_left(600), "10 min left");
        assert_eq!(time_left(3900), "1 h 5 min left");
        assert_eq!((percent(999, 1000), percent(5, 5)), (99, 100));
        let day = 86_400_000;
        let at = |ms| ended(ms, 10 * day + 1, &TimeZone::UTC);
        assert_eq!(at(10 * day), "today, 00:00");
        assert_eq!(at(9 * day + 3_600_000), "yesterday, 01:00");
    }
}
