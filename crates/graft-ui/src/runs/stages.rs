//! What the Queue lists, apart from how it looks: the runs of a batch as one row in each stage, the order of
//! the waiting jobs after a move, and the marks of the timeline's ruler.

use std::borrow::Borrow;

use graft_engine::JobId;

use super::board::JobRun;
use crate::queue::Past;

/// A line of the list under the running jobs.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Line {
    /// The heading over the cards of the running jobs, which stand over this list.
    Running,
    UpNext,
    /// A waiting job, or the waiting runs of a batch: the place in [`waiting_groups`].
    Waiting(usize),
    /// So many runs were cancelled and can come back.
    Cancelled(usize),
    History,
    Day(String),
    /// A finished job, or the finished runs of a batch: places in the history, newest first.
    Past(Vec<usize>),
    /// There is nothing in the history that the filter shows.
    NoHistory,
}

impl Line {
    /// How many headings are around it.
    pub(super) fn level(&self) -> usize {
        match self {
            Line::Running | Line::UpNext | Line::Cancelled(_) | Line::History => 0,
            Line::Waiting(_) | Line::Day(_) | Line::NoHistory => 1,
            Line::Past(_) => 2,
        }
    }

    /// What its fold is kept as; only headings fold.
    pub(super) fn fold(&self) -> Option<String> {
        match self {
            Line::Running => Some("queue:Running".into()),
            Line::UpNext => Some("queue:Up next".into()),
            Line::History => Some("queue:History".into()),
            Line::Day(day) => Some(format!("queue:day:{day}")),
            _ => None,
        }
    }
}

/// The lines without those inside a closed heading.
pub(super) fn unfolded(lines: Vec<Line>, closed: impl Fn(&Line) -> bool) -> Vec<Line> {
    let mut under = None;
    let keep = |line: &Line| {
        if under.is_some_and(|level| line.level() > level) {
            return false;
        }
        under = closed(line).then(|| line.level());
        true
    };
    lines.into_iter().filter(keep).collect()
}

/// The heading around line `at`.
pub(super) fn heading_of(lines: &[Line], at: usize) -> Option<usize> {
    let level = lines.get(at)?.level();
    lines[..at].iter().rposition(|l| l.level() < level)
}

/// The running jobs in the order they came: the runs of one batch are one entry, wherever they are.
pub(super) fn running_groups(jobs: &[&JobRun]) -> Vec<Vec<JobId>> {
    let mut groups: Vec<(Option<u64>, Vec<JobId>)> = Vec::new();
    for job in jobs {
        let tag = job.batch.map(|b| b.id);
        let same = groups.iter_mut().find(|(t, _)| tag.is_some() && *t == tag);
        match same {
            Some((_, group)) => group.push(job.id.clone()),
            None => groups.push((tag, vec![job.id.clone()])),
        }
    }
    groups.into_iter().map(|(_, jobs)| jobs).collect()
}

/// The waiting jobs in their order; runs of one batch that follow each other are one entry.
pub(super) fn waiting_groups(
    order: &[JobId],
    batch: impl Fn(&JobId) -> Option<u64>,
) -> Vec<Vec<JobId>> {
    let mut groups: Vec<(Option<u64>, Vec<JobId>)> = Vec::new();
    for job in order {
        let tag = batch(job);
        match groups.last_mut() {
            Some((last, jobs)) if tag.is_some() && *last == tag => jobs.push(job.clone()),
            _ => groups.push((tag, vec![job.clone()])),
        }
    }
    groups.into_iter().map(|(_, jobs)| jobs).collect()
}

/// The front of the queue, as far as it changes, with entry `at` at the place `to`.
pub(super) fn with_move(groups: &[Vec<JobId>], at: usize, to: usize) -> Vec<JobId> {
    let mut order: Vec<&Vec<JobId>> = groups.iter().collect();
    if at >= order.len() || to >= order.len() {
        return Vec::new();
    }
    let moved = order.remove(at);
    order.insert(to, moved);
    let changed = order.into_iter().take(at.max(to) + 1).flatten();
    changed.cloned().collect()
}

/// The history in rows, newest first: a batch is one row, where its newest run is.
pub(super) fn past_groups(items: &[impl Borrow<Past>], failed_only: bool) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut batches = std::collections::HashMap::new();
    for (i, past) in items.iter().map(Borrow::borrow).enumerate() {
        if failed_only && !past.failed() {
            continue;
        }
        let Some(batch) = &past.batch else {
            groups.push(vec![i]);
            continue;
        };
        let row = *batches.entry(batch.key.as_str()).or_insert(groups.len());
        match groups.get_mut(row) {
            Some(runs) => runs.push(i),
            None => groups.push(vec![i]),
        }
    }
    groups
}

/// The list, top to bottom; `day` names the day a moment was on.
pub(super) fn lines(
    waiting: usize,
    cancelled: usize,
    items: &[impl Borrow<Past>],
    failed_only: bool,
    day: impl Fn(u64) -> String,
) -> Vec<Line> {
    let mut lines = Vec::new();
    if waiting > 0 {
        lines.push(Line::UpNext);
        lines.extend((0..waiting).map(Line::Waiting));
    }
    if cancelled > 0 {
        lines.push(Line::Cancelled(cancelled));
    }
    if items.is_empty() {
        return lines;
    }
    lines.push(Line::History);
    let mut last = None;
    for runs in past_groups(items, failed_only) {
        let on = runs.first().map(|&i| day(items[i].borrow().finished));
        if on != last {
            lines.extend(on.clone().map(Line::Day));
            last = on;
        }
        lines.push(Line::Past(runs));
    }
    if last.is_none() {
        lines.push(Line::NoHistory);
    }
    lines
}

/// The run a row of the history opens: the newest that failed, else the newest.
pub(super) fn first_to_open(items: &[impl Borrow<Past>], runs: &[usize]) -> Option<usize> {
    let failed = runs.iter().find(|&&i| items[i].borrow().failed());
    failed.or(runs.first()).copied()
}

/// Round steps of a time ruler, in milliseconds.
const STEPS: [u64; 21] = [
    1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 15_000, 30_000, 60_000,
    120_000, 300_000, 600_000, 1_800_000, 3_600_000,
];

/// Where the ruler of a job of `total` milliseconds has its marks: from 0, at most `most` (two to six, as many as
/// their labels have room for), at round times.
pub(super) fn ticks(total: u64, most: u64) -> Vec<u64> {
    let spaces = most.clamp(2, 6) - 1;
    let fits = |step: &&u64| total / **step <= spaces;
    let whole_hours = STEPS[STEPS.len() - 1] * (total / spaces / STEPS[STEPS.len() - 1] + 1);
    let step = STEPS.iter().find(fits).copied().unwrap_or(whole_hours);
    (0..=total / step).map(|n| n * step).collect()
}

/// A mark of the ruler: "0", "200 ms", "1.5 s", "15 s", "2:30".
pub(super) fn tick_text(ms: u64) -> String {
    match ms {
        0 => "0".to_owned(),
        1..=999 => format!("{ms} ms"),
        1_000..=59_999 if ms % 1_000 > 0 => format!("{:.1} s", ms as f64 / 1_000.0),
        1_000..=59_999 => format!("{} s", ms / 1_000),
        _ => format!("{}:{:02}", ms / 60_000, ms % 60_000 / 1_000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::PastBatch;

    fn job(name: &str) -> JobId {
        JobId(name.into())
    }

    fn past(id: &str, finished: u64, status: &str, batch: Option<&str>) -> Past {
        Past {
            id: id.into(),
            finished,
            status: status.into(),
            batch: batch.map(|key| PastBatch {
                key: key.into(),
                index: 1,
                total: Some(3),
            }),
            ..Default::default()
        }
    }

    #[test]
    fn the_waiting_runs_of_a_batch_are_one_row() {
        let order = ["a", "b1", "b2", "c"].map(job);
        let groups = waiting_groups(&order, |j| j.0.starts_with('b').then_some(7));
        assert_eq!(
            groups,
            [vec![job("a")], vec![job("b1"), job("b2")], vec![job("c")]]
        );
        // "c" up: it goes before the whole batch, which keeps its own order.
        assert_eq!(with_move(&groups, 2, 1), ["a", "c", "b1", "b2"].map(job));
        // "a" down: what is after the batch stays as it is.
        assert_eq!(with_move(&groups, 0, 1), ["b1", "b2", "a"].map(job));
        assert!(with_move(&groups, 2, 3).is_empty(), "no place below");
    }

    #[test]
    fn the_history_is_by_day_with_one_row_for_a_batch() {
        let items = [
            past("e", 25, "succeeded", Some("b")),
            past("d", 24, "cancelled", None),
            past("c", 23, "failed", Some("b")),
            past("a", 12, "succeeded", None),
        ];
        let day = |at: u64| format!("day {}", at / 10);
        assert_eq!(
            lines(1, 0, &items, false, day),
            [
                Line::UpNext,
                Line::Waiting(0),
                Line::History,
                Line::Day("day 2".into()),
                Line::Past(vec![0, 2]),
                Line::Past(vec![1]),
                Line::Day("day 1".into()),
                Line::Past(vec![3]),
            ]
        );
        assert_eq!(first_to_open(&items, &[0, 2]), Some(2), "the failed run");
        assert_eq!(
            lines(0, 0, &items, true, day),
            [
                Line::History,
                Line::Day("day 2".into()),
                Line::Past(vec![2])
            ]
        );
        assert_eq!(
            lines(0, 0, &items[3..], true, day),
            [Line::History, Line::NoHistory]
        );
        assert!(lines(0, 0, &items[..0], false, day).is_empty());
        assert_eq!(
            lines(0, 379, &items[..0], false, day),
            [Line::Cancelled(379)]
        );
    }

    #[test]
    fn a_closed_heading_hides_what_is_inside_it() {
        let day = |d: &str| Line::Day(d.into());
        let all = vec![
            Line::UpNext,
            Line::Waiting(0),
            Line::History,
            day("Today"),
            Line::Past(vec![0]),
            day("Yesterday"),
            Line::Past(vec![1]),
        ];
        assert_eq!(heading_of(&all, 6), Some(5));
        assert_eq!(heading_of(&all, 5), Some(2));
        assert_eq!(heading_of(&all, 2), None);
        let left = unfolded(all.clone(), |l| *l == day("Today"));
        assert_eq!(left.len(), 6);
        assert_eq!(left[4], day("Yesterday"));
        let left = unfolded(all, |l| matches!(l, Line::UpNext | Line::History));
        assert_eq!(left, [Line::UpNext, Line::History]);
    }

    #[test]
    fn the_ruler_has_round_marks() {
        assert_eq!(ticks(0, 6), [0]);
        assert_eq!(ticks(930, 6), [0, 200, 400, 600, 800]);
        assert_eq!(ticks(12_400, 6), [0, 5_000, 10_000]);
        assert_eq!(
            ticks(150_000, 6)
                .iter()
                .map(|&t| tick_text(t))
                .collect::<Vec<_>>(),
            ["0", "30 s", "1:00", "1:30", "2:00", "2:30"]
        );
        assert_eq!(tick_text(ticks(2_300, 6)[3]), "1.5 s");
        assert!(ticks(40 * 3_600_000, 6).len() <= 6);
        // A narrow track has room for fewer labels.
        assert_eq!(ticks(930, 3), [0, 500]);
        assert_eq!(ticks(930, 1), [0, 500]);
        assert!(ticks(40 * 3_600_000, 3).len() <= 3);
    }
}
