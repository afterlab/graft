//! Runs as agents see and steer them (`list_runs`, `control_runs`, `run_log`). What an agent does to runs of the user is
//! asked about first, each time, and only the user's own answer counts.

use super::{
    LocalEngine,
    again::{Queued, Request},
    run::agent,
};
use crate::{
    BatchRow, CoreError, JobId, QueueStatus, Result, RunConsent, RunLeft, RunLog, RunQuery, RunRef,
    RunRow, RunWarning, RunsAction, RunsChanged, RunsControl, RunsPage, RunsQuestion,
    scrub::scrubbed, util::lock,
};
use graft_engine::{BatchState, ErrorSummary, JobStatus, RunState};
use graft_graph::Origin;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::Arc,
};

/// The most lines of a log one answer has.
const MOST_LINES: usize = 200;
/// The letters of an error in one line.
const ONE_LINE: usize = 200;
/// The most runs one answer lists.
const MOST_ROWS: usize = 500;

/// A run somebody named, or that is meant without a name.
struct Pick {
    job: JobId,
    status: JobStatus,
    by: Option<String>,
    title: String,
    /// It was named by its own id.
    named: bool,
}

fn over(status: JobStatus) -> bool {
    matches!(
        status,
        JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled
    )
}

fn is(status: JobStatus, wanted: Option<JobStatus>) -> bool {
    let plain = |s| match s {
        JobStatus::Compiling => JobStatus::Running,
        s => s,
    };
    wanted.is_none_or(|w| plain(w) == plain(status))
}

fn left(job: &JobId, why: &str) -> RunLeft {
    RunLeft {
        job: job.clone(),
        why: why.to_owned(),
    }
}

/// How often something is there, in words: "1 run", "3 runs".
fn runs(n: usize) -> String {
    format!("{n} run{}", if n == 1 { "" } else { "s" })
}

/// The first line, not too long.
fn one_line(text: &str) -> String {
    let text = scrubbed(text);
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    match line.char_indices().nth(ONE_LINE) {
        Some((end, _)) => format!("{}…", &line[..end]),
        None => line.to_owned(),
    }
}

fn batch_row(b: &BatchState) -> BatchRow {
    BatchRow {
        batch: RunRef::Batch(b.first.clone()),
        workflow: b.title.clone(),
        by: b.by.clone(),
        total: b.total,
        done: b.done,
        failed: b.failed.len() as u32,
        cancelled: b.cancelled.len() as u32,
        running: b.running,
        waiting: b.waiting,
        left_ms: b.left_ms,
    }
}

fn run_row(r: RunState) -> RunRow {
    RunRow {
        job: r.job,
        batch: r.batch,
        workflow: r.title,
        by: r.by,
        status: r.status,
        node: r.node,
        step: r.step,
        elapsed_ms: r.elapsed_ms,
        error: r.error.as_deref().map(one_line),
        values: r.values,
    }
}

impl LocalEngine {
    pub(super) fn queue_now(&self) -> QueueStatus {
        let jobs = self.runtime.runs();
        let count =
            |of: &[JobStatus]| jobs.iter().filter(|j| of.contains(&j.status)).count() as u32;
        QueueStatus {
            paused: self.queue_pause(),
            running: count(&[JobStatus::Compiling, JobStatus::Running]),
            waiting: count(&[JobStatus::Queued]),
        }
    }

    /// Batches in one line each, then the runs that are of none. A run of a batch is listed by itself when its batch, its
    /// own id or a state is asked for.
    pub(super) async fn page_of_runs(&self, q: RunQuery) -> Result<RunsPage> {
        let queue = self.queue_now();
        let (all, batches) = (self.runtime.runs(), self.runtime.batches());
        let of_batch =
            |r: &RunState, first: &JobId| r.batch.as_ref().is_some_and(|b| b.first == *first);
        for name in &q.jobs {
            let known = match name {
                RunRef::Job(job) => all.iter().any(|r| r.job == *job),
                RunRef::Batch(first) => batches.iter().any(|b| b.first == *first),
            };
            if !known {
                let job = JobId(name.to_string());
                return Err(CoreError::UnknownJob { job });
            }
        }
        let limit = (q.limit as usize).clamp(1, MOST_ROWS);
        let whole = q.jobs.is_empty() && q.state.is_none();
        let shown = |r: &RunState| match q.jobs.is_empty() {
            true => !whole || r.batch.is_none(),
            false => q.jobs.iter().any(|name| match name {
                RunRef::Job(job) => r.job == *job,
                RunRef::Batch(first) => of_batch(r, first),
            }),
        };
        let mut rows: Vec<RunState> = all
            .into_iter()
            .filter(|r| shown(r) && is(r.status, q.state))
            .collect();
        let more = rows.len().saturating_sub(limit);
        rows.truncate(limit);
        // Those that go are always there; of the others the newest.
        let asked = |(n, b): &(usize, &BatchState)| match q.jobs.is_empty() {
            true => q.state.is_none() && (*n < limit || b.running + b.waiting > 0),
            false => q.jobs.contains(&RunRef::Batch(b.first.clone())),
        };
        let batches = batches.iter().enumerate().filter(asked);
        Ok(RunsPage {
            queue,
            batches: batches.map(|(_, b)| batch_row(b)).collect(),
            runs: rows.into_iter().map(run_row).collect(),
            more,
        })
    }

    /// The runs a request means, in the order it names them, those of a batch in theirs.
    fn picked(&self, req: &RunsControl) -> Result<Vec<Pick>> {
        let (all, batches) = (self.runtime.runs(), self.runtime.batches());
        let by_id: HashMap<&JobId, &RunState> = all.iter().map(|r| (&r.job, r)).collect();
        // Failed and cancelled runs can be made again also when nothing else is kept of them.
        let mut ended: HashMap<&JobId, (&BatchState, JobStatus)> = HashMap::new();
        for b in &batches {
            ended.extend(b.failed.iter().map(|j| (j, (b, JobStatus::Failed))));
            ended.extend(b.cancelled.iter().map(|j| (j, (b, JobStatus::Cancelled))));
        }
        let pick = |job: &JobId, named: bool| {
            let pick = |status, by: &Option<String>, title: &String| Pick {
                job: job.clone(),
                status,
                by: by.clone(),
                title: title.clone(),
                named,
            };
            match (by_id.get(job), ended.get(job)) {
                (Some(r), _) => Some(pick(r.status, &r.by, &r.title)),
                (None, Some((b, status))) => Some(pick(*status, &b.by, &b.title)),
                (None, None) => None,
            }
        };
        // The oldest first: the order they were queued in.
        let of = |b: &BatchState| -> Vec<JobId> {
            let kept = all.iter().rev();
            let kept = kept.filter(|r| r.batch.as_ref().is_some_and(|of| of.first == b.first));
            let mut kept: Vec<(u32, JobId)> = kept
                .map(|r| (r.batch.as_ref().map_or(0, |of| of.index), r.job.clone()))
                .collect();
            kept.sort_by_key(|(index, _)| *index);
            let gone = b.failed.iter().chain(&b.cancelled);
            let gone = gone.filter(|j| !by_id.contains_key(j)).cloned();
            gone.chain(kept.into_iter().map(|(_, job)| job)).collect()
        };
        let mut picks: Vec<Pick> = Vec::new();
        if req.jobs.is_empty() {
            let by = agent(&req.origin);
            let mine = batches.iter().rev().filter(|b| b.by == by);
            let gone = mine.flat_map(|b| b.failed.iter().chain(&b.cancelled));
            let gone = gone.filter(|j| !by_id.contains_key(j));
            let kept = all.iter().rev().filter(|r| r.by == by).map(|r| &r.job);
            picks.extend(gone.chain(kept).filter_map(|job| pick(job, false)));
        }
        for name in &req.jobs {
            let unknown = || CoreError::UnknownJob {
                job: JobId(name.to_string()),
            };
            match name {
                RunRef::Job(job) => picks.push(pick(job, true).ok_or_else(unknown)?),
                RunRef::Batch(first) => {
                    let batch = batches.iter().find(|b| b.first == *first);
                    let jobs = of(batch.ok_or_else(unknown)?);
                    picks.extend(jobs.iter().filter_map(|job| pick(job, false)));
                }
            }
        }
        let mut seen = BTreeSet::new();
        picks.retain(|p| is(p.status, req.state) && seen.insert(p.job.clone()));
        Ok(picks)
    }

    pub(super) async fn steer_runs(&self, req: RunsControl) -> Result<RunsChanged> {
        let picks = self.picked(&req)?;
        let consent = RunConsent {
            origin: req.origin,
            grants: Vec::new(),
        };
        match req.action {
            RunsAction::Cancel => self.cancel_picked(picks, &consent).await,
            RunsAction::First => self.put_first(picks, &consent).await,
            RunsAction::Retry => self.make_again(picks, &consent).await,
        }
    }

    /// Nothing is cancelled when the user says no, also not what the agent began.
    async fn cancel_picked(&self, picks: Vec<Pick>, consent: &RunConsent) -> Result<RunsChanged> {
        let (ended, live): (Vec<Pick>, Vec<Pick>) = picks.into_iter().partition(|p| over(p.status));
        let mut left: Vec<RunLeft> = (ended.iter().filter(|p| p.named))
            .map(|p| left(&p.job, "it had ended already"))
            .collect();
        let theirs: Vec<&Pick> = live.iter().filter(|p| p.by.is_none()).collect();
        if let Some(first) = theirs.first().filter(|_| is_agent(&consent.origin)) {
            let summary = format!(
                "Cancel {} of yours of {:?}",
                runs(theirs.len()),
                first.title
            );
            self.ask_about_runs(
                consent,
                RunsQuestion::Cancel,
                theirs.len(),
                &first.title,
                summary,
            )
            .await?;
        }
        // Some may have ended while the question stood.
        let (mut jobs, mut late) = (Vec::new(), Vec::new());
        for pick in live {
            let now = self.runtime.snapshot(&pick.job).map(|s| s.status);
            match now.is_some_and(|s| !over(s)) {
                true => jobs.push(pick.job),
                false => late.push(pick.job),
            }
        }
        left.extend(late.iter().map(|job| self::left(job, "it ended meanwhile")));
        self.cancel_for_good(&jobs);
        Ok(RunsChanged {
            jobs,
            new: Vec::new(),
            left,
        })
    }

    async fn put_first(&self, picks: Vec<Pick>, consent: &RunConsent) -> Result<RunsChanged> {
        let left: Vec<RunLeft> = (picks
            .iter()
            .filter(|p| p.named && p.status != JobStatus::Queued))
        .map(|p| match over(p.status) {
            true => left(&p.job, "it has ended"),
            false => left(&p.job, "it runs already"),
        })
        .collect();
        let chosen: Vec<JobId> = (picks.into_iter())
            .filter(|p| p.status == JobStatus::Queued)
            .map(|p| p.job)
            .collect();
        let waiting = |jobs: &[JobId]| -> Vec<JobId> {
            let queue: BTreeSet<JobId> = self.runtime.queued().into_iter().collect();
            jobs.iter().filter(|j| queue.contains(j)).cloned().collect()
        };
        let theirs = self.pushed_back(&waiting(&chosen));
        if let Some(workflow) = theirs.first().filter(|_| is_agent(&consent.origin)) {
            let summary = format!(
                "Put other runs before {} of yours of {workflow:?}",
                runs(theirs.len())
            );
            self.ask_about_runs(
                consent,
                RunsQuestion::First,
                theirs.len(),
                workflow,
                summary,
            )
            .await?;
        }
        let jobs = waiting(&chosen);
        self.runtime.run_first(&jobs);
        Ok(RunsChanged {
            jobs,
            new: Vec::new(),
            left,
        })
    }

    /// The workflows of the user's waiting runs that would change their place if `first` went to the front: those that
    /// would wait longer, and those among `first` that would not stay where they are.
    fn pushed_back(&self, first: &[JobId]) -> Vec<String> {
        let users: HashMap<JobId, String> = (self.runtime.runs().into_iter())
            .filter(|r| r.by.is_none())
            .map(|r| (r.job, r.title))
            .collect();
        let before = self.runtime.queued();
        let moved: BTreeSet<&JobId> = first.iter().collect();
        let after = first
            .iter()
            .chain(before.iter().filter(|j| !moved.contains(j)));
        let changed = before.iter().zip(after).filter(|(was, now)| was != now);
        changed
            .filter_map(|(was, _)| users.get(was).cloned())
            .collect()
    }

    /// Failed and cancelled runs once more, as runs of who asks: with the questions their runs have.
    async fn make_again(&self, picks: Vec<Pick>, consent: &RunConsent) -> Result<RunsChanged> {
        let mut done = RunsChanged::default();
        let mut queue: Vec<Queued> = Vec::new();
        let mut title = String::new();
        {
            let kept = lock(&self.runs);
            for pick in picks {
                let why = match (pick.status, kept.get(&pick.job)) {
                    (JobStatus::Failed | JobStatus::Cancelled, Some(run)) => match &run.again {
                        // Without its own name a run is made again once.
                        Some(_) if !pick.named => continue,
                        _ => {
                            if title.is_empty() {
                                title = pick.title;
                            }
                            done.jobs.push(pick.job);
                            queue.push(run.clone());
                            continue;
                        }
                    },
                    (JobStatus::Failed | JobStatus::Cancelled, None) => {
                        "its workflow is not kept any more"
                    }
                    (JobStatus::Succeeded, _) => "it did not fail",
                    _ => "it has not ended",
                };
                if pick.named || pick.status == JobStatus::Failed {
                    done.left.push(left(&pick.job, why));
                }
            }
        }
        if queue.is_empty() {
            return Ok(done);
        }
        if queue.len() > crate::MAX_RUN_COUNT as usize {
            return Err(crate::util::other(format!(
                "{} runs, and one call starts {} at most",
                queue.len(),
                crate::MAX_RUN_COUNT
            )));
        }
        // Each request once: the runs of a batch share it.
        let mut requests: BTreeMap<usize, Arc<Request>> = BTreeMap::new();
        let mut plans = Vec::new();
        let mut first = Vec::new();
        for (n, run) in queue.iter().enumerate() {
            let key = Arc::as_ptr(&run.request) as usize;
            if !requests.contains_key(&key) {
                requests.insert(key, Arc::new(run.request.asked_by(consent.clone())));
                first.push(n);
            }
        }
        for n in first {
            let run = &queue[n];
            let plan = self.compile_blocking(run.request.input.clone(), run.seeds.clone());
            let dir = run.request.input.input_dir.clone();
            plans.push((plan.await?, dir, run.request.holding.clone()));
        }
        self.ask_to_start(consent, queue.len(), &title).await?;
        self.approve_each(plans, consent).await?;
        let again = queue.into_iter().map(|run| Queued {
            request: requests[&(Arc::as_ptr(&run.request) as usize)].clone(),
            batch: None,
            again: None,
            ..run
        });
        done.new = self.enqueue_batch(again.collect());
        let mut kept = lock(&self.runs);
        for (old, new) in done.jobs.iter().zip(&done.new) {
            if let Some(run) = kept.get_mut(old) {
                run.again = Some(new.clone());
            }
        }
        Ok(done)
    }

    /// The first cause, the warnings, and the lines round the error.
    pub(super) async fn log_of(&self, job: JobId, lines: u32) -> Result<RunLog> {
        let Some(log) = self.runtime.run_log(&job) else {
            return Err(CoreError::UnknownJob { job });
        };
        let most = (lines as usize).clamp(1, MOST_LINES);
        let (from, to) = window(log.lines.len(), log.error_at, most);
        let mut shown: Vec<String> = log.lines[from..to].iter().map(|l| scrubbed(l)).collect();
        if log.dropped {
            shown.push(
                "Graft no longer has the log of this run: it keeps those of the newest 50.".into(),
            );
        }
        let clean = |e: ErrorSummary| ErrorSummary {
            message: scrubbed(&e.message),
            detail: e.detail.as_deref().map(scrubbed),
            ..e
        };
        let warnings = log.warnings.iter().map(|(node, message)| RunWarning {
            node: node.clone(),
            message: scrubbed(message),
        });
        Ok(RunLog {
            job,
            status: log.status,
            cause: log.error.map(clean),
            warnings: warnings.collect(),
            lines: shown,
            more: log.lines.len() - (to - from),
        })
    }
}

fn is_agent(origin: &Origin) -> bool {
    agent(origin).is_some()
}

/// Which of `len` lines to show: most of them before the error, which says what led to it, and some after it, where the
/// worker writes its own account. Without an error the last ones.
fn window(len: usize, error_at: Option<usize>, most: usize) -> (usize, usize) {
    let after = most / 3;
    let to = error_at.map_or(len, |at| (at + after).min(len));
    let from = to.saturating_sub(most);
    (from, (from + most).min(len))
}

#[cfg(test)]
#[path = "runs_tests.rs"]
pub(super) mod tests;
