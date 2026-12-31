//! The runs of each workflow tab, counted as the engine reports them. Runs queued while others of the same workflow
//! go join them ("137 of 392"); the first run after all have ended starts a new count.

use graft_engine::{JobId, JobStatus, RunEvent};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

/// Stop was pressed: it lasts until the engine has ended each of these jobs.
#[derive(Clone, Debug)]
pub(super) struct Stop {
    /// The number of the run that went.
    pub at: u32,
    pub since: Instant,
    jobs: HashSet<JobId>,
    all: bool,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Session {
    pub total: u32,
    pub ok: u32,
    pub failed: u32,
    pub cancelled: u32,
    /// In the order they were queued.
    waiting: BTreeMap<u64, JobId>,
    running: BTreeMap<u64, JobId>,
    /// The batch that came last (its first job), and what it added to runs that went on.
    batch: Option<JobId>,
    pub added: Option<(u32, Instant)>,
    /// When the first run started and the last one ended.
    pub began: Option<Instant>,
    pub ended: Option<Instant>,
    /// It is a Run Until Stopped.
    pub until: bool,
    /// It was told to end after this run between two runs: the one on its way is still of this count.
    pub last_comes: bool,
    pub stop: Option<Stop>,
    /// Where it was stopped, and how many runs that cost.
    pub stopped: Option<(u32, u32)>,
    pub error: Option<String>,
    /// Its message was read.
    pub closed: bool,
}

impl Session {
    pub fn live(&self) -> bool {
        !(self.waiting.is_empty() && self.running.is_empty())
    }

    pub fn done(&self) -> u32 {
        self.ok + self.failed + self.cancelled
    }

    /// The run that goes now: the first that was queued.
    pub fn now(&self) -> Option<&JobId> {
        self.running.values().next()
    }

    pub fn going(&self) -> usize {
        self.running.len()
    }

    fn finish(&mut self, job: &JobId, started: bool, status: JobStatus, now: Instant) {
        let all = self
            .stop
            .as_ref()
            .is_some_and(|s| s.all && s.jobs.contains(job));
        match status {
            JobStatus::Succeeded => self.ok += 1,
            JobStatus::Failed => self.failed += 1,
            // Runs taken back before they started are not runs of this count any more.
            _ if all && !started => self.total = self.total.saturating_sub(1),
            _ => self.cancelled += 1,
        }
        self.ended = Some(now);
        let Some(stop) = self.stop.as_mut() else {
            return;
        };
        stop.jobs.remove(job);
        if stop.jobs.is_empty() {
            self.stop = None;
        }
    }
}

#[derive(Default)]
pub(super) struct Tally {
    sessions: HashMap<u64, Session>,
    /// The workflow tab and the place in the queue of each job that waits or goes.
    jobs: HashMap<JobId, (u64, u64)>,
    next: u64,
}

impl Tally {
    pub fn session(&self, uid: u64) -> Option<&Session> {
        self.sessions.get(&uid)
    }

    pub fn session_mut(&mut self, uid: u64) -> Option<&mut Session> {
        self.sessions.get_mut(&uid)
    }

    /// `uid`: the workflow a new job runs; `until`: that workflow runs until it is stopped.
    pub fn apply(
        &mut self,
        event: &RunEvent,
        uid: impl FnOnce(&JobId) -> Option<u64>,
        until: Option<u64>,
        now: Instant,
    ) {
        match event {
            RunEvent::JobQueued { job, batch } => {
                let Some(uid) = uid(job).filter(|_| !self.jobs.contains_key(job)) else {
                    return;
                };
                let until = until == Some(uid);
                let session = self.sessions.entry(uid).or_default();
                let live = session.live();
                let last = std::mem::take(&mut session.last_comes);
                if !live && !((until || last) && session.until) {
                    *session = Session {
                        until,
                        ..Session::default()
                    };
                }
                let (first, size) = match batch {
                    Some(b) => (&b.first, b.total),
                    None => (job, 1),
                };
                if session.batch.as_ref() != Some(first) {
                    session.batch = Some(first.clone());
                    session.total += size;
                    session.added = live.then_some((size, now));
                }
                self.next += 1;
                session.waiting.insert(self.next, job.clone());
                self.jobs.insert(job.clone(), (uid, self.next));
            }
            RunEvent::JobStarted { job } => {
                let Some((uid, at)) = self.jobs.get(job) else {
                    return;
                };
                let Some(session) = self.sessions.get_mut(uid) else {
                    return;
                };
                session.waiting.remove(at);
                session.running.insert(*at, job.clone());
                session.began.get_or_insert(now);
            }
            RunEvent::JobFinished {
                job, status, error, ..
            } => {
                let Some((uid, at)) = self.jobs.remove(job) else {
                    return;
                };
                let Some(session) = self.sessions.get_mut(&uid) else {
                    return;
                };
                session.waiting.remove(&at);
                let started = session.running.remove(&at).is_some();
                if let Some(e) = error {
                    session.error.get_or_insert_with(|| e.message.clone());
                }
                session.finish(job, started, *status, now);
            }
            _ => {}
        }
    }

    /// Stop was pressed for the run that goes, or for `all` that are left: the jobs to cancel, the waiting ones first
    /// so that none of them starts in between.
    pub fn stop(&mut self, uid: u64, all: bool, now: Instant) -> Vec<JobId> {
        let Some(session) = self.sessions.get_mut(&uid).filter(|s| s.live()) else {
            return Vec::new();
        };
        let at = session.done() + 1;
        let jobs: Vec<JobId> = match all {
            true => (session.waiting.values().rev())
                .chain(session.running.values().rev())
                .cloned()
                .collect(),
            false => (session.now().or_else(|| session.waiting.values().next()))
                .cloned()
                .into_iter()
                .collect(),
        };
        if all {
            session.stopped = Some((at, jobs.len() as u32));
        }
        session.added = None;
        session.stop = Some(Stop {
            at,
            since: now,
            jobs: jobs.iter().cloned().collect(),
            all,
        });
        jobs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;
    use graft_engine::JobBatch;

    fn id(n: u32) -> JobId {
        JobId(format!("j{n}"))
    }

    struct Bench(Tally, Instant);

    impl Bench {
        fn new() -> Self {
            Bench(Tally::default(), Instant::now())
        }

        fn tell(&mut self, event: RunEvent) {
            self.0.apply(&event, |_| Some(1), None, self.1);
        }

        /// Queues `count` runs as one request, numbered from `from`.
        fn queue(&mut self, from: u32, count: u32) {
            for n in 0..count {
                self.tell(RunEvent::JobQueued {
                    job: id(from + n),
                    batch: (count > 1).then(|| JobBatch {
                        first: id(from),
                        index: n + 1,
                        total: count,
                    }),
                });
            }
        }

        fn start(&mut self, n: u32) {
            self.tell(RunEvent::JobStarted { job: id(n) });
        }

        fn end(&mut self, n: u32, status: JobStatus) {
            self.tell(RunEvent::JobFinished {
                job: id(n),
                status,
                outputs: Vec::new(),
                error: None,
            });
        }

        fn run(&self) -> &Session {
            self.0.session(1).unwrap()
        }
    }

    #[test]
    fn runs_added_while_others_go_join_them() {
        let mut b = Bench::new();
        b.queue(1, 380);
        assert_eq!((b.run().total, b.run().added), (380, None));
        b.start(1);
        b.end(1, JobStatus::Succeeded);
        b.queue(1001, 12);
        assert_eq!(b.run().total, 392);
        assert_eq!(b.run().added.unwrap().0, 12);
        assert_eq!(b.run().done(), 1);
    }

    #[test]
    fn a_run_after_the_last_one_starts_a_new_count() {
        let mut b = Bench::new();
        b.queue(1, 2);
        for n in [1, 2] {
            b.start(n);
            b.end(n, JobStatus::Failed);
        }
        assert!(!b.run().live() && b.run().failed == 2);
        b.queue(3, 1);
        assert_eq!((b.run().total, b.run().failed, b.run().added), (1, 0, None));
    }

    #[test]
    fn failures_count_whatever_the_last_run_did() {
        let mut b = Bench::new();
        b.queue(1, 6);
        for n in 1..=6 {
            b.start(n);
            let ok = n != 2 && n != 4;
            b.end(
                n,
                if ok {
                    JobStatus::Succeeded
                } else {
                    JobStatus::Failed
                },
            );
        }
        assert_eq!((b.run().failed, b.run().ok), (2, 4));
    }

    #[test]
    fn stopping_this_run_leaves_the_others() {
        let mut b = Bench::new();
        b.queue(1, 5);
        b.start(1);
        let now = b.1;
        assert_eq!(b.0.stop(1, false, now), [id(1)]);
        assert!(b.run().stop.is_some());
        b.end(1, JobStatus::Cancelled);
        assert!(b.run().stop.is_none() && b.run().stopped.is_none());
        assert_eq!(
            (b.run().done(), b.run().total, b.run().live()),
            (1, 5, true)
        );
    }

    #[test]
    fn stopping_lasts_until_the_engine_has_ended_every_run() {
        let mut b = Bench::new();
        b.queue(1, 5);
        b.start(1);
        b.end(1, JobStatus::Succeeded);
        b.start(2);
        let now = b.1;
        // What waits goes first, so nothing starts when the running one ends.
        assert_eq!(b.0.stop(1, true, now), [id(5), id(4), id(3), id(2)]);
        for n in [5, 4, 3] {
            b.end(n, JobStatus::Cancelled);
            assert!(b.run().stop.is_some());
        }
        b.end(2, JobStatus::Cancelled);
        assert!(b.run().stop.is_none() && !b.run().live());
        assert_eq!(b.run().stopped, Some((2, 4)));
    }

    #[test]
    fn another_workflow_keeps_its_own_count() {
        let mut t = Tally::default();
        let now = Instant::now();
        for (n, uid) in [(1, 7), (2, 8)] {
            let queued = RunEvent::JobQueued {
                job: id(n),
                batch: None,
            };
            t.apply(&queued, |_| Some(uid), None, now);
        }
        assert_eq!(t.stop(7, true, now), [id(1)]);
        assert!(t.session(8).unwrap().stop.is_none());
    }

    #[test]
    fn run_until_stopped_goes_on_in_one_count() {
        let mut t = Tally::default();
        let now = Instant::now();
        for n in 1..=3 {
            let queued = RunEvent::JobQueued {
                job: id(n),
                batch: None,
            };
            t.apply(&queued, |_| Some(1), Some(1), now);
            let done = RunEvent::JobFinished {
                job: id(n),
                status: JobStatus::Succeeded,
                outputs: Vec::new(),
                error: None,
            };
            t.apply(&done, |_| None, Some(1), now);
        }
        assert_eq!(
            (t.session(1).unwrap().ok, t.session(1).unwrap().until),
            (3, true)
        );
        // Told to end after this run while the fourth was on its way: it counts, and the next Run starts anew.
        t.session_mut(1).unwrap().last_comes = true;
        for (n, total) in [(4, 4), (5, 1)] {
            let queued = RunEvent::JobQueued {
                job: id(n),
                batch: None,
            };
            t.apply(&queued, |_| Some(1), None, now);
            let done = RunEvent::JobFinished {
                job: id(n),
                status: JobStatus::Succeeded,
                outputs: Vec::new(),
                error: None,
            };
            t.apply(&done, |_| None, None, now);
            assert_eq!(t.session(1).unwrap().ok, total);
        }
    }
}
