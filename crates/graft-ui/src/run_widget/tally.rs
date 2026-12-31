//! Which runs belong to each workflow tab, as the engine reports them. Runs queued while others of the same workflow
//! go join them ("137 of 392"); the first run after all have ended starts anew, but for runs that come back: they go on
//! where they were stopped. How many ended and how is the board's to say ([`RunBoard::together`](crate::runs::RunBoard)),
//! the one count the Queue and the status bar have too.

use graft_engine::{JobId, JobStatus, RunEvent};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use crate::runs::{BatchTag, Part};

/// Stop was pressed: it lasts until the engine has ended each of these jobs.
#[derive(Clone, Debug)]
pub(super) struct Stop {
    /// The number of the run that went.
    pub at: u32,
    pub since: Instant,
    pub jobs: HashSet<JobId>,
}

/// Runs added while others go: for a moment, and as long as none of them starts, they can be taken back.
#[derive(Clone, Debug)]
pub(super) struct Added {
    pub size: u32,
    pub since: Instant,
    part: Part,
    jobs: Vec<JobId>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Session {
    /// The runs of this count, in the order they were queued.
    pub parts: Vec<Part>,
    /// In the order they were queued.
    waiting: BTreeMap<u64, JobId>,
    running: BTreeMap<u64, JobId>,
    /// The runs that came last to runs that went on.
    pub added: Option<Added>,
    /// It is a Run Until Stopped.
    pub until: bool,
    /// It was told to end after this run between two runs: the one on its way is still of this count.
    pub last_comes: bool,
    pub stop: Option<Stop>,
    /// The runs that were cancelled since the last one that ended by itself: it was stopped there.
    pub cut: u32,
    pub error: Option<String>,
    /// Run until stopped ended by itself: the next run would make nothing new.
    pub repeats: bool,
    /// Its message was read.
    pub closed: bool,
}

impl Session {
    pub fn live(&self) -> bool {
        !(self.waiting.is_empty() && self.running.is_empty())
    }

    /// The run that goes now: the first that was queued.
    pub fn now(&self) -> Option<&JobId> {
        self.running.values().next()
    }

    /// How many wait or go.
    pub fn size(&self) -> usize {
        self.running.len() + self.waiting.len()
    }

    pub fn going(&self) -> usize {
        self.running.len()
    }

    fn stopped(&mut self, job: &JobId) {
        if let Some(stop) = self.stop.as_mut() {
            stop.jobs.remove(job);
            if stop.jobs.is_empty() {
                self.stop = None;
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Tally {
    sessions: HashMap<u64, Session>,
    /// The workflow tab and the place in the queue of each job that waits or goes.
    jobs: HashMap<JobId, (u64, u64)>,
    next: u64,
    /// Cancelled runs that were queued again: the job each was, and those of them that had not ended yet.
    back: HashMap<JobId, JobId>,
    returned: HashSet<JobId>,
}

impl Tally {
    pub fn session(&self, uid: u64) -> Option<&Session> {
        self.sessions.get(&uid)
    }

    pub fn session_mut(&mut self, uid: u64) -> Option<&mut Session> {
        self.sessions.get_mut(&uid)
    }

    /// Cancelled jobs were queued again: the old and the new id of each.
    pub fn came_back(&mut self, jobs: impl IntoIterator<Item = (JobId, JobId)>) {
        for (old, new) in jobs {
            if self.jobs.contains_key(&old) {
                self.returned.insert(old.clone());
            }
            self.back.insert(new, old);
        }
    }

    /// `uid`: the workflow a new job runs; `until`: the workflow that runs until it is stopped, and its batch;
    /// `tag`: the batch the app itself gave a new job.
    pub fn apply(
        &mut self,
        event: &RunEvent,
        uid: impl FnOnce(&JobId) -> Option<u64>,
        until: Option<(u64, u64)>,
        tag: Option<u64>,
        now: Instant,
    ) {
        match event {
            RunEvent::JobQueued { job, batch } => {
                let was = self.back.remove(job);
                let Some(uid) = uid(job).filter(|_| !self.jobs.contains_key(job)) else {
                    return;
                };
                let until = until.filter(|u| u.0 == uid).map(|u| u.1);
                let (part, size) = match (until.or(tag), batch) {
                    (_, Some(b)) => (Part::Batch(BatchTag::of(b).id), b.total),
                    (Some(id), None) => (Part::Batch(id), 1),
                    (None, None) => (Part::One(job.clone()), 1),
                };
                let session = self.sessions.entry(uid).or_default();
                // One that comes back has the place it had; of a batch that is counted here already it has none of its own.
                let old = was.map(Part::One);
                let at = session.parts.iter().position(|p| Some(p) == old.as_ref());
                if let Some(at) = at {
                    match session.parts.contains(&part) {
                        true => drop(session.parts.remove(at)),
                        false => session.parts[at] = part.clone(),
                    }
                }
                let (live, known) = (session.live(), session.parts.contains(&part));
                let last = std::mem::take(&mut session.last_comes);
                let goes_on = (until.is_some() || last) && session.until;
                if !(live || known || goes_on) {
                    *session = Session {
                        until: until.is_some(),
                        ..Session::default()
                    };
                }
                if !known {
                    session.parts.push(part.clone());
                    session.added = live.then(|| Added {
                        size,
                        since: now,
                        part: part.clone(),
                        jobs: Vec::new(),
                    });
                }
                if let Some(added) = session.added.as_mut().filter(|a| a.part == part) {
                    added.jobs.push(job.clone());
                }
                (session.cut, session.closed) = (0, false);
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
                session.added.take_if(|a| a.jobs.contains(job));
            }
            RunEvent::JobFinished {
                job, status, error, ..
            } => {
                let Some((uid, at)) = self.jobs.remove(job) else {
                    return;
                };
                let returned = self.returned.remove(job);
                let Some(session) = self.sessions.get_mut(&uid) else {
                    return;
                };
                session.waiting.remove(&at);
                session.running.remove(&at);
                if let Some(e) = error {
                    session.error.get_or_insert_with(|| e.message.clone());
                }
                match status {
                    JobStatus::Cancelled if returned => {}
                    JobStatus::Cancelled => session.cut += 1,
                    _ => session.cut = 0,
                }
                session.stopped(job);
            }
            _ => {}
        }
    }

    /// The run that goes, or `all` that are left: the jobs to cancel.
    pub fn left(&self, uid: u64, all: bool) -> Vec<JobId> {
        let Some(session) = self.sessions.get(&uid) else {
            return Vec::new();
        };
        let mut jobs = session.running.values().chain(session.waiting.values());
        match all {
            true => jobs.cloned().collect(),
            false => jobs.next().cloned().into_iter().collect(),
        }
    }

    /// The runs added last leave the count, and their end counts nowhere: the jobs to cancel.
    pub fn take_added(&mut self, uid: u64) -> Vec<JobId> {
        let Some(session) = self.sessions.get_mut(&uid) else {
            return Vec::new();
        };
        let Some(added) = session.added.take() else {
            return Vec::new();
        };
        session.parts.retain(|p| *p != added.part);
        session.waiting.retain(|_, job| !added.jobs.contains(job));
        self.returned.extend(added.jobs.iter().cloned());
        added.jobs
    }

    /// These jobs were told to stop, while the run with the number `at` went.
    pub fn stop(&mut self, uid: u64, jobs: &[JobId], at: u32, now: Instant) {
        let Some(session) = self.sessions.get_mut(&uid).filter(|_| !jobs.is_empty()) else {
            return;
        };
        session.added = None;
        session.stop = Some(Stop {
            at,
            since: now,
            jobs: jobs.iter().cloned().collect(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::{Progress, RunBoard};
    use core::prelude::v1::test;
    use graft_engine::JobBatch;

    fn id(n: u32) -> JobId {
        JobId(format!("j{n}"))
    }

    /// The count of the widget and the board it stands on, fed with the same events.
    struct Bench(Tally, RunBoard, Instant);

    impl Bench {
        fn new() -> Self {
            Bench(Tally::default(), RunBoard::default(), Instant::now())
        }

        fn tell_of(&mut self, uid: u64, until: Option<(u64, u64)>, event: RunEvent) {
            self.1.apply(&event);
            let tag = match &event {
                RunEvent::JobQueued { job, .. } => self.1.job(job).and_then(|j| j.batch),
                _ => None,
            };
            let tag = tag.map(|t| t.id);
            self.0.apply(&event, |_| Some(uid), until, tag, self.2);
        }

        fn tell(&mut self, event: RunEvent) {
            self.tell_of(1, None, event);
        }

        /// Queues `count` runs as one request, numbered from `from`.
        fn queue(&mut self, from: u32, count: u32) {
            for n in 0..count {
                self.tell(queued(from + n, from, n + 1, count));
            }
        }

        fn start(&mut self, n: u32) {
            self.tell(RunEvent::JobStarted { job: id(n) });
        }

        fn end(&mut self, n: u32, status: JobStatus) {
            self.tell(ended(n, status));
        }

        fn run(&self) -> &Session {
            self.0.session(1).unwrap()
        }

        fn stands(&self) -> Progress {
            self.1.together(&self.run().parts)
        }

        /// How many runs there are, and how many of them ended well, failed and were cancelled.
        fn counts(&self) -> (u32, u32, u32, u32) {
            let p = self.stands();
            (
                p.total.unwrap(),
                p.tally.ok,
                p.tally.failed,
                p.tally.cancelled,
            )
        }

        fn stop(&mut self, all: bool) -> Vec<JobId> {
            let jobs = self.0.left(1, all);
            let at = self.stands().tally.done() + 1;
            self.0.stop(1, &jobs, at, self.2);
            jobs
        }

        /// The app brings runs back: the board and the widget hear of it, then the engine queues them.
        fn back(&mut self, pairs: &[(u32, u32)], event: impl Fn(u32) -> RunEvent) {
            for (old, _) in pairs {
                let tag = self.1.job(&id(*old)).and_then(|j| j.batch);
                self.1.came_back(&id(*old), tag);
            }
            self.0
                .came_back(pairs.iter().map(|(old, new)| (id(*old), id(*new))));
            for (_, new) in pairs {
                self.tell(event(*new));
            }
        }
    }

    fn queued(job: u32, first: u32, index: u32, total: u32) -> RunEvent {
        RunEvent::JobQueued {
            job: id(job),
            batch: (total > 1).then(|| JobBatch {
                first: id(first),
                index,
                total,
            }),
        }
    }

    fn ended(job: u32, status: JobStatus) -> RunEvent {
        RunEvent::JobFinished {
            job: id(job),
            status,
            outputs: Vec::new(),
            error: None,
        }
    }

    #[test]
    fn runs_added_while_others_go_join_them() {
        let mut b = Bench::new();
        b.queue(1, 380);
        assert!(b.counts().0 == 380 && b.run().added.is_none());
        b.start(1);
        b.end(1, JobStatus::Succeeded);
        b.queue(1001, 12);
        assert_eq!(b.counts(), (392, 1, 0, 0));
        assert_eq!(b.run().added.as_ref().unwrap().size, 12);
        b.start(1003);
        assert_eq!(b.1.number(&b.run().parts, &id(1003)), Some(383));
    }

    #[test]
    fn undo_takes_back_the_runs_added_last_and_no_other() {
        let mut b = Bench::new();
        b.queue(1, 5);
        b.start(1);
        b.queue(11, 3);
        let gone = b.0.take_added(1);
        assert_eq!(gone, [id(11), id(12), id(13)]);
        b.1.taken_back(&gone);
        assert_eq!((b.counts(), b.run().cut), ((5, 0, 0, 0), 0));
        for n in [11, 12, 13] {
            b.end(n, JobStatus::Cancelled);
        }
        assert_eq!((b.counts(), b.run().cut), ((5, 0, 0, 0), 0));
        assert!(b.run().live() && b.0.take_added(1).is_empty(), "once");
        // One of them has started: they are not taken back any more.
        b.queue(21, 2);
        b.start(21);
        assert!(b.run().added.is_none());
        assert_eq!(b.counts().0, 7);
    }

    #[test]
    fn a_run_after_the_last_one_starts_a_new_count() {
        let mut b = Bench::new();
        b.queue(1, 2);
        for n in [1, 2] {
            b.start(n);
            b.end(n, JobStatus::Failed);
        }
        assert!(!b.run().live() && b.counts().2 == 2);
        b.queue(3, 1);
        assert!(b.counts() == (1, 0, 0, 0) && b.run().added.is_none());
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
        assert_eq!(b.counts(), (6, 4, 2, 0));
    }

    #[test]
    fn stopping_this_run_leaves_the_others() {
        let mut b = Bench::new();
        b.queue(1, 5);
        b.start(1);
        assert_eq!(b.stop(false), [id(1)]);
        assert!(b.run().stop.is_some());
        b.end(1, JobStatus::Cancelled);
        assert!(b.run().stop.is_none() && b.run().live());
        assert_eq!(b.counts(), (5, 0, 0, 1));
        b.start(2);
        b.end(2, JobStatus::Succeeded);
        assert_eq!(b.run().cut, 0, "it went on");
    }

    #[test]
    fn stopping_lasts_until_the_engine_has_ended_every_run() {
        let mut b = Bench::new();
        b.queue(1, 5);
        b.start(1);
        b.end(1, JobStatus::Succeeded);
        b.start(2);
        assert_eq!(b.stop(true), [id(2), id(3), id(4), id(5)]);
        for n in [5, 4, 3] {
            b.end(n, JobStatus::Cancelled);
            assert!(b.run().stop.is_some());
        }
        b.end(2, JobStatus::Cancelled);
        assert!(b.run().stop.is_none() && !b.run().live());
        assert_eq!((b.run().cut, b.counts()), (4, (5, 1, 0, 4)));
    }

    /// Stopped after one of five, brought back while the run that went still stops, and finished: five of five, as the
    /// Queue counts them.
    #[test]
    fn runs_that_come_back_go_on_in_their_count() {
        let mut b = Bench::new();
        b.queue(1, 5);
        b.start(1);
        b.end(1, JobStatus::Succeeded);
        b.start(2);
        b.stop(true);
        for n in [3, 4, 5] {
            b.end(n, JobStatus::Cancelled);
        }
        let pairs = [(2, 12), (3, 13), (4, 14), (5, 15)];
        b.back(&pairs, |n| queued(n, 1, n - 10, 5));
        b.end(2, JobStatus::Cancelled);
        assert!(b.run().stop.is_none() && b.run().live());
        assert_eq!((b.run().cut, b.counts()), (0, (5, 1, 0, 0)));
        b.start(12);
        assert_eq!(b.1.number(&b.run().parts, &id(12)), Some(2));
        assert_eq!(b.stands().waiting, 3);
        for n in 12..=15 {
            b.start(n);
            b.end(n, JobStatus::Succeeded);
        }
        assert_eq!((b.run().live(), b.counts()), (false, (5, 5, 0, 0)));
    }

    /// The same for runs that were asked for one by one.
    #[test]
    fn single_runs_that_come_back_keep_their_places() {
        let mut b = Bench::new();
        for n in 1..=3 {
            b.queue(n, 1);
        }
        b.start(1);
        b.end(1, JobStatus::Succeeded);
        b.stop(true);
        b.end(2, JobStatus::Cancelled);
        b.end(3, JobStatus::Cancelled);
        assert_eq!(b.counts(), (3, 1, 0, 2));
        b.back(&[(2, 12), (3, 13)], |n| queued(n, n, 1, 1));
        assert_eq!(b.counts(), (3, 1, 0, 0));
        b.start(13);
        assert_eq!(b.1.number(&b.run().parts, &id(13)), Some(3));
    }

    #[test]
    fn another_workflow_keeps_its_own_count() {
        let mut b = Bench::new();
        b.tell_of(7, None, queued(1, 1, 1, 1));
        b.tell_of(8, None, queued(2, 2, 1, 1));
        let jobs = b.0.left(7, true);
        assert_eq!(jobs, [id(1)]);
        b.0.stop(7, &jobs, 1, b.2);
        assert!(b.0.session(8).unwrap().stop.is_none());
    }

    #[test]
    fn run_until_stopped_goes_on_in_one_count() {
        let mut b = Bench::new();
        let batch = 5;
        let tag = |index| BatchTag {
            id: batch,
            index,
            total: None,
        };
        for n in 1..=3 {
            b.tell_of(1, Some((1, batch)), queued(n, n, 1, 1));
            // The app names its batch when the engine has answered, here after the run's end.
            b.tell_of(1, Some((1, batch)), ended(n, JobStatus::Succeeded));
            b.1.set_batch(&[id(n)], tag(n));
        }
        assert!(b.run().until);
        assert_eq!((b.stands().total, b.stands().tally.ok), (None, 3));
        // Told to end after this run while the fourth was on its way: it counts.
        b.0.session_mut(1).unwrap().last_comes = true;
        b.queue(4, 1);
        b.1.set_batch(&[id(4)], tag(4));
        assert_eq!(b.1.number(&b.run().parts, &id(4)), Some(4));
        b.end(4, JobStatus::Cancelled);
        assert_eq!((b.stands().tally.ok, b.run().cut), (3, 1));
        // It comes back into that count, and the next Run starts anew.
        b.1.came_back(&id(4), Some(tag(4)));
        b.1.set_batch(&[id(14)], tag(4));
        b.0.came_back([(id(4), id(14))]);
        b.queue(14, 1);
        b.end(14, JobStatus::Succeeded);
        assert!(b.run().until);
        assert_eq!((b.stands().tally.ok, b.stands().tally.cancelled), (4, 0));
        b.queue(15, 1);
        assert_eq!((b.counts(), b.run().until), ((1, 0, 0, 0), false));
    }
}
