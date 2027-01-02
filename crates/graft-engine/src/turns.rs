//! Whose turn it is. Every job has a place here from the moment it is queued, and can have its turn once it is compiled,
//! which happens a little before (`next_to_compile`). There is one worker slot, for all jobs with worker
//! nodes and for the steps of the assistant (`step`): it goes to the first waiting job in the queue's order, which can
//! still change while they wait. A step comes behind every job: it gets the slot when no job waits and gives it back as
//! soon as one does. So that a long queue does not silence the assistant, a step that waited while a job ran has the slot
//! for a while (`RuntimeConfig.step_share`) before the next job. Jobs without worker nodes start at once beside the
//! others, but the runs of one batch start one after the other ([`Lane`]).

use crate::{exec::Cancel, jobs::JobId, runtime::Runtime};
use graft_protocol::CancelReason;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque},
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};
use tokio::sync::oneshot;

/// So many compiled runs of one batch or open workflow wait: the worker never waits for a compile, and the others are
/// compiled with the files, models and seeds as they are when their turn comes near.
const AHEAD: usize = 2;
/// How long after a job ended what its worker says is still about it, while nobody else has the worker.
const LATE: Duration = Duration::from_secs(2);

/// Which jobs go one after the other: the runs of a batch, and a batch with the other runs of its open workflow.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Lane {
    /// The batch, by its first job.
    pub batch: Option<JobId>,
    pub doc: Option<String>,
}

impl Lane {
    fn shared(&self, other: &Lane) -> bool {
        let same_batch = self.batch.is_some() && self.batch == other.batch;
        let batched = self.batch.is_some() || other.batch.is_some();
        same_batch || (batched && self.doc.is_some() && self.doc == other.doc)
    }

    /// Both are single runs of one open workflow, or of none.
    fn single_of_same(&self, other: &Lane) -> bool {
        self.batch.is_none() && other.batch.is_none() && self.doc == other.doc
    }
}

/// The lanes of the jobs before one, for a look at all that wait in one pass.
#[derive(Default)]
struct Taken<'a> {
    batches: HashSet<&'a JobId>,
    docs: HashSet<&'a str>,
    batched_docs: HashSet<&'a str>,
}

impl<'a> Taken<'a> {
    fn add(&mut self, lane: &'a Lane) {
        self.batches.extend(&lane.batch);
        if let Some(doc) = &lane.doc {
            self.docs.insert(doc);
            if lane.batch.is_some() {
                self.batched_docs.insert(doc);
            }
        }
    }

    /// A job before it shares its lane ([`Lane::shared`]).
    fn holds(&self, lane: &Lane) -> bool {
        lane.batch
            .as_ref()
            .is_some_and(|b| self.batches.contains(b))
            || lane.doc.as_deref().is_some_and(|doc| match lane.batch {
                Some(_) => self.docs.contains(doc),
                None => self.batched_docs.contains(doc),
            })
    }
}

/// What a job asks for when it takes its place.
pub(crate) struct Ask {
    pub job: JobId,
    pub priority: i32,
    pub seq: u64,
    pub lane: Lane,
    pub worker: bool,
    /// It runs already and found only now that it needs the worker: no pause and no lane keeps it from ending.
    pub begun: bool,
}

/// A job that waits for its turn.
struct Waiting {
    ask: Ask,
    /// What its turn is told through; none until it is compiled.
    start: Option<oneshot::Sender<Slot>>,
    /// `ask.worker` is from a look at its workflow. Else it counts as one with worker nodes until it is compiled.
    known: bool,
}

impl Waiting {
    fn order(&self) -> (Reverse<i32>, u64) {
        (Reverse(self.ask.priority), self.ask.seq)
    }
}

#[derive(Default)]
pub(crate) struct Turns(Mutex<State>);

#[derive(Default)]
struct State {
    holder: Option<Holder>,
    waiting: Vec<Waiting>,
    /// The jobs that go now, with the worker slot or without.
    going: Vec<(JobId, Lane)>,
    /// The steps that wait, by their number.
    steps: VecDeque<(u64, oneshot::Sender<StepSlot>)>,
    /// The job that had the slot last, and until when.
    had: Option<(JobId, Instant)>,
    /// A job had the slot last.
    after_job: bool,
    /// The queue is paused: jobs keep their places and none gets the slot.
    held: bool,
}

enum Holder {
    Job(JobId),
    Step {
        pause: Arc<Cancel>,
        /// It keeps the slot although jobs wait, until its share is over.
        shares: bool,
    },
}

/// The turn of a job or a step, with the worker slot when it needs it; dropped, the next one has its turn.
pub(crate) struct Slot {
    turns: Arc<Turns>,
    job: Option<JobId>,
    worker: bool,
}

impl Slot {
    pub fn has_worker(&self) -> bool {
        self.worker
    }

    /// The job goes on with the worker slot of `other`.
    pub fn take_worker(&mut self, mut other: Slot) {
        self.worker |= std::mem::take(&mut other.worker);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut state = crate::lock(&self.turns.0);
        if self.worker
            && let Some(Holder::Job(job)) = state.holder.take()
        {
            state.had = Some((job, Instant::now()));
        }
        if let Some(job) = &self.job {
            state.going.retain(|(j, _)| j != job);
        }
        drop(state);
        self.turns.call_next();
    }
}

/// The slot of a step.
pub(crate) struct StepSlot {
    slot: Slot,
    /// Set when a job wants the slot back.
    pub pause: Arc<Cancel>,
    /// Jobs waited when the step got it: it is the step's for its share of the time only.
    pub shares: bool,
}

impl StepSlot {
    /// The share of the time is over: a waiting job gets the slot, now or when one comes.
    pub fn share_over(&self) {
        let mut state = crate::lock(&self.slot.turns.0);
        if let Some(Holder::Step { shares, .. }) = &mut state.holder {
            *shares = false;
        }
        state.pause_step();
    }
}

impl State {
    /// The job that gets the worker slot next, which may have to be compiled first. The order holds: while the first one
    /// waits for the run before it, no other takes its place.
    fn next_worker(&self) -> Option<usize> {
        let waits = |w: &Waiting| w.ask.worker && (w.ask.begun || !self.held);
        let first = (0..self.waiting.len())
            .filter(|&i| waits(&self.waiting[i]))
            .min_by_key(|&i| (!self.waiting[i].ask.begun, self.waiting[i].order()))?;
        let ask = &self.waiting[first].ask;
        let blocked = !ask.begun && self.going.iter().any(|(_, lane)| lane.shared(&ask.lane));
        (!blocked).then_some(first)
    }

    /// The jobs without worker nodes whose turn it is.
    fn free_to_go(&self) -> Vec<JobId> {
        if self.held || self.waiting.iter().all(|w| w.ask.worker) {
            return Vec::new();
        }
        let mut order: Vec<&Waiting> = self.waiting.iter().collect();
        order.sort_by_key(|w| w.order());
        let mut taken = Taken::default();
        self.going.iter().for_each(|(_, lane)| taken.add(lane));
        let mut go = Vec::new();
        for w in order {
            if !w.ask.worker && w.start.is_some() && !taken.holds(&w.ask.lane) {
                go.push(w.ask.job.clone());
            }
            taken.add(&w.ask.lane);
        }
        go
    }

    /// Takes a waiting job out, as one that goes.
    fn start(&mut self, at: usize) -> Waiting {
        let next = self.waiting.swap_remove(at);
        if !next.ask.begun {
            let lane = next.ask.lane.clone();
            self.going.push((next.ask.job.clone(), lane));
        }
        next
    }

    fn pause_step(&self) {
        if let Some(Holder::Step {
            pause,
            shares: false,
        }) = &self.holder
            && let Some(next) = self.next_worker()
            && self.waiting[next].start.is_some()
        {
            pause.cancel(CancelReason::User);
        }
    }
}

impl Turns {
    /// Takes a place among the waiting jobs for one that is compiled; the turn comes through the receiver.
    pub fn join(self: &Arc<Self>, ask: Ask) -> oneshot::Receiver<Slot> {
        let (start, slot) = oneshot::channel();
        let mut state = crate::lock(&self.0);
        state.waiting.push(Waiting {
            ask,
            start: Some(start),
            known: true,
        });
        self.joined(state, false);
        slot
    }

    /// Takes a place for a job that is not compiled yet. `worker`: whether its workflow has worker nodes, when that is known.
    pub fn place(&self, ask: Ask, worker: Option<bool>) {
        crate::lock(&self.0).waiting.push(Waiting {
            ask: Ask {
                worker: worker.unwrap_or(true),
                ..ask
            },
            start: None,
            known: worker.is_some(),
        });
    }

    /// The runs of this batch that are not compiled have worker nodes, or have none, as far as one of them shows.
    pub fn know(&self, batch: &JobId, worker: bool) {
        for w in &mut crate::lock(&self.0).waiting {
            if w.start.is_none() && !w.known && w.ask.lane.batch.as_ref() == Some(batch) {
                (w.ask.worker, w.known) = (worker, true);
            }
        }
    }

    /// The first job in the queue's order that is to be compiled now: one with fewer than [`AHEAD`] compiled runs of its
    /// lane before it. Single runs do not wait for each other, so of those only the ones with worker nodes
    /// count for one with worker nodes; and one nothing is known of is compiled to find out.
    pub fn next_to_compile(&self) -> Option<JobId> {
        let state = crate::lock(&self.0);
        let compiled: Vec<&Waiting> = (state.waiting.iter())
            .filter(|w| w.start.is_some() && !w.ask.begun)
            .collect();
        let near = |w: &&Waiting| {
            let lane = &w.ask.lane;
            let before = compiled.iter().filter(|c| {
                c.order() < w.order()
                    && (c.ask.lane.shared(lane)
                        || w.known
                            && c.ask.worker == w.ask.worker
                            && c.ask.lane.single_of_same(lane))
            });
            before.take(AHEAD).count() < AHEAD
        };
        let waiting = state.waiting.iter().filter(|w| w.start.is_none());
        let next = waiting.filter(near).min_by_key(|w| w.order());
        next.map(|w| w.ask.job.clone())
    }

    /// The job is compiled: it can have its turn, which comes through the receiver. Gives its place in the order too; none
    /// when it was cancelled meanwhile.
    pub fn ready(
        self: &Arc<Self>,
        job: &JobId,
        worker: bool,
    ) -> Option<(u64, oneshot::Receiver<Slot>)> {
        let (start, slot) = oneshot::channel();
        let mut state = crate::lock(&self.0);
        let at = state.waiting.iter().position(|w| w.ask.job == *job)?;
        let mut w = state.waiting.swap_remove(at);
        let freed = w.ask.worker && !worker;
        (w.ask.worker, w.known, w.start) = (worker, true, Some(start));
        let seq = w.ask.seq;
        state.waiting.push(w);
        self.joined(state, freed);
        Some((seq, slot))
    }

    /// The last one that waits can have its turn now. `freed`: it no longer keeps the worker slot from those after it.
    fn joined(self: &Arc<Self>, state: MutexGuard<'_, State>, freed: bool) {
        // A new job frees nobody: only itself can have its turn now.
        let waits = state.waiting.split_last().is_some_and(|(new, others)| {
            !new.ask.worker
                && (state.held
                    || (state.going.iter()).any(|(_, lane)| lane.shared(&new.ask.lane))
                    || (others.iter())
                        .any(|w| w.order() < new.order() && w.ask.lane.shared(&new.ask.lane)))
        });
        state.pause_step();
        drop(state);
        if freed || !waits {
            self.call_next();
        }
    }

    /// Pauses the queue, or lets it go on.
    pub fn hold(self: &Arc<Self>, held: bool) {
        let mut state = crate::lock(&self.0);
        state.held = held;
        state.pause_step();
        drop(state);
        self.call_next();
    }

    /// The job that has the worker, or had it a moment ago: what a worker said last arrives after the job has ended.
    pub fn worker_job(&self) -> Option<JobId> {
        let state = crate::lock(&self.0);
        match &state.holder {
            Some(Holder::Job(job)) => Some(job.clone()),
            Some(Holder::Step { .. }) => None,
            None => {
                let had = state.had.as_ref();
                had.filter(|(_, at)| at.elapsed() < LATE)
                    .map(|(job, _)| job.clone())
            }
        }
    }

    pub fn jobs_wait(&self) -> bool {
        !crate::lock(&self.0).waiting.is_empty()
    }

    pub fn job_runs(&self) -> bool {
        !crate::lock(&self.0).going.is_empty()
    }

    /// These jobs were cancelled while they waited: none of them gets a turn because one before it left first. Gives those
    /// that did wait.
    pub fn leave(self: &Arc<Self>, jobs: &BTreeSet<&JobId>) -> Vec<JobId> {
        let mut state = crate::lock(&self.0);
        let before = state.waiting.len();
        let (gone, stay) = std::mem::take(&mut state.waiting)
            .into_iter()
            .partition(|w| jobs.contains(&w.ask.job));
        state.waiting = stay;
        let left = state.waiting.len() < before;
        drop(state);
        let gone: Vec<Waiting> = gone;
        let gone = gone.into_iter().map(|w| w.ask.job).collect();
        if left {
            self.call_next();
        }
        gone
    }

    /// Takes a place behind the jobs, and behind the steps that came before.
    pub fn join_step(self: &Arc<Self>, step: u64) -> oneshot::Receiver<StepSlot> {
        let (start, slot) = oneshot::channel();
        crate::lock(&self.0).steps.push_back((step, start));
        self.call_next();
        slot
    }

    pub fn leave_step(&self, step: u64) {
        crate::lock(&self.0).steps.retain(|(s, _)| *s != step);
    }

    fn call_next(self: &Arc<Self>) {
        let mut state = crate::lock(&self.0);
        let mut go = Vec::new();
        for job in state.free_to_go() {
            if let Some(at) = state.waiting.iter().position(|w| w.ask.job == job) {
                go.push(state.start(at));
            }
        }
        if state.holder.is_none() {
            let next = state.next_worker();
            if (next.is_none() || state.after_job)
                && let Some((_, start)) = state.steps.pop_front()
            {
                let pause = Arc::new(Cancel::new());
                state.after_job = false;
                state.holder = Some(Holder::Step {
                    pause: pause.clone(),
                    shares: next.is_some(),
                });
                drop(state);
                drop(start.send(StepSlot {
                    slot: Slot {
                        turns: self.clone(),
                        job: None,
                        worker: true,
                    },
                    pause,
                    shares: next.is_some(),
                }));
                return self.tell(go);
            }
            if let Some(next) = next.filter(|&i| state.waiting[i].start.is_some()) {
                let next = state.start(next);
                state.after_job = true;
                state.holder = Some(Holder::Job(next.ask.job.clone()));
                go.push(next);
            }
        }
        drop(state);
        self.tell(go);
    }

    /// A job cancelled just now does not take its turn: the slot drops and goes to the one after.
    fn tell(self: &Arc<Self>, go: Vec<Waiting>) {
        for Waiting { ask, start, .. } in go {
            let Some(start) = start else { continue };
            drop(start.send(Slot {
                turns: self.clone(),
                worker: ask.worker,
                job: (!ask.begun).then_some(ask.job),
            }));
        }
    }
}

/// Puts `first` in that order before the other jobs of one priority, by handing out their sequence numbers
/// again.
fn reorder(mut jobs: Vec<(&JobId, &mut u64)>, first: &HashMap<&JobId, usize>) {
    jobs.sort_by_key(|(id, seq)| (first.get(*id).copied().unwrap_or(usize::MAX), **seq));
    let mut slots: Vec<u64> = jobs.iter().map(|(_, seq)| **seq).collect();
    slots.sort_unstable();
    for ((_, seq), slot) in jobs.into_iter().zip(slots) {
        *seq = slot;
    }
}

impl Runtime {
    /// The jobs that wait for their turn (compiled already or not), in the order they will be taken.
    pub fn queued(&self) -> Vec<JobId> {
        let turns = crate::lock(&self.inner.turns.0);
        let mut order: Vec<&Waiting> = turns.waiting.iter().collect();
        order.sort_by_key(|w| w.order());
        order.into_iter().map(|w| w.ask.job.clone()).collect()
    }

    /// Puts these waiting jobs at the front of the queue, in the order given; the others follow as they were. A
    /// job of a higher priority still runs before one of a lower priority.
    pub fn run_first(&self, jobs: &[JobId]) {
        let first: HashMap<&JobId, usize> = jobs.iter().zip(0..).collect();
        let mut turns = crate::lock(&self.inner.turns.0);
        let mut by_priority: BTreeMap<i32, Vec<(&JobId, &mut u64)>> = BTreeMap::new();
        for w in turns.waiting.iter_mut() {
            let group = by_priority.entry(w.ask.priority).or_default();
            group.push((&w.ask.job, &mut w.ask.seq));
        }
        for group in by_priority.into_values() {
            reorder(group, &first);
        }
        drop(turns);
        // Another one is the first now, and another one is near its turn.
        self.inner.turns.call_next();
        self.inner.queue_wake.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(name: &str) -> JobId {
        JobId(name.into())
    }

    fn ask(name: &str, priority: i32, seq: u64) -> Ask {
        Ask {
            job: job(name),
            priority,
            seq,
            lane: Lane::default(),
            worker: true,
            begun: false,
        }
    }

    /// A run of a batch of an open workflow, without worker nodes.
    fn light(name: &str, seq: u64, batch: Option<&str>, doc: Option<&str>) -> Ask {
        Ask {
            lane: Lane {
                batch: batch.map(job),
                doc: doc.map(str::to_owned),
            },
            worker: false,
            ..ask(name, 0, seq)
        }
    }

    #[test]
    fn the_slot_goes_to_the_first_in_the_changed_order() {
        let turns = Arc::new(Turns::default());
        let mut ready: Vec<_> = ["a", "b", "c", "d"]
            .iter()
            .zip(0..)
            .map(|(name, seq)| (*name, turns.join(ask(name, 0, seq))))
            .collect();
        let mut urgent = turns.join(ask("urgent", 1, 9));
        let (_, mut first) = ready.remove(0);
        let running = first.try_recv().expect("the slot was free");
        assert!(urgent.try_recv().is_err(), "one job at a time");

        // "b" is cancelled, "d" moves before "c".
        turns.leave(&BTreeSet::from([&job("b")]));
        ready.remove(0);
        let (d, c) = (job("d"), job("c"));
        let first = HashMap::from([(&d, 0), (&c, 1)]);
        let mut state = crate::lock(&turns.0);
        let same = state.waiting.iter_mut().filter(|w| w.ask.priority == 0);
        reorder(same.map(|w| (&w.ask.job, &mut w.ask.seq)).collect(), &first);
        drop(state);

        drop(running);
        let running = urgent.try_recv().expect("a higher priority is first");
        drop(running);
        let (_, mut d) = ready.pop().expect("d");
        let (_, mut c) = ready.pop().expect("c");
        assert!(c.try_recv().is_err());
        let running = d.try_recv().expect("then the one moved up");
        // "c" goes away without a word: the slot is not lost.
        drop(c);
        drop(running);
        assert!(crate::lock(&turns.0).holder.is_none());
    }

    #[test]
    fn a_paused_queue_keeps_its_places_and_lets_the_assistant_work() {
        let turns = Arc::new(Turns::default());
        turns.hold(true);
        let mut second = turns.join(ask("b", 0, 2));
        let mut first = turns.join(ask("a", 0, 1));
        assert!(first.try_recv().is_err() && second.try_recv().is_err());
        let mut step = turns.join_step(1);
        let step = step.try_recv().expect("no job can go");
        assert!(!step.shares && !step.pause.is_set());

        turns.hold(false);
        assert!(step.pause.is_set(), "a job wants the slot now");
        drop(step);
        let running = first.try_recv().expect("in the old order");
        turns.hold(true);
        drop(running);
        assert!(second.try_recv().is_err());
        turns.hold(false);
        assert!(second.try_recv().is_ok());
    }

    #[test]
    fn the_runs_of_a_batch_start_one_after_the_other() {
        let turns = Arc::new(Turns::default());
        let mut a: Vec<_> = (0..3)
            .map(|n| turns.join(light(&format!("a{n}"), n, Some("a0"), Some("doc"))))
            .collect();
        let mut added = turns.join(light("b0", 3, Some("b0"), Some("doc")));
        let mut single = turns.join(light("s", 4, None, Some("doc")));
        let mut other = turns.join(light("o", 5, None, Some("another")));
        let first = a[0].try_recv().expect("nothing goes before it");
        assert!(other.try_recv().is_ok(), "another workflow goes beside it");
        assert!(
            a[1].try_recv().is_err() && added.try_recv().is_err() && single.try_recv().is_err()
        );
        // The second is cancelled, the queue pauses, and the run that goes ends.
        turns.leave(&BTreeSet::from([&job("a1")]));
        turns.hold(true);
        drop(first);
        assert!(a[2].try_recv().is_err(), "a pause holds it");
        turns.hold(false);
        let third = a[2].try_recv().expect("its turn");
        assert!(added.try_recv().is_err());
        drop(third);
        drop(added.try_recv().expect("runs added later come after"));
        assert!(single.try_recv().is_ok());
        assert!(crate::lock(&turns.0).going.is_empty());
    }

    /// Two runs of a workflow that are of no batch go side by side, as before.
    #[test]
    fn single_runs_do_not_wait_for_each_other() {
        let turns = Arc::new(Turns::default());
        let mut one = turns.join(light("1", 1, None, Some("doc")));
        let mut two = turns.join(light("2", 2, None, Some("doc")));
        let _one = one.try_recv().expect("at once");
        assert!(two.try_recv().is_ok());
    }

    #[test]
    fn a_run_that_goes_gets_the_worker_also_while_the_queue_is_paused() {
        let turns = Arc::new(Turns::default());
        let mut run = turns.join(light("a", 1, Some("a"), None));
        let mut run = run.try_recv().expect("it starts");
        let mut next = turns.join(ask("b", 0, 0));
        drop(next.try_recv().expect("the slot was free"));
        turns.hold(true);
        let mut later = turns.join(ask("c", 0, 2));
        let begun = Ask {
            begun: true,
            ..ask("a", 0, 1)
        };
        let worker = turns.join(begun).try_recv().expect("the run ends first");
        run.take_worker(worker);
        assert!(run.has_worker());
        turns.hold(false);
        assert!(later.try_recv().is_err(), "it has the worker");
        drop(run);
        assert!(later.try_recv().is_ok());
    }

    /// What a look at the workflow shows is enough for the order, and a run without worker nodes still passes the others.
    #[test]
    fn a_run_that_is_not_compiled_keeps_its_place() {
        let turns = Arc::new(Turns::default());
        let of = |name: &str, doc: &str, worker: bool, seq| Ask {
            worker,
            ..light(name, seq, None, Some(doc))
        };
        for (name, seq) in ["a", "b", "c", "d"].into_iter().zip(0..) {
            turns.place(of(name, "one", true, seq), Some(true));
        }
        turns.place(of("light", "one", false, 4), Some(false));
        turns.place(of("other", "two", true, 5), Some(true));
        let compile = |name: &str, worker| {
            assert_eq!(turns.next_to_compile(), Some(job(name)));
            turns.ready(&job(name), worker).expect("it waits").1
        };
        let mut a = compile("a", true);
        let running = a.try_recv().expect("the slot was free");
        let mut b = compile("b", true);
        let mut c = compile("c", true);
        // Two of this workflow wait now: "d" has time.
        let mut light = compile("light", false);
        assert!(light.try_recv().is_ok(), "it needs no worker");
        let mut other = compile("other", true);
        assert_eq!(turns.next_to_compile(), None);
        drop(running);
        drop(b.try_recv().expect("the next"));
        drop(c.try_recv().expect("and the next"));
        assert!(other.try_recv().is_err(), "\"d\" comes before it");
        // It turns out to need no worker: the slot goes to the one after.
        let mut d = compile("d", false);
        assert!(d.try_recv().is_ok());
        assert!(other.try_recv().is_ok());
        assert!(turns.ready(&job("gone"), true).is_none());
    }

    #[test]
    fn a_long_batch_is_cancelled_in_no_time() {
        let turns = Arc::new(Turns::default());
        let names: Vec<JobId> = (0..9999).map(|n| job(&format!("j{n}"))).collect();
        let since = std::time::Instant::now();
        let mut all: Vec<_> = (names.iter().zip(0..))
            .map(|(name, seq)| turns.join(light(&name.0, seq, Some("j0"), Some("doc"))))
            .collect();
        turns.leave(&names.iter().collect());
        assert!(all[1..].iter_mut().all(|r| r.try_recv().is_err()));
        assert!(since.elapsed().as_secs() < 5, "{:?}", since.elapsed());
    }
}
