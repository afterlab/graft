//! The worker slot: one for all jobs with worker nodes and for the steps of the assistant (`step`). It goes to the first
//! waiting job in the queue's order, which can still change while they wait. A step comes behind every job: it gets the
//! slot when no job waits and gives it back as soon as one does. So that a long queue does not silence the assistant, a
//! step that waited while a job ran has the slot for a while (`RuntimeConfig.step_share`) before the next job.

use crate::{
    exec::Cancel,
    jobs::JobId,
    runtime::{Queued, Runtime},
};
use graft_protocol::CancelReason;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, VecDeque},
    sync::{Arc, Mutex},
};
use tokio::sync::oneshot;

/// A compiled job that waits for the worker slot.
struct Waiting {
    job: JobId,
    priority: i32,
    seq: u64,
    start: oneshot::Sender<Slot>,
}

#[derive(Default)]
pub(crate) struct Turns(Mutex<State>);

#[derive(Default)]
struct State {
    holder: Option<Holder>,
    waiting: Vec<Waiting>,
    /// The steps that wait, by their number.
    steps: VecDeque<(u64, oneshot::Sender<StepSlot>)>,
    /// A job had the slot last.
    after_job: bool,
    /// The queue is paused: jobs keep their places and none gets the slot.
    held: bool,
}

enum Holder {
    Job,
    Step {
        pause: Arc<Cancel>,
        /// It keeps the slot although jobs wait, until its share is over.
        shares: bool,
    },
}

/// The worker slot in the hands of a job or a step; dropped, it goes to the next one.
pub(crate) struct Slot(Arc<Turns>);

impl Drop for Slot {
    fn drop(&mut self) {
        crate::lock(&self.0.0).holder = None;
        self.0.call_next();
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
        let mut state = crate::lock(&self.slot.0.0);
        if let Some(Holder::Step { shares, .. }) = &mut state.holder {
            *shares = false;
        }
        state.pause_step();
    }
}

impl State {
    fn job_can_go(&self) -> bool {
        !self.held && !self.waiting.is_empty()
    }

    fn pause_step(&self) {
        if let Some(Holder::Step {
            pause,
            shares: false,
        }) = &self.holder
            && self.job_can_go()
        {
            pause.cancel(CancelReason::User);
        }
    }
}

impl Turns {
    /// Takes a place among the waiting jobs; the slot comes through the receiver.
    pub fn join(self: &Arc<Self>, job: JobId, priority: i32, seq: u64) -> oneshot::Receiver<Slot> {
        let (start, slot) = oneshot::channel();
        let mut state = crate::lock(&self.0);
        state.waiting.push(Waiting {
            job,
            priority,
            seq,
            start,
        });
        state.pause_step();
        drop(state);
        self.call_next();
        slot
    }

    /// Pauses the queue, or lets it go on.
    pub fn hold(self: &Arc<Self>, held: bool) {
        let mut state = crate::lock(&self.0);
        state.held = held;
        state.pause_step();
        drop(state);
        self.call_next();
    }

    pub fn jobs_wait(&self) -> bool {
        !crate::lock(&self.0).waiting.is_empty()
    }

    pub fn job_runs(&self) -> bool {
        matches!(crate::lock(&self.0).holder, Some(Holder::Job))
    }

    /// A job was cancelled while it waited.
    pub fn leave(&self, job: &JobId) {
        crate::lock(&self.0).waiting.retain(|w| w.job != *job);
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
        if state.holder.is_some() {
            return;
        }
        let jobs_wait = state.job_can_go();
        if (!jobs_wait || state.after_job)
            && let Some((_, start)) = state.steps.pop_front()
        {
            let pause = Arc::new(Cancel::new());
            state.after_job = false;
            state.holder = Some(Holder::Step {
                pause: pause.clone(),
                shares: jobs_wait,
            });
            drop(state);
            drop(start.send(StepSlot {
                slot: Slot(self.clone()),
                pause,
                shares: jobs_wait,
            }));
            return;
        }
        if !jobs_wait {
            return;
        }
        let order = |&i: &usize| (Reverse(state.waiting[i].priority), state.waiting[i].seq);
        let Some(first) = (0..state.waiting.len()).min_by_key(order) else {
            return;
        };
        let next = state.waiting.swap_remove(first);
        state.after_job = true;
        state.holder = Some(Holder::Job);
        drop(state);
        // A job cancelled just now does not take it: the slot drops and goes to the one after.
        drop(next.start.send(Slot(self.clone())));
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
        let q = crate::lock(&self.inner.queue);
        let turns = crate::lock(&self.inner.turns.0);
        let mut order: Vec<(i32, u64, &JobId)> = q
            .iter()
            .map(|j| (j.state.priority, j.seq, &j.state.id))
            .chain(turns.waiting.iter().map(|w| (w.priority, w.seq, &w.job)))
            .collect();
        order.sort_by_key(|(priority, seq, _)| (Reverse(*priority), *seq));
        order.into_iter().map(|(_, _, id)| id.clone()).collect()
    }

    /// Puts these waiting jobs at the front of the queue, in the order given; the others follow as they were. A
    /// job of a higher priority still runs before one of a lower priority.
    pub fn run_first(&self, jobs: &[JobId]) {
        let first: HashMap<&JobId, usize> = jobs.iter().zip(0..).collect();
        let mut q = crate::lock(&self.inner.queue);
        let mut turns = crate::lock(&self.inner.turns.0);
        let mut by_priority: BTreeMap<i32, Vec<(&JobId, &mut u64)>> = BTreeMap::new();
        for Queued { state, seq, .. } in q.iter_mut() {
            let group = by_priority.entry(state.priority).or_default();
            group.push((&state.id, seq));
        }
        for w in turns.waiting.iter_mut() {
            let group = by_priority.entry(w.priority).or_default();
            group.push((&w.job, &mut w.seq));
        }
        for group in by_priority.into_values() {
            reorder(group, &first);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(name: &str) -> JobId {
        JobId(name.into())
    }

    #[test]
    fn the_slot_goes_to_the_first_in_the_changed_order() {
        let turns = Arc::new(Turns::default());
        let mut ready: Vec<_> = ["a", "b", "c", "d"]
            .iter()
            .zip(0..)
            .map(|(name, seq)| (*name, turns.join(job(name), 0, seq)))
            .collect();
        let mut urgent = turns.join(job("urgent"), 1, 9);
        let (_, mut first) = ready.remove(0);
        let running = first.try_recv().expect("the slot was free");
        assert!(urgent.try_recv().is_err(), "one job at a time");

        // "b" is cancelled, "d" moves before "c".
        turns.leave(&job("b"));
        ready.remove(0);
        let (d, c) = (job("d"), job("c"));
        let first = HashMap::from([(&d, 0), (&c, 1)]);
        let mut state = crate::lock(&turns.0);
        let same = state.waiting.iter_mut().filter(|w| w.priority == 0);
        reorder(same.map(|w| (&w.job, &mut w.seq)).collect(), &first);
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
        let mut second = turns.join(job("b"), 0, 2);
        let mut first = turns.join(job("a"), 0, 1);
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
}
