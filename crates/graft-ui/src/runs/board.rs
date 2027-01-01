//! The jobs the engine reported, newest first: status, the nodes each ran in order with their
//! timings, the failure, and which node is executing now with its step and an ETA; each batch as a whole, and
//! what the queue came to when it runs dry. Fed by the
//! bridge from `RunEvent`; read by the Queue panel and the status bar.

use graft_engine::{ErrorSummary, JobBatch, JobId, JobStatus, NodeRunState, OutputKind, RunEvent};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::Instant;

/// Jobs kept; older finished ones drop off the end of the list. Queued and running jobs always stay.
const KEEP_JOBS: usize = 40;

/// Finished runs it takes before the time left is said: the first one also loads the models.
const TIMED_RUNS: u32 = 2;

/// How much of a text a job made is kept to show.
const TEXT_SHOWN: usize = 400;

#[derive(Clone, Debug)]
pub struct NodeEntry {
    /// The node path as the engine names it.
    pub node: String,
    pub state: NodeRunState,
    /// What the run held it for.
    pub held: Option<String>,
    /// When the node first reported running (timeline offset), and how long it took once done.
    pub started: Option<Instant>,
    /// When its last step was done: its pace is that of whole steps, and the time left goes down between them.
    stepped: Option<Instant>,
    pub ms: Option<u64>,
    /// When it was done: a quick node can end without having reported that it runs.
    pub ended: Option<Instant>,
}

impl NodeEntry {
    /// The node's new state. A start of the worker or a load of a model is no step of its work, so its pace, the time
    /// left, is counted from after it.
    fn takes(&mut self, state: NodeRunState) {
        let waits = |s: &NodeRunState| matches!(s, NodeRunState::Running { activity, .. } if matches!(activity.as_str(), "start" | "load" | "place"));
        if waits(&self.state) && matches!(state, NodeRunState::Running { .. }) && !waits(&state) {
            self.started = Some(Instant::now());
        }
        let step = |s: &NodeRunState| match s {
            NodeRunState::Running { step, .. } => *step,
            _ => 0,
        };
        if step(&state) != step(&self.state) {
            self.stepped = Some(Instant::now());
        }
        self.state = state;
    }
}

#[derive(Clone, Debug)]
pub struct JobRun {
    pub id: JobId,
    pub status: JobStatus,
    pub title: String,
    pub started: Option<Instant>,
    pub finished: Option<Instant>,
    pub nodes: Vec<NodeEntry>,
    pub error: Option<ErrorSummary>,
    pub outputs: usize,
    /// How many of its files are saved ones (previews are not listed in Outputs), and the start of the first text it
    /// made.
    pub saved: usize,
    pub text: Option<String>,
    /// It was cancelled and has not ended yet: a node may take a while to stop.
    pub stopping: bool,
    /// The batch this job is one run of (a Run with a count above 1, or Run Until Cancelled).
    pub batch: Option<BatchTag>,
    /// The workflow it runs, as the estimates know it (`estimate`).
    pub work: Option<u64>,
    /// The size of the files it saved.
    pub bytes: u64,
    /// The nodes that only showed what they made.
    previews: Vec<String>,
}

/// One run of a batch: the batch, the run's number from 1, and how many runs the batch has (none: Run
/// Until Cancelled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchTag {
    pub id: u64,
    pub index: u32,
    pub total: Option<u32>,
}

/// Runs that are counted together: those of a batch, or one that is of none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Batch(u64),
    One(JobId),
}

impl BatchTag {
    /// The batch an event of the engine names.
    pub fn of(batch: &JobBatch) -> Self {
        BatchTag {
            id: engine_batch_id(&batch.first),
            index: batch.index,
            total: Some(batch.total),
        }
    }

    /// "3 of 10", or "run 3" for Run Until Cancelled.
    pub fn progress(&self) -> String {
        match self.total {
            Some(n) => format!("{} of {n}", self.index),
            None => format!("run {}", self.index),
        }
    }
}

/// The batch id of a batch the engine reported (a request of several runs, whoever sent it), apart from Run Until
/// Cancelled's, which the app counts up from 1.
fn engine_batch_id(first: &JobId) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    first.hash(&mut h);
    h.finish() | (1 << 63)
}

impl JobRun {
    fn new(id: JobId) -> Self {
        Self {
            id,
            status: JobStatus::Queued,
            title: String::new(),
            started: None,
            finished: None,
            nodes: Vec::new(),
            error: None,
            outputs: 0,
            saved: 0,
            text: None,
            stopping: false,
            batch: None,
            work: None,
            bytes: 0,
            previews: Vec::new(),
        }
    }

    /// "portrait, run 17 of 300": the workflow and the run, for a sentence.
    pub fn name(&self) -> String {
        let title = match self.title.as_str() {
            "" => "The workflow",
            title => title,
        };
        match self.batch {
            Some(tag) => match tag.total {
                Some(total) => format!("{title}, run {} of {total},", tag.index),
                None => format!("{title}, run {},", tag.index),
            },
            None => title.to_owned(),
        }
    }

    pub fn live(&self) -> bool {
        matches!(
            self.status,
            JobStatus::Queued | JobStatus::Compiling | JobStatus::Running
        )
    }

    /// Whether a node worked: not every result was there from an earlier run. What the engine does by itself in no time
    /// does not count (it does not say that it runs).
    pub fn worked(&self) -> bool {
        self.nodes.iter().any(|n| n.started.is_some())
    }

    /// The same, and it was more than showing a preview once more.
    pub fn computed(&self) -> bool {
        const NO_TIME: u64 = 1000;
        let shows = |n: &NodeEntry| self.previews.contains(&n.node) && n.ms.unwrap_or(0) < NO_TIME;
        (self.nodes.iter()).any(|n| n.started.is_some() && !shows(n))
    }

    /// It left nodes out because it was asked to: how long it took says nothing of a whole run.
    pub fn holds(&self) -> bool {
        self.nodes.iter().any(|n| n.held.is_some())
    }

    /// Seconds since the job began running (to its end once finished).
    pub fn elapsed_ms(&self) -> Option<u64> {
        let start = self.started?;
        Some(
            self.finished
                .unwrap_or_else(Instant::now)
                .duration_since(start)
                .as_millis() as u64,
        )
    }

    /// The node of this job that executes now.
    pub fn running(&self) -> Option<Running> {
        let entry = self
            .nodes
            .iter()
            .rev()
            .find(|n| matches!(n.state, NodeRunState::Running { .. }))?;
        let NodeRunState::Running {
            step,
            total,
            activity,
        } = &entry.state
        else {
            return None;
        };
        let eta_ms = entry
            .started
            .filter(|_| *step > 0 && total > step)
            .map(|start| {
                let last = entry.stepped.unwrap_or_else(Instant::now).max(start);
                let spent = last.duration_since(start).as_millis() as u64;
                let left = spent * u64::from(total - step) / u64::from(*step);
                left.saturating_sub(last.elapsed().as_millis() as u64)
            });
        Some(Running {
            job: self.id.clone(),
            node: entry.node.clone(),
            step: *step,
            total: *total,
            activity: activity.clone(),
            eta_ms,
        })
    }

    fn entry(&mut self, node: &str) -> &mut NodeEntry {
        let at = match self.nodes.iter().position(|n| n.node == node) {
            Some(at) => at,
            None => {
                self.nodes.push(NodeEntry {
                    node: node.to_owned(),
                    state: NodeRunState::Queued,
                    held: None,
                    started: None,
                    stepped: None,
                    ms: None,
                    ended: None,
                });
                self.nodes.len() - 1
            }
        };
        &mut self.nodes[at]
    }
}

/// The node being executed now.
#[derive(Clone, Debug)]
pub struct Running {
    pub job: JobId,
    pub node: String,
    pub step: u32,
    pub total: u32,
    pub activity: String,
    /// A rough time to finish this node from its pace so far.
    pub eta_ms: Option<u64>,
}

/// "about 40 s left", for the status bar and the Run widget. Of several runs it is what the ended ones tell
/// (`Progress::left_ms`); of one run alone, the estimate of the node that runs, from the steps it has done.
pub fn time_left_words(
    one_run: bool,
    batch_left_ms: Option<u64>,
    running: Option<&Running>,
) -> Option<String> {
    let ms = match one_run {
        true => running?.eta_ms,
        false => batch_left_ms,
    };
    // What takes longer than it was thought to has no time left that is worth a word.
    ms.filter(|ms| *ms > 0).map(crate::run_widget::left)
}

/// How the runs of a batch ended so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tally {
    pub ok: u32,
    pub failed: u32,
    pub cancelled: u32,
}

impl Tally {
    pub fn done(&self) -> u32 {
        self.ok + self.failed + self.cancelled
    }

    pub(crate) fn add(&mut self, status: JobStatus) {
        match status {
            JobStatus::Succeeded => self.ok += 1,
            JobStatus::Failed => self.failed += 1,
            JobStatus::Cancelled => self.cancelled += 1,
            JobStatus::Queued | JobStatus::Compiling | JobStatus::Running => {}
        }
    }
}

/// A batch as one thing: how its runs ended, and since when it goes. It outlives its jobs on the board.
#[derive(Clone, Debug)]
pub struct BatchState {
    pub id: u64,
    pub title: String,
    /// None: Run Until Cancelled.
    pub total: Option<u32>,
    pub tally: Tally,
    /// When its first run started and its last one ended, without the time between a stop and Bring Back.
    pub started: Option<Instant>,
    pub ended: Option<Instant>,
    /// How long the runs that ended by themselves took together.
    ran_ms: u64,
    /// How many runs worked, and computed something: the rest found every result there.
    worked: u32,
    computed: u32,
}

impl BatchState {
    fn new(tag: BatchTag) -> Self {
        Self {
            id: tag.id,
            title: String::new(),
            total: tag.total,
            tally: Tally::default(),
            started: None,
            ended: None,
            ran_ms: 0,
            worked: 0,
            computed: 0,
        }
    }

    /// Its runs had all ended, and some go again: the time between is none of its own.
    fn go_on(&mut self, now: Instant) {
        if let (Some(started), Some(ended)) = (&mut self.started, &mut self.ended) {
            *started += now.saturating_duration_since(*ended);
            *ended = now;
        }
    }

    fn count(&mut self, job: &JobRun) {
        self.tally.add(job.status);
        // A run that held a node is not one that found everything there.
        self.worked += u32::from(job.worked() || job.holds());
        self.computed += u32::from(job.computed() || job.holds());
        if let Some(start) = job.started {
            self.started = Some(self.started.map_or(start, |s| s.min(start)));
            if job.status != JobStatus::Cancelled {
                self.ran_ms += job.elapsed_ms().unwrap_or(0);
            }
        }
        self.ended = self.ended.max(job.finished);
    }
}

/// Where a batch that still goes stands.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    pub title: String,
    pub total: Option<u32>,
    pub tally: Tally,
    /// Runs that ended and worked, and those that computed something.
    pub worked: u32,
    pub computed: u32,
    pub running: usize,
    pub waiting: usize,
    /// All that wait or go were cancelled, and end as soon as their nodes let go.
    pub stopping: bool,
    /// Time since its first run started.
    pub elapsed_ms: Option<u64>,
    /// A rough time to its end, from what its finished runs took.
    pub left_ms: Option<u64>,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        match self.total {
            Some(total) if total > 0 => self.tally.done() as f32 / total as f32,
            _ => 0.0,
        }
    }
}

/// The time to the end of a batch whose runs go one after the other: `mean` per run, of which the one that goes has
/// had `spent`.
fn time_left(mean: u64, spent: Option<u64>, waiting: usize) -> u64 {
    let runs = waiting + usize::from(spent.is_some());
    (mean * runs as u64).saturating_sub(spent.unwrap_or(0).min(mean))
}

/// What the queue came to since it was last empty.
#[derive(Clone, Debug, Default)]
pub struct Drained {
    pub tally: Tally,
    pub outputs: usize,
    /// The first failure's message, and the runs to show: the first that failed, else the last one.
    pub error: Option<String>,
    pub show: Option<JobId>,
    /// The workflow, when all runs were of one.
    pub title: Option<String>,
    titles: usize,
    started: Option<Instant>,
    ended: Option<Instant>,
}

impl Drained {
    /// From the first start to the last end.
    pub fn ms(&self) -> u64 {
        let ended = self.ended.unwrap_or_else(Instant::now);
        let took = self.started.map(|s| ended.saturating_duration_since(s));
        took.map_or(0, |d| d.as_millis() as u64)
    }

    /// One more run is of this workflow; an empty name says nothing (yet).
    fn name(&mut self, title: &str) {
        let same = self.titles == 1 && self.title.as_deref() == Some(title);
        if !same && !title.is_empty() {
            self.titles += 1;
            self.title = (self.titles == 1).then(|| title.to_owned());
        }
    }

    fn add(&mut self, job: &JobRun) {
        self.tally.add(job.status);
        self.outputs += job.outputs;
        let first_failure = job.status == JobStatus::Failed && self.tally.failed == 1;
        if first_failure {
            self.error = job.error.as_ref().map(|e| e.message.clone());
        }
        if first_failure || (self.tally.failed == 0 && job.started.is_some()) {
            self.show = Some(job.id.clone());
        }
        self.name(&job.title);
        self.started = match (self.started, job.started) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.ended = self.ended.max(job.finished);
    }
}

#[derive(Clone, Debug, Default)]
pub struct RunBoard {
    /// By the order they came in.
    jobs: BTreeMap<u64, JobRun>,
    places: HashMap<JobId, u64>,
    next: u64,
    /// The jobs that ended, oldest first.
    ended: VecDeque<u64>,
    /// The batches of this session, oldest first.
    batches: Vec<BatchState>,
    /// The runs of no batch that ended.
    alone: HashMap<JobId, BatchState>,
    drained: Drained,
    /// Jobs that were cancelled and came back before they had ended: their end is not one of the batch's.
    returned: HashSet<JobId>,
    /// The ended jobs that are not kept any more.
    gone: HashSet<JobId>,
    /// Titles given before the engine's first event for the job arrived.
    titles: Vec<(JobId, String)>,
    works: HashMap<JobId, u64>,
    /// Batch tags given before the engine's first event for the job arrived.
    tags: Vec<(JobId, BatchTag)>,
}

impl RunBoard {
    /// Newest first.
    pub fn jobs(&self) -> impl DoubleEndedIterator<Item = &JobRun> {
        self.jobs.values().rev()
    }

    pub fn job(&self, id: &JobId) -> Option<&JobRun> {
        self.jobs.get(self.places.get(id)?)
    }

    /// Whether a job has ended, also one that is not kept any more. A job nothing is known of has not: the engine is
    /// about to report it.
    pub fn has_ended(&self, id: &JobId) -> bool {
        self.gone.contains(id) || self.job(id).is_some_and(|j| !j.live())
    }

    /// Jobs waiting to start.
    pub fn waiting(&self) -> usize {
        self.jobs()
            .filter(|j| j.status == JobStatus::Queued)
            .count()
    }

    /// Jobs queued or running.
    pub fn live(&self) -> usize {
        self.jobs.len() - self.ended.len()
    }

    /// The jobs queued or running, in the order they came in.
    pub fn live_jobs(&self) -> impl Iterator<Item = &JobRun> {
        self.jobs.values().filter(|j| j.live())
    }

    pub fn batch(&self, id: u64) -> Option<&BatchState> {
        self.batches.iter().rev().find(|b| b.id == id)
    }

    fn batch_mut(&mut self, tag: BatchTag) -> &mut BatchState {
        let at = match self.batches.iter().rposition(|b| b.id == tag.id) {
            Some(at) => at,
            None => {
                self.batches.push(BatchState::new(tag));
                self.batches.len() - 1
            }
        };
        &mut self.batches[at]
    }

    fn part(&self, part: &Part) -> Option<&BatchState> {
        match part {
            Part::Batch(id) => self.batch(*id),
            Part::One(job) => self.alone.get(job),
        }
    }

    /// The number of a run among these.
    pub fn number(&self, parts: &[Part], job: &JobId) -> Option<u32> {
        let tag = self.job(job)?.batch;
        let mut before = 0;
        for part in parts {
            match (part, tag) {
                (Part::Batch(id), Some(tag)) if tag.id == *id => return Some(before + tag.index),
                (Part::One(id), _) if id == job => return Some(before + 1),
                (Part::Batch(id), _) => before += self.batch(*id)?.total?,
                (Part::One(_), _) => before += 1,
            }
        }
        None
    }

    /// Where a batch stands, while runs of it wait or go.
    pub fn progress(&self, id: u64) -> Option<Progress> {
        Some(self.together(&[Part::Batch(id)])).filter(|p| p.running + p.waiting > 0)
    }

    /// Where these runs stand together.
    pub fn together(&self, parts: &[Part]) -> Progress {
        let of = |j: &&JobRun| {
            parts.iter().any(|p| match p {
                Part::Batch(id) => j.batch.is_some_and(|b| b.id == *id),
                Part::One(id) => j.id == *id,
            })
        };
        let mut batch = BatchState::new(BatchTag {
            id: 0,
            index: 1,
            total: Some(0),
        });
        for part in parts {
            let runs = self.part(part);
            let total = match (part, runs) {
                (Part::One(_), _) => Some(1),
                (_, Some(b)) => b.total,
                (_, None) => Some(0),
            };
            batch.total = batch.total.zip(total).map(|(a, b)| a + b);
            let Some(runs) = runs else { continue };
            if batch.title.is_empty() {
                batch.title.clone_from(&runs.title);
            }
            batch.tally.ok += runs.tally.ok;
            batch.tally.failed += runs.tally.failed;
            batch.tally.cancelled += runs.tally.cancelled;
            batch.ran_ms += runs.ran_ms;
            batch.worked += runs.worked;
            batch.computed += runs.computed;
            batch.started = batch.started.into_iter().chain(runs.started).min();
            batch.ended = batch.ended.max(runs.ended);
        }
        let (mut waiting, mut running) = (0, Vec::new());
        let mut stopping = true;
        // One that came back while it still stops is counted under its new id.
        let live = (self.live_jobs().filter(of)).filter(|j| !self.returned.contains(&j.id));
        for job in live {
            stopping &= job.stopping;
            match job.status {
                JobStatus::Running => running.push(job.elapsed_ms().unwrap_or(0)),
                _ => waiting += 1,
            }
        }
        stopping &= !running.is_empty() || waiting > 0;
        let timed = u64::from(batch.tally.ok + batch.tally.failed);
        let first = self.live_jobs().filter(of).filter_map(|j| j.started).min();
        let started = batch.started.into_iter().chain(first).min();
        let left = || match running.as_slice() {
            // Side by side (web requests) how long one takes says little: go by how many have ended in the time.
            [_, _, ..] => {
                let (from, last) = (started?, batch.ended?);
                let rest = (running.len() + waiting) as u64;
                let work = last.saturating_duration_since(from).as_millis() as u64 * rest / timed;
                Some(work.saturating_sub(last.elapsed().as_millis() as u64))
            }
            one => Some(time_left(
                batch.ran_ms / timed,
                one.first().copied(),
                waiting,
            )),
        };
        let left = (timed >= u64::from(TIMED_RUNS) && batch.total.is_some() && !stopping)
            .then(left)
            .flatten();
        // Of runs that are all over, the time they took.
        let until = (batch.ended.filter(|_| running.is_empty() && waiting == 0))
            .unwrap_or_else(Instant::now);
        Progress {
            title: batch.title,
            total: batch.total,
            tally: batch.tally,
            worked: batch.worked,
            computed: batch.computed,
            elapsed_ms: started.map(|s| until.saturating_duration_since(s).as_millis() as u64),
            left_ms: left,
            running: running.len(),
            waiting,
            stopping,
        }
    }

    /// What the queue came to, once: when nothing waits or runs any more. None for a queue that was only cancelled.
    pub fn take_drained(&mut self) -> Option<Drained> {
        if self.live() > 0 || self.drained.tally.done() == 0 {
            return None;
        }
        let drained = std::mem::take(&mut self.drained);
        (drained.tally.ok + drained.tally.failed > 0).then_some(drained)
    }

    /// The engine was told to stop these jobs.
    pub fn stopping(&mut self, ids: &[JobId]) {
        for id in ids {
            if let Some(job) = self.known(id)
                && job.live()
            {
                job.stopping = true;
            }
        }
    }

    /// Cancelled jobs were queued again (`LocalEngine::bring_back`): the batch does not count them as cancelled.
    pub fn came_back(&mut self, id: &JobId, batch: Option<BatchTag>) {
        if self.job(id).is_some_and(JobRun::live) {
            self.returned.insert(id.clone());
        } else {
            self.drained.tally.cancelled = self.drained.tally.cancelled.saturating_sub(1);
            if let Some(tag) = batch {
                let over = !self
                    .live_jobs()
                    .any(|j| j.batch.is_some_and(|b| b.id == tag.id));
                let batch = self.batch_mut(tag);
                batch.tally.cancelled = batch.tally.cancelled.saturating_sub(1);
                if over {
                    batch.go_on(Instant::now());
                }
            }
        }
    }

    /// These jobs, none of which started, are taken back: their end counts nowhere.
    pub fn taken_back(&mut self, ids: &[JobId]) {
        for id in ids {
            if self.job(id).is_some_and(JobRun::live) {
                self.returned.insert(id.clone());
            }
        }
    }

    /// A batch of an earlier session goes on: how its runs ended so far, and what those that ran took together.
    pub fn restore(&mut self, tag: BatchTag, title: &str, tally: Tally, ran_ms: u64) {
        let batch = self.batch_mut(tag);
        if batch.tally.done() == 0 {
            (batch.tally, batch.ran_ms) = (tally, ran_ms);
            batch.computed = tally.ok + tally.failed;
            batch.worked = batch.computed;
            // The time until they go on is not counted.
            let now = Instant::now();
            batch.started = now.checked_sub(std::time::Duration::from_millis(ran_ms));
            batch.ended = batch.started.map(|_| now);
            title.clone_into(&mut batch.title);
        }
    }

    /// The workflow, as the estimates know it, that these jobs run.
    pub fn set_work(&mut self, ids: &[JobId], work: u64) {
        for id in ids {
            if self.gone.contains(id) {
                continue;
            }
            match self.known(id) {
                Some(job) => job.work = Some(work),
                // The app's answer can be ahead of the engine's events.
                None => {
                    self.works.insert(id.clone(), work);
                }
            }
        }
    }

    /// Whether this job was queued again under another id.
    pub fn returned(&self, id: &JobId) -> bool {
        self.returned.contains(id)
    }

    fn known(&mut self, id: &JobId) -> Option<&mut JobRun> {
        self.jobs.get_mut(self.places.get(id)?)
    }

    fn title_batch(&mut self, tag: Option<BatchTag>, title: &str) {
        if let Some(tag) = tag
            && !title.is_empty()
        {
            title.clone_into(&mut self.batch_mut(tag).title);
        }
    }

    /// Name the jobs a Run started after the graph they run.
    pub fn set_title(&mut self, jobs: &[JobId], title: &str) {
        for id in jobs {
            if self.gone.contains(id) {
                continue;
            }
            match self.known(id) {
                Some(job) => {
                    job.title = title.to_owned();
                    let tag = job.batch;
                    self.title_batch(tag, title);
                }
                None => self.titles.push((id.clone(), title.to_owned())),
            }
        }
        // They ended before they had a name.
        if self.drained.titles == 0 && self.drained.tally.done() > 0 {
            self.drained.name(title);
        }
    }

    /// Tags the jobs of one batch, numbering them from `tag.index`.
    pub fn set_batch(&mut self, jobs: &[JobId], tag: BatchTag) {
        for (k, id) in jobs.iter().enumerate() {
            let tag = BatchTag {
                index: tag.index + k as u32,
                ..tag
            };
            if self.gone.contains(id) {
                continue;
            }
            let Some(job) = self.known(id) else {
                self.tags.push((id.clone(), tag));
                continue;
            };
            job.batch = Some(tag);
            let job = job.clone();
            self.title_batch(Some(tag), &job.title);
            // A quick run ended before its batch was known.
            if !job.live() {
                self.alone.remove(id);
                self.batch_mut(tag).count(&job);
            }
        }
    }

    /// Names a job after its graph unless a Run of this app named it already (jobs another client
    /// started, such as MCP, have no other name).
    pub fn name_untitled(&mut self, id: &JobId, title: &str) {
        if self.titles.iter().any(|(j, _)| j == id) {
            return;
        }
        if let Some(job) = self.known(id).filter(|j| j.title.is_empty()) {
            job.title = title.to_owned();
            let tag = job.batch;
            self.title_batch(tag, title);
        }
    }

    /// The node executing now (in the running job that came first: of a batch, its lowest run).
    pub fn running(&self) -> Option<Running> {
        let running = |j: &&JobRun| j.status == JobStatus::Running;
        self.jobs.values().find(running)?.running()
    }

    fn job_mut(&mut self, id: &JobId) -> &mut JobRun {
        let place = match self.places.get(id) {
            Some(&place) => place,
            None => {
                let mut job = JobRun::new(id.clone());
                job.work = self.works.remove(id);
                if let Some(at) = self.titles.iter().position(|(j, _)| j == id) {
                    job.title = self.titles.swap_remove(at).1;
                }
                if let Some(at) = self.tags.iter().position(|(j, _)| j == id) {
                    let tag = self.tags.swap_remove(at).1;
                    job.batch = Some(tag);
                    self.title_batch(Some(tag), &job.title);
                }
                let place = self.next;
                self.next += 1;
                self.places.insert(id.clone(), place);
                self.jobs.insert(place, job);
                // A live job that dropped off would come back on its next event without its start and
                // earlier nodes, so only finished ones go.
                while self.jobs.len() > KEEP_JOBS
                    && let Some(old) = self.ended.pop_front()
                {
                    if let Some(old) = self.jobs.remove(&old) {
                        self.places.remove(&old.id);
                        self.returned.remove(&old.id);
                        self.gone.insert(old.id);
                    }
                }
                place
            }
        };
        self.jobs.get_mut(&place).expect("it has a place")
    }

    pub fn apply(&mut self, event: &RunEvent) {
        match event {
            RunEvent::JobQueued { job, batch } => {
                let j = self.job_mut(job);
                if let (None, Some(b)) = (j.batch, batch) {
                    j.batch = Some(BatchTag::of(b));
                    let (tag, title) = (j.batch, j.title.clone());
                    if let Some(tag) = tag {
                        self.batch_mut(tag);
                    }
                    self.title_batch(tag, &title);
                }
            }
            RunEvent::JobStarted { job } => {
                let j = self.job_mut(job);
                j.status = JobStatus::Running;
                j.started = Some(Instant::now());
            }
            RunEvent::NodeState { job, node, state } => {
                let j = self.job_mut(job);
                let entry = j.entry(node);
                if matches!(state, NodeRunState::Running { .. }) && entry.started.is_none() {
                    entry.started = Some(Instant::now());
                }
                if let NodeRunState::Done { ms } = state {
                    entry.ms = Some(*ms);
                    entry.ended = Some(Instant::now());
                }
                entry.takes(state.clone());
            }
            RunEvent::NodeHeld { job, held } => {
                self.job_mut(job).entry(&held.node).held = Some(held.why.clone());
            }
            RunEvent::NodeProgress {
                job,
                node,
                step,
                total,
                activity,
                ..
            } => {
                let entry = self.job_mut(job).entry(node);
                entry.started.get_or_insert_with(Instant::now);
                entry.takes(NodeRunState::Running {
                    step: *step,
                    total: *total,
                    activity: activity.clone(),
                });
            }
            RunEvent::JobFinished {
                job,
                status,
                outputs,
                error,
            } => {
                let j = self.job_mut(job);
                let first = j.live();
                j.status = *status;
                j.finished = Some(Instant::now());
                j.outputs = outputs.len();
                j.saved = (outputs.iter())
                    .filter(|o| o.kind == OutputKind::Saved)
                    .count();
                let files = outputs.iter().filter(|o| o.kind == OutputKind::Saved);
                j.bytes = files.map(|o| o.bytes).sum();
                let shown = outputs.iter().filter(|o| o.kind == OutputKind::Preview);
                j.previews = shown.map(|o| o.node.clone()).collect();
                let text = outputs.iter().find_map(|o| o.text.as_deref());
                j.text = text.map(|t| t.chars().take(TEXT_SHOWN).collect());
                j.error = error.clone();
                // Nodes that never finished (cancel, failure) stop reading as running or queued.
                for n in &mut j.nodes {
                    if matches!(n.state, NodeRunState::Running { .. } | NodeRunState::Queued) {
                        n.state = NodeRunState::Skipped;
                    }
                }
                if first {
                    let j = j.clone();
                    self.ended.extend(self.places.get(job).copied());
                    if !self.returned.contains(job) {
                        let of = j.batch.and_then(|b| self.batch(b.id));
                        let known = of.map(|b| b.title.clone()).filter(|_| j.title.is_empty());
                        self.drained.name(known.as_deref().unwrap_or_default());
                        self.drained.add(&j);
                        match j.batch {
                            Some(tag) => self.batch_mut(tag).count(&j),
                            None => {
                                let mut one = BatchState::new(BatchTag {
                                    id: 0,
                                    index: 1,
                                    total: Some(1),
                                });
                                one.count(&j);
                                self.alone.insert(job.clone(), one);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    /// The worker reports the start and the load; neither is a step of the sampler, so neither counts for its pace.
    #[test]
    fn a_load_before_the_steps_is_not_in_the_time_left() {
        let mut board = RunBoard::default();
        let job = JobId("j".into());
        let say = |board: &mut RunBoard, step, total, activity: &str| {
            board.apply(&RunEvent::NodeProgress {
                job: job.clone(),
                node: "sampler".into(),
                step,
                total,
                activity: activity.into(),
                message: None,
            })
        };
        say(&mut board, 0, 0, "load");
        std::thread::sleep(std::time::Duration::from_millis(400));
        say(&mut board, 0, 0, "");
        std::thread::sleep(std::time::Duration::from_millis(20));
        say(&mut board, 1, 10, "sample");
        let eta = board.job(&job).unwrap().running().unwrap().eta_ms.unwrap();
        assert!(eta < 2000, "{eta} ms");
    }

    #[test]
    fn the_time_left_goes_down_between_two_steps() {
        let mut board = RunBoard::default();
        let job = JobId("j".into());
        let mut say = |step| {
            board.apply(&RunEvent::NodeProgress {
                job: job.clone(),
                node: "sampler".into(),
                step,
                total: 4,
                activity: "sample".into(),
                message: None,
            });
            board.job(&job).unwrap().running().unwrap()
        };
        say(0);
        std::thread::sleep(std::time::Duration::from_millis(200));
        let first = say(1).eta_ms.unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let eta = |board: &RunBoard| board.job(&job).unwrap().running().unwrap();
        let later = eta(&board).eta_ms.unwrap();
        assert!(later + 90 <= first, "{first} ms, then {later} ms");
        // A step that takes far longer than the others: no number that stands still.
        std::thread::sleep(std::time::Duration::from_millis(first));
        assert_eq!(time_left_words(true, None, Some(&eta(&board))), None);
    }

    #[test]
    fn a_long_session_keeps_the_last_jobs_only() {
        let mut board = RunBoard::default();
        for n in 0..300 {
            let job = JobId(format!("j{n}"));
            let batch = Some(graft_engine::JobBatch {
                first: JobId(format!("first{}", n / 2)),
                index: n % 2 + 1,
                total: 2,
            });
            board.apply(&RunEvent::JobQueued {
                job: job.clone(),
                batch,
            });
            board.apply(&RunEvent::JobFinished {
                job,
                status: JobStatus::Succeeded,
                outputs: Vec::new(),
                error: None,
            });
        }
        assert_eq!(board.jobs.len(), KEEP_JOBS);
        let last = engine_batch_id(&JobId("first149".into()));
        let kept = board
            .jobs()
            .filter(|j| j.batch.is_some_and(|b| b.id == last));
        assert_eq!(kept.count(), 2);
        assert!(board.titles.is_empty() && board.tags.is_empty());
    }

    #[test]
    fn a_batch_that_ended_before_the_answer_leaves_nothing_behind() {
        let mut board = RunBoard::default();
        let jobs = queue(&mut board, 3 * KEEP_JOBS as u32);
        for job in &jobs {
            end(&mut board, job, JobStatus::Succeeded);
        }
        // The next job takes their place.
        board.apply(&RunEvent::JobQueued {
            job: JobId("next".into()),
            batch: None,
        });
        end(&mut board, &JobId("next".into()), JobStatus::Cancelled);
        // The app hears only now which jobs its Run was, and most of them are not kept any more.
        assert!(board.job(&jobs[0]).is_none());
        assert!(jobs.iter().all(|j| board.has_ended(j)));
        assert!(!board.has_ended(&JobId("not reported yet".into())));
        board.set_title(&jobs, "portrait");
        assert!(board.titles.is_empty());
        assert_eq!(
            board.take_drained().unwrap().title.as_deref(),
            Some("portrait")
        );
    }

    /// The card of a run in the chat waits for the saved files only: a preview is never listed in Outputs.
    #[test]
    fn a_job_that_made_only_a_preview_has_its_text_and_no_saved_file() {
        let mut board = RunBoard::default();
        let job = queue(&mut board, 1).remove(0);
        let preview: graft_engine::OutputRecord = serde_json::from_value(serde_json::json!({
            "job": job.0, "node": "n", "port": "file", "index": 0, "path": "a.txt", "mime": "text/plain", "bytes": 4,
            "kind": "preview", "manifest": "", "text": "ok 3"}))
        .unwrap();
        board.apply(&RunEvent::JobFinished {
            job: job.clone(),
            status: JobStatus::Succeeded,
            outputs: vec![preview],
            error: None,
        });
        let run = board.job(&job).unwrap();
        assert_eq!(
            (run.outputs, run.saved, run.text.as_deref()),
            (1, 0, Some("ok 3"))
        );
    }

    fn queue(board: &mut RunBoard, count: u32) -> Vec<JobId> {
        let jobs: Vec<JobId> = (1..=count).map(|n| JobId(format!("b{n}"))).collect();
        for (job, index) in jobs.iter().zip(1..) {
            board.apply(&RunEvent::JobQueued {
                job: job.clone(),
                batch: Some(graft_engine::JobBatch {
                    first: jobs[0].clone(),
                    index,
                    total: count,
                }),
            });
        }
        board.set_title(&jobs, "portrait");
        jobs
    }

    fn end(board: &mut RunBoard, job: &JobId, status: JobStatus) {
        let error = (status == JobStatus::Failed).then(|| ErrorSummary {
            node: None,
            kind: "x".into(),
            message: format!("{} is wrong", job.0),
            detail: None,
            fix: None,
        });
        board.apply(&RunEvent::JobFinished {
            job: job.clone(),
            status,
            outputs: Vec::new(),
            error,
        });
    }

    #[test]
    fn a_batch_counts_its_runs_also_when_they_left_the_board() {
        let mut board = RunBoard::default();
        let jobs = queue(&mut board, 300);
        let id = board.job(&jobs[0]).and_then(|j| j.batch).unwrap().id;
        for (n, job) in jobs[..200].iter().enumerate() {
            board.apply(&RunEvent::JobStarted { job: job.clone() });
            let bad = n % 40 == 39;
            end(
                &mut board,
                job,
                if bad {
                    JobStatus::Failed
                } else {
                    JobStatus::Succeeded
                },
            );
        }
        let now = board.progress(id).expect("it goes on");
        assert_eq!((now.tally.ok, now.tally.failed, now.waiting), (195, 5, 100));
        assert_eq!((now.title.as_str(), now.total), ("portrait", Some(300)));
        assert!(now.elapsed_ms.is_some() && now.left_ms.is_some());
        assert!(board.take_drained().is_none(), "not done yet");
        for job in &jobs[200..] {
            end(&mut board, job, JobStatus::Cancelled);
        }
        assert!(board.progress(id).is_none());
        let all = board.batch(id).unwrap().tally;
        assert_eq!((all.ok, all.failed, all.cancelled), (195, 5, 100));
        let done = board.take_drained().expect("the queue is empty");
        assert_eq!(done.tally, all);
        assert_eq!(done.error.as_deref(), Some("b40 is wrong"));
        assert_eq!(done.show, Some(jobs[39].clone()));
        assert_eq!(done.title.as_deref(), Some("portrait"));
        assert!(board.take_drained().is_none(), "said once");
    }

    #[test]
    fn runs_that_come_back_are_not_cancelled_any_more() {
        let mut board = RunBoard::default();
        let jobs = queue(&mut board, 3);
        let tag = board.job(&jobs[0]).and_then(|j| j.batch).unwrap();
        board.apply(&RunEvent::JobStarted {
            job: jobs[0].clone(),
        });
        end(&mut board, &jobs[1], JobStatus::Cancelled);
        // The first has not stopped yet when all three come back.
        for job in &jobs {
            board.came_back(job, Some(tag));
        }
        end(&mut board, &jobs[0], JobStatus::Cancelled);
        assert_eq!(board.batch(tag.id).unwrap().tally, Tally::default());
    }

    #[test]
    fn the_answer_can_come_before_the_job_is_heard_of() {
        let mut board = RunBoard::default();
        let job = JobId("j".into());
        board.set_work(std::slice::from_ref(&job), 5);
        board.apply(&RunEvent::JobQueued {
            job: job.clone(),
            batch: None,
        });
        assert_eq!(board.job(&job).unwrap().work, Some(5));
    }

    #[test]
    fn a_batch_of_an_earlier_session_keeps_the_time_it_took() {
        let mut board = RunBoard::default();
        let tag = BatchTag {
            id: 7,
            index: 3,
            total: Some(5),
        };
        let tally = Tally {
            ok: 2,
            cancelled: 3,
            ..Tally::default()
        };
        board.restore(tag, "portrait", tally, 4000);
        let batch = board.batch(7).unwrap();
        let took = batch.ended.unwrap() - batch.started.unwrap();
        assert_eq!((batch.ran_ms, took.as_millis()), (4000, 4000));
    }

    #[test]
    fn the_time_between_a_stop_and_bring_back_is_not_counted() {
        let tag = BatchTag {
            id: 1,
            index: 1,
            total: Some(3),
        };
        let mut batch = BatchState::new(tag);
        let began = Instant::now();
        let second = std::time::Duration::from_secs(1);
        (batch.started, batch.ended) = (Some(began), Some(began + second * 22));
        batch.go_on(began + second * 3600);
        // All of its runs come back in one press.
        batch.go_on(began + second * 3600);
        let took = batch.ended.unwrap() - batch.started.unwrap();
        assert_eq!(took, second * 22);
    }

    #[test]
    fn the_time_left_follows_the_runs_that_ended() {
        // One behind the other: three more of 10 s, the running one 4 s in.
        assert_eq!(time_left(10_000, Some(4_000), 2), 26_000);
        // A run that takes longer takes nothing off the others.
        assert_eq!(time_left(10_000, Some(15_000), 2), 20_000);
        assert_eq!(time_left(10_000, None, 3), 30_000);

        // Side by side, two of ten have ended: their own times say nothing about the other eight.
        let mut board = RunBoard::default();
        let jobs = queue(&mut board, 10);
        for job in &jobs {
            board.apply(&RunEvent::JobStarted { job: job.clone() });
        }
        std::thread::sleep(std::time::Duration::from_millis(40));
        end(&mut board, &jobs[0], JobStatus::Succeeded);
        end(&mut board, &jobs[1], JobStatus::Succeeded);
        let id = board.job(&jobs[2]).unwrap().batch.unwrap().id;
        let left = board.progress(id).unwrap().left_ms.unwrap();
        assert!(left > 80, "{left}");
    }

    #[test]
    fn the_lowest_run_of_a_batch_is_the_running_one() {
        let mut board = RunBoard::default();
        let jobs = queue(&mut board, 2);
        for job in &jobs {
            board.apply(&RunEvent::JobStarted { job: job.clone() });
            board.apply(&RunEvent::NodeState {
                job: job.clone(),
                node: "n".into(),
                state: NodeRunState::Running {
                    step: 0,
                    total: 0,
                    activity: String::new(),
                },
            });
        }
        assert_eq!(board.running().unwrap().job, jobs[0]);
    }
}
