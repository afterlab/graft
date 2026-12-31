//! The person's runs that have not ended, on disk (`<data>/ui/open-runs`): `runs.jsonl` has a line for every step of
//! them, and each request they were queued with is a file of its own. When Graft was closed or crashed, the next start
//! finds here what had not ended. Those runs are held: none of them starts before the person resumes it.
//!
//! The order of the lines makes a crash at any moment safe. A run is written down before it is queued, and the id it gets
//! when it is resumed before that job is queued, so none is lost and none is there twice. Its end is written as soon as
//! the engine reports it.

use crate::util::{io_err, lock, write_atomic};
use graft_engine::{JobBatch, JobId};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::Mutex,
    time::Duration,
};

/// The seeds of a run, by node path.
pub(super) type Seeds = BTreeMap<String, u64>;

/// Which workflow a run is of, to find it again in another session.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunPlace {
    pub title: String,
    /// Its file, when it had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// The id in its document.
    #[serde(default)]
    pub graph: String,
}

impl RunPlace {
    /// Whether both are the same workflow: the same file, or one that had none yet.
    pub fn same(&self, other: &Self) -> bool {
        match (&self.path, &other.path) {
            (Some(a), Some(b)) => a == b,
            _ => !self.graph.is_empty() && self.graph == other.graph,
        }
    }
}

/// A run that waits for Resume.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldRun {
    pub job: JobId,
    pub batch: Option<JobBatch>,
    pub place: RunPlace,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Line {
    Queue {
        request: String,
        place: RunPlace,
        /// The first job and the size of their batch.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        batch: Option<(JobId, u32)>,
        /// Each job, its number in the batch and the seeds it has already.
        runs: Vec<(JobId, u32, Seeds)>,
    },
    Seeds {
        job: JobId,
        seeds: Seeds,
    },
    Hold {
        jobs: Vec<JobId>,
    },
    /// Resumed: each run goes on under a new id.
    Back {
        runs: Vec<(JobId, JobId)>,
    },
    End {
        jobs: Vec<JobId>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct Open {
    pub request: String,
    pub place: RunPlace,
    pub batch: Option<JobBatch>,
    pub seeds: Seeds,
    held: bool,
}

/// A run as it is queued.
pub(super) struct NewRun {
    pub job: JobId,
    pub request: String,
    pub place: RunPlace,
    pub batch: Option<JobBatch>,
    pub seeds: Seeds,
}

#[derive(Default)]
struct State {
    file: Option<File>,
    /// A line could not be written: the next one writes everything anew.
    behind: bool,
    runs: HashMap<JobId, (u64, Open)>,
    next: u64,
    /// How many open runs each request has.
    requests: HashMap<String, usize>,
    /// Graft closes: a job that is stopped by that has not ended.
    closing: bool,
    released: bool,
}

pub(super) struct Journal {
    /// None: this engine keeps no runs (a command, or a second Graft on the same folder).
    dir: Option<PathBuf>,
    state: Mutex<State>,
    lock: Mutex<Option<File>>,
}

fn queue_lines(runs: &[NewRun]) -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    for run in runs {
        let of = run.batch.as_ref().map(|b| (b.first.clone(), b.total));
        let entry = (
            run.job.clone(),
            run.batch.as_ref().map_or(1, |b| b.index),
            run.seeds.clone(),
        );
        match lines.last_mut() {
            Some(Line::Queue {
                request,
                place,
                batch,
                runs,
            }) if *request == run.request && *place == run.place && *batch == of => {
                runs.push(entry)
            }
            _ => lines.push(Line::Queue {
                request: run.request.clone(),
                place: run.place.clone(),
                batch: of,
                runs: vec![entry],
            }),
        }
    }
    lines
}

impl State {
    fn apply(&mut self, line: Line) {
        match line {
            Line::Queue {
                request,
                place,
                batch,
                runs,
            } => {
                for (job, index, seeds) in runs {
                    let batch = batch.clone().map(|(first, total)| JobBatch {
                        first,
                        index,
                        total,
                    });
                    let open = Open {
                        request: request.clone(),
                        place: place.clone(),
                        batch,
                        seeds,
                        held: false,
                    };
                    self.next += 1;
                    let old = self.runs.insert(job, (self.next, open));
                    debug_assert!(old.is_none(), "a job is queued once");
                    *self.requests.entry(request.clone()).or_default() += 1;
                }
            }
            Line::Seeds { job, seeds } => {
                if let Some((_, open)) = self.runs.get_mut(&job) {
                    open.seeds = seeds;
                }
            }
            Line::Hold { jobs } => {
                for job in jobs {
                    if let Some((_, open)) = self.runs.get_mut(&job) {
                        open.held = true;
                    }
                }
            }
            Line::Back { runs } => {
                for (old, new) in runs {
                    if let Some((_, mut open)) = self.runs.remove(&old) {
                        open.held = false;
                        self.next += 1;
                        self.runs.insert(new, (self.next, open));
                    }
                }
            }
            Line::End { jobs } => {
                for job in jobs {
                    if let Some((_, open)) = self.runs.remove(&job)
                        && let Some(n) = self.requests.get_mut(&open.request)
                    {
                        *n -= 1;
                    }
                }
            }
        }
    }

    fn ordered(&self) -> Vec<(&JobId, &Open)> {
        let mut all: Vec<_> = self.runs.iter().collect();
        all.sort_by_key(|(_, (at, _))| *at);
        all.into_iter().map(|(job, (_, o))| (job, o)).collect()
    }

    /// The lines that say what is open now.
    fn whole(&self) -> Vec<Line> {
        let mut held = Vec::new();
        let mut runs = Vec::new();
        for (job, open) in self.ordered() {
            if open.held {
                held.push(job.clone());
            }
            runs.push(NewRun {
                job: job.clone(),
                request: open.request.clone(),
                place: open.place.clone(),
                batch: open.batch.clone(),
                seeds: open.seeds.clone(),
            });
        }
        let mut lines = queue_lines(&runs);
        if !held.is_empty() {
            lines.push(Line::Hold { jobs: held });
        }
        lines
    }
}

fn text(lines: &[Line]) -> Vec<u8> {
    let mut text = Vec::new();
    for line in lines {
        // Strings, numbers and lists: they have a JSON form.
        text.extend(serde_json::to_vec(line).unwrap_or_default());
        text.push(b'\n');
    }
    text
}

impl Journal {
    /// One that keeps nothing.
    pub fn none() -> Self {
        Self {
            dir: None,
            state: Mutex::default(),
            lock: Mutex::default(),
        }
    }

    /// Reads what the last session left: all of it is held now.
    pub fn open(dir: PathBuf) -> Self {
        let claim = || -> std::io::Result<Option<File>> {
            std::fs::create_dir_all(&dir)?;
            let file = File::create(dir.join(".lock"))?;
            // One that just ended may hold it a moment longer.
            for _ in 0..20 {
                if file.try_lock().is_ok() {
                    return Ok(Some(file));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Ok(None)
        };
        let held = match claim() {
            Ok(Some(file)) => file,
            Ok(None) => return Self::none(),
            Err(e) => {
                tracing::warn!(
                    "runs are not kept for the next start: {}: {e}",
                    dir.display()
                );
                return Self::none();
            }
        };
        let mut state = State::default();
        let path = dir.join("runs.jsonl");
        let saved = match std::fs::read(&path) {
            Ok(saved) => saved,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            // It stays as it is, for a start that can read it.
            Err(e) => {
                tracing::warn!("the open runs cannot be read: {}: {e}", path.display());
                return Self::none();
            }
        };
        let mut lines = saved
            .split(|b| *b == b'\n')
            .filter(|l| !l.is_empty())
            .peekable();
        let mut unread = false;
        while let Some(line) = lines.next() {
            match serde_json::from_slice(line) {
                Ok(line) => state.apply(line),
                // The last line of a crash can be half a line: what it was to say had not happened yet.
                Err(_) if lines.peek().is_none() => {}
                Err(e) => {
                    tracing::warn!("a line of the open runs cannot be read: {e}");
                    unread = true;
                }
            }
        }
        if unread {
            let _ = std::fs::copy(&path, dir.join("runs-unread.jsonl"));
        }
        state.runs.values_mut().for_each(|(_, o)| o.held = true);
        state.requests.retain(|_, n| *n > 0);
        let journal = Self {
            dir: Some(dir),
            state: Mutex::new(state),
            lock: Mutex::new(Some(held)),
        };
        journal.write_whole(&mut lock(&journal.state));
        journal.sweep();
        journal
    }

    /// Request files no run needs, left by a crash.
    fn sweep(&self) {
        let Some(dir) = &self.dir else { return };
        let state = lock(&self.state);
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let name = path.file_stem().unwrap_or_default().to_string_lossy();
            if path.extension().is_some_and(|e| e == "json")
                && !state.requests.contains_key(name.as_ref())
            {
                let _ = std::fs::remove_file(&path);
            }
        }
    }

    /// Where the request files are; none when this engine keeps no runs.
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// Writes the file anew: what is open now, and nothing of how it came to that.
    fn write_whole(&self, state: &mut State) {
        let Some(dir) = &self.dir else { return };
        let path = dir.join("runs.jsonl");
        state.file = None;
        let done = write_atomic(&path, &text(&state.whole())).and_then(|()| {
            state.file = Some(File::options().append(true).open(&path)?);
            Ok(())
        });
        self.written(state, done);
    }

    fn write_lines(&self, state: &mut State, lines: &[Line]) {
        if let Some(file) = &mut state.file {
            let done = file.write_all(&text(lines));
            self.written(state, done);
        }
    }

    fn written(&self, state: &mut State, done: std::io::Result<()>) {
        state.behind = done.is_err();
        if let Err(e) = done {
            tracing::warn!("the open runs were not written: {e}");
        }
    }

    fn tell(&self, lines: Vec<Line>) {
        let mut state = lock(&self.state);
        if self.dir.is_some() && !lines.is_empty() && !state.released {
            self.tell_in(&mut state, lines);
        }
    }

    fn tell_in(&self, state: &mut State, lines: Vec<Line>) {
        let whole = state.behind || state.file.is_none();
        if !whole {
            self.write_lines(state, &lines);
        }
        for line in lines {
            state.apply(line);
        }
        if whole || state.runs.is_empty() {
            self.write_whole(state);
        }
        let gone = |_: &String, n: &mut usize| *n == 0;
        for (name, _) in state.requests.extract_if(gone) {
            if let Some(dir) = &self.dir {
                let _ = std::fs::remove_file(dir.join(format!("{name}.json")));
            }
        }
    }

    /// A handle to make what was written last through a power cut.
    pub fn file(&self) -> Option<File> {
        lock(&self.state).file.as_ref()?.try_clone().ok()
    }

    /// These runs are about to be queued; `requests` are the files of theirs.
    pub fn queued(&self, runs: &[NewRun], requests: &[(String, Vec<u8>)]) -> crate::Result<()> {
        let Some(dir) = &self.dir else { return Ok(()) };
        // Held for both, so that the end of the last run of the same request does not take its file away in between.
        let mut state = lock(&self.state);
        for (name, text) in requests {
            let path = dir.join(format!("{name}.json"));
            if !path.exists() {
                write_atomic(&path, text).map_err(|e| io_err(path.display(), e))?;
            }
        }
        self.tell_in(&mut state, queue_lines(runs));
        Ok(())
    }

    pub fn seeds(&self, job: &JobId, seeds: Seeds) {
        if self.is_open(job) {
            let job = job.clone();
            self.tell(vec![Line::Seeds { job, seeds }]);
        }
    }

    /// The workflow of an open run.
    pub fn place(&self, job: &JobId) -> Option<RunPlace> {
        let state = lock(&self.state);
        Some(state.runs.get(job)?.1.place.clone())
    }

    pub fn is_open(&self, job: &JobId) -> bool {
        lock(&self.state).runs.contains_key(job)
    }

    /// The open run of a job that was held.
    pub fn held(&self, job: &JobId) -> Option<Open> {
        let state = lock(&self.state);
        let (_, open) = state.runs.get(job)?;
        open.held.then(|| open.clone())
    }

    pub fn open_jobs(&self) -> Vec<JobId> {
        lock(&self.state).runs.keys().cloned().collect()
    }

    /// Every held run, in the order they were queued.
    pub fn all_held(&self) -> Vec<HeldRun> {
        let state = lock(&self.state);
        let held = state.ordered().into_iter().filter(|(_, o)| o.held);
        held.map(|(job, open)| HeldRun {
            job: job.clone(),
            batch: open.batch.clone(),
            place: open.place.clone(),
        })
        .collect()
    }

    /// The runs of these jobs wait for Resume. Before the jobs are cancelled.
    pub fn hold(&self, jobs: &[JobId]) {
        let jobs: Vec<JobId> = jobs.iter().filter(|j| self.is_open(j)).cloned().collect();
        if !jobs.is_empty() {
            self.tell(vec![Line::Hold { jobs }]);
        }
    }

    /// Runs go on under new ids. Before those are queued.
    pub fn back(&self, runs: &[(JobId, JobId)]) {
        let runs: Vec<_> = (runs.iter())
            .filter(|(old, _)| self.is_open(old))
            .cloned()
            .collect();
        if !runs.is_empty() {
            self.tell(vec![Line::Back { runs }]);
        }
    }

    /// A job ended: `done` when it did what it was to do or failed at it, else it was stopped.
    pub fn ended(&self, job: &JobId, done: bool, well: bool) {
        let ends = {
            let state = lock(&self.state);
            match state.runs.get(job) {
                // Stopped to go on later, or by Graft itself, which closes.
                Some((_, open)) => well || (!state.closing && (done || !open.held)),
                None => false,
            }
        };
        if ends {
            let jobs = vec![job.clone()];
            self.tell(vec![Line::End { jobs }]);
        }
    }

    /// The person gave these runs up.
    pub fn let_go(&self, jobs: &[JobId]) {
        let jobs: Vec<JobId> = jobs.iter().filter(|j| self.is_open(j)).cloned().collect();
        if !jobs.is_empty() {
            self.tell(vec![Line::End { jobs }]);
        }
    }

    /// Graft has closed: the next one may have the folder, and nothing is written here any more.
    pub fn release(&self) {
        lock(&self.state).released = true;
        lock(&self.lock).take();
    }

    /// Graft closes: what has not ended is there at the next start.
    pub fn close(&self) {
        lock(&self.state).closing = true;
    }
}

#[cfg(test)]
#[path = "journal_tests.rs"]
mod tests;
