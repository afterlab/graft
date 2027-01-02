//! Runs made again: what the person stopped comes back into its batch, also in a later session (`journal`), and failed
//! runs run once more with their seeds and inputs. A failed run is kept as its request (one small file per request in
//! `<data>/ui/runs-again`, shared by all runs of a batch) and its own seeds.

use super::{
    LocalEngine,
    journal::{HeldRun, NewRun, RunPlace, Seeds},
    previews::Preview,
    run::CompileInput,
    sets::Draw,
};
use crate::{
    CoreError, Result, RunConsent, RunTargets, ValueSet,
    util::{io_err, lock, other},
};
use graft_compile::{JsonSeedState, NodePath, Targets};
use graft_engine::{CacheMode, Holding, JobBatch, JobId, RunOutline};
use graft_graph::{GraphDoc, Hold, Origin};
use graft_types::PortName;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

pub(super) type Runs = Arc<Mutex<HashMap<JobId, Queued>>>;

/// A run request, ready to queue runs of; the runs of a batch share it.
pub(super) struct Request {
    pub input: Arc<CompileInput>,
    pub consent: RunConsent,
    pub title: String,
    pub priority: i32,
    pub cache: CacheMode,
    /// What its runs must not do.
    pub holding: Holding,
    /// The open document it runs, and the temporary files it reads (`StorageLimits`).
    pub doc: Option<String>,
    pub files: Vec<PathBuf>,
    /// Which workflow it is of, for another session.
    pub place: RunPlace,
    /// The values it was given in place of those of the workflow: `input` has them in it.
    pub values: ValueSet,
    /// What was added to `input` to show ports that are targets.
    pub previews: Vec<Preview>,
    /// What the check before it was queued showed of its runs.
    pub outline: Option<Arc<RunOutline>>,
    /// The name of its file, once a run of it was kept.
    kept: OnceLock<String>,
}

impl Request {
    pub fn new(
        input: Arc<CompileInput>,
        consent: RunConsent,
        title: String,
        priority: i32,
        cache: CacheMode,
    ) -> Self {
        Self {
            input,
            consent,
            title,
            priority,
            cache,
            holding: Holding::default(),
            doc: None,
            files: Vec::new(),
            place: RunPlace::default(),
            values: ValueSet::new(),
            previews: Vec::new(),
            outline: None,
            kept: OnceLock::new(),
        }
    }

    /// The same request, asked for by somebody else.
    pub fn asked_by(&self, consent: RunConsent) -> Self {
        let (input, title) = (self.input.clone(), self.title.clone());
        Self {
            holding: self.holding.clone(),
            doc: self.doc.clone(),
            files: self.files.clone(),
            place: self.place.clone(),
            values: self.values.clone(),
            previews: self.previews.clone(),
            outline: self.outline.clone(),
            ..Self::new(input, consent, title, 0, self.cache)
        }
    }

    /// Its file: the name, from the content, and the text.
    fn file(&self) -> Result<(String, Vec<u8>)> {
        let text = serde_json::to_vec(&KeptRequest::of(self))
            .map_err(|e| other(format!("the workflow of the run: {e}")))?;
        Ok((blake3::hash(&text).to_hex()[..32].to_owned(), text))
    }
}

/// One queued run: its request, its place in the batch, and its seeds once it was compiled (from the start when
/// it is made again).
#[derive(Clone)]
pub(super) struct Queued {
    pub request: Arc<Request>,
    pub batch: Option<JobBatch>,
    pub seeds: Option<Arc<JsonSeedState>>,
    /// How it gets its seeds when it has values of its own.
    pub draw: Option<Draw>,
    /// The run it was made again as, by an agent.
    pub again: Option<JobId>,
}

impl Queued {
    pub fn new(request: Arc<Request>) -> Self {
        Self {
            request,
            batch: None,
            seeds: None,
            draw: None,
            again: None,
        }
    }
}

/// A failed run that can be made again (`LocalEngine::run_again`), as the app's history keeps it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KeptRun {
    /// The name of the request's file.
    pub request: String,
    /// The seeds it ran with, by node path (none when it failed before it had any).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub seeds: BTreeMap<String, u64>,
}

/// The file of a request.
#[derive(Serialize, Deserialize)]
struct KeptRequest {
    title: String,
    graph: GraphDoc,
    #[serde(default)]
    inputs: BTreeMap<PortName, serde_json::Value>,
    #[serde(default)]
    set: Vec<(String, serde_json::Value)>,
    #[serde(default)]
    targets: RunTargets,
    input_dir: PathBuf,
    #[serde(default)]
    cache: CacheMode,
    #[serde(default, skip_serializing_if = "Hold::is_none")]
    hold: Hold,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    values: ValueSet,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    previews: Vec<Preview>,
}

impl KeptRequest {
    fn of(request: &Request) -> Self {
        let input = &request.input;
        Self {
            title: request.title.clone(),
            graph: input.graph.clone(),
            inputs: input.inputs.clone(),
            set: (input.set.iter())
                .map(|(port, value)| (port.to_string(), value.clone()))
                .collect(),
            targets: match &input.targets {
                Targets::AllOutputs => RunTargets::AllOutputs,
                Targets::Nodes(paths) => {
                    RunTargets::Nodes(paths.iter().map(|p| p.0.clone()).collect())
                }
                Targets::Interface => RunTargets::Interface,
            },
            input_dir: input.input_dir.clone(),
            cache: request.cache,
            hold: request.holding.hold,
            values: request.values.clone(),
            previews: request.previews.clone(),
        }
    }
}

/// The seeds a run was given, by node path.
pub(super) fn plain_seeds(seeds: &JsonSeedState) -> Seeds {
    let given = seeds.given().iter();
    given.map(|(path, seed)| (path.0.clone(), *seed)).collect()
}

fn seed_state(seeds: &BTreeMap<String, u64>) -> Option<Arc<JsonSeedState>> {
    let seeds: BTreeMap<_, _> = (seeds.iter())
        .map(|(path, seed)| (NodePath(path.clone()), *seed))
        .collect();
    (!seeds.is_empty()).then(|| Arc::new(JsonSeedState::of_run(seeds)))
}

/// Failed and cancelled runs that are still kept for Run Again and Bring Back.
#[derive(Default)]
pub(crate) struct Ended {
    jobs: Vec<JobId>,
    /// How many ended since the list was looked through.
    since: usize,
    /// Those the window can bring back, whatever the session has forgotten.
    may_return: HashSet<JobId>,
}

/// The list is looked through once for this many runs that end without success.
const LOOK_EVERY: usize = 64;

impl Ended {
    /// A run failed or was cancelled. Now and then, those that nothing can name any more leave `runs`: the session has
    /// forgotten them, no next start has them and the window cannot bring them back.
    pub(super) fn add(
        &mut self,
        job: JobId,
        runtime: &graft_engine::Runtime,
        journal: &super::journal::Journal,
        runs: &Runs,
    ) {
        self.jobs.push(job);
        self.since += 1;
        if self.since < LOOK_EVERY {
            return;
        }
        self.since = 0;
        let mut runs = lock(runs);
        self.jobs.retain(|job| {
            let named = runtime.knows(job) || journal.is_open(job) || self.may_return.contains(job);
            if !named {
                runs.remove(job);
            }
            named
        });
    }
}

impl LocalEngine {
    fn kept_dir(&self) -> PathBuf {
        self.config.ui_folder().join("runs-again")
    }

    /// A run failed or was cancelled.
    pub(super) fn ended_badly(&self, job: JobId) {
        lock(&self.ended).add(job, &self.runtime, &self.journal, &self.runs);
    }

    /// Cancels these jobs together: no job of the list starts because the one before it was cancelled first. For the
    /// window, which can bring them back.
    pub fn cancel_runs(&self, jobs: &[JobId]) {
        lock(&self.ended).may_return.extend(jobs.iter().cloned());
        self.cancel_for_good(jobs);
    }

    /// The same for who cannot ask for them again: an agent, the command line.
    pub(super) fn cancel_for_good(&self, jobs: &[JobId]) {
        // At once, so that Graft closing the next moment does not bring them back.
        self.journal.let_go(jobs);
        self.runtime.cancel_all(jobs);
    }

    /// Writes down that these runs are about to be queued, those of the person (`journal`). A run that cannot be written
    /// down runs all the same.
    pub(super) fn keep_open(&self, runs: &[(JobId, Queued)]) {
        if self.journal.dir().is_none() {
            return;
        }
        let mut names: HashMap<*const Request, String> = HashMap::new();
        let (mut files, mut open) = (Vec::new(), Vec::new());
        for (job, run) in runs
            .iter()
            .filter(|(_, r)| r.request.consent.origin == Origin::Ui)
        {
            let of = Arc::as_ptr(&run.request);
            if !names.contains_key(&of) {
                match run.request.file() {
                    Ok((name, text)) => {
                        names.insert(of, name.clone());
                        files.push((name, text));
                    }
                    Err(e) => {
                        tracing::warn!("a run is not kept for the next start: {e}");
                        continue;
                    }
                }
            }
            open.push(NewRun {
                job: job.clone(),
                request: names[&of].clone(),
                place: run.request.place.clone(),
                batch: run.batch.clone(),
                seeds: run.seeds.as_deref().map(plain_seeds).unwrap_or_default(),
            });
        }
        if let Err(e) = self.journal.queued(&open, &files) {
            tracing::warn!("runs are not kept for the next start: {e}");
        }
        self.sync_open();
    }

    /// What was written last about the open runs outlives a power cut, a moment from now.
    fn sync_open(&self) {
        if let Some(file) = self.journal.file() {
            self.handle.spawn_blocking(move || file.sync_data());
        }
    }

    /// Stops these jobs and holds their runs until they are resumed (`bring_back`) or given up, also when Graft is closed
    /// or crashes meanwhile.
    pub fn hold_runs(&self, jobs: &[JobId]) {
        lock(&self.ended).may_return.extend(jobs.iter().cloned());
        self.journal.hold(jobs);
        self.runtime.stop_all(jobs);
        self.sync_open();
    }

    /// The runs that wait for Resume, in their order. After a start: all that had not ended when Graft did.
    pub fn held_runs(&self) -> Vec<HeldRun> {
        self.journal.all_held()
    }

    /// The workflow of a run that has not ended and that the next start has; none for every other job.
    pub fn kept_open(&self, job: &JobId) -> Option<RunPlace> {
        self.journal.place(job)
    }

    /// Whether `bring_back` needs `prepare_back` first for some of these.
    pub fn must_prepare(&self, jobs: &[JobId]) -> bool {
        let runs = lock(&self.runs);
        jobs.iter().any(|j| !runs.contains_key(j))
    }

    /// Gives held runs up.
    pub fn let_go(&self, jobs: &[JobId]) {
        self.journal.let_go(jobs);
        self.runtime.give_up_seeds(jobs);
        {
            let mut runs = lock(&self.runs);
            jobs.iter().for_each(|j| drop(runs.remove(j)));
        }
        let mut ended = lock(&self.ended);
        jobs.iter().for_each(|j| {
            ended.may_return.remove(j);
        });
    }

    /// Makes held runs of an earlier session ready for `bring_back`: reads their workflow, checks that it can run now and
    /// asks what a run asks. Queues nothing, and leaves them held when it fails. `doc`: the open document they are of.
    pub async fn prepare_back(&self, jobs: &[JobId], doc: Option<&crate::DocId>) -> Result<()> {
        let consent = RunConsent {
            origin: Origin::Ui,
            grants: Vec::new(),
        };
        let mut requests: HashMap<String, Arc<Request>> = HashMap::new();
        for job in jobs {
            if lock(&self.runs).contains_key(job) {
                continue;
            }
            let (Some(open), Some(dir)) = (self.journal.held(job), self.journal.dir()) else {
                continue;
            };
            let seeds = seed_state(&open.seeds);
            let request = match requests.get(&open.request) {
                Some(request) => request.clone(),
                None => {
                    let mut request = self
                        .kept_request(dir, &open.request, consent.clone())
                        .await?;
                    request.doc = doc.map(|d| d.0.clone());
                    request.place = open.place.clone();
                    let plan = self
                        .compile_blocking(request.input.clone(), seeds.clone())
                        .await?;
                    self.approve_plan(&plan, &request.input.input_dir, &consent, &request.holding)
                        .await?;
                    request.outline = Some(Arc::new(RunOutline::of(&plan)));
                    let request = Arc::new(request);
                    requests.insert(open.request.clone(), request.clone());
                    request
                }
            };
            let run = Queued {
                batch: open.batch,
                seeds,
                ..Queued::new(request)
            };
            lock(&self.runs).entry(job.clone()).or_insert(run);
        }
        Ok(())
    }

    /// Queues stopped jobs once more, in the order given: each has its place in its batch, and one that had
    /// its seeds already gets the same. Gives the old and the new id of every job that came back; each comes back once.
    pub fn bring_back(&self, jobs: &[JobId]) -> Vec<(JobId, JobId)> {
        let taken: Vec<(JobId, JobId, Queued)> = {
            let mut runs = lock(&self.runs);
            let take = |old: &JobId| Some((old.clone(), JobId::fresh(), runs.remove(old)?));
            jobs.iter().filter_map(take).collect()
        };
        {
            let mut ended = lock(&self.ended);
            for (old, _, _) in &taken {
                ended.may_return.remove(old);
            }
        }
        let back: Vec<(JobId, JobId)> = (taken.iter())
            .map(|(old, new, _)| (old.clone(), new.clone()))
            .collect();
        // One that was cancelled for good comes back as a new run.
        let new: Vec<(JobId, Queued)> = (taken.iter())
            .filter(|(old, _, _)| !self.journal.is_open(old))
            .map(|(_, new, run)| (new.clone(), run.clone()))
            .collect();
        self.journal.back(&back);
        self.keep_open(&new);
        for (old, new, run) in taken {
            self.enqueue_run(new.clone(), run);
            self.runtime.take_over_seeds(&old, &new);
        }
        back
    }

    /// Keeps what a failed job needs to run again in a later session. None for a job this engine did not queue.
    pub fn keep_run(&self, job: &JobId) -> Result<Option<KeptRun>> {
        let Some(run) = lock(&self.runs).get(job).cloned() else {
            return Ok(None);
        };
        let request = match run.request.kept.get() {
            Some(name) => name.clone(),
            None => {
                let (name, text) = run.request.file()?;
                let (dir, file) = (self.kept_dir(), format!("{name}.json"));
                std::fs::create_dir_all(&dir).map_err(|e| io_err(dir.display(), e))?;
                graft_types::fs_util::write_atomic(&dir.join(&file), &text)
                    .map_err(|e| io_err(&file, e))?;
                run.request.kept.get_or_init(|| name).clone()
            }
        };
        Ok(Some(KeptRun {
            request,
            seeds: run.seeds.as_deref().map(plain_seeds).unwrap_or_default(),
        }))
    }

    /// Queues kept runs once more with their seeds and inputs, as the user's own; several are one new batch. Nothing
    /// is queued when a workflow is not kept any more or cannot run now.
    pub async fn run_again(&self, runs: Vec<KeptRun>) -> Result<Vec<JobId>> {
        let consent = RunConsent {
            origin: Origin::Ui,
            grants: Vec::new(),
        };
        let mut requests: HashMap<String, Arc<Request>> = HashMap::new();
        let mut queue = Vec::new();
        for run in runs {
            let seeds = seed_state(&run.seeds);
            let request = match requests.get(&run.request) {
                Some(request) => request.clone(),
                None => {
                    let dir = self.kept_dir();
                    let kept = self.kept_request(&dir, &run.request, consent.clone());
                    let mut request = kept.await?;
                    let plan = self
                        .compile_blocking(request.input.clone(), seeds.clone())
                        .await?;
                    self.approve_plan(&plan, &request.input.input_dir, &consent, &request.holding)
                        .await?;
                    request.outline = Some(Arc::new(RunOutline::of(&plan)));
                    let request = Arc::new(request);
                    requests.insert(run.request.clone(), request.clone());
                    request
                }
            };
            queue.push(Queued {
                seeds,
                ..Queued::new(request)
            });
        }
        Ok(self.enqueue_batch(queue))
    }

    async fn kept_request(&self, dir: &Path, name: &str, consent: RunConsent) -> Result<Request> {
        // The name comes from a file: only one this module gave out names a file here.
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(other("the history names no kept workflow"));
        }
        let path = dir.join(format!("{name}.json"));
        let text = std::fs::read(&path).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => CoreError::Other {
                message: "the workflow of this run is not kept any more".into(),
            },
            _ => io_err(path.display(), e),
        })?;
        let kept: KeptRequest = serde_json::from_slice(&text)
            .map_err(|e| other(format!("the kept workflow cannot be read: {e}")))?;
        let input = self.kept_input(
            kept.graph,
            kept.inputs,
            kept.set,
            &kept.targets,
            kept.input_dir,
        )?;
        let files = self.files_of(&input);
        // A run that held something holds it again.
        let holding = self.holding(&input, kept.hold).await?;
        let mut request = Request::new(Arc::new(input), consent, kept.title, 0, kept.cache);
        (request.files, request.holding) = (files, holding);
        (request.values, request.previews) = (kept.values, kept.previews);
        request.place.graph.clone_from(&request.input.graph.id);
        request.place.title.clone_from(&request.title);
        Ok(request)
    }

    /// Removes the kept requests no entry of the history names. New files stay: the history may not be written yet.
    pub fn forget_kept_runs(&self, in_use: &BTreeSet<String>) {
        const NEW: Duration = Duration::from_secs(24 * 3600);
        for entry in std::fs::read_dir(self.kept_dir())
            .into_iter()
            .flatten()
            .flatten()
        {
            let path = entry.path();
            let name = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let age = entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok());
            if !in_use.contains(&name) && age.is_some_and(|age| age > NEW) {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

#[cfg(test)]
#[path = "again_tests.rs"]
mod tests;
