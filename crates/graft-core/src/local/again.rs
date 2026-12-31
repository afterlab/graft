//! Runs made again: what the app cancelled comes back into its batch, and failed runs run once more with their
//! seeds and inputs, also in a later session. A failed run is kept as its request (one small file per request in
//! `<data>/ui/runs-again`, shared by all runs of a batch) and its own seeds.

use super::{LocalEngine, run::CompileInput};
use crate::{
    CoreError, Result, RunConsent, RunTargets,
    util::{io_err, lock, other},
};
use graft_compile::{JsonSeedState, NodePath, Targets};
use graft_engine::{CacheMode, JobBatch, JobId};
use graft_graph::{GraphDoc, Origin};
use graft_types::PortName;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    path::PathBuf,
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
    /// The open document it runs, and the temporary files it reads (`StorageLimits`).
    pub doc: Option<String>,
    pub files: Vec<PathBuf>,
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
            doc: None,
            files: Vec::new(),
            kept: OnceLock::new(),
        }
    }
}

/// One queued run: its request, its place in the batch, and its seeds once it was compiled (from the start when
/// it is made again).
#[derive(Clone)]
pub(super) struct Queued {
    pub request: Arc<Request>,
    pub batch: Option<JobBatch>,
    pub seeds: Option<Arc<JsonSeedState>>,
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
        }
    }
}

fn seed_state(seeds: &BTreeMap<String, u64>) -> Option<Arc<JsonSeedState>> {
    let seeds: BTreeMap<_, _> = (seeds.iter())
        .map(|(path, seed)| (NodePath(path.clone()), *seed))
        .collect();
    (!seeds.is_empty()).then(|| Arc::new(JsonSeedState::of_run(seeds)))
}

impl LocalEngine {
    fn kept_dir(&self) -> PathBuf {
        self.config.ui_folder().join("runs-again")
    }

    /// Cancels these jobs together: no job of the list starts because the one before it was cancelled first.
    pub fn cancel_runs(&self, jobs: &[JobId]) {
        self.runtime.cancel_all(jobs);
    }

    /// Queues cancelled jobs once more, in the order given: each has its place in its batch, and one that had
    /// its seeds already gets the same. Gives the old and the new id of every job that came back.
    pub fn bring_back(&self, jobs: &[JobId]) -> Vec<(JobId, JobId)> {
        let mut back = Vec::new();
        for old in jobs {
            let Some(run) = lock(&self.runs).remove(old) else {
                continue;
            };
            let new = JobId::fresh();
            self.enqueue_run(new.clone(), run);
            back.push((old.clone(), new));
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
                let text = serde_json::to_vec(&KeptRequest::of(&run.request))
                    .map_err(|e| other(format!("the workflow of the run: {e}")))?;
                let name = blake3::hash(&text).to_hex()[..32].to_owned();
                let (dir, file) = (self.kept_dir(), format!("{name}.json"));
                std::fs::create_dir_all(&dir).map_err(|e| io_err(dir.display(), e))?;
                graft_types::fs_util::write_atomic(&dir.join(&file), &text)
                    .map_err(|e| io_err(&file, e))?;
                run.request.kept.get_or_init(|| name).clone()
            }
        };
        let seeds = run.seeds.iter().flat_map(|s| s.given());
        Ok(Some(KeptRun {
            request,
            seeds: seeds.map(|(path, seed)| (path.0.clone(), *seed)).collect(),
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
                    let request = Arc::new(self.kept_request(&run.request, consent.clone())?);
                    let plan = self
                        .compile_blocking(request.input.clone(), seeds.clone())
                        .await?;
                    self.approve_plan(&plan, &consent).await?;
                    requests.insert(run.request.clone(), request.clone());
                    request
                }
            };
            queue.push((request, seeds));
        }
        Ok(self.enqueue_batch(queue))
    }

    fn kept_request(&self, name: &str, consent: RunConsent) -> Result<Request> {
        // The name comes from a file: only one this module gave out names a file here.
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(other("the history names no kept workflow"));
        }
        let path = self.kept_dir().join(format!("{name}.json"));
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
        let mut request = Request::new(Arc::new(input), consent, kept.title, 0, kept.cache);
        request.files = files;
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
