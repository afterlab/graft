//! The work after the answer: one file after the other, the Python parts beside them, then the inputs. It belongs to the
//! engine, not to a window or a chat, and is kept in `prepare.json` so that it goes on after a restart.

use super::{Choice, Given, plan::Draft, plan::needs_token};
use crate::{
    DocId, EngineEvent, GraphSource, Preparation, PrepareAction, PrepareFile, PrepareFileState,
    PrepareHelp, PrepareProblem, PrepareRequest, PrepareState, Result, RunRequest, RunTargets,
    local::LocalEngine,
    util::{lock, other, short_id},
};
use graft_graph::{CoalesceKey, GraphDoc, Input, Node, Origin, Scope, Transaction};
use graft_registry::{
    DeclaredEntry, ModelEntry, ModelQuery,
    download::{self, DownloadError, DownloadProgress, DownloadState, ErrorKind},
};
use graft_types::{ModelRef, NodeId, PortName, fs_util::size_label};
use graft_workers::{EnvId, SetupProgress, StepKey};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

const FILE: &str = "prepare.json";

/// What is kept over a restart.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Kept {
    shown: Preparation,
    choices: Vec<Choice>,
    /// Files that were here before, for inputs nobody set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    given: Vec<Given>,
    /// Environments to set up.
    envs: Vec<String>,
    /// A graph or a recipe, which is prepared without a document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<GraphSource>,
}

pub(super) struct Job {
    kept: Kept,
    /// Consent from the user's own command line, for the run at the end. Not kept.
    approvals: Vec<crate::ApprovalGrant>,
    stop: Arc<AtomicBool>,
    task: Option<tokio::task::JoinHandle<()>>,
}

/// How one file ended.
enum Fetched {
    Here,
    /// The others go on.
    Failed,
    /// Nothing can be fetched now: the disk is full, there is no network, or the user stopped it.
    Stop,
}

impl Kept {
    fn recount(&mut self) {
        let p = &mut self.shown;
        let all = || p.files.iter().chain(&p.python);
        p.done_bytes = all().map(|f| f.done_bytes.min(f.bytes)).sum();
        p.total_bytes = all().map(|f| f.bytes).sum();
        let left = p.total_bytes - p.done_bytes;
        p.seconds_left = (p.bytes_per_sec > 0).then(|| left.div_ceil(p.bytes_per_sec.max(1)));
    }

    fn all_here(&self) -> bool {
        let mut all = self.shown.files.iter().chain(&self.shown.python);
        all.all(|f| f.state == PrepareFileState::Done)
    }
}

impl LocalEngine {
    /// Every preparation since the start, and those that had not ended before it, oldest first.
    pub fn preparations(&self) -> Vec<Preparation> {
        let all: Vec<Preparation> = (lock(&self.preparing.jobs).iter())
            .map(|j| j.kept.shown.clone())
            .collect();
        all.into_iter().map(|p| self.with_doc(p)).collect()
    }

    /// The one of a workflow that is not over.
    pub(super) fn preparation_of(&self, graph: &str) -> Option<Preparation> {
        let all = self.preparations();
        all.into_iter()
            .find(|p| p.graph == graph && !p.state.is_over())
    }

    /// Whether the workflow's inputs are filled in by a preparation, as a part of the step that asked for it.
    pub(in crate::local) fn is_prepared(&self, graph: &str) -> bool {
        let jobs = lock(&self.preparing.jobs);
        let mut all = jobs.iter().map(|j| &j.kept.shown);
        all.any(|p| {
            p.graph == graph
                && matches!(p.state, PrepareState::Downloading | PrepareState::Finishing)
        })
    }

    fn with_doc(&self, mut p: Preparation) -> Preparation {
        let t = lock(&self.docs);
        let is = |id: &DocId| {
            t.docs
                .get(id)
                .is_some_and(|e| e.session.snapshot().id == p.graph)
        };
        if !p.doc.as_ref().is_some_and(is) {
            p.doc = t.docs.keys().find(|id| is(id)).cloned();
        }
        drop(t);
        p
    }

    /// Changes a preparation and tells everyone. `save` for what has to be known after a restart.
    fn change(&self, id: &str, save: bool, f: impl FnOnce(&mut Kept)) -> Option<Preparation> {
        let shown = {
            let mut jobs = lock(&self.preparing.jobs);
            let kept = &mut jobs.iter_mut().find(|j| j.kept.shown.id == id)?.kept;
            f(kept);
            kept.recount();
            kept.shown.clone()
        };
        let shown = self.with_doc(shown);
        if save {
            self.save_preparations();
        }
        let preparation = Box::new(shown.clone());
        self.hub.publish(EngineEvent::Preparation { preparation });
        Some(shown)
    }

    /// Only the app's engine keeps them: a command's ends with the command.
    fn save_preparations(&self) {
        if self.headless {
            return;
        }
        let jobs = lock(&self.preparing.jobs);
        let kept: Vec<&Kept> = jobs.iter().map(|j| &j.kept).collect();
        let text = serde_json::to_vec(&kept).unwrap_or_default();
        if let Err(e) = crate::util::write_atomic(&self.config.data_dir.join(FILE), &text) {
            tracing::warn!("{FILE}: {e}");
        }
    }

    /// Goes on with what had not ended when Graft was closed.
    pub(in crate::local) fn load_preparations(&self) {
        let Ok(text) = std::fs::read(self.config.data_dir.join(FILE)) else {
            return;
        };
        let kept: Vec<Kept> = serde_json::from_slice(&text).unwrap_or_else(|e| {
            tracing::warn!("{FILE}: {e}");
            Vec::new()
        });
        let mut ids = Vec::new();
        for mut k in kept {
            match k.shown.state {
                PrepareState::Done | PrepareState::Cancelled => continue,
                PrepareState::Downloading | PrepareState::Finishing => {
                    k.shown.state = PrepareState::Downloading;
                    ids.push(k.shown.id.clone());
                }
                PrepareState::Paused | PrepareState::Failed => {}
            }
            k.shown.doc = None;
            lock(&self.preparing.jobs).push(Job::new(k, Vec::new()));
        }
        for id in ids {
            self.go(&id);
        }
    }

    pub(super) async fn start_preparation(
        &self,
        req: &PrepareRequest,
        draft: Draft,
    ) -> Result<Preparation> {
        let Draft {
            plan,
            choices,
            given,
            graph,
        } = draft;
        let file = |plugin: &str, model: &str, title: &str, bytes, done_bytes| PrepareFile {
            plugin: plugin.to_owned(),
            model: model.to_owned(),
            title: title.to_owned(),
            bytes,
            done_bytes,
            state: PrepareFileState::Waiting,
            note: None,
            problem: None,
        };
        let rows = plan.downloads.iter().filter(|d| d.chosen);
        let files: Vec<PrepareFile> = rows
            .map(|d| {
                file(
                    &d.plugin,
                    &d.model,
                    &d.title,
                    d.bytes,
                    d.bytes - d.left_bytes,
                )
            })
            .collect();
        let python = plan.python.as_ref();
        let mut kept = Kept {
            shown: Preparation {
                id: short_id('p'),
                graph,
                doc: match &req.source {
                    GraphSource::Doc { doc } => Some(doc.clone()),
                    _ => None,
                },
                title: plan.title,
                state: PrepareState::Downloading,
                files,
                python: python.map(|p| file("", "", "Graft's Python parts", p.bytes, 0)),
                done_bytes: 0,
                total_bytes: 0,
                bytes_per_sec: 0,
                seconds_left: None,
                ready: false,
                problems: Vec::new(),
                then_run: req.then_run,
                jobs: Vec::new(),
                origin: req.origin.clone(),
                turn: req.turn.clone(),
            },
            choices,
            given,
            envs: python.map(|p| p.envs.clone()).unwrap_or_default(),
            source: match &req.source {
                GraphSource::Doc { .. } => None,
                other => Some(other.clone()),
            },
        };
        kept.recount();
        let id = kept.shown.id.clone();
        let nothing = kept.all_here();
        {
            let mut jobs = lock(&self.preparing.jobs);
            // One card per workflow: a new one takes the place of one that is over.
            jobs.retain(|j| {
                j.kept.shown.graph != kept.shown.graph || !j.kept.shown.state.is_over()
            });
            jobs.push(Job::new(kept, req.approvals.clone()));
        }
        if nothing {
            self.finish(&id).await;
        } else {
            self.change(&id, true, |_| {});
            self.go(&id);
        }
        self.preparation(&id)
    }

    fn preparation(&self, id: &str) -> Result<Preparation> {
        let mut all = self.preparations().into_iter();
        all.find(|p| p.id == id)
            .ok_or_else(|| other(format!("there is no preparation {id}")))
    }

    /// Pause, Resume (also Retry) and Cancel. A button that does not fit the state does nothing.
    pub fn control_preparation(&self, id: &str, action: PrepareAction) -> Result<Preparation> {
        let state = self.preparation(id)?.state;
        match (action, state) {
            (PrepareAction::Pause, PrepareState::Downloading) => {
                self.halt(id);
                self.change(id, true, |k| rest(k, PrepareState::Paused));
            }
            (PrepareAction::Resume, PrepareState::Paused | PrepareState::Failed) => {
                return self.resume_preparation(id);
            }
            (
                PrepareAction::Cancel,
                PrepareState::Downloading | PrepareState::Paused | PrepareState::Failed,
            ) => {
                let task = self.halt(id);
                self.change(id, true, |k| rest(k, PrepareState::Cancelled));
                let (me, id) = (self.me.clone(), id.to_owned());
                self.handle.spawn(async move {
                    if let Some(task) = task {
                        let _ = task.await;
                    }
                    if let Some(engine) = me.upgrade() {
                        engine.discard_unfinished(&id);
                    }
                });
            }
            _ => {}
        }
        self.preparation(id)
    }

    pub(super) fn resume_preparation(&self, id: &str) -> Result<Preparation> {
        self.change(id, true, |k| {
            for f in k.shown.files.iter_mut().chain(&mut k.shown.python) {
                if f.state != PrepareFileState::Done {
                    f.state = PrepareFileState::Waiting;
                    (f.note, f.problem) = (None, None);
                }
            }
            k.shown.state = PrepareState::Downloading;
            k.shown.problems.clear();
        });
        self.go(id);
        self.preparation(id)
    }

    /// Stops the work of one; what has arrived stays.
    fn halt(&self, id: &str) -> Option<tokio::task::JoinHandle<()>> {
        let mut jobs = lock(&self.preparing.jobs);
        let job = jobs.iter_mut().find(|j| j.kept.shown.id == id)?;
        job.stop.store(true, Ordering::Relaxed);
        job.task.take()
    }

    /// Graft closes: downloads stop where they are and go on at the next start.
    pub(in crate::local) async fn stop_preparations(&self) {
        let tasks: Vec<_> = {
            let mut jobs = lock(&self.preparing.jobs);
            let stop = |j: &mut Job| {
                j.stop.store(true, Ordering::Relaxed);
                j.task.take()
            };
            jobs.iter_mut().filter_map(stop).collect()
        };
        for t in tasks {
            let _ = t.await;
        }
    }

    fn discard_unfinished(&self, id: &str) {
        let Ok(p) = self.preparation(id) else { return };
        // Started again in the meantime.
        if p.state != PrepareState::Cancelled {
            return;
        }
        let dir = self.download_folder();
        for f in p.files.iter().filter(|f| f.state != PrepareFileState::Done) {
            let busy =
                lock(&self.model_downloads).contains_key(&(f.plugin.clone(), f.model.clone()));
            if let Some(d) = self.declared_model(f)
                && !busy
                && let Err(e) = download::discard(&d, &dir)
            {
                tracing::warn!("removing the unfinished {}: {e}", f.title);
            }
        }
    }

    fn declared_model(&self, f: &PrepareFile) -> Option<DeclaredEntry> {
        let mut all = self.models.declared().into_iter();
        all.find(|d| d.plugin.as_str() == f.plugin && d.model.id == f.model)
    }

    /// Starts the work, after what is left of an earlier start has ended.
    fn go(&self, id: &str) {
        let mut jobs = lock(&self.preparing.jobs);
        let Some(job) = jobs.iter_mut().find(|j| j.kept.shown.id == id) else {
            return;
        };
        let stop = Arc::new(AtomicBool::new(false));
        job.stop = stop.clone();
        let before = job.task.take();
        let (me, id) = (self.me.clone(), id.to_owned());
        job.task = Some(self.handle.spawn(async move {
            if let Some(t) = before {
                let _ = t.await;
            }
            let Some(engine) = me.upgrade() else { return };
            tokio::join!(
                engine.fetch_files(&id, &stop),
                engine.fetch_python(&id, &stop)
            );
            if !stop.load(Ordering::Relaxed) {
                engine.finish(&id).await;
            }
        }));
    }

    fn on_file(&self, id: &str, at: usize, save: bool, f: impl FnOnce(&mut PrepareFile)) {
        self.change(id, save, |k| f(&mut k.shown.files[at]));
    }

    async fn fetch_files(&self, id: &str, stop: &Arc<AtomicBool>) {
        let Ok(p) = self.preparation(id) else { return };
        for (at, f) in p.files.iter().enumerate() {
            if f.state == PrepareFileState::Done {
                continue;
            }
            if let Fetched::Stop = self.fetch_one(id, at, f, stop).await {
                break;
            }
        }
        self.change(id, false, |k| k.shown.bytes_per_sec = 0);
    }

    async fn fetch_one(
        &self,
        id: &str,
        at: usize,
        f: &PrepareFile,
        stop: &Arc<AtomicBool>,
    ) -> Fetched {
        let fail = |problem: PrepareProblem| {
            self.on_file(id, at, true, |f| {
                f.state = PrepareFileState::Failed;
                f.note = None;
                f.problem = Some(problem);
            });
        };
        let arrived = || {
            self.on_file(id, at, true, |f| {
                f.state = PrepareFileState::Done;
                f.done_bytes = f.bytes;
                f.note = None;
            });
            Fetched::Here
        };
        let Some(d) = self.declared_model(f) else {
            fail(retry(format!("No pack offers {} any more.", f.title)));
            return Fetched::Failed;
        };
        // Downloaded from another place of the window at the same time: its end is waited for.
        while self.is_downloading(&d) && !stop.load(Ordering::Relaxed) {
            self.on_file(id, at, false, |f| {
                f.state = PrepareFileState::Downloading;
                f.note = Some("Already being downloaded".into());
            });
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        if stop.load(Ordering::Relaxed) {
            return Fetched::Stop;
        }
        if self.models.installed(&d).is_some() {
            return arrived();
        }
        if self.network().offline {
            fail(PrepareProblem {
                help: PrepareHelp::Network,
                message: "Graft is set to work offline. Preferences > Network turns that off."
                    .into(),
            });
            return Fetched::Stop;
        }
        let token = match d.model.gated {
            false => None,
            true => match self.hf_token().await {
                Some(t) => Some(t),
                None => {
                    fail(needs_token(
                        &d.model.title,
                        d.model.source_page().as_deref(),
                    ));
                    return Fetched::Failed;
                }
            },
        };
        self.on_file(id, at, true, |f| f.state = PrepareFileState::Downloading);
        let (me, job) = (self.me.clone(), id.to_owned());
        let progress = move |p: &DownloadProgress| {
            if let Some(engine) = me.upgrade() {
                engine.change(&job, false, |k| on_progress(k, at, p));
            }
        };
        match self
            .fetch_declared(&d, token, stop.clone(), Box::new(progress))
            .await
        {
            Ok(_) => arrived(),
            Err(e) if e.kind == ErrorKind::Cancelled => {
                // The user stopped this one file in the Models panel: the rest waits for them too.
                if !stop.load(Ordering::Relaxed) {
                    stop.store(true, Ordering::Relaxed);
                    self.change(id, true, |k| rest(k, PrepareState::Paused));
                }
                Fetched::Stop
            }
            Err(e) => {
                let all = matches!(
                    e.kind,
                    ErrorKind::Offline | ErrorKind::Proxy | ErrorKind::DiskFull
                );
                tracing::warn!("preparing: {}: {e}", d.model.id);
                fail(self.problem_of(&d, &e));
                if all { Fetched::Stop } else { Fetched::Failed }
            }
        }
    }

    /// A failed download in words for the user.
    fn problem_of(&self, d: &DeclaredEntry, e: &DownloadError) -> PrepareProblem {
        let title = &d.model.title;
        let source = d.model.source_label();
        let source = source.split('@').next().unwrap_or_default();
        let page = d.model.source_page();
        match e.kind {
            ErrorKind::Offline => {
                retry("There is no internet connection. What has arrived is kept.".into())
            }
            ErrorKind::Proxy => {
                retry("The proxy refused the connection. What has arrived is kept.".into())
            }
            ErrorKind::Network => retry(format!(
                "The connection to {source} was lost. What has arrived is kept."
            )),
            ErrorKind::Unauthorized if d.model.gated => {
                let page = page.unwrap_or_default();
                PrepareProblem {
                    message: format!(
                        "{source} refused your token. Accept the terms of {title} at {page} with the account the token is from, or store another one in Preferences > Models."
                    ),
                    help: PrepareHelp::Token { page },
                }
            }
            ErrorKind::Unauthorized => needs_token(title, page.as_deref()),
            ErrorKind::NotFound => retry(format!("{source} does not have the file any more.")),
            ErrorKind::Checksum => retry(format!(
                "The file from {source} is not the one the pack names, so it was not kept."
            )),
            ErrorKind::DiskFull => {
                let dir = self.download_folder();
                let plan = download::plan(d, &dir);
                let free = plan.free_bytes.unwrap_or(0);
                PrepareProblem {
                    help: PrepareHelp::DownloadFolder,
                    message: format!(
                        "The disk is full: {title} needs {} more in {}, and {} are free. Free some space, or choose another download folder in Preferences > Models.",
                        size_label(plan.download_bytes + download::DISK_MARGIN),
                        dir.display(),
                        size_label(free)
                    ),
                }
            }
            _ => retry(e.message.clone()),
        }
    }

    /// Sets up the Python parts. Stopping drops uv in the middle of a package; it goes on from the packages it has.
    async fn fetch_python(&self, id: &str, stop: &AtomicBool) {
        let envs: Vec<EnvId> = {
            let jobs = lock(&self.preparing.jobs);
            let Some(job) = jobs.iter().find(|j| j.kept.shown.id == id) else {
                return;
            };
            match &job.kept.shown.python {
                Some(p) if p.state != PrepareFileState::Done => {
                    job.kept.envs.iter().cloned().map(EnvId).collect()
                }
                _ => return,
            }
        };
        let on = |save, f: &dyn Fn(&mut PrepareFile)| {
            self.change(id, save, |k| k.shown.python.iter_mut().for_each(f));
        };
        on(true, &|p| p.state = PrepareFileState::Downloading);
        let manager = self.runtime.workers.envs.clone();
        let mut progress = manager.subscribe_progress();
        let setup = manager.setup(Some(&envs));
        tokio::pin!(setup);
        let mut steps: BTreeMap<StepKey, SetupProgress> = BTreeMap::new();
        let result = loop {
            tokio::select! {
                r = &mut setup => break r,
                Some(p) = progress.recv() => {
                    let note = p.current.clone();
                    steps.insert(p.step, p);
                    let done: u64 = steps.values().map(|s| s.done).sum();
                    on(false, &|p| {
                        p.done_bytes = done.min(p.bytes);
                        p.note = note.clone();
                    });
                }
                () = tokio::time::sleep(Duration::from_millis(250)) => {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                }
            }
        };
        on(true, &|p| {
            p.note = None;
            match &result {
                Ok(_) => {
                    p.state = PrepareFileState::Done;
                    p.done_bytes = p.bytes;
                }
                Err(e) => {
                    p.state = PrepareFileState::Failed;
                    p.problem = Some(PrepareProblem {
                        help: PrepareHelp::Setup,
                        message: format!("Graft's Python parts could not be set up: {}", e.title),
                    });
                }
            }
        });
    }

    /// Fills the inputs in, checks the workflow and runs it when the user said so.
    async fn finish(&self, id: &str) {
        let Some(p) = self.change(id, true, |k| k.shown.state = PrepareState::Finishing) else {
            return;
        };
        if !p.files.is_empty()
            && let Err(e) = self.rescan().await
        {
            tracing::warn!("model scan after preparing a workflow: {e}");
        }
        let (kept, approvals) = {
            let jobs = lock(&self.preparing.jobs);
            let Some(job) = jobs.iter().find(|j| j.kept.shown.id == id) else {
                return;
            };
            (job.kept.clone(), job.approvals.clone())
        };
        let source = match (&p.doc, &kept.source) {
            (Some(doc), None) => {
                self.fill_prepared(doc, &kept);
                Some(GraphSource::Doc { doc: doc.clone() })
            }
            (_, source) => source.clone(),
        };
        // Documents take the files as after any other download.
        self.hub.publish(EngineEvent::ModelsChanged);
        let all_here = kept.all_here();
        let (mut ready, mut problems, mut jobs) = (false, Vec::new(), Vec::new());
        match &source {
            None => problems.push(format!("Open {} to run it.", p.title)),
            Some(_) if !all_here => {}
            Some(source) => match self.draft(source, &Default::default()).await {
                Ok(draft) => {
                    ready = draft.plan.ready;
                    problems = left(&draft.plan);
                }
                Err(e) => problems.push(e.to_string()),
            },
        }
        if let Some(source) = source
            && ready
            && p.then_run
        {
            let run = RunRequest {
                source,
                inputs: Default::default(),
                set: Vec::new(),
                targets: RunTargets::AllOutputs,
                count: 1,
                priority: 0,
                approvals,
                cache: Default::default(),
                origin: p.origin.clone(),
            };
            match self.run_jobs(run).await {
                Ok(started) => jobs = started,
                Err(e) => problems.push(e.to_string()),
            }
        }
        self.change(id, true, |k| {
            let p = &mut k.shown;
            p.state = if all_here {
                PrepareState::Done
            } else {
                PrepareState::Failed
            };
            (p.ready, p.problems, p.jobs) = (ready, problems, jobs);
        });
    }

    /// The files that arrived go into their inputs, as one step with the turn that asked for them.
    fn fill_prepared(&self, doc: &DocId, kept: &Kept) {
        let Some(before) = self.with_session(doc, |s| s.snapshot()) else {
            return;
        };
        let installed = self.models.list(&ModelQuery::default());
        let mut graph = (*before).clone();
        for c in &kept.choices {
            let mut declared = self.models.declared().into_iter();
            let d = declared.find(|d| d.plugin.as_str() == c.plugin && d.model.id == c.model);
            let Some((d, entry)) = d
                .and_then(|d| Some((self.models.installed(&d)?, d)))
                .map(|(e, d)| (d, e))
            else {
                continue;
            };
            let Some(name) = &c.name else {
                set_empty(
                    &mut graph,
                    (&c.scope, &c.node, &c.port),
                    &reference(&d, &entry, c.kind.clone()),
                );
                continue;
            };
            let Some(node) = node_of(&mut graph, &c.scope, &c.node) else {
                continue;
            };
            // Only where the input still holds what it did when the question was asked.
            if let Some(Input::Const { value }) = node.inputs.get_mut(&c.port) {
                let fill = &mut |place: &mut Value, m: ModelRef| {
                    let open = crate::sources::origins::is_open(&m);
                    let missing = || self.models.resolve(&m).is_none();
                    if m.name == *name
                        && (open || missing())
                        && let Ok(v) = serde_json::to_value(reference(&d, &entry, m.kind.clone()))
                    {
                        *place = v;
                    }
                };
                graft_registry::for_each_ref(value, fill);
            }
        }
        for g in &kept.given {
            set_empty(&mut graph, (&g.scope, &g.node, &g.port), &g.model);
        }
        graft_registry::fill_open_slots(&mut graph, &installed);
        let ops = graft_registry::input_edits(&before, &graph);
        if ops.is_empty() {
            return;
        }
        let tx = Transaction {
            ops,
            label: Some("Use the downloaded models".into()),
            coalesce: kept.shown.turn.as_deref().map(CoalesceKey::turn),
        };
        if let Err(e) = self.edit(doc, tx, None, Origin::System) {
            tracing::warn!("filling in the downloaded models: {e}");
        }
    }
}

fn node_of<'g>(graph: &'g mut GraphDoc, scope: &Scope, node: &NodeId) -> Option<&'g mut Node> {
    match scope {
        Scope::Root => graph.nodes.get_mut(node),
        Scope::Subgraph(id) => graph.subgraphs.get_mut(id)?.nodes.get_mut(node),
    }
}

/// Gives an input nobody set a model, unless it has something by now.
fn set_empty(
    graph: &mut GraphDoc,
    (scope, node, port): (&Scope, &NodeId, &PortName),
    model: &ModelRef,
) {
    let Some(node) = node_of(graph, scope, node) else {
        return;
    };
    let empty = match node.inputs.get(port) {
        None => true,
        Some(Input::Const { value }) => value.is_null(),
        Some(Input::Link { .. }) => false,
    };
    if empty && let Ok(value) = serde_json::to_value(model) {
        node.inputs.insert(port.clone(), Input::Const { value });
    }
}

impl Job {
    fn new(kept: Kept, approvals: Vec<crate::ApprovalGrant>) -> Self {
        Self {
            kept,
            approvals,
            stop: Arc::default(),
            task: None,
        }
    }
}

fn retry(message: String) -> PrepareProblem {
    PrepareProblem {
        help: PrepareHelp::Retry,
        message,
    }
}

/// Nothing is fetched now: files that had begun wait again.
fn rest(k: &mut Kept, state: PrepareState) {
    let p = &mut k.shown;
    p.state = state;
    p.bytes_per_sec = 0;
    for f in p.files.iter_mut().chain(&mut p.python) {
        if f.state == PrepareFileState::Downloading {
            f.state = PrepareFileState::Waiting;
            f.note = None;
        }
    }
}

fn on_progress(k: &mut Kept, at: usize, p: &DownloadProgress) {
    // The last words of a download that was stopped.
    if k.shown.state != PrepareState::Downloading {
        return;
    }
    if matches!(
        p.state,
        DownloadState::Downloading | DownloadState::Verifying
    ) {
        let f = &mut k.shown.files[at];
        f.done_bytes = p.done_bytes.min(f.bytes);
        f.note = match p.state {
            DownloadState::Verifying => Some("Checking the file".into()),
            _ => p.message.as_deref().map(plain_note),
        };
        k.shown.bytes_per_sec = p.bytes_per_sec;
    }
}

/// "connection lost, retrying in 4 s (attempt 2 of 6); …" without its second half, as a sentence.
fn plain_note(note: &str) -> String {
    let short = note.split([';', '(']).next().unwrap_or(note).trim();
    let mut letters = short.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => String::new(),
    }
}

/// What still keeps a workflow from running.
fn left(plan: &crate::PreparePlan) -> Vec<String> {
    let files = plan.downloads.iter().filter(|d| !d.optional);
    let files = files.map(|d| format!("{} is not here.", d.title));
    let unknown = plan.unknown.iter().map(|u| u.message.clone());
    let packs = plan.plugins.iter().map(|p| p.message.clone());
    let python = plan
        .python
        .iter()
        .map(|_| "Graft's Python parts are not set up.".to_owned());
    (files.chain(unknown).chain(packs).chain(python))
        .chain(plan.problems.iter().cloned())
        .collect()
}

/// The reference an input gets for a model that has arrived.
fn reference(d: &DeclaredEntry, e: &ModelEntry, kind: graft_types::ModelKind) -> ModelRef {
    let role = e.roles().find(|r| r.detected.kind == kind);
    ModelRef {
        sha256: Some(e.sha256.clone().unwrap_or_else(|| d.digest.clone())),
        name: e.name.clone(),
        kind,
        arch: role
            .and_then(|r| r.detected.arch)
            .or_else(|| d.model.arch.clone()),
        size: Some(e.size),
        folder: e.is_folder(),
        sources: Vec::new(),
    }
}
