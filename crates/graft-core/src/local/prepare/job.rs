//! The work after the answer: one file after the other, the Python parts beside them, then the inputs. It belongs to the
//! engine, not to a window or a chat, and is kept in `prepare.json` so that it goes on after a restart.

use super::{Choice, Given, plan::Draft, plan::needs_token};
use crate::{
    DocId, EngineEvent, GraphSource, Preparation, PrepareAction, PrepareFile, PrepareFileState,
    PrepareHelp, PrepareProblem, PrepareRequest, PrepareState, Result,
    local::{
        LocalEngine,
        fetch::{Unit, until_stopped},
    },
    sources::{Auth, Host, ResolvedModel},
    util::{lock, other, short_id},
};
use graft_registry::{
    DeclaredEntry,
    download::{DownloadError, DownloadProgress, DownloadState, ErrorKind, same_drive},
};
use graft_types::fs_util::size_label;
use graft_workers::{EnvId, SetupProgress, StepKey};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::OwnedMutexGuard;

/// A place in a line of downloads; its value is held for as long as the turn lasts.
pub(super) type Turn = Pin<Box<dyn Future<Output = OwnedMutexGuard<()>> + Send>>;

const FILE: &str = "prepare.json";
/// Finished ones the list keeps over a restart.
const KEEP_DONE: usize = 30;
/// A copy of the list as it was, when some of it could not be read.
const UNREAD: &str = "prepare.unread.json";

/// What is kept over a restart.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Kept {
    pub shown: Preparation,
    pub choices: Vec<Choice>,
    /// Files that were here before, for inputs nobody set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub given: Vec<Given>,
    /// Environments to set up.
    pub envs: Vec<String>,
    /// A graph or a recipe, which is prepared without a document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<GraphSource>,
    /// What the rows of links are, by their place in `shown.files`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub links: Vec<(usize, ResolvedModel)>,
    /// Those of one line come one after the other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<String>,
    /// The download folder its unfinished files are in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<PathBuf>,
    /// It is no download: a file of the user's is copied into a model folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub import: Option<super::bring::ImportPlan>,
}

pub(super) struct Job {
    pub kept: Kept,
    /// Consent from the user's own command line, for the run at the end. Not kept.
    pub approvals: Vec<crate::ApprovalGrant>,
    /// Why a file failed last, as the downloader said it. Not kept.
    pub errors: Vec<(usize, DownloadError)>,
    stop: Arc<AtomicBool>,
    task: Option<tokio::task::JoinHandle<()>>,
}

/// What the sentences about a file name.
struct About {
    title: String,
    /// `huggingface.co/owner/name`.
    source: String,
    page: Option<String>,
    gated: bool,
    host: Host,
    /// Asked for by a link, not declared by a pack.
    link: bool,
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
        let known = all().all(|f| f.bytes > 0 || f.state == PrepareFileState::Done);
        p.done_bytes = all().map(here_of).sum();
        p.total_bytes = all().map(|f| f.bytes).sum();
        let left = p.total_bytes.saturating_sub(p.done_bytes);
        p.seconds_left =
            (known && p.bytes_per_sec > 0).then(|| left.div_ceil(p.bytes_per_sec.max(1)));
    }

    /// The models of its rows: with an empty graph this is what it is about.
    pub fn rows(&self) -> Vec<(String, String)> {
        let files = self.shown.files.iter();
        files.map(|f| (f.plugin.clone(), f.model.clone())).collect()
    }

    pub fn all_here(&self) -> bool {
        let mut all = self.shown.files.iter().chain(&self.shown.python);
        all.all(|f| f.state == PrepareFileState::Done)
    }
}

/// What is here of a file; all of it counts when nobody knows how large it is.
fn here_of(f: &PrepareFile) -> u64 {
    match f.bytes {
        0 => f.done_bytes,
        bytes => f.done_bytes.min(bytes),
    }
}

fn now_ms() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.as_millis() as u64)
}

impl LocalEngine {
    /// For drawing the cards of a preparation without a download (the development app, the window's tests): the
    /// engine lists it as it is given, tells everyone, and does nothing else with it.
    #[doc(hidden)]
    pub fn show_preparation(&self, shown: Preparation) {
        let kept = Kept {
            shown: shown.clone(),
            choices: Vec::new(),
            given: Vec::new(),
            envs: Vec::new(),
            source: None,
            links: Vec::new(),
            line: None,
            folder: None,
            import: None,
        };
        lock(&self.preparing.jobs).push(Job::new(kept, Vec::new()));
        let preparation = Box::new(shown);
        self.hub.publish(EngineEvent::Preparation { preparation });
    }

    /// Every preparation since the start, those that had not ended before it, and the last finished ones, oldest first.
    pub fn preparations(&self) -> Vec<Preparation> {
        // Not between a change and its telling: what is read here has been told, and no older word follows it.
        let _told = lock(&self.preparing.told);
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
    pub(super) fn change(
        &self,
        id: &str,
        save: bool,
        f: impl FnOnce(&mut Kept),
    ) -> Option<Preparation> {
        let _in_order = lock(&self.preparing.told);
        let shown = {
            let mut jobs = lock(&self.preparing.jobs);
            let kept = &mut jobs.iter_mut().find(|j| j.kept.shown.id == id)?.kept;
            let was_over = kept.shown.state.is_over();
            f(kept);
            kept.recount();
            // One that ended before this was kept (0.1.4) has no time, and gets none later.
            match kept.shown.state.is_over() {
                true if !was_over => kept.shown.ended_ms = Some(now_ms()),
                true => {}
                false => kept.shown.ended_ms = None,
            }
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
    pub(super) fn save_preparations(&self) {
        if self.headless {
            return;
        }
        let jobs = lock(&self.preparing.jobs);
        let kept: Vec<&Kept> = jobs.iter().map(|j| &j.kept).collect();
        let text = serde_json::to_vec(&kept).unwrap_or_default();
        // A pasted link can hold a signature of the user's.
        let path = self.config.data_dir.join(FILE);
        if let Err(e) = graft_types::fs_util::write_atomic_private(&path, &text) {
            tracing::warn!("{FILE}: {e}");
        }
    }

    /// Goes on with what had not ended when Graft was closed.
    pub(in crate::local) fn load_preparations(&self) {
        let Ok(text) = std::fs::read(self.config.data_dir.join(FILE)) else {
            return;
        };
        let (kept, lost) = readable(&text);
        let damaged = !lost.is_empty();
        if damaged {
            tracing::warn!("{FILE}: could not read {}", lost.join(", "));
            // The next save writes only what was read.
            let _ = std::fs::write(self.config.data_dir.join(UNREAD), &text);
        }
        for title in lost {
            lock(&self.preparing.jobs).push(Job::new(unread(title), Vec::new()));
        }
        let mut ids = Vec::new();
        let done = |k: &&Kept| k.shown.state == PrepareState::Done && k.shown.had_work();
        let old = kept.iter().filter(done).count().saturating_sub(KEEP_DONE);
        let mut seen = 0;
        for mut k in kept {
            match k.shown.state {
                PrepareState::Done if k.shown.had_work() => {
                    seen += 1;
                    if seen <= old {
                        continue;
                    }
                }
                PrepareState::Done | PrepareState::Cancelled => continue,
                PrepareState::Downloading | PrepareState::Finishing => {
                    k.shown.state = PrepareState::Downloading;
                    ids.push(k.shown.id.clone());
                }
                PrepareState::Paused | PrepareState::Failed => {}
            }
            k.shown.doc = None;
            k.shown.stopping = false;
            // A crash lost the last count: the disk has it.
            for at in 0..k.shown.files.len() {
                if let Some(here) = self.on_disk(&k, at) {
                    k.shown.files[at].done_bytes = here;
                }
            }
            k.recount();
            lock(&self.preparing.jobs).push(Job::new(k, Vec::new()));
        }
        for id in ids {
            self.go(&id);
        }
        if damaged {
            self.save_preparations();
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
                card: req.card.clone(),
                ended_ms: None,
                stopping: false,
                removed_bytes: 0,
            },
            choices,
            given,
            envs: python.map(|p| p.envs.clone()).unwrap_or_default(),
            source: match &req.source {
                GraphSource::Doc { .. } => None,
                other => Some(other.clone()),
            },
            links: Vec::new(),
            line: None,
            folder: Some(plan.folder),
            import: None,
        };
        kept.recount();
        let id = kept.shown.id.clone();
        let nothing = kept.all_here();
        self.enlist(kept, req.approvals.clone());
        if nothing {
            self.finish(&id).await;
        } else {
            self.change(&id, true, |_| {});
            self.go(&id);
        }
        self.preparation(&id)
    }

    /// One card per workflow, and per set of models without one: a new one takes the place of one that is over.
    pub(super) fn enlist(&self, kept: Kept, approvals: Vec<crate::ApprovalGrant>) {
        let mut jobs = lock(&self.preparing.jobs);
        let same = |j: &Job| {
            let (a, b) = (&j.kept.shown, &kept.shown);
            a.graph == b.graph && (!a.is_download() || j.kept.rows() == kept.rows())
        };
        jobs.retain(|j| !(same(j) && j.kept.shown.state.is_over()));
        jobs.push(Job::new(kept, approvals));
    }

    pub(super) fn preparation(&self, id: &str) -> Result<Preparation> {
        let mut all = self.preparations().into_iter();
        all.find(|p| p.id == id)
            .ok_or_else(|| other(format!("there is no preparation {id}")))
    }

    /// Pause, Resume (also Retry) and Cancel. A button that does not fit the state does nothing.
    pub fn control_preparation(&self, id: &str, action: PrepareAction) -> Result<Preparation> {
        let state = self.preparation(id)?.state;
        match (action, state) {
            (PrepareAction::Pause, PrepareState::Downloading) => {
                self.end_job(id, PrepareState::Paused);
            }
            (PrepareAction::Resume, PrepareState::Paused | PrepareState::Failed) => {
                return self.resume_preparation(id);
            }
            (
                PrepareAction::Cancel,
                PrepareState::Downloading | PrepareState::Paused | PrepareState::Failed,
            ) => {
                self.end_job(id, PrepareState::Cancelled);
            }
            _ => {}
        }
        self.preparation(id)
    }

    fn end_job(&self, id: &str, state: PrepareState) {
        let task = self.halt(id);
        self.change(id, true, |k| rest(k, state));
        // One that was in the list a moment before its work began may have begun between the two.
        let task = task.or_else(|| self.halt(id));
        self.drop_job(id, task);
    }

    /// After Pause and Cancel: once the work has let go of its files, what is on the disk is counted, or thrown away.
    fn drop_job(&self, id: &str, task: Option<tokio::task::JoinHandle<()>>) {
        self.change(id, false, |k| k.shown.stopping = true);
        let (me, id) = (self.me.clone(), id.to_owned());
        self.handle.spawn(async move {
            if let Some(task) = task {
                let _ = task.await;
            }
            let Some(engine) = me.upgrade() else { return };
            // Cancelled a moment after Pause: the file is still written to.
            for place in engine.open_places(&id) {
                engine.transfers.settle(&place).await;
            }
            // Started again in the meantime: it is not ours any more.
            let state = engine.preparation(&id).map(|p| p.state);
            let removed = match state {
                Ok(PrepareState::Cancelled) => engine.discard_unfinished(&id),
                Ok(PrepareState::Paused) => 0,
                _ => return,
            };
            engine.change(&id, true, |k| {
                for at in 0..k.shown.files.len() {
                    if let Some(here) = engine.on_disk(k, at) {
                        k.shown.files[at].done_bytes = here;
                    }
                }
                k.shown.stopping = false;
                k.shown.removed_bytes = removed;
            });
        });
    }

    /// What is on the disk of an unfinished file; `None` for one that is done, or that nobody offers any more.
    fn on_disk(&self, k: &Kept, at: usize) -> Option<u64> {
        if k.shown.files[at].state == PrepareFileState::Done {
            return None;
        }
        if k.import.is_some() {
            return Some(0);
        }
        let dir = k.folder.clone().unwrap_or_else(|| self.download_folder());
        let units = self.units(k, at).ok()?;
        Some(units.iter().map(|u| u.here(&dir)).sum())
    }

    /// What a row downloads: a declared model, or each file of a link.
    fn units(&self, k: &Kept, at: usize) -> std::result::Result<Vec<Unit>, PrepareProblem> {
        let link = k.links.iter().find(|(place, _)| *place == at);
        if let Some((_, model)) = link {
            let one = |f: &crate::sources::ResolvedFile| {
                Unit::Link(Box::new(ResolvedModel {
                    files: vec![f.clone()],
                    ..model.clone()
                }))
            };
            return Ok(model.files.iter().map(one).collect());
        }
        let f = &k.shown.files[at];
        match self.declared_model(f) {
            Some(d) => Ok(vec![Unit::Declared(Box::new(d))]),
            None => Err(retry(format!("No pack offers {} any more.", f.title))),
        }
    }

    /// Bytes the running downloads will still take in the download folder, each file once, without those of `except`.
    pub(in crate::local) fn promised(&self, except: &[(String, String)]) -> u64 {
        self.promised_in(&self.download_folder(), except)
    }

    /// The same for the drive of any folder: a model that is brought in can go to another one.
    pub(in crate::local) fn promised_in(&self, dir: &Path, except: &[(String, String)]) -> u64 {
        let downloads = self.download_folder();
        let here = |k: &Kept| {
            let to = (k.import.as_ref()).map_or(downloads.as_path(), |i| i.to.as_path());
            to.starts_with(dir) || same_drive(to, dir)
        };
        let jobs = lock(&self.preparing.jobs);
        let mut seen: BTreeSet<(&str, &str)> = except
            .iter()
            .map(|(plugin, model)| (plugin.as_str(), model.as_str()))
            .collect();
        let running = jobs.iter().map(|j| &j.kept);
        let running = running.filter(|k| k.shown.state == PrepareState::Downloading && here(k));
        let running = running.map(|k| &k.shown);
        let mut bytes = 0;
        for f in running.flat_map(|p| &p.files) {
            let open = !matches!(f.state, PrepareFileState::Done | PrepareFileState::Failed);
            if open && seen.insert((f.plugin.as_str(), f.model.as_str())) {
                bytes += f.bytes.saturating_sub(f.done_bytes);
            }
        }
        bytes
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
            k.shown.stopping = false;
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
        self.transfers.review();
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
        self.transfers.review();
        for t in tasks {
            let _ = t.await;
        }
    }

    /// The downloads of its files that are not here.
    fn open_units(&self, k: &Kept) -> Vec<Unit> {
        let files = k.shown.files.iter().enumerate();
        let open = files.filter(|(_, f)| f.state != PrepareFileState::Done);
        open.filter_map(|(at, _)| self.units(k, at).ok())
            .flatten()
            .collect()
    }

    fn open_places(&self, id: &str) -> Vec<String> {
        let kept = {
            let jobs = lock(&self.preparing.jobs);
            let job = jobs.iter().find(|j| j.kept.shown.id == id);
            job.map(|j| j.kept.clone())
        };
        let units = kept.map(|k| self.open_units(&k)).unwrap_or_default();
        units.iter().map(Unit::place).collect()
    }

    /// Throws away what arrived of its unfinished files, unless another one still wants them. How much it was.
    fn discard_unfinished(&self, id: &str) -> u64 {
        let (kept, wanted) = {
            let jobs = lock(&self.preparing.jobs);
            let Some(job) = jobs.iter().find(|j| j.kept.shown.id == id) else {
                return 0;
            };
            let others = jobs.iter().filter(|j| {
                let p = &j.kept.shown;
                p.id != id && (!p.state.is_over() || p.state == PrepareState::Failed)
            });
            if job.kept.import.is_some() {
                // The copy took its part away itself when it stopped.
                return job.kept.shown.done_bytes;
            }
            let wanted: Vec<Kept> = others.map(|j| j.kept.clone()).collect();
            (job.kept.clone(), wanted)
        };
        let wanted = wanted.iter().flat_map(|k| self.open_units(k));
        let wanted: BTreeSet<String> = wanted.map(|u| u.place()).collect();
        let dir = kept
            .folder
            .clone()
            .unwrap_or_else(|| self.download_folder());
        let mut removed = 0;
        for unit in self.open_units(&kept) {
            let place = unit.place();
            if wanted.contains(&place) || self.transfers.runs(&place) {
                continue;
            }
            let left = unit.left_over(&dir);
            match unit.discard(&dir) {
                Ok(()) => removed += left,
                Err(e) => tracing::warn!("removing the unfinished {place}: {e}"),
            }
        }
        removed
    }

    fn declared_model(&self, f: &PrepareFile) -> Option<DeclaredEntry> {
        let mut all = self.models.declared().into_iter();
        all.find(|d| d.plugin.as_str() == f.plugin && d.model.id == f.model)
    }

    /// Starts the work, after what is left of an earlier start has ended.
    pub(super) fn go(&self, id: &str) {
        let mut jobs = lock(&self.preparing.jobs);
        let Some(job) = jobs.iter_mut().find(|j| j.kept.shown.id == id) else {
            return;
        };
        // Paused or cancelled by somebody who saw it in the list before this.
        if job.kept.shown.state != PrepareState::Downloading {
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        job.stop = stop.clone();
        let before = job.task.take();
        // Now, not in the task: the tasks of two downloads begin in any order.
        let turn = job.kept.line.as_ref().map(|name| self.stand_in_line(name));
        let import = job.kept.import.clone();
        let (me, id) = (self.me.clone(), id.to_owned());
        job.task = Some(self.handle.spawn(async move {
            if let Some(t) = before {
                let _ = t.await;
            }
            let Some(engine) = me.upgrade() else { return };
            if let Some(plan) = import {
                return engine.run_import(&id, &stop, plan).await;
            }
            tokio::join!(
                engine.fetch_files(&id, &stop, turn),
                engine.fetch_python(&id, &stop)
            );
            if !stop.load(Ordering::Relaxed) {
                engine.finish(&id).await;
            }
        }));
    }

    /// The turn in the line `name`, asked for in the order of the calls.
    pub(super) fn stand_in_line(&self, name: &str) -> Turn {
        let line = lock(&self.preparing.lines)
            .entry(name.to_owned())
            .or_default()
            .clone();
        let mut turn: Turn = Box::pin(line.lock_owned());
        // The first poll takes the place.
        match turn.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(held) => Box::pin(std::future::ready(held)),
            Poll::Pending => turn,
        }
    }

    pub(super) fn on_file(
        &self,
        id: &str,
        at: usize,
        save: bool,
        f: impl FnOnce(&mut PrepareFile),
    ) {
        self.change(id, save, |k| f(&mut k.shown.files[at]));
    }

    async fn fetch_files(&self, id: &str, stop: &Arc<AtomicBool>, turn: Option<Turn>) {
        let kept = {
            let jobs = lock(&self.preparing.jobs);
            let Some(job) = jobs.iter().find(|j| j.kept.shown.id == id) else {
                return;
            };
            job.kept.clone()
        };
        // Its turn in the line, held until the last file.
        let _turn = match turn {
            None => None,
            Some(turn) => tokio::select! {
                turn = turn => Some(turn),
                () = until_stopped(stop) => return,
            },
        };
        // The download folder is another one now: what the old one holds of it goes, and it starts there again.
        let dir = self.download_folder();
        if let Some(old) = kept.folder.as_ref().filter(|old| **old != dir) {
            for at in 0..kept.shown.files.len() {
                let open = kept.shown.files[at].state != PrepareFileState::Done;
                for unit in self.units(&kept, at).into_iter().flatten().filter(|_| open) {
                    if let Err(e) = unit.discard(old) {
                        tracing::warn!("removing the unfinished {}: {e}", unit.place());
                    }
                }
            }
        }
        self.change(id, true, |k| k.folder = Some(dir));
        for (at, f) in kept.shown.files.iter().enumerate() {
            if f.state == PrepareFileState::Done {
                continue;
            }
            if let Fetched::Stop = self.fetch_one(id, at, &kept, stop).await {
                break;
            }
        }
        self.change(id, false, |k| k.shown.bytes_per_sec = 0);
    }

    async fn fetch_one(&self, id: &str, at: usize, kept: &Kept, stop: &Arc<AtomicBool>) -> Fetched {
        let f = &kept.shown.files[at];
        let fail = |problem: PrepareProblem| {
            self.on_file(id, at, true, |f| {
                f.state = PrepareFileState::Failed;
                f.note = None;
                f.problem = Some(problem);
            });
        };
        if stop.load(Ordering::Relaxed) {
            return Fetched::Stop;
        }
        let units = match self.units(kept, at) {
            Ok(units) => units,
            Err(problem) => {
                fail(problem);
                return Fetched::Failed;
            }
        };
        let (title, source, page, gated, host) = match &units[..] {
            [Unit::Link(m), ..] => (
                m.title.clone(),
                m.source.clone(),
                m.page.clone(),
                m.gated,
                m.host,
            ),
            [Unit::Declared(d), ..] => (
                d.model.title.clone(),
                d.model.source_label(),
                d.model.source_page(),
                d.model.gated,
                Host::HuggingFace,
            ),
            [] => {
                fail(retry(format!("{} names no file.", f.title)));
                return Fetched::Failed;
            }
        };
        let about = About {
            title,
            source: source.split('@').next().unwrap_or_default().to_owned(),
            page,
            gated,
            host,
            link: matches!(units[0], Unit::Link(_)),
        };
        let here = |u: &Unit| match u {
            Unit::Declared(d) => self.models.installed(d).is_some(),
            Unit::Link(_) => false,
        };
        if units.iter().all(here) {
            self.arrived(id, at);
            return Fetched::Here;
        }
        if self.network().offline {
            fail(PrepareProblem {
                help: PrepareHelp::Network,
                message: "Graft is set to work offline. Preferences > Network turns that off."
                    .into(),
            });
            return Fetched::Stop;
        }
        let mut auth = Auth::default();
        if gated && host == Host::HuggingFace {
            auth.hf_token = self.hf_token().await;
            if auth.hf_token.is_none() {
                let e = DownloadError::new(ErrorKind::Unauthorized, "no token is stored");
                self.remember_error(id, at, e);
                fail(needs_token(&about.title, about.page.as_deref()));
                return Fetched::Failed;
            }
        }
        if host == Host::Civitai {
            auth.civitai_key = self.civitai_key().await;
        }
        self.on_file(id, at, true, |f| f.state = PrepareFileState::Downloading);
        // What of the files before this one is here.
        let mut before = 0;
        for unit in &units {
            let dir = self.download_folder();
            let whole = unit.bytes();
            let left = whole.saturating_sub(unit.here(&dir));
            let room = self.download_room();
            // Others that run took their part when they began.
            let result = match room.free {
                Some(free) if free < left + room.keep_free => Err(DownloadError::new(
                    ErrorKind::DiskFull,
                    "there is not enough space",
                )),
                _ => {
                    let tell = |p: &DownloadProgress| {
                        self.change(id, false, |k| on_progress(k, at, before, p));
                    };
                    self.fetch(unit, auth.clone(), stop, tell).await
                }
            };
            let e = match result {
                Ok(()) => {
                    before += whole;
                    continue;
                }
                Err(e) => e,
            };
            if e.kind == ErrorKind::Cancelled {
                self.remember_error(id, at, e);
                // Somebody stopped this one file: the rest waits for them too.
                if !stop.swap(true, Ordering::Relaxed) {
                    self.change(id, true, |k| rest(k, PrepareState::Paused));
                }
                return Fetched::Stop;
            }
            tracing::warn!("downloading {}: {e}", about.title);
            fail(self.problem_of(&about, left, &e));
            let all = matches!(
                e.kind,
                ErrorKind::Offline | ErrorKind::Proxy | ErrorKind::DiskFull
            );
            self.remember_error(id, at, e);
            return if all { Fetched::Stop } else { Fetched::Failed };
        }
        self.arrived(id, at);
        Fetched::Here
    }

    fn arrived(&self, id: &str, at: usize) {
        self.on_file(id, at, true, |f| {
            f.state = PrepareFileState::Done;
            f.bytes = f.bytes.max(f.done_bytes);
            f.done_bytes = f.bytes;
            f.note = None;
        });
    }

    fn remember_error(&self, id: &str, at: usize, e: DownloadError) {
        let mut jobs = lock(&self.preparing.jobs);
        if let Some(job) = jobs.iter_mut().find(|j| j.kept.shown.id == id) {
            job.errors.retain(|(place, _)| *place != at);
            job.errors.push((at, e));
        }
    }

    /// A failed download in words for the user.
    fn problem_of(&self, about: &About, left: u64, e: &DownloadError) -> PrepareProblem {
        let About {
            title,
            source,
            page,
            gated,
            host,
            link,
        } = about;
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
            ErrorKind::Unauthorized if *host != Host::HuggingFace => retry(match host {
                Host::Civitai => format!(
                    "Civitai wants you signed in for {title}: add your Civitai key in Preferences > Models, then try again."
                ),
                _ => format!("{source} wants you signed in for this file, so Graft cannot get it."),
            }),
            ErrorKind::Unauthorized if *gated => {
                let page = page.clone().unwrap_or_default();
                PrepareProblem {
                    message: format!(
                        "{source} refused your token. Accept the terms of {title} at {page} with the account the token is from, or store another one in Preferences > Models."
                    ),
                    help: PrepareHelp::Token { page },
                }
            }
            ErrorKind::Unauthorized => needs_token(title, page.as_deref()),
            ErrorKind::NotFound if *link => retry(format!(
                "{source} does not have the file (404): it is gone, or the link is wrong."
            )),
            ErrorKind::NotFound => retry(format!("{source} does not have the file any more.")),
            ErrorKind::Checksum => retry(format!(
                "The file from {source} is not the one that was asked for, so it was not kept."
            )),
            ErrorKind::DiskFull => {
                let room = self.download_room();
                PrepareProblem {
                    help: PrepareHelp::DownloadFolder,
                    message: format!(
                        "The disk is full: {title} needs {} more in {}, Graft leaves {} free, and {} are free. Free some space, or choose another download folder in Preferences > Models.",
                        size_label(left),
                        room.folder.display(),
                        size_label(room.keep_free),
                        size_label(room.free.unwrap_or(0))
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
        let mut began = None;
        let result = loop {
            tokio::select! {
                r = &mut setup => break r,
                Some(p) = progress.recv() => {
                    let note = Some(python_note(&p));
                    steps.insert(p.step, p);
                    let done: u64 = steps.values().map(|s| s.done).sum();
                    let (since, first) = *began.get_or_insert((Instant::now(), done));
                    let secs = since.elapsed().as_secs_f64();
                    let arrives = steps.values().any(|s| s.done < s.total) && secs >= 4.0;
                    let rate = if arrives { ((done - first.min(done)) as f64 / secs) as u64 } else { 0 };
                    self.change(id, false, |k| {
                        // While models arrive the speed is theirs.
                        if k.shown.files.iter().all(|f| f.state == PrepareFileState::Done) {
                            k.shown.bytes_per_sec = rate;
                        }
                        if let Some(p) = &mut k.shown.python {
                            p.done_bytes = done.min(p.bytes);
                            p.note = note.clone();
                        }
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
}

impl Job {
    fn new(kept: Kept, approvals: Vec<crate::ApprovalGrant>) -> Self {
        Self {
            kept,
            approvals,
            errors: Vec::new(),
            stop: Arc::default(),
            task: None,
        }
    }
}

/// The downloads of a kept list that can be read, and the titles of those that cannot: another version wrote them, or the
/// file is damaged.
fn readable(text: &[u8]) -> (Vec<Kept>, Vec<String>) {
    let all: Vec<serde_json::Value> = match serde_json::from_slice(text) {
        Ok(all) => all,
        Err(_) => return (Vec::new(), vec!["Earlier downloads".into()]),
    };
    let mut lost = Vec::new();
    let read = |one: serde_json::Value| {
        let title = one["shown"]["title"].as_str().unwrap_or("A download");
        let title = title.to_owned();
        serde_json::from_value(one)
            .map_err(|_| lost.push(title))
            .ok()
    };
    let kept = all.into_iter().filter_map(read).collect();
    (kept, lost)
}

/// The row that says once that a download is lost; the start after next no longer has it.
fn unread(title: String) -> Kept {
    let shown = Preparation {
        id: short_id('p'),
        graph: String::new(),
        doc: None,
        title,
        state: PrepareState::Cancelled,
        files: Vec::new(),
        python: None,
        done_bytes: 0,
        total_bytes: 0,
        bytes_per_sec: 0,
        seconds_left: None,
        ready: false,
        problems: vec![
            "Graft could not read what it kept of this. Start it again if you still want it."
                .into(),
        ],
        then_run: false,
        jobs: Vec::new(),
        origin: graft_graph::Origin::System,
        turn: None,
        card: None,
        ended_ms: None,
        stopping: false,
        removed_bytes: 0,
    };
    Kept {
        shown,
        choices: Vec::new(),
        given: Vec::new(),
        envs: Vec::new(),
        source: None,
        links: Vec::new(),
        line: None,
        folder: None,
        import: None,
    }
}

pub(super) fn retry(message: String) -> PrepareProblem {
    PrepareProblem {
        help: PrepareHelp::Retry,
        message,
    }
}

/// What the setup does now, for somebody who never heard of a package: the names are in Preferences > Python.
pub(super) fn python_note(p: &SetupProgress) -> String {
    let lost = p
        .current
        .as_deref()
        .map(plain_note)
        .filter(|n| n.starts_with("Connection lost"));
    lost.unwrap_or_else(|| match p.step {
        StepKey::Uv | StepKey::Python => "Getting Python".into(),
        StepKey::Torch | StepKey::Packages => "Getting the Python parts".into(),
        StepKey::Install => "Setting up Python".into(),
    })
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

/// Tells how far a row is: `before` are the bytes of the files of the row that came first.
fn on_progress(k: &mut Kept, at: usize, before: u64, p: &DownloadProgress) {
    // The last words of a download that was stopped.
    if k.shown.state != PrepareState::Downloading {
        return;
    }
    if matches!(
        p.state,
        DownloadState::Downloading | DownloadState::Verifying
    ) {
        let f = &mut k.shown.files[at];
        let done = before + p.done_bytes;
        f.done_bytes = if f.bytes > 0 { done.min(f.bytes) } else { done };
        f.note = match p.state {
            DownloadState::Verifying => Some("Checking the file".into()),
            _ => p.message.as_deref().map(plain_note),
        };
        k.shown.bytes_per_sec = p.bytes_per_sec;
    }
}

/// "connection lost, retrying in 4 s (attempt 2 of 6); …" as a sentence that stays true while the seconds pass.
fn plain_note(note: &str) -> String {
    let short = note.split([';', '(']).next().unwrap_or(note).trim();
    if short.to_lowercase().starts_with("connection lost") {
        return "Connection lost, trying again".into();
    }
    let mut letters = short.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => String::new(),
    }
}
