//! Which workflow a run belongs to, and what the engine tells the canvas about the documents it
//! holds. A Run claims its job for the workflow it started from; every later event of the job goes
//! to that workflow's run log, whatever tab is on screen. Edits other clients (an agent over MCP,
//! the command line) make to a workflow's engine document reach the canvas as `DocChanged`.

use gpui_kit::*;
use graft_core::{EngineEvent, GraphSource};
use graft_engine::{JobId, JobStatus, NodeRunState, RunEvent};
use graft_graph::Origin;
use graft_types::{Device, WorkerKind};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use super::agent;
use super::runpaths;
use super::view::CanvasView;
use super::workflows::TabActivity;

/// The workflow each job runs, and the Runs whose jobs the engine has not named yet.
#[derive(Default)]
pub(super) struct JobOwners {
    owner: HashMap<JobId, u64>,
    /// The jobs that left the queue and go on now.
    started: HashSet<JobId>,
    /// One entry per Run in flight, oldest first: the workflow that started it.
    claims: VecDeque<Claim>,
    /// The nodes a Run to Here runs to, by job (its other jobs run every output).
    targets: HashMap<JobId, Vec<String>>,
    /// The last title each job's node had, for a node deleted since (or a workflow briefly away).
    titles: std::cell::RefCell<HashMap<(JobId, String), SharedString>>,
    /// The engine starts no job: somebody paused the queue, or the disk is short of room.
    paused: bool,
    /// Jobs that ended with the workflow each ran, oldest first: what is remembered of them goes after the last
    /// [`KEEP_ENDED`].
    ended: VecDeque<(JobId, Option<u64>)>,
    /// The workflow of every job of this session that ended, for runs that are made again.
    was: HashMap<JobId, Option<u64>>,
    /// The nodes that run now and use this PC's graphics card.
    on_card: HashSet<(JobId, String)>,
}

/// Ended jobs whose node titles are still looked up (the Queue lists fewer).
const KEEP_ENDED: usize = 64;
/// Replaced preview images kept for the next paint to release.
const KEEP_RETIRED: usize = 16;

impl JobOwners {
    /// A job ended: it needs no owner any more, and the oldest ended one loses its titles.
    fn end(&mut self, job: &JobId) {
        let uid = self.owner.remove(job);
        self.started.remove(job);
        self.targets.remove(job);
        self.was.insert(job.clone(), uid);
        self.ended.push_back((job.clone(), uid));
        if self.ended.len() > KEEP_ENDED
            && let Some((old, _)) = self.ended.pop_front()
        {
            self.titles.get_mut().retain(|(j, _), _| *j != old);
        }
    }

    pub fn owner(&self, job: &JobId) -> Option<u64> {
        self.owner.get(job).copied()
    }

    /// Runs of workflow `uid` the engine has not named yet.
    pub fn claimed(&self, uid: u64) -> u32 {
        self.claims.iter().filter(|c| c.uid == uid).count() as u32
    }

    /// The workflow a job runs, or ran when it ended a while ago.
    pub fn ran_in(&self, job: &JobId) -> Option<u64> {
        self.owner(job).or_else(|| self.ended.iter().find(|(j, _)| j == job)?.1)
    }

    /// What the runs of workflow `uid` do now; none when it has none.
    pub fn live(&self, uid: u64) -> Option<TabActivity> {
        let mut jobs = self.owner.iter().filter(|(_, u)| **u == uid).map(|(j, _)| j).peekable();
        let waiting = jobs.peek().is_some() || self.claims.iter().any(|c| c.uid == uid);
        if jobs.any(|j| self.started.contains(j)) {
            return Some(TabActivity::Running);
        }
        waiting.then_some(if self.paused { TabActivity::Paused } else { TabActivity::Queued })
    }

    /// Remembers `title` for the node at `path` of `job` when there is one, else gives the last one known.
    pub fn title(&self, job: &JobId, path: &str, title: Option<SharedString>) -> Option<SharedString> {
        let key = (job.clone(), path.to_owned());
        match title {
            Some(t) => {
                self.titles.borrow_mut().insert(key, t.clone());
                Some(t)
            }
            None => self.titles.borrow().get(&key).cloned(),
        }
    }
}

/// A Run in flight: its workflow, and the node paths it runs to (none: every output).
struct Claim {
    uid: u64,
    targets: Option<Vec<String>>,
}

/// The job an event is about (log lines and worker states belong to no job).
fn job_of(event: &RunEvent) -> Option<&JobId> {
    match event {
        RunEvent::JobQueued { job, .. }
        | RunEvent::JobStarted { job }
        | RunEvent::NodeState { job, .. }
        | RunEvent::NodeHeld { job, .. }
        | RunEvent::NodeProgress { job, .. }
        | RunEvent::NodePreview { job, .. }
        | RunEvent::NodeAudio { job, .. }
        | RunEvent::NodeText { job, .. }
        | RunEvent::NodeImage { job, .. }
        | RunEvent::NodeWarning { job, .. }
        | RunEvent::JobFinished { job, .. }
        | RunEvent::NodeOutputs { job, .. } => Some(job),
        RunEvent::WorkerState { .. } | RunEvent::Log { .. } => None,
    }
}

/// What the Run button needs to ask the engine for a run of the workflow on screen.
pub struct RunTicket {
    /// The workflow tab.
    pub uid: u64,
    pub source: GraphSource,
    pub title: String,
}

impl CanvasView {
    /// The workflow on screen is about to be run `count` times: what to send, and a claim on each job it starts.
    pub fn begin_run(&mut self, count: u32) -> RunTicket {
        let uid = self.editor.uid();
        self.begin_run_of(uid, count).expect("the workflow on screen is open")
    }

    /// Run to Here: one run of the workflow on screen that executes only `targets` and what they read.
    pub fn begin_run_to(&mut self, targets: Vec<String>) -> RunTicket {
        let uid = self.editor.uid();
        let ticket = self.begin_run_of(uid, 0).expect("the workflow on screen is open");
        self.owners.claims.push_back(Claim { uid, targets: Some(targets) });
        ticket
    }

    /// The engine paths of the selected nodes (one per call of the group on screen), muted and bypassed
    /// ones left out: what Run to Here targets.
    pub fn run_targets(&self) -> Vec<String> {
        let doc = self.editor.doc();
        let scope = self.editor.scope();
        if doc.scope_nodes(scope).is_none() {
            return Vec::new();
        }
        // A node a bypassed or muted frame holds is left out too.
        let ids: Vec<_> = self.selected_nodes().into_iter().filter(|id| doc.effective_mode(scope, id) == Some(graft_graph::NodeMode::Active)).collect();
        let prefixes = runpaths::scope_prefixes(&doc, scope);
        prefixes.iter().flat_map(|p| ids.iter().map(move |id| if p.is_empty() { id.to_string() } else { format!("{p}/{id}") })).collect()
    }

    /// The same for the workflow `uid`, on screen or not (Run Until Cancelled queues its next run); none
    /// once it has been closed.
    pub fn begin_run_of(&mut self, uid: u64, count: u32) -> Option<RunTicket> {
        let editor = self.editor_of(uid)?;
        let source = match editor.doc_id() {
            Some(id) => GraphSource::Doc { doc: id.clone() },
            None => GraphSource::graph((*editor.doc()).clone()),
        };
        // The queue names the run as the engine names every run (graph title, else file name).
        let title = graft_types::docfile::run_title(&editor.doc().meta.title, editor.path().as_deref());
        for _ in 0..count {
            self.owners.claims.push_back(Claim { uid, targets: None });
        }
        Some(RunTicket { uid, source, title })
    }

    /// The workflow on screen.
    pub fn active_uid(&self) -> u64 {
        self.editor.uid()
    }

    /// How many runs Run queues for the workflow on screen (its document's `layout.root.run_count`).
    pub fn run_count(&self) -> u32 {
        self.editor.doc().scope_layout(&graft_graph::Scope::Root).and_then(|l| l.run_count).unwrap_or(1).clamp(1, graft_graph::MAX_RUN_COUNT)
    }

    /// Sets the Run count of the workflow on screen: kept in its document like the viewport (saved with it,
    /// never an undo step or an unsaved change of its own).
    pub fn set_run_count(&mut self, count: u32, cx: &mut Context<Self>) {
        let count = count.clamp(1, graft_graph::MAX_RUN_COUNT);
        if count == self.run_count() {
            return;
        }
        let tx = graft_graph::Transaction { ops: vec![graft_graph::EditOp::SetRunCount { count }], ..Default::default() };
        if let Err(e) = self.editor.apply(tx) {
            self.notice(format!("Run count: {e}"));
        }
        cx.notify();
    }

    /// Whether a Run of the workflow on screen would run any node (`runpaths::runs_anything`).
    pub fn runs_anything(&self) -> bool {
        super::runpaths::runs_anything(&self.editor.doc(), self.editor.catalog())
    }

    /// The workflow on screen as the engine reads it: its open document, else the graph itself.
    fn graph_source(&self, doc: &graft_graph::GraphDoc) -> GraphSource {
        match self.editor.doc_id() {
            Some(id) => GraphSource::Doc { doc: id.clone() },
            None => GraphSource::graph(doc.clone()),
        }
    }

    /// What Graph > Validate checks: the workflow on screen (no run is claimed).
    pub fn validate_source(&self) -> GraphSource {
        self.graph_source(&self.editor.doc())
    }

    /// The engine named the jobs of the Run `begin_run` claimed.
    pub fn run_accepted(&mut self, jobs: &[JobId]) {
        let uid = self.owners.claims.front().map_or_else(|| self.editor.uid(), |c| c.uid);
        for job in jobs {
            // A quick job has ended before this answer: it needs no owner any more.
            if self.owners.was.contains_key(job) {
                continue;
            }
            // A job whose first event came before this answer is owned already (and its claim spent).
            if self.owners.owner.insert(job.clone(), uid).is_none() {
                self.spend_claim(uid, job);
            }
        }
    }

    /// The workflow tab a job runs in, or ran in at any time of this session.
    pub fn tab_of_job(&self, job: &JobId) -> Option<u64> {
        self.owners.owner(job).or_else(|| *self.owners.was.get(job)?)
    }

    /// Cancelled jobs were queued again as these: they show on the workflow they are of.
    pub fn own_jobs(&mut self, jobs: Vec<(JobId, u64)>) {
        let live = jobs.into_iter().filter(|(j, _)| !self.owners.was.contains_key(j));
        self.owners.owner.extend(live);
    }

    /// `count` runs like `job` are about to be queued: they show on its workflow, when that is known.
    pub fn claim_again(&mut self, job: &JobId, count: u32) -> bool {
        let Some(uid) = self.tab_of_job(job) else { return false };
        for _ in 0..count {
            self.owners.claims.push_back(Claim { uid, targets: None });
        }
        true
    }

    /// The engine refused the Run of `count` jobs.
    pub fn run_refused(&mut self, count: u32) {
        for _ in 0..count {
            self.owners.claims.pop_back();
        }
    }

    fn spend_claim(&mut self, uid: u64, job: &JobId) {
        let Some(at) = self.owners.claims.iter().position(|c| c.uid == uid) else { return };
        if let Some(Claim { targets: Some(targets), .. }) = self.owners.claims.remove(at) {
            self.owners.targets.insert(job.clone(), targets);
        }
    }

    /// The workflow an event belongs to: the one that claimed its job; a job nobody claimed (started
    /// elsewhere) shows on the workflow on screen.
    fn run_owner(&mut self, job: &JobId, event: &RunEvent) -> u64 {
        if let Some(uid) = self.owners.owner(job) {
            return uid;
        }
        let uid = match (event, self.owners.claims.front().map(|c| c.uid)) {
            (RunEvent::JobQueued { .. }, Some(uid)) => {
                self.spend_claim(uid, job);
                uid
            }
            _ => self.editor.uid(),
        };
        self.owners.owner.insert(job.clone(), uid);
        uid
    }

    /// An engine run event: remembered per node, in the log of the workflow the job runs.
    /// `image`: the picture of a preview, made already.
    pub fn on_run_event(&mut self, event: &RunEvent, image: Option<Arc<RenderImage>>, cx: &mut Context<Self>) {
        let Some(job) = job_of(event) else { return };
        let uid = self.run_owner(job, event);
        self.note_card(job, uid, event, cx);
        let pending = matches!(event, RunEvent::JobStarted { .. }).then(|| {
            self.doc_of(uid).map(|d| match self.owners.targets.get(job) {
                Some(targets) => runpaths::paths_to(&d, self.editor.catalog(), targets),
                None => runpaths::pending_paths(&d, self.editor.catalog()),
            })
        });
        let on_screen = uid == self.editor.uid();
        if let RunEvent::JobFinished { status: JobStatus::Succeeded, outputs, .. } = event {
            let saved: Vec<_> = outputs.iter().filter(|r| r.kind == graft_engine::OutputKind::Saved).cloned().collect();
            if let Some(picture) = crate::recipes::pick_image(outputs) {
                self.flows.made.insert(uid, picture);
            }
            let path = self.editor_of(uid).and_then(|e| e.path());
            if let (Some(path), Some(picture)) = (path, crate::recipes::pick_image(&saved)) {
                cx.emit(super::events::CanvasEvent::Made { path, picture });
            }
        }
        match event {
            // Running a workflow keeps its preview.
            RunEvent::JobQueued { .. } => self.keep_preview(uid, cx),
            RunEvent::JobStarted { .. } => {
                self.owners.started.insert(job.clone());
            }
            RunEvent::JobFinished { status: JobStatus::Failed, .. } if !on_screen && self.tab_of(uid).is_some() => self.flows.book.fail(uid),
            _ => {}
        }
        let Some((log, _)) = self.state_of(uid) else {
            // Its tab was closed while it ran.
            if matches!(event, RunEvent::JobFinished { .. }) {
                self.owners.end(job);
            }
            return;
        };
        let told = |log: &super::runinfo::RunLog| (log.failures().len(), log.warnings().values().map(Vec::len).sum::<usize>());
        let before = told(log);
        let preview = match event {
            RunEvent::NodePreview { node, .. } => log.preview_size(node),
            _ => None,
        };
        log.take(event, image);
        if let Some(Some(pending)) = pending {
            log.queue(pending);
        }
        let shown = matches!(event, RunEvent::NodeOutputs { .. } | RunEvent::JobFinished { .. });
        let failed = told(log) != before || matches!(event, RunEvent::JobFinished { error: Some(_), .. });
        let retired = log.take_retired();
        self.parked_retired.extend(retired);
        // The next paint releases these, but a window nobody sees is not painted while a long run goes on.
        if self.parked_retired.len() > KEEP_RETIRED {
            for image in self.parked_retired.drain(..) {
                cx.drop_image(image, None);
                super::runinfo::count_dropped();
            }
        }
        if matches!(event, RunEvent::JobFinished { .. }) {
            self.owners.end(job);
            self.fetch_run_info(job.clone(), uid, cx);
        }
        if shown {
            self.hold_shown();
        }
        if on_screen {
            match event {
                RunEvent::JobStarted { .. } => self.living.new_run(),
                RunEvent::NodeState { node, state: NodeRunState::Done { .. }, .. } => self.living.finish(node, Instant::now()),
                _ => {}
            }
        }
        // A failure or warning joins (or leaves) the node's issues (its title band and hover card).
        if on_screen && failed {
            self.refresh(cx);
        }
        if on_screen && self.only_moves(event, preview) {
            self.stamp = self.stamp.map(|_| self.stamp_now());
            self.live.update(cx, |_, cx| cx.notify());
            self.tell_map(cx);
            return;
        }
        cx.notify();
    }

    /// What moves steps back while a node that runs uses the graphics card, whichever workflow it is in.
    fn note_card(&mut self, job: &JobId, uid: u64, event: &RunEvent, cx: &mut Context<Self>) {
        match event {
            RunEvent::NodeState { node, state: NodeRunState::Running { .. }, .. } | RunEvent::NodeProgress { node, .. } => {
                let key = (job.clone(), node.clone());
                if !self.owners.on_card.contains(&key) && self.uses_card(uid, node) {
                    self.owners.on_card.insert(key);
                }
            }
            RunEvent::NodeState { node, .. } => {
                self.owners.on_card.remove(&(job.clone(), node.clone()));
            }
            RunEvent::JobFinished { .. } => self.owners.on_card.retain(|(j, _)| j != job),
            _ => return,
        }
        crate::pace::set_run(!self.owners.on_card.is_empty(), cx);
    }

    /// Whether the node `path` of workflow `uid` computes on the graphics card. One nobody knows any more may.
    fn uses_card(&self, uid: u64, path: &str) -> bool {
        let Some(doc) = self.doc_of(uid) else { return true };
        let spec = runpaths::resolve(&doc, path).and_then(|(_, _, node)| self.editor.catalog().resolve(&node.ty));
        spec.is_none_or(|spec| match spec.resources.device {
            Device::Gpu => true,
            Device::Cpu => false,
            Device::Any => spec.implementations.iter().any(|i| i.worker != WorkerKind::Rust),
        })
    }

    /// A job ended: the engine's run info for its nodes (what Free VRAM freed) goes to the node hover cards, and
    /// the seeds it used (read from its run manifest, off the UI thread) to the random seed fields.
    fn fetch_run_info(&mut self, job: JobId, uid: u64, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        let fetch = async move {
            let snapshot = engine.job_snapshot(&job)?;
            let seeds = snapshot.outputs.first().and_then(|r| run_seeds(engine.records(), &r.path)).unwrap_or_default();
            Some((snapshot.info, seeds))
        };
        crate::rt::call(cx, fetch, move |this, found, cx| {
            let Some((info, seeds)) = found else { return };
            if !info.is_empty() || !seeds.is_empty() {
                this.take_run_info(uid, info, seeds, cx);
            }
        });
    }

    /// What a run of workflow `uid` told and the seeds it used, by node path.
    pub(super) fn take_run_info(&mut self, uid: u64, info: impl IntoIterator<Item = (String, serde_json::Value)>, seeds: impl IntoIterator<Item = (String, u64)>, cx: &mut Context<Self>) {
        if let Some((log, _)) = self.state_of(uid) {
            for (path, info) in info {
                log.set_info(&path, info);
            }
            for (path, seed) in seeds {
                log.set_seed(&path, seed);
            }
        }
        if uid == self.editor.uid() {
            let shared = self.shared.graph.clone();
            self.show_run_seeds(&mut shared.borrow_mut());
            // The kit's field takes the seed from its row.
            self.pending_rebind.get_or_insert_with(|| Box::new(Some));
        }
        cx.notify();
    }

    /// Engine events about documents: an agent's edit of a workflow's document highlights the nodes
    /// it touched and shows the new state; a selection an agent made shows; a document closed by
    /// another client closes its tab.
    pub fn on_engine_event(&mut self, event: &EngineEvent, cx: &mut Context<Self>) {
        match event {
            EngineEvent::DocChanged { doc, origin, label, changes, .. } => {
                let Some(uid) = self.uid_of_doc(doc) else { return };
                if matches!(origin, Origin::Ui) {
                    return;
                }
                let on_screen = uid == self.editor.uid();
                if agent::is_agent(origin) && let Some((_, marks)) = self.state_of(uid) {
                    marks.mark(changes);
                }
                if on_screen {
                    self.refresh(cx);
                    if agent::is_agent(origin) {
                        self.follow_agent(changes);
                    }
                    // The Assistant says it in the chat.
                    if agent::is_agent(origin) && !agent::is_the_assistant(origin) {
                        let what = label.as_deref().unwrap_or("an edit");
                        self.notice(if what.starts_with("Agent") { what.to_owned() } else { format!("Agent: {what}") });
                    }
                } else if agent::is_agent(origin) && let Some(tab) = self.tab_of(uid) {
                    let who = if agent::is_the_assistant(origin) { "The assistant" } else { "Agent" };
                    self.notice(format!("{who} edited another workflow (tab {})", tab + 1));
                }
                cx.emit(super::events::CanvasEvent::WorkflowsChanged);
                cx.notify();
            }
            EngineEvent::SelectionChanged { doc } if self.editor.doc_id() == Some(doc) => self.refresh(cx),
            EngineEvent::PluginsChanged => self.plugins_changed(cx),
            // A model arrived or went away (a download finished, a folder was copied in): the
            // model.missing issues and their Download / Locate buttons follow at once.
            EngineEvent::ModelsChanged => self.look_for_models(cx),
            EngineEvent::Storage { state, .. } if self.owners.paused != state.paused.is_some() => {
                self.owners.paused = state.paused.is_some();
                cx.emit(super::events::CanvasEvent::WorkflowsChanged);
                cx.notify();
            }
            EngineEvent::FoldersChanged => self.refresh(cx),
            EngineEvent::DocOpened { doc } => self.adopt_document(doc, cx),
            EngineEvent::DocClosed { doc } => {
                if let Some(uid) = self.uid_of_doc(doc) {
                    self.close_forced(&[uid], cx);
                }
            }
            _ => {}
        }
    }

    /// Checks the workflow on screen again, off the UI thread: the models on this PC are others now. When it was edited
    /// meanwhile the answer is about an older one, and it looks again.
    fn look_for_models(&mut self, cx: &mut Context<Self>) {
        self.model_look = Some(cx.spawn(async move |this, cx| {
            loop {
                let asked = this.read_with(cx, |this, _| (this.editor.uid(), this.editor.revision(), this.validation()));
                let Ok((uid, revision, validation)) = asked else { return };
                let found = cx.background_executor().spawn(async move { validation() }).await;
                let done = this.update(cx, |this, cx| {
                    let same = (this.editor.uid(), this.editor.revision()) == (uid, revision);
                    if same {
                        this.show_found(found, cx);
                    }
                    same
                });
                if done.unwrap_or(true) {
                    return;
                }
            }
        }));
    }

    /// A new check of the workflow on screen as it is now.
    fn show_found(&mut self, found: graft_graph::Diagnostics, cx: &mut Context<Self>) {
        // A refresh redraws every card (and drops the hover): only when what the cards show changed.
        let before = issue_keys(&self.issue_cache.1);
        let scope = self.editor.scope().clone();
        let issues = super::project::issues_of(&self.editor, &scope, found.0);
        self.issue_cache = ((self.editor.revision(), scope), issues);
        if issue_keys(&self.issue_cache.1) != before {
            self.refresh(cx);
        }
        cx.notify();
    }

    /// The nodes of the scope on screen an agent edited a moment ago, with how visible each still is.
    pub(super) fn agent_marks(&self, still: bool) -> HashMap<u32, f32> {
        let graph = self.shared.graph.borrow();
        let scope = self.editor.scope();
        graph.nodes.iter().enumerate().filter_map(|(ix, n)| self.agent.strength(scope, &n.id, still).map(|s| (ix as u32, s))).collect()
    }
}

/// The seeds a job ran with, by node path, from what made one of its outputs.
fn run_seeds(records: &graft_engine::Records, output: &std::path::Path) -> Option<std::collections::BTreeMap<String, u64>> {
    let found = graft_engine::records::details(Some(records), output).ok()??;
    let value: serde_json::Value = serde_json::from_str(&found.text).ok()?;
    Some(value.get("seeds")?.as_object()?.iter().filter_map(|(k, v)| Some((k.clone(), v.as_u64()?))).collect())
}

/// The part of each node's issues that shows on the card: for a cheap "did anything change" test.
fn issue_keys(issues: &HashMap<String, Vec<super::model::Issue>>) -> std::collections::BTreeSet<(String, String, String, u8, bool)> {
    issues
        .iter()
        .flat_map(|(node, list)| list.iter().map(move |i| (node.clone(), i.message.to_string(), i.port.as_ref().map(|p| p.to_string()).unwrap_or_default(), i.kind as u8, i.download.is_some())))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{JobOwners, KEEP_ENDED, run_seeds};
    use graft_engine::JobId;

    #[test]
    fn the_seeds_of_a_run_are_known_with_and_without_a_details_file() {
        let t = crate::viewer::made_up::Made::new("seeds");
        let seed = || run_seeds(&t.records, &t.film).map(|s| s["n_1"]);
        assert_eq!(seed(), None);
        t.beside();
        assert_eq!(seed(), Some(7));
        t.only_kept();
        assert_eq!(seed(), Some(7));
    }

    #[test]
    fn ended_jobs_are_forgotten_after_a_while() {
        let mut owners = JobOwners::default();
        let job = |n: usize| JobId(format!("j{n}"));
        for n in 0..500 {
            owners.owner.insert(job(n), 1);
            owners.title(&job(n), "n_a", Some("Upscale".into()));
            owners.end(&job(n));
        }
        assert!(owners.owner.is_empty());
        assert_eq!(owners.titles.borrow().len(), KEEP_ENDED);
        assert_eq!((owners.ran_in(&job(499)), owners.ran_in(&job(0))), (Some(1), None));
        assert_eq!(owners.title(&job(499), "n_a", None), Some("Upscale".into()));
        assert_eq!(owners.title(&job(0), "n_a", None), None);
    }
}
