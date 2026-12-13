//! Runs: resolve the graph, dry-compile it (so a bad graph is refused before it is queued), ask for
//! the approvals the plan needs, then queue one job per requested run. Each job compiles again when
//! it reaches the head of the queue, so it sees the newest seed state and model index.

use super::LocalEngine;
use crate::{
    util::{other, short_id},
    ApprovalKind, ApprovalRequest, CoreError, GraphSource, Result, RunConsent, RunRequest, RunTargets,
};
use graft_compile::{compile, CompileOptions, Plan, PlanNode, Region, RegionKind, Targets};
use graft_engine::{JobId, JobSpec};
use graft_graph::{Diagnostic, Diagnostics, GraphDoc, Scope, Severity};
use graft_std::{BankSource, StdFolder};
use graft_types::{InPortRef, PortName};
use graft_workers::{EnvId, EnvState};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{atomic::Ordering, Arc},
};

/// Everything a job needs to compile, shared by its runs.
struct CompileInput {
    graph: GraphDoc,
    inputs: BTreeMap<PortName, serde_json::Value>,
    set: Vec<(InPortRef, serde_json::Value)>,
    targets: Targets,
    input_dir: PathBuf,
}

/// What a plan needs approval for.
#[derive(Default)]
struct Facts {
    /// Node type → (effect kind, requires approval).
    effects: BTreeMap<String, (String, bool)>,
    envs: BTreeSet<String>,
}

impl Facts {
    fn of(plan: &Plan) -> Self {
        let mut facts = Self::default();
        facts.nodes(&plan.nodes, &plan.regions);
        facts
    }

    fn nodes(&mut self, nodes: &[PlanNode], regions: &[Region]) {
        for n in nodes {
            if let Some(effect) = &n.spec.effect {
                self.effects.insert(n.ty.to_string(), (effect.kind.clone(), effect.requires_approval));
            }
            if let graft_compile::ExecTarget::Worker { env, .. } = &n.exec {
                self.envs.insert(env.clone());
            }
        }
        for r in regions {
            self.nodes(&r.body.nodes, &r.body.regions);
            if let RegionKind::If { otherwise, .. } = &r.kind {
                self.nodes(&otherwise.nodes, &otherwise.regions);
            }
        }
    }
}

fn root_diagnostic(severity: Severity, code: &str, message: String) -> Diagnostic {
    Diagnostic { severity, code: code.into(), message, scope: Scope::Root, node: None, port: None, port_label: None, hint: None, fix: None, download: None }
}

fn engine_gone() -> CoreError {
    other("the engine is shutting down")
}

impl LocalEngine {
    /// A graph and the folder its relative input files resolve against.
    pub(super) fn source_graph(&self, src: &GraphSource) -> Result<(GraphDoc, Option<PathBuf>)> {
        match src {
            GraphSource::Doc { doc } => self
                .with_session(doc, |s| ((*s.snapshot()).clone(), s.path().and_then(|p| p.parent()).map(PathBuf::from)))
                .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() }),
            GraphSource::Graph { graph } => Ok((graph.clone(), None)),
            GraphSource::Recipe { slug } => {
                let (graph, path) = self.recipe_graph(slug)?;
                Ok((graph, path.parent().map(PathBuf::from)))
            }
        }
    }

    fn compile_plan(&self, input: &CompileInput, run_index: u32) -> std::result::Result<Plan, Diagnostics> {
        let files = self.file_hashes.at(input.input_dir.clone());
        let banks = BankSource::new(self.config.wildcard_folders()).with_document(&input.graph.banks).with_input_dir(input.input_dir.clone());
        let folder = StdFolder::new(banks);
        let (hashes, envs) = (self.runtime.impl_hashes(), self.runtime.environments());
        let opts = CompileOptions {
            targets: input.targets.clone(),
            inputs: input.inputs.clone(),
            set: input.set.clone(),
            seeds: &*self.seeds,
            run_index,
            models: &*self.resolver,
            files: &files,
            folder: &folder,
            impl_hashes: &hashes,
            environments: &envs,
        };
        let mut result = compile(&input.graph, &*self.nodes, &opts);
        // A bank file that differs from the one the document was saved with does not stop a run.
        let changed = folder.banks().take_warnings().into_iter().map(|message| root_diagnostic(Severity::Warning, "bank.hash_changed", message));
        match &mut result {
            Ok(plan) => plan.diagnostics.0.extend(changed),
            Err(diagnostics) => diagnostics.0.extend(changed),
        }
        result
    }

    /// What a run of this graph (every output, no overrides) would be refused with, or the warnings
    /// its plan carries: the pre-flight `validate` shares with `run`.
    pub(crate) async fn preflight(&self, graph: GraphDoc, dir: Option<PathBuf>) -> Result<Diagnostics> {
        let parts = RunRequestParts { inputs: BTreeMap::new(), set: Vec::new(), targets: Targets::AllOutputs };
        let input = Arc::new(self.compile_input(graph, dir, &parts)?);
        match self.compile_blocking(input, 0).await {
            Ok(plan) => Ok(plan.diagnostics),
            Err(CoreError::Invalid { diagnostics }) => Ok(diagnostics),
            Err(e) => Err(e),
        }
    }

    /// Checks a graph the way a run would (compile with the current seed state) without queueing it.
    pub async fn dry_compile(&self, req: &RunRequest) -> Result<Plan> {
        let (graph, dir) = self.source_graph(&req.source)?;
        let input = Arc::new(self.compile_input(graph, dir, &RunRequestParts::of(req))?);
        self.compile_blocking(input, 0).await
    }

    async fn compile_blocking(&self, input: Arc<CompileInput>, run_index: u32) -> Result<Plan> {
        let me = self.me.upgrade().ok_or_else(engine_gone)?;
        let plan = tokio::task::spawn_blocking(move || me.compile_plan(&input, run_index)).await.map_err(|e| other(format!("compiler panicked: {e}")))?;
        plan.map_err(|diagnostics| CoreError::Invalid { diagnostics })
    }

    fn compile_input(&self, graph: GraphDoc, dir: Option<PathBuf>, parts: &RunRequestParts) -> Result<CompileInput> {
        let set = parts
            .set
            .iter()
            .map(|(target, value)| {
                let port: InPortRef = target.parse().map_err(|e| other(format!("--set {target}: {e} (write node:port)")))?;
                Ok((port, value.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(CompileInput {
            graph,
            inputs: parts.inputs.clone(),
            set,
            targets: parts.targets.clone(),
            input_dir: dir.unwrap_or_else(|| self.config.data_dir.join("inputs")),
        })
    }

    pub(crate) async fn run_jobs(&self, req: RunRequest) -> Result<Vec<JobId>> {
        let (graph, dir) = self.source_graph(&req.source)?;
        // The queue names a job like the workflow's tab: the graph's title, else its document's file name.
        let doc_title = match &req.source {
            GraphSource::Doc { doc } if graph.meta.title.is_empty() || graph.meta.title == "Untitled" => {
                crate::util::lock(&self.docs).docs.get(doc).and_then(|e| e.session.path().and_then(|p| graft_types::docfile::stem(p)))
            }
            _ => None,
        };
        let title = doc_title.unwrap_or_else(|| if graph.meta.title.is_empty() { "Untitled".to_owned() } else { graph.meta.title.clone() });
        let parts = RunRequestParts::of(&req);
        let mut input = Arc::new(self.compile_input(graph, dir, &parts)?);
        let mut plan = self.compile_blocking(input.clone(), 0).await?;
        if matches!(parts.targets, Targets::Interface) {
            // The interface outputs are written by nodes added for them; the run targets those.
            let (graph, targets) = super::iface::sinks(&input.graph, &plan, &self.nodes.get()).map_err(other)?;
            input = Arc::new(CompileInput { graph, targets: Targets::Nodes(targets), inputs: input.inputs.clone(), set: input.set.clone(), input_dir: input.input_dir.clone() });
            plan = self.compile_blocking(input.clone(), 0).await?;
        }
        let consent = RunConsent { origin: req.origin.clone(), grants: req.approvals.clone() };
        let downloads = self.approve_plan(&plan, &req, &consent).await?;

        let me = self.me.clone();
        let mut ids = Vec::new();
        // Every run compiles with `run_index` 0: the engine commits a job's increment seeds the moment it
        // has compiled it, so the next job of the batch already starts one past them. (A batch compiled
        // all at once would pass the index instead.)
        for _ in 0..req.count.max(1) {
            let job = JobId::fresh();
            crate::util::lock(&self.consents).insert(job.clone(), consent.clone());
            let (weak, job_input) = (me.clone(), input.clone());
            let compile_for_job = Box::new(move || match weak.upgrade() {
                Some(engine) => engine.compile_plan(&job_input, 0),
                None => Err(Diagnostics(vec![root_diagnostic(Severity::Error, "engine.stopped", "the engine shut down before the job started".into())])),
            });
            self.runtime.enqueue(JobSpec {
                job: job.clone(),
                title: title.clone(),
                compile: compile_for_job,
                priority: req.priority,
                cache: req.cache,
                approve_effects: req.approve_effects,
                input_dir: Some(input.input_dir.clone()),
            });
            ids.push(job);
        }
        if downloads {
            self.hold_download_lease(ids.clone());
        }
        Ok(ids)
    }

    /// Asks for what the plan needs: side effects (only when the run asked for them) and environment
    /// builds. Model files, pickle formats included, need no approval. Returns whether a build that may
    /// download was approved.
    async fn approve_plan(&self, plan: &Plan, req: &RunRequest, consent: &RunConsent) -> Result<bool> {
        let facts = Facts::of(plan);
        if req.approve_effects {
            for (ty, (kind, requires)) in &facts.effects {
                if *requires {
                    let summary = format!("{ty} has a side effect ({kind}) and this run asks to perform it");
                    self.ask(req, consent, ApprovalKind::SideEffect { node: ty.clone(), effect: kind.clone() }, summary).await?;
                }
            }
        }
        let mut downloads = false;
        for env in &facts.envs {
            let id = EnvId(env.clone());
            let Some(mut info) = self.runtime.workers.envs.info(&id) else { continue };
            // The crash-loop guard stops automatic restarts; the user's next run starts the worker again.
            if info.state == EnvState::Disabled {
                tracing::info!("environment {env} was stopped after repeated crashes; this run starts it again");
                self.runtime.workers.enable(&id);
                let Some(now) = self.runtime.workers.envs.info(&id) else { continue };
                info = now;
            }
            match info.state {
                EnvState::Ready | EnvState::Syncing | EnvState::Disabled => {}
                _ => {
                    let summary = format!("Environment {env} must be built or updated (Python packages are downloaded)");
                    self.ask(req, consent, ApprovalKind::SyncEnvironment { env: env.clone() }, summary).await?;
                    downloads = true;
                }
            }
        }
        Ok(downloads)
    }

    async fn ask(&self, run: &RunRequest, consent: &RunConsent, kind: ApprovalKind, summary: String) -> Result<()> {
        let req = ApprovalRequest { id: short_id('a'), kind, summary, details: serde_json::json!({}), origin: run.origin.clone() };
        match self.request_approval_with(req, Some(consent.clone())).await? {
            crate::ApprovalDecision::Approved { .. } => Ok(()),
            crate::ApprovalDecision::Denied { reason } => Err(CoreError::Denied { reason: reason.unwrap_or_else(|| "denied".into()) }),
        }
    }

    /// Environment builds may download while jobs that were approved for it are unfinished.
    fn hold_download_lease(&self, jobs: Vec<JobId>) {
        let leases = self.download_leases.clone();
        leases.fetch_add(1, Ordering::SeqCst);
        self.runtime.workers.envs.set_downloads_approved(true);
        let me = self.me.clone();
        self.handle.spawn(async move {
            for job in &jobs {
                if let Some(engine) = me.upgrade() {
                    engine.runtime.wait(job).await;
                }
            }
            if leases.fetch_sub(1, Ordering::SeqCst) == 1 {
                if let Some(engine) = me.upgrade() {
                    engine.runtime.workers.envs.set_downloads_approved(false);
                }
            }
        });
    }

    /// Applies the one-click fix of a failed job (out of memory: a more conservative memory mode) to a
    /// document, as an edit from `origin`.
    pub async fn apply_failure_fix(&self, job: &JobId, doc: crate::DocId, origin: graft_graph::Origin) -> Result<Option<graft_graph::Applied>> {
        match self.runtime.failure_fix(job) {
            Some(tx) => self.edit(&doc, tx, None, origin).map(Some),
            None => Ok(None),
        }
    }
}

/// The parts of a `RunRequest` that shape the compile.
struct RunRequestParts {
    inputs: BTreeMap<PortName, serde_json::Value>,
    set: Vec<(String, serde_json::Value)>,
    targets: Targets,
}

impl RunRequestParts {
    fn of(req: &RunRequest) -> Self {
        Self {
            inputs: req.inputs.clone(),
            set: req.set.clone(),
            targets: match &req.targets {
                RunTargets::AllOutputs => Targets::AllOutputs,
                RunTargets::Nodes(paths) => Targets::Nodes(paths.iter().map(|p| graft_compile::NodePath(p.clone())).collect()),
                RunTargets::Interface => Targets::Interface,
            },
        }
    }
}
