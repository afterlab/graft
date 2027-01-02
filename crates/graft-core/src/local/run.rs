//! Runs: resolve the graph, dry-compile it (so a bad graph is refused before it is queued), ask for
//! the approvals the plan needs, then queue one job per requested run. Each job compiles again when
//! it reaches the head of the queue, so it sees the newest seed state and model index.

use super::{
    LocalEngine,
    again::{Queued, Request, plain_seeds},
    journal::RunPlace,
    previews::{self, Previews, take_out},
    sets::{Draw, Given, in_set, sets_of},
};
use crate::{
    ApprovalKind, ApprovalRequest, CoreError, GraphSource, Result, RunConsent, RunRequest,
    RunTargets, RunsQuestion, SetSeed,
    util::{other, short_id},
};
use graft_compile::{
    CompileOptions, Examined, JsonSeedState, Plan, PlanNode, Region, RegionKind, Targets, examine,
};
use graft_engine::{Holding, JobId, JobSpec, RunOutline};
use graft_graph::{
    AssetReport, Diagnostic, Diagnostics, GraphDoc, Input, Migrated, Origin, Scope, Severity,
    assets::{NODE_NAME, is_asset_node},
    current_input, migrate_document, raise_given,
};
use graft_std::{BankSource, StdFolder};
use graft_types::{FileRef, InPortRef, PluginName, PortName, Reach};
use graft_workers::{EnvId, EnvState};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};

/// Everything a job needs to compile, shared by its runs.
#[derive(Clone)]
pub(super) struct CompileInput {
    pub graph: GraphDoc,
    /// What bringing the graph up to date changed.
    pub migrated: Vec<Migrated>,
    pub inputs: BTreeMap<PortName, serde_json::Value>,
    pub set: Vec<(InPortRef, serde_json::Value)>,
    pub targets: Targets,
    pub input_dir: PathBuf,
    /// What it may read, for a workflow that came from elsewhere.
    pub reads: Option<Arc<Reach>>,
}

/// A graph to run or check, its nodes brought up to date.
#[derive(Clone)]
pub(super) struct Source {
    pub graph: GraphDoc,
    /// The folder its relative input files resolve against.
    pub dir: Option<PathBuf>,
    /// What bringing it up to date changed (an open document was brought up to date when it was opened).
    pub migrated: Vec<Migrated>,
    /// What it may read, when it came from elsewhere.
    pub reads: Option<Arc<Reach>>,
}

/// What a plan needs approval for.
#[derive(Default)]
struct Facts<'a> {
    /// Node type → (effect kind, requires approval).
    effects: BTreeMap<String, (String, bool)>,
    envs: BTreeSet<String>,
    /// The workflows with the values of their runs, and the folder each one's files are in.
    graphs: Vec<(&'a GraphDoc, &'a Path)>,
}

impl<'a> Facts<'a> {
    /// Of the nodes the runs perform.
    fn of(plans: impl IntoIterator<Item = (&'a Plan, &'a Path, &'a Holding)>) -> Self {
        let mut facts = Self::default();
        for (plan, dir, holding) in plans {
            facts.graphs.push((&plan.resolved, dir));
            facts.nodes(&plan.nodes, &plan.regions, holding);
        }
        facts
    }

    fn nodes(&mut self, nodes: &[PlanNode], regions: &[Region], holding: &Holding) {
        for n in nodes.iter().filter(|n| holding.of(n).is_none()) {
            if let Some(effect) = &n.spec.effect {
                self.effects.insert(
                    n.ty.to_string(),
                    (effect.kind.clone(), effect.requires_approval),
                );
            }
            if let graft_compile::ExecTarget::Worker { env, .. } = &n.exec {
                self.envs.insert(env.clone());
            }
        }
        for r in regions {
            self.nodes(&r.body.nodes, &r.body.regions, holding);
            if let RegionKind::If { otherwise, .. } = &r.kind {
                self.nodes(&otherwise.nodes, &otherwise.regions, holding);
            }
        }
    }
}

pub(super) fn root_diagnostic(severity: Severity, code: &str, message: String) -> Diagnostic {
    Diagnostic {
        severity,
        code: code.into(),
        message,
        scope: Scope::Root,
        node: None,
        port: None,
        port_label: None,
        hint: None,
        fix: None,
        download: None,
        id: None,
    }
}

pub(super) fn engine_gone() -> CoreError {
    other("the engine is shutting down")
}

impl LocalEngine {
    pub(super) fn source_graph(&self, src: &GraphSource) -> Result<Source> {
        let saved = |mut graph: GraphDoc, dir: Option<PathBuf>| {
            let migrated = migrate_document(&mut graph, &*self.nodes);
            self.fill_open_slots(&mut graph);
            let reads = self.reach(&graph.id, dir.as_deref());
            Source {
                graph,
                dir,
                migrated,
                reads,
            }
        };
        match src {
            GraphSource::Doc { doc } => {
                let reads = self.reach_of(doc);
                self.with_session(doc, |s| Source {
                    graph: (*s.snapshot()).clone(),
                    dir: s.path().and_then(|p| p.parent()).map(PathBuf::from),
                    migrated: Vec::new(),
                    reads,
                })
                .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })
            }
            GraphSource::Graph { graph, dir } => {
                // Read from a file in that folder by who asks: that is opening it.
                if let Some(dir) = dir {
                    self.arrived_from(graph, &dir.join(crate::BUNDLE_DOC));
                }
                Ok(saved(graph.clone(), dir.clone()))
            }
            GraphSource::Recipe { slug } => {
                let (graph, path) = self.recipe_graph(slug)?;
                Ok(saved(graph, path.parent().map(PathBuf::from)))
            }
        }
    }

    /// The graph of a request. A file the user names on the command line reads what it names: that is the leave.
    fn source_of(&self, req: &RunRequest) -> Result<Source> {
        let mut source = self.source_graph(&req.source)?;
        if req.origin == Origin::Cli && matches!(req.source, GraphSource::Graph { .. }) {
            source.reads = None;
        }
        Ok(source)
    }

    /// `ahead`: how many runs of a batch come before it that have not been compiled.
    pub(super) fn compile_plan(
        &self,
        input: &CompileInput,
        seeds: &JsonSeedState,
        ahead: u32,
    ) -> (std::result::Result<Plan, Diagnostics>, AssetReport) {
        let found = self.examine_plan(input, seeds, ahead);
        (found.plan, found.assets)
    }

    /// [`Self::compile_plan`], and what the run would do.
    pub(super) fn examine_plan(
        &self,
        input: &CompileInput,
        seeds: &JsonSeedState,
        ahead: u32,
    ) -> Examined {
        let files = (self.file_hashes.at(input.input_dir.clone())).reading(input.reads.clone());
        let banks = BankSource::new(self.config.wildcard_folders())
            .with_document(&input.graph.banks)
            .with_input_dir(input.input_dir.clone())
            .reading(input.reads.clone());
        let folder = StdFolder::new(banks);
        let (hashes, envs) = (self.runtime.impl_hashes(), self.runtime.environments());
        let opts = CompileOptions {
            targets: input.targets.clone(),
            inputs: input.inputs.clone(),
            set: input.set.clone(),
            seeds,
            // Every run that is queued compiles with 0: the engine commits a job's increment seeds the moment it has
            // compiled it, so the next job of the batch already starts one past them. (A batch compiled all at
            // once would pass the index instead.)
            run_index: ahead,
            models: &*self.resolver,
            files: &files,
            folder: &folder,
            impl_hashes: &hashes,
            environments: &envs,
        };
        let assets = super::assets::Source(self.asset_library().clone());
        let mut found = examine(&input.graph, &*self.nodes, &opts, &assets);
        // A bank file that differs from the one the document was saved with does not stop a run.
        let changed = folder
            .banks()
            .take_warnings()
            .into_iter()
            .map(|message| root_diagnostic(Severity::Warning, "bank.hash_changed", message))
            .chain(input.migrated.iter().map(Migrated::diagnostic));
        match &mut found.plan {
            Ok(plan) => plan.diagnostics.0.extend(changed),
            Err(diagnostics) => diagnostics.0.extend(changed),
        }
        found
    }

    /// What the names of assets in this graph become in a run: for each prompt the text and the numbered files the model
    /// gets, what is left out and why. Nothing is queued, and the report is there too when the run would be refused.
    pub(super) async fn report_assets(&self, req: &RunRequest) -> Result<AssetReport> {
        let source = self.source_of(req)?;
        let input = Arc::new(self.compile_input(source, &RunRequestParts::of(req))?);
        Ok(self.compile_waiting(input, None, 0).await?.1)
    }

    /// What a run of these targets (no overrides) would be refused with, or the warnings its plan carries, and what it
    /// would do: the pre-flight `validate` and `check` share with `run`.
    pub(super) async fn preflight(&self, source: Source, targets: &RunTargets) -> Result<Examined> {
        let input = self.compile_input(source, &RunRequestParts::plain(targets))?;
        let me = self.me.upgrade().ok_or_else(engine_gone)?;
        tokio::task::spawn_blocking(move || me.examine_plan(&input, &me.seeds, 0))
            .await
            .map_err(|e| other(format!("compiler panicked: {e}")))
    }

    /// Checks a graph the way a run would (compile with the current seed state) without queueing it.
    pub async fn dry_compile(&self, req: &RunRequest) -> Result<Plan> {
        let source = self.source_of(req)?;
        let input = Arc::new(self.compile_input(source, &RunRequestParts::of(req))?);
        self.compile_blocking(input, None).await
    }

    /// Compiles with the seed state as it is now, or with the seeds of an earlier run.
    pub(super) async fn compile_blocking(
        &self,
        input: Arc<CompileInput>,
        seeds: Option<Arc<JsonSeedState>>,
    ) -> Result<Plan> {
        self.compile_ahead(input, seeds, 0).await
    }

    /// [`Self::compile_blocking`] of a run with so many others before it that have not been compiled.
    pub(super) async fn compile_ahead(
        &self,
        input: Arc<CompileInput>,
        seeds: Option<Arc<JsonSeedState>>,
        ahead: u32,
    ) -> Result<Plan> {
        let (plan, _) = self.compile_waiting(input, seeds, ahead).await?;
        plan.map_err(|diagnostics| CoreError::Invalid { diagnostics })
    }

    async fn compile_waiting(
        &self,
        input: Arc<CompileInput>,
        seeds: Option<Arc<JsonSeedState>>,
        ahead: u32,
    ) -> Result<(std::result::Result<Plan, Diagnostics>, AssetReport)> {
        let me = self.me.upgrade().ok_or_else(engine_gone)?;
        tokio::task::spawn_blocking(move || {
            me.compile_plan(&input, seeds.as_deref().unwrap_or(&me.seeds), ahead)
        })
        .await
        .map_err(|e| other(format!("compiler panicked: {e}")))
    }

    /// The request a run was kept with (`again`), its graph brought up to date.
    pub(super) fn kept_input(
        &self,
        graph: GraphDoc,
        inputs: BTreeMap<PortName, serde_json::Value>,
        set: Vec<(String, serde_json::Value)>,
        targets: &RunTargets,
        input_dir: PathBuf,
    ) -> Result<CompileInput> {
        let mut source = self.source_graph(&GraphSource::graph(graph))?;
        source.reads = self.reach(&source.graph.id, Some(&input_dir));
        source.dir = Some(input_dir);
        let parts = RunRequestParts {
            inputs,
            set,
            targets: targets_of(targets),
            inner: Vec::new(),
        };
        self.compile_input(source, &parts)
    }

    pub(super) fn compile_input(
        &self,
        source: Source,
        parts: &RunRequestParts,
    ) -> Result<CompileInput> {
        let Source {
            mut graph,
            dir,
            migrated,
            reads,
        } = source;
        let mut set = parts
            .set
            .iter()
            .map(|(target, value)| {
                let port: InPortRef = target
                    .parse()
                    .map_err(|e| other(format!("--set {target}: {e} (write node:port)")))?;
                Ok((current_input(&graph, &*self.nodes, &port), value.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut inputs = parts.inputs.clone();
        raise_given(&graph, &migrated, &mut inputs, &mut set);
        graft_registry::fill_open_values(
            &graph,
            &mut set,
            &self.models.list(&graft_registry::ModelQuery::default()),
        );
        // A name in a value given for this run means what it does in the library now.
        // The field of an Asset node holds the name alone.
        let top = set.iter().map(|(to, value)| (&Scope::Root, to, value));
        let inner = (parts.inner.iter()).map(|g| (&g.scope, &g.to, &g.value));
        let chosen: Vec<serde_json::Value> = (top.chain(inner))
            .filter(|(_, to, _)| to.port.as_str() == NODE_NAME)
            .filter(|(scope, to, _)| {
                (graph.node(scope, &to.node)).is_some_and(|n| is_asset_node(&n.ty))
            })
            .filter_map(|(_, _, value)| value.as_str())
            .map(|name| format!("@{}", name.trim().trim_start_matches('@')).into())
            .collect();
        let values = (inputs.values().chain(&chosen)).chain(set.iter().map(|(_, value)| value));
        let values = values.chain(parts.inner.iter().map(|g| &g.value));
        self.with_binder(|names, find| graph.bind_for_run(values, names, find));
        for Given { scope, to, value } in &parts.inner {
            if let Some(node) = graph.node_mut(scope, &to.node) {
                let value = value.clone();
                node.inputs.insert(to.port.clone(), Input::Const { value });
            }
        }
        if !parts.inner.is_empty() {
            self.fill_open_slots(&mut graph);
        }
        let input_dir = dir.unwrap_or_else(|| self.config.data_dir.join("inputs"));
        // A file given for this run was chosen by who asks for it.
        let given = (parts.inputs.values())
            .chain(parts.set.iter().map(|(_, value)| value))
            .chain(parts.inner.iter().map(|g| &g.value));
        let reads = reads.map(|reach| {
            let paths = given.flat_map(|value| super::elsewhere::named(value, &input_dir));
            Arc::new(Reach::clone(&reach).with(paths))
        });
        Ok(CompileInput {
            graph,
            migrated,
            inputs,
            set,
            targets: parts.targets.clone(),
            input_dir,
            reads,
        })
    }

    pub(crate) async fn run_jobs(&self, req: RunRequest) -> Result<Vec<JobId>> {
        let sets = sets_of(&req)?;
        let ports = previews::ports(&req.targets)?;
        let source = self.source_of(&req)?;
        // The queue names a job the same way wherever it starts: the graph's title, else its document's file name.
        let doc_path = match &req.source {
            GraphSource::Doc { doc } => crate::util::lock(&self.docs)
                .docs
                .get(doc)
                .and_then(|e| e.session.path().cloned()),
            _ => None,
        };
        let title = graft_types::docfile::run_title(&source.graph.meta.title, doc_path.as_deref());
        let mut parts = RunRequestParts::of(&req);
        if !ports.is_empty() {
            parts.targets = plain_targets(&req.targets);
        }
        let others = !req.values.is_none();
        let shares = sets.len() > 1 && req.values.seed == SetSeed::Same;
        let mut previews = None;
        let (mut inputs, mut plans, mut fixed) = (Vec::new(), Vec::new(), Vec::new());
        for (n, set) in (1..).zip(&sets) {
            let one = self.plan_run(&source, &parts, set, &ports, &mut previews, &req);
            let (input, plan) = one.await.map_err(|e| match others {
                true => in_set(n, e),
                false => e,
            })?;
            fixed.push(match shares {
                true => self.fixed_seeds(&input, &plan).await?,
                false => BTreeSet::new(),
            });
            inputs.push(input);
            plans.push(plan);
        }
        let consent = RunConsent {
            origin: req.origin.clone(),
            grants: req.approvals.clone(),
        };
        // The sets differ in values only: what one must not do holds for all.
        let holding = self.holding(&inputs[0], req.hold).await?;
        let total = sets.len() * req.count as usize;
        self.ask_to_start(&consent, total, &title).await?;
        let dir = inputs[0].input_dir.clone();
        self.approve_plans(&plans, &dir, &consent, &holding).await?;
        let outlines = plans.iter().map(|plan| Arc::new(RunOutline::of(plan)));
        let outlines: Vec<Arc<RunOutline>> = outlines.collect();
        drop(plans);
        let doc = match &req.source {
            GraphSource::Doc { doc } => Some(doc.0.clone()),
            _ => None,
        };
        let place = RunPlace {
            title: title.clone(),
            path: doc_path,
            graph: inputs[0].graph.id.clone(),
        };
        let previews = previews.map(|p| p.list()).unwrap_or_default();
        let each = inputs.into_iter().zip(sets).zip(outlines);
        let requests = each.map(|((input, values), outline)| {
            let files = self.files_of(&input);
            let title = title.clone();
            let mut request = Request::new(input, consent.clone(), title, req.priority, req.cache);
            (request.doc, request.files) = (doc.clone(), files);
            (request.place, request.holding) = (place.clone(), holding.clone());
            (request.values, request.previews) = (values, previews.clone());
            request.outline = Some(outline);
            Arc::new(request)
        });
        let requests: Vec<Arc<Request>> = requests.collect();
        // The runs of a round one after the other: what stands before the changed values is made once.
        let mut runs: Vec<Queued> = (0..req.count)
            .flat_map(|_| requests.iter().cloned().map(Queued::new))
            .collect();
        if others {
            let draws = Draw::all(&req.values, fixed, req.count);
            for (run, draw) in runs.iter_mut().zip(draws) {
                run.draw = Some(draw);
            }
        }
        if req.origin != Origin::Cli {
            self.publish_trust().saved(&requests[0].input.graph);
        }
        Ok(self.enqueue_batch(runs))
    }

    /// One run with this set of values, ready to be queued, and its plan. `previews`: what shows the ports that are
    /// targets, once a set before it found out.
    async fn plan_run(
        &self,
        source: &Source,
        parts: &RunRequestParts,
        set: &crate::ValueSet,
        ports: &[&str],
        previews: &mut Option<Previews>,
        req: &RunRequest,
    ) -> Result<(Arc<CompileInput>, Plan)> {
        let mut parts = parts.clone();
        for given in self.places(&source.graph, set)? {
            match given.scope.is_root() {
                true => parts.set.push((given.to.to_string(), given.value)),
                false => parts.inner.push(given),
            }
        }
        let mut input = self.compile_input(source.clone(), &parts)?;
        if !ports.is_empty() {
            let found = match previews.take() {
                Some(found) => found,
                None => self.previews(&input, ports).await?,
            };
            found.add_to(&mut input);
            *previews = Some(found);
        }
        let mut input = Arc::new(input);
        let mut plan = self.compile_blocking(input.clone(), None).await?;
        if matches!(parts.targets, Targets::Interface) {
            // The interface outputs are written by nodes added for them; the run targets those.
            let (graph, targets) =
                super::iface::sinks(&input.graph, &plan, &self.nodes.get(), req.hold.files)
                    .map_err(other)?;
            input = Arc::new(CompileInput {
                graph,
                targets: Targets::Nodes(targets),
                ..(*input).clone()
            });
            plan = self.compile_blocking(input.clone(), None).await?;
        }
        Ok((input, plan))
    }

    /// What a run of this input with this `hold` must not do: looks through the code of the plugins it uses that are not
    /// part of Graft.
    pub(super) async fn holding(
        &self,
        input: &CompileInput,
        hold: graft_graph::Hold,
    ) -> Result<Holding> {
        if hold.is_none() {
            return Ok(Holding::default());
        }
        let asked = match &input.targets {
            Targets::Nodes(paths) => paths.iter().map(|p| p.0.clone()).collect(),
            _ => BTreeSet::new(),
        };
        let used = super::requires::used_plugins(&input.graph);
        let nodes = self.nodes.get();
        tokio::task::spawn_blocking(move || {
            let packs = crate::builtin_pack_roots();
            let is_own = |root: Option<&PathBuf>| match root {
                // Compiled into Graft.
                None => true,
                Some(root) => packs.iter().any(|p| inside(root, p)),
            };
            let mut holding = Holding {
                hold,
                asked,
                ..Holding::default()
            };
            for plugin in nodes.plugins() {
                let name = &plugin.manifest.name;
                if is_own(plugin.root.as_ref()) {
                    holding.own.insert(name.clone());
                } else if hold.requests && used.contains(name.as_str()) {
                    // What it requires runs as its code too.
                    let needs = plugin.manifest.requires.keys();
                    let needed = needs.filter_map(|n| nodes.plugin(&PluginName::new(n)));
                    let roots = std::iter::once(plugin).chain(needed);
                    let mut theirs = roots
                        .filter_map(|p| p.root.as_ref())
                        .filter(|root| !is_own(Some(root)));
                    if let Some(why) = theirs.find_map(|r| crate::plugin_caps::may_reach(r)) {
                        holding.reach.insert(name.clone(), why);
                    }
                }
            }
            holding
        })
        .await
        .map_err(|e| other(format!("the plugins could not be looked at: {e}")))
    }

    /// What a run of this plan would do and what it would hold: the path part of a check.
    pub async fn run_path(&self, req: &RunRequest, plan: &Plan) -> Result<graft_graph::RunPath> {
        let source = self.source_of(req)?;
        let input = self.compile_input(source, &RunRequestParts::of(req))?;
        let holding = self.holding(&input, req.hold).await?;
        Ok(graft_engine::holding::path(plan, &holding))
    }

    /// Queues these runs. Several are one batch: every client (the app's Queue, MCP's event stream) can group it.
    pub(super) fn enqueue_batch(&self, runs: Vec<Queued>) -> Vec<JobId> {
        let total = runs.len() as u32;
        let first = JobId::fresh();
        let batch = |index| {
            (total > 1).then(|| graft_engine::JobBatch {
                first: first.clone(),
                index,
                total,
            })
        };
        let runs = runs.into_iter().zip(1..).map(|(run, index)| {
            let job = match index {
                1 => first.clone(),
                _ => JobId::fresh(),
            };
            let run = Queued {
                batch: batch(index),
                ..run
            };
            (job, run)
        });
        let runs: Vec<(JobId, Queued)> = runs.collect();
        self.keep_open(&runs);
        let ids = runs.iter().map(|(job, _)| job.clone()).collect();
        for (job, run) in runs {
            self.enqueue_run(job, run);
        }
        ids
    }

    /// Queues one run and remembers what it was made of (`again`).
    pub(super) fn enqueue_run(&self, job: JobId, run: Queued) {
        let request = run.request.clone();
        let (batch, seeds, draw) = (run.batch.clone(), run.seeds.clone(), run.draw.clone());
        crate::util::lock(&self.consents).insert(job.clone(), request.consent.clone());
        crate::util::lock(&self.runs).insert(job.clone(), run);
        let (weak, input) = (self.me.clone(), request.input.clone());
        let id = job.clone();
        let held = !request.holding.is_none();
        // No run that holds something or has values of its own commits its seeds, so its place says how far they are.
        let ahead = match (&draw, &batch) {
            (Some(draw), _) => draw.ahead,
            (None, Some(b)) if held => b.index - 1,
            _ => 0,
        };
        let previews = request.previews.clone();
        let compile_for_job = Box::new(move || match weak.upgrade() {
            Some(engine) => {
                let drawn = match &seeds {
                    Some(_) => None,
                    None => draw.as_ref().and_then(Draw::given),
                };
                let given = seeds.as_deref().or(drawn.as_ref());
                let (mut plan, assets) =
                    engine.compile_plan(&input, given.unwrap_or(&engine.seeds), ahead);
                if let Ok(plan) = &mut plan {
                    take_out(&mut plan.resolved, &previews);
                    if let Some(draw) = &draw {
                        draw.keep(plan);
                        plan.seeds_given = true;
                    }
                }
                if plan.is_ok() && !held {
                    engine.assets_used(&assets.used());
                }
                // From now on the run has its seeds, whether it is cancelled or fails.
                if let Ok(plan) = &plan
                    && !plan.seeds.is_empty()
                    && let Some(run) = crate::util::lock(&engine.runs).get_mut(&id)
                {
                    let seeds = Arc::new(JsonSeedState::of_run(plan.seeds.clone()));
                    engine.journal.seeds(&id, plain_seeds(&seeds));
                    run.seeds = Some(seeds);
                }
                plan
            }
            None => Err(Diagnostics(vec![root_diagnostic(
                Severity::Error,
                "engine.stopped",
                "the engine shut down before the job started".into(),
            )])),
        });
        let spec = JobSpec {
            job,
            title: request.title.clone(),
            compile: compile_for_job,
            priority: request.priority,
            cache: request.cache,
            input_dir: Some(request.input.input_dir.clone()),
            outputs_dir: crate::project::outputs_dir(&request.input.input_dir),
            batch,
            doc: request.doc.clone(),
            files: request.files.clone(),
            holding: request.holding.clone(),
            by: agent(&request.consent.origin),
            values: request.values.clone(),
            shown: (request.previews.iter())
                .map(|p| (p.path.clone(), (p.node.clone(), p.port.clone())))
                .collect(),
        };
        self.runtime.enqueue_as(spec, request.outline.clone());
    }

    /// The temporary files the runs of this input read: they stay while one of them waits.
    pub(super) fn files_of(&self, input: &CompileInput) -> Vec<std::path::PathBuf> {
        let json = |v: Result<serde_json::Value, serde_json::Error>| v.unwrap_or_default();
        let set: Vec<_> = input.set.iter().map(|(_, value)| value).collect();
        self.temporary_files(&[
            &json(serde_json::to_value(&input.graph)),
            &json(serde_json::to_value(&input.inputs)),
            &json(serde_json::to_value(set)),
        ])
    }

    /// A caller stops a run waiting here by dropping the future of [`EngineApi::run`](crate::EngineApi::run): nothing
    /// was queued yet, and the question is taken back.
    ///
    /// Asks for what the plan needs. Side-effect nodes run on your own runs (the app, your command
    /// line); a run an agent asked for over MCP (or any other origin) asks first, which the agents row
    /// of Preferences > Agents and Approvals answers. Environment builds ask on every origin; an approved build
    /// may download. Model files, pickle formats included, need no approval.
    ///
    /// A run that holds something asks for no build: an environment that is not there is an error that names it.
    pub(super) async fn approve_plan(
        &self,
        plan: &Plan,
        dir: &Path,
        consent: &RunConsent,
        holding: &Holding,
    ) -> Result<()> {
        self.approve_plans(std::slice::from_ref(plan), dir, consent, holding)
            .await
    }

    /// [`Self::approve_plan`] of several runs: what more than one of them needs is asked once.
    pub(super) async fn approve_plans(
        &self,
        plans: &[Plan],
        dir: &Path,
        consent: &RunConsent,
        holding: &Holding,
    ) -> Result<()> {
        let of = plans.iter().map(|plan| (plan, dir, holding));
        self.approve_facts(Facts::of(of), consent, holding.is_none())
            .await
    }

    /// The same for runs that do not all hold the same.
    pub(super) async fn approve_each(
        &self,
        plans: Vec<(Plan, PathBuf, Holding)>,
        consent: &RunConsent,
    ) -> Result<()> {
        let (held, free): (Vec<_>, Vec<_>) =
            (plans.into_iter()).partition(|(_, _, holding)| !holding.is_none());
        for (plans, free) in [(held, false), (free, true)] {
            let of = (plans.iter()).map(|(plan, dir, holding)| (plan, dir.as_path(), holding));
            self.approve_facts(Facts::of(of), consent, free).await?;
        }
        Ok(())
    }

    /// Where the nodes of this type send to in these workflows, the files and assets that go along with their full paths,
    /// and whether only the run knows one of the addresses.
    /// (as it does for a node that sends over the network and names no site).
    fn goes_out(
        &self,
        ty: &str,
        effect: &str,
        graphs: &[(&GraphDoc, &Path)],
    ) -> (Vec<String>, Vec<String>, bool) {
        let vars = self.variables();
        let plain = |name: &str| vars.get(name).ok().flatten().and_then(|v| v.value);
        let specs = self.specs();
        let reads = |node: &graft_graph::Node, port: &PortName| {
            let spec = specs.spec(&node.ty);
            spec.is_some_and(|spec| graft_types::reach::reads_path(&spec, port))
        };
        let (mut sites, mut files, mut at_run) = (BTreeSet::new(), BTreeSet::new(), false);
        for (graph, dir) in graphs {
            let (found, named) = crate::sends::of_type(graph, ty, &plain, &reads);
            for (key, label) in found {
                at_run |= key.starts_with(crate::sends::COMPUTED)
                    || label.starts_with(crate::sends::IN_VARIABLE);
                sites.insert(label);
            }
            files.extend(named.into_iter().map(|path| match path.starts_with('@') {
                true => path,
                false => {
                    let file = FileRef { path, sha256: None };
                    file.resolve_in(dir).to_string_lossy().into_owned()
                }
            }));
        }
        at_run |= sites.is_empty() && effect == "network";
        let list = |all: BTreeSet<String>| all.into_iter().collect();
        (list(sites), list(files), at_run)
    }

    /// `free`: the runs hold nothing.
    async fn approve_facts(
        &self,
        facts: Facts<'_>,
        consent: &RunConsent,
        free: bool,
    ) -> Result<()> {
        if !matches!(
            consent.origin,
            graft_graph::Origin::Ui | graft_graph::Origin::Cli
        ) {
            for (ty, (kind, requires)) in &facts.effects {
                if *requires {
                    let (sites, files, at_run) = self.goes_out(ty, kind, &facts.graphs);
                    let mut summary =
                        format!("{ty} has a side effect ({kind}) and this run performs it");
                    if !sites.is_empty() {
                        summary += &format!(". It goes to {}", sites.join(", "));
                    }
                    let asked = ApprovalKind::SideEffect {
                        node: ty.clone(),
                        effect: kind.clone(),
                        sites,
                        files,
                        at_run,
                    };
                    self.ask(consent, asked, summary).await?;
                }
            }
        }
        for env in &facts.envs {
            let id = EnvId(env.clone());
            let Some(mut info) = self.runtime.workers.envs.info(&id) else {
                continue;
            };
            // The crash-loop guard stops automatic restarts; the user's next run starts the worker again.
            if info.state == EnvState::Disabled {
                tracing::info!(
                    "environment {env} was stopped after repeated crashes; this run starts it again"
                );
                self.runtime.workers.enable(&id);
                let Some(now) = self.runtime.workers.envs.info(&id) else {
                    continue;
                };
                info = now;
            }
            let settled = |state: &EnvState| matches!(state, EnvState::Ready | EnvState::Syncing);
            if !free && !settled(&info.state) {
                return Err(other(format!(
                    "The Python environment {env} (for {}) is not set up, and a run that holds requests or files sets up nothing. prepare_workflow sets it up",
                    info.plugins
                        .iter()
                        .map(|p| p.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
            // No question for what Graft can put right itself: its own files went missing under it.
            if !settled(&info.state)
                && self.mend().await
                && let Some(now) = self.runtime.workers.envs.info(&id)
            {
                info = now;
            }
            match info.state {
                EnvState::Ready | EnvState::Syncing | EnvState::Disabled => {}
                _ => {
                    // What it will really fetch: what uv's cache or the environment holds is not downloaded again.
                    let plan = (self.runtime.workers.envs)
                        .setup_plan(false, Some(std::slice::from_ref(&id)))
                        .await;
                    let mut summary = format!(
                        "Environment {env} must be built or updated ({})",
                        plan.download_label()
                    );
                    if let Some(question) = self.runtime.workers.envs.on_demand_question(&id) {
                        summary = format!("{summary}. {question}");
                    }
                    self.ask(
                        consent,
                        ApprovalKind::SyncEnvironment { env: env.clone() },
                        summary,
                    )
                    .await?;
                    self.runtime.workers.envs.allow_downloads(&id);
                }
            }
        }
        Ok(())
    }

    async fn ask(&self, consent: &RunConsent, kind: ApprovalKind, summary: String) -> Result<()> {
        let details = serde_json::json!({ super::approve::WAITING_RUN: true });
        self.ask_with(consent, kind, summary, details).await
    }

    /// The question before an agent starts many runs or does something to runs of the user.
    pub(super) async fn ask_about_runs(
        &self,
        consent: &RunConsent,
        action: RunsQuestion,
        count: usize,
        workflow: &str,
        summary: String,
    ) -> Result<()> {
        let kind = ApprovalKind::Runs {
            action,
            count: count as u32,
            workflow: workflow.to_owned(),
        };
        match action {
            RunsQuestion::Start => self.ask(consent, kind, summary).await,
            _ => {
                let none = serde_json::Value::Null;
                self.ask_with(consent, kind, summary, none).await
            }
        }
    }

    async fn ask_with(
        &self,
        consent: &RunConsent,
        kind: ApprovalKind,
        summary: String,
        details: serde_json::Value,
    ) -> Result<()> {
        let req = ApprovalRequest {
            id: short_id('a'),
            kind,
            summary,
            details,
            origin: consent.origin.clone(),
        };
        match self
            .request_approval_with(req, Some(consent.clone()))
            .await?
        {
            crate::ApprovalDecision::Approved { .. } => Ok(()),
            crate::ApprovalDecision::Denied { reason } => Err(CoreError::Denied {
                reason: reason.unwrap_or_else(|| "denied".into()),
            }),
        }
    }

    /// Applies the one-click fix of a failed job (out of memory: a more conservative memory mode) to a
    /// document, as an edit from `origin`.
    pub async fn apply_failure_fix(
        &self,
        job: &JobId,
        doc: crate::DocId,
        origin: graft_graph::Origin,
    ) -> Result<Option<graft_graph::Applied>> {
        match self.runtime.failure_fix(job) {
            Some(tx) => self.edit(&doc, tx, None, origin).map(Some),
            None => Ok(None),
        }
    }
}

/// The parts of a `RunRequest` that shape the compile.
#[derive(Clone)]
pub(super) struct RunRequestParts {
    inputs: BTreeMap<PortName, serde_json::Value>,
    set: Vec<(String, serde_json::Value)>,
    targets: Targets,
    /// Values inside subgraphs.
    inner: Vec<Given>,
}

impl RunRequestParts {
    /// The workflow as it is.
    pub fn plain(targets: &RunTargets) -> Self {
        Self {
            inputs: BTreeMap::new(),
            set: Vec::new(),
            targets: targets_of(targets),
            inner: Vec::new(),
        }
    }

    fn of(req: &RunRequest) -> Self {
        Self {
            inputs: req.inputs.clone(),
            set: req.set.clone(),
            targets: targets_of(&req.targets),
            inner: Vec::new(),
        }
    }
}

/// The targets that are nodes, without the ports.
fn plain_targets(targets: &RunTargets) -> Targets {
    match targets {
        RunTargets::Nodes(all) => {
            let nodes = all.iter().filter(|t| !t.contains(':')).cloned();
            targets_of(&RunTargets::Nodes(nodes.collect()))
        }
        other => targets_of(other),
    }
}

/// The agent that asks; none: the user.
pub(super) fn agent(origin: &graft_graph::Origin) -> Option<String> {
    match origin {
        graft_graph::Origin::Mcp { client } => Some(client.clone()),
        _ => None,
    }
}

/// A port as a target stands for its node here: a check of such a run looks at what the value needs.
fn targets_of(targets: &RunTargets) -> Targets {
    match targets {
        RunTargets::AllOutputs => Targets::AllOutputs,
        RunTargets::Nodes(paths) => {
            let node = |p: &String| p.split(':').next().unwrap_or(p).to_owned();
            let paths = paths.iter().map(|p| graft_compile::NodePath(node(p)));
            Targets::Nodes(paths.collect())
        }
        RunTargets::Interface => Targets::Interface,
    }
}

/// Whether `root` is `folder` or in it, also when one of them is written through a link.
fn inside(root: &std::path::Path, folder: &std::path::Path) -> bool {
    let real = |p: &std::path::Path| p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    real(root).starts_with(real(folder))
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "held_tests.rs"]
mod held_tests;
