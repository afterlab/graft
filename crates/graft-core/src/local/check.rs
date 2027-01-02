//! What is known about a run before it is asked for: whether it can run, and whether several runs would differ.

use super::{
    LocalEngine,
    run::{RunRequestParts, Source, root_diagnostic},
};
use crate::{CheckReport, CheckRequest, CoreError, GraphSource, Result, RunTargets, util::other};
use graft_compile::{Examined, Plan, PlanInput, PlanNode, Region};
use graft_graph::{CheckLevel, Diagnostic, Diagnostics, GraphDoc, RunPath, Severity, level_of};
use graft_workers::{EnvId, EnvState};
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

/// See [`LocalEngine::check_run`].
#[derive(Clone, Debug)]
pub struct RunCheck {
    /// What a run would be refused with, or the warnings of its plan.
    pub diagnostics: Diagnostics,
    /// Whether the next run makes something else than this one. None: the workflow cannot run, or a node may give
    /// another result by itself (a web request).
    pub varies: Option<bool>,
    /// What the outputs may still take before the queue pauses for room.
    pub room: Option<u64>,
}

/// Two runs of one workflow, compared node by node.
struct Pair<'a> {
    one: &'a Plan,
    two: &'a Plan,
    known: HashMap<usize, Option<bool>>,
}

/// Something varies as soon as one part does; nothing does only when that is sure of every part.
fn any(parts: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let mut all = Some(false);
    for part in parts {
        match part {
            Some(true) => return part,
            None => all = None,
            Some(false) => {}
        }
    }
    all
}

impl Pair<'_> {
    fn node(&mut self, at: usize) -> Option<bool> {
        if let Some(known) = self.known.get(&at) {
            return *known;
        }
        let (a, b) = (&self.one.nodes[at], &self.two.nodes[at]);
        let varies = match (&a.key, &b.key) {
            (Some(a), Some(b)) => Some(a != b),
            _ => {
                let inputs = a.inputs.iter();
                let parts = inputs.map(|(port, input)| self.input(input, b.inputs.get(port)));
                let parts: Vec<Option<bool>> = parts.collect();
                // A node that only writes down what it is given adds nothing of its own; others may.
                let own = match a.spec.output_node && a.spec.effect.is_none() {
                    true => Some(false),
                    false => None,
                };
                any(parts.into_iter().chain([own]))
            }
        };
        self.known.insert(at, varies);
        varies
    }

    fn input(&mut self, one: &PlanInput, two: Option<&PlanInput>) -> Option<bool> {
        match (one, two) {
            (PlanInput::Link { node, .. }, _) => self.node(*node),
            (PlanInput::Lazy(one), Some(PlanInput::Lazy(two))) => self.input(one, Some(two)),
            (one, Some(two)) => Some(one != two),
            (_, None) => None,
        }
    }
}

fn varies(one: &Plan, two: &Plan) -> Option<bool> {
    // Only nodes an output reads are in a plan, so a seed that moves on is one that counts. (What it draws can be the
    // same twice by chance.)
    if one.seeds != two.seeds {
        return Some(true);
    }
    let same_shape = one.nodes.len() == two.nodes.len()
        && one
            .nodes
            .iter()
            .zip(&two.nodes)
            .all(|(a, b)| a.path == b.path);
    let ends = one.nodes.iter().enumerate();
    let ends: Vec<usize> = ends
        .filter(|(_, n)| n.spec.output_node || n.spec.effect.is_some())
        .map(|(at, _)| at)
        .collect();
    if !same_shape || ends.is_empty() {
        return None;
    }
    let mut pair = Pair {
        one,
        two,
        known: HashMap::new(),
    };
    any(ends.into_iter().map(|at| pair.node(at)))
}

impl LocalEngine {
    /// Checks a workflow the way Run does, without queueing anything, and compares two runs of it.
    pub async fn check_run(&self, source: &GraphSource) -> Result<RunCheck> {
        let parts = RunRequestParts::plain(&RunTargets::AllOutputs);
        let input = Arc::new(self.compile_input(self.source_graph(source)?, &parts)?);
        let me = self.me.upgrade().ok_or_else(super::run::engine_gone)?;
        let check = move || {
            let mut one = match me.compile_plan(&input, &me.seeds, 0).0 {
                Ok(plan) => plan,
                Err(diagnostics) => {
                    return RunCheck {
                        diagnostics,
                        varies: None,
                        room: None,
                    };
                }
            };
            let next = me.compile_plan(&input, &me.seeds, 1).0.ok();
            RunCheck {
                varies: next.and_then(|two| varies(&one, &two)),
                diagnostics: std::mem::take(&mut one.diagnostics),
                room: me.runtime.room(),
            }
        };
        tokio::task::spawn_blocking(check)
            .await
            .map_err(|e| -> CoreError { other(format!("compiler panicked: {e}")) })
    }
}

/// What was found in a workflow.
struct Found {
    problems: Diagnostics,
    /// Beside each problem: whether a run is refused for it.
    stops: Vec<bool>,
    /// What a run would do, when the check went as far.
    run: Option<Examined>,
}

impl LocalEngine {
    /// What the document itself shows: for an open one its session's check.
    pub(super) fn document_problems(
        &self,
        src: &GraphSource,
        source: &Source,
    ) -> Result<Diagnostics> {
        Ok(match src {
            GraphSource::Doc { doc } => self
                .with_session(doc, |s| s.validation())
                .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?(
            ),
            _ => self.new_session(source.graph.clone()).1.diagnostics,
        })
    }

    /// The second half of `validate`: `document` is what the document check found.
    pub(super) async fn problems(
        &self,
        source: Source,
        document: Diagnostics,
    ) -> Result<Diagnostics> {
        let all = self.find(source, document, &RunTargets::AllOutputs).await?;
        Ok(all.problems)
    }

    /// The problems of the document, of its files and of a run of these targets, each once.
    async fn find(
        &self,
        source: Source,
        document: Diagnostics,
        targets: &RunTargets,
    ) -> Result<Found> {
        let graph = source.graph.clone();
        let mut own = document.0;
        own.extend(self.file_diagnostics(&graph, source.dir.as_deref(), source.reads.as_deref()));
        let mut run = self.preflight(source, targets).await?;
        let compiled = match &mut run.plan {
            Ok(plan) => std::mem::take(&mut plan.diagnostics).0,
            Err(diagnostics) => std::mem::take(diagnostics).0,
        };
        // The run decides what counts: a branch it does not take stops nothing.
        for d in &mut own {
            if let Some(node) = &d.node
                && let Some(why) = run.left(&d.scope, node, d.port.as_ref()).map(str::to_owned)
            {
                d.not_now(&why);
            }
        }
        if !matches!(targets, RunTargets::AllOutputs) {
            own.iter_mut()
                .for_each(|d| outside(d, &graph, &run, &compiled));
        }
        let mut found = Found {
            problems: Diagnostics(Vec::with_capacity(own.len() + compiled.len())),
            stops: Vec::new(),
            run: Some(run),
        };
        let own = own.into_iter().map(|d| (d, false));
        let compiled = compiled.into_iter().map(|d| {
            let stops = d.severity == Severity::Error;
            (d, stops)
        });
        for (d, stops) in own.chain(compiled) {
            let all = &mut found.problems.0;
            match all.iter().position(|k| same_problem(k, &d)) {
                Some(at) => {
                    let kept = &mut all[at];
                    kept.severity = kept.severity.max(d.severity);
                    kept.hint = kept.hint.take().or(d.hint);
                    found.stops[at] |= stops;
                }
                None => {
                    all.push(d);
                    found.stops.push(stops);
                }
            }
        }
        found.problems.label_ports(&graph, &*self.specs());
        found.problems.give_ids(&graph);
        Ok(found)
    }

    /// See [`EngineApi::check`](crate::EngineApi::check).
    pub(super) async fn check_by_level(&self, req: CheckRequest) -> Result<CheckReport> {
        let level = req.level.unwrap_or(CheckLevel::Resource);
        let source = self.source_graph(&req.source)?;
        let graph = source.graph.clone();
        let document = self.document_problems(&req.source, &source)?;
        let mut found = match level {
            CheckLevel::Structural => Found {
                stops: vec![false; document.0.len()],
                problems: document,
                run: None,
            },
            _ => self.find(source, document, &req.targets).await?,
        };
        if level == CheckLevel::Resource
            && let Some(run) = &found.run
        {
            let missing = self.not_ready(&run.environments);
            found.stops.extend(missing.iter().map(|_| false));
            found.problems.0.extend(missing);
            found.problems.give_ids(&graph);
        }
        // What stops the run belongs to what the run would do, a missing model too.
        let listed = |code: &str, stops: bool| {
            level_of(code) <= level || (stops && level == CheckLevel::Execution)
        };
        let all = found.problems.0.into_iter().zip(found.stops);
        let all: Vec<(Diagnostic, bool)> =
            all.filter(|(d, stops)| listed(&d.code, *stops)).collect();
        let stopping = all.iter().filter(|(_, stops)| *stops);
        let missing = stopping.filter_map(|(d, _)| d.id.clone()).collect();
        let run = found.run.filter(|_| level >= CheckLevel::Execution);
        let (path, unproven) = match run {
            Some(mut run) => {
                let mut path = RunPath {
                    missing,
                    ..RunPath::default()
                };
                if !req.hold.is_none() {
                    let (nodes, regions) = match &run.plan {
                        Ok(plan) => (&plan.nodes, &plan.regions),
                        Err(_) => (&run.stopped.nodes, &run.stopped.regions),
                    };
                    let held = self.held_path(&req, nodes, regions).await?;
                    // What was worked out beforehand did nothing that could be held.
                    run.runs.truncate(run.worked_out);
                    run.runs.extend(held.runs);
                    run.not_run.extend(held.not_run);
                    path.held = held.held;
                }
                (path.runs, path.not_run) = (run.runs, run.not_run);
                (Some(path), run.unproven)
            }
            None => (None, Vec::new()),
        };
        Ok(CheckReport {
            problems: Diagnostics(all.into_iter().map(|(d, _)| d).collect()),
            path,
            unproven,
        })
    }

    /// What a run that holds something does not do of these nodes, and what then does not run either.
    async fn held_path(
        &self,
        req: &CheckRequest,
        nodes: &[PlanNode],
        regions: &[Region],
    ) -> Result<RunPath> {
        let source = self.source_graph(&req.source)?;
        let input = self.compile_input(source, &RunRequestParts::plain(&req.targets))?;
        let holding = self.holding(&input, req.hold).await?;
        Ok(graft_engine::holding::path_of(nodes, regions, &holding))
    }

    /// What this PC still lacks for a run although the workflow is right: Python parts that are not set up, and room for
    /// the results. Neither refuses a run.
    fn not_ready(&self, environments: &BTreeSet<String>) -> Vec<Diagnostic> {
        let envs = &self.runtime.workers.envs;
        let mut out = Vec::new();
        for env in environments {
            let Some(info) = envs.info(&EnvId(env.clone())) else {
                continue;
            };
            if !matches!(info.state, EnvState::Ready | EnvState::Syncing) {
                let group = &info.group;
                out.push(root_diagnostic(
                    Severity::Warning,
                    "python.not_ready",
                    format!(
                        "the Python part {group:?} is not set up: the first run sets it up, which may ask the user and download packages"
                    ),
                ));
            }
        }
        if self.runtime.room() == Some(0) {
            out.push(root_diagnostic(
                Severity::Warning,
                "disk.full",
                "the disk of the outputs has no room left: the queue pauses until there is some"
                    .into(),
            ));
        }
        out
    }
}

/// An error of the document at a place that a run of some targets does not reach is none of that run.
fn outside(d: &mut Diagnostic, graph: &GraphDoc, run: &Examined, compiled: &[Diagnostic]) {
    let reached = match &d.node {
        Some(node) => {
            let told = |c: &Diagnostic| c.scope == d.scope && c.node == d.node;
            run.takes(&d.scope, node) || compiled.iter().any(told)
        }
        // The interface, or a subgraph as a whole.
        None => {
            d.scope.is_root()
                || (graph.scope_nodes(&d.scope).into_iter())
                    .flat_map(|nodes| nodes.keys())
                    .any(|n| run.takes(&d.scope, n))
        }
    };
    if !reached {
        d.not_now("these targets do not need it");
    }
}

/// Whether the document check and the compile found the same problem: same code and place. The compile
/// reports a node inlined from a plugin's subgraph node (`FaceDetailer`) on the calling node without
/// a port, its message naming the inner node: it repeats the document check's line for that port.
fn same_problem(a: &Diagnostic, b: &Diagnostic) -> bool {
    if (&a.code, &a.scope, &a.node) != (&b.code, &b.scope, &b.node) {
        return false;
    }
    match (&a.port, &b.port) {
        (Some(p), Some(q)) => p == q,
        (None, Some(_)) => a.message.contains(&b.message),
        (Some(_), None) => b.message.contains(&a.message),
        (None, None) => a.message.contains(&b.message) || b.message.contains(&a.message),
    }
}

#[cfg(test)]
#[path = "check_tests.rs"]
mod tests;
