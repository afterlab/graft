//! Runs with other values (`RunRequest.values`): each set is written into the run's own copy of the workflow, so the
//! document, its history and its seeds stay as they are. All sets are checked before the first is queued.

use super::{LocalEngine, run::CompileInput};
use crate::{
    CoreError, MANY_RUNS, MAX_RUN_COUNT, MOST_SETS, Result, RunConsent, RunRequest, RunsQuestion,
    SetSeed, ValueSet, ValueSets,
    util::{lock, other},
};
use graft_compile::{JsonSeedState, NodePath, Plan};
use graft_graph::{GraphDoc, Origin, Scope, current_input, node_spec};
use graft_types::{InPortRef, NodeId, NodeTypeRef, PortName, SubgraphId};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

/// One value of a set, where it goes.
#[derive(Clone)]
pub(super) struct Given {
    pub scope: Scope,
    pub to: InPortRef,
    pub value: Value,
}

/// The seeds of one run that shares them with the other sets of its round.
#[derive(Clone)]
pub(super) struct Draw {
    /// Those drawn so far in this round: the first run that needs one draws it.
    round: Arc<Mutex<BTreeMap<NodePath, u64>>>,
    /// Those this set leaves no choice about.
    fixed: Arc<BTreeSet<NodePath>>,
    /// How many rounds come before it: increment seeds are not moved on by these runs.
    pub ahead: u32,
}

impl Draw {
    /// The draws of `sets` in each of `count` rounds, in the order they run.
    pub fn all(values: &ValueSets, fixed: Vec<BTreeSet<NodePath>>, count: u32) -> Vec<Draw> {
        let fixed: Vec<Arc<BTreeSet<NodePath>>> = fixed.into_iter().map(Arc::new).collect();
        let mut all = Vec::new();
        for round in 0..count {
            let shared: Arc<Mutex<BTreeMap<NodePath, u64>>> = Arc::default();
            for fixed in &fixed {
                let (round, ahead) = match values.seed {
                    SetSeed::Same => (shared.clone(), round),
                    SetSeed::Each => (Arc::default(), all.len() as u32),
                };
                all.push(Draw {
                    round,
                    fixed: fixed.clone(),
                    ahead,
                });
            }
        }
        all
    }

    /// What the runs before it in this round drew; none for the first.
    pub fn given(&self) -> Option<JsonSeedState> {
        let drawn = lock(&self.round).clone().into_iter();
        let given: BTreeMap<_, _> = drawn
            .filter(|(path, _)| !self.fixed.contains(path))
            .collect();
        (!given.is_empty()).then(|| JsonSeedState::of_run(given))
    }

    pub fn keep(&self, plan: &Plan) {
        let mut round = lock(&self.round);
        for (path, seed) in &plan.seeds {
            if !self.fixed.contains(path) {
                round.entry(path.clone()).or_insert(*seed);
            }
        }
    }
}

/// The sets a request runs; one without values when it has none.
pub(super) fn sets_of(req: &RunRequest) -> Result<Vec<ValueSet>> {
    if !(1..=MAX_RUN_COUNT).contains(&req.count) {
        return Err(other(format!(
            "count {} is outside 1 to {MAX_RUN_COUNT}",
            req.count
        )));
    }
    let sets = &req.values.sets;
    if sets.len() > MOST_SETS {
        return Err(other(format!(
            "{} sets, and one call runs {MOST_SETS} at most",
            sets.len()
        )));
    }
    let runs = sets.len() as u64 * u64::from(req.count);
    if runs > u64::from(MAX_RUN_COUNT) {
        return Err(other(format!(
            "{} sets, {} times each, are {runs} runs, and one call starts {MAX_RUN_COUNT} at most",
            sets.len(),
            req.count
        )));
    }
    Ok(match sets.is_empty() {
        true => vec![ValueSet::new()],
        false => sets.clone(),
    })
}

/// Says which set is wrong.
pub(super) fn in_set(n: usize, e: CoreError) -> CoreError {
    match e {
        CoreError::Invalid { mut diagnostics } => {
            for d in &mut diagnostics.0 {
                d.message = format!("set {n}: {}", d.message);
            }
            CoreError::Invalid { diagnostics }
        }
        CoreError::Other { message } => other(format!("set {n}: {message}")),
        e => e,
    }
}

impl LocalEngine {
    /// Where the values of a set go in this workflow.
    pub(super) fn places(&self, graph: &GraphDoc, set: &ValueSet) -> Result<Vec<Given>> {
        let mut all: Vec<Given> = Vec::new();
        for (name, value) in set {
            let (scope, rest) = match name.split_once('/') {
                Some((sub, rest)) => (subgraph(graph, name, sub)?, rest),
                None => (Scope::Root, name.as_str()),
            };
            let Some((node, port)) = rest.split_once(':').filter(|(_, p)| PortName::is_valid(p))
            else {
                return Err(other(format!(
                    "{name:?} names no input: write node:port, or sg_1/node:port inside a subgraph"
                )));
            };
            let node = NodeId::new(node);
            let spec = node_spec(graph, &*self.nodes, &scope, &node)
                .map_err(|e| other(format!("{name}: {e}")))?;
            let port = PortName::new(port);
            let port = spec.renamed_input(&port).unwrap_or(port);
            if spec.input_port(&port).is_none() {
                let all: Vec<&str> = spec.inputs.iter().map(|p| p.name.as_str()).collect();
                return Err(other(format!(
                    "{name}: {node} has no input {port}. It has: {}",
                    all.join(", ")
                )));
            }
            let to = InPortRef { node, port };
            let to = match scope.is_root() {
                true => current_input(graph, &*self.nodes, &to),
                false => to,
            };
            if all.iter().any(|g| g.scope == scope && g.to == to) {
                return Err(other(format!("{name} is there two times")));
            }
            all.push(Given {
                scope,
                to,
                value: value.clone(),
            });
        }
        Ok(all)
    }

    /// The seeds this run would have whatever is drawn: two compiles agree about them.
    pub(super) async fn fixed_seeds(
        &self,
        input: &Arc<CompileInput>,
        plan: &Plan,
    ) -> Result<BTreeSet<NodePath>> {
        if plan.seeds.is_empty() {
            return Ok(BTreeSet::new());
        }
        let other = self.compile_ahead(input.clone(), None, 1).await?;
        let same = |(path, seed): &(&NodePath, &u64)| other.seeds.get(*path) == Some(*seed);
        Ok((plan.seeds.iter().filter(same))
            .map(|(path, _)| path.clone())
            .collect())
    }

    /// The Assistant asks before it starts many runs with one call.
    pub(super) async fn ask_to_start(
        &self,
        consent: &RunConsent,
        runs: usize,
        workflow: &str,
    ) -> Result<()> {
        let assistant =
            matches!(&consent.origin, Origin::Mcp { client } if client == crate::ASSISTANT);
        if !assistant || runs <= MANY_RUNS as usize {
            return Ok(());
        }
        let summary = format!("Start {runs} runs of {workflow:?}");
        self.ask_about_runs(consent, RunsQuestion::Start, runs, workflow, summary)
            .await
    }
}

fn subgraph(graph: &GraphDoc, name: &str, sub: &str) -> Result<Scope> {
    if graph.subgraphs.contains_key(&SubgraphId::new(sub)) {
        return Ok(Scope::Subgraph(SubgraphId::new(sub)));
    }
    let called = graph.nodes.get(&NodeId::new(sub)).map(|n| &n.ty);
    Err(other(match called {
        Some(NodeTypeRef::Subgraph(id)) => format!(
            "{name}: {sub} is a call of {id}. Write {id}/{}, which holds for every call of it",
            name.split_once('/').map_or("", |(_, rest)| rest)
        ),
        _ => format!("{name}: there is no subgraph {sub}"),
    }))
}

#[cfg(test)]
#[path = "sets_tests.rs"]
mod tests;
