//! What is known about a run before it is asked for: whether it can run, and whether several runs would differ.

use super::{LocalEngine, run::RunRequestParts};
use crate::{CoreError, GraphSource, Result, RunTargets, util::other};
use graft_compile::{Plan, PlanInput};
use graft_graph::Diagnostics;
use std::{collections::HashMap, sync::Arc};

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

#[cfg(test)]
#[path = "check_tests.rs"]
mod tests;
