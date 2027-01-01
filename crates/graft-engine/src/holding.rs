//! Runs that hold requests or files ([`Hold`]): which nodes do not run, and why. The decision falls before a node
//! starts and before its cached result is looked up. The same function tells what a run would hold ([`path`]).

use graft_compile::{ExecTarget, Plan, PlanInput, PlanNode, Region, RegionKind};
use graft_graph::{HeldFor, HeldNode, Hold, NotRun, RunPath};
use graft_types::{NodeTypeRef, PluginName, Writes};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
#[path = "holding_tests.rs"]
pub(crate) mod tests;

/// What a run holds, and what the core knows of the plugins it uses.
#[derive(Clone, Debug, Default)]
pub struct Holding {
    pub hold: Hold,
    /// The plugins that may reach something outside Graft, each with why: "can start other programs (nodes.py:3)".
    pub reach: BTreeMap<PluginName, String>,
    /// The plugins that are part of Graft. Their nodes may start the programs Graft works with (ffmpeg).
    pub own: BTreeSet<PluginName>,
    /// The nodes the run was asked for. One of them that is held is told first.
    pub asked: BTreeSet<String>,
}

fn plugin(n: &PlanNode) -> Option<&PluginName> {
    match &n.ty {
        NodeTypeRef::Plugin { plugin, .. } => Some(plugin),
        _ => None,
    }
}

impl Holding {
    pub fn is_none(&self) -> bool {
        self.hold.is_none()
    }

    /// Why this run does not perform `n`; none: it runs.
    pub fn of(&self, n: &PlanNode) -> Option<(HeldFor, String)> {
        if self.hold.requests {
            if let Some(effect) = &n.spec.effect {
                let what = match effect.kind.as_str() {
                    "network" => "It sends data to another computer".to_owned(),
                    kind => format!("It acts outside Graft ({kind})"),
                };
                return Some((HeldFor::Requests, what));
            }
            if let Some((name, why)) = plugin(n).and_then(|p| self.reach.get_key_value(p)) {
                return Some((HeldFor::Requests, format!("Its plugin {name} {why}")));
            }
        }
        (self.hold.files && n.spec.output_node && n.spec.writes != Some(Writes::Session))
            .then(|| (HeldFor::Files, "It saves files".to_owned()))
    }

    /// The entry of a held node.
    pub(crate) fn entry(&self, path: &str, held: HeldFor, what: String) -> HeldNode {
        let why = match self.asked.contains(path) {
            true => format!("This target did not run. {what}"),
            false => what,
        };
        HeldNode {
            node: path.to_owned(),
            held,
            why,
        }
    }

    pub(crate) fn is_own(&self, n: &PlanNode) -> bool {
        plugin(n).is_some_and(|p| self.own.contains(p))
    }

    /// The targets of the run before the other held nodes.
    pub(crate) fn targets_first(&self, held: &mut [HeldNode]) {
        held.sort_by_key(|h| !self.asked.contains(&h.node));
    }
}

/// Why a node does not run that needs the held node `held`.
pub(crate) fn needs(held: &str) -> String {
    format!("needs {held}")
}

/// What a run of this plan would do. Nodes inside a region are named once, without the number of their round; what only
/// the run decides (the length of a list, a condition) is not known here.
pub fn path(plan: &Plan, holding: &Holding) -> RunPath {
    path_of(&plan.nodes, &plan.regions, holding)
}

/// [`path`] of nodes that may not be a whole plan.
pub fn path_of(nodes: &[PlanNode], regions: &[Region], holding: &Holding) -> RunPath {
    let mut out = RunPath::default();
    walk(nodes, regions, holding, &mut out);
    holding.targets_first(&mut out.held);
    out
}

fn link(pi: &PlanInput) -> Option<(usize, &str)> {
    match pi {
        PlanInput::Link { node, port } => Some((*node, port.as_str())),
        PlanInput::Lazy(inner) => link(inner),
        _ => None,
    }
}

/// How the path of a region ends that the compiler made around nodes that run item by item.
const LIFTED: &str = "[map]";

/// What a node is called in an answer: a lifted region is no node of the workflow, its members are.
fn shown(n: &PlanNode, regions: &[Region]) -> Vec<String> {
    match &n.exec {
        ExecTarget::Region(r) if n.path.0.ends_with(LIFTED) => {
            let members = regions.get(*r).map(|r| r.body.nodes.iter());
            let members = members.into_iter().flatten();
            members.map(|m| m.path.0.clone()).collect()
        }
        _ => vec![n.path.0.clone()],
    }
}

/// Goes through one body. Gives the outputs of it that do not come, each with the held node it needs.
fn walk(
    nodes: &[PlanNode],
    regions: &[Region],
    holding: &Holding,
    out: &mut RunPath,
) -> Vec<BTreeMap<String, String>> {
    // What each node lacks: all its outputs (""), or single ones of a region.
    let mut lacks: Vec<BTreeMap<String, String>> = Vec::with_capacity(nodes.len());
    for n in nodes {
        let path = &n.path.0;
        let mut missing = BTreeMap::new();
        // A lazy input may not be read at all.
        let eager = n
            .inputs
            .values()
            .filter(|pi| !matches!(pi, PlanInput::Lazy(_)));
        let needed = eager.filter_map(link).find_map(|(i, port)| {
            let of: &BTreeMap<String, String> = lacks.get(i)?;
            of.get("").or_else(|| of.get(port)).cloned()
        });
        if let Some((held, what)) = holding.of(n) {
            out.held.push(holding.entry(path, held, what));
            missing.insert(String::new(), path.clone());
        } else if let Some(held) = needed {
            for node in shown(n, regions) {
                out.not_run.push(NotRun {
                    node,
                    why: needs(&held),
                });
            }
            missing.insert(String::new(), held);
        } else {
            if !path.ends_with(LIFTED) {
                out.runs.push(path.clone());
            }
            if let ExecTarget::Region(r) = &n.exec
                && let Some(r) = regions.get(*r)
            {
                let mut bodies = vec![&r.body];
                if let RegionKind::If { otherwise, .. } = &r.kind {
                    bodies.push(otherwise);
                }
                for b in bodies {
                    let inner = walk(&b.nodes, &b.regions, holding, out);
                    for o in &b.outputs {
                        let of = &inner[o.node];
                        if let (Some(name), Some(held)) =
                            (&o.name, of.get("").or_else(|| of.get(o.port.as_str())))
                        {
                            missing.insert(name.to_string(), held.clone());
                        }
                    }
                }
            }
        }
        lacks.push(missing);
    }
    lacks
}
