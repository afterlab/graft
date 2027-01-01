//! Runs that hold requests or files ([`Hold`]): which nodes do not run, and why. The decision falls before a node
//! starts and before its cached result is looked up. The same function tells what a run would hold ([`path`]).

use graft_compile::{Body, ExecTarget, Plan, PlanInput, PlanNode, Region, RegionKind};
use graft_graph::{HeldFor, HeldNode, Hold, NotRun, RunPath};
use graft_types::{ConstValue, NodeTypeRef, PluginName, PortName, Writes};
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
    walk(nodes, regions, holding, &Missing::new(), &mut out);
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

/// What a node is called in an answer: a lifted region is no node of the workflow, its members are. `body`: the nodes of
/// a region.
pub(crate) fn shown<'a>(
    n: &PlanNode,
    body: impl FnOnce(usize) -> Option<&'a [PlanNode]>,
) -> Vec<String> {
    match &n.exec {
        ExecTarget::Region(r) if n.path.0.ends_with(LIFTED) => {
            let members = body(*r).unwrap_or_default();
            members.iter().map(|m| m.path.0.clone()).collect()
        }
        _ => vec![n.path.0.clone()],
    }
}

/// The values that do not come, by name, each with the held node it needs.
type Missing = BTreeMap<String, String>;

/// Goes through a region's body, `given` its parameters that do not come. Gives the outputs that do not.
fn walk_body(b: &Body, holding: &Holding, given: &Missing, out: &mut RunPath) -> Missing {
    let inner = walk(&b.nodes, &b.regions, holding, given, out);
    let made = b.outputs.iter().filter_map(|o| {
        let of = &inner[o.node];
        let held = of.get("").or_else(|| of.get(o.port.as_str()))?;
        Some((o.name.as_ref()?.to_string(), held.clone()))
    });
    let handed = b.given.iter().filter_map(|(name, pi)| match pi {
        PlanInput::RegionParam(p) => Some((name.to_string(), given.get(p.as_str())?.clone())),
        _ => None,
    });
    made.chain(handed).collect()
}

/// The rounds of a Loop after the first: a value that one of them does not get is missing in the next too. `missing`
/// grows by what they do not give, and `out` by the nodes that run in the first rounds only.
fn later_rounds(
    b: &Body,
    rounds: i64,
    holding: &Holding,
    missing: &mut Missing,
    out: &mut RunPath,
) {
    for _ in 1..rounds {
        let mut round = RunPath::default();
        let states = missing.iter().filter(|(k, _)| k.starts_with("state_"));
        let given: Missing = states.map(|(k, v)| (k.clone(), v.clone())).collect();
        let now = walk_body(b, holding, &given, &mut round);
        for n in round.not_run {
            if !out.not_run.iter().any(|had| had.node == n.node) {
                let why = format!("{}, after the first rounds", n.why);
                out.not_run.push(NotRun { why, ..n });
            }
        }
        let before = missing.len();
        for (name, held) in now {
            missing.entry(name).or_insert(held);
        }
        if missing.len() == before {
            return;
        }
    }
}

/// How often a Loop goes round; a number that comes over a link is not known.
fn rounds(n: &PlanNode) -> i64 {
    match n.inputs.get(&PortName::new("count")) {
        Some(PlanInput::Const(ConstValue::Int(count))) => *count,
        Some(PlanInput::Link { .. } | PlanInput::RegionParam(_)) => i64::MAX,
        _ => 1,
    }
}

/// Goes through one body. Gives for each node the outputs that do not come.
fn walk(
    nodes: &[PlanNode],
    regions: &[Region],
    holding: &Holding,
    given: &Missing,
    out: &mut RunPath,
) -> Vec<Missing> {
    // What each node lacks: all its outputs (""), or single ones of a region.
    let mut lacks: Vec<Missing> = Vec::with_capacity(nodes.len());
    for n in nodes {
        let path = &n.path.0;
        let mut missing = BTreeMap::new();
        // A lazy input may not be read at all.
        let eager = n
            .inputs
            .values()
            .filter(|pi| !matches!(pi, PlanInput::Lazy(_)));
        let needed = eager.filter_map(|pi| match pi {
            PlanInput::RegionParam(p) => given.get(p.as_str()),
            pi => {
                let (i, port) = link(pi)?;
                let of: &Missing = lacks.get(i)?;
                of.get("").or_else(|| of.get(port))
            }
        });
        let needed = needed.cloned().next();
        if let Some((held, what)) = holding.of(n) {
            out.held.push(holding.entry(path, held, what));
            missing.insert(String::new(), path.clone());
        } else if let Some(held) = needed {
            for node in shown(n, |r| Some(&regions.get(r)?.body.nodes)) {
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
                missing = walk_body(&r.body, holding, &Missing::new(), out);
                match &r.kind {
                    RegionKind::If { otherwise, .. } => {
                        missing.extend(walk_body(otherwise, holding, &Missing::new(), out));
                    }
                    RegionKind::Loop => {
                        later_rounds(&r.body, rounds(n), holding, &mut missing, out);
                    }
                    _ => {}
                }
            }
        }
        lacks.push(missing);
    }
    lacks
}
