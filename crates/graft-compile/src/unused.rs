//! What a run does not take although a target is linked to it: the branch a constant switch leaves, the body an If does
//! not enter. Its errors stop no run, so they become warnings that say so; and every node that does not run is given its
//! reason.

use crate::diags::{Diags, Place};
use crate::flat::{DocRef, FIn, Flat, FlowInfo, Idx};
use crate::fold::why_empty;
use crate::prune::Tgt;
use crate::{NodePath, State};
use graft_graph::{GraphDoc, NodeMode, NotRun, Scope, Severity};
use graft_types::{PortName, SubgraphId};
use std::collections::{BTreeMap, BTreeSet};

/// A node of the document, or one of its inputs.
pub(crate) type Spot = (Place, Option<PortName>);

/// What the run takes of the document and what it leaves, over all calls of each subgraph.
#[derive(Default)]
pub(crate) struct Parts {
    pub used: BTreeSet<Spot>,
    /// With the words of who leaves it.
    pub left: BTreeMap<Spot, String>,
    /// The paths each node of the document is in the run with, before constants choose.
    pub placed: BTreeMap<Place, BTreeSet<String>>,
    pub off: Vec<NotRun>,
}

impl Parts {
    /// Every node in a body that is not entered, and in what it calls.
    pub fn leave_body(&mut self, doc: &GraphDoc, info: &FlowInfo, body: &SubgraphId, what: &str) {
        // The nodes of a plugin are not in the document.
        if info.inherited.is_some() || !matches!(info.doc, DocRef::User) {
            return;
        }
        let mut seen = BTreeSet::new();
        let mut stack = vec![body.clone()];
        while let Some(sg) = stack.pop() {
            let Some(sub) = doc.subgraphs.get(&sg).filter(|_| seen.insert(sg.clone())) else {
                continue;
            };
            let scope = Scope::Subgraph(sg);
            for (id, node) in &sub.nodes {
                let spot = ((scope.clone(), id.clone()), None);
                self.left.entry(spot).or_insert_with(|| what.to_owned());
                stack.extend(graft_graph::calls_of(node, doc));
            }
        }
    }
}

/// Why each node is not in the run so far: muted, or nothing the run makes needs it.
pub(crate) fn off_so_far(flat: &mut Flat, why: impl Fn(&Flat, Idx) -> String) {
    for i in 0..flat.nodes.len() {
        if !flat.nodes[i].alive && !flat.off.contains_key(&i) {
            let why = why(flat, i);
            flat.off.insert(i, why);
        }
    }
}

pub(crate) fn muted(flat: &Flat, i: Idx) -> String {
    match flat.nodes[i].mode {
        NodeMode::Muted => "it is muted".into(),
        _ => "what it needs is muted".into(),
    }
}

/// After constants chose and the rest was pruned: `before` are the nodes the targets need if nothing chooses, `folded`
/// those that were worked out and are read.
pub(crate) fn settle(
    st: &mut State,
    flat: &mut Flat,
    tgts: &[Tgt],
    before: &BTreeSet<Idx>,
    folded: &BTreeSet<Idx>,
) {
    let used = used(flat, tgts, folded);
    let paths: BTreeSet<&str> = used
        .iter()
        .map(|i| flat.nodes[*i].path.0.as_str())
        .collect();
    let failed = needed_failed(flat, &used, &paths);
    let left = left_by(flat, &used);
    let nobody = || "nothing in this run reads it".to_owned();

    // By path: the nodes, calls and failed nodes the run leaves.
    let mut gone: BTreeMap<String, String> = BTreeMap::new();
    for &i in before.difference(&used) {
        let why = left.nodes.get(&i).cloned().unwrap_or_else(nobody);
        gone.insert(flat.nodes[i].path.0.clone(), why);
    }
    for f in flat.failed.iter().filter(|f| !failed.contains(&f.path)) {
        let why = left.failed.get(&f.path).cloned().unwrap_or_else(nobody);
        gone.insert(f.path.0.clone(), why);
    }
    for (path, _) in &flat.sites {
        if !paths.iter().any(|p| inside(p, path))
            && let Some((_, why)) = gone.iter().find(|(p, _)| inside(p, path))
        {
            gone.insert(path.0.clone(), why.clone());
        }
    }
    downgrade(&mut st.diags, flat, &gone);

    let parts = &mut st.parts;
    for &i in before {
        let n = &flat.nodes[i];
        let place = (n.origin.scope.clone(), n.origin.node.clone());
        let at = parts.placed.entry(place.clone()).or_default();
        at.insert(n.path.0.clone());
        match gone.get(&n.path.0) {
            Some(why) => parts.left.entry((place, None)).or_insert(why.clone()),
            None => {
                parts.used.insert((place.clone(), None));
                if let Some(choice) = flat.choices.get(&i).filter(|_| n.origin.exact) {
                    let unread = flat.unread.keys().filter(|(n, _)| *n == i);
                    let past = flat.past.keys().filter(|(n, _)| *n == i);
                    let lost = (flat.dangling.iter())
                        .filter(|d| d.by == n.path)
                        .filter_map(|d| d.port.as_ref());
                    let ports = unread.chain(past).map(|(_, p)| p).chain(lost);
                    for port in ports.chain(n.inputs.keys()) {
                        let spot = (place.clone(), Some(port.clone()));
                        match choice.leaves(port) {
                            true => drop(parts.left.insert(spot, choice.what.clone())),
                            false => drop(parts.used.insert(spot)),
                        }
                    }
                }
                continue;
            }
        };
        flat.off
            .insert(i, format!("not used now: {}", gone[&n.path.0]));
    }
    let named = (flat.failed.iter())
        .filter_map(|f| Some((&f.path, f.place.clone()?)))
        .chain((flat.sites.iter()).map(|(p, o)| (p, (o.scope.clone(), o.node.clone()))));
    for (path, place) in named {
        match gone.get(&path.0) {
            Some(why) => drop(parts.left.entry((place, None)).or_insert(why.clone())),
            None if failed.contains(path) || paths.iter().any(|p| inside(p, path)) => {
                parts.used.insert((place, None));
            }
            None => {}
        }
    }
    for &i in before.iter().filter(|i| used.contains(i)) {
        if flat.nodes[i].mode == NodeMode::Bypass {
            flat.off.insert(i, "it is bypassed".into());
        }
    }
    let off = flat.off.iter().map(|(i, why)| NotRun {
        node: flat.nodes[*i].path.0.clone(),
        why: why.clone(),
    });
    parts.off.extend(off);
}

/// Whether a path lies inside the call `of`.
fn inside(path: &str, of: &NodePath) -> bool {
    path.strip_prefix(of.0.as_str())
        .is_some_and(|rest| rest.starts_with('/'))
}

/// The errors of what the run leaves are warnings.
fn downgrade(diags: &mut Diags, flat: &Flat, gone: &BTreeMap<String, String>) {
    let choices: BTreeMap<&str, _> = (flat.choices.iter())
        .map(|(i, c)| (flat.nodes[*i].path.0.as_str(), c))
        .collect();
    for f in &mut diags.0 {
        let Some(NodePath(path)) = &f.path else {
            continue;
        };
        let unread = || {
            let choice = choices.get(path.as_str())?;
            let port = f.port.as_ref()?;
            choice.leaves(port).then_some(&choice.what)
        };
        if let Some(why) = gone.get(path).or_else(unread)
            && f.diag.severity >= Severity::Warning
        {
            f.diag.not_now(why);
            f.unused = true;
        }
    }
}

/// The nodes that run, were worked out for one that runs, or hand something on to one.
fn used(flat: &Flat, tgts: &[Tgt], folded: &BTreeSet<Idx>) -> BTreeSet<Idx> {
    let alive = (0..flat.nodes.len()).filter(|&i| flat.nodes[i].alive);
    let mut used: BTreeSet<Idx> = alive.chain(folded.iter().copied()).collect();
    let bypassed = |j: Idx| flat.nodes[j].mode == NodeMode::Bypass;
    let handed = tgts.iter().filter_map(|t| match t {
        Tgt::Out {
            src: FIn::Link(j, _),
            ..
        } => Some(*j),
        Tgt::Node(i) => Some(*i),
        _ => None,
    });
    used.extend(handed.filter(|j| bypassed(*j)));
    loop {
        let more: Vec<Idx> = (flat.past.iter())
            .filter(|((i, p), j)| {
                used.contains(i) && !used.contains(j) && bypassed(**j) && !flat.leaves(*i, p)
            })
            .map(|(_, j)| *j)
            .collect();
        if more.is_empty() {
            return used;
        }
        used.extend(more);
    }
}

/// Of the nodes that could not be inlined, those the run still needs.
fn needed_failed(flat: &Flat, used: &BTreeSet<Idx>, paths: &BTreeSet<&str>) -> BTreeSet<NodePath> {
    let at: BTreeMap<&str, Idx> = (used.iter())
        .map(|i| (flat.nodes[*i].path.0.as_str(), *i))
        .collect();
    let reads = |by: &NodePath, port: Option<&PortName>| match at.get(by.0.as_str()) {
        Some(i) => port.is_none_or(|p| !flat.leaves(*i, p)),
        None => paths.iter().any(|p| inside(p, by)),
    };
    let own = flat.failed.iter().filter(|f| f.own);
    let mut out: BTreeSet<NodePath> = own.map(|f| f.path.clone()).collect();
    loop {
        let more: Vec<NodePath> = (flat.dangling.iter())
            .filter(|d| !out.contains(&d.of))
            .filter(|d| out.contains(&d.by) || reads(&d.by, d.port.as_ref()))
            .map(|d| d.of.clone())
            .collect();
        if more.is_empty() {
            return out;
        }
        out.extend(more);
    }
}

#[derive(Default)]
struct Left {
    nodes: BTreeMap<Idx, String>,
    failed: BTreeMap<NodePath, String>,
}

/// Who leaves each node: the choice of a node that runs, before one that does not run itself.
fn left_by(flat: &Flat, used: &BTreeSet<Idx>) -> Left {
    let mut left = Left::default();
    let (run, rest): (Vec<Idx>, Vec<Idx>) = flat.choices.keys().partition(|i| used.contains(i));
    for i in run.into_iter().chain(rest) {
        let what = &flat.choices[&i].what;
        let unread = flat.unread.iter().filter(|((n, _), _)| *n == i);
        let mut stack: Vec<Idx> = unread.filter_map(|(_, v)| link(v)).collect();
        let past = flat
            .past
            .iter()
            .filter(|((n, p), _)| *n == i && flat.leaves(i, p));
        stack.extend(past.map(|(_, j)| *j));
        let path = &flat.nodes[i].path;
        let dangling = flat.dangling.iter().filter(|d| d.by == *path);
        let dangling = dangling.filter(|d| d.port.as_ref().is_some_and(|p| flat.leaves(i, p)));
        let mut failed: Vec<&NodePath> = dangling.map(|d| &d.of).collect();
        while let Some(j) = stack.pop() {
            if used.contains(&j) || left.nodes.contains_key(&j) {
                continue;
            }
            left.nodes.insert(j, what.clone());
            stack.extend(behind(flat, j));
            let path = &flat.nodes[j].path;
            failed.extend(
                flat.dangling
                    .iter()
                    .filter(|d| d.by == *path)
                    .map(|d| &d.of),
            );
        }
        while let Some(f) = failed.pop() {
            if left.failed.insert(f.clone(), what.clone()).is_none() {
                failed.extend(flat.dangling.iter().filter(|d| d.by == *f).map(|d| &d.of));
            }
        }
    }
    left
}

fn link(v: &FIn) -> Option<Idx> {
    match v {
        FIn::Link(j, _) => Some(*j),
        _ => None,
    }
}

/// The nodes this one is linked to, also those it does not read and those that are off.
pub(crate) fn behind(flat: &Flat, i: Idx) -> Vec<Idx> {
    let unread = flat.unread.iter().filter(|((n, _), _)| *n == i);
    let past = flat.past.iter().filter(|((n, _), _)| *n == i);
    (flat.nodes[i].inputs.values())
        .chain(unread.map(|(_, v)| v))
        .filter_map(link)
        .chain(past.map(|(_, j)| *j))
        .collect()
}

/// Whether the run would fail behind this value, with the errors found so far (also those that were left out of this run).
pub(crate) struct Broken(BTreeSet<String>);

impl Broken {
    pub fn of(diags: &Diags) -> Self {
        let bad = (diags.0.iter()).filter(|f| f.unused || f.diag.severity == Severity::Error);
        Self(
            bad.filter_map(|f| Some(f.path.as_ref()?.0.clone()))
                .collect(),
        )
    }

    pub fn behind(&self, flat: &Flat, v: &FIn) -> bool {
        let mut seen = BTreeSet::new();
        let mut stack: Vec<Idx> = link(v).into_iter().collect();
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            let path = &flat.nodes[i].path;
            let fails = self.0.contains(&path.0)
                || flat
                    .dangling
                    .iter()
                    .any(|d| d.by == *path && self.0.contains(&d.of.0));
            if fails {
                return true;
            }
            stack.extend(behind(flat, i));
        }
        false
    }
}

/// Words for an input that holds nothing: the node it was linked to is off, or nobody gave it one.
pub(crate) fn empty_because(flat: &Flat, i: Idx, port: &PortName) -> Option<String> {
    let j = flat.past.get(&(i, port.clone()))?;
    Some(why_empty(flat, *j))
}
