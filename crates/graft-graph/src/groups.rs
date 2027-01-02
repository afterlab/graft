//! What problems have in common: how far a check must go to see one, an id that stays with it, and many told as a few.

use crate::*;
use graft_types::{NodeId, NodeTypeRef, SubgraphId};
use serde_json::Value;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

/// The level from which on a check tells problems of this code.
pub fn level_of(code: &str) -> CheckLevel {
    match code {
        "graph.cycle"
        | "node.unknown"
        | "node.deprecated"
        | "node.unavailable"
        | "port.unknown"
        | "type.mismatch"
        | "output.hidden"
        | "flow.interface"
        | "effect.in_accept"
        | "interface.type"
        | "interface.bind"
        | "interface.unconnected"
        | "named.name"
        | "named.duplicate"
        | "named.missing"
        | "migration.applied" => CheckLevel::Structural,
        "input.required" | "input.range" | "input.choice" | "input.empty" | "type.arch"
        | "type.unbound" | "fold.failed" | "capability.missing" | "vae.no_encoder"
        | "seed.per_call" => CheckLevel::Semantic,
        "chain.split" => CheckLevel::Execution,
        // The files of an asset, not what its name does in the workflow.
        "asset.file_gone" | "asset.lora" => CheckLevel::Resource,
        _ if code.starts_with("asset.") => CheckLevel::Semantic,
        _ => CheckLevel::Resource,
    }
}

/// The subgraphs a node runs: the one it calls, or the bodies of a flow node.
pub fn calls_of(node: &Node, doc: &GraphDoc) -> Vec<SubgraphId> {
    if let NodeTypeRef::Subgraph(id) = &node.ty {
        return vec![id.clone()];
    }
    let bodies = FlowKind::of_type(&node.ty).map_or(&[][..], FlowKind::body_props);
    (bodies.iter())
        .filter_map(|prop| Some(SubgraphId::new(node.props.get(*prop)?.as_str()?)))
        .filter(|id| doc.subgraphs.contains_key(id))
        .collect()
}

/// How often the top graph calls each subgraph, through others too.
fn call_counts(doc: &GraphDoc) -> BTreeMap<SubgraphId, usize> {
    fn walk(
        id: &SubgraphId,
        callers: &BTreeMap<SubgraphId, Vec<Scope>>,
        known: &mut BTreeMap<SubgraphId, usize>,
    ) -> usize {
        if let Some(n) = known.get(id) {
            return *n;
        }
        // A subgraph that calls itself counts no further.
        known.insert(id.clone(), 0);
        let of = |scope: &Scope, known: &mut _| match scope {
            Scope::Root => 1,
            Scope::Subgraph(by) => walk(by, callers, known),
        };
        let all = callers.get(id).into_iter().flatten();
        let n = all.fold(0usize, |n, scope| n.saturating_add(of(scope, known)));
        known.insert(id.clone(), n);
        n
    }
    let mut callers: BTreeMap<SubgraphId, Vec<Scope>> = BTreeMap::new();
    for scope in doc.scopes() {
        for node in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.values()) {
            for id in calls_of(node, doc) {
                callers.entry(id).or_default().push(scope.clone());
            }
        }
    }
    let mut known = BTreeMap::new();
    for id in doc.subgraphs.keys() {
        walk(id, &callers, &mut known);
    }
    known
}

/// The file or model a problem is about, as the workflow writes it.
fn cause_of(doc: &GraphDoc, d: &Diagnostic) -> Option<String> {
    if !d.code.starts_with("model.") && !d.code.starts_with("file.") {
        return None;
    }
    let node = doc.node(&d.scope, d.node.as_ref()?)?;
    let Input::Const { value } = node.inputs.get(d.port.as_ref()?)? else {
        return None;
    };
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_owned);
    let name = |v: &Value| {
        if let Some(path) = text(v, "path") {
            return Some(path);
        }
        // An open slot of a template names what would fit it.
        let name = text(v, "name")?;
        Some(match name.contains('*') {
            true => format!(
                "any {} {}",
                text(v, "arch").unwrap_or_default(),
                text(v, "kind")?
            ),
            false => name,
        })
    };
    match value {
        Value::Array(items) => {
            let mut names = items.iter().filter_map(name);
            names.find(|n| d.message.contains(n.as_str()))
        }
        one => name(one),
    }
}

/// A cause without its folder, which changes when a workflow is saved.
fn name_of(cause: &str) -> &str {
    cause.rsplit(['/', '\\']).next().unwrap_or(cause)
}

/// Eight letters and digits for some words.
fn short_hash(parts: &[&str]) -> String {
    const LETTERS: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
    let mut hash = blake3::Hasher::new();
    for part in parts {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    let bits = (hash.finalize().as_bytes()[..5].iter()).fold(0u64, |n, b| n << 8 | u64::from(*b));
    (0..8)
        .map(|i| LETTERS[(bits >> (35 - 5 * i)) as usize & 31] as char)
        .collect()
}

impl Diagnostics {
    /// Gives every problem its id: from its code, its place and its cause, so that it stays the same until the problem is
    /// gone. Equal ones are counted in their order.
    pub fn give_ids(&mut self, doc: &GraphDoc) {
        let mut had: HashMap<String, usize> = HashMap::new();
        for d in &mut self.0 {
            let cause = cause_of(doc, d).unwrap_or_default();
            let node = d.node.as_ref().map_or("", NodeId::as_str);
            let port = d.port.as_ref().map_or("", |p| p.as_str());
            // Without a place its words are all there is to tell it from another.
            let words = match d.node.is_none() && d.port.is_none() {
                true => d.message.as_str(),
                false => "",
            };
            let scope = d.scope.to_string();
            let parts = [&d.code, &scope, node, port, name_of(&cause), words];
            let id = format!("p_{}", short_hash(&parts));
            let n = had.entry(id.clone()).or_default();
            *n += 1;
            d.id = Some(match *n {
                1 => id,
                n => format!("{id}_{n}"),
            });
        }
    }
}

impl Diagnostic {
    /// It lies in a part the run does not take, as `why` says: an error there stops nothing and becomes a warning.
    pub fn not_now(&mut self, why: &str) {
        self.severity = self.severity.min(Severity::Warning);
        let note = format!(" (not used now: {why})");
        if self.severity == Severity::Warning && !self.message.ends_with(&note) {
            self.message.push_str(&note);
        }
    }
}

/// What a summary puts first, and how long it may be.
#[derive(Clone, Copy, Debug, Default)]
pub struct Grouping<'a> {
    /// Nodes somebody looks at: selected, or named in the question.
    pub near: &'a [(Scope, NodeId)],
    /// The ids of the problems the last edit made.
    pub fresh: &'a [String],
    /// How many bytes of JSON the groups may take; the first is there in any case.
    pub bytes: Option<usize>,
}

/// A code with more different files or models than this is one fact: "310 files are missing".
const CAUSES: usize = 3;
const EXAMPLES: usize = 3;
const SCOPES: usize = 3;

type Causes<'a> = BTreeMap<Option<String>, Vec<&'a Diagnostic>>;

struct Group<'a> {
    severity: Severity,
    code: &'a str,
    cause: Option<String>,
    causes: usize,
    all: Vec<&'a Diagnostic>,
}

/// The problems in groups of one code and one cause. They need their ids ([`Diagnostics::give_ids`]).
pub fn summarize(doc: &GraphDoc, problems: &[Diagnostic], how: Grouping<'_>) -> ProblemSummary {
    let count = |s: Severity| problems.iter().filter(|d| d.severity == s).count();
    let mut by_code: BTreeMap<(Severity, &str), Causes> = BTreeMap::new();
    for d in problems {
        let causes = by_code.entry((d.severity, d.code.as_str())).or_default();
        causes.entry(cause_of(doc, d)).or_default().push(d);
    }
    let mut groups: Vec<Group> = Vec::new();
    for ((severity, code), causes) in by_code {
        let group = |cause, causes, all| Group {
            severity,
            code,
            cause,
            causes,
            all,
        };
        match causes.len() {
            0..=CAUSES => groups.extend(causes.into_iter().map(|(c, all)| group(c, 0, all))),
            n => groups.push(group(None, n, causes.into_values().flatten().collect())),
        }
    }
    let near = |d: &Diagnostic| {
        (d.node.as_ref()).is_some_and(|n| how.near.iter().any(|(s, m)| *s == d.scope && m == n))
    };
    let fresh = |d: &Diagnostic| d.id.as_ref().is_some_and(|id| how.fresh.contains(id));
    // Smaller is earlier, for a group and for the examples in it.
    let rank = |d: &Diagnostic| (!near(d), !fresh(d));
    for g in &mut groups {
        g.all.sort_by_key(|d| rank(d));
    }
    groups.sort_by_key(|g| (rank(g.all[0]), Reverse(g.severity), Reverse(g.all.len())));

    let calls = call_counts(doc);
    let total = groups.len();
    let mut out = Vec::new();
    let mut left = how.bytes.unwrap_or(usize::MAX);
    for g in groups {
        let all = g.all;
        let mut scopes: Vec<Scope> = Vec::new();
        for d in &all {
            if !scopes.contains(&d.scope) {
                scopes.push(d.scope.clone());
            }
        }
        let reached = scopes.iter().map(|s| match s {
            Scope::Root => 0,
            Scope::Subgraph(id) => calls.get(id).copied().unwrap_or(0),
        });
        let example = |d: &&Diagnostic| ProblemExample {
            id: d.id.clone().unwrap_or_default(),
            scope: d.scope.clone(),
            node: d.node.clone(),
            port: d.port.clone(),
            message: d.message.clone(),
        };
        let mut group = ProblemGroup {
            code: g.code.to_owned(),
            severity: g.severity,
            count: all.len(),
            cause: g.cause,
            causes: g.causes,
            calls: reached.fold(0, usize::saturating_add),
            more_scopes: scopes.len().saturating_sub(SCOPES),
            scopes: scopes.into_iter().take(SCOPES).collect(),
            examples: all.iter().take(EXAMPLES).map(example).collect(),
        };
        let size = |g: &ProblemGroup| serde_json::to_string(g).map_or(0, |t| t.len() + 1);
        while size(&group) > left && group.examples.len() > 1 {
            group.examples.pop();
        }
        if size(&group) > left && !out.is_empty() {
            break;
        }
        left = left.saturating_sub(size(&group));
        out.push(group);
    }
    ProblemSummary {
        errors: count(Severity::Error),
        warnings: count(Severity::Warning),
        infos: count(Severity::Info),
        more_groups: total - out.len(),
        groups: out,
    }
}
