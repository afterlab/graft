//! Taking back one edit that others came after. Every place the edit changed (an input, a title, a node, a frame) goes back
//! to what it was if it still is as the edit left it; what somebody changed since stays and is named.

use crate::changes::places;
use crate::sockets::subgraph_users;
use crate::topology::{adjacency, path};
use crate::trace::Place;
use crate::*;
use graft_types::*;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct Back {
    pub doc: GraphDoc,
    pub kept: Vec<Kept>,
}

const CHANGED: &str = "it was changed since";

/// What becomes of a place.
#[derive(Clone, Copy, PartialEq)]
enum Turn {
    /// The edit did not change it, or it is back already.
    Still,
    Back,
    Stays,
}

fn turn<T: PartialEq + ?Sized>(before: &T, after: &T, now: &T) -> Turn {
    if before == after || now == before {
        Turn::Still
    } else if now == after {
        Turn::Back
    } else {
        Turn::Stays
    }
}

/// Entries of a list that have names, each a place of its own. `keep` is told which stays.
fn named<T: PartialEq + Clone>(
    [before, after]: [&[T]; 2],
    now: &mut Vec<T>,
    name: impl Fn(&T) -> String,
    fits: impl Fn(&T) -> bool,
    mut keep: impl FnMut(String, &str),
) {
    let of = |all: &[T], key: &str| all.iter().find(|t| name(t) == key).cloned();
    let keys: BTreeSet<String> = before.iter().chain(after).map(&name).collect();
    for key in keys {
        let was = of(before, &key);
        match turn(&was, &of(after, &key), &of(now, &key)) {
            Turn::Still => {}
            Turn::Stays => keep(key, CHANGED),
            Turn::Back => {
                let at = now.iter().position(|t| name(t) == key);
                match (was, at) {
                    (Some(was), _) if !fits(&was) => keep(key, "the node it was on is gone"),
                    (Some(was), Some(at)) => now[at] = was,
                    (Some(was), None) => now.push(was),
                    (None, Some(at)) => drop(now.remove(at)),
                    (None, None) => {}
                }
            }
        }
    }
}

/// The same for a map.
fn mapped<K: Ord + Clone, V: PartialEq + Clone>(
    [before, after]: [&BTreeMap<K, V>; 2],
    now: &mut BTreeMap<K, V>,
    mut keep: impl FnMut(&K),
) {
    let keys: BTreeSet<K> = before.keys().chain(after.keys()).cloned().collect();
    for key in keys {
        match turn(&before.get(&key), &after.get(&key), &now.get(&key)) {
            Turn::Still => {}
            Turn::Stays => keep(&key),
            Turn::Back => match before.get(&key) {
                Some(was) => drop(now.insert(key, was.clone())),
                None => drop(now.remove(&key)),
            },
        }
    }
}

struct Undoing<'a> {
    before: &'a GraphDoc,
    after: &'a GraphDoc,
    now: &'a GraphDoc,
    kept: Vec<Kept>,
    /// Nodes the edit added, which go.
    gone: BTreeSet<Place>,
    /// Nodes the edit removed, which come back.
    back: BTreeSet<Place>,
    /// Nodes the edit gave another type, which get the old one back.
    retyped: BTreeSet<Place>,
    /// Subgraphs the edit added, which go.
    subs_gone: BTreeSet<SubgraphId>,
    /// Subgraphs whose inputs (true) or outputs are as before again.
    sockets: BTreeSet<(SubgraphId, bool)>,
}

pub(crate) fn take_back(before: &GraphDoc, after: &GraphDoc, now: &GraphDoc) -> Back {
    let mut u = Undoing {
        before,
        after,
        now,
        kept: Vec::new(),
        gone: BTreeSet::new(),
        back: BTreeSet::new(),
        retyped: BTreeSet::new(),
        subs_gone: BTreeSet::new(),
        sockets: BTreeSet::new(),
    };
    u.choose();
    u.settle();
    let doc = u.build();
    let mut kept: Vec<Kept> = Vec::new();
    for k in u.kept {
        if !kept
            .iter()
            .any(|had| had.scope == k.scope && had.what == k.what)
        {
            kept.push(k);
        }
    }
    Back { doc, kept }
}

impl Undoing<'_> {
    fn keep(&mut self, scope: &Scope, what: impl ToString, why: impl Into<String>) {
        self.kept.push(Kept {
            scope: scope.clone(),
            what: what.to_string(),
            why: why.into(),
        });
    }

    /// The scopes that were there before and after the edit and still are.
    fn shared(&self) -> Vec<Scope> {
        let all = self.before.scopes();
        all.filter(|s| self.after.has_scope(s) && self.now.has_scope(s))
            .collect()
    }

    /// What may go and come back, as far as each thing says by itself.
    fn choose(&mut self) {
        let (before, after, now) = (self.before, self.after, self.now);
        for (id, sub) in &after.subgraphs {
            let scope = Scope::Subgraph(id.clone());
            match (before.subgraphs.get(id), now.subgraphs.get(id)) {
                (None, Some(is)) if is == sub => drop(self.subs_gone.insert(id.clone())),
                (None, Some(_)) => self.keep(&scope, format!("subgraph {id}"), CHANGED),
                (Some(was), None) if was != sub => {
                    self.keep(&scope, format!("subgraph {id}"), "it is gone");
                }
                _ => {}
            }
        }
        for id in before
            .subgraphs
            .keys()
            .filter(|id| !after.subgraphs.contains_key(*id))
        {
            if now.subgraphs.contains_key(id) {
                let scope = Scope::Subgraph(id.clone());
                self.keep(
                    &scope,
                    format!("subgraph {id}"),
                    "another one has its id now",
                );
            }
        }
        for scope in self.shared() {
            let nodes = |doc: &GraphDoc| doc.scope_nodes(&scope).cloned().unwrap_or_default();
            let (was, left, is) = (nodes(before), nodes(after), nodes(now));
            let locked = now.scope_layout(&scope);
            let locked =
                |id: &NodeId| locked.is_some_and(|l| l.nodes.get(id).is_some_and(|n| n.locked));
            for (id, node) in left.iter().filter(|(id, _)| !was.contains_key(*id)) {
                match is.get(id) {
                    None => {}
                    Some(_) if locked(id) => self.keep(&scope, id, "it is locked"),
                    Some(is) if is == node => drop(self.gone.insert((scope.clone(), id.clone()))),
                    Some(_) => self.keep(&scope, id, CHANGED),
                }
            }
            for (id, node) in &was {
                if left
                    .get(id)
                    .is_some_and(|l| l.ty != node.ty && is.get(id) == Some(l))
                {
                    self.retyped.insert((scope.clone(), id.clone()));
                }
            }
            for (id, node) in was.iter().filter(|(id, _)| !left.contains_key(*id)) {
                let runs = calls_of(node, before);
                let lost = |sub: &SubgraphId| {
                    after.subgraphs.contains_key(sub) && !now.subgraphs.contains_key(sub)
                };
                if is.contains_key(id) {
                    self.keep(&scope, id, "another node has its id now");
                } else if runs.iter().any(lost) {
                    self.keep(&scope, id, "the subgraph it runs is gone");
                } else {
                    self.back.insert((scope.clone(), id.clone()));
                }
            }
            if let Scope::Subgraph(id) = &scope {
                let [b, a, n] = [before, after, now].map(|d| &d.subgraphs[id]);
                for (input, state) in [
                    (true, turn(&b.inputs, &a.inputs, &n.inputs)),
                    (false, turn(&b.outputs, &a.outputs, &n.outputs)),
                ] {
                    match state {
                        Turn::Back => drop(self.sockets.insert((id.clone(), input))),
                        Turn::Stays => self.keep(&scope, sockets_word(input), CHANGED),
                        Turn::Still => {}
                    }
                }
            }
        }
    }

    /// Leaves here what something else needs now. One thing that stays can make another stay, so until nothing does.
    fn settle(&mut self) {
        loop {
            let mut stay: Vec<(Place, String)> = Vec::new();
            for (scope, id) in &self.gone {
                if let Some(why) = self.needed(scope, id) {
                    stay.push(((scope.clone(), id.clone()), why));
                }
            }
            let mut types: Vec<(Place, String)> = Vec::new();
            for (scope, id) in &self.retyped {
                if let Some(why) = self.runs_on(scope, id) {
                    types.push(((scope.clone(), id.clone()), why));
                }
            }
            let mut subs: Vec<(SubgraphId, String)> = Vec::new();
            for id in &self.subs_gone {
                let uses = subgraph_users(self.now, id).into_iter();
                let mut uses = uses.filter(|u| match &u.scope {
                    Scope::Subgraph(by) if self.subs_gone.contains(by) => false,
                    scope => {
                        let place = (scope.clone(), u.node.clone());
                        !self.gone.contains(&place) && !self.retyped.contains(&place)
                    }
                });
                if let Some(user) = uses.next() {
                    subs.push((id.clone(), format!("{} uses it", user.node)));
                }
            }
            let mut sockets: Vec<((SubgraphId, bool), String)> = Vec::new();
            for (id, input) in &self.sockets {
                if let Some(why) = self.socket_needed(id, *input) {
                    sockets.push(((id.clone(), *input), why));
                }
            }
            if stay.is_empty() && types.is_empty() && subs.is_empty() && sockets.is_empty() {
                return;
            }
            for (place, why) in stay {
                self.gone.remove(&place);
                self.keep(&place.0, place.1, why);
            }
            for (place, why) in types {
                self.retyped.remove(&place);
                self.keep(&place.0, place.1, why);
            }
            for (id, why) in subs {
                self.subs_gone.remove(&id);
                self.keep(&Scope::Subgraph(id.clone()), format!("subgraph {id}"), why);
            }
            for (key, why) in sockets {
                self.keep(&Scope::Subgraph(key.0.clone()), sockets_word(key.1), why);
                self.sockets.remove(&key);
            }
        }
    }

    /// Why a call that runs another subgraph since the edit cannot run the old one again.
    fn runs_on(&self, scope: &Scope, id: &NodeId) -> Option<String> {
        let (was, is) = (self.before.node(scope, id)?, self.now.node(scope, id)?);
        let new = |sub: &SubgraphId| {
            !self.before.subgraphs.contains_key(sub) && !self.subs_gone.contains(sub)
        };
        if calls_of(is, self.now).iter().any(new) {
            return Some("what it runs was changed since".into());
        }
        for sub in calls_of(was, self.before) {
            let (Some(had), left) = (
                self.before.subgraphs.get(&sub),
                self.after.subgraphs.contains_key(&sub),
            ) else {
                continue;
            };
            let Some(has) = self.now.subgraphs.get(&sub) else {
                // One the edit itself removed comes back with it.
                if left {
                    return Some("the subgraph it ran is gone".into());
                }
                continue;
            };
            let back = |input| self.sockets.contains(&(sub.clone(), input));
            if (had.inputs != has.inputs && !back(true))
                || (had.outputs != has.outputs && !back(false))
            {
                return Some("the subgraph it ran has other sockets now".into());
            }
        }
        None
    }

    /// Why a node the edit added cannot go.
    fn needed(&self, scope: &Scope, id: &NodeId) -> Option<String> {
        let node = self.now.node(scope, id)?;
        let stays = |sub: &SubgraphId| {
            !self.before.subgraphs.contains_key(sub) && !self.subs_gone.contains(sub)
        };
        if calls_of(node, self.now).iter().any(stays) {
            return Some("what it runs was changed since".into());
        }
        for (to, _) in self.now.consumers(scope, id) {
            if !self.lets_go(scope, &to) {
                return Some(format!("{to} reads it now"));
            }
        }
        if named::kind(&node.ty) == Some(named::NamedKind::Set)
            && let Some(nodes) = self.now.scope_nodes(scope)
        {
            let wires = named::ScopeWires::of(nodes);
            let name = named::name_of(node).unwrap_or_default();
            let new = wires.gets_of(&name).find(|get| {
                let had = self.after.node(scope, get).and_then(named::name_of);
                had.as_ref() != Some(&name)
            });
            if let Some(get) = new {
                return Some(format!("{get} reads it now"));
            }
        }
        if scope.is_root() {
            let given = |doc: &GraphDoc| doc.interface.clone();
            let (had, has) = (given(self.after), given(self.now));
            let outputs = has.outputs.iter().filter(|o| o.from.node == *id);
            let inputs = has
                .inputs
                .iter()
                .filter(|i| i.bind.iter().any(|b| b.node == *id));
            let new = (outputs
                .filter(|o| !had.outputs.contains(o))
                .map(|o| &o.name))
            .chain(
                inputs
                    .filter(|i| !had.inputs.contains(i))
                    .map(|i| &i.port.name),
            )
            .next();
            if let Some(name) = new {
                return Some(format!("{name} of the interface is on it now"));
            }
        }
        None
    }

    /// Whether an input that reads a node now does so no longer after the undo.
    fn lets_go(&self, scope: &Scope, to: &InPortRef) -> bool {
        if to.node.is_subgraph_outputs() {
            return match scope {
                Scope::Subgraph(id) => self.sockets.contains(&(id.clone(), false)),
                Scope::Root => true,
            };
        }
        if self.gone.contains(&(scope.clone(), to.node.clone())) {
            return true;
        }
        let nodes = [self.before, self.after, self.now].map(|d| d.node(scope, &to.node));
        let [Some(b), Some(a), Some(n)] = nodes else {
            return false;
        };
        if b.ty != a.ty {
            let place = (scope.clone(), to.node.clone());
            return self.retyped.contains(&place) && self.links_hold(scope, b.inputs.values());
        }
        let group = group(b, a, &to.port);
        let part = |node: &Node| parts(node, &group);
        let (b, a, n) = (part(b), part(a), part(n));
        turn(&b, &a, &n) == Turn::Back && self.links_hold(scope, b.values())
    }

    fn links_hold<'i>(&self, scope: &Scope, mut inputs: impl Iterator<Item = &'i Input>) -> bool {
        inputs.all(|input| match input {
            Input::Link { from } => self.there(scope, from),
            Input::Const { .. } => true,
        })
    }

    /// Whether the source of a link of before is there after the undo.
    fn there(&self, scope: &Scope, from: &OutPortRef) -> bool {
        if from.node.is_subgraph_inputs() {
            let Scope::Subgraph(id) = scope else {
                return false;
            };
            let doc = match self.sockets.contains(&(id.clone(), true)) {
                true => self.before,
                false => self.now,
            };
            let sub = doc.subgraphs.get(id);
            return sub.is_some_and(|s| s.inputs.iter().any(|i| i.name == from.port));
        }
        let place = (scope.clone(), from.node.clone());
        let is = self.now.node(scope, &from.node).is_some() && !self.gone.contains(&place);
        is || self.back.contains(&place)
    }

    /// Why the sockets of a subgraph cannot go back: one the edit added is used by what came later.
    fn socket_needed(&self, id: &SubgraphId, input: bool) -> Option<String> {
        let names = |doc: &GraphDoc| -> BTreeSet<PortName> {
            let sub = &doc.subgraphs[id];
            match input {
                true => sub.inputs.iter().map(|i| i.name.clone()).collect(),
                false => sub.outputs.iter().map(|o| o.name.clone()).collect(),
            }
        };
        let had = names(self.before);
        let new: BTreeSet<PortName> = names(self.now).difference(&had).cloned().collect();
        let inner = Scope::Subgraph(id.clone());
        if input {
            let read = self
                .now
                .consumers(&inner, &NodeId::new(NodeId::SUBGRAPH_INPUTS));
            let mut read = read.into_iter().filter(|(_, port)| new.contains(port));
            if let Some((to, _)) = read.find(|(to, _)| !self.lets_go(&inner, to)) {
                return Some(format!("{to} reads a new one"));
            }
        }
        for user in subgraph_users(self.now, id) {
            if self.gone.contains(&(user.scope.clone(), user.node.clone())) {
                continue;
            }
            let used = match input {
                true => {
                    let node = self.now.node(&user.scope, &user.node)?;
                    let set = node.inputs.keys().filter(|p| new.contains(*p));
                    let mut set = set.map(|port| InPortRef {
                        node: user.node.clone(),
                        port: port.clone(),
                    });
                    set.any(|to| !self.lets_go(&user.scope, &to))
                }
                false => (self.now.consumers(&user.scope, &user.node).iter())
                    .any(|(to, from)| new.contains(from) && !self.lets_go(&user.scope, to)),
            };
            if used {
                return Some(format!("{} uses a new one", user.node));
            }
        }
        None
    }

    fn build(&mut self) -> GraphDoc {
        let (before, after, now) = (self.before, self.after, self.now);
        let mut doc = now.clone();
        for id in &self.subs_gone {
            doc.subgraphs.remove(id);
            doc.layout.0.remove(id.as_str());
        }
        for (id, sub) in &before.subgraphs {
            if !after.subgraphs.contains_key(id) && !now.subgraphs.contains_key(id) {
                doc.subgraphs.insert(id.clone(), sub.clone());
                let scope = Scope::Subgraph(id.clone());
                *doc.scope_layout_mut(&scope) =
                    before.scope_layout(&scope).cloned().unwrap_or_default();
            }
        }
        for (scope, id) in &self.gone {
            if let Some(nodes) = doc.scope_nodes_mut(scope) {
                nodes.remove(id);
            }
            doc.scope_layout_mut(scope).nodes.remove(id);
        }
        // First the nodes, then their links: each can need another that comes back too.
        for (scope, id) in self.back.clone() {
            let Some(was) = before.node(&scope, &id) else {
                continue;
            };
            let mut node = was.clone();
            node.inputs
                .retain(|_, input| matches!(input, Input::Const { .. }));
            if let Some(nodes) = doc.scope_nodes_mut(&scope) {
                nodes.insert(id.clone(), node);
            }
            let place = before.scope_layout(&scope).and_then(|l| l.nodes.get(&id));
            if let Some(place) = place {
                let layout = doc.scope_layout_mut(&scope);
                layout.nodes.insert(id.clone(), place.clone());
            }
        }
        for (scope, id) in self.back.clone() {
            let links = before.node(&scope, &id).map(|n| n.inputs.clone());
            for (port, input) in links.into_iter().flatten() {
                if matches!(input, Input::Link { .. }) {
                    self.put(&mut doc, &scope, &id, BTreeMap::from([(port, input)]), &[]);
                }
            }
        }
        for scope in self.shared() {
            self.sockets_back(&mut doc, &scope);
            let nodes = before
                .scope_nodes(&scope)
                .into_iter()
                .flat_map(|n| n.iter());
            for (id, b) in nodes {
                let (Some(a), Some(n)) = (after.node(&scope, id), now.node(&scope, id)) else {
                    // The user took it away since: nothing of it is left to put back.
                    if after.node(&scope, id).is_some_and(|a| a != b) {
                        self.keep(&scope, id, "it is gone");
                    }
                    continue;
                };
                self.node_back(&mut doc, &scope, id, [b, a, n]);
            }
            self.layout_back(&mut doc, &scope);
        }
        self.rest_back(&mut doc);
        session::normalize(&mut doc);
        doc
    }

    fn sockets_back(&mut self, doc: &mut GraphDoc, scope: &Scope) {
        let Scope::Subgraph(id) = scope else {
            return;
        };
        let [b, a, n] = [self.before, self.after, self.now].map(|d| &d.subgraphs[id]);
        let Some(sub) = doc.subgraphs.get_mut(id) else {
            return;
        };
        if self.sockets.contains(&(id.clone(), true)) {
            sub.inputs.clone_from(&b.inputs);
        }
        let mut lost = Vec::new();
        if self.sockets.contains(&(id.clone(), false)) {
            sub.outputs.clone_from(&b.outputs);
            for o in &mut sub.outputs {
                if let Some(from) = o.from.take_if(|from| !self.there(scope, from)) {
                    lost.push((format!("$out:{}", o.name), format!("{} is gone", from.node)));
                }
            }
        }
        match turn(&b.title, &a.title, &n.title) {
            Turn::Back => sub.title.clone_from(&b.title),
            Turn::Stays => lost.push(("title".into(), CHANGED.into())),
            Turn::Still => {}
        }
        mapped([&b.extra, &a.extra], &mut sub.extra, |k| {
            lost.push((k.clone(), CHANGED.into()));
        });
        for (what, why) in lost {
            self.keep(scope, what, why);
        }
    }

    fn node_back(&mut self, doc: &mut GraphDoc, scope: &Scope, id: &NodeId, [b, a, n]: [&Node; 3]) {
        if b == a || n == b {
            return;
        }
        // Another type: its inputs mean something only together.
        if b.ty != a.ty {
            if n != a {
                self.keep(scope, id, CHANGED);
            }
            // Why one that is as the edit left it stays was said already.
            if !self.retyped.contains(&(scope.clone(), id.clone())) {
                return;
            }
            if let Some(node) = doc.node_mut(scope, id) {
                *node = b.clone();
                node.inputs.clear();
            }
            for (port, input) in b.inputs.clone() {
                self.put(doc, scope, id, BTreeMap::from([(port, input)]), &[]);
            }
            return;
        }
        let mut stays: Vec<String> = Vec::new();
        if let Some(node) = doc.node_mut(scope, id) {
            match turn(&b.title, &a.title, &n.title) {
                Turn::Back => node.title.clone_from(&b.title),
                Turn::Stays => stays.push("title".into()),
                Turn::Still => {}
            }
            match turn(&b.mode, &a.mode, &n.mode) {
                Turn::Back => node.mode = b.mode,
                Turn::Stays => stays.push("mode".into()),
                Turn::Still => {}
            }
            mapped([&b.props, &a.props], &mut node.props, |k| {
                stays.push(format!("props.{k}"));
            });
            mapped([&b.extra, &a.extra], &mut node.extra, |k| {
                stays.push(k.clone())
            });
        }
        for what in stays {
            self.keep(scope, format!("{what} of {id}"), CHANGED);
        }
        let ports = b.inputs.keys().chain(a.inputs.keys());
        let groups: BTreeSet<Group> = ports.map(|p| group(b, a, p)).collect();
        for group in groups {
            let [was, left, is] = [b, a, n].map(|node| parts(node, &group));
            match turn(&was, &left, &is) {
                Turn::Still => {}
                Turn::Stays => {
                    let port = match &group {
                        Group::One(port) => port.as_str(),
                        Group::All(base) => base,
                    };
                    self.keep(scope, format!("{id}:{port}"), CHANGED);
                }
                Turn::Back => {
                    let old: Vec<PortName> = is.keys().cloned().collect();
                    self.put(doc, scope, id, was, &old);
                }
            }
        }
    }

    /// Gives a node these inputs in the place of `old`. A link that cannot be made again leaves things as they are.
    fn put(
        &mut self,
        doc: &mut GraphDoc,
        scope: &Scope,
        id: &NodeId,
        inputs: BTreeMap<PortName, Input>,
        old: &[PortName],
    ) {
        let first = inputs.keys().next().or(old.first()).cloned();
        let Some(what) = first.map(|port| format!("{id}:{port}")) else {
            return;
        };
        for input in inputs.values() {
            let Input::Link { from } = input else {
                continue;
            };
            let why = if !self.there(scope, from) {
                format!("{} is gone", from.node)
            } else if from.node == *id || path(&adjacency(doc, scope), id, &from.node).is_some() {
                "its old link would make a loop now".into()
            } else {
                continue;
            };
            self.keep(scope, what, why);
            // What it reads now can be one of the nodes that go.
            let gone: Vec<NodeId> = (self.gone.iter())
                .filter(|(s, _)| s == scope)
                .map(|(_, id)| id.clone())
                .collect();
            if let Some(node) = doc.node_mut(scope, id) {
                node.inputs
                    .retain(|_, i| !matches!(i, Input::Link { from } if gone.contains(&from.node)));
            }
            return;
        }
        if let Some(node) = doc.node_mut(scope, id) {
            node.inputs.retain(|port, _| !old.contains(port));
            node.inputs.extend(inputs);
        }
    }

    /// Places, frames, notes and the ways of links.
    fn layout_back(&mut self, doc: &mut GraphDoc, scope: &Scope) {
        let [mut b, mut a] = [self.before, self.after].map(|d| places(d.scope_layout(scope)));
        let nodes = doc.scope_nodes(scope).cloned().unwrap_or_default();
        // The places of nodes that come and go went with them.
        for l in [&mut b, &mut a] {
            let both = |id: &NodeId| {
                [self.before, self.after]
                    .iter()
                    .all(|d| d.node(scope, id).is_some())
            };
            l.nodes.retain(|id, _| both(id) && nodes.contains_key(id));
        }
        let mut stays: Vec<String> = Vec::new();
        let layout = doc.scope_layout_mut(scope);
        mapped([&b.nodes, &a.nodes], &mut layout.nodes, |id| {
            stays.push(format!("the place of {id}"));
        });
        mapped([&b.reroutes, &a.reroutes], &mut layout.reroutes, |id| {
            stays.push(id.to_string())
        });
        mapped([&b.frames, &a.frames], &mut layout.frames, |id| {
            stays.push(id.to_string())
        });
        mapped([&b.notes, &a.notes], &mut layout.notes, |id| {
            stays.push(id.to_string())
        });
        mapped([&b.routes, &a.routes], &mut layout.routes, |to| {
            stays.push(format!("the way of {to}"));
        });
        mapped([&b.extra, &a.extra], &mut layout.extra, |k| {
            stays.push(k.clone())
        });
        let reroutes: BTreeSet<RerouteId> = layout.reroutes.keys().cloned().collect();
        layout.routes.retain(|to, via| {
            let to = to.parse::<InPortRef>();
            let there =
                to.is_ok_and(|to| to.node.is_subgraph_outputs() || nodes.contains_key(&to.node));
            there && via.iter().all(|r| reroutes.contains(r))
        });
        for what in stays {
            self.keep(scope, what, CHANGED);
        }
    }

    /// What belongs to the document as a whole.
    fn rest_back(&mut self, doc: &mut GraphDoc) {
        let (b, a) = (self.before, self.after);
        let mut stays: Vec<(String, String)> = Vec::new();
        {
            let nodes = doc.nodes.clone();
            let mut keep = |what: String, why: &str| {
                stays.push((format!("{what} of the interface"), why.to_owned()));
            };
            let on = |id: &NodeId| nodes.contains_key(id);
            named(
                [&b.interface.inputs, &a.interface.inputs],
                &mut doc.interface.inputs,
                |i| i.port.name.to_string(),
                |i| i.bind.iter().all(|to| on(&to.node)),
                &mut keep,
            );
            named(
                [&b.interface.outputs, &a.interface.outputs],
                &mut doc.interface.outputs,
                |o| o.name.to_string(),
                |o| on(&o.from.node),
                &mut keep,
            );
        }
        let mut keep = |what: &str| stays.push((what.to_owned(), CHANGED.to_owned()));
        macro_rules! field {
            ($($f:ident),*) => {$(
                match turn(&b.meta.$f, &a.meta.$f, &doc.meta.$f) {
                    Turn::Back => doc.meta.$f.clone_from(&b.meta.$f),
                    Turn::Stays => keep(stringify!($f)),
                    Turn::Still => {}
                }
            )*};
        }
        field!(title, description, tags, recipe);
        mapped([&b.meta.extra, &a.meta.extra], &mut doc.meta.extra, |k| {
            keep(k)
        });
        mapped(
            [&b.requires.plugins, &a.requires.plugins],
            &mut doc.requires.plugins,
            |k| keep(k),
        );
        mapped([&b.banks, &a.banks], &mut doc.banks, |k| {
            keep(&format!("bank {k}"))
        });
        let now = doc.assets.clone();
        mapped([&b.assets, &a.assets], &mut doc.assets, |k| {
            keep(&format!("@{k}"))
        });
        // A text that stays can still name an asset the edit brought.
        let without = std::mem::replace(&mut doc.assets, now.clone());
        let used = doc.asset_names_used();
        doc.assets = without;
        for (name, binding) in now {
            if used.contains(&name) && !doc.assets.contains_key(&name) {
                stays.push((format!("@{name}"), "a text still names it".into()));
                doc.assets.insert(name, binding);
            }
        }
        for (what, why) in stays {
            self.keep(&Scope::Root, what, why);
        }
    }
}

fn sockets_word(input: bool) -> &'static str {
    match input {
        true => "the inputs",
        false => "the outputs",
    }
}

/// The inputs that go back together: one alone, or every part of a list whose number the edit changed, because the parts
/// move up when one goes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Group {
    One(PortName),
    All(String),
}

fn group(before: &Node, after: &Node, port: &PortName) -> Group {
    let base = port.base();
    if base == port.as_str() {
        return Group::One(port.clone());
    }
    let parts = |node: &Node| -> Vec<PortName> {
        let all = node.inputs.keys().filter(|p| p.base() == base);
        all.cloned().collect()
    };
    match parts(before) == parts(after) {
        true => Group::One(port.clone()),
        false => Group::All(base.to_owned()),
    }
}

fn parts(node: &Node, group: &Group) -> BTreeMap<PortName, Input> {
    let inside = |port: &PortName| match group {
        Group::One(one) => one == port,
        Group::All(base) => port.base() == base && port.as_str() != base,
    };
    let all = node.inputs.iter().filter(|(port, _)| inside(port));
    all.map(|(port, input)| (port.clone(), input.clone()))
        .collect()
}

/// The ops that make `to` of `from`, for a trusted transaction.
pub(crate) fn ops(from: &GraphDoc, to: &GraphDoc) -> Vec<EditOp> {
    let scopes: BTreeSet<Scope> = from.scopes().chain(to.scopes()).collect();
    let mut differ: Vec<ScopeSnapshot> = Vec::new();
    for scope in scopes {
        let (was, is) = (
            apply::snapshot_scope(from, &scope),
            apply::snapshot_scope(to, &scope),
        );
        if was != is {
            differ.push(is);
        }
    }
    let interface = (from.interface != to.interface).then(|| to.interface.clone());
    let mut ops = Vec::new();
    if !differ.is_empty() || interface.is_some() {
        ops.push(EditOp::Restore {
            scopes: differ,
            interface,
        });
    }
    if from.meta != to.meta {
        ops.push(EditOp::SetMeta {
            meta: to.meta.clone(),
        });
    }
    if from.requires.plugins != to.requires.plugins {
        ops.push(EditOp::SetRequires {
            plugins: to.requires.plugins.clone(),
        });
    }
    let banks: BTreeSet<&String> = from.banks.keys().chain(to.banks.keys()).collect();
    for name in banks
        .into_iter()
        .filter(|n| from.banks.get(*n) != to.banks.get(*n))
    {
        ops.push(EditOp::SetBank {
            name: name.clone(),
            bank: to.banks.get(name).cloned(),
        });
    }
    for name in from.assets.keys().filter(|n| !to.assets.contains_key(*n)) {
        ops.push(EditOp::UnbindAsset { name: name.clone() });
    }
    for (name, b) in &to.assets {
        if from.assets.get(name) != Some(b) {
            ops.push(EditOp::BindAsset {
                name: name.clone(),
                id: b.id.clone(),
                version: b.version,
                asset: Some(b.clone()),
            });
        }
    }
    ops
}
