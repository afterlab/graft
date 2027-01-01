//! The `assets` table of a workflow: which "@name" in its texts means an asset (`docs/contracts/graph-format.md`, Assets).
//!
//! Only names in the table count. One enters it when it is written or picked: [`crate::Session::with_assets`] compares
//! the texts before and after an edit and binds what is new in the same step. An "@word" that was there before stays text;
//! when its name gets bound for another place it is marked `\@word`, so that it still is.

use crate::{Bank, EditOp, GraphDoc, Input, Node, Scope};
use graft_types::asset_names::{KnownNames, NameUse, find_names, free_name, name_key};
use graft_types::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The table: the name in this workflow to the asset and version it means.
pub type AssetTable = BTreeMap<String, AssetBinding>;

/// The input of the Asset node that holds the name.
pub const NODE_NAME: &str = "asset";

/// Whether a type is the Asset node.
pub fn is_asset_node(ty: &NodeTypeRef) -> bool {
    matches!(ty, NodeTypeRef::Plugin { plugin, name, .. } if plugin.as_str() == "graft.std" && name == "Asset")
}

/// The names of a table with the labels of their files.
pub fn known(table: &AssetTable) -> KnownNames {
    KnownNames::new(
        table
            .iter()
            .map(|(name, b)| (name, b.files.iter().map(|f| f.label.as_str()))),
    )
}

/// The entry of a name, whatever case it is written in.
pub fn entry<'a>(table: &'a AssetTable, name: &str) -> Option<(&'a String, &'a AssetBinding)> {
    let key = name_key(name.trim().trim_start_matches('@'));
    table.iter().find(|(n, _)| name_key(n) == key)
}

/// Where a text of a document is.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Site {
    /// An input; the index in a list.
    Input(Scope, NodeId, PortName, Option<usize>),
    /// An entry of an embedded bank.
    Bank(String, usize),
}

fn strings(value: &Value) -> Vec<(Option<usize>, &str)> {
    match value {
        Value::String(s) => vec![(None, s)],
        Value::Array(items) => (items.iter().enumerate())
            .filter_map(|(i, v)| Some((Some(i), v.as_str()?)))
            .collect(),
        _ => Vec::new(),
    }
}

/// Every text with an @ in it.
fn texts(doc: &GraphDoc) -> Vec<(Site, &str)> {
    let mut out = Vec::new();
    for scope in doc.scopes() {
        for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            for (port, input) in &node.inputs {
                let Input::Const { value } = input else {
                    continue;
                };
                for (i, text) in strings(value) {
                    let site = Site::Input(scope.clone(), id.clone(), port.clone(), i);
                    out.push((site, text));
                }
            }
        }
    }
    for (name, bank) in &doc.banks {
        if let Bank::Embedded { entries, .. } = bank {
            let entries = entries.iter().enumerate();
            out.extend(entries.map(|(i, e)| (Site::Bank(name.clone(), i), e.as_str())));
        }
    }
    out.retain(|(_, text)| text.contains('@'));
    out
}

/// The names the Asset nodes hold.
fn node_names(doc: &GraphDoc) -> Vec<(Scope, NodeId, String)> {
    let mut out = Vec::new();
    for scope in doc.scopes() {
        for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            if let Some(name) = node_name(node) {
                out.push((scope.clone(), id.clone(), name.to_owned()));
            }
        }
    }
    out
}

fn node_name(node: &Node) -> Option<&str> {
    if !is_asset_node(&node.ty) {
        return None;
    }
    match node.inputs.get(&PortName::new(NODE_NAME))? {
        Input::Const { value } => value.as_str().filter(|n| !n.trim().is_empty()),
        Input::Link { .. } => None,
    }
}

/// Changes texts of the nodes in place.
fn change_nodes(nodes: &mut crate::NodeMap, change: &mut dyn FnMut(&str) -> Option<String>) {
    crate::for_each_node_mut(nodes, |_, node| {
        for input in node.inputs.values_mut() {
            let Input::Const { value } = input else {
                continue;
            };
            match value {
                Value::String(s) => {
                    if let Some(new) = change(s) {
                        *s = new;
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        if let Value::String(s) = item
                            && let Some(new) = change(s)
                        {
                            *s = new;
                        }
                    }
                }
                _ => {}
            }
        }
    });
}

/// The text with some of its mentions written another way.
fn rewritten(
    text: &str,
    known: &KnownNames,
    mut new: impl FnMut(&NameUse) -> Option<String>,
) -> Option<String> {
    let mut out = String::new();
    let mut at = 0;
    for mention in find_names(text, known) {
        if let Some(words) = new(&mention) {
            out.push_str(&text[at..mention.range.start]);
            out.push_str(&words);
            at = mention.range.end;
        }
    }
    (at > 0).then(|| out + &text[at..])
}

/// `\@mira`: a mention that is to stay text.
fn escaped(text: &str, known: &KnownNames) -> Option<String> {
    rewritten(text, known, |m| {
        (!m.escaped).then(|| format!("\\{}", &text[m.range.clone()]))
    })
}

impl GraphDoc {
    /// The names of the table that a text or an Asset node uses.
    pub fn asset_names_used(&self) -> BTreeSet<String> {
        if self.assets.is_empty() {
            return BTreeSet::new();
        }
        let known = known(&self.assets);
        let mut out: BTreeSet<String> = (texts(self).into_iter())
            .flat_map(|(_, text)| find_names(text, &known))
            .map(|m| m.name)
            .collect();
        for (_, _, name) in node_names(self) {
            out.extend(entry(&self.assets, &name).map(|(n, _)| n.clone()));
        }
        out
    }

    /// The document as it is saved: names nothing uses are left out of the table.
    pub fn drop_unused_assets(&mut self) {
        let used = self.asset_names_used();
        self.assets.retain(|name, _| used.contains(name));
    }
}

/// Whether every name of the library in `text` means an asset of the workflow already, so that writing it binds none.
pub(crate) fn all_bound(text: &str, library: &KnownNames, table: &AssetTable) -> bool {
    let own = known(table);
    let names = find_names(text, library);
    names
        .iter()
        .all(|m| m.escaped || own.get(&m.name).is_some())
}

/// What binds the names an edit wrote: `find` gives the library's name and binding of a word.
pub(crate) fn binding_ops(
    before: &GraphDoc,
    after: &GraphDoc,
    library: &KnownNames,
    find: &dyn Fn(&str) -> Option<AssetBinding>,
) -> Vec<EditOp> {
    // Names of the table mean what they mean there; only others can be new.
    let own = known(&after.assets);
    let old_texts: HashMap<Site, &str> = texts(before).into_iter().collect();
    let old_words: BTreeSet<&str> = old_texts.values().copied().collect();
    let mut new: BTreeSet<String> = BTreeSet::new();
    let mut stays: Vec<(Site, NameUse)> = Vec::new();
    for (site, text) in texts(after) {
        let was = old_texts.get(&site).copied().unwrap_or_default();
        let changed = changed_range(was, text);
        let olds = find_names(was, library);
        // The same mention, before the change or after it.
        let was_there = |m: &NameUse| {
            let at = if m.range.end <= changed.start {
                m.range.start
            } else if m.range.start >= changed.end {
                (m.range.start + was.len()).saturating_sub(text.len())
            } else {
                return false;
            };
            olds.iter().any(|o| o.range.start == at && o.name == m.name)
        };
        for m in find_names(text, library) {
            if m.escaped || own.get(&m.name).is_some() {
                continue;
            }
            let fresh = !old_words.contains(text) && !was_there(&m);
            if fresh {
                new.insert(m.name);
            } else {
                stays.push((site.clone(), m));
            }
        }
    }
    let old_nodes: BTreeSet<_> = node_names(before).into_iter().collect();
    for (scope, id, name) in node_names(after) {
        let known = library.get(name.trim().trim_start_matches('@'));
        if let Some(name) = known.filter(|n| own.get(n).is_none())
            && !old_nodes.contains(&(scope, id, name.to_owned()))
        {
            new.insert(name.to_owned());
        }
    }
    let mut ops = Vec::new();
    let mut bound = Vec::new();
    for name in new {
        let Some(mut binding) = find(&name) else {
            continue;
        };
        // One workflow holds one version of an asset, also under a second name.
        let have = after.assets.values().find(|b| b.id == binding.id);
        if let Some(have) = have {
            binding = have.clone();
        }
        ops.push(EditOp::BindAsset {
            name: name.clone(),
            id: binding.id.clone(),
            version: binding.version,
            asset: Some(binding),
        });
        bound.push(name);
    }
    stays.retain(|(_, m)| bound.contains(&m.name));
    ops.extend(stay_text(after, &stays));
    ops
}

/// The edits that mark mentions as plain text.
fn stay_text(doc: &GraphDoc, stays: &[(Site, NameUse)]) -> Vec<EditOp> {
    // Of each input the item, when it holds a list, and the place in the text.
    type Places = Vec<(Option<usize>, usize)>;
    let mut by_input: BTreeMap<(Scope, NodeId, PortName), Places> = BTreeMap::new();
    let mut by_bank: BTreeMap<&String, Vec<(usize, usize)>> = BTreeMap::new();
    for (site, m) in stays {
        match site {
            Site::Input(scope, node, port, i) => by_input
                .entry((scope.clone(), node.clone(), port.clone()))
                .or_default()
                .push((*i, m.range.start)),
            Site::Bank(name, i) => by_bank.entry(name).or_default().push((*i, m.range.start)),
        }
    }
    // From the end of each text, so that the places before stay where they are.
    let mark = |text: &mut String, at: &mut Vec<usize>| {
        at.sort_unstable();
        at.iter().rev().for_each(|at| text.insert(*at, '\\'));
    };
    let mut ops = Vec::new();
    for ((scope, node, port), places) in by_input {
        let Some(Input::Const { value }) =
            (doc.node(&scope, &node)).and_then(|n| n.inputs.get(&port))
        else {
            continue;
        };
        let mut value = value.clone();
        let at = |i: Option<usize>| -> Vec<usize> {
            let mine = places.iter().filter(|(k, _)| *k == i);
            mine.map(|(_, at)| *at).collect()
        };
        match &mut value {
            Value::String(s) => mark(s, &mut at(None)),
            Value::Array(items) => {
                for (i, item) in items.iter_mut().enumerate() {
                    if let Value::String(s) = item {
                        mark(s, &mut at(Some(i)));
                    }
                }
            }
            _ => {}
        }
        let to = InPortRef { node, port };
        ops.push(EditOp::SetInput { scope, to, value });
    }
    for (name, places) in by_bank {
        let Some(mut bank) = doc.banks.get(name).cloned() else {
            continue;
        };
        if let Bank::Embedded { entries, .. } = &mut bank {
            for (i, entry) in entries.iter_mut().enumerate() {
                let mine = places.iter().filter(|(k, _)| *k == i);
                mark(entry, &mut mine.map(|(_, at)| *at).collect());
            }
        }
        ops.push(EditOp::SetBank {
            name: name.clone(),
            bank: Some(bank),
        });
    }
    ops
}

/// The bytes of `new` that differ from `old` (empty at the place where something was only taken out).
fn changed_range(old: &str, new: &str) -> std::ops::Range<usize> {
    let same = |a: (char, char)| a.0 == a.1;
    let head: usize = (old.chars().zip(new.chars()))
        .take_while(|c| same(*c))
        .map(|(c, _)| c.len_utf8())
        .sum();
    let tail: usize = (old[head..].chars().rev().zip(new[head..].chars().rev()))
        .take_while(|c| same(*c))
        .map(|(c, _)| c.len_utf8())
        .sum();
    head..new.len() - tail
}

impl GraphDoc {
    /// The names of `known` that the document's own texts write.
    pub fn names_written(&self, known: &KnownNames) -> BTreeSet<String> {
        let all = texts(self).into_iter();
        all.flat_map(|(_, text)| find_names(text, known))
            .map(|m| m.name)
            .collect()
    }

    /// Binds the names that the values of one run write (`--set`, `--input`). What reads like one of them elsewhere in the
    /// document was text and stays it.
    pub fn bind_for_run<'a>(
        &mut self,
        values: impl IntoIterator<Item = &'a Value>,
        library: &KnownNames,
        find: &dyn Fn(&str) -> Option<AssetBinding>,
    ) {
        let own = known(&self.assets);
        let mut new = AssetTable::new();
        for (_, text) in values.into_iter().flat_map(strings) {
            for m in find_names(text, library) {
                if !m.escaped
                    && own.get(&m.name).is_none()
                    && let Some(binding) = find(&m.name)
                {
                    let have = self.assets.values().find(|b| b.id == binding.id);
                    new.insert(m.name, have.cloned().unwrap_or(binding));
                }
            }
        }
        if !new.is_empty() {
            keep_as_text(self, &new);
            self.assets.extend(new);
        }
    }
}

impl GraphDoc {
    /// The edits that make every "@from" of the document mean the asset of `binding`, called `to` from now on: in the texts,
    /// the banks and the Asset nodes. `to` is a name the table does not have for another asset. What reads "@to" already
    /// was text and stays it.
    pub fn swap_asset(&self, from: &str, to: &str, binding: &AssetBinding) -> Vec<EditOp> {
        let Some((from, _)) = entry(&self.assets, from) else {
            return Vec::new();
        };
        let mut ops = vec![EditOp::BindAsset {
            name: to.to_owned(),
            id: binding.id.clone(),
            version: binding.version,
            asset: Some(binding.clone()),
        }];
        if name_key(from) == name_key(to) {
            return ops;
        }
        let is_new = entry(&self.assets, to).is_none();
        let names = [(from.as_str(), true), (to, is_new)];
        let words = names.iter().filter(|n| n.1).map(|(name, _)| {
            let of = self.assets.get(*name).unwrap_or(binding);
            (*name, of.files.iter().map(|f| f.label.as_str()))
        });
        let words = KnownNames::new(words);
        let has = |label: &str| binding.files.iter().any(|f| f.label == label);
        let change = |text: &str| {
            rewritten(text, &words, |m| match m.name == *from {
                _ if m.escaped => None,
                true => Some(match m.file.as_deref().filter(|l| has(l)) {
                    Some(label) => format!("@{to}.{label}"),
                    None => format!("@{to}"),
                }),
                false => Some(format!("\\{}", &text[m.range.clone()])),
            })
        };
        ops.extend(self.text_ops(change));
        let new_name = to.to_owned();
        for (scope, node, name) in node_names(self) {
            if entry(&self.assets, &name).is_none_or(|(n, _)| n != from) {
                continue;
            }
            let to = InPortRef {
                node,
                port: PortName::new(NODE_NAME),
            };
            let value = Value::String(new_name.clone());
            ops.push(EditOp::SetInput { scope, to, value });
        }
        ops.push(EditOp::UnbindAsset { name: from.clone() });
        ops
    }

    /// The edits that make "@name" plain words in one text. It leaves the table when nothing else uses it; else this text gets
    /// "\@name".
    pub fn asset_as_words(&self, scope: &Scope, at: &InPortRef, name: &str) -> Vec<EditOp> {
        let Some((name, binding)) = entry(&self.assets, name) else {
            return Vec::new();
        };
        let labels = binding.files.iter().map(|f| f.label.as_str());
        let words = KnownNames::new([(name.as_str(), labels)]);
        let here = |site: &Site| matches!(site, Site::Input(s, n, p, _) if s == scope && *n == at.node && *p == at.port);
        let used = texts(self).into_iter().any(|(site, text)| {
            !here(&site) && find_names(text, &words).iter().any(|m| !m.escaped)
        });
        let nodes = node_names(self).into_iter();
        let mut nodes = nodes.filter_map(|(.., n)| entry(&self.assets, &n).map(|(n, _)| n));
        if !used && !nodes.any(|n| n == name) {
            return vec![EditOp::UnbindAsset { name: name.clone() }];
        }
        let Some(Input::Const { value }) =
            (self.node(scope, &at.node)).and_then(|n| n.inputs.get(&at.port))
        else {
            return Vec::new();
        };
        let new = changed(value, &|text| escaped(text, &words));
        let op = new.map(|value| EditOp::SetInput {
            scope: scope.clone(),
            to: at.clone(),
            value,
        });
        op.into_iter().collect()
    }

    /// The edits that change every text `change` has something else for.
    fn text_ops(&self, change: impl Fn(&str) -> Option<String>) -> Vec<EditOp> {
        let mut ops = Vec::new();
        for scope in self.scopes() {
            for (id, node) in self.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
                for (port, input) in &node.inputs {
                    let Input::Const { value } = input else {
                        continue;
                    };
                    if is_asset_node(&node.ty) && port.as_str() == NODE_NAME {
                        continue;
                    }
                    if let Some(value) = changed(value, &change) {
                        let to = InPortRef {
                            node: id.clone(),
                            port: port.clone(),
                        };
                        let scope = scope.clone();
                        ops.push(EditOp::SetInput { scope, to, value });
                    }
                }
            }
        }
        for (name, bank) in &self.banks {
            let mut bank = bank.clone();
            let mut new = false;
            if let Bank::Embedded { entries, .. } = &mut bank {
                for entry in entries.iter_mut() {
                    if let Some(text) = change(entry) {
                        (*entry, new) = (text, true);
                    }
                }
            }
            if new {
                ops.push(EditOp::SetBank {
                    name: name.clone(),
                    bank: Some(bank),
                });
            }
        }
        ops
    }
}

/// A value with its texts changed; none when nothing is.
fn changed(value: &Value, change: &impl Fn(&str) -> Option<String>) -> Option<Value> {
    match value {
        Value::String(s) => change(s).map(Value::String),
        Value::Array(items) => {
            let new: Vec<Option<Value>> = items.iter().map(|v| changed_text(v, change)).collect();
            new.iter().any(Option::is_some).then(|| {
                let pairs = new.into_iter().zip(items);
                Value::Array(
                    pairs
                        .map(|(n, old)| n.unwrap_or_else(|| old.clone()))
                        .collect(),
                )
            })
        }
        _ => None,
    }
}

fn changed_text(value: &Value, change: &impl Fn(&str) -> Option<String>) -> Option<Value> {
    change(value.as_str()?).map(Value::String)
}

/// Fits the names of what is pasted to those of the document: an asset the document has already goes by its name there, a
/// name another asset has becomes `mira_2`. What is left in `theirs` is new to the document.
pub(crate) fn fit_names(
    theirs: &mut AssetTable,
    ours: &AssetTable,
    scopes: &mut [&mut crate::NodeMap],
) {
    let mut names: BTreeMap<String, String> = BTreeMap::new();
    let mut taken: BTreeSet<String> = ours
        .keys()
        .chain(theirs.keys())
        .map(|n| name_key(n))
        .collect();
    for (name, binding) in &*theirs {
        let same = |b: &AssetBinding| b.id == binding.id;
        let mine = entry(ours, name);
        let to = if mine.is_some_and(|(_, b)| same(b)) {
            continue;
        } else if let Some((other, _)) = ours.iter().find(|(_, b)| same(b)) {
            other.clone()
        } else if mine.is_some() {
            let free = free_name(name, |key| taken.contains(key));
            taken.insert(name_key(&free));
            free
        } else {
            continue;
        };
        names.insert(name.clone(), to);
    }
    if !names.is_empty() {
        let words = known(theirs);
        let mut change = |text: &str| {
            rewritten(text, &words, |m| {
                let to = names.get(&m.name).filter(|_| !m.escaped)?;
                let label = m.file.as_ref().map(|f| format!(".{f}"));
                Some(format!("@{to}{}", label.unwrap_or_default()))
            })
        };
        for nodes in scopes {
            change_nodes(nodes, &mut change);
            crate::for_each_node_mut(nodes, |_, node| {
                let new = node_name(node)
                    .and_then(|n| entry(theirs, n))
                    .and_then(|(n, _)| names.get(n));
                if let Some(new) = new.cloned() {
                    let value = Value::String(new);
                    node.inputs
                        .insert(PortName::new(NODE_NAME), Input::Const { value });
                }
            });
        }
        for (from, to) in names {
            if let Some(binding) = theirs.remove(&from) {
                theirs.insert(to, binding);
            }
        }
    }
    theirs.retain(|name, _| entry(ours, name).is_none());
}

/// Marks what is written like one of these names as plain text, everywhere in the document.
pub(crate) fn keep_as_text(doc: &mut GraphDoc, names: &AssetTable) -> bool {
    let words = known(names);
    if !texts(doc)
        .iter()
        .any(|(_, t)| find_names(t, &words).iter().any(|m| !m.escaped))
    {
        return false;
    }
    let mut change = |text: &str| escaped(text, &words);
    change_nodes(&mut doc.nodes, &mut change);
    for sg in doc.subgraphs.values_mut() {
        change_nodes(&mut sg.nodes, &mut change);
    }
    true
}

/// The names of a table that these nodes use.
pub(crate) fn used_in<'a>(
    table: &AssetTable,
    scopes: impl IntoIterator<Item = &'a crate::NodeMap>,
) -> AssetTable {
    if table.is_empty() {
        return AssetTable::new();
    }
    let known = known(table);
    let mut used = BTreeSet::new();
    for node in scopes.into_iter().flat_map(|n| n.values()) {
        for input in node.inputs.values() {
            if let Input::Const { value } = input {
                let found = strings(value)
                    .into_iter()
                    .flat_map(|(_, s)| find_names(s, &known));
                used.extend(found.map(|m| m.name));
            }
        }
        used.extend(
            node_name(node)
                .and_then(|n| entry(table, n))
                .map(|(n, _)| n.clone()),
        );
    }
    let keep = table.iter().filter(|(n, _)| used.contains(*n));
    keep.map(|(n, b)| (n.clone(), b.clone())).collect()
}

#[cfg(test)]
#[path = "assets_tests.rs"]
mod tests;
