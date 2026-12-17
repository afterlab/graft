//! The parts of a list input (a variadic port): which positions a node shows, what they are called, which
//! one is free, and the message when there are too few. The canvas, the edit ops, validation and the
//! compiler all ask here, so they count alike: from 0, as `{0}` in a template and a Switch's index do.

use crate::{Input, Node};
use graft_types::*;
use std::collections::BTreeMap;

/// Past this many positions only the parts a document stores are listed (`values.4000000000` in a
/// hand-written document must not become four billion rows).
const MOST_SHOWN: u32 = 512;

/// The `names` input of String template: what its values are called inside the braces.
const NAMES: &str = "names";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Naming {
    /// String template: `{0}`, or the name the `names` input gives.
    Braces,
    /// Switch: the index that selects it.
    Index,
    Plain,
}

/// One list input of one node instance.
#[derive(Clone, Debug)]
pub struct Parts {
    base: String,
    rule: Variadic,
    /// Position to "holds a value or a wire", for every position the node stores.
    stored: BTreeMap<u32, bool>,
    noun: String,
    naming: Naming,
    names: Vec<String>,
}

impl Parts {
    /// The parts of `port` on a document node; `None` when the port is not a list.
    pub fn of(node: &Node, port: &PortSpec) -> Option<Self> {
        let filled = |i: &Input| !matches!(i, Input::Const { value } if value.is_null());
        let names = match node.inputs.get(&PortName::new(NAMES)) {
            Some(Input::Const { value }) => value.as_str(),
            _ => None,
        };
        let stored = node.inputs.iter().map(|(k, v)| (k, filled(v)));
        Self::new(&node.ty, port, stored, names)
    }

    /// The parts of `port` given every input the node has and whether it holds anything.
    pub fn new<'a>(
        ty: &NodeTypeRef,
        port: &PortSpec,
        inputs: impl Iterator<Item = (&'a PortName, bool)>,
        names: Option<&str>,
    ) -> Option<Self> {
        let rule = port.variadic?;
        let base = port.name.as_str().to_owned();
        let stored = inputs
            .filter(|(k, _)| k.base() == base)
            .filter_map(|(k, filled)| Some((k.variadic_index()?, filled)))
            .collect();
        let naming = match ty {
            NodeTypeRef::Plugin { plugin, name, .. } if plugin.as_str() == crate::named::PLUGIN => {
                match name.as_str() {
                    "StringTemplate" => Naming::Braces,
                    "Switch" => Naming::Index,
                    _ => Naming::Plain,
                }
            }
            _ => Naming::Plain,
        };
        let names = names
            .filter(|_| naming == Naming::Braces)
            .map(|n| n.split(',').map(|s| s.trim().to_owned()).collect())
            .unwrap_or_default();
        Some(Self {
            noun: noun(port),
            base,
            rule,
            stored,
            naming,
            names,
        })
    }

    /// How many positions a node shows at least: its minimum, and never none.
    pub fn floor(&self) -> u32 {
        let least = self.rule.min.max(1);
        self.rule.max.map_or(least, |m| least.min(m.max(1)))
    }

    /// One past the highest position in use, and at least [`Self::floor`].
    pub fn count(&self) -> u32 {
        let used = self
            .stored
            .last_key_value()
            .map_or(0, |(i, _)| i.saturating_add(1));
        used.max(self.floor())
    }

    /// Every position the node shows: 0 to the highest one in use, and at least the minimum.
    pub fn shown(&self) -> Vec<u32> {
        let n = self.count();
        if n <= MOST_SHOWN {
            return (0..n).collect();
        }
        let mut out: Vec<u32> = (0..self.floor())
            .chain(self.stored.keys().copied())
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The input of position `i`: `parts.2`.
    pub fn port(&self, i: u32) -> PortName {
        PortName::new(format!("{}.{i}", self.base))
    }

    /// True while nothing is typed into or wired to position `i`.
    pub fn is_empty(&self, i: u32) -> bool {
        !self.stored.get(&i).copied().unwrap_or(false)
    }

    fn filled(&self) -> u32 {
        self.stored.values().filter(|f| **f).count() as u32
    }

    /// The position "Add" makes; `None` at the maximum.
    pub fn next(&self) -> Option<u32> {
        let n = self.count();
        (n < u32::MAX && self.rule.max.is_none_or(|m| n < m)).then_some(n)
    }

    /// The first position nothing is on, or the one after the last; `None` when the list is full.
    pub fn first_free(&self) -> Option<u32> {
        if self.rule.max.is_some_and(|m| self.filled() >= m) {
            return None;
        }
        self.shown()
            .into_iter()
            .find(|i| self.is_empty(*i))
            .or_else(|| self.next())
    }

    /// Whether a part can go: the node keeps its minimum.
    pub fn removable(&self) -> bool {
        self.count() > self.floor()
    }

    /// What one part is: "part", "value", "image".
    pub fn noun(&self) -> &str {
        &self.noun
    }

    /// The name a String template gives position `i`.
    pub fn given_name(&self, i: u32) -> Option<&str> {
        self.names
            .get(i as usize)
            .map(String::as_str)
            .filter(|n| !n.is_empty())
    }

    /// What position `i` is called on the card and in messages: "Part 2", "Index 0", "{subject}".
    pub fn label(&self, i: u32) -> String {
        match self.naming {
            Naming::Braces => match self.given_name(i) {
                Some(n) => format!("{{{n}}}"),
                None => format!("{{{i}}}"),
            },
            Naming::Index => format!("Index {i}"),
            Naming::Plain => format!("{} {i}", capital(&self.noun)),
        }
    }

    /// "Wan MAGREF takes at most 8 references".
    pub fn full(&self, title: &str) -> String {
        let most = self.rule.max.unwrap_or(u32::MAX);
        format!("{title} takes at most {}", self.counted(most))
    }

    /// "2 values": the fewest the node takes.
    pub fn least(&self) -> String {
        self.counted(self.rule.min)
    }

    /// Why the node cannot run when fewer than its minimum hold anything: the first empty part and
    /// "Value 1 is empty: And needs at least 2 values".
    pub fn missing(&self, title: &str) -> Option<(PortName, String)> {
        if self.filled() >= self.rule.min {
            return None;
        }
        let i = self.shown().into_iter().find(|i| self.is_empty(*i))?;
        let need = self.counted(self.rule.min);
        Some((
            self.port(i),
            format!("{} is empty: {title} needs at least {need}", self.label(i)),
        ))
    }

    /// "1 part", "2 values".
    fn counted(&self, n: u32) -> String {
        match n {
            1 => format!("1 {}", self.noun),
            _ => format!("{n} {}", plural(&self.noun)),
        }
    }
}

/// What one part of a port is called: its label or name in the singular, and the type for the ports
/// that are only called "items".
fn noun(port: &PortSpec) -> String {
    let name = port
        .label
        .as_deref()
        .unwrap_or_else(|| port.name.as_str())
        .trim()
        .replace('_', " ")
        .to_lowercase();
    if name == "items" {
        let of = match &port.ty {
            TypeExpr::Concrete(Type::Image) => "image",
            TypeExpr::Concrete(t) => match t.to_string().split('<').next() {
                Some("Latent") => "latent",
                Some("Conditioning") => "conditioning",
                _ => "item",
            },
            e => match e.to_string().split('<').next() {
                Some("Latent") => "latent",
                Some("Conditioning") => "conditioning",
                _ => "item",
            },
        };
        return of.to_owned();
    }
    singular(&name)
}

fn singular(word: &str) -> String {
    for (many, one) in [("ies", "y"), ("sses", "ss"), ("xes", "x"), ("ches", "ch")] {
        if let Some(stem) = word.strip_suffix(many) {
            return format!("{stem}{one}");
        }
    }
    match word.strip_suffix('s') {
        Some(stem) if !stem.is_empty() && !stem.ends_with('s') => stem.to_owned(),
        _ => word.to_owned(),
    }
}

fn plural(word: &str) -> String {
    if word.ends_with('x') || word.ends_with('s') || word.ends_with("ch") {
        return format!("{word}es");
    }
    match word.strip_suffix('y') {
        Some(stem) if !stem.ends_with(['a', 'e', 'i', 'o', 'u']) => format!("{stem}ies"),
        _ => format!("{word}s"),
    }
}

fn capital(word: &str) -> String {
    let mut c = word.chars();
    c.next()
        .map(|f| f.to_uppercase().to_string() + c.as_str())
        .unwrap_or_default()
}

/// What a wire leaves behind on an input: an empty part keeps its place in the list, any other input
/// falls back to its constant or default (`None`).
pub(crate) fn left_behind(port: &PortName) -> Option<Input> {
    port.variadic_index().map(|_| Input::Const {
        value: serde_json::Value::Null,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parts(ty: &str, port: serde_json::Value, inputs: serde_json::Value) -> Parts {
        let node: Node = serde_json::from_value(json!({"type": ty, "inputs": inputs})).unwrap();
        let port: PortSpec = serde_json::from_value(port).unwrap();
        Parts::of(&node, &port).unwrap()
    }

    #[test]
    fn positions_count_from_zero_and_keep_the_minimum() {
        let and = json!({"name": "values", "ty": "Bool", "variadic": {"min": 2}});
        let p = |inputs| parts("graft.std@1.0/And", and.clone(), inputs);
        assert_eq!(p(json!({})).shown(), [0, 1]);
        assert_eq!(p(json!({"values.0": {"value": true}})).shown(), [0, 1]);
        // Saved by a version that counted from 1.
        let old = p(json!({"values.1": {"value": true}, "values.2": {"value": true}}));
        assert_eq!(old.shown(), [0, 1, 2]);
        assert_eq!((old.first_free(), old.next()), (Some(0), Some(3)));
        assert!(old.missing("And").is_none());
        let one = p(json!({"values.0": {"value": true}, "values.2": {"value": null}}));
        let (port, why) = one.missing("And").unwrap();
        assert_eq!(port.as_str(), "values.1");
        assert_eq!(why, "Value 1 is empty: And needs at least 2 values");
    }

    #[test]
    fn a_full_list_has_no_next_part() {
        let refs = json!({"name": "references", "ty": "Image", "variadic": {"min": 1, "max": 2}});
        let p = |inputs| parts("graft.core@1.0/WanMagrefToVideo", refs.clone(), inputs);
        assert_eq!(p(json!({})).next(), Some(1));
        let full = p(json!({"references.0": {"from": "a:b"}, "references.1": {"value": null}}));
        assert_eq!((full.next(), full.first_free()), (None, Some(1)));
        assert_eq!(full.full("Magref"), "Magref takes at most 2 references");
    }

    #[test]
    fn labels_match_what_the_node_uses() {
        let values = json!({"name": "values", "ty": "String", "variadic": {"min": 0}});
        let t = |inputs| parts("graft.std@1.0/StringTemplate", values.clone(), inputs);
        let named = t(json!({"names": {"value": "subject, , style"}}));
        assert_eq!(
            [
                named.label(0),
                named.label(1),
                named.label(2),
                named.label(3)
            ],
            ["{subject}", "{1}", "{style}", "{3}"]
        );
        assert_eq!(t(json!({})).floor(), 1);
        let s = parts("graft.std@1.0/Switch", values, json!({}));
        assert_eq!(s.label(0), "Index 0");
        let items = |ty: &str| json!({"name": "items", "ty": ty, "variadic": {"min": 1}});
        let label = |ty| parts("graft.core@1.0/Any", items(ty), json!({})).label(0);
        assert_eq!(
            [
                label("Image"),
                label("Conditioning<A>"),
                label("Latent<A>"),
                label("T")
            ],
            ["Image 0", "Conditioning 0", "Latent 0", "Item 0"]
        );
        let boxes = json!({"name": "boxes", "ty": "String", "variadic": {"min": 2}});
        let boxes = parts("x.y@1.0/Z", boxes, json!({}));
        assert!(
            boxes
                .missing("Z")
                .unwrap()
                .1
                .ends_with("needs at least 2 boxes")
        );
    }

    #[test]
    fn a_huge_index_does_not_become_a_huge_list() {
        let values = json!({"name": "values", "ty": "String", "variadic": {"min": 1}});
        let p = parts(
            "graft.std@1.0/StringConcat",
            values,
            json!({"values.4294967295": {"value": "x"}}),
        );
        assert_eq!(p.shown(), [0, 4_294_967_295]);
        assert_eq!(p.next(), None);
    }
}
