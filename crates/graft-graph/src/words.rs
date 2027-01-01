//! Typing in a text of a large workflow. An edit that changes the words of one text moves no wire and no type, so what
//! changed and what became a problem follow from the nodes that read the text: the others need no second look.

use crate::typer::Typer;
use crate::*;
use graft_types::*;

/// The words of one text changed and nothing else but the assets that names mean.
#[derive(Clone, Debug, PartialEq)]
pub struct WordsChanged {
    pub scope: Scope,
    pub to: InPortRef,
    /// The nodes whose problems can be others now, with their problems before and after.
    pub nodes: Vec<(Scope, NodeId)>,
    pub was: Vec<Diagnostic>,
    pub is: Vec<Diagnostic>,
}

/// The one node that differs, with what it was and is. None when nodes came, went, or several differ.
fn the_one<'a>(
    before: &'a NodeMap,
    after: &'a NodeMap,
) -> Option<Option<(&'a NodeId, &'a Node, &'a Node)>> {
    let mut found = None;
    for item in before.diff(after) {
        match item {
            imbl::ordmap::DiffItem::Update { old, new } if found.is_none() => {
                found = Some((new.0, old.1, new.1));
            }
            _ => return None,
        }
    }
    Some(found)
}

fn words(input: Option<&Input>) -> Option<Option<&str>> {
    match input {
        None => Some(None),
        Some(Input::Const { value }) => value.as_str().map(Some),
        Some(Input::Link { .. }) => None,
    }
}

/// The text of a node that differs, when nothing else of the node does.
fn the_text(old: &Node, new: &Node) -> Option<PortName> {
    let rest = Node {
        inputs: old.inputs.clone(),
        ..new.clone()
    };
    if rest != *old {
        return None;
    }
    let ports = old.inputs.keys().chain(new.inputs.keys());
    let mut differ = ports.filter(|p| old.inputs.get(*p) != new.inputs.get(*p));
    let port = differ.next()?.clone();
    let alone = differ.all(|p| *p == port);
    let is_text = |n: &Node| words(n.inputs.get(&port)).is_some();
    (alone && is_text(old) && is_text(new)).then_some(port)
}

/// Whether the workflows are the same but for their nodes and the assets that names mean.
fn same_around(a: &GraphDoc, b: &GraphDoc) -> bool {
    let groups = |d: &GraphDoc| d.subgraphs.len();
    (&a.id, &a.meta, &a.requires, &a.interface) == (&b.id, &b.meta, &b.requires, &b.interface)
        && a.banks == b.banks
        && a.extra == b.extra
        && a.layout == b.layout
        && groups(a) == groups(b)
}

fn mentions(doc: &GraphDoc) -> impl Iterator<Item = (Scope, NodeId)> + '_ {
    let says = |n: &Node| {
        let mut texts = n.inputs.values().map(|i| words(Some(i)).flatten());
        texts.any(|t| t.is_some_and(|t| t.contains('@')))
    };
    doc.scopes().flat_map(move |scope| {
        let nodes = doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter());
        let ids: Vec<NodeId> = nodes
            .filter(|(_, n)| says(n))
            .map(|(id, _)| id.clone())
            .collect();
        ids.into_iter().map(move |id| (scope.clone(), id))
    })
}

pub(crate) fn changed(
    before: &GraphDoc,
    after: &GraphDoc,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
) -> Option<WordsChanged> {
    // A text inside a subgraph can be what its call shows: that takes the long way.
    if !same_around(before, after) || before.subgraphs != after.subgraphs {
        return None;
    }
    let (id, old, new) = the_one(&before.nodes, &after.nodes)??;
    let port = the_text(old, new)?;
    let scope = Scope::Root;
    let (was, is) = (
        Typer::new(before, specs, models),
        Typer::new(after, specs, models),
    );
    let spec = is.instance_spec(new)?;
    let hint = spec
        .input_port(&port)
        .filter(|p| p.ty.concrete() == Some(&Type::String))?;
    let is_text = matches!(
        hint.widget,
        None | Some(WidgetHint::Prompt {} | WidgetHint::Text {})
    );
    // Its words decide nothing else: no ports, no wire by name, no body, no output that comes and goes.
    let plain = spec.ports_from.is_none()
        && crate::named::kind(&new.ty).is_none()
        && is.typing(&scope, id) == was.typing(&scope, id)
        && was.instance_spec(old).as_deref() == Some(&*spec);
    if !is_text || !plain {
        return None;
    }
    let mut nodes = vec![(scope.clone(), id.clone())];
    if before.assets != after.assets {
        nodes.extend(
            mentions(after)
                .filter(|n| *n != nodes[0])
                .collect::<Vec<_>>(),
        );
    }
    let of = |typer: &Typer| validate::problems_of(typer, &nodes, specs);
    Some(WordsChanged {
        to: InPortRef {
            node: id.clone(),
            port,
        },
        was: of(&was),
        is: of(&is),
        scope,
        nodes,
    })
}

impl WordsChanged {
    pub(crate) fn changes(&self, assets: bool) -> ChangeSet {
        ChangeSet {
            inputs_changed: vec![(self.scope.clone(), self.to.clone())],
            meta_changed: assets,
            ..ChangeSet::default()
        }
    }

    /// The warnings and errors that were not there before.
    pub(crate) fn news(&self) -> Vec<Diagnostic> {
        let new = self
            .is
            .iter()
            .filter(|d| d.severity >= Severity::Warning && !self.was.contains(d));
        new.cloned().collect()
    }
}

#[cfg(test)]
#[path = "words_tests.rs"]
mod tests;
