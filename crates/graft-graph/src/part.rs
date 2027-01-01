//! Parts of a workflow: which nodes a question means, what they are linked to outside, where their subgraphs are called,
//! and the value every input has in the end.

use crate::sockets::subgraph_users;
use crate::trace::{At, Place, Walk, known_value, levels};
use crate::typer::Typer;
use crate::*;
use graft_types::*;
use std::collections::{BTreeMap, BTreeSet};

/// The part of `doc` that `query` asks for. `active`: the nodes a run takes now, for a query that wants only those.
pub fn read_part(
    doc: &GraphDoc,
    revision: Revision,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
    query: &GraphQuery,
    active: Option<&BTreeSet<Place>>,
) -> Result<GraphPart, String> {
    let typer = Typer::new(doc, specs, models);
    let traced = query.upstream.is_some() || query.downstream.is_some();
    let range = scopes_of(doc, query, traced)?;
    let mut shown: BTreeSet<Place> = BTreeSet::new();
    for scope in &range {
        let nodes = doc.scope_nodes(scope).into_iter().flat_map(|n| n.keys());
        shown.extend(nodes.map(|id| (scope.clone(), id.clone())));
    }
    if !query.nodes.is_empty() {
        for id in &query.nodes {
            if !shown.iter().any(|(_, n)| n.as_str() == id) {
                return Err(format!("no node {id} in this part of the workflow"));
            }
        }
        shown.retain(|(_, n)| query.nodes.iter().any(|id| id == n.as_str()));
    }
    if !query.types.is_empty() {
        shown.retain(|(s, n)| {
            let node = doc.node(s, n);
            node.is_some_and(|n| query.types.iter().any(|t| is_type(&n.ty, t)))
        });
    }
    if let Some(at) = &query.upstream {
        let (scope, start, own) = start(&typer, query.scope.as_ref(), at, true)?;
        let mut found = Walk::up(doc).from(&scope, start);
        found.extend(own);
        shown.retain(|p| found.contains(p));
    }
    if let Some(at) = &query.downstream {
        let (scope, start, own) = start(&typer, query.scope.as_ref(), at, false)?;
        let mut found = Walk::down(doc).from(&scope, start);
        found.extend(own);
        shown.retain(|p| found.contains(p));
    }
    if let Some(find) = query.find {
        let found = found(&typer, find);
        shown.retain(|p| found.contains(p));
    }
    if let Some(active) = active {
        shown.retain(|p| active.contains(p));
    }
    Ok(GraphPart {
        revision,
        cut: cut(doc, &shown),
        scopes: places(doc, &shown),
        values: match query.values {
            true => values(&typer, &shown),
            false => BTreeMap::new(),
        },
        graph: only(doc, &shown),
    })
}

/// The scopes the question is about. Where a walk starts is no limit for it, unless a depth is given too.
fn scopes_of(doc: &GraphDoc, query: &GraphQuery, traced: bool) -> Result<Vec<Scope>, String> {
    if let Some(scope) = query.scope.as_ref().filter(|s| !doc.has_scope(s)) {
        let known: Vec<&str> = doc
            .subgraphs
            .keys()
            .map(|id| id.as_str())
            .take(20)
            .collect();
        return Err(format!(
            "unknown scope {scope}: this workflow has root{}{}",
            if known.is_empty() { "" } else { ", " },
            known.join(", ")
        ));
    }
    if query.depth.is_none() && (query.scope.is_none() || traced) {
        return Ok(doc.scopes().collect());
    }
    let top = query.scope.clone().unwrap_or(Scope::Root);
    let most = query.depth.unwrap_or(u32::MAX);
    let inside = levels(doc, &top).into_iter();
    let inside = inside.filter(|(_, level)| *level <= most);
    Ok(std::iter::once(top.clone())
        .chain(inside.map(|(id, _)| Scope::Subgraph(id)))
        .collect())
}

/// A type as an agent writes it: in full, without the version, or its name alone.
fn is_type(ty: &NodeTypeRef, asked: &str) -> bool {
    match ty {
        NodeTypeRef::Subgraph(id) => asked.strip_prefix("@sub/").unwrap_or(asked) == id.as_str(),
        NodeTypeRef::Plugin { plugin, name, .. } => match asked.split_once('/') {
            Some((of, n)) => of.split('@').next() == Some(plugin.as_str()) && n == name,
            None => name.eq_ignore_ascii_case(asked),
        },
    }
}

/// Where a walk begins: the scope, the ports it goes on from, and the node itself.
#[allow(clippy::type_complexity)]
fn start(
    typer: &Typer,
    scope: Option<&Scope>,
    asked: &str,
    up: bool,
) -> Result<(Scope, Vec<At>, Option<Place>), String> {
    let doc = typer.doc;
    let (id, port) = match asked.split_once(':') {
        Some((id, port)) => (NodeId::new(id), Some(PortName::new(port))),
        None => (NodeId::new(asked), None),
    };
    let scope = match scope {
        Some(scope) => scope.clone(),
        None if doc.node(&Scope::Root, &id).is_some() => Scope::Root,
        None => {
            let all: Vec<Scope> = doc
                .scopes()
                .filter(|s| doc.node(s, &id).is_some())
                .collect();
            match all.as_slice() {
                [one] => one.clone(),
                [] => {
                    return Err(format!(
                        "no node {id}: a socket of a subgraph needs its scope"
                    ));
                }
                many => {
                    let names: Vec<String> = many.iter().take(8).map(ToString::to_string).collect();
                    return Err(format!(
                        "{id} is in several scopes ({}): give scope",
                        names.join(", ")
                    ));
                }
            }
        }
    };
    if id.is_subgraph_inputs() || id.is_subgraph_outputs() {
        let Some(port) = port.filter(|_| !scope.is_root()) else {
            return Err(format!(
                "{asked}: a socket is $in:name or $out:name in the scope of its subgraph"
            ));
        };
        return Ok((scope, vec![(id, Some(port))], None));
    }
    let node = doc
        .node(&scope, &id)
        .ok_or_else(|| format!("no node {id} in {scope}"))?;
    let own = Some((scope.clone(), id.clone()));
    let Some(port) = port else {
        return Ok((scope, vec![(id, None)], own));
    };
    let spec = typer.instance_spec(node);
    let (mut input, mut output) = (node.inputs.contains_key(&port), false);
    if let Some(spec) = &spec {
        input |= spec.input_port(&port).is_some();
        output = spec.outputs.iter().any(|o| o.name == port);
    }
    // A name that is an input and an output: the one the walk leaves the node by.
    match (up, input, output) {
        (_, false, false) if spec.is_some() => Err(format!("{id} has no port {port}")),
        (true, true, _) => {
            let from = match node.inputs.get(&port) {
                Some(Input::Link { from }) => vec![(from.node.clone(), Some(from.port.clone()))],
                _ => Vec::new(),
            };
            Ok((scope, from, own))
        }
        (false, _, true) => {
            let to = doc.consumers(&scope, &id).into_iter();
            let to = to.filter(|(_, from)| *from == port);
            let to = to.map(|(to, _)| (to.node, Some(to.port))).collect();
            Ok((scope, to, own))
        }
        _ => Ok((scope, vec![(id, Some(port))], own)),
    }
}

fn found(typer: &Typer, find: Find) -> BTreeSet<Place> {
    let doc = typer.doc;
    let all = doc.scopes().flat_map(|scope| {
        let nodes = doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter());
        nodes.map(move |(id, node)| ((scope.clone(), id.clone()), node))
    });
    let spec = |node: &Node| typer.instance_spec(node);
    match find {
        Find::Files => file_sites(doc, typer.specs(), typer.models())
            .into_iter()
            .map(|site| (site.scope, site.to.node))
            .collect(),
        Find::Models => {
            let loads = |ty: &TypeExpr| {
                matches!(ty.concrete(), Some(Type::ModelFile(_) | Type::ModelDir(_)))
            };
            all.filter(|(_, n)| spec(n).is_some_and(|s| s.inputs.iter().any(|p| loads(&p.ty))))
                .map(|(place, _)| place)
                .collect()
        }
        Find::Outputs => all
            .filter(|(_, n)| spec(n).is_some_and(|s| s.output_node))
            .map(|(place, _)| place)
            .collect(),
        Find::Effects => all
            .filter(|(_, n)| spec(n).is_some_and(|s| s.effect.is_some()))
            .map(|(place, _)| place)
            .collect(),
        Find::Off => all
            .filter(|((scope, id), _)| {
                let mode = doc.effective_mode(scope, id);
                mode.is_some_and(|m| !m.is_active())
            })
            .map(|(place, _)| place)
            .collect(),
        Find::Unconnected => {
            let read = read_by_outputs(typer);
            all.map(|(place, _)| place)
                .filter(|place| !read.contains(place))
                .collect()
        }
    }
}

/// The nodes that do something in the end: outputs and effects in the scopes the top graph uses, what they read, the
/// nodes that run a subgraph with one of them, and what the interface gives out.
fn read_by_outputs(typer: &Typer) -> BTreeSet<Place> {
    let doc = typer.doc;
    let used = levels(doc, &Scope::Root).into_keys().map(Scope::Subgraph);
    let mut walk = Walk::up(doc);
    let mut read = BTreeSet::new();
    let mut ends: BTreeSet<Scope> = BTreeSet::new();
    for scope in std::iter::once(Scope::Root).chain(used) {
        let nodes = doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter());
        let ending = |n: &Node| {
            let spec = typer.instance_spec(n);
            spec.is_some_and(|s| s.output_node || s.effect.is_some())
        };
        let start: Vec<At> = nodes
            .filter(|(_, n)| ending(n))
            .map(|(id, _)| (id.clone(), None))
            .collect();
        if !start.is_empty() {
            ends.insert(scope.clone());
            read.extend(walk.from(&scope, start));
        }
    }
    let given = doc.interface.outputs.iter();
    let given = given.map(|o| (o.from.node.clone(), Some(o.from.port.clone())));
    read.extend(walk.from(&Scope::Root, given.collect()));
    let mut todo: Vec<Scope> = ends.into_iter().collect();
    let mut seen = BTreeSet::new();
    while let Some(scope) = todo.pop() {
        let Scope::Subgraph(id) = &scope else {
            continue;
        };
        if !seen.insert(id.clone()) {
            continue;
        }
        for user in subgraph_users(doc, id) {
            read.insert((user.scope.clone(), user.node));
            todo.push(user.scope);
        }
    }
    read
}

fn cut(doc: &GraphDoc, shown: &BTreeSet<Place>) -> Vec<CutLink> {
    let scopes: BTreeSet<&Scope> = shown.iter().map(|(s, _)| s).collect();
    let mut out = Vec::new();
    for scope in scopes {
        // The sockets of a subgraph are there with it.
        let there = |id: &NodeId| {
            id.is_subgraph_inputs()
                || id.is_subgraph_outputs()
                || shown.contains(&(scope.clone(), id.clone()))
        };
        let given = match scope {
            Scope::Subgraph(id) => doc.subgraphs.get(id).map(|s| s.outputs.as_slice()),
            Scope::Root => None,
        };
        let given = given.into_iter().flatten().filter_map(|o| {
            let to = InPortRef {
                node: NodeId::new(NodeId::SUBGRAPH_OUTPUTS),
                port: o.name.clone(),
            };
            Some((to, o.from.as_ref()?))
        });
        for (to, from) in doc.links(scope).chain(given) {
            let (gives, takes) = (there(&from.node), there(&to.node));
            // A node that is left out and reads a socket is no link of the part.
            let node = |id: &NodeId| !id.is_subgraph_inputs();
            if gives != takes && (takes || node(&from.node)) {
                out.push(CutLink {
                    scope: scope.clone(),
                    from: from.clone(),
                    to,
                });
            }
        }
    }
    out
}

fn places(doc: &GraphDoc, shown: &BTreeSet<Place>) -> Vec<ScopePlace> {
    let scopes: BTreeSet<&Scope> = shown.iter().map(|(s, _)| s).collect();
    let ids = scopes.into_iter().filter_map(|s| match s {
        Scope::Root => None,
        Scope::Subgraph(id) => Some(id),
    });
    ids.map(|id| ScopePlace {
        scope: Scope::Subgraph(id.clone()),
        title: doc
            .subgraphs
            .get(id)
            .map(|s| s.title.clone())
            .unwrap_or_default(),
        called_by: (subgraph_users(doc, id).into_iter())
            .map(|u| CallPlace {
                scope: u.scope,
                node: u.node,
            })
            .collect(),
    })
    .collect()
}

/// The document with these nodes only, and of the rest what belongs to them.
fn only(doc: &GraphDoc, shown: &BTreeSet<Place>) -> GraphDoc {
    let has = |scope: &Scope, id: &NodeId| shown.contains(&(scope.clone(), id.clone()));
    let mut out = doc.clone();
    out.requires = Requires::default();
    out.banks.clear();
    out.extra.clear();
    out.subgraphs.retain(|id, _| {
        let scope = Scope::Subgraph(id.clone());
        shown.iter().any(|(s, _)| *s == scope)
    });
    for scope in out.scopes().collect::<Vec<_>>() {
        if let Some(nodes) = out.scope_nodes_mut(&scope) {
            let left: Vec<NodeId> = nodes
                .keys()
                .filter(|id| !has(&scope, id))
                .cloned()
                .collect();
            for id in left {
                nodes.remove(&id);
            }
        }
    }
    let root = |id: &NodeId| has(&Scope::Root, id);
    (out.interface.inputs).retain(|i| i.bind.iter().any(|b| root(&b.node)));
    out.interface.outputs.retain(|o| root(&o.from.node));
    out.drop_unused_assets();
    let kept: BTreeSet<String> = out.scopes().map(|s| s.to_string()).collect();
    out.layout.0.retain(|scope, _| kept.contains(scope));
    for scope in out.scopes().collect::<Vec<_>>() {
        let Some(mut layout) = out.scope_layout(&scope).cloned() else {
            continue;
        };
        let nodes = shown.iter().filter(|(s, _)| *s == scope);
        let framed: BTreeSet<FrameId> = nodes
            .flat_map(|(_, id)| layout.frames_of(id))
            .map(|(id, _)| id.clone())
            .collect();
        layout.frames.retain(|id, _| framed.contains(id));
        layout.nodes.retain(|id, _| has(&scope, id));
        let to = |route: &String| route.parse::<InPortRef>().ok();
        layout
            .routes
            .retain(|route, _| to(route).is_some_and(|to| has(&scope, &to.node)));
        layout.notes.clear();
        *out.scope_layout_mut(&scope) = layout;
    }
    out
}

fn values(
    typer: &Typer,
    shown: &BTreeSet<Place>,
) -> BTreeMap<String, BTreeMap<NodeId, BTreeMap<PortName, InputValue>>> {
    let mut out: BTreeMap<String, BTreeMap<NodeId, _>> = BTreeMap::new();
    for (scope, id) in shown {
        if let Some(node) = typer.doc.node(scope, id) {
            let of = out.entry(scope.to_string()).or_default();
            of.insert(id.clone(), values_of(typer, scope, node));
        }
    }
    out
}

/// The value of every input of a node: its own, that of its link, or the default.
fn values_of(typer: &Typer, scope: &Scope, node: &Node) -> BTreeMap<PortName, InputValue> {
    let given = node.inputs.iter().map(|(port, input)| {
        let value = match input {
            Input::Const { value } => InputValue {
                is: ValueFrom::Own,
                from: None,
                value: Some(value.clone()),
            },
            Input::Link { from } => InputValue {
                is: ValueFrom::Link,
                from: Some(from.clone()),
                value: known_value(typer.doc, scope, from, &mut Vec::new(), &mut 0),
            },
        };
        (port.clone(), value)
    });
    let mut out: BTreeMap<PortName, InputValue> = given.collect();
    let spec = typer.instance_spec(node);
    for port in spec.iter().flat_map(|s| &s.inputs) {
        if port.variadic.is_none() && !out.contains_key(&port.name) {
            let value = InputValue {
                is: ValueFrom::Default,
                from: None,
                value: port.default.clone(),
            };
            out.insert(port.name.clone(), value);
        }
    }
    out
}

/// A subgraph of a document, by its id: its sockets and what they lead to inside, the subgraphs it uses, and every node
/// that runs it with the values it gets there.
pub fn describe_subgraph(
    doc: &GraphDoc,
    revision: Revision,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
    id: &SubgraphId,
) -> Option<SubgraphAbout> {
    let sub = doc.subgraphs.get(id)?;
    let typer = Typer::new(doc, specs, models);
    let scope = Scope::Subgraph(id.clone());
    let read = doc.consumers(&scope, &NodeId::new(NodeId::SUBGRAPH_INPUTS));
    let inputs = sub.inputs.iter().map(|i| SubgraphSocket {
        name: i.name.clone(),
        r#type: i.ty.clone(),
        label: i.label.clone(),
        default: i.default.clone(),
        inner: (read.iter())
            .filter(|(_, port)| *port == i.name)
            .map(|(to, _)| to.to_string())
            .collect(),
    });
    let outputs = sub.outputs.iter().map(|o| SubgraphSocket {
        name: o.name.clone(),
        r#type: o.ty.clone(),
        label: o.label.clone(),
        default: None,
        inner: o.from.iter().map(ToString::to_string).collect(),
    });
    let calls = subgraph_users(doc, id).into_iter().filter_map(|user| {
        let node = doc.node(&user.scope, &user.node)?;
        let mut all = values_of(&typer, &user.scope, node);
        let named = sub.inputs.iter().map(|i| &i.name);
        let shown = named.filter(|name| user.shows(true, name.as_str()));
        Some(SubgraphUse {
            inputs: shown
                .filter_map(|name| Some((name.clone(), all.remove(name)?)))
                .collect(),
            scope: user.scope,
            node: user.node,
        })
    });
    Some(SubgraphAbout {
        r#type: format!("@sub/{id}"),
        id: id.clone(),
        title: sub.title.clone(),
        revision,
        inputs: inputs.collect(),
        outputs: outputs.collect(),
        inside: levels(doc, &scope).into_keys().collect(),
        calls: calls.collect(),
    })
}
