//! What an op is given before it runs: current names for the old ones it uses (`aliases` of node ids, ports and
//! choices), so undo and redo hold current names too, and the unknown fields of what it replaces, which an
//! edit made here says nothing about.

use super::*;
use crate::migrate::{current_type, migrate_document, spec_ref};

pub(super) fn complete(w: &Work, op: &mut EditOp) {
    use EditOp as E;
    match op {
        E::AddNode {
            scope, ty, inputs, ..
        } => add_node(w, scope, ty, inputs),
        E::Connect { scope, from, to } => {
            source(w, scope, from);
            input(w, scope, to);
        }
        E::Disconnect { scope, to }
        | E::ResetInput { scope, to }
        | E::RemoveVariadicPort { scope, to }
        | E::SetRoute { scope, to, .. } => input(w, scope, to),
        E::SetInput { scope, to, value } => {
            input(w, scope, to);
            if let Some(now) =
                port_spec(w, scope, to).and_then(|p| p.constraints.current_choice(value))
            {
                *value = now;
            }
        }
        E::InsertOnLink {
            scope, link, ty, ..
        } => {
            input(w, scope, link);
            *ty = current_type(w.specs, ty);
        }
        E::ChangeNodeVersion { to, .. } => *to = current_type(w.specs, to),
        E::ReplaceNode { ty, .. } => *ty = current_type(w.specs, ty),
        E::AddVariadicPort { scope, id, port } => {
            let mut to = InPortRef {
                node: id.clone(),
                port: port.clone(),
            };
            input(w, scope, &mut to);
            *port = to.port;
        }
        E::SetNodeLayout {
            scope,
            id,
            layout: Some(new),
        } => {
            if let Ok((_, spec)) = w.typer().node_spec(scope, id) {
                let now = |p: PortName| spec.renamed_input(&p).unwrap_or(p);
                let rows = std::mem::take(&mut new.rows).into_iter();
                new.rows = rows.map(|(p, h)| (now(p), h)).collect();
            }
            if let Some(old) = layout(w, scope).and_then(|l| l.nodes.get(id)) {
                keep_unknown(&old.extra, &mut new.extra);
            }
        }
        E::UpdateFrame {
            scope,
            id,
            frame: new,
        } => {
            if let Some(old) = layout(w, scope).and_then(|l| l.frames.get(id)) {
                keep_unknown(&old.extra, &mut new.extra);
            }
        }
        E::UpdateNote {
            scope,
            id,
            note: new,
        } => {
            if let Some(old) = layout(w, scope).and_then(|l| l.notes.get(id)) {
                keep_unknown(&old.extra, &mut new.extra);
            }
        }
        E::SetViewport {
            scope,
            viewport: new,
        } => {
            if let Some(old) = layout(w, scope).and_then(|l| l.viewport.as_ref()) {
                keep_unknown(&old.extra, &mut new.extra);
            }
        }
        E::SetMeta { meta } => {
            if let (Some(old), Some(new)) = (&w.doc.meta.recipe, &mut meta.recipe) {
                keep_unknown(&old.extra, &mut new.extra);
            }
        }
        E::SetSubgraphInterface {
            id,
            inputs,
            outputs,
            renamed_inputs,
            renamed_outputs,
        } => {
            let scope = Scope::Subgraph(id.clone());
            for o in outputs.iter_mut() {
                if let Some(from) = &mut o.from {
                    source(w, &scope, from);
                }
            }
            let Some(sg) = w.doc.subgraphs.get(id) else {
                return;
            };
            for old in &sg.inputs {
                let now = renamed_inputs.get(&old.name).unwrap_or(&old.name);
                if let Some(new) = inputs.iter_mut().find(|p| &p.name == now) {
                    keep_unknown(&old.extra, &mut new.extra);
                }
            }
            for old in &sg.outputs {
                let now = renamed_outputs.get(&old.name).unwrap_or(&old.name);
                if let Some(new) = outputs.iter_mut().find(|p| &p.name == now) {
                    keep_unknown(&old.extra, &mut new.extra);
                }
            }
        }
        E::ChangeSockets {
            id,
            add_inputs,
            add_outputs,
            ..
        } => {
            let scope = Scope::Subgraph(id.clone());
            for new in add_inputs {
                input(w, &scope, &mut new.to);
            }
            for new in add_outputs {
                source(w, &scope, &mut new.from);
            }
        }
        E::ExposeInput { input: field } => {
            for bind in &mut field.bind {
                input(w, &Scope::Root, bind);
                let Some(port) = port_spec(w, &Scope::Root, bind) else {
                    continue;
                };
                let default = &mut field.port.default;
                let now = default.as_ref();
                if let Some(now) = now.and_then(|v| port.constraints.current_choice(v)) {
                    *default = Some(now);
                }
            }
        }
        E::ExposeOutput { output } => source(w, &Scope::Root, &mut output.from),
        E::Paste { fragment, .. } => paste(w, fragment),
        _ => {}
    }
}

fn keep_unknown(old: &Extra, new: &mut Extra) {
    if new.is_empty() {
        new.clone_from(old);
    }
}

fn layout<'w>(w: &'w Work, scope: &Scope) -> Option<&'w ScopeLayout> {
    w.doc.scope_layout(scope)
}

fn port_spec(w: &Work, scope: &Scope, to: &InPortRef) -> Option<PortSpec> {
    let (_, spec) = w.typer().node_spec(scope, &to.node).ok()?;
    spec.input_port(&to.port).cloned()
}

/// An old port name of a node, where an input is meant.
fn input(w: &Work, scope: &Scope, to: &mut InPortRef) {
    if let Ok((_, spec)) = w.typer().node_spec(scope, &to.node)
        && let Some(now) = spec.renamed_input(&to.port)
    {
        to.port = now;
    }
}

fn source(w: &Work, scope: &Scope, from: &mut OutPortRef) {
    if let Some(node) = w.doc.node(scope, &from.node)
        && let Some(spec) = w.typer().declared_spec(node)
        && let Some(now) = spec.renamed_output(&from.port)
    {
        from.port = now;
    }
}

fn add_node(w: &Work, scope: &Scope, ty: &mut NodeTypeRef, inputs: &mut BTreeMap<PortName, Input>) {
    *ty = current_type(w.specs, ty);
    for value in inputs.values_mut() {
        if let Input::Link { from } = value {
            source(w, scope, from);
        }
    }
    let Some(spec) = w.typer().spec(ty) else {
        return;
    };
    let old: Vec<(PortName, PortName)> = inputs
        .keys()
        .filter_map(|p| Some((p.clone(), spec.renamed_input(p)?)))
        .collect();
    if let (false, NodeTypeRef::Plugin { plugin, .. }) = (old.is_empty(), &*ty) {
        *ty = spec_ref(plugin, &spec);
    }
    for (from, to) in old {
        if let Some(value) = inputs.remove(&from) {
            inputs.entry(to).or_insert(value);
        }
    }
    for (port, input) in inputs {
        if let Input::Const { value } = input
            && let Some(p) = spec.input_port(port)
            && let Some(now) = p.constraints.current_choice(value)
        {
            *value = now;
        }
    }
}

/// A fragment is brought up to date as the document it came from would be.
fn paste(w: &Work, fragment: &mut Fragment) {
    let mut doc = GraphDoc::new("");
    doc.nodes = fragment.nodes.clone();
    doc.subgraphs = fragment.subgraphs.clone();
    *doc.scope_layout_mut(&Scope::Root) = fragment.layout.clone();
    for (id, l) in &fragment.subgraph_layouts {
        doc.layout.0.insert(id.to_string(), l.clone());
    }
    if migrate_document(&mut doc, w.specs).is_empty() {
        return;
    }
    for (id, l) in &mut fragment.subgraph_layouts {
        if let Some(now) = doc.layout.0.remove(id.as_str()) {
            *l = now;
        }
    }
    fragment.layout = std::mem::take(doc.scope_layout_mut(&Scope::Root));
    fragment.nodes = doc.nodes;
    fragment.subgraphs = doc.subgraphs;
}
