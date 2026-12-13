//! Subgraph ops: change a subgraph's interface, remove a subgraph.

use super::*;

fn all_scopes(w: &Work) -> Vec<Scope> {
    w.doc.scopes().collect()
}

/// Every call node of a subgraph: `(scope, node)`.
pub(super) fn callers(doc: &GraphDoc, id: &SubgraphId) -> Vec<(Scope, NodeId)> {
    doc.scopes()
        .flat_map(|s| {
            doc.subgraph_calls(&s)
                .filter(|(_, sg)| *sg == id)
                .map(|(n, _)| (s.clone(), n.clone()))
                .collect::<Vec<_>>()
        })
        .collect()
}

pub(super) fn set_interface(
    w: &mut Work,
    id: &SubgraphId,
    inputs: &[InterfacePort],
    outputs: &[SubgraphOutput],
) -> Result<Inverse, EditError> {
    let scope = Scope::Subgraph(id.clone());
    w.scope_ok(&scope)?;
    for (i, p) in inputs.iter().enumerate() {
        if !PortName::is_valid(p.name.as_str()) || p.name.as_str().contains('.') {
            return Err(w.bad(format!("{} is not a valid port name", p.name)));
        }
        if inputs[..i].iter().any(|q| q.name == p.name) {
            return Err(EditError::DuplicateId {
                id: p.name.to_string(),
            });
        }
    }
    for (i, o) in outputs.iter().enumerate() {
        if !PortName::is_valid(o.name.as_str()) || o.name.as_str().contains('.') {
            return Err(w.bad(format!("{} is not a valid port name", o.name)));
        }
        if outputs[..i].iter().any(|q| q.name == o.name) {
            return Err(EditError::DuplicateId {
                id: o.name.to_string(),
            });
        }
        if !w.trusted {
            let typer = w.typer();
            let (_, spec) = typer.node_spec(&scope, &o.from.node)?;
            if !spec.outputs.iter().any(|p| p.name == o.from.port) {
                return Err(EditError::UnknownPort {
                    node: o.from.node.clone(),
                    port: o.from.port.clone(),
                });
            }
        }
    }
    let undo = w.snapshot(&all_scopes(w), false);
    let gone_in: Vec<PortName> = w.doc.subgraphs[id]
        .inputs
        .iter()
        .map(|p| p.name.clone())
        .filter(|n| !inputs.iter().any(|p| &p.name == n))
        .collect();
    let gone_out: Vec<PortName> = w.doc.subgraphs[id]
        .outputs
        .iter()
        .map(|o| o.name.clone())
        .filter(|n| !outputs.iter().any(|o| &o.name == n))
        .collect();
    if let Some(sg) = w.doc.subgraphs.get_mut(id) {
        sg.inputs = inputs.to_vec();
        sg.outputs = outputs.to_vec();
        for_each_node_mut(&mut sg.nodes, |_, node| {
            node.inputs.retain(|_, i| !matches!(i, Input::Link { from } if from.node.is_subgraph_inputs() && gone_in.contains(&from.port)))
        });
    }
    // Calls lose the inputs that no longer exist, and their consumers the outputs that went.
    for (scope, call) in callers(&w.doc, id) {
        if let Some(n) = w.doc.node_mut(&scope, &call) {
            n.inputs
                .retain(|port, _| inputs.iter().any(|p| &p.name == port));
        }
        for (to, port) in w.doc.consumers(&scope, &call) {
            if gone_out.contains(&port)
                && let Some(n) = w.doc.node_mut(&scope, &to.node)
            {
                n.inputs.remove(&to.port);
            }
        }
    }
    Ok(vec![undo])
}

pub(super) fn remove(w: &mut Work, id: &SubgraphId) -> Result<Inverse, EditError> {
    let scope = Scope::Subgraph(id.clone());
    w.scope_ok(&scope)?;
    if let Some((s, n)) = callers(&w.doc, id).first() {
        return Err(w.bad(format!(
            "subgraph {id} is still called by {n} in {s}; expand or remove the call first"
        )));
    }
    let undo = w.snapshot(std::slice::from_ref(&scope), false);
    w.doc.subgraphs.remove(id);
    w.doc.layout.0.remove(&scope.layout_key());
    Ok(vec![undo])
}
