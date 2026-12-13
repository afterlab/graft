//! Turns a finished document into one edit transaction, the way an agent would build it.

use graft_graph::*;
use graft_types::*;
use std::collections::BTreeSet;

/// Every op needed to build `doc` from an empty document: metadata, nodes in dependency order with
/// their links, layout, reroutes, frames, routes and the interface.
pub fn transaction_from(doc: &GraphDoc, label: &str) -> Transaction {
    let root = Scope::Root;
    let mut ops = vec![
        EditOp::SetMeta {
            meta: doc.meta.clone(),
        },
        EditOp::SetRequires {
            plugins: doc.requires.plugins.clone(),
        },
    ];
    ops.extend(doc.banks.iter().map(|(name, bank)| EditOp::SetBank {
        name: name.clone(),
        bank: Some(bank.clone()),
    }));

    let mut done: BTreeSet<NodeId> = BTreeSet::new();
    let mut order = Vec::new();
    while done.len() < doc.nodes.len() {
        let before = done.len();
        for (id, node) in doc.nodes.iter() {
            let ready = node
                .inputs
                .values()
                .all(|i| !matches!(i, Input::Link { from } if !done.contains(&from.node)));
            if !done.contains(id) && ready {
                done.insert(id.clone());
                order.push(id.clone());
            }
        }
        assert!(done.len() > before, "the example graph has a cycle");
    }
    for id in &order {
        let n = &doc.nodes[id];
        ops.push(EditOp::AddNode {
            scope: root.clone(),
            id: Some(id.clone()),
            ty: n.ty.clone(),
            inputs: n.inputs.clone(),
            pos: None,
            title: n.title.clone(),
            props: n.props.clone(),
        });
        if !n.mode.is_active() {
            ops.push(EditOp::SetNodeMode {
                scope: root.clone(),
                ids: vec![id.clone()],
                mode: n.mode,
            });
        }
    }
    if let Some(l) = doc.scope_layout(&root) {
        ops.extend(l.nodes.iter().map(|(id, layout)| EditOp::SetNodeLayout {
            scope: root.clone(),
            id: id.clone(),
            layout: Some(layout.clone()),
        }));
        ops.extend(l.reroutes.iter().map(|(id, pos)| EditOp::AddReroute {
            scope: root.clone(),
            id: Some(id.clone()),
            pos: *pos,
        }));
        for (key, via) in &l.routes {
            ops.push(EditOp::SetRoute {
                scope: root.clone(),
                to: key.parse().expect("route key"),
                via: via.clone(),
            });
        }
        ops.extend(l.frames.iter().map(|(id, f)| EditOp::AddFrame {
            scope: root.clone(),
            id: Some(id.clone()),
            frame: f.clone(),
        }));
    }
    ops.extend(
        doc.interface
            .inputs
            .iter()
            .map(|input| EditOp::ExposeInput {
                input: input.clone(),
            }),
    );
    ops.extend(
        doc.interface
            .outputs
            .iter()
            .map(|output| EditOp::ExposeOutput {
                output: output.clone(),
            }),
    );
    Transaction {
        ops,
        label: Some(label.to_owned()),
        coalesce: None,
    }
}
