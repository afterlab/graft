//! Node colour, lock, dissolve, rename and the group port names, through the one write path.
//!
//! `cargo run -p graft-graph --example layout_demo`: builds a small SDXL chain, colours a node (a
//! picker scrub coalesces into one undo step), locks it (moves, deletes, dissolves and position
//! changes are refused with `node.locked`), renames it, unlocks and dissolves it (the change set lists
//! the new links; undo restores the document exactly), migrates the interim `meta.locked_nodes`
//! storage into the layout, and groups a node to show the interface port names.

#[allow(unused)]
mod support;

use graft_graph::*;
use graft_types::*;
use serde_json::json;

const ROOT: Scope = Scope::Root;

fn id(s: &str) -> NodeId {
    NodeId::new(s)
}

fn tx(ops: Vec<EditOp>, label: &str, coalesce: Option<&str>) -> Transaction {
    Transaction {
        ops,
        label: Some(label.to_owned()),
        coalesce: coalesce.map(|k| CoalesceKey(k.to_owned())),
    }
}

fn add(node: &str, ty: &str, inputs: serde_json::Value, pos: [f32; 2]) -> EditOp {
    EditOp::AddNode {
        scope: ROOT,
        id: Some(id(node)),
        ty: ty.parse().expect("type ref"),
        inputs: serde_json::from_value(inputs).expect("inputs"),
        pos: Some(pos),
        title: None,
        props: Default::default(),
    }
}

fn links(doc: &GraphDoc) -> Vec<String> {
    doc.links(&ROOT)
        .map(|(to, from)| format!("{from} -> {to}"))
        .collect()
}

fn try_edit(s: &mut Session, label: &str, ops: Vec<EditOp>) {
    match s.apply(tx(ops, label, None), Origin::Ui, None) {
        Ok(a) => println!("  {label}: applied (revision {})", a.revision),
        Err(e) => println!("  {label}: refused: {e}"),
    }
}

fn layout_of(s: &Session, node: &str) -> String {
    let doc = s.snapshot();
    serde_json::to_string(
        &doc.scope_layout(&ROOT)
            .and_then(|l| l.nodes.get(&id(node)))
            .cloned(),
    )
    .unwrap_or_default()
}

fn main() {
    let (mut s, _) = support::session(GraphDoc::new("layout demo"));
    let ckpt = json!({"ckpt": {"value": {"name": "sdxl-base.safetensors", "kind": "checkpoint", "arch": "sdxl"}}});
    let built = s.apply(
        tx(
            vec![
                add("n_ckpt", "graft.core@1.0/LoadCheckpoint", ckpt, [0.0, 0.0]),
                add(
                    "n_lora",
                    "graft.core@1.0/LoadLoRA",
                    json!({"model": {"from": "n_ckpt:model"}, "clip": {"from": "n_ckpt:clip"},
                           "lora": {"value": {"name": "style.safetensors", "kind": "lora", "arch": "sdxl"}}}),
                    [320.0, 0.0],
                ),
                add("n_pos", "graft.core@1.0/TextEncodeSDXL", json!({"clip": {"from": "n_lora:clip"}, "text": {"value": "a lighthouse"}}), [640.0, 0.0]),
                add("n_lat", "graft.core@1.0/EmptyLatent", json!({}), [640.0, 200.0]),
                add(
                    "n_samp",
                    "graft.core@1.0/Sampler",
                    json!({"model": {"from": "n_lora:model"}, "positive": {"from": "n_pos:conditioning"},
                           "latent": {"from": "n_lat:latent"}, "seed": {"value": {"mode": "fixed", "value": 7}}}),
                    [960.0, 0.0],
                ),
            ],
            "Build chain",
            None,
        ),
        Origin::Ui,
        None,
    );
    println!(
        "1. built: revision {}",
        built.expect("chain builds").revision
    );
    for l in links(&s.snapshot()) {
        println!("   {l}");
    }

    println!(
        "\n2. colour (a picker scrub of three values with one coalesce key, then an invalid value)"
    );
    for c in ["label3", "label5", "#3A7BD5"] {
        let op = EditOp::SetNodeColor {
            scope: ROOT,
            ids: vec![id("n_lora")],
            color: Some(TokenName::new(c)),
        };
        s.apply(
            tx(vec![op], "Colour LoRA", Some("color:n_lora")),
            Origin::Ui,
            None,
        )
        .expect("colour");
    }
    s.end_coalescing();
    println!("   layout of n_lora: {}", layout_of(&s, "n_lora"));
    println!(
        "   history: {:?}",
        s.history()
            .labels()
            .iter()
            .map(|(l, _)| *l)
            .collect::<Vec<_>>()
    );
    try_edit(
        &mut s,
        "colour red!",
        vec![EditOp::SetNodeColor {
            scope: ROOT,
            ids: vec![id("n_lora")],
            color: Some(TokenName::new("red!")),
        }],
    );

    println!("\n3. lock n_lora, then try to move, delete, dissolve and reposition it");
    try_edit(
        &mut s,
        "lock",
        vec![EditOp::SetNodeLocked {
            scope: ROOT,
            ids: vec![id("n_lora")],
            locked: true,
        }],
    );
    println!("   layout of n_lora: {}", layout_of(&s, "n_lora"));
    try_edit(
        &mut s,
        "move",
        vec![EditOp::MoveNodes {
            scope: ROOT,
            ids: vec![id("n_ckpt"), id("n_lora")],
            delta: [40.0, 0.0],
        }],
    );
    try_edit(
        &mut s,
        "delete",
        vec![EditOp::RemoveNodes {
            scope: ROOT,
            ids: vec![id("n_lora")],
            reconnect: false,
        }],
    );
    try_edit(
        &mut s,
        "dissolve",
        vec![EditOp::DissolveNodes {
            scope: ROOT,
            ids: vec![id("n_lora")],
        }],
    );
    let moved = NodeLayout {
        pos: [0.0, 400.0],
        locked: true,
        ..NodeLayout::default()
    };
    try_edit(
        &mut s,
        "set_node_layout to a new position",
        vec![EditOp::SetNodeLayout {
            scope: ROOT,
            id: id("n_lora"),
            layout: Some(moved),
        }],
    );
    try_edit(
        &mut s,
        "rename (set_node_title)",
        vec![EditOp::SetNodeTitle {
            scope: ROOT,
            id: id("n_lora"),
            title: Some("Style LoRA".into()),
        }],
    );
    try_edit(
        &mut s,
        "move n_ckpt alone",
        vec![EditOp::MoveNodes {
            scope: ROOT,
            ids: vec![id("n_ckpt")],
            delta: [0.0, -40.0],
        }],
    );

    println!("\n4. unlock and dissolve n_lora (one transaction)");
    try_edit(
        &mut s,
        "unlock",
        vec![EditOp::SetNodeLocked {
            scope: ROOT,
            ids: vec![id("n_lora")],
            locked: false,
        }],
    );
    let before = s.snapshot();
    let applied = s
        .apply(
            tx(
                vec![EditOp::DissolveNodes {
                    scope: ROOT,
                    ids: vec![id("n_lora")],
                }],
                "Dissolve Style LoRA",
                None,
            ),
            Origin::Ui,
            None,
        )
        .expect("dissolve");
    let c = &applied.changes;
    println!(
        "   nodes_removed: {:?}",
        c.nodes_removed
            .iter()
            .map(|(_, n)| n.to_string())
            .collect::<Vec<_>>()
    );
    println!(
        "   links_added:   {:?}",
        c.links_added
            .iter()
            .map(|(_, to, from)| format!("{from} -> {to}"))
            .collect::<Vec<_>>()
    );
    println!(
        "   links_removed: {:?}",
        c.links_removed
            .iter()
            .map(|(_, to, from)| format!("{from} -> {to}"))
            .collect::<Vec<_>>()
    );
    s.undo(Origin::Ui).expect("undo");
    println!(
        "   undo restores the document exactly: {}",
        *s.snapshot() == *before
    );
    s.redo(Origin::Ui).expect("redo");
    println!("   after redo: {:?}", links(&s.snapshot()));
    println!(
        "   history: {:?}",
        s.history()
            .labels()
            .iter()
            .map(|(l, _)| *l)
            .collect::<Vec<_>>()
    );

    println!("\n5. a document saved by an interim build (locks in meta.locked_nodes)");
    let mut legacy = (*s.snapshot()).clone();
    legacy.meta.extra.insert(
        migrate::LEGACY_LOCKS_KEY.into(),
        json!({"root": ["n_pos", "n_gone"]}),
    );
    println!(
        "   meta before: {}",
        serde_json::to_string(&legacy.meta).unwrap_or_default()
    );
    let (mut migrated, _) = support::session(legacy);
    let doc = migrated.snapshot();
    println!(
        "   meta after:  {}",
        serde_json::to_string(&doc.meta).unwrap_or_default()
    );
    println!(
        "   n_pos layout: {}  (dirty: {})",
        layout_of(&migrated, "n_pos"),
        migrated.is_dirty()
    );
    try_edit(
        &mut migrated,
        "move n_pos",
        vec![EditOp::MoveNodes {
            scope: ROOT,
            ids: vec![id("n_pos")],
            delta: [10.0, 0.0],
        }],
    );

    println!("\n6. group n_pos: interface ports named after the ports they feed");
    try_edit(
        &mut s,
        "group",
        vec![EditOp::CollapseToSubgraph {
            scope: ROOT,
            ids: vec![id("n_pos")],
            subgraph: None,
            call: Some(id("n_group")),
            title: "Prompt".into(),
        }],
    );
    let doc = s.snapshot();
    for sg in doc.subgraphs.values() {
        println!(
            "   inputs {:?} outputs {:?}",
            sg.inputs
                .iter()
                .map(|p| p.name.to_string())
                .collect::<Vec<_>>(),
            sg.outputs
                .iter()
                .map(|p| p.name.to_string())
                .collect::<Vec<_>>()
        );
    }

    println!("\n7. the new ops as MCP edit_graph JSON");
    for op in [
        EditOp::SetNodeColor {
            scope: ROOT,
            ids: vec![id("n_samp")],
            color: Some(TokenName::new("label2")),
        },
        EditOp::SetNodeLocked {
            scope: ROOT,
            ids: vec![id("n_samp")],
            locked: true,
        },
        EditOp::DissolveNodes {
            scope: ROOT,
            ids: vec![id("n_samp")],
        },
        EditOp::SetNodeTitle {
            scope: ROOT,
            id: id("n_samp"),
            title: Some("Base pass".into()),
        },
    ] {
        println!("   {}", serde_json::to_string(&op).unwrap_or_default());
    }
}
