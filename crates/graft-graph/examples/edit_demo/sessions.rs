use super::*;

pub fn run(s: &mut Session, example: &GraphDoc) {
    let empty = (*s.snapshot()).clone();

    banner(
        "1. one agent-style transaction builds the SDXL contract example from an empty document",
    );
    let build = support::transaction_from(&example, "Agent: build the SDXL portrait graph");
    println!(
        "   transaction: {} ops ({} add_node, {} set_node_layout, {} expose)",
        build.ops.len(),
        build
            .ops
            .iter()
            .filter(|o| matches!(o, EditOp::AddNode { .. }))
            .count(),
        build
            .ops
            .iter()
            .filter(|o| matches!(o, EditOp::SetNodeLayout { .. }))
            .count(),
        build
            .ops
            .iter()
            .filter(|o| matches!(o, EditOp::ExposeInput { .. } | EditOp::ExposeOutput { .. }))
            .count()
    );
    let applied = s
        .apply(
            build,
            Origin::Mcp {
                client: "demo-agent".into(),
            },
            Some(s.revision()),
        )
        .expect("the example builds");
    let c = &applied.changes;
    println!(
        "   applied -> revision {}; id_map {} entries; inverse {} ops",
        applied.revision,
        applied.id_map.len(),
        applied.inverse.ops.len()
    );
    println!(
        "   change set: {} nodes added, {} removed, {} inputs changed, {} layout scopes, {} re-typed, interface {}, meta {}",
        c.nodes_added.len(),
        c.nodes_removed.len(),
        c.inputs_changed.len(),
        c.layout_changed.len(),
        c.types_changed.len(),
        c.interface_changed,
        c.meta_changed
    );
    println!(
        "   first re-typed nodes: {}",
        j(&c.types_changed.iter().take(3).collect::<Vec<_>>())
    );
    println!(
        "   diagnostics produced by the edit: {}",
        applied.diagnostics.len()
    );
    applied.diagnostics.iter().for_each(show_diag);
    let h = s.history().undo.last().expect("one entry");
    println!(
        "   history: {} entry, label {:?}, origin {}",
        s.history().undo.len(),
        h.label,
        j(&h.origin)
    );
    let mut built = serde_json::to_value(&*s.snapshot()).expect("json");
    let mut want = serde_json::to_value(&example).expect("json");
    built["id"] = Value::Null;
    want["id"] = Value::Null;
    println!(
        "   built document == contract example (ignoring the id): {}",
        built == want
    );
    let first_add = s
        .history()
        .undo
        .last()
        .expect("entry")
        .tx
        .ops
        .iter()
        .find(|o| matches!(o, EditOp::AddNode { id: Some(id), .. } if id.as_str() == "n_base"))
        .cloned()
        .expect("add_node");
    let wire = j(&first_add);
    println!("   wire shape of one op: {wire}");
    println!(
        "   the whole transaction survives a JSON round trip: {}",
        serde_json::from_str::<Transaction>(&j(&s.history().undo.last().expect("entry").tx))
            .is_ok_and(|t| t == s.history().undo.last().expect("entry").tx)
    );
    println!("   validate(): {} diagnostics", s.validate().0.len());
    s.validate().0.iter().for_each(show_diag);
    let built_doc = (*s.snapshot()).clone();

    banner("2. undo-all equals empty, redo-all equals built");
    let mut undone = 0;
    while s.undo(ui()).is_some() {
        undone += 1;
    }
    println!(
        "   undone {undone} entry; document == empty document: {}; nodes {}; layout scopes {}; revision {}",
        *s.snapshot() == empty,
        s.snapshot().nodes.len(),
        s.snapshot().layout.0.len(),
        s.revision()
    );
    let mut redone = 0;
    while s.redo(ui()).is_some() {
        redone += 1;
    }
    println!(
        "   redone {redone} entry; document == built document: {}; revision {}",
        *s.snapshot() == built_doc,
        s.revision()
    );

    banner("3. one slider scrub is one history entry");
    let before = s.history().undo.len();
    let first = cfg_of(&s, "n_base");
    for i in 0..40 {
        let t = Transaction {
            ops: vec![EditOp::SetInput {
                scope: Scope::Root,
                to: inp("n_base", "cfg"),
                value: json!(5.0 + 0.05 * f64::from(i)),
            }],
            label: Some("Set cfg".into()),
            coalesce: Some(CoalesceKey("set:n_base:cfg:g1".into())),
        };
        s.apply(t, ui(), None).expect("scrub step");
    }
    s.end_coalescing();
    println!(
        "   40 pointer moves: history {before} -> {} entries; cfg {first} -> {}",
        s.history().undo.len(),
        cfg_of(&s, "n_base")
    );
    s.undo(ui());
    println!(
        "   undo: cfg back to {}; redo: cfg {}",
        cfg_of(&s, "n_base"),
        {
            s.redo(ui());
            cfg_of(&s, "n_base")
        }
    );

}
