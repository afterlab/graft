use super::*;

pub fn run(s: &mut Session) {
    banner("6. an edit that re-types nodes reports it, with the problems it causes");
    let a = s
        .apply(
            tx(
                "EmptyLatent -> FLUX",
                vec![set("n_latent", "arch", json!("flux1"))],
            ),
            ui(),
            None,
        )
        .expect("valid constant");
    println!("   change set: {}", j(&a.changes));
    a.diagnostics.iter().for_each(show_diag);
    s.undo(ui());

    banner("7. insert on link, variadic ports");
    let a = s
        .apply(
            tx(
                "Insert clip skip",
                vec![EditOp::InsertOnLink {
                    scope: Scope::Root,
                    link: inp("n_neg", "clip"),
                    id: None,
                    ty: "graft.core@1.0/ClipSetLastLayer".parse().expect("ref"),
                    pos: [100.0, 700.0],
                }],
            ),
            ui(),
            None,
        )
        .expect("insert");
    let new_id = a.id_map.get("#0").cloned().unwrap_or_default();
    println!(
        "   generated id (id_map #0): {new_id}; n_neg.clip now {}; new node clip {}",
        j(&s.snapshot().nodes[&n("n_neg")].inputs[&PortName::new("clip")]),
        j(&s.snapshot().nodes[&n(&new_id)].inputs[&PortName::new("clip")])
    );
    println!(
        "   one history entry: {:?}",
        s.history().undo.last().map(|e| e.label.clone())
    );
    s.undo(ui());
    let keys = |s: &Session| {
        s.snapshot().nodes[&n("n_prompt")]
            .inputs
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    println!("   n_prompt inputs: {}", keys(s));
    s.apply(
        tx(
            "Add a value",
            vec![EditOp::AddVariadicPort {
                scope: Scope::Root,
                id: n("n_prompt"),
                port: PortName::new("values"),
            }],
        ),
        ui(),
        None,
    )
    .expect("add");
    println!("   add_variadic_port(values): {}", keys(s));
    s.apply(
        tx(
            "Remove first value",
            vec![EditOp::RemoveVariadicPort {
                scope: Scope::Root,
                to: inp("n_prompt", "values.0"),
            }],
        ),
        ui(),
        None,
    )
    .expect("remove");
    println!(
        "   remove values.0 (renumbers): {}; values.0 is now {}",
        keys(s),
        j(&s.snapshot().nodes[&n("n_prompt")].inputs[&PortName::new("values.0")])
    );
    s.undo(ui());
    s.undo(ui());

    banner("8. group and ungroup");
    println!(
        "   history so far: {}",
        s.history()
            .labels()
            .iter()
            .map(|(l, o)| format!(
                "{l} [{}]",
                match o {
                    Origin::Mcp { client } => client.as_str(),
                    _ => "ui",
                }
            ))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    let base = (*s.snapshot()).clone();
    let a = s
        .apply(
            tx(
                "Subgraph hires fix",
                vec![EditOp::CollapseToSubgraph {
                    scope: Scope::Root,
                    ids: vec![n("n_hires_up"), n("n_hires")],
                    subgraph: None,
                    call: None,
                    title: "Hires fix".into(),
                }],
            ),
            ui(),
            None,
        )
        .expect("collapse");
    let d = s.snapshot();
    let (sg_id, sg) = d.subgraphs.iter().next().expect("one subgraph");
    let call = d
        .nodes
        .iter()
        .find(|(_, x)| matches!(x.ty, NodeTypeRef::Subgraph(_)))
        .expect("call node");
    println!(
        "   subgraph {sg_id} {:?}: inputs [{}] outputs [{}]",
        sg.title,
        sg.inputs
            .iter()
            .map(|p| format!("{}: {}", p.name, p.ty))
            .collect::<Vec<_>>()
            .join(", "),
        sg.outputs
            .iter()
            .map(|o| {
                let from = o
                    .from
                    .as_ref()
                    .map_or("nothing".to_owned(), ToString::to_string);
                format!("{}: {} <- {from}", o.name, o.ty)
            })
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "   call node {} ({}): {} inputs; n_decode.latent <- {}",
        call.0,
        call.1.ty,
        call.1.inputs.len(),
        j(&d.nodes[&n("n_decode")].inputs[&PortName::new("latent")])
    );
    println!(
        "   id_map {}; validate errors: {}",
        j(&a.id_map),
        s.validate()
            .0
            .iter()
            .filter(|x| x.severity == Severity::Error)
            .count()
    );
    let call_id = call.0.clone();
    s.apply(
        tx(
            "Ungroup",
            vec![EditOp::ExpandSubgraphCall {
                scope: Scope::Root,
                id: call_id,
                ids: Default::default(),
            }],
        ),
        ui(),
        None,
    )
    .expect("expand");
    let d = s.snapshot();
    let same = ["n_hires_up", "n_hires", "n_decode", "n_base"]
        .iter()
        .all(|id| d.nodes[&n(id)] == base.nodes[&n(id)]);
    println!(
        "   ungroup: the original nodes are back with their inputs and links: {same}; nodes {} (was {})",
        d.nodes.len(),
        base.nodes.len()
    );
    s.undo(ui());
    s.undo(ui());
    println!(
        "   undo both: document == before grouping: {}",
        *s.snapshot() == base
    );
    support::group_with_layout(s);
}
