//! Sessions and edits.
//!
//! `cargo run -p graft-graph --example edit_demo`: an agent-style transaction builds the SDXL contract
//! example from an empty document; undo-all / redo-all; one slider scrub is one history entry; selection
//! (agent `set_selection`, restored by undo); refusals with their messages; insert on link, variadic
//! ports, group / ungroup, copy / paste; the diagnostics the document can raise; declarative migrations.

#[path = "support/mod.rs"]
mod support;

use graft_graph::*;
use graft_types::*;
use serde_json::{Value, json};

const SDXL: &str = include_str!("../../../docs/contracts/examples/sdxl-vpred-full.graft");

fn n(s: &str) -> NodeId {
    NodeId::new(s)
}
fn inp(node: &str, port: &str) -> InPortRef {
    InPortRef {
        node: n(node),
        port: PortName::new(port),
    }
}
fn out(node: &str, port: &str) -> OutPortRef {
    OutPortRef {
        node: n(node),
        port: PortName::new(port),
    }
}
fn tx(label: &str, ops: Vec<EditOp>) -> Transaction {
    Transaction {
        ops,
        label: Some(label.to_owned()),
        coalesce: None,
    }
}
fn ui() -> Origin {
    Origin::Ui
}
fn node_item(id: &str) -> Item {
    Item::Node(Scope::Root, n(id))
}
fn banner(s: &str) {
    println!("\n== {s}");
}
fn j(v: &impl serde::Serialize) -> String {
    serde_json::to_string(v).expect("json")
}
fn show_diag(d: &Diagnostic) {
    let at = match (&d.node, &d.port) {
        (Some(n), Some(p)) => format!("{n}:{p}"),
        (Some(n), None) => n.to_string(),
        _ => format!("[{}]", d.scope),
    };
    let fix = d
        .fix
        .as_ref()
        .map(|f| format!("  fix: {}", j(&f.ops)))
        .unwrap_or_default();
    println!(
        "   {:<7} {:<18} {:<14} {}{}",
        format!("{:?}", d.severity).to_lowercase(),
        d.code,
        at,
        d.message,
        fix
    );
}
fn refused(s: &mut Session, label: &str, t: Transaction) {
    let rev = s.revision();
    match s.apply(t, ui(), None) {
        Ok(_) => println!("   !! {label}: was accepted"),
        Err(e) => println!(
            "   refused  {label}\n            {e}\n            {}  (revision {rev} -> {}, document unchanged)",
            j(&e),
            s.revision()
        ),
    }
}
/// Applies one transaction, then checks undo returns the exact document and redo the exact result.
fn roundtrip(s: &mut Session, name: &str, ops: Vec<EditOp>) {
    let before = (*s.snapshot()).clone();
    match s.apply(tx(name, ops), ui(), None) {
        Err(e) => println!("   {name:<24} REFUSED: {e}"),
        Ok(a) => {
            let after = (*s.snapshot()).clone();
            s.undo(ui());
            let undone = *s.snapshot() == before;
            s.redo(ui());
            let redone = *s.snapshot() == after;
            s.undo(ui());
            println!(
                "   {name:<24} changed {:<5} inverse {:>2} ops  undo == before {undone:<5} redo == after {redone}",
                after != before,
                a.inverse.ops.len()
            );
        }
    }
}

fn cfg_of(s: &Session, node: &str) -> Value {
    match s
        .snapshot()
        .node(&Scope::Root, &n(node))
        .and_then(|x| x.inputs.get(&PortName::new("cfg")))
    {
        Some(Input::Const { value }) => value.clone(),
        _ => Value::Null,
    }
}

fn main() {
    let example = GraphDoc::load(SDXL).expect("example loads");
    let (mut s, report) = support::session(GraphDoc::new("empty"));
    println!(
        "fixture specs: {}; empty session loaded with {} diagnostics",
        support::Fixtures::load().len(),
        report.diagnostics.0.len()
    );
    // The viewport is never part of history: set it first so "empty" includes it.
    if let Some(viewport) = example.scope_layout(&Scope::Root).and_then(|l| l.viewport) {
        s.apply(
            tx(
                "Set viewport",
                vec![EditOp::SetViewport {
                    scope: Scope::Root,
                    viewport,
                }],
            ),
            ui(),
            None,
        )
        .expect("viewport");
        println!(
            "   set_viewport applied: revision {}, history entries {}, dirty {}",
            s.revision(),
            s.history().undo.len(),
            s.is_dirty()
        );
    }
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

    banner("4. selection: an agent points at its work, undo restores what was selected");
    let sel = s
        .select(SelectOp::Set(vec![
            node_item("n_base"),
            node_item("n_hires"),
        ]))
        .clone();
    println!("   set_selection (agent): {}", j(&sel));
    s.select(SelectOp::Set(vec![
        node_item("n_clipskip"),
        node_item("n_pos"),
    ]));
    let sel_before = s.selection().clone();
    s.apply(
        tx(
            "Delete nodes",
            vec![EditOp::RemoveNodes {
                scope: Scope::Root,
                ids: vec![n("n_clipskip")],
                reconnect: true,
            }],
        ),
        ui(),
        None,
    )
    .expect("delete");
    println!(
        "   delete n_clipskip (reconnect): selection pruned to {}; n_pos.clip is now {}",
        j(&s.selection().items),
        j(&s.snapshot().nodes[&n("n_pos")].inputs[&PortName::new("clip")])
    );
    s.undo(ui());
    println!(
        "   undo: selection == before the delete: {}; clip link restored: {}",
        *s.selection() == sel_before,
        j(&s.snapshot().nodes[&n("n_pos")].inputs[&PortName::new("clip")])
    );
    s.select(SelectOp::Set(vec![node_item("n_latent")]));
    let sel_a = s.selection().clone();
    let frag = s.copy(&Scope::Root, &[n("n_pos"), n("n_neg")]);
    let pasted = s
        .apply(
            tx(
                "Paste",
                vec![EditOp::Paste {
                    scope: Scope::Root,
                    fragment: frag,
                    at: Some([0.0, 1500.0]),
                }],
            ),
            ui(),
            None,
        )
        .expect("paste");
    println!(
        "   paste of n_pos + n_neg at (0, 1500): id_map {}",
        j(&pasted.id_map)
    );
    println!("   pasted nodes: {}", j(&pasted.changes.nodes_added));
    s.undo(ui());
    println!(
        "   undo of the paste: selection == before the paste: {} ({} item); nodes {}",
        *s.selection() == sel_a,
        s.selection().items.len(),
        s.snapshot().nodes.len()
    );
    s.select(SelectOp::Clear);

    banner("5. refusals: the document stays unchanged and the message is one sentence");
    let t = |op| tx("refused", vec![op]);
    let set = |node: &str, port: &str, v: Value| EditOp::SetInput {
        scope: Scope::Root,
        to: inp(node, port),
        value: v,
    };
    refused(
        &mut s,
        "image interface input",
        t(EditOp::ExposeInput {
            input: InterfaceInput {
                port: InterfacePort {
                    name: PortName::new("source"),
                    ty: "Image".parse().expect("type"),
                    default: None,
                    label: None,
                    widget: None,
                    constraints: Constraints::default(),
                    group: None,
                },
                bind: vec![inp("n_save", "images")],
            },
        }),
    );
    refused(
        &mut s,
        "Latent into a Clip port",
        t(EditOp::Connect {
            scope: Scope::Root,
            from: out("n_latent", "latent"),
            to: inp("n_pos", "clip"),
        }),
    );
    refused(
        &mut s,
        "a FLUX model into the SDXL sampler (added and wired in one transaction)",
        tx(
            "flux into sdxl",
            vec![
                EditOp::AddNode {
                    scope: Scope::Root,
                    id: Some(n("n_flux")),
                    ty: "graft.core@1.0/LoadDiffusionModel".parse().expect("ref"),
                    inputs: [(
                        PortName::new("file"),
                        Input::Const { value: json!({"name": "flux-dev.safetensors", "kind": "diffusion_model", "arch": "flux1.dev"}) },
                    )]
                    .into(),
                    pos: None,
                    title: None,
                    props: Default::default(),
                },
                EditOp::Connect { scope: Scope::Root, from: out("n_flux", "model"), to: inp("n_base", "model") },
            ],
        ),
    );
    refused(
        &mut s,
        "a link that closes a loop",
        t(EditOp::Connect {
            scope: Scope::Root,
            from: out("n_hires", "latent"),
            to: inp("n_hires_up", "latent"),
        }),
    );
    refused(&mut s, "steps = 500", t(set("n_base", "steps", json!(500))));
    refused(
        &mut s,
        "sampler = nope",
        t(set("n_base", "sampler", json!("nope"))),
    );
    refused(
        &mut s,
        "a string where a Seed goes",
        t(set("n_seed", "seed", json!("abc"))),
    );
    refused(
        &mut s,
        "a filename prefix with a path separator (regex constraint)",
        t(set("n_save", "filename_prefix", json!("../out/x"))),
    );
    refused(
        &mut s,
        "an unknown port",
        t(set("n_base", "stepz", json!(5))),
    );
    refused(
        &mut s,
        "a duplicate id",
        t(EditOp::AddNode {
            scope: Scope::Root,
            id: Some(n("n_base")),
            ty: "graft.std@1.0/Int".parse().expect("ref"),
            inputs: Default::default(),
            pos: None,
            title: None,
            props: Default::default(),
        }),
    );
    let stale = s.apply(
        tx("stale", vec![set("n_base", "steps", json!(30))]),
        Origin::Mcp {
            client: "demo-agent".into(),
        },
        Some(0),
    );
    println!(
        "   refused  an edit made against revision 0\n            {}\n            {}",
        stale
            .as_ref()
            .err()
            .map_or(String::new(), ToString::to_string),
        stale.as_ref().err().map_or(String::new(), j)
    );
    println!("   can_connect (what wire snapping asks):");
    for (label, from, to) in [
        (
            "n_seed:seed -> n_base:steps",
            out("n_seed", "seed"),
            inp("n_base", "steps"),
        ),
        (
            "n_ckpt:model -> n_base:model",
            out("n_ckpt", "model"),
            inp("n_base", "model"),
        ),
        (
            "n_latent:latent -> n_pos:clip",
            out("n_latent", "latent"),
            inp("n_pos", "clip"),
        ),
        (
            "n_decode:image -> n_pos:clip",
            out("n_decode", "image"),
            inp("n_pos", "clip"),
        ),
        (
            "n_hires:latent -> n_hires_up:latent",
            out("n_hires", "latent"),
            inp("n_hires_up", "latent"),
        ),
    ] {
        println!(
            "      {label:<38} {:?}",
            s.can_connect(&Scope::Root, &from, &to)
        );
    }
    println!(
        "   port_types(n_base): {}",
        s.port_types(&Scope::Root, &n("n_base"))
            .outputs
            .iter()
            .map(|(p, t)| format!(
                "{p}: {}",
                t.as_ref().map_or("?".into(), ToString::to_string)
            ))
            .collect::<Vec<_>>()
            .join(", ")
    );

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
    println!("   n_prompt inputs: {}", keys(&s));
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
    println!("   add_variadic_port(values): {}", keys(&s));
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
        keys(&s),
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
            .map(|o| format!("{}: {} <- {}", o.name, o.ty, o.from))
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
    support::group_with_layout(&mut s);

    banner("9. diagnostics the document can raise");
    let bad: GraphDoc =
        GraphDoc::from_json(include_str!("fixtures/diagnostics.graft")).expect("fixture doc");
    let (bs, report) = support::session(bad);
    println!(
        "   {} diagnostics from loading the fixture graph",
        report.diagnostics.0.len()
    );
    report.diagnostics.0.iter().for_each(show_diag);
    let codes: std::collections::BTreeSet<&str> = report
        .diagnostics
        .0
        .iter()
        .map(|d| d.code.as_str())
        .collect();
    println!(
        "   codes covered: {}",
        codes.into_iter().collect::<Vec<_>>().join(" ")
    );
    drop(bs);

    banner("10. declarative migrations on load");
    let old = GraphDoc::from_json(include_str!("fixtures/migration.graft")).expect("fixture doc");
    println!("   before: {}", j(&old.nodes[&n("n_blur")]));
    let (ms, report) = support::session(old);
    println!("   after:  {}", j(&ms.snapshot().nodes[&n("n_blur")]));
    println!(
        "   migrated {:?}; dirty {}",
        report
            .migrated
            .iter()
            .map(|(sc, id, from)| format!("{sc}/{id} from {from}"))
            .collect::<Vec<_>>(),
        ms.is_dirty()
    );
    report.diagnostics.0.iter().for_each(show_diag);

    banner("11. every edit op inverts exactly");
    let r = Scope::Root;
    let known = |s: &str| s.parse::<NodeTypeRef>().expect("type ref");
    let frame = |title: &str| Frame {
        rect: [0.0, 0.0, 400.0, 300.0],
        title: title.into(),
        color: TokenName::new("label3"),
        locked: false,
    };
    let setup = vec![
        EditOp::AddReroute {
            scope: r.clone(),
            id: Some(RerouteId::new("r_demo")),
            pos: [10.0, 20.0],
        },
        EditOp::SetRoute {
            scope: r.clone(),
            to: inp("n_pos", "clip"),
            via: vec![RerouteId::new("r_demo")],
        },
        EditOp::AddFrame {
            scope: r.clone(),
            id: Some(FrameId::new("f_demo")),
            frame: frame("Prompts"),
        },
        EditOp::AddNode {
            scope: r.clone(),
            id: Some(n("n_glow")),
            ty: known("demo.pack@1.0/Glow"),
            inputs: Default::default(),
            pos: None,
            title: None,
            props: Default::default(),
        },
        EditOp::AddNode {
            scope: r.clone(),
            id: Some(n("n_int")),
            ty: known("graft.std@1.0/Int"),
            inputs: Default::default(),
            pos: Some([0.0, 0.0]),
            title: None,
            props: Default::default(),
        },
        EditOp::CollapseToSubgraph {
            scope: r.clone(),
            ids: vec![n("n_hires_up"), n("n_hires")],
            subgraph: Some(SubgraphId::new("sg_hires")),
            call: None,
            title: "Hires fix".into(),
        },
    ];
    s.apply(tx("setup", setup), ui(), None).expect("setup");
    let call = s
        .snapshot()
        .nodes
        .iter()
        .find(|(_, x)| matches!(x.ty, NodeTypeRef::Subgraph(_)))
        .map(|(k, _)| k.clone())
        .expect("call node");
    let sg = SubgraphId::new("sg_hires");
    let iface = s.snapshot().subgraphs[&sg].clone();
    let one = |op: EditOp| vec![op];
    roundtrip(
        &mut s,
        "add_node",
        one(EditOp::AddNode {
            scope: r.clone(),
            id: None,
            ty: known("graft.std@1.0/Seed"),
            inputs: Default::default(),
            pos: Some([5.0, 5.0]),
            title: Some("New".into()),
            props: Default::default(),
        }),
    );
    roundtrip(
        &mut s,
        "remove_nodes",
        one(EditOp::RemoveNodes {
            scope: r.clone(),
            ids: vec![n("n_neg"), n("n_save")],
            reconnect: false,
        }),
    );
    roundtrip(
        &mut s,
        "remove_nodes (reconnect)",
        one(EditOp::RemoveNodes {
            scope: r.clone(),
            ids: vec![n("n_clipskip")],
            reconnect: true,
        }),
    );
    roundtrip(
        &mut s,
        "connect (replaces a link)",
        one(EditOp::Connect {
            scope: r.clone(),
            from: out("n_lora_a", "clip"),
            to: inp("n_clipskip", "clip"),
        }),
    );
    roundtrip(
        &mut s,
        "disconnect",
        one(EditOp::Disconnect {
            scope: r.clone(),
            to: inp("n_pos", "clip"),
        }),
    );
    roundtrip(&mut s, "set_input", one(set("n_base", "steps", json!(35))));
    roundtrip(
        &mut s,
        "reset_input",
        one(EditOp::ResetInput {
            scope: r.clone(),
            to: inp("n_base", "steps"),
        }),
    );
    roundtrip(
        &mut s,
        "insert_on_link",
        one(EditOp::InsertOnLink {
            scope: r.clone(),
            link: inp("n_decode", "latent"),
            id: Some(n("n_ins")),
            ty: known("graft.core@1.0/LatentUpscale"),
            pos: [1.0, 1.0],
        }),
    );
    roundtrip(
        &mut s,
        "set_node_mode",
        one(EditOp::SetNodeMode {
            scope: r.clone(),
            ids: vec![n("n_lut"), n("n_face")],
            mode: NodeMode::Bypass,
        }),
    );
    roundtrip(
        &mut s,
        "set_node_title",
        one(EditOp::SetNodeTitle {
            scope: r.clone(),
            id: n("n_base"),
            title: None,
        }),
    );
    roundtrip(
        &mut s,
        "set_node_props",
        one(EditOp::SetNodeProps {
            scope: r.clone(),
            id: n("n_base"),
            props: [
                ("note".to_owned(), json!("hi")),
                ("other".to_owned(), Value::Null),
            ]
            .into(),
        }),
    );
    roundtrip(
        &mut s,
        "change_node_version (minor)",
        one(EditOp::ChangeNodeVersion {
            scope: r.clone(),
            id: n("n_int"),
            to: known("graft.std@1.1/Int"),
        }),
    );
    s.apply(
        tx("glow input", vec![set("n_glow", "radius", json!(9))]),
        ui(),
        None,
    )
    .expect("glow radius");
    roundtrip(
        &mut s,
        "change_node_version (major)",
        one(EditOp::ChangeNodeVersion {
            scope: r.clone(),
            id: n("n_glow"),
            to: known("demo.pack@2.0/Glow"),
        }),
    );
    roundtrip(
        &mut s,
        "add_variadic_port",
        one(EditOp::AddVariadicPort {
            scope: r.clone(),
            id: n("n_prompt"),
            port: PortName::new("values"),
        }),
    );
    roundtrip(
        &mut s,
        "remove_variadic_port",
        one(EditOp::RemoveVariadicPort {
            scope: r.clone(),
            to: inp("n_prompt", "values.0"),
        }),
    );
    roundtrip(
        &mut s,
        "move_nodes",
        one(EditOp::MoveNodes {
            scope: r.clone(),
            ids: vec![n("n_base"), n("n_glow")],
            delta: [12.5, -4.0],
        }),
    );
    roundtrip(
        &mut s,
        "set_node_layout",
        one(EditOp::SetNodeLayout {
            scope: r.clone(),
            id: n("n_base"),
            layout: Some(NodeLayout {
                pos: [1.0, 2.0],
                width: Some(300.0),
                ..NodeLayout::default()
            }),
        }),
    );
    roundtrip(
        &mut s,
        "set_node_layout (none)",
        one(EditOp::SetNodeLayout {
            scope: r.clone(),
            id: n("n_base"),
            layout: None,
        }),
    );
    roundtrip(
        &mut s,
        "add_reroute",
        one(EditOp::AddReroute {
            scope: r.clone(),
            id: None,
            pos: [3.0, 4.0],
        }),
    );
    roundtrip(
        &mut s,
        "move_reroutes",
        one(EditOp::MoveReroutes {
            scope: r.clone(),
            ids: vec![RerouteId::new("r_demo")],
            delta: [5.0, 5.0],
        }),
    );
    roundtrip(
        &mut s,
        "remove_reroutes",
        one(EditOp::RemoveReroutes {
            scope: r.clone(),
            ids: vec![RerouteId::new("r_demo")],
        }),
    );
    roundtrip(
        &mut s,
        "set_route",
        one(EditOp::SetRoute {
            scope: r.clone(),
            to: inp("n_pos", "clip"),
            via: vec![],
        }),
    );
    roundtrip(
        &mut s,
        "add_frame",
        one(EditOp::AddFrame {
            scope: r.clone(),
            id: None,
            frame: frame("New"),
        }),
    );
    roundtrip(
        &mut s,
        "update_frame",
        one(EditOp::UpdateFrame {
            scope: r.clone(),
            id: FrameId::new("f_demo"),
            frame: frame("Renamed"),
        }),
    );
    roundtrip(
        &mut s,
        "remove_frames",
        one(EditOp::RemoveFrames {
            scope: r.clone(),
            ids: vec![FrameId::new("f_demo")],
        }),
    );
    roundtrip(
        &mut s,
        "expand_subgraph_call",
        one(EditOp::ExpandSubgraphCall {
            scope: r.clone(),
            id: call.clone(),
            ids: Default::default(),
        }),
    );
    roundtrip(
        &mut s,
        "collapse_to_subgraph",
        one(EditOp::CollapseToSubgraph {
            scope: r.clone(),
            ids: vec![n("n_upmodel"), n("n_tiled")],
            subgraph: None,
            call: None,
            title: "Finish".into(),
        }),
    );
    roundtrip(
        &mut s,
        "set_subgraph_interface",
        one(EditOp::SetSubgraphInterface {
            id: sg.clone(),
            inputs: iface.inputs[..2].to_vec(),
            outputs: iface.outputs.clone(),
        }),
    );
    let used = s.apply(
        tx(
            "remove a called subgraph",
            vec![EditOp::RemoveSubgraph { id: sg.clone() }],
        ),
        ui(),
        None,
    );
    println!(
        "   remove_subgraph (in use)   REFUSED: {}",
        used.err().map_or(String::new(), |e| e.to_string())
    );
    s.apply(
        tx(
            "ungroup",
            vec![EditOp::ExpandSubgraphCall {
                scope: r.clone(),
                id: call,
                ids: Default::default(),
            }],
        ),
        ui(),
        None,
    )
    .expect("ungroup");
    roundtrip(
        &mut s,
        "remove_subgraph",
        one(EditOp::RemoveSubgraph { id: sg }),
    );
    roundtrip(
        &mut s,
        "expose_input",
        one(EditOp::ExposeInput {
            input: InterfaceInput {
                port: InterfacePort {
                    name: PortName::new("steps"),
                    ty: "Int".parse().expect("type"),
                    default: Some(json!(28)),
                    label: None,
                    widget: None,
                    constraints: Constraints::default(),
                    group: None,
                },
                bind: vec![inp("n_base", "steps")],
            },
        }),
    );
    roundtrip(
        &mut s,
        "unexpose_input",
        one(EditOp::UnexposeInput {
            name: PortName::new("seed"),
        }),
    );
    roundtrip(
        &mut s,
        "expose_output",
        one(EditOp::ExposeOutput {
            output: InterfaceOutput {
                name: PortName::new("latent"),
                from: out("n_base", "latent"),
                label: None,
            },
        }),
    );
    roundtrip(
        &mut s,
        "unexpose_output",
        one(EditOp::UnexposeOutput {
            name: PortName::new("image"),
        }),
    );
    roundtrip(
        &mut s,
        "set_meta",
        one(EditOp::SetMeta {
            meta: GraphMeta {
                title: "Renamed".into(),
                ..GraphMeta::default()
            },
        }),
    );
    roundtrip(
        &mut s,
        "set_requires",
        one(EditOp::SetRequires {
            plugins: Default::default(),
        }),
    );
    roundtrip(
        &mut s,
        "set_bank",
        one(EditOp::SetBank {
            name: "poses".into(),
            bank: None,
        }),
    );
    let fragment = s.copy(&r, &[n("n_wild"), n("n_prompt"), n("n_pos")]);
    roundtrip(
        &mut s,
        "paste",
        one(EditOp::Paste {
            scope: r.clone(),
            fragment,
            at: Some([0.0, 2000.0]),
        }),
    );
    let (rev, entries) = (s.revision(), s.history().undo.len());
    s.apply(
        tx(
            "viewport",
            vec![EditOp::SetViewport {
                scope: r,
                viewport: Viewport {
                    center: [5.0, 5.0],
                    zoom: 0.5,
                },
            }],
        ),
        ui(),
        None,
    )
    .expect("viewport");
    println!(
        "   set_viewport               revision {rev} -> {}, history entries {entries} -> {} (never recorded)",
        s.revision(),
        s.history().undo.len()
    );
}
