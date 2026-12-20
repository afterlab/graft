//! Group and ungroup of a subgraph that carries a reroute and a frame.

use graft_graph::*;
use graft_types::*;

fn n(s: &str) -> NodeId {
    NodeId::new(s)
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
fn j(v: &impl serde::Serialize) -> String {
    serde_json::to_string(v).expect("json")
}

/// Group, give the subgraph a reroute and a frame (ids colliding with ones outside), ungroup, and check
/// that both arrive in the outer scope with the route remapped and nothing dangling.
pub fn group_with_layout(s: &mut Session) {
    let r = |id: &str| Some(RerouteId::new(id));
    s.apply(
        tx(
            "outer layout",
            vec![
                EditOp::AddReroute {
                    scope: Scope::Root,
                    id: r("r_dup"),
                    pos: [5.0, 5.0],
                },
                EditOp::AddFrame {
                    scope: Scope::Root,
                    id: Some(FrameId::new("f_dup")),
                    frame: Frame {
                        rect: [0.0, 0.0, 10.0, 10.0],
                        title: "outer".into(),
                        color: TokenName::new("accent"),
                        locked: false,
                        mode: Default::default(),
                        extra: Default::default(),
                    },
                },
            ],
        ),
        ui(),
        None,
    )
    .expect("outer layout");
    s.apply(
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
    let sg_id = d.subgraphs.keys().next().expect("subgraph").clone();
    let inner = Scope::Subgraph(sg_id);
    let (to, _) = d.subgraphs.values().next().unwrap().nodes[&n("n_hires")]
        .inputs
        .iter()
        .find(|(_, i)| matches!(i, Input::Link { from } if from.node == n("n_hires_up")))
        .map(|(p, i)| {
            (
                InPortRef {
                    node: n("n_hires"),
                    port: p.clone(),
                },
                i.clone(),
            )
        })
        .expect("internal link");
    s.apply(
        tx(
            "layout inside the subgraph",
            vec![
                EditOp::AddReroute {
                    scope: inner.clone(),
                    id: r("r_dup"),
                    pos: [100.0, 40.0],
                },
                EditOp::SetRoute {
                    scope: inner.clone(),
                    to: to.clone(),
                    via: vec![RerouteId::new("r_dup")],
                },
                EditOp::AddFrame {
                    scope: inner,
                    id: Some(FrameId::new("f_dup")),
                    frame: Frame {
                        rect: [90.0, 20.0, 60.0, 50.0],
                        title: "inner".into(),
                        color: TokenName::new("accent"),
                        locked: false,
                        mode: Default::default(),
                        extra: Default::default(),
                    },
                },
            ],
        ),
        ui(),
        None,
    )
    .expect("inner layout");
    let call = s
        .snapshot()
        .nodes
        .iter()
        .find(|(_, x)| matches!(x.ty, NodeTypeRef::Subgraph(_)))
        .map(|(k, _)| k.clone())
        .unwrap();
    let a = s
        .apply(
            tx(
                "Ungroup",
                vec![EditOp::ExpandSubgraphCall {
                    scope: Scope::Root,
                    id: call,
                    ids: Default::default(),
                }],
            ),
            ui(),
            None,
        )
        .expect("expand");
    let d = s.snapshot();
    let l = d
        .layout
        .0
        .get("root")
        .or_else(|| d.layout.0.get(""))
        .expect("root layout");
    let dangling = l.routes.iter().filter(|(k, v)| {
        let ok_key = k.parse::<InPortRef>().ok().is_some_and(|p| {
            matches!(
                d.nodes.get(&p.node).and_then(|x| x.inputs.get(&p.port)),
                Some(Input::Link { .. })
            )
        });
        !ok_key || v.iter().any(|x| !l.reroutes.contains_key(x))
    });
    println!(
        "   group + ungroup with a reroute and a frame inside (ids colliding with outer ones):"
    );
    println!(
        "   outer reroutes {:?}, frames {:?}",
        l.reroutes.keys().map(|k| k.to_string()).collect::<Vec<_>>(),
        l.frames
            .values()
            .map(|f| f.title.clone())
            .collect::<Vec<_>>()
    );
    println!(
        "   routes {:?}; dangling routes: {}",
        l.routes,
        dangling.count()
    );
    println!("   id_map {}", j(&a.id_map));
    s.undo(ui());
    let redo = s.redo(ui());
    println!(
        "   redo reproduces the same ids: {}",
        redo.is_some() && *s.snapshot() == *d
    );
    for _ in 0..5 {
        s.undo(ui());
    }
}
