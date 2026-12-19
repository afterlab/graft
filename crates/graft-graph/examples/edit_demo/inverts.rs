use super::*;

pub fn run(s: &mut Session) {
    banner("11. every edit op inverts exactly");
    let r = Scope::Root;
    let known = |s: &str| s.parse::<NodeTypeRef>().expect("type ref");
    let frame = |title: &str| Frame {
        rect: [0.0, 0.0, 400.0, 300.0],
        title: title.into(),
        color: TokenName::new("label3"),
        locked: false,
        mode: Default::default(),
        extra: Default::default(),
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
        s,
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
        s,
        "remove_nodes",
        one(EditOp::RemoveNodes {
            scope: r.clone(),
            ids: vec![n("n_neg"), n("n_save")],
            reconnect: false,
        }),
    );
    roundtrip(
        s,
        "remove_nodes (reconnect)",
        one(EditOp::RemoveNodes {
            scope: r.clone(),
            ids: vec![n("n_clipskip")],
            reconnect: true,
        }),
    );
    roundtrip(
        s,
        "connect (replaces a link)",
        one(EditOp::Connect {
            scope: r.clone(),
            from: out("n_lora_a", "clip"),
            to: inp("n_clipskip", "clip"),
        }),
    );
    roundtrip(
        s,
        "disconnect",
        one(EditOp::Disconnect {
            scope: r.clone(),
            to: inp("n_pos", "clip"),
        }),
    );
    roundtrip(s, "set_input", one(set("n_base", "steps", json!(35))));
    roundtrip(
        s,
        "reset_input",
        one(EditOp::ResetInput {
            scope: r.clone(),
            to: inp("n_base", "steps"),
        }),
    );
    roundtrip(
        s,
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
        s,
        "set_node_mode",
        one(EditOp::SetNodeMode {
            scope: r.clone(),
            ids: vec![n("n_lut"), n("n_face")],
            mode: NodeMode::Bypass,
        }),
    );
    roundtrip(
        s,
        "set_node_title",
        one(EditOp::SetNodeTitle {
            scope: r.clone(),
            id: n("n_base"),
            title: None,
        }),
    );
    roundtrip(
        s,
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
        s,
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
        s,
        "change_node_version (major)",
        one(EditOp::ChangeNodeVersion {
            scope: r.clone(),
            id: n("n_glow"),
            to: known("demo.pack@2.0/Glow"),
        }),
    );
    roundtrip(
        s,
        "add_variadic_port",
        one(EditOp::AddVariadicPort {
            scope: r.clone(),
            id: n("n_prompt"),
            port: PortName::new("values"),
        }),
    );
    roundtrip(
        s,
        "remove_variadic_port",
        one(EditOp::RemoveVariadicPort {
            scope: r.clone(),
            to: inp("n_prompt", "values.0"),
        }),
    );
    roundtrip(
        s,
        "move_nodes",
        one(EditOp::MoveNodes {
            scope: r.clone(),
            ids: vec![n("n_base"), n("n_glow")],
            delta: [12.5, -4.0],
        }),
    );
    roundtrip(
        s,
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
        s,
        "set_node_layout (none)",
        one(EditOp::SetNodeLayout {
            scope: r.clone(),
            id: n("n_base"),
            layout: None,
        }),
    );
    roundtrip(
        s,
        "add_reroute",
        one(EditOp::AddReroute {
            scope: r.clone(),
            id: None,
            pos: [3.0, 4.0],
        }),
    );
    roundtrip(
        s,
        "move_reroutes",
        one(EditOp::MoveReroutes {
            scope: r.clone(),
            ids: vec![RerouteId::new("r_demo")],
            delta: [5.0, 5.0],
        }),
    );
    roundtrip(
        s,
        "remove_reroutes",
        one(EditOp::RemoveReroutes {
            scope: r.clone(),
            ids: vec![RerouteId::new("r_demo")],
        }),
    );
    roundtrip(
        s,
        "set_route",
        one(EditOp::SetRoute {
            scope: r.clone(),
            to: inp("n_pos", "clip"),
            via: vec![],
        }),
    );
    roundtrip(
        s,
        "add_frame",
        one(EditOp::AddFrame {
            scope: r.clone(),
            id: None,
            frame: frame("New"),
        }),
    );
    roundtrip(
        s,
        "update_frame",
        one(EditOp::UpdateFrame {
            scope: r.clone(),
            id: FrameId::new("f_demo"),
            frame: frame("Renamed"),
        }),
    );
    roundtrip(
        s,
        "remove_frames",
        one(EditOp::RemoveFrames {
            scope: r.clone(),
            ids: vec![FrameId::new("f_demo")],
        }),
    );
    roundtrip(
        s,
        "expand_subgraph_call",
        one(EditOp::ExpandSubgraphCall {
            scope: r.clone(),
            id: call.clone(),
            ids: Default::default(),
        }),
    );
    roundtrip(
        s,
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
        s,
        "set_subgraph_interface",
        one(EditOp::SetSubgraphInterface {
            id: sg.clone(),
            inputs: iface.inputs[..2].to_vec(),
            outputs: iface.outputs.clone(),
            renamed_inputs: Default::default(),
            renamed_outputs: Default::default(),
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
    roundtrip(s, "remove_subgraph", one(EditOp::RemoveSubgraph { id: sg }));
    roundtrip(
        s,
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
                    aliases: Default::default(),
                    extra: Default::default(),
                },
                bind: vec![inp("n_base", "steps")],
            },
        }),
    );
    roundtrip(
        s,
        "unexpose_input",
        one(EditOp::UnexposeInput {
            name: PortName::new("seed"),
        }),
    );
    roundtrip(
        s,
        "expose_output",
        one(EditOp::ExposeOutput {
            output: InterfaceOutput {
                name: PortName::new("latent"),
                from: out("n_base", "latent"),
                label: None,
                aliases: Default::default(),
                extra: Default::default(),
            },
        }),
    );
    roundtrip(
        s,
        "unexpose_output",
        one(EditOp::UnexposeOutput {
            name: PortName::new("image"),
        }),
    );
    roundtrip(
        s,
        "set_meta",
        one(EditOp::SetMeta {
            meta: GraphMeta {
                title: "Renamed".into(),
                ..GraphMeta::default()
            },
        }),
    );
    roundtrip(
        s,
        "set_requires",
        one(EditOp::SetRequires {
            plugins: Default::default(),
        }),
    );
    roundtrip(
        s,
        "set_bank",
        one(EditOp::SetBank {
            name: "poses".into(),
            bank: None,
        }),
    );
    let fragment = s.copy(&r, &[n("n_wild"), n("n_prompt"), n("n_pos")]);
    roundtrip(
        s,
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
                    extra: Default::default(),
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
