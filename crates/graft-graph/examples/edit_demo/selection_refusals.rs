use super::*;

pub fn run(s: &mut Session) {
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
    refused(
        s,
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
                    aliases: Default::default(),
                    extra: Default::default(),
                },
                bind: vec![inp("n_save", "images")],
            },
        }),
    );
    refused(
        s,
        "Latent into a Clip port",
        t(EditOp::Connect {
            scope: Scope::Root,
            from: out("n_latent", "latent"),
            to: inp("n_pos", "clip"),
        }),
    );
    refused(
        s,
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
        s,
        "a link that closes a loop",
        t(EditOp::Connect {
            scope: Scope::Root,
            from: out("n_hires", "latent"),
            to: inp("n_hires_up", "latent"),
        }),
    );
    refused(s, "steps = 500", t(set("n_base", "steps", json!(500))));
    refused(
        s,
        "sampler = nope",
        t(set("n_base", "sampler", json!("nope"))),
    );
    refused(
        s,
        "a string where a Seed goes",
        t(set("n_seed", "seed", json!("abc"))),
    );
    refused(
        s,
        "a filename prefix with a path separator (regex constraint)",
        t(set("n_save", "filename_prefix", json!("../out/x"))),
    );
    refused(s, "an unknown port", t(set("n_base", "stepz", json!(5))));
    refused(
        s,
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
}
