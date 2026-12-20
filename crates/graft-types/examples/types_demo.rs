//! Assignability table and node typing.
//!
//! `cargo run -p graft-types --example types_demo`: registers the architectures of the committed
//! core plugin manifest, prints the port-level assignability table, the snap ranking for one target
//! port, and node-instance typing for the cases the contract names (arch binding along an ancestor
//! chain, `List` → `T` implicit maps, the bounded `T` of `Compare`).

use graft_types::*;
use std::collections::BTreeMap;

fn ty(s: &str) -> Type {
    s.parse().unwrap_or_else(|e| panic!("{e}"))
}
fn expr(s: &str) -> TypeExpr {
    s.parse().unwrap_or_else(|e| panic!("{e}"))
}

fn show(c: &Connectable) -> String {
    match c {
        Connectable::Exact => "ok    exact".into(),
        Connectable::Coerces(c) => format!("ok    coerces ({c:?})"),
        Connectable::Maps => "ok    implicit map".into(),
        Connectable::No(m) => format!("NO    {m}"),
    }
}

fn binds(env: &Bindings) -> String {
    let a = env.archs.iter().map(|(k, v)| format!("{k}={v}"));
    let t = env.types.iter().map(|(k, v)| format!("{k}={v}"));
    let all: Vec<String> = a.chain(t).collect();
    if all.is_empty() {
        String::new()
    } else {
        format!("  [{}]", all.join(", "))
    }
}

/// A node spec fixture: `(name, type)` inputs and outputs plus type params as JSON.
fn spec(
    id: &str,
    inputs: &[(&str, &str)],
    outputs: &[(&str, &str)],
    params: serde_json::Value,
) -> NodeSpec {
    let ports = |ps: &[(&str, &str)]| {
        ps.iter()
            .map(|(n, t)| serde_json::json!({"name": n, "ty": t}))
            .collect::<Vec<_>>()
    };
    serde_json::from_value(serde_json::json!({
        "id": id, "version": "1.0", "title": id, "category": "demo", "implementations": [],
        "inputs": ports(inputs), "outputs": ports(outputs), "type_params": params,
    }))
    .expect("fixture spec")
}

fn archs() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/plugins/graft-core-nodes/graft-plugin.json"
    );
    let manifest: PluginManifest =
        serde_json::from_str(&std::fs::read_to_string(path).expect("core manifest"))
            .expect("manifest parses");
    let (mut reg, errors) = ArchRegistry::from_manifests([&manifest]);
    println!(
        "== arch registry (from the {} {} manifest)",
        manifest.name, manifest.version
    );
    for e in reg.iter() {
        let id = &e.spec.id;
        let latent = reg.latent(id).map_or("-".into(), |l| {
            format!("{} ch /{}", l.channels, l.downscale)
        });
        let chain: Vec<String> = reg.ancestors(id).iter().map(ToString::to_string).collect();
        println!(
            "   {:<14} {:<16} latent {:<9} chain {}",
            id.as_str(),
            reg.title(id),
            latent,
            chain.join(" -> ")
        );
    }
    println!("   refused while loading: {errors:?}");
    let plugin = PluginName::new("demo.plugin");
    let arch = |id: &str, parent: Option<&str>| ArchSpec {
        id: id.into(),
        parent: parent.map(Into::into),
        title: id.into(),
        latent: None,
        text_encoder: None,
        vae: false,
        sampling: None,
    };
    for (label, s) in [
        ("duplicate", arch("sdxl", None)),
        ("parent not declared", arch("sdxl.turbo", None)),
        ("parent not registered", arch("flux2.dev", Some("flux2"))),
        ("bad id", arch("Flux1.Dev", Some("Flux1"))),
        ("new child", arch("sdxl.turbo", Some("sdxl"))),
    ] {
        let r = reg.register(&plugin, s);
        println!(
            "   register {label:<22} -> {}",
            r.map_or_else(|e| format!("refused: {e}"), |()| "registered".into())
        );
    }
    println!(
        "   children of sdxl now: {:?}",
        reg.children(&"sdxl".into())
            .map(ToString::to_string)
            .collect::<Vec<_>>()
    );
}

fn table() {
    println!("\n== assignability: source -> destination port type");
    let bounded = || {
        let mut env = Bindings::default();
        env.type_bounds
            .insert("T".into(), vec![Type::Int, Type::Float, Type::String]);
        env
    };
    let rows: &[(&str, &str, Bindings)] = &[
        ("Model<sdxl>", "Model<flux1>", Bindings::default()),
        ("Model<flux1>", "Model<sdxl>", Bindings::default()),
        ("Latent<flux1.dev>", "Latent<sdxl>", Bindings::default()),
        ("Model<flux1.dev>", "Model<flux1>", Bindings::default()),
        ("Model<flux1>", "Model<flux1.dev>", Bindings::default()),
        ("Clip<flux1.schnell>", "Clip<flux1>", Bindings::default()),
        ("Model<flux1.dev>", "Model<A: flux1>", Bindings::default()),
        ("Model<sdxl>", "Model<A: flux1>", Bindings::default()),
        ("Model<flux1.dev>", "Model<A>", Bindings::default()),
        ("Int", "Float", Bindings::default()),
        ("Float", "Int", Bindings::default()),
        ("Seed", "Int", Bindings::default()),
        ("Int", "Seed", Bindings::default()),
        ("Image", "Mask", Bindings::default()),
        ("File<image/png>", "File<image/*>", Bindings::default()),
        ("File<text/plain>", "File<image/*>", Bindings::default()),
        (
            "ModelFile<lora>",
            "ModelFile<checkpoint>",
            Bindings::default(),
        ),
        (
            "Opaque<graft.detect.detections>",
            "Opaque<graft.detect.detections>",
            Bindings::default(),
        ),
        ("List<Image>", "Image", Bindings::default()),
        ("List<Image>", "List<Image>", Bindings::default()),
        ("List<Int>", "List<Float>", Bindings::default()),
        ("List<Int>", "Float", Bindings::default()),
        ("List<Latent<flux1.dev>>", "Latent<A>", Bindings::default()),
        ("List<Image>", "List<T>", Bindings::default()),
        ("List<Image>", "T", Bindings::default()),
        ("Int", "T (Compare: one_of Int, Float, String)", bounded()),
        ("Bool", "T (Compare: one_of Int, Float, String)", bounded()),
        ("Image", "T (Compare: one_of Int, Float, String)", bounded()),
        ("Seed", "T (Compare: one_of Int, Float, String)", bounded()),
        (
            "List<String>",
            "T (Compare: one_of Int, Float, String)",
            bounded(),
        ),
        (
            "List<Bool>",
            "T (Compare: one_of Int, Float, String)",
            bounded(),
        ),
    ];
    for (src, dst, env) in rows {
        let mut env = env.clone();
        let target = expr(dst.split(" (").next().unwrap_or(dst));
        let c: Connectable = assignable(&ty(src), &target, &mut env).into();
        println!("   {src:<34} -> {dst:<42} {}{}", show(&c), binds(&env));
    }
}

fn chains() {
    println!("\n== one variable, several inputs (ancestor-chain binding, any order)");
    let seqs: &[&[(&str, &str)]] = &[
        &[
            ("Latent<flux1>", "Latent<A>"),
            ("Model<flux1.dev>", "Model<A>"),
            ("Conditioning<flux1>", "Conditioning<A>"),
        ],
        &[("Model<flux1.dev>", "Model<A>"), ("Clip<flux1>", "Clip<A>")],
        &[
            ("Model<flux1.schnell>", "Model<A>"),
            ("Latent<flux1.dev>", "Latent<A>"),
        ],
        &[
            ("Model<sdxl>", "Model<A>"),
            ("Conditioning<flux1>", "Conditioning<A>"),
        ],
        &[("Int", "T"), ("Float", "T"), ("Int", "T")],
        &[("Float", "T"), ("String", "T")],
    ];
    for seq in seqs {
        let mut env = Bindings::default();
        let steps: Vec<String> = seq
            .iter()
            .map(|(s, d)| {
                format!(
                    "{s} -> {d}: {}{}",
                    show(&assignable(&ty(s), &expr(d), &mut env).into()).replace("    ", " "),
                    binds(&env)
                )
            })
            .collect();
        println!("   {}", steps.join("\n     then "));
    }
}

fn nodes() {
    println!("\n== node typing (type_node)");
    let none = serde_json::json!([]);
    let arch_a = serde_json::json!([{"name": "A", "kind": {"arch": {}}}]);
    let sampler = spec(
        "Sampler",
        &[
            ("model", "Model<A>"),
            ("positive", "Conditioning<A>"),
            ("latent", "Latent<A>"),
            ("seed", "Seed"),
        ],
        &[("latent", "Latent<A>")],
        arch_a.clone(),
    );
    let lora = spec(
        "LoadLoRA",
        &[
            ("model", "Model<A>"),
            ("clip", "Clip<A>"),
            ("lora", "ModelFile<lora>"),
        ],
        &[("model", "Model<A>"), ("clip", "Clip<A>")],
        arch_a.clone(),
    );
    let encode = spec(
        "TextEncodeFlux",
        &[("clip", "Clip<flux1>"), ("clip_text", "String")],
        &[("conditioning", "Conditioning<flux1>")],
        none.clone(),
    );
    let empty = spec(
        "EmptyLatent",
        &[("arch", "String"), ("width", "Int")],
        &[("latent", "Latent<A>")],
        serde_json::json!([{"name": "A", "kind": {"arch": {}}, "bind": {"from_input": "arch"}}]),
    );
    let compare = spec(
        "Compare",
        &[("op", "String"), ("a", "T"), ("b", "T")],
        &[("result", "Bool")],
        serde_json::json!([{"name": "T", "kind": {"type": {"one_of": ["Int", "Float", "String"]}}}]),
    );
    let length = spec(
        "ListLength",
        &[("list", "List<T>")],
        &[("length", "Int")],
        serde_json::json!([{"name": "T", "kind": {"type": {}}}]),
    );
    let make = spec(
        "MakeList",
        &[("items", "T")],
        &[("list", "List<T>")],
        serde_json::json!([{"name": "T", "kind": {"type": {}}}]),
    );
    let make = NodeSpec {
        inputs: make
            .inputs
            .into_iter()
            .map(|p| PortSpec {
                variadic: Some(Variadic { min: 1, max: None }),
                ..p
            })
            .collect(),
        ..make
    };
    let flux_dev: BTreeMap<VarName, ArchId> = [("A".into(), "flux1".into())].into();
    let cases: Vec<(
        &str,
        &NodeSpec,
        Vec<(&str, &str)>,
        BTreeMap<VarName, ArchId>,
    )> = vec![
        (
            "LoRA on FLUX dev",
            &lora,
            vec![("model", "Model<flux1.dev>"), ("clip", "Clip<flux1>")],
            BTreeMap::new(),
        ),
        (
            "its clip into TextEncodeFlux",
            &encode,
            vec![("clip", "Clip<flux1.dev>")],
            BTreeMap::new(),
        ),
        (
            "EmptyLatent arch = \"flux1\" (bind rule)",
            &empty,
            vec![],
            flux_dev,
        ),
        (
            "FLUX dev sampler",
            &sampler,
            vec![
                ("model", "Model<flux1.dev>"),
                ("positive", "Conditioning<flux1>"),
                ("latent", "Latent<flux1>"),
                ("seed", "Seed"),
            ],
            BTreeMap::new(),
        ),
        (
            "FLUX model, SDXL latent",
            &sampler,
            vec![
                ("model", "Model<flux1.dev>"),
                ("positive", "Conditioning<flux1>"),
                ("latent", "Latent<sdxl>"),
            ],
            BTreeMap::new(),
        ),
        (
            "schnell model, dev conditioning",
            &sampler,
            vec![
                ("model", "Model<flux1.schnell>"),
                ("positive", "Conditioning<flux1.dev>"),
            ],
            BTreeMap::new(),
        ),
        (
            "sampler over a list of latents",
            &sampler,
            vec![
                ("model", "Model<sdxl>"),
                ("positive", "Conditioning<sdxl>"),
                ("latent", "List<Latent<sdxl>>"),
            ],
            BTreeMap::new(),
        ),
        (
            "Compare Int with Float",
            &compare,
            vec![("a", "Int"), ("b", "Float")],
            BTreeMap::new(),
        ),
        (
            "Compare Bool (outside one_of)",
            &compare,
            vec![("a", "Bool"), ("b", "Bool")],
            BTreeMap::new(),
        ),
        (
            "Compare a list of Int with Int",
            &compare,
            vec![("a", "List<Int>"), ("b", "Int")],
            BTreeMap::new(),
        ),
        (
            "Compare String with Int",
            &compare,
            vec![("a", "String"), ("b", "Int")],
            BTreeMap::new(),
        ),
        (
            "ListLength of List<Image>",
            &length,
            vec![("list", "List<Image>")],
            BTreeMap::new(),
        ),
        (
            "MakeList items.0 Int, items.1 Int",
            &make,
            vec![("items.0", "Int"), ("items.1", "Int")],
            BTreeMap::new(),
        ),
    ];
    for (label, spec, links, bound) in cases {
        let links: BTreeMap<PortName, Type> = links
            .iter()
            .map(|(p, t)| (PortName::new(p), ty(t)))
            .collect();
        let t = type_node(spec, &links, &bound);
        println!("   {label} ({}){}", spec.id, binds(&t.bindings));
        for (port, r) in &t.links {
            println!(
                "      in  {:<10} {:<26} {}",
                port.as_str(),
                links[port].to_string(),
                show(&r.clone().into())
            );
        }
        let outs: Vec<String> = t
            .outputs
            .iter()
            .map(|(p, o)| {
                format!(
                    "{p}: {}",
                    o.as_ref().map_or("?".into(), ToString::to_string)
                )
            })
            .collect();
        println!(
            "      out {}{}",
            outs.join(", "),
            if t.mapped {
                "   (implicitly mapped)"
            } else {
                ""
            }
        );
    }
}

fn ranking() {
    println!("\n== snap ranking for Sampler.latent (Latent<A>, A already bound to flux1.dev)");
    let mut env = Bindings::default();
    env.archs.insert("A".into(), "flux1.dev".into());
    let target = expr("Latent<A>");
    let mut c: Vec<(&str, Connectable)> = [
        "Latent<sdxl>",
        "List<Latent<flux1>>",
        "Latent<flux1.dev>",
        "Latent<flux1>",
        "Image",
        "Latent<flux1.schnell>",
    ]
    .into_iter()
    .map(|s| (s, connectable(&ty(s), &target, &env)))
    .collect();
    c.sort_by_key(|(_, c)| c.rank());
    for (s, c) in c {
        println!("   rank {} {s:<22} {}", c.rank(), show(&c));
    }
    println!(
        "   (bindings unchanged by connectable: {})",
        binds(&env).trim()
    );
    println!("\n== substitute");
    for e in ["Latent<A>", "List<T>", "Model<B>", "Clip<sdxl>"] {
        let mut env = Bindings::default();
        env.archs.insert("A".into(), "flux1.schnell".into());
        env.types.insert("T".into(), Type::Image);
        println!(
            "   {e:<10} -> {:?}",
            substitute(&expr(e), &env).map(|t| t.to_string())
        );
    }
}

fn main() {
    archs();
    table();
    chains();
    nodes();
    ranking();
}
