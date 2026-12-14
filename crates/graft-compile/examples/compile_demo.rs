//! Compiler walk-through.
//!
//! `cargo run -p graft-compile --example compile_demo`: compiles both contract examples against the
//! generated plugin manifests and prints the plans; shows that editing one constant changes only the keys downstream of it and that moving a node
//! changes none; resolves `TextEncodeFlux.max_length = auto` for dev and schnell; refuses a
//! decoder-only VAE where an encoder is needed (also inside an explicit `Map` body that receives the VAE
//! as a parameter); compiles a graph with every region kind; advances increment seeds; shows that
//! side-effect and `cache: none` nodes, everything reading them and every region holding them have no key;
//! shows that a run targeting one node (Run to Here) plans exactly that node and what it reads, with the
//! full run's keys; shows that a bypassed or muted frame compiles exactly like bypassing or muting the nodes
//! it holds.
//! `--plugins <dir>` reads the generated manifests from another plugin folder.

mod support;

use graft_compile::*;
use graft_graph::{GraphDoc, Input, Scope, Session};
use graft_std::{BankSource, StdFolder};
use graft_types::*;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};
use support::{Models, Specs, contract_example, graph};

struct Env {
    specs: Specs,
    files: InputDir,
    hashes: BTreeMap<PluginName, String>,
    envs: BTreeMap<PluginName, String>,
    seeds: JsonSeedState,
}

impl Env {
    fn compile(
        &self,
        doc: &GraphDoc,
        inputs: &[(&str, Value)],
        run_index: u32,
    ) -> Result<Plan, graft_graph::Diagnostics> {
        self.compile_with(doc, inputs, run_index, Targets::AllOutputs, Vec::new())
    }
    fn compile_with(
        &self,
        doc: &GraphDoc,
        inputs: &[(&str, Value)],
        run_index: u32,
        targets: Targets,
        set: Vec<(InPortRef, Value)>,
    ) -> Result<Plan, graft_graph::Diagnostics> {
        let opts = CompileOptions {
            targets,
            inputs: inputs
                .iter()
                .map(|(k, v)| (PortName::new(*k), v.clone()))
                .collect(),
            set,
            seeds: &self.seeds,
            run_index,
            models: &Models,
            files: &self.files,
            folder: &StdFolder::new(
                BankSource::new(vec![
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/fixtures/banks"),
                ])
                .with_document(&doc.banks),
            ),
            impl_hashes: &self.hashes,
            environments: &self.envs,
        };
        compile(doc, &self.specs, &opts)
    }
    fn plan(&self, doc: &GraphDoc, inputs: &[(&str, Value)]) -> Plan {
        self.compile(doc, inputs, 0).unwrap_or_else(|d| {
            for x in &d.0 {
                println!(
                    "   {:?} {} {}: {}",
                    x.severity,
                    x.code,
                    x.node.as_ref().map_or("", |n| n.as_str()),
                    x.message
                );
            }
            panic!("compile failed")
        })
    }
}

fn set(doc: &mut GraphDoc, node: &str, port: &str, value: Value) {
    let n = doc
        .node_mut(&Scope::Root, &NodeId::new(node))
        .expect("node exists");
    n.inputs.insert(PortName::new(port), Input::Const { value });
}

fn link(doc: &mut GraphDoc, node: &str, port: &str, from: &str) {
    let n = doc
        .node_mut(&Scope::Root, &NodeId::new(node))
        .expect("node exists");
    n.inputs.insert(
        PortName::new(port),
        Input::Link {
            from: from.parse().expect("node:port"),
        },
    );
}

/// Every key of a plan by node path, region bodies included (marked with the region node's path).
fn keys(plan: &Plan) -> BTreeMap<String, String> {
    fn walk(
        nodes: &[PlanNode],
        regions: &[Region],
        inside: &str,
        out: &mut BTreeMap<String, String>,
    ) {
        for n in nodes {
            out.insert(
                format!("{inside}{}", n.path),
                n.key.map_or_else(|| "uncached".into(), |k| k.to_string()),
            );
            if let ExecTarget::Region(r) = &n.exec {
                let r = &regions[*r];
                let within = format!("{inside}{} :: ", n.path);
                walk(&r.body.nodes, &r.body.regions, &within, out);
                if let RegionKind::If { otherwise, .. } = &r.kind {
                    walk(&otherwise.nodes, &otherwise.regions, &within, out);
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(&plan.nodes, &plan.regions, "", &mut out);
    out
}

/// Top-level plan nodes reading (transitively) from the nodes whose path starts with `from`.
fn downstream(plan: &Plan, from: &str) -> BTreeSet<String> {
    let mut hit: BTreeSet<usize> = plan
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.path.0 == from)
        .map(|(i, _)| i)
        .collect();
    for (i, n) in plan.nodes.iter().enumerate() {
        let reads = |v: &PlanInput| -> bool {
            match v {
                PlanInput::Link { node, .. } => hit.contains(node),
                PlanInput::Lazy(inner) => {
                    matches!(**inner, PlanInput::Link { node, .. } if hit.contains(&node))
                }
                _ => false,
            }
        };
        if n.inputs.values().any(reads) {
            hit.insert(i);
        }
    }
    hit.into_iter()
        .map(|i| plan.nodes[i].path.0.clone())
        .collect()
}

/// Top-level plan nodes the node `to` reads (transitively), itself included.
fn upstream(plan: &Plan, to: &str) -> BTreeSet<String> {
    let mut stack: Vec<usize> = plan
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.path.0 == to)
        .map(|(i, _)| i)
        .collect();
    let mut hit = BTreeSet::new();
    while let Some(i) = stack.pop() {
        if !hit.insert(i) {
            continue;
        }
        for v in plan.nodes[i].inputs.values() {
            match v {
                PlanInput::Link { node, .. } => stack.push(*node),
                PlanInput::Lazy(inner) => {
                    if let PlanInput::Link { node, .. } = **inner {
                        stack.push(node);
                    }
                }
                _ => {}
            }
        }
    }
    hit.into_iter()
        .map(|i| plan.nodes[i].path.0.clone())
        .collect()
}

fn compare(label: &str, before: &Plan, after: &Plan, edited: &str) {
    let (a, b) = (keys(before), keys(after));
    let changed: BTreeSet<String> = a
        .iter()
        .filter(|(p, k)| b.get(*p) != Some(k))
        .map(|(p, _)| p.clone())
        .collect();
    println!("   {label}: {} of {} keys changed", changed.len(), a.len());
    for (path, k) in &a {
        let mark = if changed.contains(path) {
            "CHANGED"
        } else {
            "same"
        };
        let after = b.get(path).map_or("-", |s| &s[..12.min(s.len())]);
        println!(
            "     {path:<44} {:<12} -> {after:<12} {mark}",
            &k[..12.min(k.len())]
        );
    }
    if !edited.is_empty() {
        let top: BTreeSet<String> = changed
            .iter()
            .filter(|p| !p.contains(" :: "))
            .cloned()
            .collect();
        let expected = downstream(before, edited);
        println!(
            "   changed top-level nodes == {edited} and everything downstream of it in the plan: {}",
            top == expected
        );
        println!(
            "   region-body keys changed: {}",
            changed.iter().filter(|p| p.contains(" :: ")).count()
        );
    }
}

fn find<'a>(plan: &'a Plan, path: &str) -> &'a PlanNode {
    plan.nodes
        .iter()
        .find(|n| n.path.0 == path)
        .expect("node in plan")
}

fn resolved_input(plan: &Plan, node: &str, port: &str) -> String {
    let n = plan
        .resolved
        .node(&Scope::Root, &NodeId::new(node))
        .expect("node");
    match n.inputs.get(&PortName::new(port)) {
        Some(Input::Const { value }) => value.to_string(),
        Some(Input::Link { from }) => format!("link {from}"),
        None => "absent".into(),
    }
}

fn section(title: &str) {
    println!("\n==== {title}");
}

/// Every node of a plan with its key (or `uncached`) and idempotency key, region bodies indented.
fn key_table(plan: &Plan) {
    fn walk(nodes: &[PlanNode], regions: &[Region], pad: &str) {
        for n in nodes {
            let effect = n.effect.as_ref().map_or(String::new(), |e| {
                format!("  effect, idempotency {}", &e.0[..16])
            });
            println!("   {pad}{:<32} key {:<12}{effect}", n.path.0, short_key(n));
            if let ExecTarget::Region(r) = &n.exec {
                let r = &regions[*r];
                walk(&r.body.nodes, &r.body.regions, &format!("{pad}| "));
                if let RegionKind::If { otherwise, .. } = &r.kind {
                    walk(
                        &otherwise.nodes,
                        &otherwise.regions,
                        &format!("{pad}| else "),
                    );
                }
            }
        }
    }
    walk(&plan.nodes, &plan.regions, "");
}

fn diagnostics(r: Result<Plan, graft_graph::Diagnostics>) {
    match r {
        Ok(_) => println!("   unexpectedly compiled"),
        Err(d) => d.0.iter().for_each(|x| {
            println!(
                "   {:?} {} at {}: {}",
                x.severity,
                x.code,
                x.node.as_ref().map_or("-", |n| n.as_str()),
                x.message
            )
        }),
    }
}

fn plugins_arg() -> Option<std::path::PathBuf> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == "--plugins")
        .and_then(|i| args.get(i + 1))
        .map(Into::into)
}

fn main() {
    let specs = Specs::load(plugins_arg());
    let inputs = std::env::temp_dir().join(format!("graft-compile-demo-{}", std::process::id()));
    std::fs::create_dir_all(&inputs).expect("temporary input folder");
    let env = Env {
        hashes: specs.impl_hashes(),
        envs: specs.environments(),
        seeds: JsonSeedState::in_memory(),
        files: InputDir::new(&inputs),
        specs,
    };

    section("node specs: the generated plugin manifests");
    for ty in env.specs.node_table() {
        println!("   {ty}");
    }
    for (p, h) in &env.hashes {
        println!("   impl hash {p:<14} {}", &h[..16.min(h.len())]);
    }

    let sdxl = contract_example("sdxl-vpred-full.graft");
    let flux = contract_example("flux-dev-gguf-sdxl-detail.graft");
    let fixed = [("seed", json!({"mode": "fixed", "value": 42}))];

    section("1. sdxl-vpred-full (interface override: seed fixed 42)");
    let p1 = env.plan(&sdxl, &fixed);
    print!("{}", p1.render());

    section("2. flux-dev-gguf-sdxl-detail");
    let p2 = env.plan(&flux, &[]);
    print!("{}", p2.render());

    section("3. TextEncodeFlux.max_length = auto");
    let show = |label: &str, p: &Plan| {
        let n = find(p, "n_fpos");
        let v = n
            .inputs
            .get(&PortName::new("max_length"))
            .map(|v| format!("{v:?}"))
            .unwrap_or_default();
        let model = find(p, "n_unet")
            .output_types
            .values()
            .next()
            .map(|t| t.to_string())
            .unwrap_or_default();
        println!(
            "   {label:<32} transformer {model:<20} plan max_length {v:<28} resolved doc {}",
            resolved_input(p, "n_fpos", "max_length")
        );
    };
    show("dev transformer", &p2);
    let mut schnell = flux.clone();
    set(
        &mut schnell,
        "n_unet",
        "file",
        json!({"name": "flux-schnell-transformer.safetensors", "kind": "diffusion_model", "arch": "flux1.schnell"}),
    );
    show("schnell transformer", &env.plan(&schnell, &[]));
    let mut explicit = schnell.clone();
    set(&mut explicit, "n_fpos", "max_length", json!("512"));
    show("schnell, explicit 512 wins", &env.plan(&explicit, &[]));

    section(
        "4. cache keys: moving a node changes none, editing a constant changes only what is downstream",
    );
    let mut moved = sdxl.clone();
    if let Some(l) = moved
        .layout
        .0
        .get_mut("root")
        .and_then(|s| s.nodes.get_mut(&NodeId::new("n_base")))
    {
        l.pos = [5000.0, -3000.0];
    }
    if let Some(n) = moved.node_mut(&Scope::Root, &NodeId::new("n_hires")) {
        n.title = Some("Renamed hires pass".into());
    }
    compare(
        "sdxl, n_base moved and n_hires retitled",
        &p1,
        &env.plan(&moved, &fixed),
        "",
    );
    let mut edited = sdxl.clone();
    set(&mut edited, "n_hires", "steps", json!(24));
    compare(
        "sdxl, n_hires.steps 20 -> 24",
        &p1,
        &env.plan(&edited, &fixed),
        "n_hires",
    );
    let mut fedit = flux.clone();
    set(&mut fedit, "n_fpos", "guidance", json!(4.0));
    compare(
        "flux, n_fpos.guidance 3.5 -> 4.0",
        &p2,
        &env.plan(&fedit, &[]),
        "n_fpos",
    );

    section("5. capability check: a decoder-only VAE where the face detailer encodes");
    let mut bad = sdxl.clone();
    link(&mut bad, "n_face", "vae", "n_vae:vae");
    match env.compile(&bad, &fixed, 0) {
        Ok(_) => println!("   unexpectedly compiled"),
        Err(d) => d.0.iter().for_each(|x| {
            println!(
                "   {:?} {} at {}: {}",
                x.severity,
                x.code,
                x.node.as_ref().map_or("-", |n| n.as_str()),
                x.message
            )
        }),
    }
    let mut missing = flux.clone();
    set(
        &mut missing,
        "n_ae",
        "vae",
        json!({"name": "missing-autoencoder.safetensors", "kind": "vae", "arch": "flux1"}),
    );
    match env.compile(&missing, &[], 0) {
        Ok(_) => println!("   unexpectedly compiled"),
        Err(d) => d.0.iter().for_each(|x| {
            println!(
                "   {:?} {} at {}: {}",
                x.severity,
                x.code,
                x.node.as_ref().map_or("-", |n| n.as_str()),
                x.message
            )
        }),
    }

    section(
        "6. regions: implicit map fusion, Map, Loop, If (constant), Retry, lazy Switch, muted and bypassed nodes",
    );
    let regions = graph("regions.graft");
    let rp = env.plan(&regions, &[]);
    print!("{}", rp.render());
    let in_plan = keys(&rp);
    let gone: Vec<&str> = regions
        .nodes
        .keys()
        .map(|id| id.as_str())
        .filter(|id| {
            !in_plan
                .keys()
                .any(|p| p == id || p.ends_with(&format!(":: {id}")))
        })
        .collect();
    println!(
        "   document nodes not in the plan (folded, bypassed, muted, pruned): {}",
        gone.join(", ")
    );

    section(
        "7. seeds: increment advances per committed run and per run_index; random changes keys",
    );
    for round in 0..3 {
        let p = env.compile(&flux, &[], 0).expect("compiles");
        println!(
            "   run {round}: seeds {:?}  n_fsamp key {}",
            p.seeds,
            short_key(find(&p, "n_fsamp"))
        );
        env.seeds.commit(&p.graph_id, &p.seeds);
    }
    let ahead = env.compile(&flux, &[], 2).expect("compiles");
    println!("   run_index 2 without a commit: seeds {:?}", ahead.seeds);
    let (r1, r2) = (env.plan(&sdxl, &[]), env.plan(&sdxl, &[]));
    println!(
        "   sdxl random seed, two compiles: {:?} vs {:?}",
        r1.seeds, r2.seeds
    );
    println!(
        "   n_base keys differ: {}",
        find(&r1, "n_base").key != find(&r2, "n_base").key
    );
    println!(
        "   resolved doc n_seed.seed: {} (fixed, reproduces the run)",
        resolved_input(&r1, "n_seed", "seed")
    );

    section("8. targets and overrides");
    let summary = |label: &str, p: &Plan| {
        let outs: Vec<String> = p
            .outputs
            .iter()
            .map(|o| {
                format!(
                    "{}{}.{}",
                    o.name
                        .as_ref()
                        .map_or(String::new(), |n| format!("{n} <- ")),
                    p.nodes[o.node].path,
                    o.port
                )
            })
            .collect();
        println!(
            "   {label}: {} nodes, last {}, outputs [{}]",
            p.nodes.len(),
            p.nodes.last().map_or("-", |n| n.path.0.as_str()),
            outs.join(", ")
        );
    };
    summary("all output nodes", &p1);
    let iface = env
        .compile_with(&sdxl, &fixed, 0, Targets::Interface, Vec::new())
        .expect("compiles");
    summary("interface outputs (SaveImage pruned)", &iface);
    let upto = env
        .compile_with(
            &sdxl,
            &fixed,
            0,
            Targets::Nodes(vec![NodePath("n_decode".into())]),
            Vec::new(),
        )
        .expect("compiles");
    summary("target n_decode only", &upto);
    // Run to Here: the targeted plan is exactly the full plan's n_decode and what it reads, with the
    // same keys, so the run cache gives back every result the full run made.
    let (full, part) = (keys(&p1), keys(&upto));
    let same_keys = part.iter().all(|(p, k)| full.get(p) == Some(k));
    let top: BTreeSet<String> = upto.nodes.iter().map(|n| n.path.0.clone()).collect();
    println!(
        "   Run to Here plan == the full plan's n_decode and its ancestors: {}; keys equal: {same_keys}",
        top == upstream(&p1, "n_decode")
    );
    let style = [
        ("seed", json!({"mode": "fixed", "value": 42})),
        ("look_strength", json!(1.2)),
    ];
    let over = env
        .compile_with(
            &sdxl,
            &style,
            0,
            Targets::AllOutputs,
            vec![("n_base:cfg".parse().expect("ref"), json!(7.5))],
        )
        .expect("compiles");
    let show = |p: &Plan, node: &str, port: &str| {
        format!(
            "{:?}",
            find(p, node)
                .inputs
                .get(&PortName::new(port))
                .expect("input")
        )
    };
    println!(
        "   interface look_strength=1.2 -> n_lora_b.strength_model {}; --set n_base:cfg=7.5 -> {}",
        show(&over, "n_lora_b", "strength_model"),
        show(&over, "n_base", "cfg")
    );
    println!(
        "   resolved doc: n_lora_b.strength_model {}, n_base.cfg {}",
        resolved_input(&over, "n_lora_b", "strength_model"),
        resolved_input(&over, "n_base", "cfg")
    );
    match env.compile_with(
        &sdxl,
        &[("nope", json!(1)), ("look_strength", json!("loud"))],
        0,
        Targets::AllOutputs,
        Vec::new(),
    ) {
        Ok(_) => println!("   unexpectedly compiled"),
        Err(d) => {
            d.0.iter()
                .for_each(|x| println!("   {:?} {}: {}", x.severity, x.code, x.message))
        }
    }
    section(
        "9. side effects: no key for effect and cache: none nodes, their readers and the regions holding them",
    );
    let fx = env.plan(&graph("effects.graft"), &[]);
    key_table(&fx);
    let again = env.plan(&graph("effects.graft"), &[]);
    let same: Vec<&str> = fx
        .nodes
        .iter()
        .zip(&again.nodes)
        .filter(|(a, b)| a.effect.is_some() && a.effect == b.effect)
        .map(|(a, _)| a.path.0.as_str())
        .collect();
    println!(
        "   idempotency keys stable across compiles: {}",
        same.join(", ")
    );

    section("10. explicit Map body reading model handles through parameters");
    let vm = graph("vae_map.graft");
    let vp = env.plan(&vm, &[]);
    let refine = find(&vp, "n_refine");
    let ExecTarget::Region(r) = &refine.exec else {
        panic!("n_refine is a region")
    };
    for n in &vp.regions[*r].body.nodes {
        let models: Vec<&str> = n
            .resources
            .models
            .iter()
            .map(|m| &m.as_str()[..8])
            .collect();
        println!(
            "   {:<16} resources.models [{}] model_bytes {:.2} GB",
            n.path.0,
            models.join(", "),
            n.resources.model_bytes as f64 / 1e9
        );
    }
    println!(
        "   n_refine key {} (outer inputs and body digest)",
        short_key(refine)
    );
    let mut decoder_only = vm.clone();
    link(&mut decoder_only, "n_refine", "vae", "n_vae:vae");
    println!("   n_refine.vae <- n_vae (decoder-only VAE file):");
    diagnostics(env.compile(&decoder_only, &[], 0));
    section("11. input files: the key covers the file's content, read at compile time");
    let photo = inputs.join("input-photo.png");
    let doc = graph("input_file.graft");
    std::fs::write(&photo, b"first version of the input image").expect("write input");
    let a = env.plan(&doc, &[]);
    println!(
        "   n_load.file in the plan: {:?}",
        find(&a, "n_load")
            .inputs
            .get(&PortName::new("file"))
            .expect("file input")
    );
    let b = env.plan(&doc, &[]);
    println!(
        "   same file, compiled again: n_load key {} -> {}",
        short_key(find(&a, "n_load")),
        short_key(find(&b, "n_load"))
    );
    std::fs::write(&photo, b"edited input image, same path").expect("write input");
    compare(
        "input-photo.png edited in place",
        &a,
        &env.plan(&doc, &[]),
        "n_load",
    );
    std::fs::remove_file(&photo).expect("remove input");
    println!("   input-photo.png removed:");
    diagnostics(env.compile(&doc, &[], 0));
    let _ = std::fs::remove_dir(&inputs);
    section(
        "12. editor typing (Session::validate, port_types): flow nodes and plugin subgraph nodes",
    );
    let shared: std::sync::Arc<dyn graft_graph::SpecSource> =
        std::sync::Arc::new(Specs::load(plugins_arg()));
    for (name, doc, nodes) in [
        ("sdxl-vpred-full", sdxl.clone(), &["n_face"][..]),
        (
            "regions",
            graph("regions.graft"),
            &["n_map", "n_loop", "n_if", "n_retry"][..],
        ),
        ("vae_map", graph("vae_map.graft"), &["n_refine"][..]),
    ] {
        let (session, _) = Session::new(doc, shared.clone(), std::sync::Arc::new(Models));
        let diags = session.validate();
        let shown: Vec<String> = diags
            .0
            .iter()
            .filter(|d| d.severity != graft_graph::Severity::Info)
            .map(|d| {
                format!(
                    "{:?} {} {}: {}",
                    d.severity,
                    d.code,
                    d.node.as_ref().map_or("-", |n| n.as_str()),
                    d.message
                )
            })
            .collect();
        println!("   {name}: {} warnings or errors", shown.len());
        shown.iter().for_each(|s| println!("     {s}"));
        for id in nodes {
            let ports = session.port_types(&Scope::Root, &NodeId::new(*id));
            let fmt = |ps: &[(PortName, Option<Type>)]| {
                ps.iter()
                    .map(|(p, t)| {
                        format!("{p}: {}", t.as_ref().map_or("?".into(), |t| t.to_string()))
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            println!(
                "     {id} ports: in [{}] out [{}]",
                fmt(&ports.inputs),
                fmt(&ports.outputs)
            );
        }
    }
    let mut wrong = sdxl.clone();
    link(&mut wrong, "n_face", "image", "n_ckpt:vae");
    let mut bad_over = graph("regions.graft");
    if let Some(n) = bad_over.node_mut(&Scope::Root, &NodeId::new("n_map")) {
        n.props.insert("over".into(), json!(["prompt"]));
    }
    for (label, doc) in [
        ("sdxl, n_face.image <- n_ckpt:vae", wrong),
        ("regions, n_map over [prompt]", bad_over),
    ] {
        let (session, _) = Session::new(doc, shared.clone(), std::sync::Arc::new(Models));
        println!("   {label}:");
        session
            .validate()
            .0
            .iter()
            .filter(|d| d.severity == graft_graph::Severity::Error)
            .for_each(|d| {
                println!(
                    "     {:?} {} {}: {}",
                    d.severity,
                    d.code,
                    d.node.as_ref().map_or("-", |n| n.as_str()),
                    d.message
                )
            });
    }

    section(
        "13. frame modes: a bypassed or muted frame compiles like bypassing or muting its nodes",
    );
    frame_modes(&env, &flux);
}

/// Frame modes against per-node modes on the FLUX + SDXL detail example: a bypassed frame around the
/// detail and upscale section, a muted frame around the detail section and its save (a second save
/// keeps the base pass an output), innermost membership, and an old document loading unchanged.
fn frame_modes(env: &Env, flux: &GraphDoc) {
    use graft_graph::{Frame, FrameMode, NodeMode};
    let root = Scope::Root;
    let with_frame = |doc: &GraphDoc, rect: [f32; 4], mode: FrameMode| {
        let mut d = doc.clone();
        d.scope_layout_mut(&root).frames.insert(
            FrameId::new("f_detail"),
            Frame {
                rect,
                title: "Detail".into(),
                color: TokenName::new("label2"),
                locked: false,
                mode,
            },
        );
        d
    };
    let with_modes = |doc: &GraphDoc, ids: &[&str], mode: NodeMode| {
        let mut d = doc.clone();
        for id in ids {
            d.node_mut(&root, &NodeId::new(*id)).expect("node").mode = mode;
        }
        d
    };
    let outcome = |r: Result<Plan, graft_graph::Diagnostics>| match r {
        Ok(p) => (p.render(), keys(&p)),
        Err(d) => (
            d.0.iter()
                .map(|x| format!("{} {}", x.code, x.message))
                .collect::<Vec<_>>()
                .join("; "),
            BTreeMap::new(),
        ),
    };
    // n_face [1300, 0] and n_up [1625, 0]; n_upmodel [1300, 700] and n_save [1900, 0] stay outside.
    let detail = [1250.0, -50.0, 600.0, 400.0];
    let held = ["n_face", "n_up"];
    let framed = with_frame(flux, detail, FrameMode::Bypass);
    let members: Vec<String> = framed
        .scope_layout(&root)
        .expect("layout")
        .frame_members()
        .into_iter()
        .filter(|(_, f)| f.as_str() == "f_detail")
        .map(|(n, _)| n.to_string())
        .collect();
    println!("   f_detail holds {members:?}");
    let a = outcome(env.compile(&framed, &[], 0));
    let b = outcome(env.compile(&with_modes(flux, &held, NodeMode::Bypass), &[], 0));
    if a.1.is_empty() {
        println!("   both refused: {}", a.0);
    }
    println!(
        "   bypassed frame == bypassing {held:?}: plan {} keys {} ({} nodes keyed)",
        a.0 == b.0,
        a.1 == b.1,
        a.1.len()
    );
    // A second save on the base pass keeps an output when the detail section and its save are muted.
    let mut two = flux.clone();
    let save = two.nodes[&NodeId::new("n_save")].clone();
    two.nodes.insert(NodeId::new("n_save2"), save);
    link(&mut two, "n_save2", "images", "n_fdec:image");
    let mut pos = two.scope_layout(&root).expect("layout").nodes[&NodeId::new("n_save")].clone();
    pos.pos = [1900.0, 1200.0];
    two.scope_layout_mut(&root)
        .nodes
        .insert(NodeId::new("n_save2"), pos);
    let muted_rect = [1250.0, -50.0, 900.0, 850.0];
    let muted = ["n_face", "n_upmodel", "n_up", "n_save"];
    let a = outcome(env.compile(&with_frame(&two, muted_rect, FrameMode::Mute), &[], 0));
    let b = outcome(env.compile(&with_modes(&two, &muted, NodeMode::Muted), &[], 0));
    println!(
        "   muted frame == muting {muted:?}: plan {} keys {} ({} nodes keyed)",
        a.0 == b.0,
        a.1 == b.1,
        a.1.len()
    );
    // Innermost wins: an active inner frame inside a muted outer one leaves its nodes to the outer
    // mode; a bypassed inner frame overrides the muted outer one.
    let mut nested = with_frame(flux, detail, FrameMode::Bypass);
    nested.scope_layout_mut(&root).frames.insert(
        FrameId::new("f_outer"),
        Frame {
            rect: [1200.0, -100.0, 1000.0, 1000.0],
            title: "Outer".into(),
            color: TokenName::new("label4"),
            locked: false,
            mode: FrameMode::Mute,
        },
    );
    let modes = nested.frame_modes(&root);
    println!(
        "   nested: n_face {:?} (inner bypass), n_save {:?} (outer mute only), n_ckpt {:?}",
        modes.get(&NodeId::new("n_face")),
        modes.get(&NodeId::new("n_save")),
        modes.get(&NodeId::new("n_ckpt"))
    );
    // The example's own frames: n_ckpt lies in both, the SDXL frame is the smaller one.
    let l = flux.scope_layout(&root).expect("layout");
    println!(
        "   n_ckpt's innermost frame: {:?}",
        l.frame_members().get(&NodeId::new("n_ckpt"))
    );
    // An old document (no frame modes) loads unchanged and a frame mode round-trips.
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/contracts/examples/flux-dev-gguf-sdxl-detail.graft");
    let text = std::fs::read_to_string(path).expect("example");
    let raw: Value = serde_json::from_str(&text).expect("json");
    // Numbers compared as the f32 the layout holds (the file writes -725 and 0.6).
    fn norm(v: &Value) -> Value {
        match v {
            Value::Number(n) => json!(n.as_f64().map(|f| f as f32)),
            Value::Array(a) => Value::Array(a.iter().map(norm).collect()),
            Value::Object(o) => {
                Value::Object(o.iter().map(|(k, v)| (k.clone(), norm(v))).collect())
            }
            other => other.clone(),
        }
    }
    let layout = serde_json::to_value(&flux.layout).expect("layout");
    println!(
        "   old document: layout written back unchanged {}, every frame active {}",
        norm(&layout) == norm(&raw["layout"]),
        l.frames.values().all(|f| f.mode.is_active())
    );
    let json =
        serde_json::to_value(&framed.scope_layout(&root).expect("layout").frames).expect("frames");
    let back: BTreeMap<FrameId, Frame> = serde_json::from_value(json.clone()).expect("frames");
    println!(
        "   f_detail written as {}, round trip equal {}",
        json["f_detail"]["mode"],
        &back == &framed.scope_layout(&root).expect("layout").frames
    );
}
