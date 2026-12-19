//! Rust primitives and the wildcard engine.
//!
//! `cargo run -p graft-std --example std_demo`: lists the compiled-in manifests, parses banks, compiles
//! a graph made only of primitives (wildcards over document and folder banks, RandomChoice, template,
//! math, compare, switch, lists) for five seeds and prints what every output holds, then shows the
//! engine's limits and refusals (depth, unknown banks, paths that leave a folder, bad inputs).

use graft_compile::*;
use graft_graph::{Diagnostics, GraphDoc, Input, Scope};
use graft_registry::NodeRegistry;
use graft_std::*;
use graft_types::*;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf};

fn here() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples")
}

fn text_tools() {
    println!("== 8. text, path, logic and math nodes (every output; invalid regex)");
    let env = Env::new();
    let text = std::fs::read_to_string(here().join("text-tools.graft")).expect("graph");
    let mut doc = GraphDoc::load(&text).expect("graph parses");
    let plan = env
        .compile(&doc, &folder_for(&doc), None)
        .unwrap_or_else(|d| {
            print_errors(&d);
            panic!("compile failed")
        });
    for n in plan.nodes.iter().filter(|n| n.path.0.starts_with("s_")) {
        println!("   {:<14} {}", &n.path.0[2..], show(&plan, &n.path.0));
    }
    doc.node_mut(&Scope::Root, &NodeId::new("match"))
        .expect("node")
        .inputs
        .insert(
            PortName::new("pattern"),
            Input::Const {
                value: json!("(unclosed"),
            },
        );
    if let Err(d) = env.compile(&doc, &folder_for(&doc), None) {
        print_errors(&d);
    }
}

fn graph() -> GraphDoc {
    GraphDoc::load(&std::fs::read_to_string(here().join("primitives.graft")).expect("graph"))
        .expect("graph parses")
}

struct NoModels;
impl ModelResolver for NoModels {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        None
    }
}

struct Env {
    registry: NodeRegistry,
    seeds: JsonSeedState,
    files: InputDir,
    hashes: BTreeMap<PluginName, String>,
}

impl Env {
    fn new() -> Self {
        let demo: PluginManifest = serde_json::from_str(
            &std::fs::read_to_string(here().join("demo_manifest.json")).expect("manifest"),
        )
        .expect("manifest parses");
        let registry =
            NodeRegistry::load(vec![std_manifest(), flow_manifest(), demo], &[]).expect("registry");
        let hashes = registry
            .plugins()
            .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
            .collect();
        Self {
            registry,
            seeds: JsonSeedState::in_memory(),
            files: InputDir::new(here()),
            hashes,
        }
    }

    fn compile(
        &self,
        doc: &GraphDoc,
        folder: &StdFolder,
        seed: Option<u64>,
    ) -> Result<Plan, Diagnostics> {
        let set = seed
            .map(|v| {
                (
                    "n_seed:seed".parse().expect("port ref"),
                    json!({"mode": "fixed", "value": v}),
                )
            })
            .into_iter()
            .collect();
        let opts = CompileOptions {
            targets: Targets::AllOutputs,
            inputs: BTreeMap::new(),
            set,
            seeds: &self.seeds,
            run_index: 0,
            models: &NoModels,
            files: &self.files,
            folder,
            impl_hashes: &self.hashes,
            environments: &BTreeMap::new(),
        };
        compile(doc, &self.registry, &opts)
    }
}

fn folder_for(doc: &GraphDoc) -> StdFolder {
    StdFolder::new(
        BankSource::new(vec![here().join("banks")])
            .with_document(&doc.banks)
            .with_input_dir(here()),
    )
}

fn show(plan: &Plan, node: &str) -> String {
    let n = plan
        .nodes
        .iter()
        .find(|n| n.path.0 == node)
        .expect("node in plan");
    match n.inputs.get(&PortName::new("value")) {
        Some(PlanInput::Const(c)) => serde_json::to_string(c).expect("constant"),
        other => format!("not folded: {other:?}"),
    }
}

fn print_errors(d: &Diagnostics) {
    for x in &d.0 {
        println!(
            "   {:?} {} at {}: {}",
            x.severity,
            x.code,
            x.node.as_ref().map_or("-", |n| n.as_str()),
            x.message
        );
    }
}

fn expand(text: &str, seed: u64, banks: &BankSource) -> String {
    let lookup = |name: &str| banks.lookup(name);
    expand_wildcards(text, seed, "n_demo", &lookup).unwrap_or_else(|e| format!("ERROR {e}"))
}

fn manifests() {
    println!("== 1. compiled-in manifests");
    for m in [std_manifest(), flow_manifest()] {
        println!(
            "   {} {} ({} nodes, manifest_hash {}...)",
            m.name,
            m.version,
            m.nodes.len(),
            &m.manifest_hash[..12]
        );
        for n in &m.nodes {
            let ports = |ps: Vec<String>| ps.join(", ");
            let ins = n
                .inputs
                .iter()
                .map(|p| {
                    format!(
                        "{}{}: {}",
                        p.name,
                        if p.variadic.is_some() { "…" } else { "" },
                        p.ty
                    )
                })
                .collect();
            let outs = n
                .outputs
                .iter()
                .map(|p| format!("{}: {}", p.name, p.ty))
                .collect();
            println!(
                "   - {:<15} ({}) -> ({}){}",
                n.id,
                ports(ins),
                ports(outs),
                if n.ports_from.is_some() {
                    "  [ports from body]"
                } else {
                    ""
                }
            );
        }
    }
    let env = Env::new();
    println!(
        "   registry diagnostics: {}",
        env.registry.diagnostics().len()
    );
}

fn banks() {
    println!("== 2. bank syntax");
    let read = |f: &str| std::fs::read_to_string(here().join("banks").join(f)).expect("bank file");
    for f in ["moods.txt", "scenes.txt"] {
        println!("   {f}: {:?}", parse_bank(&read(f)));
    }
    println!(
        "   inline 'a\n# note\nb\n': {:?}",
        parse_bank("a\n# note\nb\n")
    );
}

fn five_seeds() {
    println!(
        "== 3. primitives-only graph compiled for five seeds (everything folded; only the Show viewers remain)"
    );
    let env = Env::new();
    let doc = graph();
    let mut keys = Vec::new();
    for seed in 1..=5u64 {
        let folder = folder_for(&doc);
        let plan = env.compile(&doc, &folder, Some(seed)).unwrap_or_else(|d| {
            print_errors(&d);
            panic!("compile failed")
        });
        println!(
            "-- seed {seed}: {} plan nodes (the graph has {})",
            plan.nodes.len(),
            doc.nodes.len()
        );
        for (label, node) in [
            ("wildcard", "s_wc"),
            ("choices", "s_choices"),
            ("template", "s_tmpl"),
            ("math", "s_math"),
            ("compare", "s_cmp"),
            ("switch", "s_sw"),
            ("list[-2]", "s_last"),
        ] {
            println!("   {label:<9} {}", show(&plan, node));
        }
        keys.push(
            plan.nodes
                .iter()
                .find(|n| n.path.0 == "s_wc")
                .and_then(|n| n.key)
                .map(|k| k.to_string()[..12].to_owned()),
        );
        if seed == 1 {
            println!("{}", plan.render());
            println!("   seeds recorded in the plan: {:?}", plan.seeds);
            let again = env
                .compile(&doc, &folder_for(&doc), Some(1))
                .expect("again");
            println!(
                "   seed 1 compiled again: wildcard text identical {}, key identical {}",
                show(&again, "s_wc") == show(&plan, "s_wc"),
                again
                    .nodes
                    .iter()
                    .find(|n| n.path.0 == "s_wc")
                    .and_then(|n| n.key)
                    == plan
                        .nodes
                        .iter()
                        .find(|n| n.path.0 == "s_wc")
                        .and_then(|n| n.key)
            );
        }
        for w in folder.banks().take_warnings() {
            println!("   warning: {w}");
        }
    }
    println!("   cache keys of s_wc by seed: {keys:?}");
}

fn engine() {
    println!("== 4. wildcard engine");
    let doc = graph();
    let banks = BankSource::new(vec![here().join("banks")]).with_document(&doc.banks);
    println!("   multi-line document entry and folder block entries:");
    for seed in 1..=4 {
        println!(
            "   seed {seed}: {:?}",
            expand("__animals__ / __scenes__", seed, &banks)
        );
    }
    println!(
        "   nesting {{a|{{b|c}}}}, escapes, empty alternative: {:?} {:?} {:?}",
        expand("{a|{b|{c|d}}}", 7, &banks),
        expand("\\{a\\|b\\} snake__case and a_b", 1, &banks),
        expand("x{|y}z", 3, &banks)
    );
    let mut counts = [0usize; 3];
    for seed in 0..3000 {
        counts["abc"
            .find(&expand("{a|b|c}", seed, &banks))
            .expect("a, b or c")] += 1;
    }
    println!(
        "   {{a|b|c}} over 3000 seeds: a {} b {} c {}",
        counts[0], counts[1], counts[2]
    );
    println!(
        "   same seed, other node path: {:?} vs {:?}",
        expand("{a|b|c|d|e|f|g|h}", 5, &banks),
        {
            let lookup = |n: &str| banks.lookup(n);
            expand_wildcards("{a|b|c|d|e|f|g|h}", 5, "n_other", &lookup).expect("expands")
        }
    );
    println!(
        "   recursion limit {MAX_DEPTH}: {}",
        expand("__loop__", 1, &banks)
    );
    println!("   unknown bank: {}", expand("__nope__", 1, &banks));
    println!("   unclosed brace: {}", expand("{a|b", 1, &banks));
    println!(
        "   path leaving the folder: {}",
        expand("__../etc/passwd__", 1, &banks)
    );
}

fn symlink_escape() {
    println!("== 5. a symlink may not lead out of a bank folder");
    let root = std::env::temp_dir().join(format!("graft-std-demo-{}", std::process::id()));
    let dir = root.join("banks");
    std::fs::create_dir_all(&dir).expect("temp dir");
    std::fs::write(root.join("outside.txt"), "secret\n").expect("write");
    #[cfg(unix)]
    std::os::unix::fs::symlink("../outside.txt", dir.join("link.txt")).expect("symlink");
    let banks = BankSource::new(vec![dir]);
    println!("   __link__: {}", expand("__link__", 1, &banks));
    let _ = std::fs::remove_dir_all(&root);
}

fn refusals() {
    println!("== 6. what the compiler reports");
    let env = Env::new();
    let mut doc = graph();
    let edit = |doc: &mut GraphDoc, node: &str, port: &str, input: Input| {
        doc.node_mut(&Scope::Root, &NodeId::new(node))
            .expect("node")
            .inputs
            .insert(PortName::new(port), input);
    };
    let c = |v: Value| Input::Const { value: v };
    println!("-- Switch picks the node that fails (index 0 reads n_bad): fold.failed");
    edit(&mut doc, "n_sw", "index", c(json!(0)));
    if let Err(d) = env.compile(&doc, &folder_for(&doc), Some(1)) {
        print_errors(&d);
    }
    println!("-- Math division by zero");
    let mut doc = graph();
    edit(&mut doc, "n_math", "op", c(json!("div")));
    edit(&mut doc, "n_math", "b", c(json!(0)));
    if let Err(d) = env.compile(&doc, &folder_for(&doc), Some(1)) {
        print_errors(&d);
    }
    println!("-- RandomChoice with neither bank nor bank_file");
    let mut doc = graph();
    doc.node_mut(&Scope::Root, &NodeId::new("n_pick"))
        .expect("node")
        .inputs
        .retain(|p, _| !matches!(p.as_str(), "bank" | "bank_file"));
    if let Err(d) = env.compile(&doc, &folder_for(&doc), Some(1)) {
        print_errors(&d);
    }
    println!("-- RandomChoice unique with count 9 over 7 entries");
    let mut doc = graph();
    edit(&mut doc, "n_pick", "count", c(json!(9)));
    if let Err(d) = env.compile(&doc, &folder_for(&doc), Some(1)) {
        print_errors(&d);
    }
    println!("-- a referenced bank file whose content changed since the document was saved");
    let mut doc = graph();
    doc.banks.insert(
        "poses".into(),
        graft_graph::Bank::Ref {
            sha256: Some(Sha256::new("0".repeat(64))),
            name: "poses.txt".into(),
            sources: Vec::new(),
            extra: Default::default(),
        },
    );
    let folder = folder_for(&doc);
    env.compile(&doc, &folder, Some(1))
        .expect("compiles with a warning");
    println!("   {:?}", folder.banks().take_warnings());
}

/// What the engine does for a node that did not fold: `node(entry).run` with run-time values.
fn runtime() {
    println!("== 7. run-time values: handles are routed, never read; cancel is honoured");
    let banks = BankSource::empty();
    let live = |_: ()| false;
    let not_cancelled = || live(());
    let ctx = RustCtx::new("n_rt", &banks, &not_cancelled);
    let handle = |id| RValue::Handle {
        id: HandleId(id),
        ty: Type::Image,
    };
    let port = |s: &str| PortName::new(s);
    let switch = node("std.switch").expect("switch");
    let eager = BTreeMap::from([(port("index"), RValue::Const(ConstValue::Int(1)))]);
    println!("   Switch index 1 wants {:?}", switch.want(&eager));
    let mut inputs = eager;
    inputs.insert(port("values.1"), handle(7));
    println!("   Switch -> {:?}", switch.run(&ctx, inputs).expect("runs"));
    let list = node("std.make_list")
        .expect("make_list")
        .run(
            &ctx,
            BTreeMap::from([(port("items.0"), handle(1)), (port("items.1"), handle(2))]),
        )
        .expect("runs");
    println!("   MakeList of two handles -> {:?}", list[&port("list")]);
    let index = BTreeMap::from([
        (port("list"), list[&port("list")].clone()),
        (port("index"), RValue::Const(ConstValue::Int(-1))),
    ]);
    println!(
        "   ListIndex -1 -> {:?}",
        node("std.list_index")
            .expect("list_index")
            .run(&ctx, index)
            .expect("runs")
    );
    let wild = node("std.wildcard").expect("wildcard");
    let inputs = BTreeMap::from([
        (port("text"), RValue::string("{a|b|c}")),
        (
            port("seed"),
            RValue::Const(ConstValue::Seed(SeedSpec {
                mode: SeedMode::Fixed,
                value: 9,
            })),
        ),
    ]);
    println!(
        "   Wildcard at run time -> {:?}",
        wild.run(&ctx, inputs.clone()).expect("runs")
    );
    let cancelled = RustCtx::new("n_rt", &banks, &|| true);
    println!(
        "   cancelled: {:?}",
        wild.run(&cancelled, inputs).map(|_| ())
    );
    println!(
        "   flow.map has a Rust implementation here: {}",
        node("flow.map").is_some()
    );
}

fn main() {
    manifests();
    banks();
    five_seeds();
    engine();
    symlink_escape();
    refusals();
    runtime();
    text_tools();
}
