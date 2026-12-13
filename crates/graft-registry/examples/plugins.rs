//! Plugin discovery, version resolution, search and implementation hashes.
//!
//! Part 1 loads the plugin folders given on the command line (default `python/plugins`), lists them
//! with their diagnostics and runs searches. Part 2 builds synthetic plugin folders in a scratch
//! directory to show what real folders cannot: several minors of one node, a plugin whose
//! requirement is missing or out of range, two versions of one plugin in two roots, a stale
//! manifest, and an implementation hash that follows the plugin's files.
//!
//! `cargo run -p graft-registry --example plugins -- <scratch dir> [plugin root]...`
//!
//! Part 2 only ever writes into (and removes) a fresh folder it creates inside `<scratch dir>`; the
//! argument itself and anything else in it stay untouched, so it is safe to point it at any folder.

use graft_graph::SpecSource;
use graft_registry::{LoadOptions, NodeQuery, NodeRegistry};
use graft_types::{NodeTypeRef, PluginName};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn main() {
    let mut args = std::env::args().skip(1);
    let base = PathBuf::from(
        args.next()
            .expect("usage: plugins <scratch dir> [plugin root]..."),
    );
    let scratch = base.join(format!("registry-example-{}", std::process::id()));
    let mut roots: Vec<PathBuf> = args.map(PathBuf::from).collect();
    if roots.is_empty() {
        roots.push("python/plugins".into());
    }

    println!("== part 1: the repository's plugins\n");
    let reg = NodeRegistry::load(Vec::new(), &roots).expect("load");
    report(&reg);
    println!("\nsearches over the real catalog:");
    search(
        &reg,
        NodeQuery {
            query: "sampler".into(),
            ..Default::default()
        },
    );
    search(
        &reg,
        NodeQuery {
            accepts: Some("Latent<sdxl>".into()),
            ..Default::default()
        },
    );
    search(
        &reg,
        NodeQuery {
            accepts: Some("Latent<flux1.dev>".into()),
            ..Default::default()
        },
    );
    search(
        &reg,
        NodeQuery {
            produces: Some("Latent<flux1>".into()),
            ..Default::default()
        },
    );
    search(
        &reg,
        NodeQuery {
            produces: Some("Image".into()),
            ..Default::default()
        },
    );
    println!(
        "  accepts \"Latent<\" (not a type): {:?}",
        reg.try_search(
            &NodeQuery {
                accepts: Some("Latent<".into()),
                ..Default::default()
            },
            &NoModels
        )
        .map(|v| v.len())
        .map_err(|e| e.to_string())
    );

    println!("\n== part 2: synthetic plugin folders\n");
    fs::create_dir_all(&scratch).expect("create the scratch folder");
    let a = scratch.join("root-a");
    let b = scratch.join("root-b");
    write_plugin(
        &a.join("demo-one"),
        "demo.one",
        "1.0.0",
        &[
            ("Blur", "1.0"),
            ("Blur", "1.2"),
            ("Blur", "2.0"),
            ("Sharpen", "1.0"),
        ],
        &[],
        true,
    );
    write_plugin(
        &a.join("needs-missing"),
        "demo.needs",
        "1.0.0",
        &[("Thing", "1.0")],
        &[("demo.absent", "^1")],
        true,
    );
    write_plugin(
        &a.join("needs-range"),
        "demo.range",
        "1.0.0",
        &[("Thing2", "1.0")],
        &[("demo.one", "^2")],
        true,
    );
    write_plugin(
        &a.join("chain"),
        "demo.chain",
        "1.0.0",
        &[("Chained", "1.0")],
        &[("demo.needs", "^1")],
        true,
    );
    write_plugin(
        &a.join("twice"),
        "demo.twice",
        "1.0.0",
        &[("Old", "1.0")],
        &[],
        true,
    );
    write_plugin(
        &b.join("twice"),
        "demo.twice",
        "1.4.0",
        &[("New", "1.0")],
        &[],
        true,
    );
    write_plugin(
        &a.join("stale"),
        "demo.stale",
        "1.0.0",
        &[("Stale", "1.0")],
        &[],
        false,
    );
    let reg = NodeRegistry::load(Vec::new(), &[a.clone(), b.clone()]).expect("load");
    report(&reg);

    println!("\nversion resolution for demo.one/Blur (installed 1.0, 1.2, 2.0):");
    for want in ["1.0", "1.1", "1.2", "1.3", "2.0", "3.0", "0.9"] {
        let ty: NodeTypeRef = format!("demo.one@{want}/Blur").parse().expect("type");
        println!(
            "  {ty:<22} resolve -> {:<5} exact spec() -> {}",
            reg.resolve(&ty)
                .map_or("none".into(), |s| s.version.to_string()),
            reg.spec(&ty).map_or("none", |_| "found")
        );
    }
    let all: Vec<String> = SpecSource::versions(&reg, &PluginName::new("demo.one"), "Blur")
        .iter()
        .map(|s| s.version.to_string())
        .collect();
    println!("  SpecSource::versions: {all:?}");

    let strict = NodeRegistry::load_with(
        Vec::new(),
        &[a.clone(), b.clone()],
        &LoadOptions {
            sdk_version: Some("0.3.0".parse().unwrap()),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    println!(
        "\nwith SDK 0.3.0 (plugins declare >=0.1, <0.2): {} active, {} disabled; first reason: {}",
        strict.plugins().count(),
        strict.disabled().len(),
        strict.disabled().first().map_or("-", |d| d.reason.as_str())
    );

    println!("\nimplementation hash follows the plugin files:");
    let hash_of = |reg: &NodeRegistry, n: &str| {
        reg.plugin(&PluginName::new(n))
            .map(|p| p.impl_hash[..16].to_string())
            .unwrap_or_default()
    };
    let p = a.join("demo-one");
    println!(
        "  as installed:                       {}",
        hash_of(&reg, "demo.one")
    );
    println!(
        "  reload (nothing changed):           {}",
        hash_of(
            &NodeRegistry::load(Vec::new(), &[a.clone(), b.clone()]).unwrap(),
            "demo.one"
        )
    );
    fs::create_dir_all(p.join("src/__pycache__")).unwrap();
    fs::write(p.join("src/__pycache__/x.pyc"), b"bytecode").unwrap();
    println!(
        "  after adding a __pycache__ file:    {}",
        hash_of(
            &NodeRegistry::load(Vec::new(), &[a.clone(), b.clone()]).unwrap(),
            "demo.one"
        )
    );
    fs::write(p.join("src/nodes.py"), b"def blur(): return 2\n").unwrap();
    println!(
        "  after editing a source file:        {}",
        hash_of(
            &NodeRegistry::load(Vec::new(), &[a.clone(), b.clone()]).unwrap(),
            "demo.one"
        )
    );
    fs::write(p.join("uv.lock"), b"# locked: torch 2.13\n").unwrap();
    println!(
        "  after changing the environment lock: {}",
        hash_of(
            &NodeRegistry::load(Vec::new(), &[a.clone(), b.clone()]).unwrap(),
            "demo.one"
        )
    );
    let _ = fs::remove_dir_all(&scratch);
}

fn report(reg: &NodeRegistry) {
    for p in reg.plugins() {
        let m = &p.manifest;
        println!(
            "plugin {} {}  nodes={} archs={} requires={:?} impl_hash={}  ({})",
            m.name,
            m.version,
            m.nodes.len(),
            m.archs.len(),
            m.requires,
            &p.impl_hash[..16],
            if p.root.is_some() {
                "folder"
            } else {
                "built-in"
            }
        );
    }
    for d in reg.disabled() {
        println!("DISABLED {} {}: {}", d.name, d.version, d.reason);
    }
    for d in reg.diagnostics() {
        println!(
            "  diagnostic [{:?}] {}: {}",
            d.severity,
            d.plugin.as_ref().map_or("-".into(), |p| p.to_string()),
            d.message
        );
    }
    for s in reg.subgraph_nodes() {
        println!("subgraph node {}/{} {}", s.plugin, s.id, s.version);
    }
    let archs: Vec<String> = reg.archs().iter().map(|e| e.spec.id.to_string()).collect();
    if !archs.is_empty() {
        println!("architectures: {}", archs.join(", "));
    }
}

/// No model files: ports that read models keep their declared types.
struct NoModels;

impl graft_graph::ModelTypes for NoModels {
    fn arch_of(&self, _: &graft_types::ModelRef) -> Option<graft_types::ArchId> {
        None
    }
}

fn search(reg: &NodeRegistry, q: NodeQuery) {
    let hits = reg.try_search(&q, &NoModels).unwrap_or_default();
    println!(
        "  query={:?} accepts={:?} produces={:?} -> {} hit(s)",
        q.query,
        q.accepts,
        q.produces,
        hits.len()
    );
    for h in hits.iter().take(5) {
        println!("      {}  [{}]\n        {}", h.ty, h.title, h.signature);
    }
}

/// A minimal valid plugin folder. `fresh = false` leaves a wrong `manifest_hash` behind.
fn write_plugin(
    dir: &Path,
    name: &str,
    version: &str,
    nodes: &[(&str, &str)],
    requires: &[(&str, &str)],
    fresh: bool,
) {
    use sha2::{Digest, Sha256};
    fs::create_dir_all(dir.join("src")).unwrap();
    let nodes: Vec<Value> = nodes
        .iter()
        .map(|(id, v)| {
            json!({
                "id": id, "version": v, "title": id, "category": "demo", "description": format!("{id} (demo node)"),
                "inputs": [{"name": "image", "ty": "Image"}], "outputs": [{"name": "image", "ty": "Image"}],
                "implementations": [{"worker": "python", "entry": format!("demo.nodes:{}", id.to_lowercase())}]
            })
        })
        .collect();
    let hash = if fresh {
        format!(
            "{:x}",
            Sha256::digest(Value::Array(nodes.clone()).to_string().as_bytes())
        )
    } else {
        "0".repeat(64)
    };
    let manifest = json!({
        "manifest_version": 1, "name": name, "version": version, "title": name, "license": "MIT", "sdk": ">=0.1, <0.2",
        "requires": requires.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>(),
        "environment": {"kind": "python", "python": "3.13", "group": "demo", "lock": "uv.lock"},
        "nodes": nodes, "manifest_hash": hash
    });
    fs::write(
        dir.join("graft-plugin.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    fs::write(dir.join("src/nodes.py"), b"def blur(): return 1\n").unwrap();
    fs::write(dir.join("uv.lock"), b"# locked: torch 2.12\n").unwrap();
}
