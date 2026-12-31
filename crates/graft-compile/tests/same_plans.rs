//! Every workflow that ships with Graft compiles to the plan and the cache keys it had: its templates, its examples, the
//! packs' examples and the workflows saved by older versions. That holds with a library too whose assets are named like the
//! words in them.
//!
//! `GRAFT_PLANS=<file> cargo test -p graft-compile --test same_plans` compares with another commit: the first run writes the
//! file, a later one (after a change of the compiler) says which workflows differ from it and where. The implementation
//! hashes are fixed names, so a change of a pack's code is not a difference.

#[allow(dead_code)]
#[path = "../examples/support/mod.rs"]
mod support;

use graft_compile::*;
use graft_graph::{GraphDoc, SpecSource};
use graft_registry::NodeRegistry;
use graft_std::{BankSource, StdFolder};
use graft_types::asset_names::KnownNames;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use support::{Models, Specs};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn specs() -> Specs {
    let demo = repo().join("crates/graft-compile/examples/fixtures/graft-demo.fixture.json");
    let demo = std::fs::read_to_string(demo).unwrap();
    let builtin = vec![
        graft_std::std_manifest(),
        graft_std::flow_manifest(),
        serde_json::from_str(&demo).unwrap(),
    ];
    let roots = [
        repo().join("python/plugins"),
        repo().join("examples/plugins"),
    ];
    Specs {
        registry: NodeRegistry::load(builtin, &roots).unwrap(),
    }
}

/// Every workflow of the repository, by its path in it.
fn workflows() -> Vec<String> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let (path, name) = e.map(|e| (e.path(), e.file_name())).unwrap();
            let name = name.to_string_lossy();
            if path.is_dir() {
                if !name.starts_with('.') && name != "node_modules" && name != "target" {
                    walk(&path, out);
                }
            } else if name.ends_with(".graft") {
                out.push(path);
            }
        }
    }
    let mut found = Vec::new();
    for root in [
        "assets/templates",
        "examples",
        "docs/contracts/examples",
        "crates/graft-compile/examples/fixtures",
        "crates/graft-std/tests/fixtures/alphas",
        "python/plugins",
    ] {
        walk(&repo().join(root), &mut found);
    }
    let name = |p: PathBuf| {
        let p = p.strip_prefix(repo()).unwrap().to_owned();
        p.to_string_lossy().replace('\\', "/")
    };
    let mut found: Vec<String> = found.into_iter().map(name).collect();
    found.sort();
    found
}

/// The workflow, with a file for every loader that asks the user for one, and each file it names (empty) in `dir`.
fn open(name: &str, specs: &Specs, dir: &Path) -> Result<GraphDoc, String> {
    let text = std::fs::read_to_string(repo().join(name)).unwrap();
    let mut doc: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    for node in doc["nodes"].as_object_mut().into_iter().flatten() {
        let versions = match node.1["type"].as_str().map(str::parse) {
            Some(Ok(NodeTypeRef::Plugin { plugin, name, .. })) => specs.versions(&plugin, &name),
            _ => Vec::new(),
        };
        let asks = versions.last().is_some_and(|s| {
            let file = s.inputs.iter().find(|p| p.name.as_str() == "file");
            file.is_some_and(|p| !p.optional && p.ty.to_string().starts_with("File<"))
        });
        if asks && node.1["inputs"].get("file").is_none() {
            node.1["inputs"]["file"] = json!({"value": {"path": "input/given"}});
        }
    }
    fn files(v: &Value, dir: &Path) {
        if let Some(path) = v.get("path").and_then(Value::as_str) {
            let path = dir.join(path);
            if path.starts_with(dir) && path != *dir {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                // One time for all: what a folder holds goes into a key with it.
                let file = std::fs::File::create(path).unwrap();
                let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
                file.set_modified(time).unwrap();
            }
        }
        match v {
            Value::Object(o) => o.values().for_each(|v| files(v, dir)),
            Value::Array(a) => a.iter().for_each(|v| files(v, dir)),
            _ => {}
        }
    }
    files(&doc, dir);
    GraphDoc::load(&doc.to_string()).map_err(|e| e.to_string())
}

fn compiled(
    doc: &GraphDoc,
    specs: &Specs,
    dir: &Path,
    seeds: &JsonSeedState,
    assets: &dyn AssetSource,
) -> Result<Plan, String> {
    let same = |(p, _): (PluginName, String)| (p.clone(), format!("code of {p}"));
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: BTreeMap::new(),
        set: Vec::new(),
        seeds,
        run_index: 0,
        models: &Models,
        files: &InputDir::new(dir.to_owned()),
        folder: &StdFolder::new(BankSource::new(vec![dir.to_owned()]).with_document(&doc.banks)),
        impl_hashes: &specs.impl_hashes().into_iter().map(same).collect(),
        environments: &specs.environments(),
    };
    compile_with(doc, specs, &opts, assets).0.map_err(|d| {
        let line = |d: &graft_graph::Diagnostic| {
            format!("{:?} {} {:?} {}", d.severity, d.code, d.node, d.message)
        };
        d.0.iter().map(line).collect::<Vec<_>>().join("\n")
    })
}

/// A plan in lines: every node with its key, values, wires and place, the regions, the outputs and what was said.
fn lines(plan: &Plan) -> Vec<String> {
    fn body(at: &str, nodes: &[PlanNode], regions: &[Region], out: &mut Vec<String>) {
        for n in nodes {
            out.push(format!("{at}{} {} key {:?}", n.path, n.ty, n.key));
            for (port, v) in &n.inputs {
                out.push(format!("{at}{}:{port} = {v:?}", n.path));
            }
            out.push(format!(
                "{at}{} {:?} {:?} {:?} {:?} {:?}",
                n.path, n.coercions, n.output_types, n.exec, n.resources, n.effect
            ));
        }
        for (i, r) in regions.iter().enumerate() {
            let at = format!("{at}region {i} ");
            out.push(format!("{at}{:?} {:?}", r.bindings, r.body.outputs));
            body(&at, &r.body.nodes, &r.body.regions, out);
            match &r.kind {
                RegionKind::If { otherwise, chosen } => {
                    out.push(format!("{at}chosen {chosen:?}"));
                    body(
                        &format!("{at}else "),
                        &otherwise.nodes,
                        &otherwise.regions,
                        out,
                    );
                }
                kind => out.push(format!("{at}{kind:?}")),
            }
        }
    }
    let mut out = Vec::new();
    body("", &plan.nodes, &plan.regions, &mut out);
    out.push(format!("outputs {:?}", plan.outputs));
    out.push(format!("folded {:?}", plan.folded));
    out.push(format!("seeds {:?}", plan.seeds));
    out.push(format!("resolved {}", json!(plan.resolved)));
    out.push(format!("said {:?}", plan.diagnostics));
    out
}

/// A library with an asset for every word in a workflow, "@" or not.
struct NamedLikeWords(Arc<KnownNames>);

impl NamedLikeWords {
    fn of(name: &str) -> Self {
        let text = std::fs::read_to_string(repo().join(name))
            .unwrap()
            .to_lowercase();
        let words = text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        let names = words
            .filter(|w| w.len() > 1)
            .map(|w| (w.to_owned(), vec!["face".to_owned()]));
        Self(Arc::new(KnownNames::new(names)))
    }
}

impl AssetSource for NamedLikeWords {
    fn get(&self, id: &AssetId) -> Option<Asset> {
        panic!("{id} was looked up for a workflow that names no asset")
    }
    fn state(&self, file: &AssetFile) -> FileState {
        panic!("{} was looked for", file.name)
    }
    fn names(&self) -> Arc<KnownNames> {
        self.0.clone()
    }
}

/// The plan in lines with every seed 7, or the errors.
fn plan_of(name: &str, specs: &Specs, assets: &dyn AssetSource) -> Vec<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("same-plans")
        .join(name.replace('/', "_"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("poses.txt"), "standing\nsitting").unwrap(); // the contract example's bank
    let plan = open(name, specs, &dir).and_then(|doc| {
        let first = compiled(&doc, specs, &dir, &JsonSeedState::in_memory(), assets)?;
        let seeds = first.seeds.into_keys().map(|k| (k, 7)).collect();
        compiled(&doc, specs, &dir, &JsonSeedState::of_run(seeds), assets)
    });
    let out = match plan {
        Ok(plan) => lines(&plan),
        Err(said) => said.lines().map(|l| format!("error {l}")).collect(),
    };
    let _ = std::fs::remove_dir_all(&dir);
    let here = dir.to_string_lossy().into_owned();
    let line = |l: String| {
        l.replace(&here.replace('\\', "\\\\"), "<folder>")
            .replace(&here, "<folder>")
    };
    out.into_iter().map(line).collect()
}

#[test]
fn every_workflow_compiles_as_it_did() {
    let specs = specs();
    let names = workflows();
    let now: BTreeMap<String, Vec<String>> = std::thread::scope(|s| {
        let (names, specs) = (&names, &specs);
        let part = |k: usize| {
            let mine = names.iter().skip(k).step_by(4);
            let both = |n: &String| {
                let plan = plan_of(n, specs, &NoAssets);
                assert_eq!(
                    plan,
                    plan_of(n, specs, &NamedLikeWords::of(n)),
                    "{n} with a library"
                );
                (n.clone(), plan)
            };
            mine.map(both).collect::<Vec<_>>()
        };
        let parts: Vec<_> = (0..4).map(|k| s.spawn(move || part(k))).collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    });
    let failed: Vec<_> = now
        .iter()
        .filter(|(_, l)| l.iter().any(|l| l.starts_with("error")))
        .collect();
    println!("{} workflows, {} without a plan", now.len(), failed.len());
    for (name, said) in &failed {
        println!("{name}: {}", said.join("; "));
    }
    assert!(now.len() >= 300, "only {} workflows found", now.len());
    assert!(failed.is_empty(), "{} have no plan", failed.len());

    let Some(file) = std::env::var_os("GRAFT_PLANS").map(PathBuf::from) else {
        return;
    };
    if !file.exists() {
        std::fs::write(file, serde_json::to_string(&now).unwrap()).unwrap();
        return;
    }
    let old: BTreeMap<String, Vec<String>> =
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let mut wrong = Vec::new();
    // A workflow that had no plan then has nothing to compare with.
    for (name, was) in old
        .iter()
        .filter(|(_, l)| !l.iter().any(|l| l.starts_with("error")))
    {
        let is = now.get(name).cloned().unwrap_or_default();
        if let Some(k) = (0..was.len().max(is.len())).find(|k| was.get(*k) != is.get(*k)) {
            wrong.push(format!(
                "{name}\n  was {:?}\n  is  {:?}",
                was.get(k),
                is.get(k)
            ));
        }
    }
    println!("compared {} plans, {} differ", old.len(), wrong.len());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
