//! Workflows saved by every alpha, from the release tags, still open and mean the same: each compiles to the plan recorded
//! next to it (`fixtures/alphas/README.md`). The plan holds every node that runs, under the type it had, with every value and
//! wire. Names that changed since are looked up as a document's are, and an input that is new must be at its default.

use graft_compile::*;
use graft_graph::GraphDoc;
use graft_registry::NodeRegistry;
use graft_std::*;
use graft_types::*;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

/// Set it to write the plans instead of comparing them.
const RECORD: &str = "GRAFT_RECORD_PLANS";

static REGISTRY: LazyLock<NodeRegistry> = LazyLock::new(|| {
    let packs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    NodeRegistry::load(vec![std_manifest(), flow_manifest()], &[packs]).unwrap()
});

/// Every model a workflow names is there, as the workflow describes it.
struct AnyModel;
impl ModelResolver for AnyModel {
    fn resolve(&self, m: &ModelRef) -> Option<ResolvedModel> {
        Some(ResolvedModel {
            sha256: Sha256::new("0".repeat(64)),
            size: 1,
            arch: m.arch.clone(),
            path: PathBuf::from(&m.name),
            capabilities: vec!["decoder".into(), "encoder".into()],
        })
    }
}

fn input(i: &PlanInput, nodes: &[PlanNode]) -> Value {
    match i {
        PlanInput::Const(c) => json!({ "value": c }),
        PlanInput::Link { node, port } => json!({"from": format!("{}:{port}", nodes[*node].path)}),
        PlanInput::Lazy(inner) => input(inner, nodes),
        PlanInput::RegionParam(p) => json!({"from": format!("$in:{p}")}),
    }
}

type Nodes = BTreeMap<String, (Value, Option<Arc<NodeSpec>>)>;

fn walk(nodes: &[PlanNode], regions: &[Region], at: &str, out: &mut Nodes) {
    for n in nodes {
        let NodeTypeRef::Plugin {
            plugin,
            version,
            name,
        } = &n.ty
        else {
            panic!("{} is not a plugin's node", n.ty);
        };
        let inputs: Map<String, Value> = n
            .inputs
            .iter()
            .map(|(k, v)| (k.to_string(), input(v, nodes)))
            .collect();
        let ty = format!("{plugin}@{}/{name}", version.major);
        out.insert(
            format!("{at}{}", n.path),
            (json!({"type": ty, "inputs": inputs}), Some(n.spec.clone())),
        );
    }
    for (i, r) in regions.iter().enumerate() {
        let inputs: Map<String, Value> = r
            .bindings
            .iter()
            .map(|(k, v)| (k.to_string(), input(v, nodes)))
            .collect();
        let (kind, other) = match &r.kind {
            RegionKind::Map { over } => (json!({"map": over}), None),
            RegionKind::Loop => (json!("loop"), None),
            RegionKind::If { otherwise, chosen } => (json!({ "if": chosen }), Some(otherwise)),
            RegionKind::Retry { on_exhausted } => {
                (json!({"retry": format!("{on_exhausted:?}")}), None)
            }
        };
        out.insert(
            format!("{at}region {i}"),
            (json!({"type": kind, "inputs": inputs}), None),
        );
        walk(
            &r.body.nodes,
            &r.body.regions,
            &format!("{at}region {i}/"),
            out,
        );
        if let Some(body) = other {
            walk(
                &body.nodes,
                &body.regions,
                &format!("{at}region {i} else/"),
                out,
            );
        }
    }
}

/// An empty file for each one the workflow reads, in a folder of this run.
fn input_files(v: &Value, dir: &Path) {
    match v {
        Value::Object(o) => {
            if let Some(path) = o
                .get("path")
                .and_then(Value::as_str)
                .filter(|p| !p.is_empty())
            {
                let path = dir.join(path);
                assert!(
                    path.starts_with(dir),
                    "a file outside the workflow's folder: {}",
                    path.display()
                );
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, "").unwrap();
            }
            o.values().for_each(|v| input_files(v, dir));
        }
        Value::Array(a) => a.iter().for_each(|v| input_files(v, dir)),
        _ => {}
    }
}

fn compiled(text: &str, dir: &Path) -> Result<Nodes, String> {
    let doc: GraphDoc = GraphDoc::load(text).map_err(|e| e.to_string())?;
    input_files(&serde_json::from_str(text).unwrap(), dir);
    let hashes = REGISTRY
        .plugins()
        .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
        .collect();
    let environments = REGISTRY
        .plugins()
        .filter_map(|p| {
            Some((
                p.manifest.name.clone(),
                p.manifest.environment.as_ref()?.group.clone(),
            ))
        })
        .collect();
    let plan = || {
        let opts = CompileOptions {
            targets: Targets::AllOutputs,
            inputs: BTreeMap::new(),
            set: Vec::new(),
            seeds: &JsonSeedState::in_memory(),
            run_index: 0,
            models: &AnyModel,
            files: &InputDir::new(dir),
            folder: &StdFolder::new(BankSource::new(Vec::new()).with_document(&doc.banks)),
            impl_hashes: &hashes,
            environments: &environments,
        };
        let plan = compile(&doc, &*REGISTRY, &opts).map_err(|d| {
            let errors =
                d.0.iter()
                    .filter(|d| d.severity == graft_graph::Severity::Error);
            errors
                .map(|d| format!("{} {}", d.code, d.message))
                .collect::<Vec<_>>()
                .join("; ")
        })?;
        let mut nodes = Nodes::new();
        walk(&plan.nodes, &plan.regions, "", &mut nodes);
        Ok::<_, String>(nodes)
    };
    // What another run draws anew is random, whatever it drew. Out of a few words two runs may draw the same: six do not.
    let mut nodes = plan()?;
    let again = (0..6).map(|_| plan()).collect::<Result<Vec<_>, _>>()?;
    for (path, (node, _)) in &mut nodes {
        for (port, value) in node["inputs"].as_object_mut().unwrap() {
            if again.iter().any(|a| *value != a[path].0["inputs"][port]) {
                *value = json!("random");
            }
            // A folder the node reads is a full path by now.
            if let Some(rest) = value["value"]
                .as_str()
                .and_then(|v| v.strip_prefix(dir.to_str()?))
            {
                *value = json!({"value": format!("<folder>{}", rest.replace('\\', "/"))});
            }
        }
    }
    Ok(nodes)
}

/// The same value: 6 is 6.0, and a whole number is a fixed seed.
fn same(a: &Value, b: &Value) -> bool {
    let number = |v: &Value| match v {
        Value::Object(o) if o.get("mode") == Some(&json!("fixed")) => o["value"].as_f64(),
        v => v.as_f64(),
    };
    match (a, b) {
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        _ => a == b || (number(a).is_some() && number(a) == number(b)),
    }
}

/// The recorded plan as it would be written with the names of now, node by node; what differs, in words.
fn differences(old: &Map<String, Value>, now: &Nodes) -> Vec<String> {
    let mut out = Vec::new();
    for path in now.keys().filter(|p| !old.contains_key(*p)) {
        out.push(format!("{path} runs now and did not before"));
    }
    for (path, was) in old {
        let Some((is, spec)) = now.get(path) else {
            out.push(format!("{path} ({}) does not run any more", was["type"]));
            continue;
        };
        let (ty, inputs) = (&was["type"], was["inputs"].as_object().unwrap());
        let Some(spec) = spec else {
            if (ty, &was["inputs"]) != (&is["type"], &is["inputs"]) {
                out.push(format!("{path} was {was} and is {is}"));
            }
            continue;
        };
        let (head, name) = ty.as_str().unwrap().rsplit_once('/').unwrap();
        let renamed = spec
            .aliases
            .iter()
            .any(|a| a == name)
            .then(|| format!("{head}/{}", spec.id));
        if is["type"] != *ty && is["type"].as_str() != renamed.as_deref() {
            out.push(format!("{path} was a {ty} and is a {}", is["type"]));
            continue;
        }
        let mut seen = Vec::new();
        for (port, value) in inputs {
            let port = PortName::new(port.as_str());
            let name = spec.renamed_input(&port).unwrap_or(port);
            let declared = spec.inputs.iter().find(|p| p.name.as_str() == name.base());
            let value = match (value["from"].as_str(), value.get("value")) {
                (Some(from), _) => match from.rsplit_once(':') {
                    Some((node, port)) => {
                        let source = now.get(&format!(
                            "{}{node}",
                            path.rfind('/').map_or("", |i| &path[..=i])
                        ));
                        let moved = source
                            .and_then(|(_, s)| s.as_ref()?.renamed_output(&PortName::new(port)));
                        json!({"from": format!("{node}:{}", moved.map_or(port.to_owned(), |p| p.to_string()))})
                    }
                    None => value.clone(),
                },
                (_, Some(v)) => {
                    json!({"value": declared.and_then(|p| p.constraints.current_choice(v)).unwrap_or_else(|| v.clone())})
                }
                _ => value.clone(),
            };
            match is["inputs"].get(name.as_str()) {
                None => out.push(format!(
                    "{path}:{name} was {value} and is not read any more"
                )),
                Some(now)
                    if *now == value
                        || (now.get("value").is_some() && same(&now["value"], &value["value"])) => {
                }
                Some(now) => out.push(format!("{path}:{name} was {value} and is {now}")),
            }
            seen.push(name.to_string());
        }
        for (port, value) in is["inputs"]
            .as_object()
            .unwrap()
            .iter()
            .filter(|(p, _)| !seen.contains(p))
        {
            let default = spec
                .inputs
                .iter()
                .find(|p| p.name == PortName::new(port.as_str()))
                .and_then(|p| p.default.clone());
            let random =
                default.as_ref().is_some_and(|d| d["mode"] == "random") && value == "random";
            if !random && !same(&value["value"], &default.unwrap_or(Value::Null)) {
                out.push(format!(
                    "{path}:{port} is new and is {value}, not its default"
                ));
            }
        }
    }
    out
}

/// One input per line, so that a plan reads well in a diff.
fn written(nodes: &Nodes) -> String {
    let nodes: Vec<String> = nodes
        .iter()
        .map(|(path, (node, _))| {
            let inputs: Vec<String> = node["inputs"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| format!("\n    {}: {v}", json!(k)))
                .collect();
            format!(
                "  {}: {{\"type\": {}, \"inputs\": {{{}}}}}",
                json!(path),
                node["type"],
                inputs.join(",")
            )
        })
        .collect();
    format!("{{\n{}\n}}\n", nodes.join(",\n"))
}

fn workflows() -> Vec<PathBuf> {
    let alphas = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/alphas");
    let list = |dir: &Path| -> Vec<PathBuf> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect()
    };
    let mut files: Vec<PathBuf> = list(&alphas)
        .iter()
        .filter(|p| p.is_dir())
        .flat_map(|p| list(p))
        .collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "graft"));
    files.sort();
    files
}

#[test]
fn workflows_of_every_alpha_compile_to_the_recorded_plan() {
    let files = workflows();
    let mut alphas: Vec<_> = files.iter().map(|f| f.parent().unwrap()).collect();
    alphas.dedup();
    assert_eq!(
        alphas.len(),
        6,
        "a folder for each alpha that shipped new workflows"
    );
    let record = std::env::var_os(RECORD).is_some();
    let mut wrong = Vec::new();
    for file in &files {
        let name = format!(
            "{}/{}",
            file.parent().unwrap().file_name().unwrap().display(),
            file.file_stem().unwrap().display()
        );
        let dir = std::env::temp_dir()
            .join(format!("graft-alphas-{}", std::process::id()))
            .join(&name);
        std::fs::create_dir_all(&dir).unwrap();
        let nodes = compiled(&std::fs::read_to_string(file).unwrap(), &dir);
        let recorded = file.with_extension("plan.json");
        match nodes {
            Err(said) => wrong.push(format!("{name} does not compile: {said}")),
            Ok(nodes) if record => std::fs::write(recorded, written(&nodes)).unwrap(),
            Ok(nodes) => {
                let text = std::fs::read_to_string(&recorded)
                    .unwrap_or_else(|e| panic!("{}: {e}", recorded.display()));
                let old: Map<String, Value> = serde_json::from_str(&text).unwrap();
                wrong.extend(
                    differences(&old, &nodes)
                        .into_iter()
                        .map(|d| format!("{name}: {d}")),
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(
        std::env::temp_dir().join(format!("graft-alphas-{}", std::process::id())),
    );
    assert!(
        wrong.is_empty(),
        "workflows saved by an alpha mean something else now (0.1.x promises that they do not). Keep the old meaning: an alias for a \
         new name, a migration for another default or value. What to do, and when a plan may be recorded again: \
         tests/fixtures/alphas/README.md\n{}",
        wrong.join("\n")
    );
}

/// The comparison itself: each way a plan can differ is seen, and a new name is not one.
#[test]
fn a_plan_that_differs_is_told_apart_from_a_new_name() {
    let doc = r#"{"format": "graft.graph", "version": 1, "id": "t", "nodes": {
        "n_o": {"type": "graft.std@1.0/StringReplace", "inputs": {"text": {"value": "a"}, "pattern": {"value": "b"}}},
        "n_p": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"from": "n_w:text"}}},
        "n_w": {"type": "graft.std@1.0/HttpRequest", "inputs": {"url": {"value": "https://example.com"}, "body": {"from": "n_o:text"}}}}}"#;
    let dir = std::env::temp_dir();
    let now = compiled(doc, &dir).unwrap();
    let recorded = |edit: &dyn Fn(&mut Map<String, Value>)| {
        let mut old: Map<String, Value> = serde_json::from_str(&written(&now)).unwrap();
        edit(&mut old);
        differences(&old, &now)
    };
    assert_eq!(recorded(&|_| {}), Vec::<String>::new());
    let said = |edit: &dyn Fn(&mut Map<String, Value>), part: &str| {
        let found = recorded(edit);
        assert!(
            found.len() == 1 && found[0].contains(part),
            "{part}: {found:?}"
        );
    };
    said(
        &|old| old["n_w"]["inputs"]["url"] = json!({"value": "https://example.org"}),
        "n_w:url was",
    );
    said(
        &|old| old["n_p"]["inputs"]["text"] = json!({"from": "n_w:status"}),
        "n_p:text was",
    );
    said(
        &|old| old["n_w"]["inputs"]["gone"] = json!({"value": 1}),
        "is not read any more",
    );
    said(
        &|old| drop(old.remove("n_p")),
        "runs now and did not before",
    );
    said(
        &|old| {
            drop(old.insert(
                "n_z".into(),
                json!({"type": "graft.std@1/Case", "inputs": {}}),
            ))
        },
        "does not run any more",
    );
    said(
        &|old| old["n_w"]["type"] = json!("graft.std@2/HttpRequest"),
        "was a",
    );
    said(
        &|old| drop(old["n_w"]["inputs"].as_object_mut().unwrap().remove("url")),
        "is new and is",
    );
    // An input added since, at its default.
    assert_eq!(
        recorded(&|old| drop(
            old["n_w"]["inputs"]
                .as_object_mut()
                .unwrap()
                .remove("timeout")
        )),
        Vec::<String>::new()
    );

    // Former names of an input, its choice and an output.
    let mut renamed = now;
    let spec = renamed["n_w"].1.clone().unwrap();
    let mut spec = (*spec).clone();
    let url = spec
        .inputs
        .iter_mut()
        .find(|p| p.name.as_str() == "url")
        .unwrap();
    url.aliases = vec![PortName::new("address")];
    let method = spec
        .inputs
        .iter_mut()
        .find(|p| p.name.as_str() == "method")
        .unwrap();
    let choice = method.default.clone().unwrap().as_str().unwrap().to_owned();
    method.constraints.choice_aliases = BTreeMap::from([("old".to_owned(), choice)]);
    spec.outputs
        .iter_mut()
        .find(|p| p.name.as_str() == "text")
        .unwrap()
        .aliases = vec![PortName::new("reply")];
    let mut old: Map<String, Value> = serde_json::from_str(&written(&renamed)).unwrap();
    renamed.get_mut("n_w").unwrap().1 = Some(Arc::new(spec));
    let inputs = old["n_w"]["inputs"].as_object_mut().unwrap();
    let url = inputs.remove("url").unwrap();
    inputs.insert("address".into(), url);
    inputs.insert("method".into(), json!({"value": "old"}));
    old["n_p"]["inputs"]["text"] = json!({"from": "n_w:reply"});
    assert_eq!(differences(&old, &renamed), Vec::<String>::new());
}
