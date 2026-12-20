//! Graph document round trip and document helpers.
//!
//! `cargo run -p graft-graph --example doc_roundtrip [graph.graft …]` (defaults to the two
//! contract examples): each file is loaded, saved and compared with the original JSON. Numbers
//! compare by value (`-640` and `-640.0` are the same coordinate); any other difference is printed
//! with its JSON path. A second save must be byte-identical to the first. Then a new document is
//! built with the id and scope helpers.

use graft_graph::*;
use graft_types::*;
use serde_json::Value;
use std::path::PathBuf;

fn diff(path: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for k in x.keys().chain(y.keys().filter(|k| !x.contains_key(*k))) {
                match (x.get(k), y.get(k)) {
                    (Some(l), Some(r)) => diff(&format!("{path}/{k}"), l, r, out),
                    (Some(l), None) => out.push(format!("{path}/{k}: dropped on save (was {l})")),
                    (None, Some(r)) => out.push(format!("{path}/{k}: added on save ({r})")),
                    (None, None) => unreachable!(),
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            x.iter()
                .zip(y)
                .enumerate()
                .for_each(|(i, (l, r))| diff(&format!("{path}/{i}"), l, r, out));
        }
        (Value::Number(x), Value::Number(y)) if x.as_f64() == y.as_f64() => {}
        _ if a == b => {}
        _ => out.push(format!("{path}: {a} -> {b}")),
    }
}

fn roundtrip(path: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let doc = GraphDoc::load(&text)?;
    let saved = doc.to_json_pretty();
    let again = GraphDoc::load(&saved)?.to_json_pretty();
    let mut diffs = Vec::new();
    diff(
        "",
        &serde_json::from_str(&text)?,
        &serde_json::from_str(&saved)?,
        &mut diffs,
    );

    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    println!("== {name}");
    println!(
        "   title {:?}, id {}, format {} v{}",
        doc.meta.title, doc.id, doc.format, doc.version
    );
    for scope in doc.scopes() {
        let nodes = doc.scope_nodes(&scope).map_or(0, |n| n.len());
        let calls: Vec<String> = doc
            .subgraph_calls(&scope)
            .map(|(n, sg)| format!("{n}->{sg}"))
            .collect();
        println!(
            "   scope {scope}: {nodes} nodes, {} links, subgraph calls {calls:?}",
            doc.links(&scope).count()
        );
    }
    println!(
        "   interface: {} inputs, {} outputs; recipe {:?}",
        doc.interface.inputs.len(),
        doc.interface.outputs.len(),
        doc.meta.recipe.as_ref().map(|r| &r.slug)
    );
    for (bank, b) in &doc.banks {
        match b {
            Bank::Embedded { entries, .. } => println!(
                "   bank {bank}: embedded, {} entries, first {:?}",
                entries.len(),
                entries.first()
            ),
            Bank::Ref { name, sha256, .. } => println!(
                "   bank {bank}: reference {name:?} sha256 {}",
                sha256.as_ref().map_or("-", |s| s.as_str())
            ),
        }
    }
    if !doc.extra.is_empty() {
        println!(
            "   unknown top-level fields kept: {:?}",
            doc.extra.keys().collect::<Vec<_>>()
        );
    }
    println!(
        "   load -> save: {}",
        if diffs.is_empty() {
            "no semantic diff".to_owned()
        } else {
            format!("{} difference(s)", diffs.len())
        }
    );
    diffs.iter().for_each(|d| println!("     {d}"));
    println!("   second save byte-identical: {}", saved == again);
    Ok(())
}

/// Deterministic entropy so the printed ids are reproducible.
fn counter(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s
    }
}

fn helpers() -> Result<(), Box<dyn std::error::Error>> {
    println!("== document helpers");
    let mut doc = GraphDoc::new("Untitled");
    println!(
        "   new: id {} (UUIDv7 version nibble {}), format {} v{}, {} nodes",
        doc.id,
        &doc.id[14..15],
        doc.format,
        doc.version,
        doc.nodes.len()
    );
    let ty: NodeTypeRef = "graft.std@1.0/Int".parse()?;
    let mut rng = counter(7);
    let a = doc.fresh_node_id_with(&Scope::Root, &mut rng);
    let node = |inputs: Vec<(&str, Input)>| Node {
        ty: ty.clone(),
        inputs: inputs
            .into_iter()
            .map(|(p, i)| (PortName::new(p), i))
            .collect(),
        title: None,
        mode: NodeMode::Active,
        props: Default::default(),
        extra: Default::default(),
    };
    doc.nodes.insert(
        a.clone(),
        node(vec![("value", Input::Const { value: 3.into() })]),
    );
    let b = doc.fresh_node_id_with(&Scope::Root, &mut rng);
    let from: OutPortRef = format!("{a}:value").parse()?;
    doc.nodes
        .insert(b.clone(), node(vec![("value", Input::Link { from })]));
    doc.scope_layout_mut(&Scope::Root).nodes.insert(
        a.clone(),
        NodeLayout {
            pos: [0.0, 0.0],
            ..Default::default()
        },
    );
    let sg = doc.fresh_subgraph_id();
    let reroute = doc.fresh_reroute_id(&Scope::Root);
    let frame = doc.fresh_frame_id(&Scope::Root);
    println!("   generated ids: nodes {a}, {b}; subgraph {sg}; reroute {reroute}; frame {frame}");
    for id in [a.as_str(), b.as_str(), "n_samp", "$in", "N_bad", "x"] {
        println!("     NodeId::is_valid({id:?}) = {}", NodeId::is_valid(id));
    }
    for (id, p) in [
        (sg.as_str(), "sg_"),
        (reroute.as_str(), "r_"),
        (frame.as_str(), "f_"),
    ] {
        println!(
            "     is_prefixed_id({id:?}, {p:?}) = {}",
            is_prefixed_id(id, p)
        );
    }
    for p in ["values.2", "clip_text", "values.", "Bad"] {
        let n = PortName::new(p);
        println!(
            "     PortName {p:?}: valid {}, base {:?}, index {:?}",
            PortName::is_valid(p),
            n.base(),
            n.variadic_index()
        );
    }
    println!(
        "   consumers of {a}: {:?}",
        doc.consumers(&Scope::Root, &a)
            .iter()
            .map(|(to, p)| format!("{to} <- {p}"))
            .collect::<Vec<_>>()
    );
    println!(
        "   scopes {:?}, layout keys {:?}",
        doc.scopes().map(|s| s.to_string()).collect::<Vec<_>>(),
        doc.layout.0.keys().collect::<Vec<_>>()
    );
    println!(
        "   saved:\n{}",
        doc.to_json_pretty()
            .lines()
            .map(|l| format!("     {l}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let unknown = r#"{"format":"graft.graph","version":1,"id":"x","x_tool":{"v":2},
        "nodes":{"n_a":{"type":"graft.std@1.0/Int","x_note":"kept","inputs":{"value":{"value":1}}}}}"#;
    let kept = GraphDoc::load(unknown)?.to_json_pretty();
    let v: Value = serde_json::from_str(&kept)?;
    println!(
        "   unknown fields after load -> save: top-level x_tool = {}, node x_note = {}",
        v["x_tool"], v["nodes"]["n_a"]["x_note"]
    );
    for bad in [
        r#"{"format":"other","version":1,"id":"x","nodes":{}}"#,
        r#"{"format":"graft.graph","version":9,"id":"x","nodes":{}}"#,
    ] {
        println!(
            "   load refused: {}",
            GraphDoc::load(bad)
                .err()
                .map_or("(accepted!)".into(), |e| e.to_string())
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/contracts/examples");
    let mut files: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    if files.is_empty() {
        files = vec![
            root.join("sdxl-vpred-full.graft"),
            root.join("flux-dev-gguf-sdxl-detail.graft"),
        ];
    }
    for f in &files {
        roundtrip(f)?;
    }
    helpers()
}
