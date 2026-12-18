//! Text encoder slots (issue #150): another family's encoder never fills one, the node names the encoder its
//! family needs, and a declared one is offered.

use super::*;
use crate::NodeRegistry;
use graft_graph::{Diagnostic, GraphDoc, Input, Node, Session};
use std::path::Path;
use std::sync::Arc;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn graphs() -> Vec<(String, GraphDoc)> {
    let mut folders = vec![repo().join("examples"), repo().join("assets/templates")];
    for pack in std::fs::read_dir(repo().join("python/plugins")).expect("the packs") {
        folders.push(pack.expect("a pack").path().join("examples"));
    }
    let mut out = Vec::new();
    for folder in folders.iter().filter(|f| f.is_dir()) {
        for file in std::fs::read_dir(folder).expect("a folder").flatten() {
            let path = file.path();
            if path.extension().is_some_and(|e| e == "graft") {
                let text = std::fs::read_to_string(&path).expect("a file");
                let name = path.file_stem().expect("a name").to_string_lossy();
                out.push((
                    name.into_owned(),
                    serde_json::from_str(&text).expect("a graph"),
                ));
            }
        }
    }
    assert!(out.len() > 100, "{} graphs", out.len());
    out
}

fn entry(name: &str, subtype: &str) -> ModelEntry {
    let mut detected = Detected::new("text_encoder", "given");
    detected.subtype = Some(subtype.to_owned());
    ModelEntry {
        path: name.into(),
        name: name.to_owned(),
        size: 1,
        mtime_ns: 0,
        sha256: None,
        format: FileFormat::Safetensors,
        detected,
        folder: None,
    }
}

/// All a user of FLUX.1 has.
fn clip_l_and_t5() -> Vec<ModelEntry> {
    vec![
        entry("text_encoders/clip_l.safetensors", "clip_l"),
        entry("text_encoders/t5xxl_fp8_e4m3fn.safetensors", "t5xxl"),
    ]
}

/// Every text encoder reference of a graph, with its node and input.
fn encoders(graph: &mut GraphDoc, mut f: impl FnMut(&Node, &PortName, &mut serde_json::Value)) {
    let mut visit = |nodes: &mut graft_graph::NodeMap| {
        graft_graph::for_each_node_mut(nodes, |_, node| {
            let copy = node.clone();
            for (port, input) in &mut node.inputs {
                if let Input::Const { value } = input
                    && value["kind"] == "text_encoder"
                {
                    f(&copy, port, value);
                }
            }
        })
    };
    visit(&mut graph.nodes);
    for sub in graph.subgraphs.values_mut() {
        visit(&mut sub.nodes);
    }
}

#[test]
fn clip_l_and_t5_fill_only_their_own_slots() {
    let installed = clip_l_and_t5();
    let (mut seen, mut wrong) = (0, Vec::new());
    // As written, and as a document that says nothing about the architecture.
    for named in [true, false] {
        for (name, mut graph) in graphs() {
            if !named {
                encoders(&mut graph, |_, _, value| {
                    value.as_object_mut().expect("a reference").remove("arch");
                });
            }
            fill_open_slots(&mut graph, &installed);
            encoders(&mut graph, |node, port, value| {
                seen += 1;
                let flux = node.ty.to_string().ends_with("/LoadFluxTextEncoders");
                let file = value["name"].as_str().unwrap_or_default();
                if !flux && !file.contains('*') {
                    wrong.push(format!("{name}: {} {port} took {file}", node.ty));
                }
            });
        }
    }
    assert!(seen > 100, "{seen} slots");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The nodes as installed, and a model registry with nothing but what the plugins declare.
fn empty_install(name: &str) -> (Arc<NodeRegistry>, Arc<ModelRegistry>, PathBuf) {
    let nodes =
        NodeRegistry::load(Vec::new(), &[repo().join("python/plugins")]).expect("the packs");
    let dir = std::env::temp_dir().join(format!("graft-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch folder");
    let models = ModelRegistry::open(Vec::new(), dir.join("index.json")).expect("a registry");
    models.set_declared(nodes.declared_models());
    (Arc::new(nodes), Arc::new(models), dir)
}

fn missing(
    graph: GraphDoc,
    nodes: &Arc<NodeRegistry>,
    models: &Arc<ModelRegistry>,
) -> Vec<Diagnostic> {
    let (session, _) = Session::new(graph, nodes.clone(), models.clone());
    let mut found = session.validate().0;
    found.retain(|d| d.code == "model.missing");
    found
}

#[test]
fn every_text_encoder_node_names_the_encoder_its_family_needs() {
    let (nodes, models, dir) = empty_install("encoder-needs");
    let mut wrong = Vec::new();
    for (name, mut graph) in graphs() {
        let mut slots = 0;
        encoders(&mut graph, |_, _, _| slots += 1);
        let said = missing(graph, &nodes, &models);
        let named = said
            .iter()
            .filter(|d| d.message.starts_with("needs ") && d.message.contains("text_encoder"))
            .count();
        if named != slots {
            let said: Vec<&str> = said.iter().map(|d| d.message.as_str()).collect();
            wrong.push(format!(
                "{name}: {named} of {slots} named: {}",
                said.join(" | ")
            ));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn template(name: &str) -> GraphDoc {
    let file = repo().join(format!("assets/templates/{name}.graft"));
    serde_json::from_str(&std::fs::read_to_string(file).expect("a template")).expect("a graph")
}

#[test]
fn the_qwen_image_21_template_offers_its_encoder() {
    let (nodes, models, dir) = empty_install("encoder-offer");
    let mut graph = template("qwen-image-21-text-to-image");
    fill_open_slots(&mut graph, &clip_l_and_t5());
    let said = missing(graph.clone(), &nodes, &models);
    let encoder = said
        .iter()
        .find(|d| d.message.contains("text_encoder"))
        .expect("the encoder is missing");
    assert_eq!(
        encoder.message,
        "needs Qwen3-VL-8B text encoder (int8): no installed text_encoder file fits"
    );
    let offer = encoder.download.as_ref().expect("a download");
    assert_eq!(
        (offer.plugin.as_str(), offer.model.as_str()),
        ("graft.core", "qwen3vl-8b-int8")
    );

    // The family changes after the slot was written: the node names the new family's encoder.
    graft_graph::for_each_node_mut(&mut graph.nodes, |_, node| {
        if node.ty.to_string().ends_with("/LoadTextEncoder") {
            let family = Input::Const {
                value: "zimage".into(),
            };
            node.inputs.insert(PortName::new("family"), family);
        }
    });
    let said = missing(graph, &nodes, &models);
    let offers: Vec<&str> = said
        .iter()
        .filter_map(|d| d.download.as_ref())
        .map(|d| d.model.as_str())
        .collect();
    assert!(offers.contains(&"qwen3-4b"), "{offers:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_encoder_that_arrives_fills_the_open_slot() {
    let mut graph = template("qwen-image-21-text-to-image");
    let mut installed = clip_l_and_t5();
    fill_open_slots(&mut graph, &installed);
    assert!(open_slot_edits(&graph, &installed).is_empty());
    let file = "text_encoder/graft.core/qwen3vl_8b_int8_convrot.safetensors";
    installed.push(entry(file, "qwen3vl_8b"));
    let edits = open_slot_edits(&graph, &installed);
    let [graft_graph::EditOp::SetInput { to, value, .. }] = edits.as_slice() else {
        panic!("{edits:?}");
    };
    assert_eq!((to.port.as_str(), &value["name"]), ("file", &file.into()));
}
