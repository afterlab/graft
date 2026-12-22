//! Which node loads a file, and the family of a text encoder: what the canvas says, what a run says, and the one-click fix.

use graft_compile::*;
use graft_graph::{Applied, Diagnostic, GraphDoc, ModelTypes, Origin, Session, Severity};
use graft_registry::{NodeQuery, NodeRegistry};
use graft_std::*;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

static REGISTRY: LazyLock<Arc<NodeRegistry>> = LazyLock::new(|| Arc::new(registry(Vec::new())));

fn registry(more: Vec<PluginManifest>) -> NodeRegistry {
    let packs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let mut builtin = vec![std_manifest(), flow_manifest()];
    builtin.extend(more);
    NodeRegistry::load(builtin, &[packs]).unwrap()
}

/// Every file is installed and is what its name says: `flux2.dev.safetensors` is a `flux2.dev`.
struct Named;

fn arch_in(m: &ModelRef) -> Option<ArchId> {
    let id = m.name.strip_suffix(".safetensors")?;
    (id != "unknown").then(|| ArchId::new(id))
}

impl ModelTypes for Named {
    fn arch_of(&self, m: &ModelRef) -> Option<ArchId> {
        arch_in(m)
    }
    fn fits(&self, m: &ModelRef, arch: &ArchId) -> Option<bool> {
        Some(arch_in(m)?.is_within(arch))
    }
}

impl ModelResolver for Named {
    fn resolve(&self, m: &ModelRef) -> Option<ResolvedModel> {
        Some(ResolvedModel {
            sha256: Sha256::new("0".repeat(64)),
            size: 1,
            arch: arch_in(m),
            path: PathBuf::from(&m.name),
            capabilities: vec!["decoder".into(), "encoder".into()],
        })
    }
    fn fits(&self, m: &ModelRef, arch: &ArchId) -> Option<bool> {
        ModelTypes::fits(self, m, arch)
    }
}

fn graph(nodes: Value) -> GraphDoc {
    let doc = json!({"format": "graft.graph", "version": 1, "id": "t", "nodes": nodes,
                     "layout": {"root": {"nodes": {"n_load": {"pos": [40, 60], "width": 300}}}}});
    GraphDoc::load(&doc.to_string()).unwrap()
}

fn opened(nodes: Value) -> Session {
    Session::new(graph(nodes), REGISTRY.clone(), Arc::new(Named)).0
}

fn compiled(doc: &GraphDoc) -> Result<Plan, Vec<Diagnostic>> {
    let hashes = REGISTRY
        .plugins()
        .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
        .collect();
    let envs = REGISTRY
        .plugins()
        .map(|p| (p.manifest.name.clone(), "torch".to_owned()))
        .collect();
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: BTreeMap::new(),
        set: Vec::new(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &Named,
        files: &InputDir::new(std::env::temp_dir()),
        folder: &StdFolder::new(BankSource::new(Vec::new())),
        impl_hashes: &hashes,
        environments: &envs,
    };
    compile(doc, &**REGISTRY, &opts).map_err(|d| d.0)
}

fn file(arch: &str, kind: &str) -> Value {
    json!({"value": {"name": format!("{arch}.safetensors"), "kind": kind}})
}

fn errors(found: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let is = |d: &Diagnostic| d.severity == Severity::Error && d.code == "model.wrong_loader";
    found.into_iter().filter(is).collect()
}

fn flux_with(arch: &str) -> Value {
    json!({
        "n_load": {"type": "graft.core@1.0/LoadDiffusionModel", "title": "My model", "mode": "active",
                   "inputs": {"file": file(arch, "diffusion_model"), "weight_dtype": {"value": "fp8_e4m3fn"}, "quantize": {"value": "nf4"}}},
        "n_shift": {"type": "graft.core@1.1/SetFlowShift", "inputs": {"model": {"from": "n_load:model"}}},
        "n_out": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "n_shift:model"}}}
    })
}

#[test]
fn a_file_of_another_family_names_its_loader_and_the_fix_puts_it_there() {
    let mut session = opened(flux_with("zimage"));
    let sentence = "zimage.safetensors is not for Load FLUX.1 model: Load Z-Image model loads it";
    let told = errors(session.validate().0);
    assert_eq!(told.len(), 1);
    assert_eq!(told[0].message, sentence);
    // A run says the same, with the same fix.
    let run = errors(compiled(&session.snapshot()).unwrap_err());
    assert!(run[0].message.ends_with(sentence), "{}", run[0].message);
    assert_eq!(run[0].fix, told[0].fix);

    let fix = told[0].fix.clone().unwrap();
    assert_eq!(
        fix.label.as_deref(),
        Some("Replace with Load Z-Image model")
    );
    let before = session.snapshot();
    let done: Applied = session.apply(fix, Origin::Ui, None).unwrap();
    let changed: Vec<&str> = done
        .changes
        .types_changed
        .iter()
        .map(|(_, n)| n.as_str())
        .collect();
    assert!(changed.contains(&"n_load"), "{changed:?}");
    let now = serde_json::to_value(session.snapshot().as_ref()).unwrap();
    let node = &now["nodes"]["n_load"];
    assert!(
        node["type"].as_str().unwrap().ends_with("/LoadZImageModel"),
        "{node}"
    );
    assert_eq!(node["title"], "My model");
    assert_eq!(
        node["inputs"]["file"]["value"]["name"],
        "zimage.safetensors"
    );
    assert_eq!(node["inputs"]["weight_dtype"]["value"], "fp8_e4m3fn");
    assert_eq!(
        now["nodes"]["n_shift"]["inputs"]["model"]["from"],
        "n_load:model"
    );
    assert_eq!(
        now["layout"]["root"]["nodes"]["n_load"]["width"].as_f64(),
        Some(300.0)
    );
    assert_eq!(errors(session.validate().0), Vec::new());
    // One undo step.
    session.undo(Origin::Ui).unwrap();
    assert_eq!(
        serde_json::to_value(session.snapshot().as_ref()).unwrap(),
        serde_json::to_value(before.as_ref()).unwrap()
    );
}

/// "Load Wan model" for a FLUX.1 file, and no word about a file that fits, is unknown or that no node claims.
#[test]
fn only_a_file_another_node_loads_is_refused() {
    let wan = |arch: &str| {
        let load = json!({"type": "graft.core@1.0/LoadWan", "inputs": {"file": file(arch, "diffusion_model")}});
        let told = errors(opened(json!({"n_load": load})).validate().0);
        told.first().map(|d| d.message.clone())
    };
    assert_eq!(
        wan("flux1.dev").unwrap(),
        "flux1.dev.safetensors is not for Load Wan model: Load FLUX.1 model loads it"
    );
    assert_eq!(
        wan("wan21.vace14b").unwrap(),
        "wan21.vace14b.safetensors is not for Load Wan model: Load Wan VACE model loads it"
    );
    for fine in ["wan21.i2v14b", "wan22.ti2v5b", "unknown", "some_new_family"] {
        assert_eq!(wan(fine), None, "{fine}");
    }
}

/// A saved text encoder loader without a family keeps the family it ran with.
#[test]
fn a_text_encoder_saved_without_a_family_keeps_its_default_of_then() {
    for (node, family) in [
        ("LoadTextEncoder", "anima"),
        ("LoadWanTextEncoder", "wan21"),
    ] {
        let load = json!({"type": format!("graft.core@1.0/{node}"), "inputs": {"file": file("any", "text_encoder")}});
        let session = opened(json!({"n_load": load.clone()}));
        let doc = serde_json::to_value(session.snapshot().as_ref()).unwrap();
        assert_eq!(doc["nodes"]["n_load"]["inputs"]["family"]["value"], family);
        // A new node leaves it to the file.
        let mut new = load;
        new["type"] = json!(format!("graft.core@1.1/{node}"));
        let doc = serde_json::to_value(opened(json!({"n_load": new})).snapshot().as_ref()).unwrap();
        assert!(doc["nodes"]["n_load"]["inputs"]["family"].is_null());
    }
}

fn family_in_plan(nodes: Value) -> Result<String, Vec<String>> {
    let plan = compiled(&graph(nodes))
        .map_err(|d| d.into_iter().map(|d| d.message).collect::<Vec<_>>())?;
    let node = plan
        .nodes
        .iter()
        .find(|n| n.path.to_string() == "n_te")
        .unwrap();
    let PlanInput::Const(c) = &node.inputs[&PortName::new("family")] else {
        panic!("family is linked");
    };
    Ok(serde_json::to_value(c)
        .unwrap()
        .as_str()
        .unwrap()
        .to_owned())
}

/// A text encoder loader with a file, a node that encodes a prompt and, when given, the loader of a model the prompt meets.
fn encoder(node: &str, reads: &str, encodes: &str, model: Option<(&str, &str)>) -> Value {
    let mut nodes = json!({
        "n_te": {"type": format!("graft.core@1.1/{node}"), "inputs": {"file": file(reads, "text_encoder")}},
        "n_prompt": {"type": format!("graft.core@1.0/{encodes}"), "inputs": {"clip": {"from": "n_te:clip"}, "text": {"value": "a fox"}}},
        "n_out": {"type": "graft.std@1.0/PreviewAny", "inputs": {"value": {"from": "n_prompt:conditioning"}}}
    });
    if let Some((loader, arch)) = model {
        nodes["n_load"] = json!({"type": format!("graft.core@1.1/{loader}"), "inputs": {"file": file(arch, "diffusion_model")}});
        nodes["n_shift"] = json!({"type": "graft.core@1.1/SetFlowShift", "inputs": {"model": {"from": "n_load:model"}}});
        nodes["n_sampler"] = json!({"type": "graft.core@1.0/Sampler", "inputs": {
            "model": {"from": "n_shift:model"}, "positive": {"from": "n_prompt:conditioning"}}});
    }
    nodes
}

#[test]
fn an_encoder_of_one_family_is_for_that_family() {
    for (reads, encodes, family) in [
        ("qwen3_06b", "TextEncodeAnima", "anima"),
        ("qwen3vl_4b", "TextEncodeKrea2", "krea2"),
    ] {
        let family_of = family_in_plan(encoder("LoadTextEncoder", reads, encodes, None));
        assert_eq!(family_of, Ok(family.into()));
    }
}

/// MiniMax H3 and H3-Image read one encoder: the node that encodes says which.
#[test]
fn an_encoder_of_two_families_follows_the_node_that_encodes() {
    for (encodes, family) in [
        ("TextEncodeMiniMaxH3", "h3"),
        ("TextEncodeMiniMaxH3Image", "h3_image"),
    ] {
        let family_of = family_in_plan(encoder("LoadTextEncoder", "qwen3vl_32b_h3", encodes, None));
        assert_eq!(family_of, Ok(family.into()));
    }
}

#[test]
fn an_encoder_of_two_wan_families_follows_the_model_or_asks() {
    let wan = |model| encoder("LoadWanTextEncoder", "umt5_xxl", "TextEncodeWan", model);
    let why = family_in_plan(wan(None)).unwrap_err();
    let sentence = "umt5_xxl.safetensors serves wan21 and wan22, and no model is wired to tell which: set family";
    assert!(why.iter().any(|m| m.ends_with(sentence)), "{why:?}");

    for (arch, family) in [("wan21.i2v14b", "wan21"), ("wan22.ti2v5b", "wan22")] {
        let session = opened(wan(Some(("LoadWanModel", arch))));
        let wrong = session
            .validate()
            .0
            .into_iter()
            .find(|d| d.code.starts_with("type."));
        assert_eq!(wrong, None, "{arch}");
        let mut doc = session.snapshot().as_ref().clone();
        graft_graph::loaders::settle_encoder_families(&mut doc, &**REGISTRY, &Named);
        let doc = serde_json::to_value(&doc).unwrap();
        assert_eq!(
            doc["nodes"]["n_te"]["inputs"]["family"]["value"], family,
            "{arch}"
        );
    }
}

/// A family an installed plugin brings is offered where families are chosen.
#[test]
fn the_families_of_a_plugin_are_among_the_choices() {
    let manifest = json!({"manifest_version": 1, "name": "acme.dream", "version": "0.1.0", "title": "", "license": "", "sdk": "*",
        "manifest_hash": "", "nodes": [], "archs": [
            {"id": "dream", "title": "Dream", "latent": {"channels": 16, "downscale": 8}, "text_encoder": "qwen3_4b", "vae": true},
            {"id": "hum", "title": "Hum", "latent": {"channels": 8, "downscale": 1, "kind": "audio", "audio_rate": 25.0}}]});
    let reg = registry(vec![serde_json::from_value(manifest).unwrap()]);
    let offered = |node: &str, port: &str| {
        let (_, spec) = reg.latest_nodes().find(|(_, s)| s.id == node).unwrap();
        spec.input_port(&PortName::new(port))
            .unwrap()
            .constraints
            .choices
            .clone()
    };
    for (node, port) in [
        ("EmptyLatent", "arch"),
        ("LoadTextEncoder", "family"),
        ("LoadVAE", "family"),
    ] {
        let choices = offered(node, port);
        assert!(choices.contains(&"dream".into()), "{node}: {choices:?}");
        assert!(!choices.contains(&"hum".into()), "{node}: {choices:?}");
    }
    let (_, spec) = reg
        .latest_nodes()
        .find(|(_, s)| s.id == "LoadTextEncoder")
        .unwrap();
    let file = spec.input_port(&PortName::new("file")).unwrap();
    let reads = file
        .widget
        .as_ref()
        .unwrap()
        .model_archs(|_| Some("dream".into()));
    assert_eq!(reads, [ArchId::new("qwen3_4b")]);
}

/// A family of one of Graft's own packs is offered when it reads its encoder or VAE through the core loaders, and only then.
#[test]
fn a_family_of_a_graft_pack_is_offered_when_it_reads_the_core_loaders() {
    let manifest = json!({"manifest_version": 1, "name": "graft.dreams", "version": "0.1.0", "title": "", "license": "", "sdk": "*",
        "manifest_hash": "", "nodes": [], "archs": [
            {"id": "dream", "title": "Dream", "latent": {"channels": 16, "downscale": 8}, "text_encoder": "qwen3_4b", "vae": true},
            {"id": "own_loaders", "title": "Own loaders", "latent": {"channels": 16, "downscale": 8}}]});
    let reg = registry(vec![serde_json::from_value(manifest).unwrap()]);
    for (node, port) in [
        ("EmptyLatent", "arch"),
        ("LoadTextEncoder", "family"),
        ("LoadVAE", "family"),
    ] {
        let (_, spec) = reg.latest_nodes().find(|(_, s)| s.id == node).unwrap();
        let choices = &spec
            .input_port(&PortName::new(port))
            .unwrap()
            .constraints
            .choices;
        assert!(choices.contains(&"dream".into()), "{node}: {choices:?}");
        assert!(
            !choices.contains(&"own_loaders".into()),
            "{node}: {choices:?}"
        );
    }
}

/// SANA-Video 2.5 (graft.ltx) is a family of Load text encoder and Load VAE; LTX-2.5, which loads its own, is not.
#[test]
fn sana_video_is_offered_by_the_core_loaders() {
    for (node, port, wanted) in [
        ("LoadTextEncoder", "family", true),
        ("LoadVAE", "family", true),
        ("EmptyLatent", "arch", false),
    ] {
        let (_, spec) = REGISTRY.latest_nodes().find(|(_, s)| s.id == node).unwrap();
        let choices = &spec
            .input_port(&PortName::new(port))
            .unwrap()
            .constraints
            .choices;
        assert_eq!(
            choices.contains(&"sana_video25".into()),
            wanted,
            "{node}: {choices:?}"
        );
        assert!(!choices.contains(&"ltx2".into()), "{node}: {choices:?}");
    }
}

fn found(query: &str) -> Vec<String> {
    let query = NodeQuery {
        query: query.into(),
        ..NodeQuery::default()
    };
    let hits = REGISTRY.try_search(&query, &Named).unwrap();
    hits.into_iter().map(|n| n.title).collect()
}

/// What a ComfyUI user types, and the names of the alphas.
#[test]
fn a_search_for_a_loader_finds_every_loader() {
    for (query, first) in [
        ("load diffusion model", "Load FLUX.1 model"),
        ("LoadDiffusionModel", "Load FLUX.1 model"),
        ("UNETLoader", "Load FLUX.1 model"),
        ("unet", "Load FLUX.1 model"),
        ("load model", "Load checkpoint (SD 1.x, SDXL)"),
        ("load checkpoint", "Load checkpoint (SD 1.x, SDXL)"),
        ("checkpoint", "Load checkpoint (SD 1.x, SDXL)"),
        ("CheckpointLoaderSimple", "Load checkpoint (SD 1.x, SDXL)"),
        ("LoadWan", "Load Wan model"),
        ("LoadKrea2", "Load Krea 2 model"),
        ("load qwen image", "Load Qwen-Image model"),
        ("LoadScail", "Load SCAIL-2 model"),
        ("LoadAceStep", "Load ACE-Step 1.5 model"),
        ("CLIPLoader", "Load text encoder (Qwen3, Qwen-VL)"),
        ("kontext reference", "FLUX.1 Kontext reference"),
        ("anima vae", "Qwen-Image VAE for Anima"),
        ("flux guidance", "FLUX.1 guidance"),
    ] {
        let titles = found(query);
        assert_eq!(
            titles.first().map(String::as_str),
            Some(first),
            "{query}: {:?}",
            &titles[..titles.len().min(6)]
        );
    }
    let networks: Vec<String> = ["diffusion_model", "mesh_model"]
        .into_iter()
        .flat_map(|k| graft_graph::SpecSource::loaders(&**REGISTRY, &ModelKind::new(k)))
        .filter(|(_, s)| {
            s.outputs
                .iter()
                .any(|o| o.ty.to_string().starts_with("Model<"))
        })
        .map(|(_, s)| s.title.clone())
        .collect();
    assert!(networks.len() > 25, "{networks:?}");
    for query in ["load diffusion model", "unet", "load model"] {
        let titles = found(query);
        for n in &networks {
            assert!(titles.contains(n), "{query} does not find {n}");
        }
    }
}

/// A node made of a graph offers every sampler and scheduler the Sampler in it has.
#[test]
fn a_bundled_graph_offers_what_its_sampler_offers() {
    let choices = |spec: &NodeSpec, port: &str| {
        spec.input_port(&PortName::new(port))
            .map(|p| p.constraints.choices.clone())
    };
    let (_, sampler) = REGISTRY
        .latest_nodes()
        .find(|(_, s)| s.id == "Sampler")
        .unwrap();
    let mut seen = 0;
    for (_, spec) in REGISTRY.subgraph_specs(&Named) {
        for port in ["sampler", "scheduler"] {
            let Some(mut offered) = choices(&spec, port).filter(|c| !c.is_empty()) else {
                continue;
            };
            let mut all = choices(sampler, port).unwrap();
            (offered.sort(), all.sort());
            assert_eq!(offered, all, "{} {port}", spec.id);
            seen += 1;
        }
    }
    assert!(seen >= 4, "{seen}");
}
