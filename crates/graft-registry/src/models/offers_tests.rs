use super::*;
use crate::NodeRegistry;
use std::path::Path;

const GIB: u64 = 1 << 30;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The packs of this repository, and a model registry with nothing but what they declare.
fn empty(name: &str) -> ModelRegistry {
    let nodes =
        NodeRegistry::load(Vec::new(), &[repo().join("python/plugins")]).expect("the packs");
    let index =
        std::env::temp_dir().join(format!("graft-{name}-{}/index.json", std::process::id()));
    let models = ModelRegistry::open(Vec::new(), index).expect("a registry");
    models.set_declared(nodes.declared_models());
    models
}

fn templates() -> Vec<(String, GraphDoc)> {
    let mut out = Vec::new();
    for file in std::fs::read_dir(repo().join("assets/templates")).expect("the templates") {
        let path = file.expect("an entry").path();
        if path.extension().is_some_and(|e| e == "graft") {
            let text = std::fs::read_to_string(&path).expect("a file");
            let name = path.file_stem().expect("a name").to_string_lossy();
            out.push((name.into_owned(), GraphDoc::load(&text).expect("a graph")));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn card(gib: u64) -> Room {
    Room {
        card: Some((format!("NVIDIA GeForce RTX {gib}"), gib * GIB)),
        ram: Some(64 * GIB),
        token: false,
    }
}

/// What each open slot of a template is offered, as `node.port: model id`.
fn offers(models: &ModelRegistry, graph: &GraphDoc) -> Vec<(String, Option<String>)> {
    let slots = models.fill_with_offers(&mut graph.clone(), &[]);
    let id = |s: &OpenSlot| match &s.fill {
        Fill::Declared { models, .. } => Some(models[0].model.id.clone()),
        _ => None,
    };
    slots.iter().map(|s| (s.to.to_string(), id(s))).collect()
}

fn template(name: &str) -> GraphDoc {
    let all = templates();
    let found = all.into_iter().find(|(n, _)| n == name);
    found.unwrap_or_else(|| panic!("no template {name}")).1
}

/// Slots no pack declares a file for, and why. A template that needs one more either gets a declaration or a line here.
const NO_SOURCE: &[(&str, &str, &str)] = &[
    ("sdxl-lora", "n_lora:lora", "any LoRA of the user's own"),
    ("xy-lora", "n_xy:lora", "any LoRA of the user's own"),
    (
        "sdxl-vpred",
        "n_ckpt:ckpt",
        "a v-prediction checkpoint of the user's own; an ordinary one gives noise",
    ),
];

#[test]
fn every_open_slot_of_every_template_has_a_declared_file_or_is_listed() {
    let models = empty("offers-all");
    for room in [card(24), card(8), Room::default()] {
        models.set_room(room);
        let (mut seen, mut open) = (0, Vec::new());
        let all = templates();
        assert!(all.len() > 100, "{} templates", all.len());
        for (name, graph) in &all {
            for (slot, offer) in offers(&models, graph) {
                seen += 1;
                if offer.is_none() {
                    open.push((name.clone(), slot));
                }
            }
        }
        assert!(seen > 250, "{seen} slots");
        let listed: Vec<(String, String)> = NO_SOURCE
            .iter()
            .map(|(name, slot, _)| ((*name).to_owned(), (*slot).to_owned()))
            .collect();
        open.sort();
        let mut listed = listed;
        listed.sort();
        assert_eq!(open, listed);
    }
}

/// The worked example: the MiniMax H3 video workflow with an empty model folder.
#[test]
fn minimax_h3_takes_the_files_that_fit_the_card() {
    let models = empty("offers-h3");
    let h3 = template("h3-text-to-video");
    let transformer = |room: Room| {
        models.set_room(room);
        let slots = models.fill_with_offers(&mut h3.clone(), &[]);
        let picked = slots.iter().find_map(|s| match &s.fill {
            Fill::Declared { models, why } if s.want.kind.as_str() == "diffusion_model" => {
                Some((models[0].model.id.clone(), why.clone()))
            }
            _ => None,
        });
        picked.expect("a transformer")
    };
    let (id, why) = transformer(card(24));
    assert_eq!(id, "h3-fl2va-q4");
    assert_eq!(why, "the best that fits your RTX 24 (24 GB)");
    assert_eq!(transformer(card(32)).0, "h3-fl2va-int8");
    let (id, why) = transformer(card(8));
    assert_eq!(id, "h3-fl2va-q3");
    assert!(
        why.starts_with("the smallest; on your RTX 8 part of it waits"),
        "{why}"
    );
    let (id, why) = transformer(Room::default());
    assert_eq!(id, "h3-fl2va-q3");
    assert_eq!(why, "the smallest, as Graft found no graphics card");

    models.set_room(card(24));
    let mut ids: Vec<String> = offers(&models, &h3)
        .into_iter()
        .filter_map(|o| o.1)
        .collect();
    ids.sort();
    ids.dedup();
    assert_eq!(
        ids,
        [
            "h3-audio-vae",
            "h3-fl2va-q4",
            "h3-text-encoder-nvfp4",
            "h3-video-vae"
        ]
    );
}

/// Comfy Tatami names its base and its files; the edit workflow, which takes any edit model, is still offered the later release.
#[test]
fn comfy_tatami_takes_its_own_files_and_leaves_the_edit_workflow_its_model() {
    let models = empty("offers-tatami");
    let ids = |name: &str, gib: u64| -> Vec<String> {
        models.set_room(card(gib));
        let mut ids: Vec<String> = offers(&models, &template(name))
            .into_iter()
            .filter_map(|o| o.1)
            .collect();
        ids.sort();
        ids
    };
    let mut wanted = vec![
        "marigold-v2-albedo-conditioning",
        "marigold-v2-albedo-vae",
        "marigold-v2-depth-conditioning",
        "marigold-v2-depth-vae",
        "marigold-v2-normals-conditioning",
        "marigold-v2-normals-vae",
        "qwen-image-edit-2509-q4",
        "tatami-ao-lora",
        "tatami-basecolor-lora",
        "tatami-height-lora",
        "tatami-normal-lora",
        "tatami-roughness-lora",
    ];
    assert_eq!(ids("tatami-image-to-material", 24), wanted);
    wanted[6] = "qwen-image-edit-2509-int8";
    assert_eq!(ids("tatami-image-to-material", 32), wanted);
    for gib in [8, 24, 32] {
        let edit = ids("qwen-image-edit", gib);
        assert!(
            edit.iter().any(|i| i.starts_with("qwen-image-edit-2511")),
            "{edit:?}"
        );
        assert!(
            !edit
                .iter()
                .any(|i| i.contains("2509") || i.contains("marigold")),
            "{edit:?}"
        );
    }
}

#[test]
fn the_two_experts_of_a_wan_pair_are_two_files() {
    let models = empty("offers-pair");
    models.set_room(card(24));
    let graph = template("wan22-text-to-video-a14b");
    let ids: Vec<String> = offers(&models, &graph)
        .into_iter()
        .filter_map(|o| o.1)
        .collect();
    for id in ["wan22-t2v-high-fp8", "wan22-t2v-low-fp8"] {
        assert_eq!(ids.iter().filter(|i| *i == id).count(), 1, "{ids:?}");
    }
    // The warning on each loader names the same file as the list.
    for (_, node) in &graph.nodes {
        for (port, input) in &node.inputs {
            let graft_graph::Input::Const { value } = input else {
                continue;
            };
            let Ok(m) = serde_json::from_value::<ModelRef>(value.clone()) else {
                continue;
            };
            let said = models
                .declared_at(node, port, &m)
                .expect("an offer")
                .model
                .id;
            assert!(ids.contains(&said), "{said} is not in {ids:?}");
        }
    }
}

fn declared(
    id: &str,
    size: u64,
    extra: serde_json::Value,
) -> (graft_types::PluginName, graft_types::DeclaredModel) {
    let mut m = serde_json::json!({
        "id": id, "title": id, "kind": "diffusion_model", "arch": "net",
        "source": {"type": "hugging_face", "repo": "o/n", "revision": "c0"},
        "files": [{"path": format!("{id}.safetensors"), "size": size, "sha256": format!("{:x}", digest_of(id))}]
    });
    for (k, v) in extra.as_object().expect("an object") {
        m[k] = v.clone();
    }
    let m = serde_json::from_value(m).expect("a declaration");
    (graft_types::PluginName::new("test.pack"), m)
}

/// 64 hexadecimal digits that differ by name.
fn digest_of(id: &str) -> sha2::digest::Output<sha2::Sha256> {
    use sha2::Digest;
    sha2::Sha256::digest(id.as_bytes())
}

fn slot(name: &str) -> ModelRef {
    let m = serde_json::json!({"name": name, "kind": "diffusion_model", "arch": "net"});
    serde_json::from_value(m).expect("a reference")
}

#[test]
fn the_choice_between_sizes() {
    let models = empty("offers-sizes");
    let gguf = serde_json::json!({"files": [{"path": "q4.gguf", "size": 8 * GIB, "sha256": "a".repeat(64)}]});
    models.set_declared(vec![
        declared("bf16", 30 * GIB, serde_json::json!({})),
        declared("q4", 0, gguf),
        declared("int8", 16 * GIB, serde_json::json!({})),
        declared("same", 8 * GIB, serde_json::json!({})),
        declared("gated", 17 * GIB, serde_json::json!({"gated": true})),
    ]);
    let ram = |gib: u64, room: Room| Room {
        ram: Some(gib * GIB),
        ..room
    };
    let token = |room: Room| Room {
        token: true,
        ..room
    };
    for (room, want) in [
        (card(48), "bf16"),
        (card(24), "int8"),
        (token(card(24)), "gated"),
        // It fits the card but not the memory it is read into.
        (ram(12, card(24)), "same"),
        // Two of one size: safetensors, though the GGUF was declared first.
        (card(12), "same"),
        (card(6), "same"),
        (Room::default(), "same"),
    ] {
        models.set_room(room.clone());
        let got = models.declared_for(&slot("*")).expect("an offer").model.id;
        assert_eq!(got, want, "{room:?}");
    }
    // The workflow's own words come before the size.
    models.set_room(card(48));
    let got = models.declared_for(&slot("*int8*")).expect("an offer");
    assert_eq!(got.model.id, "int8");
}

#[test]
fn a_file_that_is_two_things_is_offered_for_both_and_fills_both() {
    let models = empty("offers-also");
    models.set_declared(vec![declared(
        "both",
        GIB,
        serde_json::json!({"also": ["vae"]}),
    )]);
    let vae = ModelRef {
        kind: ModelKind::new("vae"),
        ..slot("*")
    };
    let got = models.declared_for(&vae).expect("an offer");
    assert_eq!(got.model.id, "both");
    let said = super::super::declared::from_declaration(&got.name, false, &models.declared());
    let kinds: Vec<String> = said
        .expect("a detection")
        .identities()
        .map(|d| d.kind.to_string())
        .collect();
    assert_eq!(kinds, ["diffusion_model", "vae"]);
}

/// The rows of a LoRA stack hold references of their own.
#[test]
fn slots_inside_a_list_are_filled_too() {
    let models = empty("offers-rows");
    models.set_declared(vec![declared(
        "style",
        GIB,
        serde_json::json!({"kind": "lora"}),
    )]);
    let row =
        serde_json::json!({"lora": {"name": "*", "kind": "lora", "arch": "net"}, "strength": 0.5});
    let mut graph: GraphDoc = serde_json::from_value(serde_json::json!({
        "format": "graft.graph", "version": 1, "id": "g",
        "nodes": {"n_stack": {"type": "test.pack@1.0/Stack", "inputs": {"loras": {"value": [row]}}}}
    }))
    .expect("a graph");
    let slots = models.fill_with_offers(&mut graph, &[]);
    assert_eq!(slots.len(), 1);
    assert!(
        matches!(&slots[0].fill, Fill::Declared { models, .. } if models[0].model.id == "style")
    );
    let text = serde_json::to_string(&graph.nodes).expect("json");
    assert!(text.contains("lora/test.pack/style.safetensors"), "{text}");
    assert!(text.contains("\"strength\":0.5"), "{text}");
}

/// ViTPose is a graph and a file of its tensors under a like name: the node takes the graph, and the tensors come along.
#[test]
fn wan_animate_is_offered_the_pose_graph_not_its_tensors() {
    let models = empty("offers-vitpose");
    let slots = models.fill_with_offers(&mut template("wan22-animate-replace"), &[]);
    let pose = slots.iter().find(|s| s.to.port.as_str() == "pose_model");
    let Fill::Declared { models: got, .. } = &pose.expect("the slot").fill else {
        panic!("nothing for the pose model");
    };
    assert_eq!(got[0].model.id, "vitpose-h-wholebody");
    assert_eq!(got[0].model.needs, ["vitpose-h-wholebody-data"]);
    assert!(got.iter().all(|d| d.name.ends_with(".onnx")));
}

#[test]
fn the_best_version_is_the_largest_that_fits_then_the_smallest() {
    let sizes = [
        (14 * GIB, false),
        (8 * GIB, false),
        (5 * GIB, false),
        (17 * GIB, true),
    ];
    assert_eq!(
        card(24).best(sizes),
        Some(0),
        "the gated one waits for a token"
    );
    let token = Room {
        token: true,
        ..card(24)
    };
    assert_eq!(token.best(sizes), Some(3));
    assert_eq!(card(12).best(sizes), Some(1));
    assert_eq!(card(4).best(sizes), Some(2), "none fits");
    let no_card = Room {
        card: None,
        ..card(24)
    };
    assert_eq!(no_card.best(sizes), Some(2));
    assert_eq!(card(24).best([]), None);
}
