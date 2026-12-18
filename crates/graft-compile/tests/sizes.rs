//! The exact size comes out however it is asked for: checked on the compiled plans of the shipped
//! templates and examples, against the committed plugin manifests.

#[allow(dead_code)]
#[path = "../examples/support/mod.rs"]
mod support;

use graft_compile::*;
use graft_graph::{GraphDoc, Input, Scope, SpecSource};
use graft_std::{BankSource, StdFolder};
use graft_types::*;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf};
use support::{Models, Specs};

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

/// A shipped graph; a file it asks the user for is one that ships.
fn open(path: &str) -> GraphDoc {
    let text = std::fs::read_to_string(repo(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut doc = GraphDoc::load(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
    let file = PortName::new("file");
    for (loader, ships) in [
        ("/LoadImage", "input/fox.jpg"),
        ("/LoadVideo", "input/pan.mp4"),
        ("/LoadVideoClip", "input/pan.mp4"),
        ("/LoadAudio", "input/speech.wav"),
    ] {
        let open: Vec<String> = (doc.nodes.iter())
            .filter(|(_, n)| n.ty.to_string().ends_with(loader) && !n.inputs.contains_key(&file))
            .map(|(id, _)| format!("{id}:file"))
            .collect();
        for at in open {
            set(&mut doc, &at, json!({"path": ships}));
        }
    }
    doc
}

/// Every shipped graph of a folder, by name.
fn shipped(folder: &str) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(repo(folder))
        .expect("the folder ships")
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".graft"))
        .map(|n| format!("{folder}/{n}"))
        .collect();
    out.sort();
    out
}

#[derive(Default)]
struct Ask<'a> {
    inputs: &'a [(&'a str, Value)],
    set: &'a [(&'a str, Value)],
}

fn compiled(specs: &Specs, doc: &GraphDoc, ask: Ask) -> Result<Plan, String> {
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: ask
            .inputs
            .iter()
            .map(|(k, v)| (PortName::new(*k), v.clone()))
            .collect(),
        set: ask
            .set
            .iter()
            .map(|(k, v)| (k.parse().unwrap(), v.clone()))
            .collect(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &Models,
        files: &InputDir::new(repo("examples")),
        folder: &StdFolder::new(BankSource::new(vec![]).with_document(&doc.banks)),
        impl_hashes: &specs.impl_hashes(),
        environments: &specs.environments(),
    };
    compile(doc, specs, &opts).map_err(|d| {
        let lines: Vec<String> =
            d.0.iter()
                .map(|d| format!("{} {:?}: {}", d.code, d.node, d.message))
                .collect();
        lines.join("; ")
    })
}

fn set(doc: &mut GraphDoc, at: &str, value: Value) {
    let at: InPortRef = at.parse().unwrap();
    let node = doc.node_mut(&Scope::Root, &at.node).unwrap();
    node.inputs.insert(at.port, Input::Const { value });
}

/// Every node of a plan, region bodies included.
fn nodes(plan: &Plan) -> Vec<&PlanNode> {
    fn walk<'a>(nodes: &'a [PlanNode], regions: &'a [Region], out: &mut Vec<&'a PlanNode>) {
        out.extend(nodes);
        for r in regions {
            walk(&r.body.nodes, &r.body.regions, out);
        }
    }
    let mut out = Vec::new();
    walk(&plan.nodes, &plan.regions, &mut out);
    out
}

fn node<'a>(plan: &'a Plan, path: &str) -> &'a PlanNode {
    let all = nodes(plan);
    let found = all.into_iter().find(|n| n.path.0 == path);
    found.unwrap_or_else(|| panic!("no {path} in the plan"))
}

fn int(n: &PlanNode, port: &str) -> i64 {
    match n.inputs.get(&PortName::new(port)) {
        Some(PlanInput::Const(ConstValue::Int(v))) => *v,
        other => panic!("{}:{port} is {other:?}", n.path.0),
    }
}

fn text<'a>(n: &'a PlanNode, port: &str) -> &'a str {
    match n.inputs.get(&PortName::new(port)) {
        Some(PlanInput::Const(ConstValue::String(v))) => v,
        other => panic!("{}:{port} is {other:?}", n.path.0),
    }
}

/// What the sampler gets and what the decoder crops to.
fn sizes(plan: &Plan, latent: &str, decoder: &str) -> (i64, i64, String) {
    let l = node(plan, latent);
    let crop = text(node(plan, decoder), "crop_to").to_owned();
    (int(l, "width"), int(l, "height"), crop)
}

fn crops(plan: &Plan) -> Vec<String> {
    nodes(plan)
        .iter()
        .filter(|n| n.spec.input_port(&PortName::new("crop_to")).is_some())
        .map(|n| text(n, "crop_to").to_owned())
        .collect()
}

#[test]
fn flux_gives_1920x1080_for_every_way_to_ask() {
    let specs = Specs::load(None);
    let path = "assets/templates/flux-dev.graft";
    let mut doc = open(path);
    set(
        &mut doc,
        "n_seed:seed",
        json!({"mode": "fixed", "value": 7}),
    );
    let doc = doc;
    let want = (1920, 1088, "1920x1080".to_owned());
    let check = |doc: &GraphDoc, ask: Ask, how: &str| {
        let plan = compiled(&specs, doc, ask).unwrap_or_else(|e| panic!("{how}: {e}"));
        assert_eq!(sizes(&plan, "n_latent", "n_decode"), want, "{how}");
        let key = |p: &str| node(&plan, p).key.clone();
        (key("n_latent"), key("n_decode"), plan)
    };
    // The interface's size input, as MCP `run`, the CLI and recipes send it.
    let size = [("size", json!("1920x1080"))];
    let by_input = check(
        &doc,
        Ask {
            inputs: &size,
            ..Ask::default()
        },
        "interface input",
    );
    // The preset on the node, and width and height on the node, as the app writes them.
    let mut preset = doc.clone();
    set(&mut preset, "n_latent:preset", json!("1920x1080"));
    let by_preset = check(&preset, Ask::default(), "preset on the node");
    let mut sides = doc.clone();
    set(&mut sides, "n_latent:preset", json!("custom"));
    set(&mut sides, "n_latent:width", json!(1920));
    set(&mut sides, "n_latent:height", json!(1080));
    let by_sides = check(&sides, Ask::default(), "width and height on the node");
    let given = [("n_latent:preset", json!("1920x1080"))];
    let by_set = check(
        &doc,
        Ask {
            set: &given,
            ..Ask::default()
        },
        "--set",
    );
    for other in [&by_preset, &by_sides, &by_set] {
        assert_eq!((&by_input.0, &by_input.1), (&other.0, &other.1));
    }
    // The record keeps what was asked for, so a graph taken from a picture asks for the same size.
    for plan in [&by_input.2, &by_preset.2] {
        let doc = &plan.resolved;
        let at = |n: &str| doc.node(&Scope::Root, &NodeId::new(n)).unwrap();
        let preset = at("n_latent").inputs.get(&PortName::new("preset"));
        assert!(matches!(preset, Some(Input::Const { value }) if value == "1920x1080"));
        assert!(
            !at("n_decode")
                .inputs
                .contains_key(&PortName::new("crop_to"))
        );
    }
}

#[test]
fn portrait_and_larger_sizes_come_out_exactly() {
    let specs = Specs::load(None);
    let path = "assets/templates/flux-dev.graft";
    let doc = open(path);
    for (ask, w, h) in [
        ("1080x1920", 1088, 1920),
        ("2560x1440", 2560, 1440),
        ("3840x2160", 3840, 2160),
        ("1366x768", 1376, 768),
        ("1000x1000", 1008, 1008),
    ] {
        let inputs = [("size", json!(ask))];
        let plan = compiled(
            &specs,
            &doc,
            Ask {
                inputs: &inputs,
                ..Ask::default()
            },
        )
        .unwrap();
        let crop = if ask == format!("{w}x{h}") { "" } else { ask };
        let n = node(&plan, "n_latent");
        if text(n, "preset") == "custom" {
            assert_eq!((int(n, "width"), int(n, "height")), (w, h), "{ask}");
        } else {
            assert_eq!(text(n, "preset"), ask);
        }
        assert_eq!(crops(&plan), [crop], "{ask}");
    }
    let inputs = [("size", json!("99999x1080"))];
    let refused = compiled(
        &specs,
        &doc,
        Ask {
            inputs: &inputs,
            ..Ask::default()
        },
    );
    assert!(refused.unwrap_err().contains("size 99999x1080"));
}

/// Every template that asks for a width and a height gives 1920x1080, whatever the family: either its
/// latent has that size, or it has the next one the family takes and every decoder crops it back.
#[test]
fn every_template_with_width_and_height_gives_1920x1080() {
    let specs = Specs::load(None);
    let mut checked = Vec::new();
    let mut own_way = Vec::new();
    for path in shipped("assets/templates") {
        let doc = open(&path);
        let bound = |name: &str| {
            let input = doc
                .interface
                .inputs
                .iter()
                .find(|i| i.port.name.as_str() == name);
            input
                .and_then(|i| i.bind.first())
                .map(|b| b.node.to_string())
        };
        let (Some(at), Some(_)) = (bound("width"), bound("height")) else {
            continue;
        };
        // Through the interface where the template lets a side be that long, else on the node.
        let width = doc
            .interface
            .inputs
            .iter()
            .find(|i| i.port.name.as_str() == "width");
        let long = width
            .unwrap()
            .port
            .constraints
            .max
            .is_some_and(|m| m >= 1920.0);
        let inputs = [("width", json!(1920)), ("height", json!(1080))];
        let (w, h) = (format!("{at}:width"), format!("{at}:height"));
        let on_node = [(w.as_str(), json!(1920)), (h.as_str(), json!(1080))];
        let ask = if long {
            Ask {
                inputs: &inputs,
                ..Ask::default()
            }
        } else {
            Ask {
                set: &on_node,
                ..Ask::default()
            }
        };
        let plan = compiled(&specs, &doc, ask).unwrap_or_else(|e| panic!("{path}: {e}"));
        let source = node(&plan, &at);
        if source.output_types.contains_key(&PortName::new("width")) {
            own_way.push(path); // MiniMax H3-Image scales the picture to the canvas node's size
            continue;
        }
        let arch = source.output_types.values().find_map(|t| match t {
            Type::Latent(a) => Some(a.clone()),
            _ => None,
        });
        let arch = arch.unwrap_or_else(|| panic!("{path}: no latent"));
        let family = specs.latent(&arch).unwrap().step();
        let step = source
            .spec
            .input_port(&PortName::new("width"))
            .unwrap()
            .constraints
            .step;
        let step = i64::from(family).max(step.unwrap_or(1.0) as i64);
        let sampled = (int(source, "width"), int(source, "height"));
        assert_eq!(sampled, (1920, (1080 + step - 1) / step * step), "{path}");
        // A second pass at a size of its own (the 720p stage, the 2K regeneration) decodes at that size.
        let again = nodes(&plan).into_iter().any(|n| {
            n.path.0 != at
                && !n.output_types.contains_key(&PortName::new("width"))
                && n.inputs.contains_key(&PortName::new("width"))
                && n.output_types
                    .values()
                    .any(|t| matches!(t, Type::Latent(_)))
                && n.inputs
                    .get(&PortName::new("mode"))
                    .is_none_or(|_| text(n, "mode") == "to_size")
        });
        let want = if sampled.1 == 1080 || again {
            ""
        } else {
            "1920x1080"
        };
        let crops = crops(&plan);
        assert!(!crops.is_empty(), "{path} has no decoder");
        assert!(crops.iter().any(|c| c == want), "{path}: {crops:?}");
        checked.push(format!(
            "{path}: {arch} samples {}x{}, crop {want:?}",
            sampled.0, sampled.1
        ));
    }
    println!("{}\nown way: {own_way:?}", checked.join("\n"));
    assert!(
        checked.len() >= 40,
        "only {} templates checked",
        checked.len()
    );
}

/// The sizes the shipped graphs are saved with are all sampled directly: their plans crop nothing.
#[test]
fn shipped_graphs_crop_nothing() {
    let specs = Specs::load(None);
    let mut compiled_ok = 0;
    for path in [shipped("assets/templates"), shipped("examples")].concat() {
        let doc = open(&path);
        // Some examples need a file the user gives.
        let Ok(plan) = compiled(&specs, &doc, Ask::default()) else {
            continue;
        };
        compiled_ok += 1;
        assert!(crops(&plan).iter().all(String::is_empty), "{path}");
    }
    assert!(compiled_ok >= 100, "only {compiled_ok} graphs compiled");
}

#[test]
fn a_crop_the_graph_sets_is_left_alone() {
    let specs = Specs::load(None);
    let path = "assets/templates/flux-dev.graft";
    let mut doc = open(path);
    set(&mut doc, "n_latent:preset", json!("1920x1080"));
    set(&mut doc, "n_decode:crop_to", json!("1600x900"));
    let plan = compiled(&specs, &doc, Ask::default()).unwrap();
    assert_eq!(text(node(&plan, "n_latent"), "preset"), "1920x1080");
    assert_eq!(crops(&plan), ["1600x900"]);
    // An interface size input asks anew: the crop was for another size.
    let inputs = [("size", json!("1080x1920"))];
    let plan = compiled(
        &specs,
        &doc,
        Ask {
            inputs: &inputs,
            ..Ask::default()
        },
    )
    .unwrap();
    assert_eq!(
        sizes(&plan, "n_latent", "n_decode"),
        (1088, 1920, "1080x1920".into())
    );
}

/// The size goes through what resizes the latent by a factor, into a flow body, and starts again at a
/// node that resizes to a size of its own.
#[test]
fn the_size_follows_the_latent() {
    let specs = Specs::load(None);
    let path = "assets/templates/flux-hires-fix.graft";
    let mut doc = open(path);
    set(&mut doc, "n_latent:width", json!(1000));
    let plan = compiled(&specs, &doc, Ask::default()).unwrap();
    assert_eq!(
        sizes(&plan, "n_latent", "n_decode"),
        (1008, 768, "1000x768".into())
    );
    set(&mut doc, "n_up:mode", json!("to_size"));
    set(&mut doc, "n_up:width", json!(1920));
    set(&mut doc, "n_up:height", json!(1080));
    let plan = compiled(&specs, &doc, Ask::default()).unwrap();
    assert_eq!(
        sizes(&plan, "n_up", "n_decode"),
        (1920, 1088, "1920x1080".into())
    );
    assert_eq!(
        int(node(&plan, "n_latent"), "width"),
        1008,
        "the first pass"
    );

    let path = "examples/retry-single-face.graft";
    let mut doc = open(path);
    set(&mut doc, "n_latent:preset", json!("custom"));
    set(&mut doc, "n_latent:width", json!(1020));
    let plan = compiled(&specs, &doc, Ask::default()).unwrap();
    assert_eq!(int(node(&plan, "n_latent"), "width"), 1024);
    assert_eq!(crops(&plan), ["1020x1024"]);
}

/// A chained video decoder cannot crop (the next clip continues from its frames): the node is left as
/// it is and says itself which sizes it takes.
#[test]
fn a_node_no_decoder_crops_for_keeps_its_size() {
    let specs = Specs::load(None);
    let path = "assets/templates/wan22-s2v-speech-to-video.graft";
    let mut doc = open(path);
    set(&mut doc, "n_s2v:width", json!(1920));
    set(&mut doc, "n_s2v:height", json!(1080));
    let plan = compiled(&specs, &doc, Ask::default()).unwrap();
    assert_eq!(int(node(&plan, "n_s2v"), "height"), 1080);
}

/// The sizes offered on a size preset are those the family is made for.
#[test]
fn a_family_is_offered_the_sizes_it_is_made_for() {
    let specs = Specs::load(None);
    let ty: NodeTypeRef = "graft.core@1.0/EmptyLatent".parse().unwrap();
    let spec = specs.spec(&ty).expect("EmptyLatent");
    let preset = graft_graph::size::size_preset(&spec).expect("a size preset");
    let large = ["1920x1080", "2560x1440", "3840x2160"];
    let mut got = BTreeMap::new();
    let archs = &spec
        .input_port(&PortName::new("arch"))
        .unwrap()
        .constraints
        .choices;
    for arch in archs {
        let value = json!(arch);
        let list = graft_graph::size::offered_sizes(&spec, preset, &specs, |p| {
            (p.name.as_str() == "arch").then_some(&value)
        })
        .unwrap_or_else(|| panic!("{arch} states no limit"));
        assert!(list.contains(&"1024x1024".to_owned()) && list.contains(&"custom".to_owned()));
        let sizes: Vec<&str> = large
            .into_iter()
            .filter(|s| list.iter().any(|l| l == s))
            .collect();
        for s in &sizes {
            let (w, h) = s.split_once('x').unwrap();
            assert!(
                list.contains(&format!("{h}x{w}")),
                "{arch}: {s} without its portrait form"
            );
        }
        got.insert(arch.as_str(), sizes.len());
    }
    println!("{got:#?}");
    for (arch, n) in [
        ("sdxl", 0),
        ("sd15", 0),
        ("qwen_image", 0),
        ("wan21", 0),
        ("wan22", 0),
        ("wan21.s2v", 0),
        ("flux1", 1),
        ("krea2", 1),
        ("anima", 1),
        ("moss", 2),
        ("qwen_image21", 2),
        ("zimage", 2),
        ("h3_image", 3),
    ] {
        assert_eq!(got[arch], n, "{arch}");
    }
    // A size that is already chosen stays in its list.
    let (arch, chosen) = (json!("sdxl"), json!("2560x1440"));
    let list = graft_graph::size::offered_sizes(&spec, preset, &specs, |p| match p.name.as_str() {
        "arch" => Some(&arch),
        "preset" => Some(&chosen),
        _ => None,
    });
    assert!(list.unwrap().contains(&"2560x1440".to_owned()));
}
