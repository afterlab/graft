//! "@name" in the compiler (`docs/contracts/core-api.md`, Assets): which files and words a prompt becomes, that the plan is
//! the one of the same graph wired by hand, and that nothing is left out without a message.

#[allow(dead_code)]
#[path = "../examples/support/mod.rs"]
mod support;

use graft_compile::*;
use graft_graph::{AssetReport, AssetSent, GraphDoc, Severity, SpecSource};
use graft_registry::NodeRegistry;
use graft_std::{BankSource, StdFolder};
use graft_types::asset_names::KnownNames;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use support::Models;

static REGISTRY: LazyLock<NodeRegistry> = LazyLock::new(|| {
    let builtin = vec![graft_std::std_manifest(), graft_std::flow_manifest()];
    NodeRegistry::load(builtin, &[repo("python/plugins")]).unwrap()
});

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

/// The folder of the wildcard banks.
fn banks() -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join("assets-banks")
}

/// The installed nodes, some with another declaration of how they take references.
#[derive(Default)]
struct Specs(BTreeMap<&'static str, Value>);

impl Specs {
    fn patched(&self, spec: Arc<NodeSpec>) -> Arc<NodeSpec> {
        match self.0.get(spec.id.as_str()) {
            Some(declared) => Arc::new(NodeSpec {
                references: Some(serde_json::from_value(declared.clone()).unwrap()),
                ..(*spec).clone()
            }),
            None => spec,
        }
    }
}

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        REGISTRY.spec(ty).map(|s| self.patched(s))
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        let all = SpecSource::versions(&*REGISTRY, plugin, name);
        all.into_iter().map(|s| self.patched(s)).collect()
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        REGISTRY.arch_parent(arch)
    }
    fn latent(&self, arch: &ArchId) -> Option<LatentSpec> {
        REGISTRY.latent(arch)
    }
    fn renamed(&self, plugin: &PluginName, name: &str) -> Option<String> {
        REGISTRY.renamed(plugin, name)
    }
}

// --- the library ---------------------------------------------------------------------------------------------------

/// A folder with a file for every asset in it.
struct Library {
    dir: PathBuf,
    assets: Vec<Asset>,
}

impl Drop for Library {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn sha(text: &str) -> Sha256 {
    use sha2::Digest;
    Sha256::new(format!("{:x}", sha2::Sha256::digest(text.as_bytes())))
}

/// (name, type, called, description, files): `face.png`, `voice.wav`, `dance.mp4` (with sound), `mute.mp4` (without),
/// `words.txt`.
type Card<'a> = (&'a str, &'a str, &'a str, &'a str, &'a [&'a str]);

const CARDS: &[Card] = &[
    (
        "mira",
        "character",
        "the woman",
        "a woman with short grey hair",
        &["face.png", "body.png", "side_view.png", "voice.wav"],
    ),
    ("tom", "character", "", "", &["face.png"]),
    (
        "harbour",
        "place",
        "the harbour",
        "a harbour [at night: rain|fog] (old)",
        &["wide.png"],
    ),
    ("kettle", "object", "", "a red kettle", &["front.png"]),
    ("intro", "text", "", "", &["words.txt"]),
    (
        "dance",
        "video",
        "the dance",
        "",
        &["dance.mp4", "mute.mp4"],
    ),
    ("speech", "sound", "", "", &["speech.wav"]),
    (
        "many",
        "object",
        "the lamp",
        "",
        &["a.png", "b.png", "c.png", "d.png", "e.png"],
    ),
    ("lena", "character", "the girl", "", &["face.png"]),
];

impl Library {
    fn new(test: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("assets-{test}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let assets = CARDS
            .iter()
            .enumerate()
            .map(|(i, card)| asset(&dir, i, card))
            .collect();
        Self { dir, assets }
    }

    fn lora(mut self, name: &str, family: &str) -> Self {
        let file = "mira-style.safetensors";
        let lora = AssetLora {
            sha256: Sha256::new(blake3::hash(file.as_bytes()).to_hex()),
            name: file.into(),
            family: family.into(),
            strength: 0.8,
            words: "m1ra".into(),
            source: None,
            extra: Default::default(),
        };
        let asset = self.assets.iter_mut().find(|a| a.name == name).unwrap();
        asset.versions[0].loras.push(lora);
        self
    }

    /// The table of a workflow that uses all of them.
    fn table(&self) -> Value {
        let entries = self
            .assets
            .iter()
            .map(|a| (a.name.clone(), json!(a.binding(1))));
        Value::Object(entries.collect())
    }

    fn path(&self, asset: &str, file: &str) -> String {
        self.dir
            .join(asset)
            .join(file)
            .to_string_lossy()
            .into_owned()
    }
}

fn asset(dir: &Path, i: usize, (name, kind, called, description, files): &Card) -> Asset {
    std::fs::create_dir_all(dir.join(name)).unwrap();
    let file = |f: &&str| {
        let content = if f.ends_with(".txt") {
            "Rain on (the) window.\n".to_owned()
        } else {
            format!("{name}/{f}")
        };
        std::fs::write(dir.join(name).join(f), &content).unwrap();
        let (label, ending) = f.split_once('.').unwrap();
        let kind = match ending {
            "png" => "picture",
            "mp4" => "video",
            "wav" => "sound",
            _ => "text",
        };
        let has_sound = (kind == "video").then_some(label != "mute");
        json!({"label": label, "kind": kind, "sha256": sha(&content), "bytes": 1, "mime": "x/y", "name": f, "has_sound": has_sound})
    };
    let files: Vec<Value> = files.iter().map(file).collect();
    serde_json::from_value(json!({
        "format": "graft.asset", "version": 1, "id": format!("as_{:032x}", i + 1), "rev": 1, "name": name, "kind": kind,
        "made": "", "changed": "", "current": 1,
        "versions": [{"n": 1, "made": "", "called": called, "description": description, "files": files}]
    }))
    .unwrap()
}

impl AssetSource for Library {
    fn get(&self, id: &AssetId) -> Option<Asset> {
        self.assets.iter().find(|a| a.id == *id).cloned()
    }
    fn state(&self, file: &AssetFile) -> FileState {
        let owner = self.assets.iter().find(|a| {
            a.versions
                .iter()
                .any(|v| v.files.iter().any(|f| f.sha256 == file.sha256))
        });
        let id = owner.unwrap().id.to_string();
        let i = CARDS.len()
            - (1..=CARDS.len())
                .rev()
                .position(|i| id == format!("as_{i:032x}"))
                .unwrap();
        let path = self.dir.join(CARDS[i - 1].0).join(&file.name);
        match std::fs::read_to_string(&path) {
            Ok(text) if sha(&text) == file.sha256 => FileState::Ready { path },
            Ok(_) => FileState::Changed { path },
            Err(_) => FileState::Gone { path },
        }
    }
    fn names(&self) -> Arc<KnownNames> {
        let labels = |a: &Asset| -> Vec<String> {
            a.versions[0]
                .files
                .iter()
                .map(|f| f.label.clone())
                .collect()
        };
        Arc::new(KnownNames::new(
            self.assets.iter().map(|a| (a.name.clone(), labels(a))),
        ))
    }
}

// --- a run ---------------------------------------------------------------------------------------------------------

struct Got {
    plan: Result<Plan, String>,
    report: AssetReport,
    /// The codes and messages of everything that was said.
    said: Vec<(Severity, String, String)>,
}

/// A shipped workflow with other nodes; a node that is `null` is taken out.
fn workflow(path: &str, change: Value) -> Value {
    let text = std::fs::read_to_string(repo(path)).unwrap();
    let mut doc: Value = serde_json::from_str(&text).unwrap();
    for (id, node) in change.as_object().unwrap() {
        if node.is_null() {
            doc["nodes"].as_object_mut().unwrap().remove(id);
        } else if node.get("type").is_some() {
            doc["nodes"][id] = node.clone();
        } else {
            for (port, value) in node.as_object().unwrap() {
                doc["nodes"][id]["inputs"][port] = value.clone();
            }
        }
    }
    for node in doc["nodes"].as_object_mut().unwrap().values_mut() {
        if let Some(seed) = node["inputs"]
            .get_mut("seed")
            .filter(|s| s["value"].is_object())
        {
            *seed = json!({"value": {"mode": "fixed", "value": 7}});
        }
    }
    doc["interface"] = json!({"inputs": [], "outputs": []});
    doc["layout"] = json!({});
    doc
}

fn run_with(specs: &Specs, library: &dyn AssetSource, doc: &Value) -> Got {
    let doc = GraphDoc::load(&doc.to_string()).unwrap();
    let same = |p: &PluginName| (p.clone(), format!("code of {p}"));
    let environments = REGISTRY.plugins().filter_map(|p| {
        Some((
            p.manifest.name.clone(),
            p.manifest.environment.as_ref()?.group.clone(),
        ))
    });
    let opts = CompileOptions {
        targets: Targets::AllOutputs,
        inputs: BTreeMap::new(),
        set: Vec::new(),
        seeds: &JsonSeedState::in_memory(),
        run_index: 0,
        models: &Models,
        files: &InputDir::new(repo("examples")),
        folder: &StdFolder::new(BankSource::new(vec![banks()]).with_document(&doc.banks)),
        impl_hashes: &REGISTRY.plugins().map(|p| same(&p.manifest.name)).collect(),
        environments: &environments.collect(),
    };
    let (plan, report) = compile_with(&doc, specs, &opts, library);
    let list = match &plan {
        Ok(p) => p.diagnostics.0.clone(),
        Err(d) => d.0.clone(),
    };
    let said = list
        .into_iter()
        .map(|d| (d.severity, d.code, d.message))
        .collect();
    let plan = plan.map_err(|d| {
        d.0.iter()
            .map(|d| format!("{}: {}", d.code, d.message))
            .collect::<Vec<_>>()
            .join("\n")
    });
    Got { plan, report, said }
}

fn run(library: &Library, mut doc: Value) -> Got {
    doc["assets"] = library.table();
    run_with(&Specs::default(), library, &doc)
}

impl Got {
    fn plan(&self) -> &Plan {
        self.plan.as_ref().unwrap_or_else(|e| panic!("{e}"))
    }
    fn node(&self, id: &str) -> &PlanNode {
        self.plan()
            .nodes
            .iter()
            .find(|n| n.path.0 == id)
            .unwrap_or_else(|| panic!("no {id}"))
    }
    fn text(&self, id: &str) -> String {
        match &self.node(id).inputs[&PortName::new("text")] {
            PlanInput::Const(ConstValue::String(s)) => s.clone(),
            other => panic!("{other:?}"),
        }
    }
    /// The keys of all nodes, whatever the nodes are called.
    fn keys(&self) -> Vec<String> {
        let keys = self
            .plan()
            .nodes
            .iter()
            .map(|n| format!("{} {:?}", n.ty, n.key));
        let mut keys: Vec<String> = keys.collect();
        keys.sort();
        keys.dedup();
        keys
    }
    /// The files of the numbered references, as the report has them.
    fn files(&self) -> Vec<String> {
        let all = self.report.prompts[0].references.iter();
        all.map(|r| {
            let file = r
                .name
                .as_ref()
                .map(|n| format!("{n}.{}", r.label.as_deref().unwrap()));
            format!(
                "{}={}",
                r.sent_as.as_deref().unwrap_or("-"),
                file.unwrap_or_else(|| "wired".into())
            )
        })
        .collect()
    }
    fn says(&self, code: &str) -> String {
        let found: Vec<&str> = self
            .said
            .iter()
            .filter(|(_, c, _)| c == code)
            .map(|(_, _, m)| m.as_str())
            .collect();
        assert!(!found.is_empty(), "nothing with {code}: {:?}", self.said);
        found.join("\n")
    }
    fn stops(&self, code: &str) -> String {
        assert!(self.plan.is_err(), "it runs: {:?}", self.said);
        let errors: Vec<_> = self
            .said
            .iter()
            .filter(|(s, ..)| *s == Severity::Error)
            .collect();
        assert!(errors.iter().all(|(_, c, _)| c == code), "{errors:?}");
        self.says(code)
    }
}

fn value(v: impl Into<Value>) -> Value {
    json!({"value": v.into()})
}

fn from(link: &str) -> Value {
    json!({"from": link})
}

fn load(kind: &str, path: &str) -> Value {
    let ty = match kind {
        "image" => "graft.core@1.1/LoadImage",
        "video" => "graft.media@1.1/LoadVideoClip",
        _ => "graft.media@1.0/LoadAudioClip",
    };
    json!({"type": ty, "inputs": {"file": {"value": {"path": path}}}})
}

/// MiniMax H3 with references, nothing wired to it.
fn h3(text: &str, change: Value) -> Value {
    let mut all = json!({"n_image": null, "n_speech": null, "n_r1": null, "n_r2": null, "n_pos": {"text": value(text), "references": value(Value::Null)}});
    let more = change.as_object().unwrap().clone();
    all.as_object_mut().unwrap().extend(more);
    let mut doc = workflow("assets/templates/h3-reference-to-video.graft", all);
    let inputs = doc["nodes"]["n_pos"]["inputs"].as_object_mut().unwrap();
    if inputs
        .get("references")
        .is_some_and(|v| v.get("from").is_none())
    {
        inputs.remove("references");
    }
    doc
}

fn h3_ref(before: Option<&str>, kind: &str, link: &str) -> Value {
    let mut node =
        json!({"type": "graft.core@1.0/MiniMaxH3Reference", "inputs": {kind: from(link)}});
    if let Some(before) = before {
        node["inputs"]["references"] = from(before);
    }
    node
}

/// Qwen-Image-Edit, with no picture on its encoders.
fn qwen(text: &str, change: Value) -> Value {
    let mut all = json!({"n_img1": load("image", "input/fox.jpg"), "n_pos": {"text": value(text)}});
    all.as_object_mut()
        .unwrap()
        .extend(change.as_object().unwrap().clone());
    let mut doc = workflow("assets/templates/qwen-image-edit.graft", all);
    for id in ["n_pos", "n_neg"] {
        let inputs = doc["nodes"][id]["inputs"].as_object_mut().unwrap();
        if inputs["image_1"] == from("n_img1:image") {
            inputs.remove("image_1");
        }
    }
    doc
}

/// Z-Image, which reads words only.
fn words(text: &str, change: Value) -> Value {
    let mut all = json!({"n_load": load("image", "input/fox.jpg"), "n_pos": {"text": value(text)}});
    all.as_object_mut()
        .unwrap()
        .extend(change.as_object().unwrap().clone());
    workflow("assets/templates/zimage-img2img.graft", all)
}

// --- the plan is the one of the graph wired by hand ----------------------------------------------------------------

const MIRA: &str = "<Subject 1> is the woman shown in <Picture 1> (face), <Picture 2> (body) and <Picture 3> (side view), with the voice of <Audio 1>.\n";

fn mira_by_hand(l: &Library, text: &str) -> Value {
    h3(
        text,
        json!({
            "a": load("image", &l.path("mira", "face.png")),
            "b": load("image", &l.path("mira", "body.png")),
            "c": load("image", &l.path("mira", "side_view.png")),
            "d": load("sound", &l.path("mira", "voice.wav")),
            "ra": h3_ref(None, "image", "a:image"),
            "rb": h3_ref(Some("ra:references"), "image", "b:image"),
            "rc": h3_ref(Some("rb:references"), "image", "c:image"),
            "rd": h3_ref(Some("rc:references"), "audio", "d:audio"),
            "n_pos": {"references": from("rd:references"), "text": value(text)}
        }),
    )
}

/// The owner's case: a character in a prompt of MiniMax H3, by name and by Asset node.
#[test]
fn a_character_in_h3_is_the_graph_wired_by_hand() {
    let l = Library::new("h3");
    let named = run(
        &l,
        h3("@mira walks in the rain. @mira.face looks up.", json!({})),
    );
    let sent = format!("{MIRA}<Subject 1> walks in the rain. <Picture 1> looks up.");
    assert_eq!(named.text("n_pos"), sent);
    assert_eq!(
        named.files(),
        [
            "<Picture 1>=mira.face",
            "<Picture 2>=mira.body",
            "<Picture 3>=mira.side_view",
            "<Audio 1>=mira.voice"
        ]
    );
    let by_hand = run(&l, mira_by_hand(&l, &sent));
    assert_eq!(named.keys(), by_hand.keys());

    // The Asset node into the socket for a whole asset, with and without the name.
    let node = json!({"type": "graft.std@1.0/Asset", "inputs": {"asset": value("mira")}});
    let whole = |text: &str| {
        let socket = json!({"type": "graft.core@1.0/MiniMaxH3AssetReference", "inputs": {"asset": from("m:asset")}});
        h3(
            text,
            json!({"m": node.clone(), "r": socket, "n_pos": {"references": from("r:references"), "text": value(text)}}),
        )
    };
    assert_eq!(run(&l, whole(&sent)).keys(), by_hand.keys());
    let both = run(&l, whole("@mira walks in the rain. @mira.face looks up."));
    assert_eq!(both.keys(), by_hand.keys());
    assert_eq!(both.report.nodes.len(), 1);
    assert!(both.report.prompts[0].references.iter().all(|r| r.wired));

    // One file of the node, wired as any picture is; the rest follows from the name.
    let face = h3_ref(None, "image", "m:picture");
    let part = h3(
        "@mira walks in the rain. @mira.face looks up.",
        json!({"m": node, "r": face, "n_pos": {"references": from("r:references"), "text": value("@mira walks in the rain. @mira.face looks up.")}}),
    );
    assert_eq!(run(&l, part).keys(), by_hand.keys());
}

#[test]
fn qwen_image_edit_gets_pictures_on_both_encoders() {
    let l = Library::new("qwen");
    let got = run(&l, qwen("@tom holds @kettle, @tom smiles", json!({})));
    let sent = "the person from Picture 1 holds the object from Picture 2, the person smiles";
    assert_eq!(got.text("n_pos"), sent);
    let hand = json!({
        "a": load("image", &l.path("tom", "face.png")),
        "b": load("image", &l.path("kettle", "front.png")),
        "n_pos": {"image_1": from("a:image"), "image_2": from("b:image"), "text": value(sent)},
        "n_neg": {"image_1": from("a:image"), "image_2": from("b:image")}
    });
    assert_eq!(got.keys(), run(&l, qwen(sent, hand)).keys());

    // A picture wired to both keeps its number; the negative gets the new one too.
    let wired = json!({"w": load("image", "input/fox.jpg"), "n_pos": {"image_2": from("w:image"), "text": value("@tom beside Picture 1")}, "n_neg": {"image_2": from("w:image")}});
    let got = run(&l, qwen("", wired));
    assert_eq!(
        got.text("n_pos"),
        "the person from Picture 2 beside Picture 1"
    );
    assert_eq!(got.files(), ["Picture 1=wired", "Picture 2=tom.face"]);
    let (pos, neg) = (got.node("n_pos"), got.node("n_neg"));
    assert_eq!(
        pos.inputs[&PortName::new("image_3")],
        neg.inputs[&PortName::new("image_3")]
    );
    // Wired to the last socket: it moves, so that there is room behind it.
    let wired = json!({"w": load("image", "input/fox.jpg"), "n_pos": {"image_3": from("w:image"), "text": value("@tom beside Picture 1")}});
    let got = run(&l, qwen("", wired));
    assert_eq!(
        got.text("n_pos"),
        "the person from Picture 2 beside Picture 1"
    );
}

/// References that are nodes behind the encoder (declared here as the FLUX.2 pack will).
#[test]
fn references_behind_the_encoder() {
    let l = Library::new("after");
    let declared = json!({"shape": "after", "node": "graft.core/ReferenceLatent", "latent": "latent", "words": {"picture": "image {n}"}});
    let specs = Specs(BTreeMap::from([("TextEncodeFlux2", declared)]));
    let file = "examples/flux2-klein-edit.graft";
    let text = std::fs::read_to_string(repo(file)).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    let nodes = doc["nodes"].as_object().unwrap();
    let (encoder, sampler) = ("n_pos".to_owned(), "n_sample".to_owned());
    // Behind the one that is wired.
    let mut one = workflow(
        file,
        json!({encoder.clone(): {"text": value("@tom like image 1")}}),
    );
    one["assets"] = l.table();
    let got = run_with(&specs, &l, &one);
    assert_eq!(got.text(&encoder), "the person from image 3 like image 1");
    let vae = nodes
        .iter()
        .find(|(_, n)| n["type"].as_str().unwrap().ends_with("/LoadVAE"))
        .unwrap()
        .0;
    let hand = json!({
        encoder.clone(): {"text": value("the person from image 3 like image 1")},
        "a": load("image", &l.path("tom", "face.png")),
        "e": {"type": "graft.core@1.0/VAEEncode", "inputs": {"vae": from(&format!("{vae}:vae")), "image": from("a:image")}},
        "f": {"type": "graft.core@1.0/ReferenceLatent", "inputs": {"conditioning": from("n_r2:conditioning"), "latent": from("e:latent")}},
        sampler.clone(): {"positive": from("f:conditioning")}
    });
    let hand = run_with(&specs, &l, &workflow(file, hand));
    let new: Vec<String> = got
        .keys()
        .into_iter()
        .filter(|k| !hand.keys().contains(k))
        .collect();
    assert!(new.is_empty(), "{new:?}");

    // Two VAEs of the family: nobody can tell which one reads the picture.
    let ty = &nodes[vae]["type"];
    let mut two = one.clone();
    two["nodes"]["v2"] = json!({"type": ty, "inputs": nodes[vae]["inputs"].clone()});
    two["nodes"]["v2"]["inputs"]["vae"]["value"]["name"] = json!("other.safetensors");
    two["nodes"]["e2"] = json!({"type": "graft.core@1.0/VAEEncode", "inputs": {"vae": from("v2:vae"), "image": from("l2:image")}});
    two["nodes"]["l2"] = load("image", "input/fox.jpg");
    two["nodes"]["d2"] = json!({"type": "graft.core@1.0/VAEDecode", "inputs": {"vae": from("v2:vae"), "latent": from("e2:latent")}});
    two["nodes"]["s2"] =
        json!({"type": "graft.core@1.0/SaveImage", "inputs": {"images": from("d2:image")}});
    assert!(
        run_with(&specs, &l, &two)
            .stops("asset.no_references")
            .contains("more than one VAE")
    );
}

// --- limits (5.3) --------------------------------------------------------------------------------------------------

#[test]
fn a_model_with_too_little_room_stops_or_says_what_it_gets() {
    let l = Library::new("limits");
    // Every whole asset gets one file in turn, in the order of the text.
    let got = run(&l, qwen("@many beside @tom", json!({})));
    assert_eq!(
        got.files(),
        ["Picture 1=many.a", "Picture 2=many.b", "Picture 3=tom.face"]
    );
    assert_eq!(
        got.text("n_pos"),
        "the lamp from Picture 1 and Picture 2 beside the person from Picture 3"
    );
    assert_eq!(
        got.says("asset.too_many"),
        "@many: 2 of 5 pictures. Qwen-Image-Edit takes 3 pictures"
    );
    // A file that is named itself goes first.
    let got = run(&l, qwen("@many and @many.e", json!({})));
    assert_eq!(
        got.files(),
        ["Picture 1=many.a", "Picture 2=many.b", "Picture 3=many.e"]
    );
    // An asset with no file at all, a named file without room, a wired one that takes the room.
    let four =
        run(&l, qwen("@mira, @tom, @harbour and @kettle", json!({}))).stops("asset.too_many");
    assert!(
        four.starts_with(
            "Qwen-Image-Edit takes 3 pictures. @mira, @tom, @harbour and @kettle need 4."
        ),
        "{four}"
    );
    let named = run(&l, qwen("@many.a @many.b @many.c @many.d", json!({}))).stops("asset.too_many");
    assert!(named.contains("@many needs 4"), "{named}");
    let w = json!({"w": load("image", "input/fox.jpg"), "n_pos": {"image_1": from("w:image"), "image_2": from("w:image"), "text": value("@tom and @kettle")}});
    let wired = run(&l, qwen("", w)).stops("asset.too_many");
    assert!(
        wired.contains("@tom and @kettle and the 2 files wired to it need 4"),
        "{wired}"
    );
}

#[test]
fn a_kind_the_model_does_not_take_is_said() {
    let l = Library::new("kinds");
    let got = run(&l, qwen("@mira smiles", json!({})));
    assert_eq!(got.files().len(), 3);
    assert_eq!(
        got.says("asset.kind_left_out"),
        "@mira: voice stays out, Qwen-Image-Edit takes pictures only"
    );
    // None of its files: the description, or the run stops.
    assert!(
        run(&l, qwen("@speech in a room", json!({})))
            .stops("asset.no_references")
            .contains("takes none of the files of @speech")
    );
    // A sound is never alone on MiniMax H3.
    for text in ["@speech", "@mira.voice says hello"] {
        assert!(
            run(&l, h3(text, json!({})))
                .stops("asset.no_references")
                .contains("only together with a picture or a video")
        );
    }
    let got = run(&l, h3("@tom says: @speech", json!({})));
    assert_eq!(
        got.text("n_pos"),
        "the person from <Picture 1> says: <Audio 1>"
    );
}

/// A video with sound takes the number of a sound before the next one; one whose sound is not known leaves it open.
#[test]
fn the_sound_of_a_video_is_counted() {
    let l = Library::new("sound");
    let got = run(
        &l,
        h3(
            "@tom moves as in @dance.dance and @dance.mute, says @speech",
            json!({}),
        ),
    );
    assert_eq!(
        got.text("n_pos"),
        "the person from <Picture 1> moves as in <Video 1> and <Video 2>, says <Audio 2>"
    );
    let wired = |inputs: Value| {
        let mut r = h3_ref(None, "video", "v:video");
        r["inputs"]
            .as_object_mut()
            .unwrap()
            .extend(inputs.as_object().unwrap().clone());
        let text = "@tom says @speech";
        h3(
            text,
            json!({"v": load("video", "input/pan.mp4"), "r": r, "n_pos": {"references": from("r:references"), "text": value(text)}}),
        )
    };
    assert!(
        run(&l, wired(json!({})))
            .stops("asset.sound_unknown")
            .contains("Turn Video sound off")
    );
    let off = run(&l, wired(json!({"video_sound": value(false)})));
    assert_eq!(
        off.text("n_pos"),
        "the person from <Picture 1> says <Audio 1>"
    );
}

#[test]
fn one_asset_twice_or_wired_is_sent_once() {
    let l = Library::new("once");
    let node = json!({"type": "graft.std@1.0/Asset", "inputs": {"asset": value("tom")}});
    let doc = qwen(
        "",
        json!({"m": node, "n_pos": {"image_1": from("m:picture"), "text": value("@tom beside @tom, @Tom.face")}}),
    );
    let got = run(&l, doc);
    assert_eq!(
        got.text("n_pos"),
        "the person from Picture 1 beside the person, Picture 1"
    );
    assert_eq!(got.files(), ["Picture 1=tom.face"]);
}

// --- the rest of the prompt (5.4) ----------------------------------------------------------------------------------

#[test]
fn text_assets_work_with_every_model() {
    let l = Library::new("text");
    for doc in [
        words("A room. @intro", json!({})),
        qwen("A room. @intro", json!({})),
    ] {
        assert_eq!(run(&l, doc).text("n_pos"), "A room. Rain on (the) window.");
    }
    // With MiniMax H3 the references are still missing, and that is said as always.
    assert!(
        run(&l, h3("@intro", json!({})))
            .stops("input.required")
            .contains("references needs a value")
    );
}

#[test]
fn a_model_without_references_gets_the_description() {
    let l = Library::new("description");
    let got = run(
        &l,
        words("@mira walks, @mira.face turns, @mira stops", json!({})),
    );
    assert_eq!(
        got.text("n_pos"),
        "a woman with short grey hair walks, the woman turns, the woman stops"
    );
    assert_eq!(
        got.says("asset.no_references"),
        "Z-Image reads words only: the description of @mira is used"
    );
    assert_eq!(got.report.prompts[0].names[0].sent, AssetSent::Description);
    let stop = run(&l, words("@tom walks", json!({}))).stops("asset.no_references");
    assert_eq!(
        stop,
        "Z-Image reads words only, and @tom has no description. Add one in Assets, or write it as plain words"
    );
    // The plain encoder of MiniMax H3 names the one with references.
    let plain = json!({"type": "graft.core@1.0/TextEncodeMiniMaxH3", "inputs": {"clip": from("n_te:clip"), "text": value("@tom walks")}});
    let stop = run(&l, h3("", json!({"n_pos": plain, "n_neg": null}))).stops("asset.no_references");
    assert!(
        stop.contains("use Text encode with references (MiniMax H3 Ref2VA) for its files"),
        "{stop}"
    );
}

#[test]
fn weights_and_schedules_hold_the_name() {
    let l = Library::new("weights");
    let sdxl = |text: &str| {
        workflow(
            "assets/templates/sdxl-text-to-image.graft",
            json!({"n_pos": {"text": value(text)}}),
        )
    };
    let got = run(&l, sdxl("(@kettle:1.2), [@mira:@harbour:0.5]"));
    assert_eq!(
        got.text("n_pos"),
        r"(a red kettle:1.2), [a woman with short grey hair:a harbour \[at night\: rain\|fog\] \(old\):0.5]"
    );
    let got = run(&l, sdxl("@harbour"));
    assert_eq!(
        got.text("n_pos"),
        r"a harbour \[at night\: rain\|fog\] (old)"
    );
    let got = run(&l, qwen("[@tom:@kettle:0.5]", json!({})));
    assert_eq!(
        got.text("n_pos"),
        "[the person from Picture 1:the object from Picture 2:0.5]"
    );
    // The files hold for the whole run, and the report says so.
    let whole = |text: &str| -> Vec<bool> {
        let got = run(&l, qwen(text, json!({})));
        let names = got.report.prompts[0].names.iter();
        names.map(|n| n.whole_run).collect()
    };
    assert_eq!(whole("[@tom:@kettle:0.5]"), [true, true]);
    assert_eq!(whole("(a [@tom|(b:1.1)]:1.2) @kettle"), [true, false]);
    assert_eq!(whole(r"[(@tom:1.2)] \[@kettle:x]"), [false, false]);
}

#[test]
fn only_the_name_a_wildcard_draws_is_sent() {
    let l = Library::new("wildcard");
    let draw = json!({"type": "graft.std@1.0/Wildcard", "inputs": {"text": value("{@tom|@kettle} in a room"), "seed": value(json!({"mode": "fixed", "value": 3}))}});
    let got = run(
        &l,
        qwen("", json!({"w": draw, "n_pos": {"text": from("w:text")}})),
    );
    let p = &got.report.prompts[0];
    assert_eq!((got.files().len(), p.names.len()), (1, 2));
    assert!(p.names.iter().all(|n| n.one_of));
    assert_eq!(p.names[1].sent, AssetSent::Nothing);
    assert_eq!(p.written_in[0].1.to_string(), "w:text");

    // A bank that writes a name: it is an asset when the workflow has it, else it stays text and that is said.
    let draw =
        json!({"type": "graft.std@1.0/Wildcard", "inputs": {"text": value("__heroes__ walks")}});
    let mut doc = qwen("", json!({"w": draw, "n_pos": {"text": from("w:text")}}));
    std::fs::create_dir_all(banks()).unwrap();
    std::fs::write(banks().join("heroes.txt"), "@tom\n").unwrap();
    let got = run(&l, doc.clone());
    assert_eq!(got.text("n_pos"), "the person from Picture 1 walks");
    doc["assets"] = json!({});
    let got = run_with(&Specs::default(), &l, &doc);
    assert_eq!(got.text("n_pos"), "@tom walks");
    assert_eq!(
        got.says("asset.unbound"),
        "The bank heroes wrote @tom, which this workflow does not use yet. Add it"
    );
}

#[test]
fn names_come_through_wires_and_prompt_loras() {
    let l = Library::new("wires");
    let concat = json!({"type": "graft.std@1.0/StringConcat", "inputs": {"parts.0": value("@tom"), "parts.1": value(" waves")}});
    let got = run(
        &l,
        qwen("", json!({"t": concat, "n_pos": {"text": from("t:text")}})),
    );
    assert_eq!(got.text("n_pos"), "the person from Picture 1 waves");
    let loras = json!({"type": "graft.core@1.0/PromptLoras", "inputs": {"model": from("n_model:model"), "text": value("@tom waves")}});
    let got = run(
        &l,
        qwen(
            "",
            json!({"p": loras, "n_pos": {"text": from("p:text")}, "n_base": {"model": from("p:model")}}),
        ),
    );
    assert_eq!(got.text("p"), "the person from Picture 1 waves");
    assert_eq!(got.files(), ["Picture 1=tom.face"]);
    assert!(
        got.node("n_pos")
            .inputs
            .contains_key(&PortName::new("image_1"))
    );
}

#[test]
fn quotes_marks_and_words_without_a_name() {
    let l = Library::new("quotes");
    let got = run(
        &l,
        qwen(
            r#"@tom says "Hi @mira!", \@tom, @nobody, ann@tom.example"#,
            json!({}),
        ),
    );
    assert_eq!(
        got.text("n_pos"),
        r#"the person from Picture 1 says "Hi Mira!", @tom, @nobody, ann@tom.example"#
    );
    assert_eq!(got.files(), ["Picture 1=tom.face"]);
    // A speech node says the name.
    let text = std::fs::read_to_string(repo("assets/templates/kokoro-speech.graft")).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    let speak = doc["nodes"]
        .as_object()
        .unwrap()
        .iter()
        .find(|(_, n)| n["type"].as_str().unwrap().ends_with("/KokoroSpeak"))
        .unwrap()
        .0;
    let got = run(
        &l,
        workflow(
            "assets/templates/kokoro-speech.graft",
            json!({speak.clone(): {"text": value("Hello @side_mira and @mira")}}),
        ),
    );
    assert_eq!(got.text(speak), "Hello @side_mira and Mira");
    assert_eq!(got.report.prompts[0].names[0].sent, AssetSent::Name);
    // A system prompt and a structured text have no names.
    let llm = REGISTRY
        .latest_nodes()
        .find(|(_, s)| s.id == "LLMGenerate")
        .unwrap()
        .1;
    assert!(
        llm.takes_names(&PortName::new("prompt")) && !llm.takes_names(&PortName::new("system"))
    );
}

// --- what cannot be used --------------------------------------------------------------------------------------------

#[test]
fn an_asset_that_is_not_here_stops_the_run() {
    let l = Library::new("missing");
    let mut doc = qwen("@tom", json!({}));
    doc["assets"] = l.table();
    assert!(
        run_with(&Specs::default(), &NoAssets, &doc)
            .stops("asset.missing")
            .starts_with("@tom is not on this PC.")
    );
    // Unless the workflow brings it along.
    let mut brought = doc.clone();
    brought["assets"]["tom"]["files"][0]["path"] = json!(l.path("tom", "face.png"));
    brought["assets"]["tom"]["called"] = json!("the man");
    let got = run_with(&Specs::default(), &NoAssets, &brought);
    assert_eq!(got.text("n_pos"), "the man from Picture 1");
    assert!(got.report.prompts[0].names[0].asset.from_workflow);
    assert_eq!(
        got.node("n_pos").key.is_some(),
        run(&l, doc.clone()).node("n_pos").key.is_some()
    );

    std::fs::write(l.path("tom", "face.png"), "other").unwrap();
    assert!(
        run(&l, doc.clone())
            .stops("asset.changed")
            .contains("face.png")
    );
    std::fs::remove_file(l.path("tom", "face.png")).unwrap();
    assert!(run(&l, doc).stops("asset.file_gone").contains("face.png"));
    let node = json!({"type": "graft.std@1.0/Asset", "inputs": {"asset": value("kettle"), "sound": value("")}});
    let wrong = h3(
        "a kettle",
        json!({"m": node, "r": h3_ref(None, "audio", "m:sound"), "n_pos": {"references": from("r:references")}}),
    );
    assert!(
        run(&l, wrong)
            .stops("asset.file_gone")
            .contains("@kettle has no sound; it has front")
    );
}

#[test]
fn an_earlier_version_keeps_its_files_and_a_new_name_is_told() {
    let mut l = Library::new("versions");
    let doc = {
        let mut doc = qwen("@tom", json!({}));
        doc["assets"] = l.table();
        doc
    };
    let before = run_with(&Specs::default(), &l, &doc).keys();
    let tom = l.assets.iter_mut().find(|a| a.name == "tom").unwrap();
    let mut next = tom.versions[0].clone();
    (next.n, next.called) = (2, "the giant".into());
    tom.versions.push(next);
    (tom.current, tom.name) = (2, "thomas".into());
    let got = run_with(&Specs::default(), &l, &doc);
    assert_eq!(got.keys(), before);
    let asset = &got.report.prompts[0].names[0].asset;
    assert_eq!(
        (asset.newer, asset.now_called.as_deref()),
        (Some(2), Some("thomas"))
    );
}

// --- LoRAs of an asset (4.6) ---------------------------------------------------------------------------------------

#[test]
fn the_lora_of_an_asset_is_load_lora_wired_by_hand() {
    let l = Library::new("lora").lora("lena", "qwen_image");
    let got = run(&l, qwen("@lena waves, @lena", json!({})));
    let sent = "m1ra, the girl from Picture 1 waves, the girl";
    assert_eq!(got.text("n_pos"), sent);
    let file = json!({"name": "mira-style.safetensors", "kind": "lora"});
    let lora = json!({"type": "graft.core@1.1/LoadLoRA", "inputs": {"model": from("n_model:model"), "lora": value(file), "strength_model": value(0.8)}});
    let hand = |strength: f64| {
        let mut lora = lora.clone();
        lora["inputs"]["strength_model"] = value(strength);
        json!({
            "lo": lora, "a": load("image", &l.path("lena", "face.png")),
            "n_base": {"model": from("lo:model")},
            "n_pos": {"image_1": from("a:image"), "text": value(sent)}, "n_neg": {"image_1": from("a:image")}
        })
    };
    assert_eq!(got.keys(), run(&l, qwen(sent, hand(0.8))).keys());
    // The same LoRA is loaded already: the wired one counts.
    let wired = json!({"lo": hand(0.5)["lo"].clone(), "n_base": {"model": from("lo:model")}, "n_pos": {"text": value("@lena waves, @lena")}});
    let got = run(&l, qwen("", wired));
    assert_eq!(got.keys(), run(&l, qwen(sent, hand(0.5))).keys());
    let used = &got.report.prompts[0].names[0].asset.loras[0];
    assert!(used.used && used.wired);
    // One file of the asset does not bring it.
    let got = run(&l, qwen("@lena.face", json!({})));
    assert!(
        got.plan()
            .nodes
            .iter()
            .all(|n| !n.ty.to_string().ends_with("/LoadLoRA"))
    );
}

#[test]
fn a_lora_that_does_not_fit_is_said() {
    let l = Library::new("lora-family")
        .lora("lena", "sdxl")
        .lora("mira", "zimage");
    let got = run(&l, qwen("@lena waves", json!({})));
    assert_eq!(got.text("n_pos"), "the girl from Picture 1 waves");
    assert_eq!(
        got.says("asset.lora"),
        "@lena: the LoRA mira-style.safetensors is not used. It was made for sdxl, and the model here is qwen_image"
    );
    // On a model that reads words only the LoRA is what stands for it, with or without a description.
    let got = run(&l, words("@mira waves", json!({})));
    assert_eq!(
        got.text("n_pos"),
        "m1ra, a woman with short grey hair waves"
    );
    let l = Library::new("lora-alone").lora("lena", "zimage");
    assert_eq!(
        run(&l, words("@lena waves", json!({}))).text("n_pos"),
        "m1ra, the girl waves"
    );
}

/// SDXL's LoRAs change the text encoder too: both prompts are read by the changed one.
#[test]
fn a_lora_for_sdxl_changes_the_text_encoder() {
    let l = Library::new("lora-sdxl").lora("lena", "sdxl");
    let doc = |change: Value| workflow("assets/templates/sdxl-text-to-image.graft", change);
    let got = run(&l, doc(json!({"n_pos": {"text": value("@lena waves")}})));
    let lora = json!({"type": "graft.core@1.1/LoadLoRA", "inputs": {"model": from("n_ckpt:model"), "clip": from("n_ckpt:clip"),
        "lora": value(json!({"name": "mira-style.safetensors", "kind": "lora"})), "strength_model": value(0.8), "strength_clip": value(0.8)}});
    let hand = json!({"lo": lora, "n_base": {"model": from("lo:model")}, "n_neg": {"clip": from("lo:clip")},
        "n_pos": {"clip": from("lo:clip"), "text": value("m1ra, the girl waves")}});
    assert_eq!(got.keys(), run(&l, doc(hand)).keys());
}

// --- every family that takes references (5.2) ------------------------------------------------------------------------

/// The files behind an input, however many nodes size, encode or collect them: `mira/face.png`.
fn files_in(plan: &Plan, v: &PlanInput) -> Vec<String> {
    let PlanInput::Link { node, .. } = v else {
        return Vec::new();
    };
    let n = &plan.nodes[*node];
    if let Some(PlanInput::Const(c)) = n.inputs.get(&PortName::new("file")) {
        // Printed, a path of Windows has two backslashes for each.
        let path = format!("{c:?}").replace('\\', "/").replace("//", "/");
        let end = path.split(".png").next().filter(|_| path.contains(".png"));
        let end = end.map(|p| (p, ".png")).or_else(|| {
            let p = path.split(".wav").next().filter(|_| path.contains(".wav"));
            p.map(|p| (p, ".wav"))
        });
        let Some((head, ext)) = end else {
            return vec!["another".into()];
        };
        let mut parts = head.rsplit('/');
        let (file, asset) = (parts.next().unwrap(), parts.next().unwrap());
        return vec![format!("{asset}/{file}{ext}")];
    }
    n.inputs
        .iter()
        .filter(|(p, _)| matches!(p.base(), "image" | "latent" | "items" | "audio"))
        .flat_map(|(_, v)| files_in(plan, v))
        .collect()
}

impl Got {
    /// The files of each input of a node, in the order of the node's numbers.
    fn feeds(&self, node: &str, socket: &str) -> Vec<String> {
        let plan = self.plan();
        let mut all: Vec<_> = self
            .node(node)
            .inputs
            .iter()
            .filter(|(p, _)| p.base() == socket)
            .collect();
        all.sort_by_key(|(p, _)| p.variadic_index());
        all.into_iter()
            .flat_map(|(_, v)| files_in(plan, v))
            .collect()
    }

    /// The files of the reference nodes of a type, in the order the conditioning runs through them.
    fn chain(&self, ty: &str, socket: &str) -> Vec<String> {
        let plan = self.plan();
        let nodes: Vec<&PlanNode> = plan.nodes.iter().filter(|n| n.spec.id == ty).collect();
        nodes
            .iter()
            .flat_map(|n| {
                n.inputs
                    .get(&PortName::new(socket))
                    .map(|v| files_in(plan, v))
            })
            .flatten()
            .collect()
    }

    /// The text of the input `port` of a node.
    fn words(&self, node: &str, port: &str) -> String {
        match &self.node(node).inputs[&PortName::new(port)] {
            PlanInput::Const(ConstValue::String(s)) => s.clone(),
            other => panic!("{other:?}"),
        }
    }
}

/// A template with the text in `node` and the wires to the sockets in `out` taken away, run with the library. The
/// nodes named in `gone` are removed.
fn bare(l: &Library, template: &str, change: Value, out: &[(&str, &str)], gone: &[&str]) -> Got {
    let mut change = change;
    for id in gone {
        change[*id] = Value::Null;
    }
    let mut doc = workflow(&format!("assets/templates/{template}.graft"), change);
    for (node, port) in out {
        doc["nodes"][node]["inputs"]
            .as_object_mut()
            .unwrap()
            .remove(*port);
    }
    for node in doc["nodes"].as_object_mut().unwrap().values_mut() {
        let ty = node["type"].as_str().unwrap();
        let file = ty.ends_with("/LoadImage").then_some("input/fox.jpg");
        let file = file.or_else(|| {
            ty.ends_with("/LoadVideoClip")
                .then_some("input/fox-walk.mp4")
        });
        if let Some(file) = file.filter(|_| node["inputs"].get("file").is_none()) {
            node["inputs"]["file"] = value(json!({"path": file}));
        }
    }
    run(l, doc)
}

const FACES: [&str; 3] = ["mira/face.png", "mira/body.png", "mira/side_view.png"];

fn faces(n: usize) -> Vec<String> {
    FACES[..n].iter().map(|s| (*s).to_owned()).collect()
}

fn text(v: &str) -> Value {
    json!({"text": value(v)})
}

#[test]
fn references_behind_the_encoder_of_each_family() {
    let l = Library::new("after-families");

    // FLUX.2: two wired; the character's three and the kettle follow, a sized and encoded reference each.
    let got = bare(
        &l,
        "flux2-klein-identity-edit",
        json!({"n_pos": text("@mira and @kettle")}),
        &[],
        &[],
    );
    assert_eq!(
        got.words("n_pos", "text"),
        "the woman from image 3, image 4 and image 5 and the object from image 6"
    );
    let mut all = vec!["another".to_owned(), "another".to_owned()];
    all.extend(faces(3));
    all.push("kettle/front.png".into());
    assert_eq!(got.chain("ReferenceLatent", "latent"), all);

    // Behind a guidance node the wired reference is still counted.
    let got = bare(
        &l,
        "flux2-dev-text-to-image",
        json!({"n_pos": text("@tom like image 1"), "n_img": load("image", "input/fox.jpg"),
               "n_vae2": null,
               "n_enc": {"type": "graft.core@1.0/VAEEncode", "inputs": {"vae": from("n_vae:vae"), "image": from("n_img:image")}},
               "n_wired": {"type": "graft.core@1.0/ReferenceLatent", "inputs": {"conditioning": from("n_guide:conditioning"), "latent": from("n_enc:latent")}},
               "n_sample": {"positive": from("n_wired:conditioning")}}),
        &[],
        &[],
    );
    assert_eq!(
        got.words("n_pos", "text"),
        "the person from image 2 like image 1"
    );

    // FLUX 3: sized as FLUX 3 takes several, encoded with the FLUX 3 VAE.
    let got = bare(
        &l,
        "flux3-klein-img2img",
        json!({"n_pos": text("@mira")}),
        &[],
        &[],
    );
    assert_eq!(
        got.words("n_pos", "text"),
        "the woman from the first image, the second image and the third image"
    );
    assert_eq!(got.chain("Flux3ReferenceImage", "image"), faces(3));
    assert_eq!(got.chain("ReferenceLatent", "latent"), faces(3));
    let plan = got.plan();
    let sizer = plan
        .nodes
        .iter()
        .find(|n| n.spec.id == "Flux3ReferenceImage")
        .unwrap();
    assert_eq!(
        sizer.inputs[&PortName::new("references")],
        PlanInput::Const(ConstValue::String("several".into()))
    );

    // Ideogram 4.6: through its Fit node.
    let got = bare(
        &l,
        "ideogram-4.6-edit",
        json!({"n_pos": text("@tom with a scarf")}),
        &[],
        &[],
    );
    assert_eq!(
        got.words("n_pos", "text"),
        "the person from image 2 with a scarf"
    );
    assert_eq!(
        got.chain("FitIdeogram46Reference", "image"),
        ["another".to_owned(), "tom/face.png".to_owned()]
    );

    // MOSS: the negative prompt gets the same pictures.
    let got = bare(
        &l,
        "moss-edit",
        json!({"n_pos": text("@tom waves")}),
        &[],
        &[],
    );
    assert_eq!(got.words("n_pos", "text"), "the person from image 2 waves");
    let tom = ["another", "another", "tom/face.png", "tom/face.png"];
    let mut have = got.chain("ReferenceLatent", "latent");
    have.sort();
    let mut want: Vec<String> = tom.iter().map(|s| (*s).to_owned()).collect();
    want.sort();
    assert_eq!(have, want);
}

#[test]
fn krea_2_gives_its_encoder_and_its_reference_node_the_same_pictures() {
    let l = Library::new("krea");
    let got = bare(
        &l,
        "krea-2-edit",
        json!({"n_pos": text("@mira at dusk"), "n_sample": {}, "n_base": {"positive": from("n_pos:conditioning")}}),
        &[("n_pos", "image")],
        &["n_load", "n_ref", "n_sample"],
    );
    assert_eq!(
        got.words("n_pos", "text"),
        "the woman from image 1 and image 2 at dusk"
    );
    assert_eq!(got.feeds("n_pos", "image"), faces(1));
    assert_eq!(got.feeds("n_pos", "image_2"), ["mira/body.png"]);
    assert_eq!(got.chain("Krea2EditReference", "image"), faces(2));
    assert!(got.says("asset.too_many").contains("2 of 3 pictures"));
}

#[test]
fn kontext_takes_one_picture_as_its_latent() {
    let l = Library::new("kontext");
    let got = bare(
        &l,
        "flux-kontext-edit",
        json!({"n_pos": {"clip_text": value("@tom at night"), "t5_text": value("@tom at night")}, "n_base": {"latent": from("n_enc:latent")}}),
        &[("n_ref", "latent")],
        &[],
    );
    assert_eq!(
        got.words("n_pos", "t5_text"),
        "the person from image 1 at night"
    );
    assert_eq!(got.feeds("n_ref", "latent"), ["tom/face.png"]);
    let plan = got.plan();
    assert!(
        plan.nodes
            .iter()
            .any(|n| n.spec.id == "FluxKontextImageScale")
    );
}

#[test]
fn encoders_with_sockets_of_each_family() {
    let l = Library::new("slots-families");

    let got = bare(
        &l,
        "h3-identity-by-editing",
        json!({"n_edit": text("@mira smiles")}),
        &[("n_edit", "image_1")],
        &["n_portrait"],
    );
    assert_eq!(
        got.words("n_edit", "text"),
        "the woman from Picture 1, Picture 2 and Picture 3 smiles"
    );
    assert_eq!(got.feeds("n_edit", "image_1"), faces(1));
    assert_eq!(got.feeds("n_edit", "image_3"), ["mira/side_view.png"]);

    let got = bare(
        &l,
        "qwen-image-21-edit",
        json!({"n_edit": text("@mira and @kettle")}),
        &[],
        &[],
    );
    assert_eq!(
        got.words("n_edit", "text"),
        "the woman from the second image, the third image and the fourth image and the object from the fifth image"
    );
    assert_eq!(got.feeds("n_edit", "image_5"), ["kettle/front.png"]);

    // SenseNova: a placeholder where each picture goes, once; the fifth goes through the list.
    let got = bare(
        &l,
        "sensenova-u1.6-edit",
        json!({"n_edit": {"instruction": value("@many beside @mira. @mira smiles")}}),
        &[("n_edit", "image")],
        &["n_load"],
    );
    let said = got.words("n_edit", "instruction");
    assert!(said.ends_with("the woman smiles"), "{said}");
    assert_eq!(said.matches("<image>").count(), got.files().len(), "{said}");
    assert_eq!(got.files().len(), 8);
    let list = got
        .plan()
        .nodes
        .iter()
        .find(|n| n.spec.id == "MakeList")
        .unwrap();
    assert_eq!(list.inputs.len(), 4);

    let got = bare(
        &l,
        "taomate-refvsr-upscale",
        json!({"n_up": text("@tom in the snow")}),
        &[("n_up", "picture_1")],
        &["n_ref1"],
    );
    assert_eq!(
        got.words("n_up", "text"),
        "the person from <Picture 1> in the snow"
    );
    assert_eq!(got.feeds("n_up", "picture_1"), ["tom/face.png"]);
}

#[test]
fn sockets_without_words_in_the_text() {
    let l = Library::new("silent");
    let mira = "the woman, a woman with short grey hair, walks";
    let walk = json!({"n_pos": text("@mira walks")});

    let got = bare(
        &l,
        "wan21-magref-reference-to-video",
        walk.clone(),
        &[("n_ref", "references.0")],
        &["n_img"],
    );
    assert_eq!(got.words("n_pos", "text"), mira);
    assert_eq!(got.feeds("n_ref", "references"), faces(3));

    let got = bare(
        &l,
        "wan-humo-text-image-audio-to-video",
        walk.clone(),
        &[
            ("n_humo", "references.0"),
            ("n_humo", "audio"),
            ("n_decode", "audio"),
        ],
        &["n_img", "n_audio"],
    );
    assert_eq!(got.feeds("n_humo", "references"), faces(3));
    assert_eq!(got.feeds("n_humo", "audio"), ["mira/voice.wav"]);

    for (template, node, socket, gone) in [
        ("scail2-animate", "n_sc", "reference_image", "n_ref"),
        (
            "wan22-animate-replace",
            "n_anim",
            "reference_image",
            "n_char",
        ),
        (
            "loxi-edit-replace-character",
            "n_edit",
            "reference",
            "n_ref",
        ),
        (
            "wan22-s2v-speech-to-video",
            "n_s2v",
            "reference_image",
            "n_ref",
        ),
        (
            "wan21-infinitetalk-talking-video",
            "n_it0",
            "reference_image",
            "n_ref",
        ),
    ] {
        if node == "n_edit" {
            continue; // Loxi has no prompt of its own
        }
        let mut out = vec![(node, socket)];
        let mut taken = vec![gone];
        if template == "scail2-animate" {
            out.push((node, "character_mask"));
            taken.push("n_bg");
        }
        let got = bare(&l, template, walk.clone(), &out, &taken);
        assert_eq!(got.feeds(node, socket), faces(1), "{template}");
        assert!(
            got.says("asset.too_many").contains("1 of 3 pictures"),
            "{template}"
        );
    }

    let got = bare(&l, "wan22-fun-control", walk.clone(), &[], &[]);
    assert_eq!(got.feeds("n_fc", "reference_image"), faces(1));

    // VACE: several pictures become one batch, on one size, white around.
    let got = bare(
        &l,
        "wan-vace",
        walk,
        &[("n_vace", "reference_image")],
        &["n_ref"],
    );
    assert_eq!(got.feeds("n_vace", "reference_image"), faces(3));
    let plan = got.plan();
    let scale: Vec<_> = plan
        .nodes
        .iter()
        .filter(|n| n.spec.id == "ImageScale")
        .collect();
    assert_eq!(scale.len(), 3);
    assert_eq!(
        scale[0].inputs[&PortName::new("width")],
        PlanInput::Const(ConstValue::Int(832))
    );
}

#[test]
fn a_plain_encoder_names_the_node_that_takes_files() {
    let l = Library::new("instead");
    for (template, node, port, instead) in [
        ("h3-text-to-video", "n_pos", "text", "references"),
        ("h3-image-text-to-image", "n_pos", "text", "edit"),
        ("qwen-image-img2img", "n_pos", "text", "Qwen-Image-Edit"),
        (
            "qwen-image-21-text-to-image",
            "n_pos",
            "text",
            "with images",
        ),
        ("krea-2-img2img", "n_pos", "text", "Krea 2 edit"),
    ] {
        let got = bare(
            &l,
            template,
            json!({node: {port: value("@mira walks")}}),
            &[],
            &[],
        );
        let said = got.says("asset.no_references");
        assert!(
            said.contains("reads words only (use "),
            "{template}: {said}"
        );
        assert!(
            said.to_lowercase().contains(&instead.to_lowercase()),
            "{template}: {said}"
        );
    }
}

#[test]
fn a_name_at_the_start_of_a_spoken_text_chooses_the_voice() {
    let mut l = Library::new("voice");
    let said = |a: &mut Asset| {
        for f in &mut a.versions[0].files {
            if f.kind == FileKind::Sound {
                f.said = Some("Good morning.".into());
            }
        }
    };
    said(l.assets.iter_mut().find(|a| a.name == "mira").unwrap());
    let say = |l: &Library, template: &str, words: &str, gone: &[&str]| {
        bare(
            l,
            template,
            json!({"n_speak": text(words)}),
            &[("n_speak", "reference")],
            gone,
        )
    };
    for template in ["chatterbox-clone", "qwen3-tts-clone"] {
        let got = say(&l, template, "@mira: Hello there, @mira said.", &["n_load"]);
        assert_eq!(
            got.words("n_speak", "text"),
            "Hello there, Mira said.",
            "{template}"
        );
        assert_eq!(
            got.feeds("n_speak", "reference"),
            ["mira/voice.wav"],
            "{template}"
        );
    }
    let got = say(&l, "qwen3-tts-clone", "@mira hello", &["n_load"]);
    assert_eq!(got.words("n_speak", "reference_text"), "Good morning.");

    // Anywhere else, the name is a word.
    let got = say(&l, "chatterbox-clone", "Hello @mira", &[]);
    assert_eq!(got.words("n_speak", "text"), "Hello Mira");

    // OmniVoice needs the transcript.
    let l2 = Library::new("voice-untold");
    let got = bare(
        &l2,
        "omnivoice-clone",
        json!({"n_speak": {"text": value("@mira hello"), "reference_text": value("")}}),
        &[("n_speak", "reference")],
        &["n_ref"],
    );
    assert!(
        got.stops("asset.no_references")
            .contains("has no transcript")
    );

    // An asset without a sound: said, and the name is spoken.
    let got = say(&l, "chatterbox-clone", "@tom hello", &[]);
    assert_eq!(got.words("n_speak", "text"), "Tom hello");
    assert!(got.says("asset.no_references").contains("has no sound"));
}
