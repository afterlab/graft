//! What loading the plugin folders accepts, disables and says.

use super::*;
use crate::{NodeQuery, read_manifest};
use graft_graph::SpecSource;
use serde_json::{Value, json};

/// The manifests of two published plugins as their authors built them for alpha.7.
const ALPHA7: &str = "../../python/graft-worker/tests/fixtures/alpha7";

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-load-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp folder");
        Self(dir)
    }

    fn plugin(&self, name: &str, change: impl FnOnce(&mut Value)) -> &Self {
        let mut m = json!({
            "manifest_version": 1, "name": name, "version": "0.1.0", "title": name, "license": "", "sdk": ">=0.1, <0.2",
            "nodes": [node("Blur", "Image")], "manifest_hash": ""
        });
        change(&mut m);
        let dir = self.0.join(name);
        std::fs::create_dir_all(&dir).expect("plugin folder");
        std::fs::write(dir.join("graft-plugin.json"), m.to_string()).expect("manifest");
        self
    }

    fn load(&self) -> NodeRegistry {
        load(&self.0)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn node(id: &str, ty: &str) -> Value {
    json!({
        "id": id, "version": "1.0", "title": id, "category": "demo",
        "inputs": [{"name": "value", "ty": ty}], "outputs": [{"name": "value", "ty": ty}],
        "implementations": [{"worker": "python", "entry": format!("demo.nodes:{id}")}]
    })
}

fn load(root: &Path) -> NodeRegistry {
    let opts = LoadOptions {
        sdk_version: Some(SDK_VERSION.parse().expect("a version")),
        ..LoadOptions::default()
    };
    NodeRegistry::load_with(Vec::new(), &[root.to_path_buf()], &opts).expect("load")
}

fn reason(reg: &NodeRegistry, plugin: &str) -> String {
    reg.disabled()
        .iter()
        .find(|d| d.name.as_str() == plugin)
        .map(|d| d.reason.clone())
        .unwrap_or_default()
}

fn active(reg: &NodeRegistry) -> Vec<&str> {
    reg.plugins().map(|p| p.manifest.name.as_str()).collect()
}

#[test]
fn the_sdk_version_is_the_python_packages() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let init = std::fs::read_to_string(repo.join("python/graft-sdk/src/graft/__init__.py"));
    let line = format!("__version__ = \"{SDK_VERSION}\"");
    assert!(init.expect("SDK").lines().any(|l| l == line), "{line}");
    let project = std::fs::read_to_string(repo.join("python/graft-sdk/pyproject.toml"));
    let line = format!("version = \"{SDK_VERSION}\"");
    assert!(project.expect("SDK").lines().any(|l| l == line), "{line}");
}

#[test]
fn a_plugin_for_another_sdk_is_disabled_with_the_reason() {
    let dir = Folder::new("sdk");
    dir.plugin("acme.fits", |_| {})
        .plugin("acme.alpha", |m| m["sdk"] = json!(">=0.1.0-alpha.7, <0.2"))
        .plugin("acme.patch", |m| m["sdk"] = json!(">=0.1.5, <0.2"))
        .plugin("acme.newer", |m| m["sdk"] = json!(">=0.2"));
    let reg = dir.load();
    assert_eq!(active(&reg), ["acme.alpha", "acme.fits"]);
    assert_eq!(
        reason(&reg, "acme.newer"),
        format!("needs SDK >=0.2, this build speaks {SDK_VERSION}")
    );
    // What the SDK of 0.1.5 writes for a plugin that names no range: it may use something this one does not have.
    assert_eq!(
        reason(&reg, "acme.patch"),
        format!("needs SDK >=0.1.5, <0.2, this build speaks {SDK_VERSION}")
    );
}

/// `>=0.1, <0.2`, which every published plugin asks for, refuses `0.1.0-alpha.7` under semver.
#[test]
fn a_pre_release_of_the_sdk_counts_as_its_release() {
    let dir = Folder::new("pre");
    dir.plugin("acme.fits", |_| {});
    let opts = LoadOptions {
        sdk_version: Some("0.1.0-alpha.7".parse().expect("a version")),
        ..LoadOptions::default()
    };
    let reg = NodeRegistry::load_with(Vec::new(), std::slice::from_ref(&dir.0), &opts);
    assert_eq!(active(&reg.expect("load")), ["acme.fits"]);
}

/// What a cached result depends on: the code of the plugins a plugin requires, and the SDK.
#[test]
fn a_changed_plugin_or_sdk_changes_the_hash_of_those_that_use_it() {
    let dir = Folder::new("uses");
    let sdk = Folder::new("uses-sdk");
    let code = |file: PathBuf, text: &str| {
        std::fs::create_dir_all(file.parent().expect("a folder")).expect("a folder");
        std::fs::write(file, text).expect("code");
    };
    let needs = |dep: &'static str| move |m: &mut Value| m["requires"] = json!({dep: "^0.1"});
    dir.plugin("acme.base", |_| {})
        .plugin("acme.user", needs("acme.base"))
        .plugin("acme.far", needs("acme.user"))
        .plugin("acme.other", |_| {});
    let opts = LoadOptions {
        sdk_root: Some(sdk.0.clone()),
        ..LoadOptions::default()
    };
    let hashes = || -> BTreeMap<String, String> {
        let roots = [dir.0.clone()];
        let reg = NodeRegistry::load_with(vec![std()], &roots, &opts).expect("load");
        let hash = |p: &LoadedPlugin| (p.manifest.name.to_string(), p.impl_hash.clone());
        reg.plugins().map(hash).collect()
    };
    let changed = |a: &BTreeMap<String, String>, b: &BTreeMap<String, String>| -> Vec<String> {
        a.keys().filter(|k| a[*k] != b[*k]).cloned().collect()
    };
    code(sdk.0.join("src/graft/__init__.py"), "one");
    code(dir.0.join("acme.base/src/base.py"), "one");
    let first = hashes();
    assert_eq!(first, hashes(), "nothing changed, nothing is lost");
    code(dir.0.join("acme.base/src/base.py"), "two");
    let second = hashes();
    assert_eq!(
        changed(&first, &second),
        ["acme.base", "acme.far", "acme.user"]
    );
    code(sdk.0.join("tests/test_it.py"), "not what runs");
    assert_eq!(second, hashes());
    code(sdk.0.join("src/graft/__init__.py"), "two");
    let python = ["acme.base", "acme.far", "acme.other", "acme.user"];
    assert_eq!(changed(&second, &hashes()), python);
}

/// A plugin written in Rust, without a folder.
fn std() -> PluginManifest {
    let m = json!({"manifest_version": 1, "name": "graft.std", "version": "0.1.0", "title": "Std", "license": "", "sdk": ">=0.1, <0.2", "nodes": [], "manifest_hash": ""});
    serde_json::from_value(m).expect("a manifest")
}

#[test]
fn the_plugins_published_for_alpha_7_load() {
    let reg = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join(ALPHA7));
    assert_eq!(active(&reg), ["graftext.diarize", "graftext.heic"]);
    // Only their lock files are not here.
    let errors = |d: &&PluginDiagnostic| d.severity == Severity::Error;
    assert_eq!(reg.diagnostics().iter().find(errors), None);
    for p in reg.plugins() {
        assert_eq!(p.manifest.interface_hash.len(), 64);
        assert!(reg.latest_nodes().any(|(n, _)| n == &p.manifest.name));
    }
}

#[test]
fn a_port_with_an_undeclared_type_variable_disables_its_node() {
    let dir = Folder::new("vars");
    dir.plugin("acme.types", |m| {
        let mut good = node("Pass", "Latent<A>");
        good["type_params"] = json!([{"name": "A", "kind": {"arch": {}}}]);
        let mut other = node("Other", "List<Latent<B>>");
        other["type_params"] = good["type_params"].clone();
        m["nodes"] = json!([node("Blur", "Image"), node("Bare", "Latent"), good, other]);
    });
    let reg = dir.load();
    let ids: Vec<&str> = reg.latest_nodes().map(|(_, s)| s.id.as_str()).collect();
    assert_eq!(ids, ["Blur", "Pass"]);
    let said: Vec<&str> = reg
        .diagnostics()
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .map(|d| d.message.as_str())
        .collect();
    assert_eq!(said.len(), 2, "{said:?}");
    assert!(said[0].contains("node Bare@1.0 is disabled: its port value has the type Latent"));
    assert!(said[1].contains("the type List<Latent<B>>, and B is neither"));
}

/// A plugin moved to another environment is planned there before its manifest can be rebuilt: the rebuild runs in it.
#[test]
fn a_newer_pyproject_says_where_the_plugin_runs() {
    let dir = Folder::new("moved");
    dir.plugin("acme.base", |_| ());
    dir.plugin("acme.other", |_| ());
    dir.plugin("acme.tool", |m| {
        m["environment"] = json!({"kind": "python", "group": "acme.tool", "python": "3.12"});
        m["requires"] = json!({"acme.base": ">=0.1.0, <0.2"});
        m["nodes"] = json!([]); // with the hash of no nodes it is a manifest that fits its plugin
        m["manifest_hash"] =
            json!("4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945");
    });
    let project = dir.0.join("acme.tool/pyproject.toml");
    let text = "[tool.graft]\nrequires = { \"acme.base\" = \"^0.1\", \"acme.other\" = \"^0.1\" }\n\
                environment = { group = \"torch\", python = \"3.13\", torch_indexes = [\"cpu\"] }\n";
    let manifest = |saved_after: i64| {
        std::fs::write(&project, text).expect("pyproject");
        let built = dir.0.join("acme.tool/graft-plugin.json");
        let built = std::fs::metadata(built)
            .and_then(|m| m.modified())
            .expect("its time");
        let by = std::time::Duration::from_secs(saved_after.unsigned_abs());
        let time = if saved_after < 0 {
            built - by
        } else {
            built + by
        };
        let file = std::fs::File::options().write(true).open(&project);
        file.and_then(|f| f.set_modified(time))
            .expect("set its time");
        let reg = dir.load();
        let found = reg
            .plugins()
            .find(|p| p.manifest.name.as_str() == "acme.tool");
        (*found.expect("it loads").manifest).clone()
    };
    let built = manifest(-60);
    assert_eq!(built.environment.expect("one").group, "acme.tool");
    assert_eq!(built.requires.len(), 1);
    let moved = manifest(60);
    let env = moved.environment.expect("one");
    assert_eq!(
        (env.group.as_str(), env.python.as_deref()),
        ("torch", Some("3.13"))
    );
    assert_eq!(env.torch.expect("its index").indexes, ["cpu"]);
    assert_eq!(moved.requires["acme.base"], ">=0.1.0, <0.2");
    assert_eq!(moved.requires["acme.other"], "^0.1");
    // The same when the code changed and both files were saved at about one time (an editor's "save all", a checkout).
    let code = dir.0.join("acme.tool/src/acme_tool");
    std::fs::create_dir_all(&code).expect("src");
    std::fs::write(code.join("nodes.py"), "import acme_other\n").expect("code");
    assert_eq!(manifest(1).environment.expect("one").group, "torch");
}

/// What belongs to Graft is said and costs an installed plugin nothing.
#[test]
fn a_reserved_name_only_warns() {
    let dir = Folder::new("reserved");
    dir.plugin("acme.words", |m| {
        let mut word = node("Word", "Mesh");
        word["type_params"] = json!([{"name": "Mesh", "kind": {"type": {}}}]);
        let mut letter = node("Letter", "T2");
        letter["type_params"] = json!([{"name": "T2", "kind": {"type": {}}}]);
        m["environment"] = json!({"kind": "python", "group": "g"});
        m["nodes"] = json!([word, letter, node("Key", "Opaque<graft.secret>")]);
    });
    let reg = dir.load();
    assert_eq!(active(&reg), ["acme.words"]);
    for id in ["Word", "Letter", "Key"] {
        let ty = format!("acme.words@1.0/{id}").parse().expect("a type id");
        assert!(reg.resolve(&ty).is_some(), "{id}");
    }
    let said = said(&reg, Severity::Warning).join("\n");
    assert!(
        said.contains("node Word@1.0 calls a type variable Mesh"),
        "{said}"
    );
    assert!(said.contains("node Key@1.0: its port value"), "{said}");
    assert!(!said.contains("Letter"), "{said}");
}

/// The built-in packs: no node is disabled, and the latent nodes that used to take and give "anything" pass the
/// architecture on. `custom` is no registered architecture; it still fits the two nodes that edit such a latent.
#[test]
fn every_built_in_node_loads_and_audio_latents_keep_their_architecture() {
    let reg = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"));
    let errors = |d: &&PluginDiagnostic| d.severity == Severity::Error;
    assert_eq!(reg.diagnostics().iter().find(errors), None);
    assert!(reg.disabled().is_empty());
    let out = |ty: &str, links: &[(&str, &str)], bound: &[(&str, &str)]| {
        let (plugin, id) = ty.split_once('/').expect("plugin/id");
        let versions = reg.versions(&PluginName::new(plugin), id);
        let links = links
            .iter()
            .map(|(p, t)| (PortName::new(*p), t.parse().expect("a type")));
        let bound = bound
            .iter()
            .map(|(v, a)| (VarName::new(*v), ArchId::new(*a)));
        let typed = type_node(&versions[0], &links.collect(), &bound.collect());
        assert!(typed.links.values().all(Result::is_ok), "{:?}", typed.links);
        typed.outputs[0].1.as_ref().map(ToString::to_string)
    };
    for arch in ["ltx2", "stable_audio", "custom"] {
        let latent = format!("Latent<{arch}>");
        assert_eq!(
            out("graft.media/EmptyAudioLatent", &[], &[("A", arch)]),
            Some(latent.clone())
        );
        assert_eq!(
            out("graft.media/AudioLatentMask", &[("latent", &latent)], &[]),
            Some(latent.clone())
        );
        assert_eq!(
            out(
                "graft.core/JoinAVLatent",
                &[("video", "Latent<ltx2>"), ("audio", &latent)],
                &[]
            ),
            Some("Latent<ltx2>".into())
        );
    }
}

#[test]
fn a_plugin_a_worker_could_not_load_goes_with_those_that_need_it() {
    let needs = |name: &'static str| move |m: &mut Value| m["requires"] = json!({name: "^0.1"});
    let dir = Folder::new("failed");
    dir.plugin("acme.broken", |m| {
        m["archs"] = json!([{"id": "acme", "title": "Acme"}])
    })
    .plugin("acme.needs", needs("acme.broken"))
    .plugin("acme.needs_that", needs("acme.needs"))
    .plugin("acme.good", |_| {});
    let reg = dir.load();
    assert_eq!(reg.plugins().count(), 4);
    let shared = crate::SharedRegistry::new(reg);
    let failed = [(PluginName::new("acme.broken"), "no module named x".into())];
    shared.update(|reg| reg.without(&failed));
    let left = shared.get();
    assert_eq!(active(&left), ["acme.good"]);
    assert_eq!(reason(&left, "acme.broken"), "no module named x");
    assert_eq!(
        reason(&left, "acme.needs"),
        "it needs acme.broken, which could not be loaded"
    );
    assert_eq!(
        reason(&left, "acme.needs_that"),
        "it needs acme.needs, which could not be loaded"
    );
    let gone = "acme.broken@1.0/Blur".parse().expect("a node type");
    assert!(SpecSource::spec(&*left, &gone).is_none());
    assert!(left.arch(&ArchId::new("acme")).is_none());
    // The list of plugins shows each with its folder.
    assert!(left.disabled().iter().all(|d| d.root.is_some()));
    assert_eq!(dir.load().plugins().count(), 4, "read again, they are back");
}

#[test]
fn a_plugin_says_whether_the_one_it_needs_is_missing_or_turned_off() {
    let needs = |name: &'static str| move |m: &mut Value| m["requires"] = json!({name: "^0.1"});
    let dir = Folder::new("needs");
    dir.plugin("acme.newer", |m| m["sdk"] = json!(">=0.2"))
        .plugin("acme.on_off", needs("acme.newer"))
        .plugin("acme.on_that", needs("acme.on_off"))
        .plugin("acme.on_missing", needs("acme.nowhere"));
    let reg = dir.load();
    assert_eq!(active(&reg), [] as [&str; 0]);
    let off = "it needs acme.newer, which is turned off";
    assert_eq!(reason(&reg, "acme.on_off"), off);
    let off = "it needs acme.on_off, which is turned off";
    assert_eq!(reason(&reg, "acme.on_that"), off);
    let missing = "acme.nowhere ^0.1 is not installed";
    assert_eq!(reason(&reg, "acme.on_missing"), missing);
}

/// A plugin whose node and ports have other names than its graph file and older documents use.
fn renamed_nodes(m: &mut Value) {
    let mut trim = node("TrimAudio", "Int");
    trim["version"] = json!("1.1");
    trim["aliases"] = json!(["Trim", "Blur"]);
    trim["inputs"] = json!([{"name": "frames", "ty": "Int", "default": 1, "aliases": ["length"]}]);
    trim["outputs"][0]["aliases"] = json!(["clips"]);
    m["nodes"] = json!([node("Blur", "Image"), trim]);
    m["subgraph_nodes"] = json!([{"id": "Detail", "version": "1.0", "file": "detail.graft.json", "aliases": ["FaceDetail"]}]);
}

fn with_graph(dir: &Folder) {
    let graph = json!({"format": "graft.graph", "version": 1, "id": "g",
        "nodes": {"n_t": {"type": "acme.names@1.0/Trim", "inputs": {"length": {"value": 4}}}},
        "interface": {"inputs": [{"name": "n", "type": "Int", "bind": ["n_t:length"]}], "outputs": [{"name": "out", "from": "n_t:clips"}]}});
    let file = dir.0.join("acme.names/detail.graft.json");
    std::fs::write(file, graph.to_string()).expect("graph");
}

#[test]
fn a_former_id_finds_its_node_and_bundled_graphs_get_current_names() {
    let dir = Folder::new("names");
    dir.plugin("acme.names", renamed_nodes);
    with_graph(&dir);
    let reg = dir.load();
    let id = |ty: &str| {
        reg.resolve(&ty.parse().expect("a type"))
            .map(|s| s.id.clone())
    };
    assert_eq!(id("acme.names@1.0/Trim").as_deref(), Some("TrimAudio"));
    assert_eq!(
        id("acme.names@1.0/Blur").as_deref(),
        Some("Blur"),
        "a current id wins"
    );
    assert_eq!(id("acme.names@2.0/Trim"), None);
    let now = |ty: &str| graft_graph::current_type(&reg, &ty.parse().expect("a type")).to_string();
    assert_eq!(now("acme.names@1.0/Trim"), "acme.names@1.1/TrimAudio");
    assert_eq!(now("acme.names@1.0/FaceDetail"), "acme.names@1.0/Detail");
    let doc = &reg.subgraph_nodes()[0].doc;
    assert_eq!(
        serde_json::to_value(&doc.nodes).expect("json"),
        json!({"n_t": {"type": "acme.names@1.1/TrimAudio", "inputs": {"frames": {"value": 4}}}})
    );
    assert_eq!(doc.interface.inputs[0].bind[0].port.as_str(), "frames");
    assert_eq!(doc.interface.outputs[0].from.port.as_str(), "value");
    // Search knows the former ids, and says them.
    let q = NodeQuery {
        query: "facedetail".into(),
        ..NodeQuery::default()
    };
    let found = reg.try_search(&q, &NoModels).expect("search");
    assert_eq!(found[0].ty, "acme.names@1.0/Detail");
    assert_eq!(found[0].aliases, ["FaceDetail"]);
    let gone = reg.without(&[(PluginName::new("acme.names"), "x".into())]);
    assert_eq!(gone.renamed(&PluginName::new("acme.names"), "Trim"), None);
}

/// An agent that looks for "load image" gets Load image first, not a node whose other names hold both words.
#[test]
fn a_title_typed_in_full_is_the_first_hit() {
    let dir = Folder::new("search");
    dir.plugin("acme.media", |m| {
        let named = |id: &str, title: &str, keywords: &[&str]| {
            let mut n = node(id, "Image");
            n["title"] = json!(title);
            n["keywords"] = json!(keywords);
            n
        };
        m["nodes"] = json!([
            named("Batch", "Image batch", &["load"]),
            named("LoadSequence", "Load image sequence", &["load", "image"]),
            named("ReadPicture", "Load image", &[]),
        ]);
    });
    let query = "load image".into();
    let q = NodeQuery {
        query,
        ..NodeQuery::default()
    };
    let found = dir.load().try_search(&q, &NoModels).expect("search");
    let titles: Vec<&str> = found.iter().map(|n| n.title.as_str()).collect();
    assert_eq!(titles, ["Load image", "Load image sequence", "Image batch"]);
}

struct NoModels;

impl graft_graph::ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

fn said(reg: &NodeRegistry, severity: Severity) -> Vec<&str> {
    let all = reg.diagnostics().iter();
    let of = all.filter(|d| d.severity == severity);
    of.map(|d| d.message.as_str()).collect()
}

#[test]
fn a_manifest_of_a_newer_version_says_so() {
    let dir = Folder::new("version");
    dir.plugin("acme.newer", |m| {
        m["manifest_version"] = json!(2);
        m["nodes"] = json!({"another": "shape"});
        m["sdk"] = json!(["another shape"]);
    })
    .plugin("acme.good", |_| {});
    let reg = dir.load();
    assert_eq!(active(&reg), ["acme.good"]);
    let why = "it was made for a newer Graft (manifest version 2; this one reads 1)";
    assert_eq!(reason(&reg, "acme.newer"), why);
    assert_eq!(said(&reg, Severity::Error), [format!("disabled: {why}")]);
    let read = read_manifest(&dir.0.join("acme.newer")).expect_err("not for an install either");
    assert_eq!(read.to_string(), why);
}

/// What a newer SDK may write costs a control or a node, never the plugin.
#[test]
fn an_unknown_value_disables_its_node_and_an_unknown_widget_only_its_control() {
    let dir = Folder::new("unknown");
    dir.plugin("acme.ahead", |m| {
        let changed = |id: &str, key: &str, value: Value| {
            let mut n = node(id, "Int");
            n[key] = value;
            n
        };
        let mut dial = node("Dial", "Int");
        dial["inputs"][0]["widget"] = json!({"dial": {"turns": 3}});
        m["nodes"] = json!([
            dial,
            changed("Cache", "cache", json!("cloud")),
            changed("Device", "resources", json!({"device": "npu"})),
            changed("Bind", "type_params", json!([{"name": "A", "kind": {"arch": {}}, "bind": {"from_star": "x"}}])),
            changed("Step", "migrations", json!([{"from": 1, "ops": [{"op": "split_input"}]}])),
        ]);
        m["archs"] = json!([{"id": "acme", "title": "Acme", "latent": {"channels": 4, "downscale": 8}},
                            {"id": "smell", "title": "Smell", "latent": {"channels": 4, "downscale": 8, "kind": "smell"}}]);
    });
    let reg = dir.load();
    assert_eq!(active(&reg), ["acme.ahead"]);
    let ids: Vec<&str> = reg.latest_nodes().map(|(_, s)| s.id.as_str()).collect();
    assert_eq!(ids, ["Dial"]);
    let (_, dial) = reg.latest_nodes().next().expect("Dial");
    assert_eq!(dial.inputs[0].widget, None);
    assert!(reg.arch(&ArchId::new("acme")).is_some());
    let widget = said(&reg, Severity::Warning);
    assert!(
        widget
            .iter()
            .any(|t| *t
                == "Dial@1.0.value gets the default control of its type: unknown variant `dial`"),
        "{widget:?}"
    );
    let errors = said(&reg, Severity::Error);
    for (name, value) in [
        ("node Cache@1.0", "cloud"),
        ("node Device@1.0", "npu"),
        ("node Bind@1.0", "from_star"),
        ("node Step@1.0", "split_input"),
        ("architecture smell", "smell"),
    ] {
        let text = format!(
            "{name} is disabled, because this Graft cannot read it: unknown variant `{value}`"
        );
        assert!(errors.contains(&text.as_str()), "{text}: {errors:?}");
    }
    assert_eq!(errors.len(), 5);
}

#[test]
fn unknown_fields_are_named_once() {
    let dir = Folder::new("fields");
    dir.plugin("acme.fields", |m| {
        let mut a = node("One", "Int");
        a["inputs"][0]["shape"] = json!("round");
        a["colour"] = json!(0);
        let mut b = node("Two", "Int");
        b["inputs"][0]["shape"] = json!("square");
        b["inputs"][0]["widget"] = json!({"slider": {"log": true, "ticks": 5}});
        m["nodes"] = json!([a, b]);
        m["homepage"] = json!("x");
    });
    let reg = dir.load();
    assert_eq!(reg.latest_nodes().count(), 2);
    assert_eq!(
        said(&reg, Severity::Info),
        [
            "its manifest has fields this Graft does not know and ignores: homepage, nodes.colour, nodes.inputs.shape, nodes.inputs.widget.slider.ticks"
        ]
    );
}

/// Add Node shows a category once: each of its paths has one label, whichever pack a node comes from.
#[test]
fn a_category_of_the_built_in_packs_has_one_label() {
    let reg = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"));
    let mut labels: BTreeMap<&str, BTreeSet<Option<&str>>> = BTreeMap::new();
    for (_, spec) in reg.latest_nodes() {
        for (end, _) in spec
            .category
            .match_indices('/')
            .chain([(spec.category.len(), "")])
        {
            let path = &spec.category[..end];
            labels
                .entry(path)
                .or_default()
                .insert(spec.category_label(path));
        }
    }
    labels.retain(|_, of| of.len() > 1);
    assert!(labels.is_empty(), "{labels:#?}");
}

#[test]
fn the_built_in_manifests_have_no_unknown_fields() {
    let reg = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"));
    let unknown: Vec<&str> = said(&reg, Severity::Info);
    assert!(unknown.is_empty(), "{unknown:?}");
}

/// Node titles and port labels are written in sentence case ("Strength text encoder", "CFG rescale"): after the first
/// word only names, acronyms and the like start with a capital. A name that is not an acronym is on this list.
const PROPER_NAMES: &[&str] = &[
    "Anima",
    "Animate",
    "Anything",
    "Apple",
    "Audio",
    "Demucs",
    "Depth",
    "Flash",
    "Fun",
    "Ideogram",
    "Kandinsky",
    "Kontext",
    "Krea",
    "Music",
    "Overtone",
    "Qwen",
    "Redux",
    "Sharp",
    "Stable",
    "Tatami",
    "Wan",
];

fn capitalised_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .skip(1)
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| {
            let mut chars = w.chars();
            chars.next().is_some_and(|c| c.is_uppercase())
                && chars.clone().count() > 0
                && chars.all(|c| c.is_lowercase())
                && !PROPER_NAMES.contains(w)
        })
        .map(str::to_owned)
        .collect()
}

#[test]
fn titles_and_labels_of_the_built_in_packs_are_in_sentence_case() {
    let reg = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"));
    let mut wrong: Vec<String> = Vec::new();
    for (_, spec) in reg.latest_nodes() {
        let ports = spec
            .inputs
            .iter()
            .filter_map(|p| p.label.as_deref())
            .chain(spec.outputs.iter().filter_map(|p| p.label.as_deref()));
        for text in std::iter::once(spec.title.as_str()).chain(ports) {
            let caps = capitalised_words(text);
            if !caps.is_empty() {
                wrong.push(format!("{}: \"{text}\" ({})", spec.id, caps.join(", ")));
            }
        }
    }
    wrong.sort();
    wrong.dedup();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The words of 0.1.0 still find a node: a label that was reworded is found by its old words and its new ones.
#[test]
fn a_node_is_still_found_by_the_words_a_label_had_before() {
    let reg = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"));
    for (query, id) in [
        ("strength clip", "LoadLoRA"),
        ("strength text encoder", "LoadLoRA"),
        ("cfg rescale", "Sampler"),
        ("t5 dtype", "LoadFluxTextEncoders"),
        ("clip text", "TextEncodeFlux"),
        ("clip-l text", "TextEncodeFlux"),
        ("t5 text", "TextEncodeFlux"),
        ("style model", "ApplyStyleModel"),
        ("clip vision output", "ApplyStyleModel"),
        ("clip vision output", "ClipVisionEncode"),
        ("clip vision", "ApplyIPAdapter"),
        ("text encoder", "LoadMiniMaxMusic3"),
    ] {
        let q = NodeQuery {
            query: query.into(),
            ..NodeQuery::default()
        };
        let found = reg.try_search(&q, &NoModels).expect("search");
        let ids: Vec<&str> = found
            .iter()
            .map(|n| n.ty.rsplit('/').next().unwrap_or(&n.ty))
            .collect();
        assert!(ids.contains(&id), "\"{query}\" does not find {id}");
    }
}

/// A document with a text encoder loader of alpha.3 (`family` was `krea2` when nothing was stored), wired to
/// `consumers` (node id, type, input).
fn text_encoder(stored: Option<&str>, consumers: &[(&str, &str, &str)]) -> graft_graph::GraphDoc {
    let mut nodes = json!({"n_te": {"type": "graft.core@1.0/LoadTextEncoder", "inputs": {}}});
    if let Some(family) = stored {
        nodes["n_te"]["inputs"]["family"] = json!({"value": family});
    }
    for (id, ty, input) in consumers {
        let source = if id.starts_with("n_after") {
            "n_lora:clip"
        } else {
            "n_te:clip"
        };
        nodes[*id] =
            json!({"type": format!("graft.core@1.0/{ty}"), "inputs": {*input: {"from": source}}});
    }
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes});
    graft_graph::GraphDoc::load(&doc.to_string()).expect("a document")
}

#[test]
fn a_text_encoder_without_a_stored_family_gets_the_one_its_wires_take() {
    let reg = load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"));
    let reg = Arc::new(reg);
    let krea = ("n_pos", "TextEncodeKrea2", "clip");
    let anima = ("n_neg", "TextEncodeAnima", "clip");
    let edit = ("n_edit", "TextEncodeKrea2Edit", "clip");
    let through_a_lora = [
        ("n_lora", "LoraStack", "clip"),
        ("n_after", "TextEncodeKrea2", "clip"),
    ];
    let current = |mut doc: graft_graph::GraphDoc| {
        let te = doc.nodes.get_mut(&NodeId::new("n_te")).expect("the loader");
        te.ty = "graft.core@1.2/LoadTextEncoder".parse().expect("a type");
        doc
    };
    let refused = |doc: graft_graph::GraphDoc| {
        // What the app said of such a document before: its type check, without bringing it up to date.
        let (session, _) = graft_graph::Session::new(doc, reg.clone(), Arc::new(NoModels));
        let wrong = |d: &graft_graph::Diagnostic| {
            d.code.starts_with("type.arch") || d.code == "type.mismatch"
        };
        session.validate().0.iter().any(wrong)
    };
    let cases: [(&str, &[_], Option<&str>); 7] = [
        ("krea 2", &[krea], Some("krea2")),
        ("krea 2, two nodes", &[krea, edit], Some("krea2")),
        ("krea 2 behind a LoRA", &through_a_lora, Some("krea2")),
        ("the default is right", &[anima], None),
        ("nothing reads it", &[], None),
        ("two families", &[krea, anima], None),
        (
            "a node that takes any",
            &[("n_lora", "LoraStack", "clip")],
            None,
        ),
    ];
    for (what, consumers, wanted) in cases {
        let mut doc = text_encoder(None, consumers);
        let migrated = graft_graph::migrate_document(&mut doc, &*reg);
        // What was the default then is written down, since `auto` is the default now.
        let expected = current(text_encoder(wanted.or(Some("anima")), consumers));
        assert_eq!(doc, expected, "{what}");
        assert_eq!(migrated.len(), usize::from(wanted.is_some()), "{what}");
        if wanted.is_some() {
            assert_eq!(
                migrated[0].message(),
                "n_te was brought up to date: family was not saved and is krea2 now, the only one its wires take"
            );
            assert!(!refused(doc), "{what}: it runs now");
            // Stored as the default, so nothing is repaired: the type check refuses it.
            assert!(refused(text_encoder(Some("anima"), consumers)), "{what}");
        }
    }
    let mut stored = text_encoder(Some("anima"), &[krea]);
    assert_eq!(graft_graph::migrate_document(&mut stored, &*reg), []);
    // One saved since then without a family leaves it to the file.
    let mut new = current(text_encoder(None, &[krea]));
    assert_eq!(graft_graph::migrate_document(&mut new, &*reg), []);
    assert_eq!(new, current(text_encoder(None, &[krea])));
}

/// A sampler is offered to the nodes of its own environment, under its plugin's name; an output's setting has to exist.
#[test]
fn samplers_of_plugins_join_the_lists_that_take_them() {
    let python = |group: &str| json!({"kind": "python", "group": group});
    let list = json!({"name": "sampler", "ty": "String", "default": "euler",
                      "constraints": {"choices": ["euler"], "plugin_choices": "samplers"}});
    let dir = Folder::new("samplers");
    dir.plugin("acme.base", |m| {
        m["environment"] = python("torch");
        m["nodes"][0]["inputs"] =
            json!([list, {"name": "mode", "ty": "String", "constraints": {"choices": ["a"]}}]);
        m["nodes"][0]["outputs"][0]["when"] = json!({"sampler": ["euler"]});
    })
    .plugin("acme.fast", |m| {
        m["environment"] = python("torch");
        m["samplers"] = json!([{"name": "acme.fast/one"}, {"name": "acme.base/not_its_own"}]);
        m["nodes"][0]["outputs"][0]["when"] = json!({"nothing": ["a"]});
    })
    .plugin("acme.apart", |m| {
        m["environment"] = python("its-own");
        m["samplers"] = json!([{"name": "acme.apart/one"}]);
    });
    let reg = dir.load();
    let spec = |plugin: &str| {
        let ty = format!("{plugin}@1.0/Blur").parse().expect("a type");
        reg.spec(&ty).expect("the node is there")
    };
    let base = spec("acme.base");
    assert_eq!(
        base.inputs[0].constraints.choices,
        ["euler", "acme.fast/one"]
    );
    assert_eq!(base.inputs[1].constraints.choices, ["a"]);
    assert_eq!(base.outputs[0].when.len(), 1);
    assert!(spec("acme.fast").outputs[0].when.is_empty());
    let warned = said(&reg, Severity::Warning);
    let why =
        "every output is always shown: output value depends on nothing, which is not an input";
    assert!(warned.iter().any(|w| w.ends_with(why)), "{warned:?}");
}
