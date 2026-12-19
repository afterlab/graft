//! What loading the plugin folders accepts, disables and says.

use super::*;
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
        manifest_cache: None,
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
        .plugin("acme.newer", |m| m["sdk"] = json!(">=0.2"));
    let reg = dir.load();
    assert_eq!(active(&reg), ["acme.alpha", "acme.fits"]);
    assert_eq!(
        reason(&reg, "acme.newer"),
        format!("needs SDK >=0.2, this build speaks {SDK_VERSION}")
    );
}

/// `>=0.1, <0.2`, which every published plugin asks for, refuses `0.1.0-alpha.7` under semver.
#[test]
fn a_pre_release_of_the_sdk_counts_as_its_release() {
    let dir = Folder::new("pre");
    dir.plugin("acme.fits", |_| {});
    let opts = LoadOptions {
        sdk_version: Some("0.1.0-alpha.7".parse().expect("a version")),
        manifest_cache: None,
    };
    let reg = NodeRegistry::load_with(Vec::new(), std::slice::from_ref(&dir.0), &opts);
    assert_eq!(active(&reg.expect("load")), ["acme.fits"]);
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
