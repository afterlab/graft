//! What a model file is to a workflow stays what it was when the workflow was saved, whatever rules come later.

use super::*;
use crate::{LoadOptions, NodeRegistry};
use graft_graph::{GraphDoc, ModelTypes, Session};
use serde_json::json;
use std::{path::Path, sync::Arc};

const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("graft-identity-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("models")).expect("a folder");
        Self(dir)
    }

    /// A safetensors file with these F16 tensors.
    fn file(&self, name: &str, tensors: &[(&str, &[u64])]) {
        let mut header = serde_json::Map::new();
        let mut at = 0u64;
        for (name, shape) in tensors {
            let end = at + shape.iter().product::<u64>() * 2;
            let tensor = json!({"dtype": "F16", "shape": shape, "data_offsets": [at, end]});
            header.insert((*name).to_owned(), tensor);
            at = end;
        }
        let text = serde_json::Value::Object(header).to_string();
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(text.as_bytes());
        out.resize(out.len() + at as usize, 0);
        let path = self.0.join("models").join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("a folder");
        std::fs::write(path, out).expect("a file");
    }

    /// The model registry under these rules, scanned.
    fn models(&self, rules: &[PluginModelRule]) -> ModelRegistry {
        let root = ModelRoot {
            path: self.0.join("models"),
            layout: RootLayout::Comfy,
            read_only: true,
        };
        let models = ModelRegistry::open(vec![root], self.0.join("index.json")).expect("open");
        models.set_plugin_rules(rules.to_vec());
        models.scan().expect("scan");
        models
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn rule(plugin: &str, kind: &str, arch: &str, tensors: &[&str]) -> PluginModelRule {
    let tensors: Vec<_> = tensors.iter().map(|t| json!({"name": t})).collect();
    let spec = json!({"kind": kind, "arch": arch, "tensors": tensors});
    PluginModelRule {
        plugin: PluginName::new(plugin),
        spec: serde_json::from_value(spec).expect("a rule"),
    }
}

/// The toy plugin of the plugin guide and the core pack, their own rules, and the toy model's file.
fn toy(home: &Home) -> (Arc<NodeRegistry>, Vec<PluginModelRule>) {
    let roots = ["python/plugins", "examples/plugins"].map(|p| Path::new(REPO).join(p));
    let opts = LoadOptions::default();
    let nodes = NodeRegistry::load_with(Vec::new(), &roots, &opts).expect("load");
    let rules = nodes.model_rules();
    home.file(
        "toy/toy-denoiser.safetensors",
        &[
            ("smooth.weight", &[3, 1, 3, 3]),
            ("mix.out.weight", &[3, 8]),
        ],
    );
    (Arc::new(nodes), rules)
}

/// What validation refuses in the toy example, with the file reference its loader holds changed by `edit`.
fn refused(
    nodes: &Arc<NodeRegistry>,
    models: ModelRegistry,
    edit: impl FnOnce(&mut serde_json::Value),
) -> Vec<String> {
    let file = Path::new(REPO).join("examples/plugins/toy-diffusion/toy-basic.graft");
    let text = std::fs::read_to_string(file).expect("the example");
    let mut doc: serde_json::Value = serde_json::from_str(&text).expect("json");
    edit(&mut doc["nodes"]["n_load"]["inputs"]["file"]["value"]);
    let doc = GraphDoc::load(&doc.to_string()).expect("a document");
    let (session, _) = Session::new(doc, nodes.clone(), Arc::new(models));
    let found = session.validate().0;
    found
        .iter()
        .filter(|d| d.severity == graft_graph::Severity::Error)
        .map(|d| format!("{}: {}", d.code, d.message))
        .collect()
}

/// A plugin installed later (its name sorts first) claims the toy model's file too.
#[test]
fn a_later_rule_does_not_take_a_file_from_a_saved_workflow() {
    let home = Home::new("later");
    let (nodes, mut rules) = toy(&home);
    assert_eq!(refused(&nodes, home.models(&rules), |_| {}), [""; 0]);
    let tensors = ["smooth.weight", "mix.out.weight"];
    rules.insert(0, rule("aaa.fam", "toy_denoiser", "aaa_fam", &tensors));
    assert_eq!(refused(&nodes, home.models(&rules), |_| {}), [""; 0]);
    // Written by hand or by an agent, without the architecture: the one the loader's outputs can have.
    let bare = |v: &mut serde_json::Value| {
        v.as_object_mut().expect("a reference").remove("arch");
    };
    assert_eq!(refused(&nodes, home.models(&rules), bare), [""; 0]);
}

/// A rule of a later Graft claims a file only a plugin knew: workflows of both open.
#[test]
fn a_later_built_in_rule_keeps_the_plugins_answer() {
    let home = Home::new("builtin");
    // Graft's own rules know this one as the FLUX.1 autoencoder.
    home.file(
        "vae/acme.safetensors",
        &[("decoder.conv_in.weight", &[512, 16, 3, 3])],
    );
    let models = home.models(&[rule(
        "acme.vae",
        "vae",
        "acme_vae",
        &["decoder.conv_in.weight"],
    )]);
    let saved = |arch: Option<&str>| {
        let m = json!({"name": "vae/acme.safetensors", "kind": "vae", "arch": arch});
        let m: ModelRef = serde_json::from_value(m).expect("a reference");
        models.arch_of(&m).map(|a| a.to_string())
    };
    assert_eq!(saved(Some("acme_vae")).as_deref(), Some("acme_vae"));
    assert_eq!(saved(Some("flux1")).as_deref(), Some("flux1"));
    // Graft's own rules come first where nothing was saved, or what the file never was.
    assert_eq!(saved(None).as_deref(), Some("flux1"));
    assert_eq!(saved(Some("sdxl")).as_deref(), Some("flux1"));
    let listed = |arch: &str| {
        let q = json!({"kind": "vae", "arch": arch});
        models
            .list(&serde_json::from_value(q).expect("a query"))
            .len()
    };
    assert_eq!(
        (listed("acme_vae"), listed("flux1"), listed("sdxl")),
        (1, 1, 0)
    );
}

fn names(d: &Detected) -> (Vec<String>, Vec<String>) {
    let name = |d: &Detected| {
        let what = d.arch.as_ref().map(|a| a.to_string()).or(d.subtype.clone());
        format!("{} {}", d.kind, what.unwrap_or_default())
    };
    (
        d.identities().map(name).collect(),
        d.offered().map(name).collect(),
    )
}

/// A file is offered as what each source calls it first; the rest stays for workflows that hold it.
#[test]
fn a_new_node_is_offered_the_first_answer_of_each_source() {
    let home = Home::new("offered");
    home.file(
        "acme/net.safetensors",
        &[("w.weight", &[2]), ("extra.weight", &[2])],
    );
    let of = |rules: &[PluginModelRule]| {
        let all = home.models(rules).list(&ModelQuery::default());
        names(&all[0].detected)
    };
    let [one, other] = [["w.weight"], ["extra.weight"]];
    // Two plugins: both. One plugin that named it anew in a later version: the new name, the old one kept.
    let (all, offered) = of(&[
        rule("a.x", "net", "xx", &one),
        rule("b.y", "net", "yy", &one),
    ]);
    assert_eq!((&all, all.len()), (&offered, 2));
    let (all, offered) = of(&[
        rule("a.x", "net", "new", &other),
        rule("a.x", "net", "old", &one),
    ]);
    assert_eq!(
        (all, offered),
        (
            vec!["net new".into(), "net old".into()],
            vec!["net new".into()]
        )
    );
    // A child architecture is the file, its family what it was before that rule.
    let (all, offered) = of(&[
        rule("a.x", "net", "fam", &one),
        rule("b.y", "net", "fam.kid", &other),
    ]);
    assert_eq!(
        (all, offered),
        (
            vec!["net fam.kid".into(), "net fam".into()],
            vec!["net fam.kid".into()]
        )
    );
}

/// An open slot of a new node takes the file as what the loader's own plugin calls it.
#[test]
fn an_open_slot_takes_the_loaders_own_answer() {
    let home = Home::new("slot");
    home.file("acme/net.safetensors", &[("w.weight", &[2])]);
    let rules = ["aaa.first", "acme.own"].map(|p| {
        let arch = p.replace('.', "_");
        rule(p, "net", &arch, &["w.weight"])
    });
    let models = home.models(&rules).list(&ModelQuery::default());
    let mut doc: GraphDoc = serde_json::from_value(json!({
        "format": "graft.graph", "version": 1, "id": "d",
        "nodes": {"n": {"type": "acme.own@1.0/LoadNet", "inputs": {"file": {"value": {"name": "*.safetensors", "kind": "net"}}}}}
    }))
    .expect("a document");
    assert_eq!(fill_open_slots(&mut doc, &models), 1);
    let saved = serde_json::to_value(&doc).expect("json");
    assert_eq!(
        saved["nodes"]["n"]["inputs"]["file"]["value"]["arch"],
        "acme_own"
    );
}

/// A download only its plugin's declaration named, and a rule that comes later.
#[test]
fn a_later_rule_keeps_what_the_download_was_declared_as() {
    let home = Home::new("declared");
    let declared = |arch: &str| -> DeclaredModel {
        let m = json!({"id": "net", "title": "Net", "kind": "net", "arch": arch, "source": {"type": "url"},
            "files": [{"path": "net.safetensors", "url": "https://example.com/net.safetensors", "sha256": "ab".repeat(32), "size": 4}]});
        serde_json::from_value(m).expect("a declared model")
    };
    let plugin = PluginName::new("acme.own");
    let name = DeclaredEntry::new(plugin.clone(), declared("acme_own")).name;
    home.file(&name, &[("w.weight", &[2])]);
    let arch = |rules: &[PluginModelRule], said: &str| {
        let models = home.models(rules);
        models.set_declared(vec![(plugin.clone(), declared(said))]);
        assert_eq!(models.declared().len(), 1);
        models.scan().expect("scan");
        let m = json!({"name": name, "kind": "net", "arch": said});
        let m: ModelRef = serde_json::from_value(m).expect("a reference");
        models
            .arch_of(&m)
            .map(|a| a.to_string())
            .unwrap_or_default()
    };
    let later = rule("graft.core", "net", "core.net", &["w.weight"]);
    assert_eq!(arch(&[], "acme_own"), "acme_own");
    assert_eq!(arch(std::slice::from_ref(&later), "acme_own"), "acme_own");
    // A declaration that only says less than the rule does changes nothing.
    assert_eq!(arch(&[later], "core"), "core.net");
}

/// A loader is not the wrong one for a file that its plugin's rule claims beside Graft's.
#[test]
fn a_file_fits_the_loader_of_everything_it_is() {
    let home = Home::new("fits");
    home.file(
        "vae/acme.safetensors",
        &[("decoder.conv_in.weight", &[512, 16, 3, 3])],
    );
    let models = home.models(&[rule(
        "acme.vae",
        "vae",
        "acme_vae",
        &["decoder.conv_in.weight"],
    )]);
    let m = json!({"name": "vae/acme.safetensors", "kind": "vae"});
    let m: ModelRef = serde_json::from_value(m).expect("a reference");
    for (arch, fits) in [("flux1", true), ("acme_vae", true), ("sdxl", false)] {
        assert_eq!(models.fits(&m, &ArchId::new(arch)), Some(fits), "{arch}");
    }
}
