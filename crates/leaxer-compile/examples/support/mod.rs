//! Sources for the compile demo: the real node registry (generated plugin manifests under
//! `python/plugins`, or the plugin folder given with `--plugins <dir>`) layered over fixture manifests
//! for the nodes not declared yet, a fixture model registry (placeholder names, no files) and a small
//! folder for the primitives the demos use.

use leaxer_compile::{Folder, ModelResolver, PlanNode, ResolvedModel};
use leaxer_graph::{GraphDoc, SpecSource};
use leaxer_registry::NodeRegistry;
use leaxer_types::*;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/fixtures").join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub fn graph(name: &str) -> GraphDoc {
    GraphDoc::load(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

pub fn contract_example(name: &str) -> GraphDoc {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/contracts/examples").join(name);
    GraphDoc::load(&std::fs::read_to_string(&path).expect("contract example")).expect("contract example parses")
}

fn manifest(name: &str) -> PluginManifest {
    serde_json::from_str(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

pub struct Specs {
    pub registry: NodeRegistry,
    fixture: Vec<(PluginName, Arc<NodeSpec>)>,
    face_detailer: Arc<GraphDoc>,
}

/// The core catalog fixture, one manifest per catalog section (each file stays small).
const CORE_FIXTURES: [&str; 3] = ["leaxer-core-loaders.fixture.json", "leaxer-core-conditioning-latent.fixture.json", "leaxer-core-image-mask.fixture.json"];

impl Specs {
    /// `plugins`: the plugin folder to read generated manifests from (default: this checkout's).
    pub fn load(plugins: Option<PathBuf>) -> Self {
        // `leaxer.demo` holds demo-only nodes (a side effect, a `cache: none` node, a viewer).
        let builtin = vec![manifest("leaxer-std.fixture.json"), manifest("leaxer-flow.fixture.json"), manifest("leaxer-demo.fixture.json")];
        let roots = vec![plugins.unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins"))];
        let registry = NodeRegistry::load(builtin, &roots).expect("plugin roots are readable");
        let mut fixture = Vec::new();
        for m in CORE_FIXTURES.into_iter().chain(["leaxer-detect.fixture.json"]).map(manifest) {
            fixture.extend(m.nodes.into_iter().map(|s| (m.name.clone(), Arc::new(s))));
        }
        Self { registry, fixture, face_detailer: Arc::new(graph("face_detailer.leaxer.json")) }
    }

    /// Where each node type the demos use comes from.
    pub fn origin_table(&self) -> Vec<(String, &'static str)> {
        let mut out: Vec<(String, &'static str)> =
            self.registry.latest_nodes().map(|(p, s)| (format!("{p}@{}/{}", s.version, s.id), "registry")).collect();
        for (p, s) in &self.fixture {
            if self.registry.versions(p, &s.id).is_empty() {
                out.push((format!("{p}@{}/{}", s.version, s.id), "fixture"));
            }
        }
        let fd = NodeTypeRef::Plugin { plugin: PluginName::new("leaxer.detect"), version: NodeVersion { major: 1, minor: 0 }, name: "FaceDetailer".into() };
        let from = if self.registry.subgraph_node(&fd).is_some() { "registry document" } else { "fixture document" };
        out.push(("leaxer.detect@1.0/FaceDetailer (subgraph node)".into(), from));
        out
    }

    pub fn impl_hashes(&self) -> BTreeMap<PluginName, String> {
        self.registry.plugins().map(|p| (p.manifest.name.clone(), p.impl_hash.clone())).collect()
    }

    /// The environment group each Python plugin declares (the supervisor's plan in the app).
    pub fn environments(&self) -> BTreeMap<PluginName, String> {
        self.registry.plugins().filter_map(|p| Some((p.manifest.name.clone(), p.manifest.environment.as_ref()?.group.clone()))).collect()
    }
}

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        self.registry.spec(ty).or_else(|| {
            let NodeTypeRef::Plugin { plugin, version, name } = ty else { return None };
            self.fixture.iter().find(|(p, s)| p == plugin && s.id == *name && s.version == *version).map(|(_, s)| s.clone())
        })
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        self.registry.arch_parent(arch)
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        let real = SpecSource::versions(&self.registry, plugin, name);
        if !real.is_empty() {
            return real;
        }
        self.fixture.iter().filter(|(p, s)| p == plugin && s.id == name).map(|(_, s)| s.clone()).collect()
    }
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<GraphDoc>> {
        self.registry.subgraph_node(ty).or_else(|| match ty {
            NodeTypeRef::Plugin { plugin, name, .. } if plugin.as_str() == "leaxer.detect" && name == "FaceDetailer" => Some(self.face_detailer.clone()),
            _ => None,
        })
    }
}

/// Placeholder model names resolve to stable fake hashes; `schnell` in a name means a FLUX.1 schnell
/// transformer, `decoder-only` a VAE without an encoder, `missing` a file that is not installed.
pub struct Models;

impl ModelResolver for Models {
    fn resolve(&self, m: &ModelRef) -> Option<ResolvedModel> {
        if m.name.contains("missing") {
            return None;
        }
        let sha256 = Sha256::new(blake3::hash(m.name.as_bytes()).to_hex().to_string());
        let arch = if m.name.contains("schnell") { Some(ArchId::new("flux1.schnell")) } else { m.arch.clone() };
        let size: u64 = match m.kind.as_str() {
            "checkpoint" => 6_938_000_000,
            "diffusion_model" => 12_700_000_000,
            "text_encoder" if m.name.contains("t5") => 5_100_000_000,
            "text_encoder" => 246_000_000,
            "vae" => 335_000_000,
            "lora" => 228_000_000,
            "sam" => 375_000_000,
            _ => 67_000_000,
        };
        let capabilities = match m.kind.as_str() {
            "vae" | "checkpoint" if m.name.contains("decoder-only") => vec!["decoder".to_owned()],
            "vae" | "checkpoint" => vec!["decoder".to_owned(), "encoder".to_owned()],
            _ => Vec::new(),
        };
        Some(ResolvedModel { sha256, size, arch, path: PathBuf::from(&m.name), capabilities })
    }
}

/// The editor's view of the same placeholder models.
impl leaxer_graph::ModelTypes for Models {
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId> {
        self.resolve(model).and_then(|m| m.arch)
    }
}

/// Folds the primitives the demos use; `leaxer-std` (K5) provides the real folder.
pub struct DemoFolder;

fn text(v: Option<&ConstValue>) -> Option<String> {
    match v? {
        ConstValue::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// Variadic instances `name.N` in index order.
fn variadic<'a>(inputs: &'a BTreeMap<PortName, ConstValue>, name: &str) -> Vec<&'a ConstValue> {
    let mut items: Vec<(u32, &ConstValue)> = inputs.iter().filter(|(p, _)| p.base() == name).filter_map(|(p, v)| Some((p.variadic_index()?, v))).collect();
    items.sort_by_key(|(i, _)| *i);
    items.into_iter().map(|(_, v)| v).collect()
}

impl Folder for DemoFolder {
    fn fold(&self, node: &PlanNode, inputs: &BTreeMap<PortName, ConstValue>) -> Result<Option<BTreeMap<PortName, ConstValue>>, String> {
        Ok(self.fold_known(node, inputs))
    }

    fn want(&self, node: &PlanNode, eager: &BTreeMap<PortName, ConstValue>) -> Option<Vec<PortName>> {
        match (node.spec.id.as_str(), eager.get(&PortName::new("index"))) {
            ("Switch", Some(ConstValue::Int(i))) => Some(vec![PortName::new(format!("values.{i}"))]),
            _ => None,
        }
    }
}

impl DemoFolder {
    fn fold_known(&self, node: &PlanNode, inputs: &BTreeMap<PortName, ConstValue>) -> Option<BTreeMap<PortName, ConstValue>> {
        let get = |p: &str| inputs.get(&PortName::new(p));
        let (port, value) = match node.spec.id.as_str() {
            "Int" | "Float" | "String" | "Bool" => ("value", get("value")?.clone()),
            "Seed" => ("seed", get("seed")?.clone()),
            "StringConcat" => {
                let parts: Option<Vec<String>> = variadic(inputs, "parts").into_iter().map(|v| text(Some(v))).collect();
                ("text", ConstValue::String(parts?.join(&text(get("separator")).unwrap_or_default())))
            }
            "MakeList" => ("list", ConstValue::List(variadic(inputs, "items").into_iter().cloned().collect())),
            "Switch" => {
                let ConstValue::Int(i) = get("index")? else { return None };
                ("value", get(&format!("values.{i}"))?.clone())
            }
            _ => return None,
        };
        Some(BTreeMap::from([(PortName::new(port), value)]))
    }
}
