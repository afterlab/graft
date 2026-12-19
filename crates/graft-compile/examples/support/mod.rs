//! Sources for the compile demo: the real node registry (the generated plugin manifests under
//! `python/plugins`, or the plugin folder given with `--plugins <dir>`, plus the `graft-std` primitives
//! and flow nodes and the demo-only `graft.demo` pack) and a fixture model registry (placeholder names,
//! no files).

use graft_compile::{ModelResolver, ResolvedModel};
use graft_graph::{GraphDoc, SpecSource};
use graft_registry::NodeRegistry;
use graft_types::*;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples/fixtures")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub fn graph(name: &str) -> GraphDoc {
    GraphDoc::load(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

pub fn contract_example(name: &str) -> GraphDoc {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/contracts/examples")
        .join(name);
    GraphDoc::load(&std::fs::read_to_string(&path).expect("contract example"))
        .expect("contract example parses")
}

fn manifest(name: &str) -> PluginManifest {
    serde_json::from_str(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

pub struct Specs {
    pub registry: NodeRegistry,
}

impl Specs {
    /// `plugins`: the plugin folder to read generated manifests from (default: this checkout's).
    pub fn load(plugins: Option<PathBuf>) -> Self {
        // `graft.demo` holds demo-only nodes (a side effect, a `cache: none` node, a viewer).
        let builtin = vec![
            graft_std::std_manifest(),
            graft_std::flow_manifest(),
            manifest("graft-demo.fixture.json"),
        ];
        let roots = vec![plugins.unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins")
        })];
        Self {
            registry: NodeRegistry::load(builtin, &roots).expect("plugin roots are readable"),
        }
    }

    /// Every node type the registry holds, with its plugin and version.
    pub fn node_table(&self) -> Vec<String> {
        self.registry
            .latest_nodes()
            .map(|(p, s)| format!("{p}@{}/{}", s.version, s.id))
            .collect()
    }

    pub fn impl_hashes(&self) -> BTreeMap<PluginName, String> {
        self.registry
            .plugins()
            .map(|p| (p.manifest.name.clone(), p.impl_hash.clone()))
            .collect()
    }

    /// The environment group each Python plugin declares (the supervisor's plan in the app).
    pub fn environments(&self) -> BTreeMap<PluginName, String> {
        self.registry
            .plugins()
            .filter_map(|p| {
                Some((
                    p.manifest.name.clone(),
                    p.manifest.environment.as_ref()?.group.clone(),
                ))
            })
            .collect()
    }
}

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        self.registry.spec(ty)
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        self.registry.arch_parent(arch)
    }
    fn latent(&self, arch: &ArchId) -> Option<LatentSpec> {
        self.registry.latent(arch)
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        SpecSource::versions(&self.registry, plugin, name)
    }
    fn subgraph_versions(&self, plugin: &PluginName, name: &str) -> Vec<SubgraphNodeSpec> {
        self.registry.subgraph_versions(plugin, name)
    }
    fn renamed(&self, plugin: &PluginName, name: &str) -> Option<String> {
        self.registry.renamed(plugin, name)
    }
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<GraphDoc>> {
        self.registry.subgraph_node(ty)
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
        let sha256 = Sha256::new(blake3::hash(m.name.as_bytes()).to_hex());
        let arch = if m.name.contains("schnell") {
            Some(ArchId::new("flux1.schnell"))
        } else {
            m.arch.clone()
        };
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
        Some(ResolvedModel {
            sha256,
            size,
            arch,
            path: PathBuf::from(&m.name),
            capabilities,
        })
    }
}

/// The editor's view of the same placeholder models.
impl graft_graph::ModelTypes for Models {
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId> {
        self.resolve(model).and_then(|m| m.arch)
    }
}
