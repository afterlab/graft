//! Plugin discovery and the node catalog. Lists and type-checks nodes without starting Python.

use leaxer_types::*;
use std::{collections::BTreeMap, path::{Path, PathBuf}, sync::Arc};

#[derive(Clone, Debug)]
pub struct LoadedPlugin {
    pub manifest: Arc<PluginManifest>,
    /// Plugin root (contains `leaxer-plugin.json`). `None` for built-in Rust plugins.
    pub root: Option<PathBuf>,
    /// plugin version + code hash + environment lock hash; part of every cache key.
    pub impl_hash: String,
}

#[derive(Clone, Debug, Default)]
pub struct NodeRegistry {
    plugins: BTreeMap<PluginName, LoadedPlugin>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct NodeSummary {
    /// Full type id: `leaxer.core@1.0/Sampler`.
    pub ty: String,
    pub title: String,
    pub category: String,
    pub description: String,
    /// `model: Model<A>, positive: Conditioning<A>, … -> latent: Latent<A>`.
    pub signature: String,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct NodeQuery {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub category: Option<String>,
    /// Only nodes with an input that accepts this type (text form).
    #[serde(default)]
    pub accepts: Option<String>,
    /// Only nodes with an output of this type.
    #[serde(default)]
    pub produces: Option<String>,
    #[serde(default)]
    pub limit: Option<u32>,
}

impl NodeRegistry {
    /// Built-in Rust plugins plus every plugin directory found under `roots`.
    pub fn load(builtin: Vec<PluginManifest>, roots: &[PathBuf]) -> Result<Self, RegistryError> {
        let _ = (builtin, roots);
        todo!("core lane")
    }
    pub fn plugins(&self) -> impl Iterator<Item = &LoadedPlugin> {
        self.plugins.values()
    }
    /// Same major, highest installed minor ≥ requested.
    pub fn resolve(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let _ = ty;
        todo!("core lane")
    }
    pub fn search(&self, q: &NodeQuery) -> Vec<NodeSummary> {
        let _ = q;
        todo!("core lane")
    }
    pub fn arch(&self, id: &ArchId) -> Option<&ArchSpec> {
        let _ = id;
        todo!("core lane")
    }
}

impl leaxer_graph::SpecSource for NodeRegistry {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        self.resolve(ty)
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        self.arch(arch).and_then(|a| a.parent.clone())
    }
}

/// Loads `<root>/leaxer-plugin.json`.
pub fn read_manifest(root: &Path) -> Result<PluginManifest, RegistryError> {
    let text = std::fs::read_to_string(root.join("leaxer-plugin.json"))?;
    Ok(serde_json::from_str(&text)?)
}

#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("manifest: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Invalid(String),
}

