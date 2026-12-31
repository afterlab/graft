//! Plugin discovery and the node catalog. Lists and type-checks nodes without starting Python.

mod code_hash;
mod discover;
mod impl_hash;
mod load;
mod manifest;
pub mod search;
mod shared;

pub use code_hash::{pyproject_newer, pyproject_newer_than, python_code_hash};
pub use discover::{
    MANIFEST_FILE, PluginManifestFile, cached_manifest_path, plugin_dirs, read_manifest,
    read_manifest_checked, read_plugin_manifest,
};
pub(crate) use impl_hash::{builtin_impl_hash, running_hash, source_tree_hash};
pub use impl_hash::{impl_hash, lock_hash};
pub use load::{LoadOptions, is_plugin_name};
pub use shared::SharedRegistry;

use graft_types::*;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

#[derive(Clone, Debug)]
pub struct LoadedPlugin {
    pub manifest: Arc<PluginManifest>,
    /// Plugin root (contains `graft-plugin.json`). `None` for built-in Rust plugins.
    pub root: Option<PathBuf>,
    /// Version, code and environment lock of the plugin, and for a Python plugin the code of the SDK and of the
    /// plugins it requires; part of every cache key.
    pub impl_hash: String,
}

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// Something about the installed plugins the user should be able to see (UI diagnostics, `graft
/// nodes`): a plugin that was disabled and why, a shadowed version, a stale manifest.
#[derive(
    Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct PluginDiagnostic {
    pub severity: Severity,
    pub plugin: Option<PluginName>,
    /// The plugin folder the message is about (`None` for built-in plugins and general notes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<PathBuf>,
    pub message: String,
}

/// A plugin that was found but is not active.
#[derive(Clone, Debug)]
pub struct DisabledPlugin {
    pub name: PluginName,
    pub version: semver::Version,
    pub root: Option<PathBuf>,
    pub reason: String,
}

/// A node type implemented by a bundled graph (`subgraph_nodes` in the manifest).
#[derive(Clone, Debug)]
pub struct SubgraphNode {
    pub plugin: PluginName,
    pub id: String,
    pub version: NodeVersion,
    /// What the manifest says of it: its migrations and former ids.
    pub spec: SubgraphNodeSpec,
    /// Absolute path of the graph document inside the plugin folder.
    pub file: PathBuf,
    /// The parsed document (read once at load, its nodes brought up to date); its root `interface` is the
    /// node's ports.
    pub doc: Arc<graft_graph::GraphDoc>,
}

#[derive(Clone, Debug, Default)]
pub struct NodeRegistry {
    plugins: BTreeMap<PluginName, LoadedPlugin>,
    /// Every installed version of each node type, oldest first.
    nodes: BTreeMap<(PluginName, String), Vec<Arc<NodeSpec>>>,
    /// Ids nodes and subgraph nodes had before (`aliases`) → the id now. An id in use is never one of them.
    renamed: BTreeMap<(PluginName, String), String>,
    archs: ArchRegistry,
    subgraph_nodes: Vec<SubgraphNode>,
    disabled: Vec<DisabledPlugin>,
    diagnostics: Vec<PluginDiagnostic>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct NodeSummary {
    /// Full type id: `graft.core@1.0/Sampler`.
    pub ty: String,
    pub title: String,
    pub category: String,
    pub description: String,
    /// `model: Model<A>, positive: Conditioning<A>, … -> latent: Latent<A>`.
    pub signature: String,
    /// Ids the node had before.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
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

pub use crate::RegistryError;

impl NodeRegistry {
    /// Built-in Rust plugins plus every plugin directory found under `roots`. A plugin that cannot
    /// be used (bad manifest, missing requirement, version clash) is left out and reported in
    /// [`Self::diagnostics`]; it never fails the load.
    pub fn load(builtin: Vec<PluginManifest>, roots: &[PathBuf]) -> Result<Self, RegistryError> {
        Self::load_with(builtin, roots, &LoadOptions::default())
    }

    pub fn plugins(&self) -> impl Iterator<Item = &LoadedPlugin> {
        self.plugins.values()
    }
    pub fn plugin(&self, name: &PluginName) -> Option<&LoadedPlugin> {
        self.plugins.get(name)
    }
    pub fn disabled(&self) -> &[DisabledPlugin] {
        &self.disabled
    }
    pub fn diagnostics(&self) -> &[PluginDiagnostic] {
        &self.diagnostics
    }
    /// Adds a note about the installation as a whole (the built-in packs were not found).
    pub fn push_diagnostic(&mut self, d: PluginDiagnostic) {
        self.diagnostics.push(d);
    }
    pub fn subgraph_nodes(&self) -> &[SubgraphNode] {
        &self.subgraph_nodes
    }
    pub fn archs(&self) -> &ArchRegistry {
        &self.archs
    }

    /// The model detection rules of every loaded plugin, in plugin name order (built-ins first).
    pub fn model_rules(&self) -> Vec<crate::models::PluginModelRule> {
        self.plugins()
            .flat_map(|p| {
                p.manifest
                    .model_rules
                    .iter()
                    .map(|spec| crate::models::PluginModelRule {
                        plugin: p.manifest.name.clone(),
                        spec: spec.clone(),
                    })
            })
            .collect()
    }

    /// The models every loaded plugin declares for download (`PluginManifest.models`), plugin name order.
    pub fn declared_models(&self) -> Vec<(graft_types::PluginName, graft_types::DeclaredModel)> {
        self.plugins()
            .flat_map(|p| {
                p.manifest
                    .models
                    .iter()
                    .map(|m| (p.manifest.name.clone(), m.clone()))
            })
            .collect()
    }

    /// The cards of every loaded plugin (`PluginManifest.cards`), plugin name order.
    pub fn model_cards(&self) -> Vec<(graft_types::PluginName, graft_types::ModelCard)> {
        self.plugins()
            .flat_map(|p| {
                let cards = p.manifest.cards.iter();
                cards.map(|c| (p.manifest.name.clone(), c.clone()))
            })
            .collect()
    }

    /// Same major, highest installed minor ≥ requested; a former id of a node means that node.
    pub fn resolve(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin {
            plugin,
            version,
            name,
        } = &graft_graph::current_type(self, ty)
        else {
            return None;
        };
        self.versions(plugin, name)
            .into_iter()
            .filter(|s| s.version.major == version.major && s.version.minor >= version.minor)
            .max_by_key(|s| s.version.minor)
    }

    /// Every installed version of one node type, oldest first.
    pub fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        self.nodes
            .get(&(plugin.clone(), name.to_owned()))
            .cloned()
            .unwrap_or_default()
    }

    /// Every node's newest version, in plugin then name order.
    pub fn latest_nodes(&self) -> impl Iterator<Item = (&PluginName, &Arc<NodeSpec>)> {
        self.nodes
            .iter()
            .filter_map(|((p, _), v)| v.last().map(|s| (p, s)))
    }

    /// The node specs of every plugin subgraph node (`FaceDetailer`): what its document's interface implies, placed
    /// by the document's meta. `models` types the ports that read model files.
    pub fn subgraph_specs(
        &self,
        models: &dyn graft_graph::ModelTypes,
    ) -> Vec<(PluginName, Arc<NodeSpec>)> {
        self.subgraph_nodes
            .iter()
            .filter_map(|s| {
                let ty = NodeTypeRef::Plugin {
                    plugin: s.plugin.clone(),
                    version: s.version,
                    name: s.id.clone(),
                };
                graft_graph::resolve_spec(self, models, &ty).map(|spec| (s.plugin.clone(), spec))
            })
            .collect()
    }

    /// Every node a query matches, plugin subgraph nodes included; a type filter that does not parse is an error.
    pub fn try_search(
        &self,
        q: &NodeQuery,
        models: &dyn graft_graph::ModelTypes,
    ) -> Result<Vec<NodeSummary>, RegistryError> {
        search::run(self, q, models)
    }

    pub fn arch(&self, id: &ArchId) -> Option<&ArchSpec> {
        self.archs.get(id).map(|e| &e.spec)
    }
}

impl graft_graph::SpecSource for NodeRegistry {
    /// Exactly this version; see [`NodeRegistry::resolve`] for the compatible-minor rule.
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin {
            plugin,
            version,
            name,
        } = ty
        else {
            return None;
        };
        self.versions(plugin, name)
            .into_iter()
            .find(|s| s.version == *version)
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        self.archs.parent(arch)
    }
    fn latent(&self, arch: &ArchId) -> Option<LatentSpec> {
        let mut at = Some(arch.clone());
        // An id has at most a few dotted parts, so the chain of parents is short.
        for _ in 0..8 {
            let id = at?;
            if let Some(l) = self.arch(&id).and_then(|a| a.latent.clone()) {
                return Some(l);
            }
            at = self.archs.parent(&id);
        }
        None
    }
    fn sampling(&self, arch: &ArchId) -> Option<ArchSampling> {
        self.archs.sampling(arch)
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        NodeRegistry::versions(self, plugin, name)
    }
    fn subgraph_versions(&self, plugin: &PluginName, name: &str) -> Vec<SubgraphNodeSpec> {
        self.subgraph_nodes
            .iter()
            .filter(|s| &s.plugin == plugin && s.id == name)
            .map(|s| s.spec.clone())
            .collect()
    }
    fn renamed(&self, plugin: &PluginName, name: &str) -> Option<String> {
        self.renamed
            .get(&(plugin.clone(), name.to_owned()))
            .cloned()
    }
    fn loaders(&self, kind: &ModelKind) -> Vec<(PluginName, Arc<NodeSpec>)> {
        let takes = |p: &PortSpec| matches!(p.ty.concrete(), Some(Type::ModelFile(k) | Type::ModelDir(k)) if k == kind);
        self.latest_nodes()
            .filter(|(_, s)| s.inputs.iter().any(takes))
            .map(|(p, s)| (p.clone(), s.clone()))
            .collect()
    }
    /// Same major, highest installed minor ≥ requested (like [`NodeRegistry::resolve`]).
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<graft_graph::GraphDoc>> {
        let NodeTypeRef::Plugin {
            plugin,
            version,
            name,
        } = ty
        else {
            return None;
        };
        self.subgraph_nodes
            .iter()
            .filter(|s| {
                &s.plugin == plugin
                    && s.id == *name
                    && s.version.major == version.major
                    && s.version.minor >= version.minor
            })
            .max_by_key(|s| s.version.minor)
            .map(|s| s.doc.clone())
    }
}
