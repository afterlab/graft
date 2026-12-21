//! What a session needs to know about the installed plugins and the model registry. The registry
//! crates implement these; tests and demos use fixtures.

use crate::{GraphDoc, Node};
use graft_types::*;
use std::sync::Arc;

/// Read-only view of node specs the session needs for type checking edits. Implemented by
/// `graft_registry::NodeRegistry`.
pub trait SpecSource: Send + Sync {
    /// The spec of exactly this version.
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>>;
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId>;
    /// The latent an architecture samples: its own, or its nearest parent's.
    fn latent(&self, arch: &ArchId) -> Option<LatentSpec> {
        let _ = arch;
        None
    }
    /// The Sampler settings that fit an architecture's models: its own, or its nearest parent's.
    fn sampling(&self, arch: &ArchId) -> Option<ArchSampling> {
        let _ = arch;
        None
    }
    /// Every installed version of one node type. A document written against an older minor resolves
    /// to the newest installed spec of the same major; an older major runs the declared migrations
    /// ([`crate::migrate`]).
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        let _ = (plugin, name);
        Vec::new()
    }
    /// Every installed version of a subgraph-implemented node type, as its manifest declares it.
    fn subgraph_versions(&self, plugin: &PluginName, name: &str) -> Vec<SubgraphNodeSpec> {
        let _ = (plugin, name);
        Vec::new()
    }
    /// The id the plugin's node (or subgraph node) that was called `name` before has now (`aliases`).
    fn renamed(&self, plugin: &PluginName, name: &str) -> Option<String> {
        let _ = (plugin, name);
        None
    }
    /// The newest version of every installed node with an input for a file of this kind.
    fn loaders(&self, kind: &ModelKind) -> Vec<(PluginName, Arc<NodeSpec>)> {
        let _ = kind;
        Vec::new()
    }
    /// The graph document of a subgraph-implemented node type (`subgraph_nodes` in a manifest, e.g.
    /// `FaceDetailer`), same major and the highest installed minor at or above the requested one.
    /// Its root `interface` is the node's ports; the compiler inlines its nodes.
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<GraphDoc>> {
        let _ = ty;
        None
    }
}

/// No model registry: an architecture only a model file would give stays open.
pub(crate) struct NoModels;

impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

/// How a referenced model file stands in the registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelStatus {
    Present,
    /// No file with this hash or name is installed (`model.missing`).
    Missing,
    /// A file with this name exists but with a different hash (`model.hash_changed`).
    HashChanged,
    /// Found, but of a kind or architecture the prototype does not run; the text is the registry's
    /// fingerprint (`model.unsupported`).
    Unsupported(String),
}

/// A model a plugin declares for download (`PluginManifest.models`).
#[derive(
    Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
pub struct DeclaredModelRef {
    pub plugin: String,
    pub model: String,
    /// Its title (`Qwen3-VL-8B text encoder`), for "needs …" when a pattern reference finds no file.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
}

/// The loader a model file is chosen on: what decides between the architectures one file has when the workflow
/// saved none of them.
#[derive(Clone, Debug, Default)]
pub struct Loader {
    pub plugin: Option<PluginName>,
    /// The architectures its input and its type variable take; empty for any.
    pub archs: Vec<ArchId>,
}

impl Loader {
    /// The loader `ty` whose variable `of` is bound by its model input `port`; `text` gives the text another of its
    /// inputs holds.
    pub fn new(
        ty: &NodeTypeRef,
        spec: &NodeSpec,
        of: &TypeParam,
        port: &PortName,
        text: impl Fn(&PortName) -> Option<String>,
    ) -> Self {
        let widget = spec.input_port(port).and_then(|p| p.widget.as_ref());
        let archs = match &of.kind {
            TypeParamKind::Arch { bound: Some(bound) } => vec![bound.clone()],
            _ => widget.map(|w| w.model_archs(text)).unwrap_or_default(),
        };
        let plugin = match ty {
            NodeTypeRef::Plugin { plugin, .. } => Some(plugin.clone()),
            NodeTypeRef::Subgraph(_) => None,
        };
        Self { plugin, archs }
    }
}

/// Read-only view of the model registry: the detected architecture of a referenced file.
pub trait ModelTypes: Send + Sync {
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId>;
    /// [`Self::arch_of`] for the file of a loader. A file can be of more than one architecture: the one the
    /// workflow saved, else the one that fits the loader.
    fn arch_for(&self, model: &ModelRef, loader: &Loader) -> Option<ArchId> {
        let _ = loader;
        self.arch_of(model).or_else(|| model.arch.clone())
    }
    fn status(&self, model: &ModelRef) -> ModelStatus {
        let _ = model;
        ModelStatus::Present
    }
    /// Whether the installed file is of an architecture or a detected sub-type (`flux1`, `wan21.animate`, `qwen3_4b`);
    /// `None` when it is not installed or its architecture is not known.
    fn fits(&self, model: &ModelRef, arch: &ArchId) -> Option<bool> {
        let _ = (model, arch);
        None
    }
    /// The plugin model a (missing) reference can be downloaded as: by content hash, by install name,
    /// or by a `plugin` source the reference carries.
    fn declared(&self, model: &ModelRef) -> Option<DeclaredModelRef> {
        let _ = model;
        None
    }
    /// [`Self::declared`] for a reference at an input of a node: an open slot takes what the node asks for.
    fn declared_at(
        &self,
        node: &Node,
        port: &PortName,
        model: &ModelRef,
    ) -> Option<DeclaredModelRef> {
        let _ = (node, port);
        self.declared(model)
    }
}
