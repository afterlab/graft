//! What a session needs to know about the installed plugins and the model registry. The registry
//! crates implement these; tests and demos use fixtures.

use leaxer_types::*;
use std::sync::Arc;

/// Read-only view of node specs the session needs for type checking edits. Implemented by
/// `leaxer_registry::NodeRegistry`.
pub trait SpecSource: Send + Sync {
    /// The spec of exactly this version.
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>>;
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId>;
    /// Every installed version of one node type. A document written against an older minor resolves
    /// to the newest installed spec of the same major; an older major runs the declared migrations
    /// ([`crate::migrate`]).
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        let _ = (plugin, name);
        Vec::new()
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

/// Read-only view of the model registry: the detected architecture of a referenced file.
pub trait ModelTypes: Send + Sync {
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId>;
    fn status(&self, model: &ModelRef) -> ModelStatus {
        let _ = model;
        ModelStatus::Present
    }
}
