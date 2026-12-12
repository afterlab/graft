//! The registry as the compiler's `ModelResolver`.

use leaxer_compile::{ModelResolver, ResolvedModel};
use leaxer_registry::ModelRegistry;
use leaxer_types::ModelRef;
use std::sync::Arc;

pub(crate) struct RegistryModels(pub Arc<ModelRegistry>);

impl ModelResolver for RegistryModels {
    /// The indexed file a reference names; a file not hashed yet is hashed now (cached by path, size
    /// and modification time, so this happens once per file).
    fn resolve(&self, model: &ModelRef) -> Option<ResolvedModel> {
        let entry = self.0.resolve(model)?;
        let sha256 = match entry.sha256.clone() {
            Some(h) => h,
            None => self.0.hash_now(&entry.path).ok()?,
        };
        Some(ResolvedModel { sha256, size: entry.size, arch: entry.detected.arch.clone(), path: entry.path, capabilities: entry.detected.capabilities.clone() })
    }
}
