//! The registry as the compiler's `ModelResolver`.

use graft_compile::{ModelResolver, ResolvedModel};
use graft_graph::{Loader, ModelTypes};
use graft_registry::ModelRegistry;
use graft_types::{ArchId, ModelRef};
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
        Some(ResolvedModel {
            sha256,
            size: entry.size,
            arch: entry.detected.arch.clone(),
            path: entry.path,
            capabilities: entry.detected.capabilities.clone(),
        })
    }

    fn fits(&self, model: &ModelRef, arch: &ArchId) -> Option<bool> {
        graft_graph::ModelTypes::fits(&*self.0, model, arch)
    }

    fn arch_for(&self, model: &ModelRef, loader: &Loader) -> Option<ArchId> {
        ModelTypes::arch_for(&*self.0, model, loader)
    }

    fn download_hint(&self, model: &ModelRef) -> Option<String> {
        let d = self.0.declared_for(model)?;
        Some(format!(
            "plugin {} declares it: download it with `graft models download {} {}` (or Download in the app)",
            d.plugin, d.plugin, d.model.id
        ))
    }
}
