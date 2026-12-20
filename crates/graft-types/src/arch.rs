//! Architecture registry: the arch ids plugins declare (`ArchSpec`), their parents and latent
//! layouts. Ids are dotted paths and a declared parent must equal the dotted prefix, so
//! [`ArchId::is_within`] (used by [`crate::assignable`]) and the registry always agree.

use crate::{ArchId, ArchSpec, LatentSpec, PluginManifest, PluginName};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct ArchEntry {
    pub spec: ArchSpec,
    /// The plugin that registered it.
    pub plugin: PluginName,
}

/// Why an `ArchSpec` was not registered. The registry reports these as plugin diagnostics.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ArchError {
    #[error("architecture id {id:?} is not a dotted lower-case path")]
    BadId { id: String },
    #[error(
        "architecture {id} is declared by both {first} and {second}, and the first one keeps it"
    )]
    Duplicate {
        id: ArchId,
        first: PluginName,
        second: PluginName,
    },
    #[error(
        "architecture {id} declares parent {}, but its id implies {}",
        show(declared),
        show(implied)
    )]
    ParentMismatch {
        id: ArchId,
        declared: Option<ArchId>,
        implied: Option<ArchId>,
    },
    #[error("architecture {id} needs its parent {parent}, which no plugin registers")]
    UnknownParent { id: ArchId, parent: ArchId },
}

fn show(parent: &Option<ArchId>) -> String {
    parent
        .as_ref()
        .map_or_else(|| "none".into(), ToString::to_string)
}

#[derive(Clone, Debug, Default)]
pub struct ArchRegistry {
    archs: BTreeMap<ArchId, ArchEntry>,
}

impl ArchRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers every arch of the given manifests, parents before children whatever the order
    /// inside a manifest, and Graft's own packs first: no plugin takes one of their ids. Returns the registry and the specs that were refused.
    pub fn from_manifests<'a>(
        manifests: impl IntoIterator<Item = &'a PluginManifest>,
    ) -> (Self, Vec<ArchError>) {
        let mut pending: Vec<(PluginName, ArchSpec)> = manifests
            .into_iter()
            .flat_map(|m| m.archs.iter().map(|a| (m.name.clone(), a.clone())))
            .collect();
        pending.sort_by_key(|(p, a)| (a.id.depth(), !p.as_str().starts_with("graft.")));
        let mut reg = Self::new();
        let errors = pending
            .into_iter()
            .filter_map(|(plugin, spec)| reg.register(&plugin, spec).err())
            .collect();
        (reg, errors)
    }

    /// Adds one architecture. Its parent must already be registered.
    pub fn register(&mut self, plugin: &PluginName, spec: ArchSpec) -> Result<(), ArchError> {
        let id = spec.id.clone();
        if !ArchId::is_valid(id.as_str()) {
            return Err(ArchError::BadId { id: id.to_string() });
        }
        if let Some(e) = self.archs.get(&id) {
            return Err(ArchError::Duplicate {
                id,
                first: e.plugin.clone(),
                second: plugin.clone(),
            });
        }
        let implied = id.parent();
        if spec.parent != implied {
            return Err(ArchError::ParentMismatch {
                id,
                declared: spec.parent,
                implied,
            });
        }
        if let Some(parent) = implied.filter(|p| !self.archs.contains_key(p)) {
            return Err(ArchError::UnknownParent { id, parent });
        }
        self.archs.insert(
            id,
            ArchEntry {
                spec,
                plugin: plugin.clone(),
            },
        );
        Ok(())
    }

    pub fn get(&self, id: &ArchId) -> Option<&ArchEntry> {
        self.archs.get(id)
    }
    pub fn contains(&self, id: &ArchId) -> bool {
        self.archs.contains_key(id)
    }
    pub fn iter(&self) -> impl Iterator<Item = &ArchEntry> {
        self.archs.values()
    }
    pub fn parent(&self, id: &ArchId) -> Option<ArchId> {
        self.archs.get(id).and_then(|e| e.spec.parent.clone())
    }
    /// The chain from `id` up to its family: `[flux1.dev, flux1]`.
    pub fn ancestors(&self, id: &ArchId) -> Vec<ArchId> {
        std::iter::successors(Some(id.clone()), |a| a.parent()).collect()
    }
    /// Direct children: `flux1` → `flux1.dev`, `flux1.schnell`, ….
    pub fn children<'a>(&'a self, id: &'a ArchId) -> impl Iterator<Item = &'a ArchId> + 'a {
        self.archs
            .values()
            .filter(move |e| e.spec.parent.as_ref() == Some(id))
            .map(|e| &e.spec.id)
    }
    /// The latent layout, inherited from the nearest ancestor that declares one.
    pub fn latent(&self, id: &ArchId) -> Option<LatentSpec> {
        self.ancestors(id)
            .iter()
            .find_map(|a| self.archs.get(a).and_then(|e| e.spec.latent.clone()))
    }
    /// The Sampler settings that fit it, inherited from the nearest ancestor that declares them.
    pub fn sampling(&self, id: &ArchId) -> Option<crate::ArchSampling> {
        self.ancestors(id)
            .iter()
            .find_map(|a| self.archs.get(a).and_then(|e| e.spec.sampling.clone()))
    }
    /// Display title, falling back to the id for unregistered archs.
    pub fn title(&self, id: &ArchId) -> String {
        self.archs
            .get(id)
            .map_or_else(|| id.to_string(), |e| e.spec.title.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(name: &str, archs: &[&str]) -> PluginManifest {
        let archs: Vec<_> = archs
            .iter()
            .map(
                |a| serde_json::json!({"id": a, "title": name, "parent": ArchId::new(*a).parent()}),
            )
            .collect();
        serde_json::from_value(serde_json::json!({
            "manifest_version": 1, "name": name, "version": "0.1.0", "title": name, "license": "", "sdk": ">=0.1, <0.2",
            "archs": archs, "nodes": [], "manifest_hash": "", "code_hash": ""
        }))
        .expect("manifest")
    }

    #[test]
    fn graft_keeps_its_architectures_and_the_first_plugin_its_own() {
        let all = [
            manifest("acme.one", &["sdxl", "sdxl.acme", "shared"]),
            manifest("acme.two", &["shared"]),
            manifest("graft.core", &["sdxl"]),
        ];
        let (reg, errors) = ArchRegistry::from_manifests(&all);
        let owner = |id: &str| reg.get(&ArchId::new(id)).map(|e| e.plugin.to_string());
        assert_eq!(owner("sdxl").as_deref(), Some("graft.core"));
        assert_eq!(owner("sdxl.acme").as_deref(), Some("acme.one"));
        assert_eq!(owner("shared").as_deref(), Some("acme.one"));
        let said: Vec<_> = errors.iter().map(ToString::to_string).collect();
        assert_eq!(
            said,
            [
                "architecture sdxl is declared by both graft.core and acme.one, and the first one keeps it",
                "architecture shared is declared by both acme.one and acme.two, and the first one keeps it",
            ]
        );
    }
}
