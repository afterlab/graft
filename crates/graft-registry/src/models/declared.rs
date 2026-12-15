//! Models plugins declare (`PluginManifest.models`), as the registry sees them: their content hash
//! (computed from the declared sha256s, so a reference matches before anything is downloaded), whether
//! they are installed, and the plugin model a missing reference can be downloaded as.

use super::{ModelEntry, registry::ModelRegistry};
use graft_graph::DeclaredModelRef;
use graft_types::{DeclaredModel, ModelRef, ModelSource, PluginName, Sha256};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256 as Hasher};
use std::sync::Arc;

/// SHA-256 over `"<sha256>  <relative path>\n"` lines sorted by path: the content hash of a folder.
pub(crate) fn folder_digest<'a>(files: impl IntoIterator<Item = (&'a str, &'a Sha256)>) -> Sha256 {
    let mut lines: Vec<(&str, &Sha256)> = files.into_iter().collect();
    lines.sort_by(|a, b| a.0.cmp(b.0));
    let mut h = Hasher::new();
    for (rel, sha) in lines {
        h.update(format!("{sha}  {rel}\n").as_bytes());
    }
    Sha256::new(format!("{:x}", h.finalize()))
}

/// The hash a declared model has once installed: the folder digest, or the one file's sha256.
pub(crate) fn declared_digest(m: &DeclaredModel) -> Sha256 {
    match (m.folder, m.files.first()) {
        (false, Some(f)) => f.sha256.clone(),
        _ => folder_digest(m.files.iter().map(|f| (f.path.as_str(), &f.sha256))),
    }
}

/// One declared model of a loaded plugin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeclaredEntry {
    #[schemars(with = "String")]
    pub plugin: PluginName,
    pub model: DeclaredModel,
    /// [`declared_digest`].
    pub digest: Sha256,
    /// Registry name once installed (`DeclaredModel::install_name`).
    pub name: String,
}

impl DeclaredEntry {
    pub fn new(plugin: PluginName, model: DeclaredModel) -> Self {
        let digest = declared_digest(&model);
        let name = model.install_name(plugin.as_str());
        Self {
            plugin,
            model,
            digest,
            name,
        }
    }
    pub fn as_ref(&self) -> DeclaredModelRef {
        DeclaredModelRef {
            plugin: self.plugin.to_string(),
            model: self.model.id.clone(),
            title: self.model.title.clone(),
        }
    }
    /// The reference a graph stores for this model.
    pub fn model_ref(&self) -> ModelRef {
        ModelRef {
            sha256: Some(self.digest.clone()),
            name: self.name.clone(),
            kind: self.model.kind.clone(),
            arch: self.model.arch.clone(),
            size: Some(self.model.total_bytes()),
            folder: self.model.folder,
            sources: vec![ModelSource::Plugin {
                plugin: self.plugin.to_string(),
                model: self.model.id.clone(),
            }],
        }
    }
}

pub(super) fn fingerprint(declared: &[DeclaredEntry]) -> String {
    let parts: Vec<String> = declared
        .iter()
        .map(|d| {
            format!(
                "{}/{}={}:{}:{:?}",
                d.plugin, d.model.id, d.digest, d.model.kind, d.model.arch
            )
        })
        .collect();
    blake3::hash(parts.join("\n").as_bytes())
        .to_hex()
        .to_string()
}

impl ModelRegistry {
    /// Replaces the plugins' declared models; true when they changed (the next scan detects again, so
    /// a downloaded folder gets the kind and architecture its plugin declares).
    pub fn set_declared(&self, models: Vec<(PluginName, DeclaredModel)>) -> bool {
        let list: Vec<DeclaredEntry> = models
            .into_iter()
            .filter(|(_, m)| m.problems().is_empty())
            .map(|(p, m)| DeclaredEntry::new(p, m))
            .collect();
        let mut s = self.inner.state.write().expect("registry state");
        if *s.declared == list {
            return false;
        }
        s.declared = Arc::new(list);
        true
    }

    /// Every declared model of the loaded plugins (plugin, then declaration order).
    pub fn declared(&self) -> Vec<DeclaredEntry> {
        self.inner
            .state
            .read()
            .expect("registry state")
            .declared
            .to_vec()
    }

    /// The installed copy of a declared model: by content hash, else by its install name. An entry
    /// whose path is gone (the index is older than the last scan) does not count.
    pub fn installed(&self, d: &DeclaredEntry) -> Option<ModelEntry> {
        let s = self.inner.state.read().expect("registry state");
        let here = |e: &&ModelEntry| e.is_folder() == d.model.folder && e.path.exists();
        let by_hash = s
            .entries
            .values()
            .filter(here)
            .find(|e| e.sha256.as_ref() == Some(&d.digest));
        by_hash
            .or_else(|| s.entries.values().filter(here).find(|e| e.name == d.name))
            .cloned()
    }

    /// Records the content hash of a model a download just verified file by file (so it is not hashed
    /// again), when the path is indexed and unchanged. True when it was recorded.
    pub fn record_verified(&self, path: &std::path::Path, sha: Sha256) -> bool {
        let entry = self
            .inner
            .state
            .read()
            .expect("registry state")
            .entries
            .get(path)
            .cloned();
        match entry {
            Some(e) if e.sha256.is_none() => self.store_hash(&e, sha) && self.persist().is_ok(),
            Some(e) => e.sha256 == Some(sha),
            None => false,
        }
    }

    /// The declared model a reference can be downloaded as: its `plugin` source, its content hash, or
    /// its name; for an open slot (a pattern name: examples, templates) the first declared model of its
    /// kind whose architecture is the one the slot asks for (a text encoder's sub-type: `qwen3vl_8b`).
    pub fn declared_for(&self, m: &ModelRef) -> Option<DeclaredEntry> {
        let s = self.inner.state.read().expect("registry state");
        let by_source = m.sources.iter().find_map(|src| match src {
            ModelSource::Plugin { plugin, model } => s
                .declared
                .iter()
                .find(|d| d.plugin.as_str() == plugin && &d.model.id == model),
            _ => None,
        });
        by_source
            .or_else(|| {
                m.sha256
                    .as_ref()
                    .and_then(|h| s.declared.iter().find(|d| &d.digest == h))
            })
            .or_else(|| {
                s.declared
                    .iter()
                    .find(|d| d.name == m.name && d.model.kind == m.kind)
            })
            .or_else(|| {
                let arch = m
                    .arch
                    .as_ref()
                    .filter(|_| super::open_slots::is_pattern(&m.name))?;
                s.declared.iter().find(|d| {
                    d.model.kind == m.kind
                        && d.model.folder == m.folder
                        && d.model.arch.as_ref() == Some(arch)
                        && super::open_slots::glob(&m.name, &d.name)
                })
            })
            .cloned()
    }
}

/// Kind and architecture from a plugin's declaration, for a downloaded model no rule recognises.
pub(super) fn from_declaration(
    name: &str,
    folder: bool,
    declared: &[DeclaredEntry],
) -> Option<super::Detected> {
    let d = declared
        .iter()
        .find(|d| d.name == name && d.model.folder == folder)?;
    let mut det = super::Detected::new(
        d.model.kind.as_str(),
        format!("declared by plugin {}: {}", d.plugin, d.model.id),
    );
    det.arch = d.model.arch.clone();
    Some(det)
}
