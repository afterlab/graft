//! Models plugins declare (`PluginManifest.models`), as the registry sees them: their content hash
//! (computed from the declared sha256s, so a reference matches before anything is downloaded), whether
//! they are installed, and the plugin model a missing reference can be downloaded as.

use super::{Detected, ModelEntry, registry::ModelRegistry};
use graft_graph::DeclaredModelRef;
use graft_types::{DeclaredModel, ModelKind, ModelRef, ModelSource, PluginName, Sha256};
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

/// The declarations Graft offers, and one line (plugin, model id, reason) for each one it refuses: its own
/// problems, or a model that would be installed over an earlier one.
fn checked(models: Vec<(PluginName, DeclaredModel)>) -> (Vec<DeclaredEntry>, Vec<String>) {
    let (mut list, mut refused) = (Vec::<DeclaredEntry>::new(), Vec::new());
    for (plugin, model) in models {
        let problems = model.problems();
        if !problems.is_empty() {
            // Each problem starts with the model's id, which the line has already.
            let own = format!("model {}: ", model.id);
            let why: Vec<&str> = problems
                .iter()
                .map(|p| p.strip_prefix(&own).unwrap_or(p))
                .collect();
            refused.push(format!(
                "plugin {plugin}: {} is not offered for download: {}",
                model.id,
                why.join("; ")
            ));
            continue;
        }
        let entry = DeclaredEntry::new(plugin, model);
        match list.iter().find(|e| e.name.eq_ignore_ascii_case(&entry.name)) {
            Some(first) => refused.push(format!(
                "plugin {}: {} is not offered for download: it would replace {} (both install as {})",
                entry.plugin, entry.model.id, first.model.id, entry.name
            )),
            None => list.push(entry),
        }
    }
    (list, refused)
}

#[cfg(test)]
thread_local! {
    /// How often this thread asked the disk whether a model is there.
    pub(super) static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn asked() {
    #[cfg(test)]
    ASKED.with(|n| n.set(n.get() + 1));
}

fn there(path: &std::path::Path) -> bool {
    asked();
    path.exists()
}

/// Whether an entry without a hash is a declared single file by its name and size.
fn looks_like(e: &ModelEntry, d: &DeclaredEntry) -> bool {
    fn file(name: &str) -> &str {
        name.rsplit('/').next().unwrap_or(name)
    }
    e.sha256.is_none()
        && !d.model.folder
        && e.size == d.model.total_bytes()
        && file(&e.name).eq_ignore_ascii_case(file(&d.name))
}

pub(super) fn fingerprint(declared: &[DeclaredEntry]) -> String {
    let parts: Vec<String> = declared
        .iter()
        .map(|d| {
            format!(
                "{}/{}={}:{}:{:?}{:?}",
                d.plugin, d.model.id, d.digest, d.model.kind, d.model.arch, d.model.also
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
    /// A declaration Graft refuses is logged with its plugin, model id and reason.
    pub fn set_declared(&self, models: Vec<(PluginName, DeclaredModel)>) -> bool {
        let (list, refused) = checked(models);
        for r in &refused {
            tracing::warn!("{r}");
        }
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

    /// The installed copy of a declared model: by content hash, else by its install name, else a file nobody hashed yet
    /// with its name and size (it came another way, into another folder). An entry whose path is gone (the index is older
    /// than the last scan) does not count.
    /// A file under that name that is cut or known to be another one does not count either, nor a folder without all its files.
    pub fn installed(&self, d: &DeclaredEntry) -> Option<ModelEntry> {
        let s = self.inner.state.read().expect("registry state");
        let here = |e: &&ModelEntry| e.is_folder() == d.model.folder && there(&e.path);
        let whole = |e: &&ModelEntry| match d.model.folder {
            true => (d.model.files.iter()).all(|f| {
                let path = f
                    .path
                    .split('/')
                    .fold(e.path.clone(), |p, part| p.join(part));
                asked();
                path.metadata().is_ok_and(|m| m.len() == f.size)
            }),
            false => {
                e.size == d.model.total_bytes() && e.sha256.as_ref().is_none_or(|h| *h == d.digest)
            }
        };
        // The disk is asked last: it is slow, and may be a network drive.
        let by_hash = s
            .entries
            .values()
            .filter(|e| e.sha256.as_ref() == Some(&d.digest))
            .find(here);
        by_hash
            .or_else(|| {
                let named = s.entries.values().filter(|e| e.name == d.name);
                named.filter(here).find(whole)
            })
            .or_else(|| s.entries.values().filter(|e| looks_like(e, d)).find(here))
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
    /// its name; for an open slot (a pattern name: examples, templates) the declared model of its kind and
    /// architecture this machine has room for ([`super::Room`]).
    pub fn declared_for(&self, m: &ModelRef) -> Option<DeclaredEntry> {
        let s = self.inner.state.read().expect("registry state");
        let by_source = m.sources.iter().find_map(|src| match src {
            ModelSource::Plugin { plugin, model } => s
                .declared
                .iter()
                .find(|d| d.plugin.as_str() == plugin && &d.model.id == model),
            _ => None,
        });
        let named = by_source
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
            .cloned();
        drop(s);
        named.or_else(|| {
            let open = super::open_slots::is_pattern(&m.name);
            open.then(|| self.offer_for_pattern(m)).flatten()
        })
    }
}

/// What the rules say of a downloaded model, with what its plugin declares: alone for one no rule recognises, else
/// beside the rules' answer when it is something else (a workflow may hold it from before the rule was there).
pub(super) fn with_declared(found: Option<Detected>, said: Detected) -> Detected {
    let Some(found) = found else {
        return said;
    };
    let related = |d: &Detected| match (&d.arch, &said.arch) {
        (Some(a), Some(b)) => a.is_within(b) || b.is_within(a),
        _ => true,
    };
    let here = |found: &Detected, said: &Detected| {
        let mut all = found.identities();
        all.any(|d| d.kind == said.kind && related(d))
    };
    let each: Vec<Detected> = said
        .identities()
        .map(|d| Detected {
            also: Vec::new(),
            ..d.clone()
        })
        .collect();
    each.into_iter().fold(found, |found, d| {
        if here(&found, &d) {
            found
        } else {
            found.and(d)
        }
    })
}

/// Kind and architecture from a plugin's declaration, for a downloaded model.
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
    )
    .of_plugin(&d.plugin);
    det.arch = d.model.arch.clone();
    det.also = d.model.also.iter().map(|kind| also(&det, kind)).collect();
    Some(det)
}

fn also(det: &Detected, kind: &ModelKind) -> Detected {
    Detected {
        kind: kind.clone(),
        also: Vec::new(),
        ..det.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_types::PluginManifest;
    use std::path::{Path, PathBuf};

    /// The manifests of the packs in this repository.
    fn committed() -> Vec<PluginManifest> {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files: Vec<PathBuf> = [
            "python/plugins",
            "python/graft-worker/plugins",
            "examples/plugins",
        ]
        .iter()
        .flat_map(|parent| std::fs::read_dir(repo.join(parent)).expect("a plugin folder"))
        .flatten()
        .map(|entry| entry.path().join("graft-plugin.json"))
        .filter(|file| file.is_file())
        .collect();
        files.sort();
        let read = |file: &PathBuf| {
            let text = std::fs::read_to_string(file).expect("a manifest");
            serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
        };
        files.iter().map(read).collect()
    }

    fn registry(name: &str) -> (ModelRegistry, PathBuf) {
        let dir = std::env::temp_dir().join(format!("graft-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch folder");
        let models = ModelRegistry::open(Vec::new(), dir.join("index.json")).expect("a registry");
        (models, dir)
    }

    #[test]
    fn every_model_a_committed_manifest_declares_is_offered() {
        let declared: Vec<(PluginName, DeclaredModel)> = committed()
            .into_iter()
            .flat_map(|m| {
                let name = m.name.clone();
                m.models.into_iter().map(move |model| (name.clone(), model))
            })
            .collect();
        assert!(declared.len() >= 180, "only {} declared", declared.len());
        let (offered, refused) = checked(declared.clone());
        assert_eq!(refused, Vec::<String>::new());
        assert_eq!(offered.len(), declared.len());

        let (models, dir) = registry("declared-all");
        models.set_declared(declared.clone());
        let listed = models.declared();
        for (plugin, model) in &declared {
            assert!(
                listed
                    .iter()
                    .any(|d| &d.plugin == plugin && d.model.id == model.id),
                "{plugin}/{} is not listed",
                model.id
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The open slots of the face restoration and Hunyuan3D templates name no architecture (the files are pickles):
    /// each is offered the declared file of its kind and name, and a slot of another architecture is not.
    #[test]
    fn open_slots_without_an_architecture_are_offered_the_declared_file() {
        let declared: Vec<(PluginName, DeclaredModel)> = committed()
            .into_iter()
            .flat_map(|m| {
                let name = m.name.clone();
                m.models.into_iter().map(move |model| (name.clone(), model))
            })
            .collect();
        let (models, dir) = registry("declared-open");
        models.set_declared(declared);
        let slot = |name: &str, kind: &str, arch: Option<&str>, folder: bool| -> ModelRef {
            serde_json::from_value(serde_json::json!({
                "name": name, "kind": kind, "folder": folder,
                "arch": arch,
            }))
            .expect("a reference")
        };
        let offered = |m: ModelRef| models.declared_for(&m).map(|d| d.model.id);
        assert_eq!(
            offered(slot("*gfpgan*", "face_restore", None, false)).as_deref(),
            Some("gfpgan-v1-4")
        );
        assert_eq!(
            offered(slot("*restoreformer*", "face_restore", None, false)).as_deref(),
            Some("restoreformer-plus-plus")
        );
        assert_eq!(
            offered(slot("*yunet*", "annotator", None, false)).as_deref(),
            Some("yunet-2023mar")
        );
        assert_eq!(
            offered(slot("*RealESRGAN*x4*", "upscale", None, false)).as_deref(),
            Some("realesrgan-x4plus")
        );
        assert_eq!(
            offered(slot(
                "*paintpbr*",
                "mesh_model",
                Some("hunyuan3d_paint"),
                true
            ))
            .as_deref(),
            Some("hunyuan3d-paintpbr-v2-1")
        );
        assert_eq!(
            offered(slot("*birefnet*", "matting", Some("birefnet"), false)).as_deref(),
            Some("birefnet")
        );
        // No pattern, a name that is not declared, or another architecture: no offer.
        assert_eq!(
            offered(slot("*gfpgan*", "face_restore", Some("sdxl"), false)),
            None
        );
        assert_eq!(
            offered(slot("*nothing-of-the-sort*", "upscale", None, false)),
            None
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_refused_declaration_says_which_and_why() {
        let one = |id: &str, path: &str| {
            let model = serde_json::from_value(serde_json::json!({
                "id": id, "title": id, "kind": "vae",
                "source": {"type": "hugging_face", "repo": "o/n", "revision": "c0"},
                "files": [{"path": path, "size": 1, "sha256": "b".repeat(64)}]
            }))
            .expect("a declaration");
            (PluginName::new("test.pack"), model)
        };
        let (offered, refused) = checked(vec![
            one("good", "vae/a.safetensors"),
            one("climbs", "../a.safetensors"),
            one("same-file", "other/A.safetensors"),
        ]);
        assert_eq!(offered.len(), 1);
        assert_eq!(refused.len(), 2, "{refused:?}");
        assert!(
            refused[0].starts_with("plugin test.pack: climbs is not offered for download: ")
                && refused[0].contains("\"../a.safetensors\""),
            "{}",
            refused[0]
        );
        assert!(
            refused[1].contains("same-file") && refused[1].contains("would replace good"),
            "{}",
            refused[1]
        );
    }
}
