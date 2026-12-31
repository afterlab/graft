//! Where installed model files came from, and what a workflow needs of them.
//!
//! - The origin store (`model-origins.json` next to `network.toml`): sha256 → the download sources an
//!   install used (a Hugging Face repo, file and commit; a keyless Civitai link; a link without its
//!   query). [`crate::download::install`] writes it; nothing secret is ever stored.
//! - [`stamp`]: before a save, every model reference of a workflow gets the hash, size and download
//!   sources of the file it resolves to (the origin store, the plugin that declares it, a Civitai
//!   sidecar), so another machine knows where to get it.
//! - [`needs`]: the models a workflow names that are not installed, with their sources;
//!   [`find_renamed`] hashes not-yet-hashed files of the same size to find a renamed or moved copy.

use super::SourceInput;
use graft_graph::{GraphDoc, Input, for_each_node_mut};
use graft_registry::{DeclaredEntry, Fill, ModelEntry, ModelQuery, ModelRegistry, sidecar};
use graft_types::{ModelRef, ModelSource};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf, sync::Mutex};

fn store_path() -> PathBuf {
    super::network::settings_path().with_file_name("model-origins.json")
}

static LOCK: Mutex<()> = Mutex::new(());

fn load() -> BTreeMap<String, Vec<ModelSource>> {
    std::fs::read(store_path())
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

/// Remembers that the file with `sha256` was installed from `source` (newest first, no duplicates).
pub fn record(sha256: &str, source: &ModelSource) {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut all = load();
    let list = all.entry(sha256.to_ascii_lowercase()).or_default();
    if list.contains(source) {
        return;
    }
    list.insert(0, source.clone());
    let path = store_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let written = serde_json::to_vec_pretty(&all)
        .map_err(std::io::Error::other)
        .and_then(|bytes| graft_types::fs_util::write_atomic(&path, &bytes));
    if let Err(e) = written {
        tracing::warn!("{}: {e}", path.display());
    }
}

/// The recorded sources of the file with `sha256`.
pub fn of(sha256: &str) -> Vec<ModelSource> {
    load()
        .remove(&sha256.to_ascii_lowercase())
        .unwrap_or_default()
}

/// What to look up for a source (a plugin source downloads through the plugin's declaration instead).
pub fn input_for(source: &ModelSource) -> Option<SourceInput> {
    match source {
        ModelSource::HuggingFace {
            repo,
            file,
            revision,
        } => Some(SourceInput::HuggingFace {
            repo: repo.clone(),
            revision: revision.clone(),
            path: Some(file.clone()),
        }),
        ModelSource::Url { url } => super::parse(url).ok(),
        ModelSource::Plugin { .. } => None,
    }
}

/// One line for a source: `huggingface.co/owner/name`, `civitai.com version 123`, the link's host, or
/// the plugin.
pub fn label(source: &ModelSource) -> String {
    match source {
        ModelSource::HuggingFace { repo, .. } => format!("huggingface.co/{repo}"),
        ModelSource::Url { url } => match super::parse(url) {
            Ok(SourceInput::CivitaiVersion { version }) => format!("civitai.com version {version}"),
            Ok(SourceInput::CivitaiModel { model }) => format!("civitai.com model {model}"),
            _ => super::http::host_of(url),
        },
        ModelSource::Plugin { plugin, model } => format!("plugin {plugin} ({model})"),
    }
}

/// Whether the reference names no file yet: a pattern that any file of its kind and architecture fits.
pub fn is_open(m: &ModelRef) -> bool {
    m.name.contains('*')
}

/// Visits every model reference in constant inputs (nested ones too) of every scope.
fn each_ref(doc: &mut GraphDoc, f: &mut dyn FnMut(&mut Value, ModelRef)) {
    fn node(node: &mut graft_graph::Node, f: &mut dyn FnMut(&mut Value, ModelRef)) {
        for input in node.inputs.values_mut() {
            if let Input::Const { value } = input {
                graft_registry::for_each_ref(value, &mut |v, m| f(v, m));
            }
        }
    }
    for_each_node_mut(&mut doc.nodes, |_, n| node(n, f));
    for sub in doc.subgraphs.values_mut() {
        for_each_node_mut(&mut sub.nodes, |_, n| node(n, f));
    }
}

/// Every source known for an installed file: the origin store, the declaring plugin, a Civitai sidecar.
fn sources_of(models: &ModelRegistry, m: &ModelRef, entry: &ModelEntry) -> Vec<ModelSource> {
    let mut out: Vec<ModelSource> = entry
        .sha256
        .as_ref()
        .map(|h| of(h.as_str()))
        .unwrap_or_default();
    if let Some(d) = models.declared_for(m) {
        out.push(ModelSource::Plugin {
            plugin: d.plugin.as_str().to_owned(),
            model: d.model.id.clone(),
        });
    }
    if !entry.is_folder()
        && let Some(v) = sidecar::read(&entry.path)
            .civitai
            .and_then(|c| c.version_id)
    {
        out.push(ModelSource::Url {
            url: format!("https://civitai.com/api/download/models/{v}"),
        });
    }
    out
}

/// Before a save: each model reference that resolves to an installed file records that file's sha256
/// and size and every known download source (sources already in the document stay, first). Returns
/// how many references changed.
pub fn stamp(doc: &mut GraphDoc, models: &ModelRegistry) -> usize {
    let mut changed = 0;
    each_ref(doc, &mut |value, m| {
        let Some(entry) = Some(&m)
            .filter(|m| !is_open(m))
            .and_then(|m| models.resolve(m))
        else {
            return;
        };
        let mut known = m.sources.clone();
        let mut new: Vec<Value> = Vec::new();
        for s in sources_of(models, &m, &entry) {
            if !known.contains(&s)
                && let Ok(v) = serde_json::to_value(&s)
            {
                new.push(v);
                known.push(s);
            }
        }
        let sha = entry.sha256.clone().or(m.sha256.clone());
        let size = (!entry.is_folder()).then_some(entry.size).or(m.size);
        if new.is_empty() && sha == m.sha256 && size == m.size {
            return;
        }
        let Some(o) = value.as_object_mut() else {
            return;
        };
        if let Some(sha) = &sha {
            o.insert("sha256".into(), Value::String(sha.as_str().to_owned()));
        }
        if let Some(size) = size {
            o.insert("size".into(), Value::from(size));
        }
        // Added to the sources as they are written: the document may hold some of a newer Graft.
        if !new.is_empty()
            && let Value::Array(sources) = o.entry("sources").or_insert(json!([]))
        {
            sources.extend(new);
        }
        changed += 1;
    });
    changed
}

/// How a model the workflow names stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeedState {
    /// No file with its hash or name is installed.
    Missing,
    /// A file with its name is installed, but with a different hash.
    Different,
}

/// A model the workflow needs, with the sources it records and any the origin store knows by hash.
#[derive(Clone, Debug, PartialEq)]
pub struct Need {
    pub model: ModelRef,
    pub state: NeedState,
    pub sources: Vec<ModelSource>,
    /// For a slot with no file chosen yet ([`is_open`]): the model a plugin declares that fits it.
    pub offer: Option<DeclaredEntry>,
}

impl Need {
    /// The plugin that declares it, as recorded or found by hash or name.
    pub fn plugin(&self, models: &ModelRegistry) -> Option<(String, String)> {
        self.sources
            .iter()
            .find_map(|s| match s {
                ModelSource::Plugin { plugin, model } => Some((plugin.clone(), model.clone())),
                _ => None,
            })
            .or_else(|| {
                models
                    .declared_for(&self.model)
                    .map(|d| (d.plugin.as_str().to_owned(), d.model.id.clone()))
            })
    }

    /// The first source that can be looked up (Hugging Face or a link).
    pub fn lookup(&self) -> Option<SourceInput> {
        self.sources.iter().find_map(input_for)
    }
}

/// How the reference stands in the registry now (`None`: installed).
pub fn state(models: &ModelRegistry, m: &ModelRef) -> Option<NeedState> {
    use graft_graph::{ModelStatus, ModelTypes};
    match models.status(m) {
        ModelStatus::Missing => Some(NeedState::Missing),
        ModelStatus::HashChanged => Some(NeedState::Different),
        ModelStatus::Present | ModelStatus::Unsupported(_) => None,
    }
}

/// The names of the installed files `doc` runs with: those it names, and those that fit a slot with none chosen yet.
pub fn present(doc: &GraphDoc, models: &ModelRegistry) -> Vec<String> {
    let mut out = std::collections::BTreeSet::new();
    for slot in models.fill_with_offers(&mut doc.clone(), &models.list(&ModelQuery::default())) {
        if let Fill::Installed(m) = slot.fill {
            out.insert(m.name);
        }
    }
    each_ref(&mut doc.clone(), &mut |_, m| {
        if !is_open(&m) && state(models, &m).is_none() {
            out.insert(m.name);
        }
    });
    out.into_iter().collect()
}

/// The models `doc` names that are not installed (one row per file: by hash, else by kind, architecture, name and
/// the model on offer), and the slots with no file chosen yet ([`is_open`]) that no installed file fits.
pub fn needs(doc: &GraphDoc, models: &ModelRegistry) -> Vec<Need> {
    let mut doc = doc.clone();
    let mut out: Vec<Need> = Vec::new();
    let mut add = |need: Need| {
        let same = |n: &Need| {
            let offer = |n: &Need| {
                n.offer
                    .as_ref()
                    .map(|d| (d.plugin.clone(), d.model.id.clone()))
            };
            let (a, b) = (&n.model, &need.model);
            match (&a.sha256, &b.sha256) {
                (Some(a), Some(b)) => a == b,
                _ => {
                    (&a.name, &a.kind, &a.arch, offer(n))
                        == (&b.name, &b.kind, &b.arch, offer(&need))
                }
            }
        };
        if !out.iter().any(same) {
            out.push(need);
        }
    };
    for slot in models.fill_with_offers(&mut doc.clone(), &models.list(&ModelQuery::default())) {
        let offer = match slot.fill {
            Fill::Installed(_) => continue,
            Fill::Declared { models, .. } => models.into_iter().next(),
            Fill::Nothing => None,
        };
        add(Need {
            model: slot.want,
            state: NeedState::Missing,
            sources: Vec::new(),
            offer,
        });
    }
    each_ref(&mut doc, &mut |_, m| {
        let Some(state) = state(models, &m).filter(|_| !is_open(&m)) else {
            return;
        };
        let mut sources = m.sources.clone();
        for s in m
            .sha256
            .as_ref()
            .map(|h| of(h.as_str()))
            .unwrap_or_default()
        {
            if !sources.contains(&s) {
                sources.push(s);
            }
        }
        add(Need {
            model: m,
            state,
            sources,
            offer: None,
        });
    });
    out
}

/// A renamed or moved copy of `want`: hashes the indexed files not hashed yet whose size matches
/// (`want` needs its sha256 and size; nothing else is hashed). Blocking: a few seconds per GB.
pub fn find_renamed(models: &ModelRegistry, want: &ModelRef) -> Option<ModelEntry> {
    let (sha, size) = (want.sha256.as_ref()?, want.size?);
    let candidates: Vec<ModelEntry> = models
        .list(&ModelQuery {
            folder: Some(want.folder),
            ..ModelQuery::default()
        })
        .into_iter()
        .filter(|e| e.sha256.is_none() && e.size == size)
        .collect();
    for e in candidates {
        match models.hash_now(&e.path) {
            Ok(h) if &h == sha => return Some(e),
            Ok(_) => {}
            Err(err) => tracing::debug!("{}: {err}", e.path.display()),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_registry::{ModelRoot, RootLayout};

    fn safetensors(path: &std::path::Path, fill: u8) {
        let json = br#"{"w":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(json);
        out.extend_from_slice(&[fill; 8]);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, out).unwrap();
    }

    fn doc(model: Value) -> GraphDoc {
        GraphDoc::load(
            &serde_json::json!({
                "format": "graft.graph", "version": 1, "id": "0193c6a8-4b1e-7c3a-9d2f-1f6e0c9b7a10", "meta": {"title": "t"},
                "nodes": {"n": {"type": "graft.core@1.0/LoadCheckpoint", "inputs": {"ckpt": {"value": model}}},
                          "s": {"type": "graft.core@1.0/LoraStack", "inputs": {"rows": {"value": [{"lora": {"name": "*", "kind": "lora"}}]}}}}
            })
            .to_string(),
        )
        .unwrap()
    }

    #[test]
    fn stamp_needs_and_renamed() {
        let dir = std::env::temp_dir().join(format!("graft-origins-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: the only test that reads GRAFT_DATA_DIR in this crate's test binary.
        unsafe { std::env::set_var("GRAFT_DATA_DIR", dir.join("data")) };
        let root = dir.join("models");
        safetensors(&root.join("checkpoints/a.safetensors"), 1);
        let models = ModelRegistry::open(
            vec![ModelRoot {
                path: root.clone(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            dir.join("index.json"),
        )
        .unwrap();
        models.scan().unwrap();
        let a = models.list(&ModelQuery::default()).pop().unwrap();
        let sha = models.hash_now(&a.path).unwrap();
        let hf = ModelSource::HuggingFace {
            repo: "o/n".into(),
            file: "a.safetensors".into(),
            revision: Some("c0".into()),
        };
        record(sha.as_str(), &hf);
        record(sha.as_str(), &hf);
        assert_eq!(of(sha.as_str()), vec![hf.clone()]);

        // Save: the reference records hash, size and source; the pattern row is left alone.
        let mut d = doc(serde_json::json!({"name": a.name, "kind": a.detected.kind.as_str()}));
        assert_eq!(stamp(&mut d, &models), 1);
        let value = &serde_json::to_value(&d).unwrap()["nodes"]["n"]["inputs"]["ckpt"]["value"];
        let m: ModelRef = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(m.sha256.as_ref(), Some(&sha));
        assert_eq!(m.size, Some(a.size));
        assert_eq!(m.sources, vec![hf.clone()]);
        // What a newer Graft wrote among the sources stays, and a source it knows better is not added again.
        let theirs = json!([{"kind": "torrent", "hash": "h"}, {"kind": "hugging_face", "repo": "o/n", "file": "a.safetensors", "revision": "c0", "mirror": "m"}]);
        let mut newer = doc(
            json!({"name": a.name, "kind": a.detected.kind.as_str(), "sources": theirs, "note": 1}),
        );
        assert_eq!(stamp(&mut newer, &models), 1);
        let stamped =
            &serde_json::to_value(&newer).unwrap()["nodes"]["n"]["inputs"]["ckpt"]["value"];
        assert_eq!(
            (&stamped["sources"], &stamped["note"]),
            (&theirs, &json!(1))
        );
        let read: ModelRef = serde_json::from_value(stamped.clone()).unwrap();
        assert_eq!(read.sources, vec![hf.clone()]);
        // Only the LoRA row with no file chosen is left: no LoRA is installed.
        let n = needs(&d, &models);
        assert!(n.len() == 1 && is_open(&n[0].model), "{n:?}");
        assert_eq!(
            input_for(&hf),
            Some(SourceInput::HuggingFace {
                repo: "o/n".into(),
                revision: Some("c0".into()),
                path: Some("a.safetensors".into())
            })
        );

        // Open elsewhere: the file is gone, a renamed unhashed copy has the same bytes.
        let mut shared = value.clone();
        shared["name"] = Value::String("gone.safetensors".into());
        std::fs::remove_file(&a.path).unwrap();
        let b = root.join("checkpoints/renamed.safetensors");
        safetensors(&b, 1);
        safetensors(&root.join("checkpoints/other.safetensors"), 2);
        models.scan().unwrap();
        let d = doc(shared);
        let mut n = needs(&d, &models);
        n.retain(|n| !is_open(&n.model));
        assert_eq!(n.len(), 1);
        assert_eq!(n[0].state, NeedState::Missing);
        assert_eq!(n[0].lookup(), input_for(&hf));
        let found = find_renamed(&models, &n[0].model).unwrap();
        assert_eq!(found.path, b);
        assert_eq!(state(&models, &n[0].model), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
