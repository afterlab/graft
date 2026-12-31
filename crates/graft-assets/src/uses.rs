//! Which saved workflows use an asset or a model: one scan of the workflows folder that is kept, with the size and time of
//! each file, so that only what changed is read again.

use crate::store::lock;
use graft_types::{
    AssetId, AssetUse, ModelRef,
    docfile::{is_workflow_file, stem},
    fs_util::write_atomic,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Mutex,
};

/// Deeper folders are not looked into; a link to a folder is not followed.
const MAX_DEPTH: usize = 16;
const MAX_FILE: u64 = 256 << 20;

/// One name of a workflow's `assets` table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mention {
    pub name: String,
    pub id: AssetId,
    pub version: u32,
}

#[derive(Clone, Serialize, Deserialize)]
struct Seen {
    size: u64,
    mtime: String,
    uses: Vec<Mention>,
    /// The models its inputs name, each once. A list kept before there was this field is read again.
    models: Vec<ModelRef>,
}

/// The scan with what it found the last time.
pub struct WorkflowScan {
    /// Where it is kept between starts; it can be made again.
    kept: PathBuf,
    seen: Mutex<Option<BTreeMap<PathBuf, Seen>>>,
}

impl WorkflowScan {
    pub fn new(kept: PathBuf) -> Self {
        Self {
            kept,
            seen: Mutex::default(),
        }
    }

    /// The workflows in `folders` that use `id`, by path.
    pub fn used_by(&self, id: &AssetId, folders: &[PathBuf]) -> Vec<AssetUse> {
        self.read(folders, |now| {
            let uses = now.iter().flat_map(|(path, s)| {
                s.uses
                    .iter()
                    .filter(|m| m.id == *id)
                    .map(move |m| AssetUse {
                        title: stem(path).unwrap_or_default(),
                        path: Some(path.clone()),
                        doc: None,
                        name: m.name.clone(),
                        version: m.version,
                    })
            });
            uses.collect()
        })
    }

    /// The models each workflow in `folders` names, by path; those without one are left out.
    pub fn models(&self, folders: &[PathBuf]) -> Vec<(PathBuf, Vec<ModelRef>)> {
        self.read(folders, |now| {
            let named = now.iter().filter(|(_, s)| !s.models.is_empty());
            named.map(|(p, s)| (p.clone(), s.models.clone())).collect()
        })
    }

    /// Brings the scan up to date and gives it to `f`.
    fn read<T>(&self, folders: &[PathBuf], f: impl FnOnce(&BTreeMap<PathBuf, Seen>) -> T) -> T {
        let mut seen = lock(&self.seen);
        let old = seen.take().unwrap_or_else(|| {
            fs::read(&self.kept)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or_default()
        });
        let mut now = BTreeMap::new();
        for dir in folders {
            walk(dir, 0, &old, &mut now);
        }
        let same = old.len() == now.len()
            && now.iter().all(|(p, s)| {
                old.get(p)
                    .is_some_and(|o| (o.size, &o.mtime) == (s.size, &s.mtime))
            });
        if !same
            && let Ok(json) = serde_json::to_vec(&now)
            && let Err(e) = write_atomic(&self.kept, &json)
        {
            tracing::warn!("{}: {e}", self.kept.display());
        }
        let told = f(&now);
        *seen = Some(now);
        told
    }
}

fn walk(
    dir: &Path,
    depth: usize,
    old: &BTreeMap<PathBuf, Seen>,
    out: &mut BTreeMap<PathBuf, Seen>,
) {
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(kind) = e.file_type() else { continue };
        let path = e.path();
        if kind.is_dir() {
            if depth < MAX_DEPTH {
                walk(&path, depth + 1, old, out);
            }
        } else if is_workflow_file(&path)
            && let Ok(meta) = fs::metadata(&path)
            && meta.is_file()
        {
            let (size, mtime) = (meta.len(), crate::disk::mtime(&meta));
            let seen = match old.get(&path) {
                Some(s) if (s.size, &s.mtime) == (size, &mtime) => s.clone(),
                _ => {
                    let small = size <= MAX_FILE;
                    let text = small.then(|| fs::read(&path).ok()).flatten();
                    let text = text.unwrap_or_default();
                    Seen {
                        size,
                        mtime,
                        uses: mentions(&text),
                        models: models(&text),
                    }
                }
            };
            out.insert(path, seen);
        }
    }
}

/// The models a workflow file names anywhere, each once; not those a template leaves open. Empty when the file is no
/// workflow.
pub fn models(json: &[u8]) -> Vec<ModelRef> {
    let mut doc: serde_json::Value = serde_json::from_slice(json).unwrap_or_default();
    let mut out: Vec<ModelRef> = Vec::new();
    graft_registry::for_each_ref(&mut doc, &mut |_, mut m| {
        let open = m.sha256.is_none() && m.name.contains('*');
        m.sources = Vec::new();
        if !open && !out.contains(&m) {
            out.push(m);
        }
    });
    out
}

/// The `assets` table of a workflow file; empty when there is none or the file is no workflow.
pub fn mentions(json: &[u8]) -> Vec<Mention> {
    #[derive(Deserialize)]
    struct Doc {
        #[serde(default)]
        assets: BTreeMap<String, serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Entry {
        id: AssetId,
        version: u32,
    }
    let doc: Doc = serde_json::from_slice(json).unwrap_or(Doc {
        assets: BTreeMap::new(),
    });
    doc.assets
        .into_iter()
        .filter_map(|(name, v)| {
            let e: Entry = serde_json::from_value(v).ok()?;
            Some(Mention {
                name,
                id: e.id,
                version: e.version,
            })
        })
        .collect()
}
