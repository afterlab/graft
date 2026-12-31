//! Which saved workflows use an asset: a scan of the workflows folder that is kept, with the size and time of each file,
//! so that only what changed is read again.

use crate::store::lock;
use graft_types::{
    AssetId, AssetUse,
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
        let uses = uses.collect();
        *seen = Some(now);
        uses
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
                _ => Seen {
                    size,
                    mtime,
                    uses: if size <= MAX_FILE {
                        fs::read(&path).map_or(Vec::new(), |b| mentions(&b))
                    } else {
                        Vec::new()
                    },
                },
            };
            out.insert(path, seen);
        }
    }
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
