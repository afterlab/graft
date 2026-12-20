//! The disk cache: node outputs of `cache: disk` nodes under `<cache_dir>/<2 hex>/<key>/`. Tensors are
//! stored bit-exact as safetensors in their original dtype; constants and descriptor values as JSON.
//! Entries are written to a temporary folder and renamed into place; the folder is kept under its byte
//! bound by evicting the least recently used entries (modification time, refreshed on every hit).

use super::safetensors;
use crate::value::{Ident, Val, Value, const_type, hex, typed_const};
use graft_compile::CacheKey;
use graft_protocol::{ValueDesc, ValueMeta};
use graft_types::*;
use graft_workers::{EnvId, HostData, HostValue};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

const ENTRY: &str = "entry.json";
const FORMAT: u32 = 1;

/// A value ready to be written: tensors already exported to the host.
#[derive(Clone, Debug)]
pub(crate) enum Item {
    Const(ConstValue),
    Desc(EnvId, ValueDesc),
    Bundle(Arc<HostValue>),
    List(Vec<(Item, Ident)>),
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Stored {
    Const {
        ty: Option<Type>,
        value: serde_json::Value,
    },
    Desc {
        env: String,
        desc: ValueDesc,
    },
    Bundle {
        file: String,
        ty: Type,
        meta: ValueMeta,
        sha256: String,
    },
    List {
        items: Vec<(Stored, String)>,
    },
}

#[derive(Serialize, Deserialize)]
struct Entry {
    format: u32,
    ports: BTreeMap<PortName, (Stored, String)>,
    /// What the node warned about when it made these values (`ctx.log.warning`), said again on a hit; entries of 0.1.0 have none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
}

#[derive(Deserialize)]
struct Said {
    #[serde(default)]
    warnings: Vec<String>,
}

pub(crate) struct DiskCache {
    dir: PathBuf,
    limit: u64,
    write: Mutex<()>,
}

fn unhex(s: &str) -> Option<Ident> {
    let mut out = [0u8; 32];
    if s.len() != 64 {
        return None;
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

impl DiskCache {
    pub fn new(dir: PathBuf, limit: u64) -> Self {
        Self {
            dir,
            limit,
            write: Mutex::new(()),
        }
    }

    fn entry_dir(&self, key: &CacheKey) -> PathBuf {
        let k = key.to_string();
        self.dir.join(&k[..2]).join(k)
    }

    /// Writes an entry; returns its size in bytes.
    pub fn store(
        &self,
        key: &CacheKey,
        ports: Vec<(PortName, Item, Ident)>,
        warnings: Vec<String>,
    ) -> io::Result<u64> {
        let _g = crate::lock(&self.write);
        let final_dir = self.entry_dir(key);
        if final_dir.join(ENTRY).is_file() {
            return Ok(0);
        }
        let tmp = self
            .dir
            .join("tmp")
            .join(format!("{key}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp)?;
        let mut files = 0usize;
        let mut size = 0u64;
        let mut entry = Entry {
            format: FORMAT,
            ports: BTreeMap::new(),
            warnings,
        };
        for (port, item, id) in ports {
            let stored = to_stored(&tmp, item, &mut files, &mut size)?;
            entry.ports.insert(port, (stored, hex(&id)));
        }
        let text = serde_json::to_vec_pretty(&entry)?;
        size += text.len() as u64;
        std::fs::write(tmp.join(ENTRY), text)?;
        std::fs::create_dir_all(final_dir.parent().expect("entry dirs have a parent"))?;
        // Retried on Windows: a folder cannot be renamed while a scanner reads a file just written in it.
        if let Err(e) = graft_types::fs_util::rename(&tmp, &final_dir) {
            let _ = std::fs::remove_dir_all(&tmp);
            return Err(e);
        }
        self.evict()?;
        Ok(size)
    }

    /// Reads an entry back; `None` when absent or unreadable (a damaged entry is removed).
    pub fn load(&self, key: &CacheKey) -> Option<BTreeMap<PortName, Value>> {
        let dir = self.entry_dir(key);
        let text = std::fs::read(dir.join(ENTRY)).ok()?;
        let read = || -> io::Result<BTreeMap<PortName, Value>> {
            let entry: Entry = serde_json::from_slice(&text)?;
            if entry.format != FORMAT {
                return Err(io::Error::other("old cache format"));
            }
            entry
                .ports
                .into_iter()
                .map(|(p, (s, id))| Ok((p, from_stored(&dir, s, &id)?)))
                .collect()
        };
        match read() {
            Ok(v) => {
                let _ = std::fs::File::open(dir.join(ENTRY))
                    .and_then(|f| f.set_modified(SystemTime::now()));
                Some(v)
            }
            Err(e) => {
                tracing::warn!(target: "graft::cache", "dropping disk cache entry {key}: {e}");
                let _ = std::fs::remove_dir_all(&dir);
                None
            }
        }
    }

    /// What the node warned about when it made the entry of `key`; none when there is no entry or it has none.
    pub fn warnings(&self, key: &CacheKey) -> Vec<String> {
        std::fs::read(self.entry_dir(key).join(ENTRY))
            .ok()
            .and_then(|text| serde_json::from_slice::<Said>(&text).ok())
            .map(|said| said.warnings)
            .unwrap_or_default()
    }

    /// Entries (key folder, bytes, last use), oldest first.
    fn entries(&self) -> Vec<(PathBuf, u64, SystemTime)> {
        let mut out = Vec::new();
        let Ok(shards) = std::fs::read_dir(&self.dir) else {
            return out;
        };
        // Others keep their files in this folder too: `te`, the cache of encoded prompts.
        let hex = |name: &str| name.len() == 2 && name.bytes().all(|b| b.is_ascii_hexdigit());
        let ours = |s: &std::fs::DirEntry| s.file_name().to_str().is_some_and(hex);
        for shard in shards.flatten().filter(ours) {
            for e in std::fs::read_dir(shard.path())
                .into_iter()
                .flatten()
                .flatten()
            {
                let p = e.path();
                let used = std::fs::metadata(p.join(ENTRY))
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                let bytes = std::fs::read_dir(&p)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter_map(|f| f.metadata().ok())
                    .map(|m| m.len())
                    .sum();
                out.push((p, bytes, used));
            }
        }
        out.sort_by_key(|(_, _, t)| *t);
        out
    }

    fn evict(&self) -> io::Result<()> {
        let entries = self.entries();
        let mut total: u64 = entries.iter().map(|(_, b, _)| b).sum();
        for (path, bytes, _) in entries {
            if total <= self.limit {
                break;
            }
            // Retried on Windows, where an entry another reader has open cannot be deleted at once.
            graft_types::fs_util::remove_dir_all(&path)?;
            total -= bytes;
        }
        Ok(())
    }

    /// Total bytes on disk (for the demo transcript and the UI).
    pub fn usage(&self) -> (usize, u64) {
        let e = self.entries();
        (e.len(), e.iter().map(|(_, b, _)| b).sum())
    }
}

fn to_stored(dir: &Path, item: Item, files: &mut usize, size: &mut u64) -> io::Result<Stored> {
    Ok(match item {
        Item::Const(c) => Stored::Const {
            ty: const_type(&c),
            value: serde_json::to_value(&c)?,
        },
        Item::Desc(env, desc) => Stored::Desc { env: env.0, desc },
        Item::Bundle(h) => match &h.data {
            HostData::Bundle(b) => {
                *files += 1;
                let file = format!("t{files}.safetensors");
                *size += safetensors::write(&dir.join(&file), b)?;
                Stored::Bundle {
                    file,
                    ty: h.ty.clone(),
                    meta: h.meta.clone(),
                    sha256: b.digest(),
                }
            }
            HostData::Plain(repr) => Stored::Desc {
                env: String::new(),
                desc: ValueDesc {
                    ty: h.ty.clone(),
                    repr: repr.clone(),
                    meta: h.meta.clone(),
                },
            },
        },
        Item::List(items) => Stored::List {
            items: items
                .into_iter()
                .map(|(i, id)| Ok((to_stored(dir, i, files, size)?, hex(&id))))
                .collect::<io::Result<_>>()?,
        },
    })
}

fn from_stored(dir: &Path, s: Stored, id: &str) -> io::Result<Value> {
    let id = unhex(id).ok_or_else(|| io::Error::other("bad identity"))?;
    let v = match s {
        Stored::Const { ty, value } => Val::Const(typed_const(ty.as_ref(), &value)),
        Stored::Desc { env, desc } => {
            if let graft_protocol::ValueRepr::File { path, .. } = &desc.repr
                && !Path::new(path).is_file()
            {
                return Err(io::Error::other(format!("cached file {path} is gone")));
            }
            Val::Worker {
                env: EnvId(env),
                desc: Arc::new(desc),
                hold: None,
            }
        }
        Stored::Bundle {
            file,
            ty,
            meta,
            sha256,
        } => {
            let bundle = safetensors::read(&dir.join(&file))?;
            if bundle.digest() != sha256 {
                return Err(io::Error::other(format!("{file}: content hash changed")));
            }
            Val::Host(Arc::new(HostValue {
                ty,
                meta,
                data: HostData::Bundle(bundle),
            }))
        }
        Stored::List { items } => Val::List(
            items
                .into_iter()
                .map(|(s, i)| from_stored(dir, s, &i))
                .collect::<io::Result<_>>()?,
        ),
    };
    Ok(Value { v, id })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The encoded prompts lie in `te` of the same folder: taken for an entry, they stopped the clean-up, and
    /// the cache grew past its limit.
    #[test]
    fn the_limit_holds_beside_the_cache_of_encoded_prompts() {
        let dir = std::env::temp_dir().join(format!("graft-disk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let prompt = dir.join("te").join("prompt.safetensors");
        std::fs::create_dir_all(dir.join("te")).expect("a folder");
        std::fs::write(&prompt, b"prompt").expect("a file");
        let cache = DiskCache::new(dir.clone(), 1);
        let one = || vec![(PortName::new("n"), Item::Const(ConstValue::Int(1)), [0; 32])];
        cache
            .store(&CacheKey([1; 32]), one(), Vec::new())
            .expect("stored");
        assert_eq!(cache.usage().0, 0, "over the limit of one byte");
        assert!(prompt.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A node's warning is part of what it made: an entry brings it back in the next session, and an entry
    /// written before (no `warnings` in it) brings none and is still read.
    #[test]
    fn an_entry_keeps_what_its_node_warned_about() {
        let dir = std::env::temp_dir().join(format!("graft-disk-warn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = DiskCache::new(dir.clone(), u64::MAX);
        let one = || vec![(PortName::new("n"), Item::Const(ConstValue::Int(1)), [0; 32])];
        let (said, quiet, old) = (CacheKey([2; 32]), CacheKey([3; 32]), CacheKey([4; 32]));
        cache
            .store(&said, one(), vec!["the input x does nothing".into()])
            .expect("stored");
        cache.store(&quiet, one(), Vec::new()).expect("stored");
        cache.store(&old, one(), Vec::new()).expect("stored");
        let entry = cache.entry_dir(&old).join(ENTRY);
        let text = std::fs::read_to_string(&entry).expect("an entry");
        assert!(
            !text.contains("warnings"),
            "an entry without warnings writes none: 0.1.0 reads it as before"
        );
        let again = DiskCache::new(dir.clone(), u64::MAX);
        assert_eq!(
            again.warnings(&said),
            vec!["the input x does nothing".to_owned()]
        );
        assert!(again.warnings(&quiet).is_empty() && again.warnings(&old).is_empty());
        assert!(
            again.warnings(&CacheKey([9; 32])).is_empty(),
            "no entry, no warning"
        );
        assert!(again.load(&said).is_some() && again.load(&old).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
