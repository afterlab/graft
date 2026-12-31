//! The disk cache: node outputs of `cache: disk` nodes under `<cache_dir>/<2 hex>/<key>/`. Tensors are
//! stored bit-exact as safetensors in their original dtype; constants and descriptor values as JSON.
//! Entries are written to a temporary folder and renamed into place; room is made before one is written, by
//! evicting the least recently used entries (modification time, refreshed on every hit), so the folder stays
//! under its byte bound. Links in the folder are not followed.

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
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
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
    limit: AtomicU64,
    /// Bytes of the entries, when they were last counted.
    known: AtomicU64,
    write: Mutex<()>,
}

/// The folder an entry is written in; it goes when the entry was not finished.
struct Unfinished(PathBuf);

impl Drop for Unfinished {
    fn drop(&mut self) {
        let _ = graft_types::fs_util::remove_dir_all(&self.0);
    }
}

impl Item {
    /// The bytes of its tensors, which are nearly all it takes on the disk.
    pub fn bytes(&self) -> u64 {
        match self {
            Item::Const(_) | Item::Desc(..) => 0,
            Item::Bundle(h) => h.bundle().map_or(0, |b| b.data_len()),
            Item::List(items) => items.iter().map(|(i, _)| i.bytes()).sum(),
        }
    }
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
            limit: AtomicU64::new(limit),
            known: AtomicU64::new(0),
            write: Mutex::new(()),
        }
    }

    pub fn set_limit(&self, bytes: u64) {
        self.limit.store(bytes, Ordering::Relaxed);
    }

    /// An entry of this size fits under the limit.
    pub fn takes(&self, bytes: u64) -> bool {
        bytes < self.limit.load(Ordering::Relaxed)
    }

    /// The size when it was last counted.
    pub fn known(&self) -> u64 {
        self.known.load(Ordering::Relaxed)
    }

    /// Removes what engines that ended left half written: `<dir>/tmp/<key>-<pid>`. `held`: an engine of that process
    /// still runs.
    pub fn clean_unfinished(&self, held: impl Fn(u32) -> bool) {
        let tmp = self.dir.join("tmp");
        if !tmp.symlink_metadata().is_ok_and(|m| m.is_dir()) {
            return;
        }
        for e in std::fs::read_dir(&tmp).into_iter().flatten().flatten() {
            let name = e.file_name();
            let owner = name.to_str().and_then(|n| {
                let (key, pid) = n.rsplit_once('-')?;
                unhex(key)?;
                pid.parse::<u32>().ok()
            });
            if owner.is_some_and(|pid| !held(pid)) {
                let _ = graft_types::fs_util::remove_dir_all(&e.path());
            }
        }
    }

    fn entry_dir(&self, key: &CacheKey) -> PathBuf {
        let k = key.to_string();
        self.dir.join(&k[..2]).join(k)
    }

    /// Writes an entry; returns its size in bytes, 0 when it is there already or larger than the whole cache may be.
    /// On a full disk the oldest entries make room for it once.
    pub fn store(
        &self,
        key: &CacheKey,
        ports: Vec<(PortName, Item, Ident)>,
        warnings: Vec<String>,
    ) -> io::Result<u64> {
        let _g = crate::lock(&self.write);
        if self.entry_dir(key).join(ENTRY).is_file() {
            return Ok(0);
        }
        let need: u64 = ports.iter().map(|(_, item, _)| item.bytes()).sum();
        let limit = self.limit.load(Ordering::Relaxed);
        if !self.takes(need) {
            return Ok(0);
        }
        self.evict(limit - need);
        let size = match self.write(key, ports.clone(), warnings.clone()) {
            Err(e) if e.kind() == io::ErrorKind::StorageFull => {
                self.evict(self.known().saturating_sub(need.max(1)));
                self.write(key, ports, warnings)
            }
            written => written,
        }?;
        self.known.fetch_add(size, Ordering::Relaxed);
        self.evict(limit); // its text and headers count too
        Ok(size)
    }

    fn write(
        &self,
        key: &CacheKey,
        ports: Vec<(PortName, Item, Ident)>,
        warnings: Vec<String>,
    ) -> io::Result<u64> {
        let final_dir = self.entry_dir(key);
        let tmp = self
            .dir
            .join("tmp")
            .join(format!("{key}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp)?;
        let unfinished = Unfinished(tmp.clone());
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
        graft_types::fs_util::rename(&tmp, &final_dir)?;
        std::mem::forget(unfinished);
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
        let folder = |e: &std::fs::DirEntry| e.file_type().is_ok_and(|t| t.is_dir());
        let ours = |s: &std::fs::DirEntry| s.file_name().to_str().is_some_and(hex) && folder(s);
        for shard in shards.flatten().filter(ours) {
            for e in std::fs::read_dir(shard.path())
                .into_iter()
                .flatten()
                .flatten()
                .filter(folder)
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

    /// Deletes the least recently used entries until at most `most` bytes are left; gives the bytes that went. One
    /// that cannot be deleted now stays until the next time.
    fn evict(&self, most: u64) -> u64 {
        let entries = self.entries();
        let before: u64 = entries.iter().map(|(_, b, _)| b).sum();
        let mut total = before;
        for (path, bytes, _) in entries {
            if total <= most {
                break;
            }
            // Retried on Windows, where an entry another reader has open cannot be deleted at once.
            if graft_types::fs_util::remove_dir_all(&path).is_ok() {
                total -= bytes;
            }
        }
        self.known.store(total, Ordering::Relaxed);
        before - total
    }

    /// Back under the limit.
    pub fn enforce(&self) -> u64 {
        let _g = crate::lock(&self.write);
        self.evict(self.limit.load(Ordering::Relaxed))
    }

    /// Deletes the oldest entries until `bytes` went.
    pub fn free_up(&self, bytes: u64) -> u64 {
        let _g = crate::lock(&self.write);
        let all = self.entries().iter().map(|(_, b, _)| b).sum::<u64>();
        self.evict(all.saturating_sub(bytes))
    }

    /// Entries and total bytes on disk (for the demo transcript and the UI).
    pub fn usage(&self) -> (usize, u64) {
        let e = self.entries();
        let bytes = e.iter().map(|(_, b, _)| b).sum();
        self.known.store(bytes, Ordering::Relaxed);
        (e.len(), bytes)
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
        cache.set_limit(u64::MAX);
        cache
            .store(&CacheKey([1; 32]), one(), Vec::new())
            .expect("stored");
        assert_eq!(cache.usage().0, 1);
        cache.free_up(u64::MAX);
        assert_eq!(cache.usage().0, 0);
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

    fn picture(bytes: usize) -> Vec<(PortName, Item, Ident)> {
        let tensor = graft_workers::HostTensor {
            name: "image".into(),
            dtype: "U8".into(),
            shape: vec![bytes as u64],
            data: vec![7; bytes],
        };
        let value = HostValue {
            ty: Type::Image,
            meta: graft_protocol::ValueMeta::None,
            data: HostData::Bundle(graft_workers::TensorBundle {
                tensors: vec![tensor],
                meta: serde_json::Value::Null,
            }),
        };
        vec![(
            PortName::new("image"),
            Item::Bundle(Arc::new(value)),
            [0; 32],
        )]
    }

    #[test]
    fn room_is_made_before_an_entry_is_written() {
        let dir = std::env::temp_dir().join(format!("graft-disk-room-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cache = DiskCache::new(dir.clone(), 250_000);
        let key = |n: u8| CacheKey([n; 32]);
        for n in 1..=2 {
            cache.store(&key(n), picture(100_000), Vec::new()).unwrap();
        }
        // Neither the entry before nor any other goes for one that can never fit.
        assert_eq!(
            cache.store(&key(3), picture(300_000), Vec::new()).unwrap(),
            0
        );
        assert_eq!(cache.usage().0, 2);
        cache.store(&key(4), picture(200_000), Vec::new()).unwrap();
        assert!(cache.load(&key(4)).is_some() && cache.usage().0 == 1);
        assert_eq!(cache.known(), cache.usage().1);
        // The old one is gone before the first byte of the new one is written, which fails here.
        std::fs::write(dir.join("06"), b"").unwrap();
        assert!(cache.store(&key(6), picture(200_000), Vec::new()).is_err());
        assert_eq!(cache.usage().0, 0);
        cache.set_limit(0);
        assert_eq!(cache.store(&key(5), picture(1), Vec::new()).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failed_write_leaves_nothing() {
        let dir = std::env::temp_dir().join(format!("graft-disk-failed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // A file where the entry's folder should go.
        std::fs::write(dir.join("01"), b"").unwrap();
        let cache = DiskCache::new(dir.clone(), u64::MAX);
        let key = CacheKey([1; 32]);
        assert!(cache.store(&key, picture(1000), Vec::new()).is_err());
        assert_eq!(std::fs::read_dir(dir.join("tmp")).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
