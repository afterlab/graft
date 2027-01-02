//! The library: what is in memory, how it follows the disk, and how a change is written.
//!
//! The item file is the truth. Memory is a copy of it that every write and every change seen in the folder brings up to
//! date. A write takes the lock all Grafts on the folder share, reads the item again, and compares the revision.

use crate::{
    Result,
    disk::{self, Layout},
    ops,
    query::Entry,
};
use graft_types::{
    ASSET_FORMAT, ASSET_FORMAT_VERSION, Asset, AssetBinding, AssetChange, AssetError, AssetFile,
    AssetId, AssetLora, AssetUndo, DamagedAsset, Sha256,
    asset_names::{KnownNames, free_name, name_key},
    fs_util::{retry_busy, rfc3339_now},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime},
};

/// States of an asset kept for Undo.
const KEEP_BEFORE: usize = 20;
/// A file changed this short before it was read may change again within the same tick of its clock.
const TICK: Duration = Duration::from_secs(2);
/// An item file is text; anything this large is something else.
const MAX_ITEM: u64 = 256 << 20;
/// Free space Graft leaves on the disk when nobody says otherwise.
pub const KEEP_FREE: u64 = 10 << 30;

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Finds an installed LoRA by its file name, for a Character card.
pub type LoraFinder = Arc<dyn Fn(&str) -> Option<AssetLora> + Send + Sync>;

/// Where a library is and what it may use.
#[derive(Clone)]
pub struct Options {
    /// `<data>/assets`.
    pub root: PathBuf,
    /// Small pictures; can be made again.
    pub thumbs: PathBuf,
    /// Bytes that stay free on the disk when files are copied in.
    pub keep_free: u64,
    /// Stills of videos, and pictures in formats Graft does not read itself.
    pub ffmpeg: Option<PathBuf>,
    pub ffprobe: Option<PathBuf>,
    pub find_lora: Option<LoraFinder>,
}

impl Options {
    pub fn new(root: impl Into<PathBuf>, thumbs: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            thumbs: thumbs.into(),
            keep_free: KEEP_FREE,
            ffmpeg: None,
            ffprobe: None,
            find_lora: None,
        }
    }
}

/// How a file looked when it was read.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stamp {
    len: u64,
    mtime: Option<SystemTime>,
    inode: u64,
    /// Read so soon after the change that a second one may look the same.
    fresh: bool,
}

impl Stamp {
    fn of(meta: &fs::Metadata) -> Self {
        let mtime = meta.modified().ok();
        #[cfg(unix)]
        let inode = std::os::unix::fs::MetadataExt::ino(meta);
        #[cfg(not(unix))]
        let inode = 0;
        Self {
            len: meta.len(),
            mtime,
            inode,
            fresh: mtime.is_none_or(|t| t.elapsed().is_ok_and(|e| e < TICK)),
        }
    }

    fn same(&self, now: &Self) -> bool {
        !self.fresh && (self.len, self.mtime, self.inode) == (now.len, now.mtime, now.inode)
    }
}

/// One item file as it was read: the asset, or why it cannot be read.
#[derive(Clone)]
struct Slot {
    stamp: Stamp,
    read: std::result::Result<Arc<Entry>, String>,
}

type Slots = BTreeMap<AssetId, Slot>;

#[derive(Default)]
struct State {
    loaded: bool,
    /// Why the folder could not be read the last time.
    problem: Option<String>,
    items: Slots,
    deleted: Slots,
    derived: Option<Arc<Derived>>,
}

/// What is worked out from the whole library, once after every change.
pub(crate) struct Derived {
    pub entries: Vec<Arc<Entry>>,
    pub damaged: Vec<DamagedAsset>,
    pub bytes: u64,
    known: Arc<KnownNames>,
    by_name: HashMap<String, Arc<Entry>>,
    /// The copies: path and what they hold.
    copies: HashMap<PathBuf, Sha256>,
}

impl State {
    /// The entry that counts: a crash between two steps of a delete leaves both, and the later one is right.
    fn slot(&self, id: &AssetId) -> Option<&Slot> {
        match (self.items.get(id), self.deleted.get(id)) {
            (Some(a), Some(b)) => match (&a.read, &b.read) {
                (Ok(x), Ok(y)) if y.asset.rev > x.asset.rev => Some(b),
                (Err(_), Ok(_)) => Some(b),
                _ => Some(a),
            },
            (a, b) => a.or(b),
        }
    }

    fn ids(&self) -> BTreeSet<&AssetId> {
        self.items.keys().chain(self.deleted.keys()).collect()
    }

    fn derived(&mut self, layout: &Layout) -> Arc<Derived> {
        if let Some(d) = &self.derived {
            return d.clone();
        }
        let mut entries: Vec<Arc<Entry>> = Vec::new();
        for id in self.ids() {
            if let Some(Ok(e)) = self.slot(id).map(|s| &s.read) {
                entries.push(e.clone());
            }
        }
        let folders = [("items", &self.items), ("deleted", &self.deleted)];
        let damaged = folders
            .into_iter()
            .flat_map(|(dir, slots)| slots.iter().map(move |(id, s)| (dir, id, s)))
            .filter_map(|(dir, id, s)| {
                Some(DamagedAsset {
                    file: format!("{dir}/{id}.json"),
                    message: s.read.as_ref().err()?.clone(),
                })
            })
            .collect();
        // Of two with one name (a folder put together by hand) the older counts.
        let mut live: Vec<&Arc<Entry>> = entries.iter().filter(|e| e.deleted.is_none()).collect();
        live.sort_by(|a, b| (&a.asset.made, &a.asset.id).cmp(&(&b.asset.made, &b.asset.id)));
        let labels = |a: &Asset| -> Vec<String> {
            a.now().map_or(Vec::new(), |v| {
                v.files.iter().map(|f| f.label.clone()).collect()
            })
        };
        let known = KnownNames::new(live.iter().map(|e| (&e.asset.name, labels(&e.asset))));
        let mut by_name = HashMap::new();
        for e in &live {
            by_name
                .entry(name_key(&e.asset.name))
                .or_insert_with(|| (*e).clone());
        }
        let (mut copies, mut bytes) = (HashMap::new(), 0);
        for f in entries.iter().flat_map(|e| files_of(&e.asset)) {
            if f.link.is_none() && copies.insert(layout.path_of(f), f.sha256.clone()).is_none() {
                bytes += f.bytes;
            }
        }
        let derived = Arc::new(Derived {
            entries,
            damaged,
            bytes,
            known: Arc::new(known),
            by_name,
            copies,
        });
        self.derived = Some(derived.clone());
        derived
    }
}

pub(crate) fn files_of(a: &Asset) -> impl Iterator<Item = &AssetFile> {
    a.versions.iter().flat_map(|v| &v.files)
}

/// The user's library of assets. Every method may wait for the disk, but `find`, `known_names`, `bind` and
/// `known_hash`, which read what is in memory once the library is loaded.
pub struct Library {
    pub(crate) layout: Layout,
    pub(crate) options: Mutex<Options>,
    keep_free: AtomicU64,
    state: Mutex<State>,
    loaded: Condvar,
    /// One writer of this process at a time; the lock file is for the others.
    writing: Mutex<()>,
    /// Hashes of linked files, by path, size and time.
    pub(crate) hashes: Mutex<HashMap<(PathBuf, u64, String), Sha256>>,
    /// One small picture is made at a time; those that could not be made are not tried again.
    pub(crate) no_thumb: Mutex<HashSet<Sha256>>,
    #[cfg(test)]
    pub(crate) free: Mutex<Option<u64>>,
}

/// What a write may do while it holds the lock.
pub(crate) struct Writer<'a> {
    pub lib: &'a Library,
    pub now: String,
    _lock: disk::Lock,
    _one: MutexGuard<'a, ()>,
}

impl Library {
    /// The library in `options.root`. Nothing is read yet: call [`load`](Self::load) on a helper thread; whoever asks
    /// before that waits for it.
    pub fn new(options: Options) -> Self {
        Self {
            layout: Layout {
                root: options.root.clone(),
            },
            keep_free: AtomicU64::new(options.keep_free),
            options: Mutex::new(options),
            state: Mutex::default(),
            loaded: Condvar::new(),
            writing: Mutex::default(),
            hashes: Mutex::default(),
            no_thumb: Mutex::default(),
            #[cfg(test)]
            free: Mutex::default(),
        }
    }

    /// Reads every item. An unreadable folder is remembered and said by the calls.
    pub fn load(&self) {
        let problem = self.refresh().err().map(|e| e.to_string());
        if let Some(p) = &problem {
            tracing::warn!("the asset library cannot be read: {p}");
        }
        lock(&self.state).loaded = true;
        self.loaded.notify_all();
    }

    /// Whether [`load`](Self::load) is done, for who may not wait.
    pub fn is_loaded(&self) -> bool {
        lock(&self.state).loaded
    }

    /// Free space that must stay on the disk when files are copied in (Preferences).
    pub fn set_keep_free(&self, bytes: u64) {
        self.keep_free.store(bytes, Ordering::Relaxed);
    }

    /// The folders whose changes concern the library, for a watcher that then calls [`refresh`](Self::refresh).
    pub fn watched(&self) -> Vec<PathBuf> {
        let dirs = vec![self.layout.items(), self.layout.deleted()];
        for d in &dirs {
            if let Err(e) = fs::create_dir_all(d) {
                tracing::warn!("{}: {e}", d.display());
            }
        }
        dirs
    }

    fn state(&self) -> MutexGuard<'_, State> {
        let mut s = lock(&self.state);
        while !s.loaded {
            s = self.loaded.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s
    }

    pub(crate) fn derived(&self) -> Result<Arc<Derived>> {
        let mut s = self.state();
        if let Some(p) = &s.problem {
            return Err(AssetError::Io { message: p.clone() });
        }
        Ok(s.derived(&self.layout))
    }

    /// Brings memory up to date with the folder; gives the assets that are different now. Another Graft writes at any
    /// time: it writes whole files, so what is read here is always one state or the next.
    pub fn refresh(&self) -> Result<Vec<AssetId>> {
        let (old_items, old_deleted) = {
            let s = lock(&self.state);
            (s.items.clone(), s.deleted.clone())
        };
        let read = |dir: PathBuf, old: &Slots| {
            read_folder(&dir, old).map_err(|e| disk::io_error(&dir, &e))
        };
        // Deleted first: a delete writes there before it takes the item away, so nothing is missed between the two.
        let found = read(self.layout.deleted(), &old_deleted)
            .and_then(|d| Ok((read(self.layout.items(), &old_items)?, d)));
        let mut s = lock(&self.state);
        let (items, deleted) = match found {
            Ok(f) => f,
            Err(e) => {
                s.problem = Some(e.to_string());
                return Err(e);
            }
        };
        s.problem = None;
        let mut changed = BTreeSet::new();
        update(&mut s.items, items, &old_items, &mut changed);
        update(&mut s.deleted, deleted, &old_deleted, &mut changed);
        if !changed.is_empty() {
            s.derived = None;
        }
        Ok(changed.into_iter().collect())
    }

    /// Runs `change` as the only writer of all Grafts, on what the disk holds now.
    pub(crate) fn write<T>(&self, change: impl FnOnce(&Writer<'_>) -> Result<T>) -> Result<T> {
        drop(self.state());
        let one = lock(&self.writing);
        let held = disk::lock(&self.layout).map_err(|e| disk::io_error(&self.layout.lock(), &e))?;
        disk::make_folders(&self.layout).map_err(|e| disk::io_error(&self.layout.root, &e))?;
        self.refresh()?;
        change(&Writer {
            lib: self,
            now: rfc3339_now(),
            _lock: held,
            _one: one,
        })
    }

    pub(crate) fn entry(&self, id: &AssetId) -> Result<Arc<Entry>> {
        let s = self.state();
        match s.slot(id) {
            Some(slot) => slot.read.clone().map_err(|message| AssetError::Damaged {
                file: format!("{id}.json"),
                message,
            }),
            None => Err(match &s.problem {
                Some(p) => AssetError::Io { message: p.clone() },
                None => AssetError::NotFound {
                    which: id.to_string(),
                },
            }),
        }
    }

    // --- for the compiler and for binding names (N2) -------------------------------------------------------------------

    /// Every name with its labels, for [`find_names`](graft_types::asset_names::find_names). Cheap: made once after a change.
    pub fn known_names(&self) -> Arc<KnownNames> {
        self.derived().map(|d| d.known.clone()).unwrap_or_default()
    }

    /// The asset called `name`, in any case, with or without the @. Not a deleted one.
    pub fn find(&self, name: &str) -> Option<Asset> {
        let d = self.derived().ok()?;
        let e = d
            .by_name
            .get(&name_key(name.trim().trim_start_matches('@')))?;
        Some(e.asset.clone())
    }

    /// The asset with this identity, also when it is deleted.
    pub fn get(&self, id: &AssetId) -> Option<Asset> {
        self.entry(id).ok().map(|e| e.asset.clone())
    }

    /// What a workflow writes into its table when `name` is used for the first time: the name as the library has it and
    /// the current version by identity and content. Asking again later gives the version of then, so a workflow keeps
    /// what it has and asks only for a new name or for "Use version 4".
    pub fn bind(&self, name: &str) -> Option<(String, AssetBinding)> {
        let a = self.find(name)?;
        let binding = a.binding(a.current)?;
        Some((a.name, binding))
    }

    /// The SHA-256 of a copy the library holds, by its path: copies are named by content and never change, so nobody has
    /// to hash them again. None for every other file, a linked one too.
    pub fn known_hash(&self, path: &Path) -> Option<Sha256> {
        self.derived().ok()?.copies.get(path).cloned()
    }

    /// Whether an asset, a deleted one too, holds the file at `path` or points to it. `path` with its links followed.
    pub fn has_file(&self, path: &Path) -> Result<bool> {
        let real = |p: &Path| {
            p.canonicalize()
                .is_ok_and(|p| graft_types::fs_util::simplify(&p) == path)
        };
        let d = self.derived()?;
        let mut files = d.entries.iter().flat_map(|e| files_of(&e.asset));
        Ok(files.any(|f| real(&self.layout.path_of(f))))
    }

    /// Bytes free for files, when the disk says.
    pub(crate) fn room(&self) -> Option<u64> {
        #[cfg(test)]
        if let Some(free) = *lock(&self.free) {
            return Some(free);
        }
        graft_registry::download::free_bytes(&self.layout.root)
    }

    /// Whether `bytes` may be copied in: the free space Graft leaves must still be there afterwards.
    pub(crate) fn check_room(&self, bytes: u64) -> Result<()> {
        let keep = self.keep_free.load(Ordering::Relaxed);
        match self.room() {
            Some(free) if bytes > 0 && free < bytes.saturating_add(keep) => {
                Err(AssetError::NoRoom {
                    needed: bytes.saturating_add(keep) - free,
                })
            }
            _ => Ok(()),
        }
    }
}

/// Puts what was read in place of what was there, but for items another thread has written since (`old` is what the
/// reader started from).
fn update(now: &mut Slots, read: Slots, old: &Slots, changed: &mut BTreeSet<AssetId>) {
    let untouched = |id: &AssetId, now: &Slots| match (now.get(id), old.get(id)) {
        (Some(a), Some(b)) => match (&a.read, &b.read) {
            (Ok(x), Ok(y)) => Arc::ptr_eq(x, y),
            (Err(_), Err(_)) => true,
            _ => false,
        },
        (None, None) => true,
        _ => false,
    };
    let gone: Vec<AssetId> = now
        .keys()
        .filter(|id| !read.contains_key(*id) && untouched(id, now))
        .cloned()
        .collect();
    for id in gone {
        now.remove(&id);
        changed.insert(id);
    }
    for (id, slot) in read {
        if !untouched(&id, now) {
            continue;
        }
        let same = match (now.get(&id).map(|s| &s.read), &slot.read) {
            (Some(Ok(a)), Ok(b)) => Arc::ptr_eq(a, b) || a.asset == b.asset,
            (Some(Err(a)), Err(b)) => a == b,
            _ => false,
        };
        if !same {
            changed.insert(id.clone());
        }
        now.insert(id, slot);
    }
}

fn read_folder(dir: &Path, old: &Slots) -> io::Result<Slots> {
    let mut out = Slots::new();
    for name in disk::names(dir)? {
        let Some(id) = disk::item_id(&name) else {
            continue;
        };
        let path = dir.join(&name);
        let stamp = match retry_busy(|| fs::metadata(&path)) {
            Ok(m) => Stamp::of(&m),
            // Deleted between the listing and now.
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                let stamp = Stamp {
                    len: 0,
                    mtime: None,
                    inode: 0,
                    fresh: true,
                };
                let read = Err(e.to_string());
                out.insert(id, Slot { stamp, read });
                continue;
            }
        };
        if let Some(slot) = old.get(&id)
            && slot.stamp.same(&stamp)
        {
            out.insert(id, slot.clone());
            continue;
        }
        let read = match read_item(&path, &id) {
            Ok(Some((asset, deleted))) => Ok(Arc::new(Entry::new(asset, deleted))),
            Ok(None) => continue,
            Err(message) => Err(message),
        };
        out.insert(id, Slot { stamp, read });
    }
    Ok(out)
}

/// An item file; None when it is not there any more. Everything that later becomes a path is checked here.
pub(crate) fn read_item(
    path: &Path,
    id: &AssetId,
) -> std::result::Result<Option<(Asset, Option<String>)>, String> {
    let bytes = match fs::metadata(path) {
        Ok(m) if m.len() > MAX_ITEM => return Err("it is far too large for an item".into()),
        // Windows refuses for a moment while another Graft puts a new file in its place.
        Ok(_) => retry_busy(|| fs::read(path)),
        Err(e) => Err(e),
    };
    let bytes = match bytes {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    parse_item(&bytes, id).map(Some)
}

pub(crate) fn parse_item(
    bytes: &[u8],
    id: &AssetId,
) -> std::result::Result<(Asset, Option<String>), String> {
    #[derive(serde::Deserialize)]
    struct Head {
        format: String,
        version: u32,
    }
    let head: Head = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if head.format != ASSET_FORMAT {
        return Err(format!("it is no asset but {:?}", head.format));
    }
    if head.version > ASSET_FORMAT_VERSION {
        return Err("a newer Graft wrote it".into());
    }
    let mut asset: Asset = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if asset.id != *id {
        return Err(format!("it holds another asset ({})", asset.id));
    }
    check_asset(&asset)?;
    let deleted = asset
        .extra
        .remove("deleted")
        .and_then(|v| v.as_str().map(str::to_owned));
    Ok((asset, deleted))
}

/// What must hold for an asset from a file, whoever wrote it.
pub(crate) fn check_asset(a: &Asset) -> std::result::Result<(), String> {
    if a.now().is_none() {
        return Err(format!("its version {} is not there", a.current));
    }
    let mut numbers = HashSet::new();
    if !a.versions.iter().all(|v| numbers.insert(v.n)) {
        return Err("two of its versions have one number".into());
    }
    for f in files_of(a) {
        if !ops::is_sha(f.sha256.as_str()) {
            return Err(format!("the hash of {:?} is no SHA-256", f.label));
        }
        if disk::safe_name(&f.name) != f.name {
            return Err(format!("{:?} is no file name", f.name));
        }
    }
    Ok(())
}

impl Writer<'_> {
    /// The asset as the disk has it now. A damaged one is refused, so it is never written over.
    pub fn entry(&self, id: &AssetId) -> Result<Arc<Entry>> {
        self.lib.entry(id)
    }

    /// The asset, when it is still the revision the caller saw and not deleted.
    pub fn at(&self, id: &AssetId, rev: Option<u64>) -> Result<Arc<Entry>> {
        let e = self.entry(id)?;
        if e.deleted.is_some() {
            return Err(AssetError::NotFound {
                which: format!("@{}", e.asset.name),
            });
        }
        if rev.is_some_and(|r| r != e.asset.rev) {
            return Err(AssetError::Outdated {
                name: e.asset.name.clone(),
                rev: e.asset.rev,
            });
        }
        Ok(e)
    }

    /// `name`, or the next one that is free; the asset `but` itself does not count.
    pub fn free_name(&self, name: &str, but: Option<&AssetId>) -> Result<String> {
        let d = self.lib.derived()?;
        Ok(free_name(name, |k| {
            d.entries
                .iter()
                .any(|e| e.deleted.is_none() && Some(&e.asset.id) != but && e.key() == k)
        }))
    }

    /// Writes `next`: first the state before (for Undo), then the item, whole or not at all.
    pub fn put(
        &self,
        before: Option<&Entry>,
        next: Asset,
        deleted: Option<String>,
        new_version: bool,
    ) -> Result<AssetChange> {
        let layout = &self.lib.layout;
        if let Some(b) = before {
            let dir = layout.before().join(b.asset.id.as_str());
            let path = dir.join(format!("{}.json", b.asset.rev));
            disk::write_whole(&path, &to_json(&b.asset, b.deleted.as_deref())?)
                .map_err(|e| disk::io_error(&path, &e))?;
        }
        testing::at("before");
        self.save(&next, deleted.clone())?;
        self.forget_oldest(&next.id);
        Ok(AssetChange {
            undo: Some(AssetUndo {
                id: next.id.clone(),
                rev: next.rev,
            }),
            asset: next,
            new_version,
        })
    }

    /// Writes the item without a new state for Undo.
    pub fn save(&self, asset: &Asset, deleted: Option<String>) -> Result<()> {
        let layout = &self.lib.layout;
        let name = format!("{}.json", asset.id);
        let (dir, other) = match deleted {
            Some(_) => (layout.deleted(), "items"),
            None => (layout.items(), "deleted"),
        };
        let path = dir.join(&name);
        disk::write_whole(&path, &to_json(asset, deleted.as_deref())?)
            .map_err(|e| disk::io_error(&path, &e))?;
        testing::at("item");
        // From here on the change holds; a leftover in the other folder has a lower revision.
        if let Err(e) = disk::remove(layout, &[other, &name]) {
            tracing::warn!("asset {}: {e}", asset.id);
        }
        let stamp = fs::metadata(&path)
            .map(|m| Stamp::of(&m))
            .map_err(|e| disk::io_error(&path, &e))?;
        let slot = Slot {
            stamp,
            read: Ok(Arc::new(Entry::new(asset.clone(), deleted.clone()))),
        };
        let mut s = lock(&self.lib.state);
        let state = &mut *s;
        let (to, from) = match deleted {
            Some(_) => (&mut state.deleted, &mut state.items),
            None => (&mut state.items, &mut state.deleted),
        };
        to.insert(asset.id.clone(), slot);
        from.remove(&asset.id);
        state.derived = None;
        Ok(())
    }

    fn forget_oldest(&self, id: &AssetId) {
        let layout = &self.lib.layout;
        let dir = layout.before().join(id.as_str());
        let mut revs: Vec<u64> = disk::names(&dir)
            .unwrap_or_default()
            .iter()
            .filter_map(|n| n.strip_suffix(".json")?.parse().ok())
            .collect();
        revs.sort_unstable();
        let extra = revs.len().saturating_sub(KEEP_BEFORE);
        for rev in &revs[..extra] {
            let _ = disk::remove(layout, &["before", id.as_str(), &format!("{rev}.json")]);
        }
    }

    /// The state the change that made `rev` started from.
    pub fn before(&self, id: &AssetId, rev: u64) -> Option<(Asset, Option<String>)> {
        let name = format!("{}.json", rev.checked_sub(1)?);
        let path = self.lib.layout.before().join(id.as_str()).join(name);
        read_item(&path, id).ok().flatten()
    }
}

fn to_json(asset: &Asset, deleted: Option<&str>) -> Result<Vec<u8>> {
    let mut asset = asset.clone();
    if let Some(at) = deleted {
        asset.extra.insert("deleted".into(), at.into());
    }
    serde_json::to_vec_pretty(&asset).map_err(|e| AssetError::Io {
        message: e.to_string(),
    })
}

/// Places where a test ends the process, as a crash would.
pub(crate) mod testing {
    #[cfg(not(test))]
    pub fn at(_: &str) {}

    #[cfg(test)]
    pub fn at(place: &str) {
        if std::env::var("GRAFT_TEST_DIE_AT").is_ok_and(|p| p == place) {
            std::process::abort();
        }
    }
}
