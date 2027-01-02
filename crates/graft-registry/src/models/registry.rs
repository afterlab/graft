//! The model registry: scan, list, resolve, hash.

use super::{
    Detected, FileFormat, ModelEntry, ModelQuery, ModelRoot, ScanReport,
    declared::{self, DeclaredEntry, from_declaration, with_declared},
    detect::{DETECT_VERSION, detect_unreadable, detect_with},
    detect_folder::detect_folder,
    detect_plugin::{PluginModelRule, rules_fingerprint},
    hash::{
        Background, Go, HELD_LOOK, HashJob, HashProgress, HashReport, HashState, Looks,
        hash_file_while, hash_folder_while,
    },
    header::{read_gguf_header, read_safetensors_header},
    hint::folder_hint,
    index,
    walk::{self, Candidate},
};
use crate::{FolderWatcher, RegistryError};
use graft_graph::{DeclaredModelRef, Loader, ModelStatus, ModelTypes, Node};
use graft_types::{ArchId, ModelRef, PortName, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    time::{Duration, Instant, SystemTime},
};

/// How often a model folder that is not there is looked for.
const LOOK_EVERY: Duration = Duration::from_secs(30);

/// While files are hashed the index is written at most this often.
const SAVE_EVERY: Duration = Duration::from_secs(5);

/// Cheap to clone: every clone shares the same index.
#[derive(Clone)]
pub struct ModelRegistry {
    pub(super) inner: Arc<Inner>,
}

pub(super) struct Inner {
    /// Replaced by [`ModelRegistry::set_roots`] (Preferences > General); a scan works on a snapshot.
    roots: RwLock<Vec<ModelRoot>>,
    index_path: PathBuf,
    pub(super) state: RwLock<State>,
    /// One write of the index at a time; when the last one was.
    save_lock: Mutex<Option<Instant>>,
    /// Hashes are known that the index on disk does not have yet.
    unsaved: AtomicBool,
    /// One scan at a time: one that looked at the folders earlier must not have the last word.
    scanning: Mutex<()>,
    /// Called once by the next scan, between its look at the folders and its result.
    #[cfg(test)]
    looked: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Every file or folder read for its hash, and how often the index was written.
    #[cfg(test)]
    pub(super) reads: Mutex<Vec<PathBuf>>,
    #[cfg(test)]
    pub(super) writes: AtomicUsize,
    /// Set by [`ModelRegistry::close`]: the index is not written any more.
    closed: AtomicBool,
    hashing: Background,
}

#[derive(Default)]
pub(super) struct State {
    pub(super) entries: BTreeMap<PathBuf, ModelEntry>,
    /// The hashes of files that are not there at the moment.
    gone: index::Gone,
    /// The index was written under older detection rules: detect every file again on the next scan.
    redetect: bool,
    /// Detection rules of the loaded plugins ([`ModelRegistry::set_plugin_rules`]).
    pub(super) rules: Arc<Vec<PluginModelRule>>,
    /// Fingerprint of the plugin rules (and declared models) `entries` were detected under.
    detected_rules: String,
    /// Models the loaded plugins declare ([`ModelRegistry::set_declared`]).
    pub(super) declared: Arc<Vec<DeclaredEntry>>,
    /// What the machine has room for ([`ModelRegistry::set_room`]).
    pub(super) room: super::Room,
}

/// The fingerprint of everything detection depends on besides the files.
fn detection_fingerprint(rules: &[PluginModelRule], declared: &[DeclaredEntry]) -> String {
    if declared.is_empty() {
        return rules_fingerprint(rules);
    }
    format!(
        "{}+{}",
        rules_fingerprint(rules),
        declared::fingerprint(declared)
    )
}

impl ModelRegistry {
    /// Opens the registry and loads the persisted index (a missing or foreign one is just empty).
    pub fn open(roots: Vec<ModelRoot>, index_path: PathBuf) -> Result<Self, io::Error> {
        let loaded = index::load(&index_path, DETECT_VERSION);
        // A process that ended in the middle of writing the index left its temporary file behind.
        for name in index::sweep_leftovers(&index_path) {
            tracing::debug!(
                "removed {name}, left by a process that ended while writing the model index"
            );
        }
        // Entries of a folder that is no longer a root are gone at once, before any scan.
        let (ours, others): (Vec<_>, Vec<_>) = loaded
            .entries
            .into_iter()
            .partition(|e| roots.iter().any(|r| e.path.starts_with(&r.path)));
        let mut gone = loaded.gone;
        let now = SystemTime::now();
        others.iter().for_each(|e| gone.keep(e, now));
        let state = State {
            entries: ours.into_iter().map(|e| (e.path.clone(), e)).collect(),
            gone,
            redetect: !loaded.detection_current,
            rules: Arc::default(),
            detected_rules: loaded.plugin_rules,
            declared: Arc::default(),
            room: Default::default(),
        };
        Ok(Self {
            inner: Arc::new(Inner {
                roots: RwLock::new(roots),
                index_path,
                state: RwLock::new(state),
                save_lock: Mutex::new(None),
                unsaved: AtomicBool::new(false),
                scanning: Mutex::new(()),
                #[cfg(test)]
                looked: Mutex::default(),
                #[cfg(test)]
                reads: Mutex::default(),
                #[cfg(test)]
                writes: AtomicUsize::new(0),
                closed: AtomicBool::new(false),
                hashing: Background::default(),
            }),
        })
    }

    pub fn roots(&self) -> Vec<ModelRoot> {
        self.inner.roots.read().expect("registry roots").clone()
    }

    /// Replaces the roots (the model folders changed in Preferences). The next scan drops the entries of a
    /// root that is gone and adds the files of a new one; callers rescan and restart the watcher.
    pub fn set_roots(&self, roots: Vec<ModelRoot>) {
        *self.inner.roots.write().expect("registry roots") = roots;
    }

    /// Replaces the plugins' detection rules. Returns true when they changed: the next scan then
    /// detects every file again (hashes are kept), so a newly installed plugin's files get their kind.
    pub fn set_plugin_rules(&self, rules: Vec<PluginModelRule>) -> bool {
        let mut s = self.inner.state.write().expect("registry state");
        if *s.rules == rules {
            return false;
        }
        s.rules = Arc::new(rules);
        true
    }

    /// Rescans the roots: reads headers of new or changed files (cheap), reuses everything else,
    /// persists the index. Hashing is separate ([`Self::start_hashing`], [`Self::hash_pending`]).
    pub fn scan(&self) -> Result<ScanReport, io::Error> {
        let _alone = self.inner.scanning.lock().expect("model scan");
        let roots = self.roots();
        let (old, redetect, rules, declared) = {
            let s = self.inner.state.read().expect("registry state");
            (
                s.entries.clone(),
                s.redetect || s.detected_rules != detection_fingerprint(&s.rules, &s.declared),
                s.rules.clone(),
                s.declared.clone(),
            )
        };
        let marks = walk::FolderMarks {
            names: declared
                .iter()
                .filter(|d| d.model.folder)
                .map(|d| d.name.clone())
                .collect(),
            files: rules
                .iter()
                .filter(|r| r.spec.folder && !r.spec.files.is_empty())
                .map(|r| r.spec.files.clone())
                .collect(),
        };
        let found = walk::collect(
            &roots,
            &declared
                .iter()
                .filter(|d| !d.model.folder)
                .map(|d| d.name.clone())
                .collect(),
            &marks,
        );
        #[cfg(test)]
        {
            let looked = self.inner.looked.lock().expect("the stop of a test").take();
            looked.into_iter().for_each(|stop| stop());
        }
        let mut report = ScanReport {
            files: found.len(),
            ..ScanReport::default()
        };
        let mut next = BTreeMap::new();
        for c in &found {
            let prev = old.get(&c.path);
            let unchanged = prev.is_some_and(|p| p.size == c.size && p.mtime_ns == c.mtime_ns);
            match prev {
                None => report.new += 1,
                Some(_) if !unchanged => report.changed += 1,
                _ => {}
            }
            let entry = match prev {
                Some(p) if unchanged && !redetect => ModelEntry {
                    name: c.name(),
                    ..p.clone()
                },
                _ => {
                    let (detected, readable, folder) =
                        self.inspect(c, roots[c.root].layout, &rules, &declared);
                    report.unreadable += usize::from(!readable);
                    ModelEntry {
                        path: c.path.clone(),
                        name: c.name(),
                        size: c.size,
                        mtime_ns: c.mtime_ns,
                        sha256: prev.filter(|_| unchanged).and_then(|p| p.sha256.clone()),
                        format: c.format,
                        detected,
                        folder,
                    }
                }
            };
            next.insert(c.path.clone(), entry);
        }
        // A folder no rule claims is no second row beside the recognised weights file inside it (a
        // diffusers-layout ControlNet, a CLIP vision folder): that file is the model.
        let claimed: Vec<PathBuf> = next
            .values()
            .filter(|e| !e.is_folder() && e.detected.unsupported.is_none())
            .map(|e| e.path.clone())
            .collect();
        next.retain(|path, e| {
            !(e.is_folder()
                && e.detected.unsupported.is_some()
                && claimed.iter().any(|f| f.starts_with(path)))
        });
        report.removed = old.keys().filter(|p| !next.contains_key(*p)).count();
        {
            let mut s = self.inner.state.write().expect("registry state");
            // A hash finished while the headers were being read: keep it when the file is the same.
            for (path, entry) in next.iter_mut().filter(|(_, e)| e.sha256.is_none()) {
                if let Some(cur) = s
                    .entries
                    .get(path)
                    .filter(|c| c.size == entry.size && c.mtime_ns == entry.mtime_ns)
                {
                    entry.sha256 = cur.sha256.clone();
                }
            }
            let now = SystemTime::now();
            let s = &mut *s;
            for e in s.entries.values() {
                if !next.contains_key(&e.path) {
                    s.gone.keep(e, now);
                }
            }
            // A file that is back as it was is not read again.
            for (path, entry) in next.iter_mut().filter(|(_, e)| e.sha256.is_none()) {
                entry.sha256 = s.gone.take(path, entry.size, entry.mtime_ns);
            }
            s.gone.trim(now);
            report.pending_hash = next.values().filter(|e| e.sha256.is_none()).count();
            s.entries = next;
            s.redetect = false;
            s.detected_rules = detection_fingerprint(&rules, &declared);
        }
        self.save()?;
        Ok(report)
    }

    /// Header read plus detection for one file or folder; `false` when the header was unreadable.
    fn inspect(
        &self,
        c: &Candidate,
        layout: super::RootLayout,
        rules: &[PluginModelRule],
        declared: &[DeclaredEntry],
    ) -> (super::Detected, bool, Option<super::FolderSummary>) {
        let hint = folder_hint(layout, &c.relative);
        if c.format == FileFormat::Folder {
            let (d, summary) = detect_folder(c, &hint, rules, declared);
            return (d, true, Some(summary));
        }
        let header = match c.format {
            FileFormat::Safetensors => Some(read_safetensors_header(&c.path)),
            FileFormat::Gguf => Some(read_gguf_header(&c.path)),
            _ => None,
        };
        let (mut d, readable) = match header {
            Some(Err(e)) => (detect_unreadable(&e, &hint), false),
            Some(Ok(h)) => (detect_with(c.format, Some(&h), &hint, rules), true),
            None => (detect_with(c.format, None, &hint, rules), true),
        };
        // A downloaded single-file model is what its plugin declares, too.
        if readable && let Some(mut said) = from_declaration(&c.name(), false, declared) {
            said.dtype = d.dtype.clone();
            d = with_declared(Some(d).filter(|d| d.unsupported.is_none()), said);
        }
        (d, readable, None)
    }

    /// The hash of an indexed entry: a file's SHA-256, or a folder's content hash (its files' hashes the
    /// index already holds are reused).
    fn hash_entry(&self, entry: &ModelEntry, go: Go) -> io::Result<Sha256> {
        if !entry.is_folder() {
            return hash_file_while(&entry.path, go);
        }
        let files = walk::folder_files(&entry.path)
            .ok_or_else(|| io::Error::other("the model folder holds too many files"))?;
        let known = |p: &Path, size: u64, mtime: u128| {
            let s = self.inner.state.read().ok()?;
            s.entries
                .get(p)
                .filter(|e| e.size == size && e.mtime_ns == mtime)
                .and_then(|e| e.sha256.clone())
        };
        hash_folder_while(&entry.path, &files, &known, go)
    }

    /// Every indexed file matching the query, by name.
    pub fn list(&self, q: &ModelQuery) -> Vec<ModelEntry> {
        let needle = q.query.as_ref().map(|s| s.to_lowercase());
        let arch = q.arch.as_ref().map(ArchId::new);
        let s = self.inner.state.read().expect("registry state");
        // A query for a kind or an architecture sees every role of a file (a checkpoint that holds its autoencoder
        // is a VAE too); the full list has each file once.
        let roles = |e: &ModelEntry| -> Vec<ModelEntry> {
            if q.kind.is_some() || q.arch.is_some() {
                e.roles().collect()
            } else {
                vec![e.clone()]
            }
        };
        let mut out: Vec<ModelEntry> = s
            .entries
            .values()
            .flat_map(roles)
            .filter(|e| {
                q.kind
                    .as_ref()
                    .is_none_or(|k| e.detected.kind.as_str() == k)
            })
            .filter(|e| {
                arch.as_ref()
                    .is_none_or(|a| e.detected.arch.as_ref().is_some_and(|ea| ea.is_within(a)))
            })
            .filter(|e| {
                needle
                    .as_ref()
                    .is_none_or(|n| e.name.to_lowercase().contains(n))
            })
            .filter(|e| q.folder.is_none_or(|f| e.is_folder() == f))
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
        out
    }

    /// By sha256, then by name within the kind (a name match with a different hash still resolves;
    /// [`ModelTypes::status`] reports it as `HashChanged`).
    pub fn resolve(&self, model: &ModelRef) -> Option<ModelEntry> {
        self.lookup(model).map(|(e, _)| e)
    }

    /// The entry as what the reference means, and whether it is the exact file it names.
    fn lookup(&self, model: &ModelRef) -> Option<(ModelEntry, bool)> {
        let (e, same) = self.entry(model)?;
        Some((e.for_ref(model).unwrap_or(e), same))
    }

    /// The index's entry and whether it is the exact file the reference names.
    fn entry(&self, model: &ModelRef) -> Option<(ModelEntry, bool)> {
        let s = self.inner.state.read().expect("registry state");
        if let Some(hash) = &model.sha256
            && let Some(e) = s.entries.values().find(|e| e.sha256.as_ref() == Some(hash))
        {
            return Some((e.clone(), true));
        }
        let e = s
            .entries
            .values()
            .find(|e| {
                e.name == model.name && e.detected.identities().any(|d| d.kind == model.kind)
            })?
            .clone();
        let same = match (&model.sha256, &e.sha256) {
            (Some(want), Some(have)) => want == have,
            // Not hashed yet (either side): the name is all there is to go on.
            _ => true,
        };
        Some((e, same))
    }

    /// Hash now (used when a run needs a not-yet-hashed file). Only files of the index qualify, so
    /// the registry never hashes an arbitrary path; a changed file needs a rescan first.
    pub fn hash_now(&self, path: &Path) -> Result<Sha256, io::Error> {
        let entry = self
            .inner
            .state
            .read()
            .expect("registry state")
            .entries
            .get(path)
            .cloned();
        let entry = entry
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "not an indexed model file"))?;
        if let Some(h) = &entry.sha256
            && walk::stamp(path) == Some((entry.size, entry.mtime_ns))
        {
            return Ok(h.clone());
        }
        let hash = self.hash_entry(&entry, &|_| true)?;
        if !self.store_hash(&entry, hash.clone()) {
            return Err(io::Error::other(
                "the file changed since the last scan; rescan first",
            ));
        }
        self.save()?;
        Ok(hash)
    }

    /// Records a hash when the file still has the stamp the entry was scanned with.
    pub(super) fn store_hash(&self, entry: &ModelEntry, hash: Sha256) -> bool {
        if walk::stamp(&entry.path) != Some((entry.size, entry.mtime_ns)) {
            return false;
        }
        let mut s = self.inner.state.write().expect("registry state");
        match s
            .entries
            .get_mut(&entry.path)
            .filter(|e| e.size == entry.size && e.mtime_ns == entry.mtime_ns)
        {
            Some(e) => {
                e.sha256 = Some(hash);
                true
            }
            None => false,
        }
    }

    /// The models without a hash, but not a folder nothing recognised.
    fn unhashed(&self) -> Vec<ModelEntry> {
        let s = self.inner.state.read().expect("registry state");
        let open = |e: &&ModelEntry| {
            e.sha256.is_none() && !(e.is_folder() && e.detected.unsupported.is_some())
        };
        s.entries.values().filter(open).cloned().collect()
    }

    /// How far the background hashing is.
    pub fn hash_state(&self) -> HashState {
        let (left, now) = (self.unhashed(), &self.inner.hashing);
        let bytes: u64 = left.iter().map(|e| e.size).sum();
        HashState {
            files_left: left.len(),
            bytes_left: bytes.saturating_sub(now.read.load(Ordering::Relaxed)),
            held: now.held.load(Ordering::Relaxed),
            stopped: now.stopped.load(Ordering::Relaxed),
        }
    }

    /// While runs go, the background hashing leaves the disk and the processor to them. What a run itself needs is
    /// still hashed ([`Self::hash_now`]).
    pub fn hold_hashing(&self, hold: bool) {
        self.inner.hashing.held.store(hold, Ordering::Relaxed);
    }

    /// Ends the background hashing until [`Self::go_on_hashing`]; what is known stays.
    pub fn stop_hashing(&self) {
        self.inner.hashing.stopped.store(true, Ordering::Relaxed);
    }

    /// Starts it again after [`Self::stop_hashing`].
    pub fn go_on_hashing(&self) {
        self.inner.hashing.stopped.store(false, Ordering::Relaxed);
        drop(self.start_hashing(2, |_| {}));
    }

    /// Hashes every file that has no hash yet on `threads` threads, smallest first, persisting the
    /// index every few seconds and at the end. Returns an empty report when another run is already active.
    pub fn hash_pending(
        &self,
        threads: usize,
        cancel: &AtomicBool,
        progress: &(dyn Fn(HashProgress) + Sync),
    ) -> HashReport {
        let go = || !cancel.load(Ordering::Relaxed);
        self.hash_while(threads, &go, progress, false)
    }

    fn hash_while(
        &self,
        threads: usize,
        go: &(dyn Fn() -> bool + Sync),
        progress: &(dyn Fn(HashProgress) + Sync),
        // Leave a file that is still being written until it rests.
        rested: bool,
    ) -> HashReport {
        let now = &self.inner.hashing;
        if now.running.swap(true, Ordering::AcqRel) {
            return HashReport::default();
        }
        let _guard = Guard(&now.running);
        let (mut all, mut tried) = (HashReport::default(), HashSet::new());
        let mut looks = Looks::default();
        // Files that came while it worked, or while it was held for hours, are done too.
        loop {
            let mut todo = self.unhashed();
            todo.retain(|e| !tried.contains(&(e.path.clone(), e.size, e.mtime_ns)));
            let mut wait: Option<Duration> = None;
            if rested {
                todo.retain(|e| {
                    // One that is no longer as it was scanned is still moving: the next scan brings it.
                    if walk::stamp(&e.path) != Some((e.size, e.mtime_ns)) {
                        return false;
                    }
                    let left = looks.rests_in(&e.path, (e.size, e.mtime_ns));
                    if !left.is_zero() {
                        wait = Some(wait.map_or(left, |w| w.min(left)));
                    }
                    left.is_zero()
                });
            }
            tried.extend(todo.iter().map(|e| (e.path.clone(), e.size, e.mtime_ns)));
            if all.cancelled {
                break;
            }
            if todo.is_empty() {
                let Some(wait) = wait else {
                    break;
                };
                // Without a look at the files meanwhile: a model folder is walked whole for one.
                let until = Instant::now() + wait;
                loop {
                    if !go() {
                        all.cancelled = true;
                        break;
                    }
                    let left = until.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break;
                    }
                    std::thread::sleep(left.min(HELD_LOOK));
                }
                continue;
            }
            let one = self.hash_these(todo, threads, go, progress);
            all.hashed += one.hashed;
            all.bytes += one.bytes;
            all.failed += one.failed;
            all.elapsed += one.elapsed;
            all.cancelled = one.cancelled;
        }
        // The index is only a cache: a failed write loses a hash, not data.
        let _ = self.save_what_is_left();
        all
    }

    fn hash_these(
        &self,
        mut todo: Vec<ModelEntry>,
        threads: usize,
        go: &(dyn Fn() -> bool + Sync),
        progress: &(dyn Fn(HashProgress) + Sync),
    ) -> HashReport {
        let reading = &self.inner.hashing.read;
        todo.sort_by_key(|e| e.size);
        let started = Instant::now();
        let (next, done, bytes, failed) = (
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        );
        let total = todo.len();
        std::thread::scope(|scope| {
            for _ in 0..threads.clamp(1, 16) {
                scope.spawn(|| {
                    while let Some(entry) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let own = AtomicU64::new(0);
                        let piece = |read: u64| {
                            own.fetch_add(read, Ordering::Relaxed);
                            reading.fetch_add(read, Ordering::Relaxed);
                            go()
                        };
                        #[cfg(test)]
                        self.inner
                            .reads
                            .lock()
                            .expect("reads")
                            .push(entry.path.clone());
                        let hash = self.hash_entry(entry, &piece);
                        reading.fetch_sub(own.into_inner(), Ordering::Relaxed);
                        let hash = match hash {
                            Ok(h) => h,
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => return,
                            Err(_) => {
                                failed.fetch_add(1, Ordering::Relaxed);
                                continue;
                            }
                        };
                        if !self.store_hash(entry, hash) {
                            failed.fetch_add(1, Ordering::Relaxed); // changed while hashing: the next scan picks it up
                            continue;
                        }
                        bytes.fetch_add(entry.size as usize, Ordering::Relaxed);
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        let _ = self.save_now_and_then();
                        progress(HashProgress {
                            done: n,
                            total,
                            name: entry.name.clone(),
                            bytes: entry.size,
                            elapsed: started.elapsed(),
                        });
                    }
                });
            }
        });
        HashReport {
            hashed: done.load(Ordering::Relaxed),
            bytes: bytes.load(Ordering::Relaxed) as u64,
            failed: failed.load(Ordering::Relaxed),
            cancelled: !go(),
            elapsed: started.elapsed(),
        }
    }

    /// [`Self::hash_pending`] on a background thread, held while runs go ([`Self::hold_hashing`]) and not at all once
    /// the person stopped it.
    pub fn start_hashing(
        &self,
        threads: usize,
        on_progress: impl Fn(HashProgress) + Send + Sync + 'static,
    ) -> HashJob {
        let cancel = Arc::new(AtomicBool::new(false));
        let (reg, flag) = (self.clone(), cancel.clone());
        let handle = std::thread::Builder::new()
            .name("graft-model-hash".into())
            .spawn(move || {
                let go = || reg.inner.hashing.go(&flag);
                match go() {
                    true => reg.hash_while(threads, &go, &on_progress, true),
                    false => HashReport::default(),
                }
            })
            .expect("spawn hashing thread");
        HashJob { cancel, handle }
    }

    pub(super) fn persist(&self) -> io::Result<()> {
        self.save()
    }

    /// Writes what was hashed since the last write, waits for a write that is under way and stops later ones. Called when
    /// the engine ends: the hashing thread of a scan is detached, and a process that exits while it writes leaves its
    /// temporary file (`model-index.json.tmp-<pid>-<n>`) behind.
    pub fn close(&self) {
        let _ = self.save_what_is_left();
        let _serial = self.inner.save_lock.lock().expect("index lock");
        self.inner.closed.store(true, Ordering::Release);
    }

    fn save(&self) -> io::Result<()> {
        let mut last = self.inner.save_lock.lock().expect("index lock");
        self.write_index(&mut last)
    }

    /// After a hash: written if the last write is some time ago, else left for later.
    fn save_now_and_then(&self) -> io::Result<()> {
        let mut last = self.inner.save_lock.lock().expect("index lock");
        if last.is_some_and(|at| at.elapsed() < SAVE_EVERY) {
            self.inner.unsaved.store(true, Ordering::Release);
            return Ok(());
        }
        self.write_index(&mut last)
    }

    fn save_what_is_left(&self) -> io::Result<()> {
        let mut last = self.inner.save_lock.lock().expect("index lock");
        match self.inner.unsaved.load(Ordering::Acquire) {
            true => self.write_index(&mut last),
            false => Ok(()),
        }
    }

    /// With the save lock held.
    fn write_index(&self, last: &mut Option<Instant>) -> io::Result<()> {
        if self.inner.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        *last = Some(Instant::now());
        self.inner.unsaved.store(false, Ordering::Release);
        let (entries, gone, rules) = {
            let s = self.inner.state.read().expect("registry state");
            (
                s.entries.values().cloned().collect(),
                s.gone.clone(),
                s.detected_rules.clone(),
            )
        };
        #[cfg(test)]
        self.inner.writes.fetch_add(1, Ordering::Relaxed);
        index::save(&self.inner.index_path, entries, gone, DETECT_VERSION, rules)
    }

    /// Watches the roots: after changes settle for `debounce`, rescans, starts hashing new files and
    /// reports the scan. A root that is not there, or goes away, is looked for every 30 s, and scanned and watched once it
    /// is there. Dropping the watcher stops it.
    pub fn watch(
        &self,
        debounce: Duration,
        on_update: impl Fn(ScanReport) + Send + 'static,
    ) -> Result<ModelWatcher, RegistryError> {
        self.watch_looking(debounce, LOOK_EVERY, on_update)
    }

    fn watch_looking(
        &self,
        debounce: Duration,
        look_every: Duration,
        on_update: impl Fn(ScanReport) + Send + 'static,
    ) -> Result<ModelWatcher, RegistryError> {
        let roots: Vec<PathBuf> = self.roots().into_iter().map(|r| r.path).collect();
        let mut places: Vec<Place> = roots.iter().cloned().map(Place::new).collect();
        let reg = self.clone();
        let ours = move |path: &Path| is_model_path(&roots, path);
        let mut watcher = FolderWatcher::start(&[], debounce, ours, move |_changed| {
            if let Ok(report) = reg.scan() {
                drop(reg.start_hashing(2, |_| {}));
                on_update(report);
            }
        })?;
        // What is there now is the scan of whoever starts this.
        for place in &mut places {
            place.look(&mut watcher);
        }
        let watcher = Arc::new(Mutex::new(watcher));
        let (stop, stopped) = mpsc::channel::<()>();
        let weak = Arc::downgrade(&watcher);
        std::thread::Builder::new()
            .name("graft-model-folders".into())
            .spawn(move || {
                while stopped.recv_timeout(look_every) == Err(RecvTimeoutError::Timeout) {
                    let Some(watcher) = weak.upgrade() else {
                        return;
                    };
                    for place in &mut places {
                        let mut watcher = watcher.lock().expect("model watcher");
                        if place.look(&mut watcher) {
                            watcher.changed(&place.path);
                        }
                    }
                }
            })
            .map_err(RegistryError::Io)?;
        Ok(ModelWatcher {
            _watcher: watcher,
            _stop: stop,
        })
    }
}

/// Keeps the watcher alive.
pub struct ModelWatcher {
    _watcher: Arc<Mutex<FolderWatcher>>,
    /// Ends the thread that looks for missing folders. Nobody waits for it: a network drive may not answer for long.
    _stop: mpsc::Sender<()>,
}

/// A model folder that is watched while it is there.
struct Place {
    path: PathBuf,
    /// Which folder was there at the last look: another drive under the same path is another one.
    seen: Option<(u64, u64)>,
    warned: bool,
}

impl Place {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            seen: None,
            warned: false,
        }
    }

    /// Watches the folder if it is there and nobody does. True when it is another one than at the last look, or changes
    /// may have been missed.
    fn look(&mut self, watcher: &mut FolderWatcher) -> bool {
        let now = folder_id(&self.path);
        let heard = watcher.hears(&self.path);
        if now == self.seen && (heard || now.is_none()) {
            return false;
        }
        watcher.leave(&self.path);
        let new = now.is_some() && (now != self.seen || !self.warned);
        self.seen = now;
        if now.is_none() {
            return false;
        }
        match watcher.add(&self.path) {
            Ok(()) => std::mem::take(&mut self.warned) || new,
            Err(e) => {
                // What the watcher took of it before it failed.
                watcher.leave(&self.path);
                if !std::mem::replace(&mut self.warned, true) {
                    tracing::warn!("a model folder is not watched: {e}");
                }
                new
            }
        }
    }
}

/// Which folder is at `path`: its drive and its number there, or where the system does not tell those when it was made.
fn folder_id(path: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::metadata(path).ok().filter(|m| m.is_dir())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some((meta.dev(), meta.ino()))
    }
    #[cfg(not(unix))]
    {
        let made = meta.created().ok();
        let since = made.and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok());
        Some((since.map_or(0, |d| d.as_nanos() as u64), 0))
    }
}

/// Model files, and anything else that is not hidden: a model folder changes through its `config.json`,
/// tokenizer files or a finished download being moved into place (a folder rename). Only the part below the
/// watched folder counts: the default folder itself lies in a hidden one (`~/.local/share`).
fn is_model_path(roots: &[PathBuf], path: &Path) -> bool {
    let hidden = |c: std::path::Component| {
        let name = c.as_os_str().to_str();
        name.is_some_and(|s| s.starts_with('.') && s.len() > 1)
    };
    roots
        .iter()
        .filter_map(|root| path.strip_prefix(root).ok())
        .any(|below| !below.components().any(hidden))
}

struct Guard<'a>(&'a AtomicBool);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl ModelTypes for ModelRegistry {
    /// The architecture the registry detected; a file that is not installed falls back to the
    /// architecture the document cached, so graphs still type offline.
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId> {
        self.resolve(model)
            .and_then(|e| e.detected.arch)
            .or_else(|| model.arch.clone())
    }
    fn arch_for(&self, model: &ModelRef, loader: &Loader) -> Option<ArchId> {
        let Some((e, _)) = self.entry(model) else {
            return model.arch.clone();
        };
        let of_kind = || e.detected.identities().filter(|d| d.kind == model.kind);
        let saved = model.arch.as_ref();
        let saved = saved.filter(|a| of_kind().any(|d| d.arch.as_ref() == Some(*a)));
        let fits = |d: &&Detected| {
            let arch = d.arch.as_ref();
            loader.archs.is_empty()
                || arch.is_some_and(|a| loader.archs.iter().any(|l| a.is_within(l)))
        };
        // A loader means what its own plugin calls the file; then the order of the rules decides.
        let mut offered: Vec<&Detected> = e
            .detected
            .offered()
            .filter(|d| d.kind == model.kind)
            .collect();
        offered.sort_by_key(|d| (!fits(d), d.plugin != loader.plugin));
        saved
            .cloned()
            .or_else(|| offered.first().and_then(|d| d.arch.clone()))
            .or_else(|| self.arch_of(model))
    }
    fn status(&self, model: &ModelRef) -> ModelStatus {
        match self.lookup(model) {
            None => ModelStatus::Missing,
            Some((e, _)) if e.detected.unsupported.is_some() => {
                ModelStatus::Unsupported(e.detected.unsupported.unwrap_or_default())
            }
            Some((_, false)) => ModelStatus::HashChanged,
            Some((_, true)) => ModelStatus::Present,
        }
    }
    fn fits(&self, model: &ModelRef, arch: &ArchId) -> Option<bool> {
        self.entry(model)?.0.fits_ref(model, arch)
    }
    fn declared(&self, model: &ModelRef) -> Option<DeclaredModelRef> {
        self.declared_for(model).map(|d| d.as_ref())
    }
    fn declared_at(
        &self,
        node: &Node,
        port: &PortName,
        model: &ModelRef,
    ) -> Option<DeclaredModelRef> {
        ModelRegistry::declared_at(self, node, port, model).map(|d| d.as_ref())
    }
}

#[cfg(test)]
#[path = "away_tests.rs"]
mod away_tests;

#[cfg(test)]
#[path = "rest_tests.rs"]
mod rest_tests;

#[cfg(test)]
#[path = "work_tests.rs"]
mod work_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ModelQuery, ModelRoot, RootLayout};

    fn index_in(name: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("graft-index-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        (dir.clone(), dir.join("model-index.json"))
    }

    /// A process that ended while it wrote the index (`graft validate` ending under the hashing thread) leaves
    /// `model-index.json.tmp-<pid>-<n>`. Opening the registry removes it, and only a dead process's.
    #[test]
    fn opening_removes_the_temporary_index_of_a_process_that_is_gone() {
        let (dir, index) = index_in("sweep");
        // A process that has ended: start one and wait for it.
        let mut child = std::process::Command::new(if cfg!(windows) { "cmd" } else { "true" })
            .args(if cfg!(windows) {
                vec!["/C", "exit"]
            } else {
                vec![]
            })
            .spawn()
            .unwrap();
        let dead = child.id();
        child.wait().unwrap();
        let gone = dir.join(format!("model-index.json.tmp-{dead}-4"));
        let mine = dir.join(format!("model-index.json.tmp-{}-0", std::process::id()));
        let other = dir.join("model-index.json.tmp-notapid-1");
        let unrelated = dir.join("other.json.tmp-1-1");
        for f in [&gone, &mine, &other, &unrelated] {
            std::fs::write(f, b"{}").unwrap();
        }
        ModelRegistry::open(Vec::new(), index).unwrap();
        // On Windows a dead process's file is told by age only, so a fresh one stays there.
        assert_eq!(gone.exists(), cfg!(windows));
        assert!(mine.exists() && other.exists() && unrelated.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Once the engine has ended, the hashing thread that is still running no longer writes the index.
    #[test]
    fn a_closed_registry_writes_no_index() {
        let (dir, index) = index_in("close");
        let reg = ModelRegistry::open(Vec::new(), index.clone()).unwrap();
        reg.save().unwrap();
        assert!(index.exists());
        std::fs::remove_file(&index).unwrap();
        reg.close();
        reg.save().unwrap();
        assert!(!index.exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The default model folder is `~/.local/share/graft/models`: a file that arrives there shows up by itself.
    #[test]
    fn a_model_folder_inside_a_hidden_one_is_watched() {
        let (dir, index) = index_in("watch");
        let path = dir.join(".local/share/models");
        std::fs::create_dir_all(&path).unwrap();
        let root = ModelRoot {
            path: path.clone(),
            layout: RootLayout::Flat,
            read_only: false,
        };
        let reg = ModelRegistry::open(vec![root], index).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let quiet = Duration::from_millis(50);
        let watcher = reg.watch(quiet, move |report| {
            let _ = tx.send(report.files);
        });
        std::fs::write(path.join(".part.safetensors"), b"x").unwrap();
        std::fs::write(path.join("new.safetensors"), b"x").unwrap();
        let seen = rx.recv_timeout(Duration::from_secs(20));
        assert_eq!(seen, Ok(1), "only the file that is not hidden");
        drop(watcher);
        reg.close();
        let roots = [path.clone()];
        assert!(!is_model_path(&roots, &path.join(".cache/a.safetensors")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A plugin's folder rule claims a folder that has no config.json, under a kind folder of another
    /// kind: the spaCy English pipeline a speech pack declares as `g2p_model`, kept in `tts/`.
    #[test]
    fn a_folder_rule_without_a_config_lists_the_folder_with_its_kind() {
        let root = std::env::temp_dir().join(format!("graft-registry-rule-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for f in [
            "tts/en_core_web_sm/meta.json",
            "tts/en_core_web_sm/config.cfg",
            "tts/en_core_web_sm/tagger/model",
        ] {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"{}").unwrap();
        }
        let index = root.with_extension("index.json");
        let reg = ModelRegistry::open(
            vec![ModelRoot {
                path: root.clone(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            index.clone(),
        )
        .unwrap();
        let spec: graft_types::ModelRuleSpec = serde_json::from_value(serde_json::json!({
            "kind": "g2p_model", "arch": "spacy_en", "folder": true,
            "files": ["meta.json", "config.cfg", "tagger/model"], "tensors": []
        }))
        .unwrap();
        reg.set_plugin_rules(vec![PluginModelRule {
            plugin: serde_json::from_value(serde_json::json!("graft.tts")).unwrap(),
            spec,
        }]);
        reg.scan().unwrap();
        let found = reg.list(&ModelQuery {
            kind: Some("g2p_model".into()),
            arch: Some("spacy_en".into()),
            folder: Some(true),
            ..ModelQuery::default()
        });
        assert_eq!(
            found.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["tts/en_core_web_sm"]
        );
        assert!(found[0].detected.unsupported.is_none());
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&index);
    }

    /// A scan that began before a file was there, and ends after the one that found it, does not take it out again.
    #[test]
    fn an_older_scan_does_not_have_the_last_word() {
        let root = std::env::temp_dir().join(format!("graft-registry-two-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("loras")).unwrap();
        let (reg, index) = scanned(&root, &[]);
        let (has_looked, looked) = std::sync::mpsc::channel();
        let (go_on, goes_on) = std::sync::mpsc::channel::<()>();
        *reg.inner.looked.lock().unwrap() = Some(Box::new(move || {
            has_looked.send(()).unwrap();
            goes_on.recv().unwrap();
        }));
        let scan = || {
            let reg = reg.clone();
            std::thread::spawn(move || reg.scan().map(|_| ()).unwrap())
        };
        let older = scan();
        looked.recv().unwrap();
        std::fs::write(root.join("loras/new.safetensors"), b"lora").unwrap();
        let newer = scan();
        // The newer one waits for the older; were it not to, it would be done within this time.
        let since = Instant::now();
        while !newer.is_finished() && since.elapsed() < Duration::from_millis(500) {
            std::thread::sleep(Duration::from_millis(5));
        }
        go_on.send(()).unwrap();
        older.join().unwrap();
        newer.join().unwrap();
        assert_eq!(reg.list(&ModelQuery::default()).len(), 1);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&index);
    }

    /// The 3D pack's FLiTo rule (from its manifest) on the diffusers folder FLiTo comes in, which has no config.json of its own:
    /// the folder is one FLiTo model; its parts, each with a config.json and weights, are not models of their own.
    #[test]
    fn the_flito_folder_is_one_model_and_its_parts_are_not() {
        let root =
            std::env::temp_dir().join(format!("graft-registry-flito-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let put = |f: &str| {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            if f.ends_with(".safetensors") {
                let mut bytes = 2u64.to_le_bytes().to_vec();
                bytes.extend_from_slice(b"{}");
                std::fs::write(&p, bytes).unwrap();
            } else {
                std::fs::write(&p, "{}").unwrap();
            }
        };
        put("mesh_models/flito_1step_diffusers/modular_model_index.json");
        put("mesh_models/flito_1step_diffusers/LICENSE");
        for part in [
            "transformer",
            "image_adapter",
            "voxel_decoder",
            "occupancy_decoder",
            "gaussian_decoder",
            "mesh_voxel_decoder",
            "mesh_decoder",
        ] {
            put(&format!(
                "mesh_models/flito_1step_diffusers/{part}/config.json"
            ));
            put(&format!(
                "mesh_models/flito_1step_diffusers/{part}/diffusion_pytorch_model.safetensors"
            ));
        }
        put("mesh_models/flito_1step_diffusers/image_encoder/config.json");
        put("mesh_models/flito_1step_diffusers/image_encoder/model.safetensors");
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../python/plugins/graft-3d/graft-plugin.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let rules: Vec<PluginModelRule> = manifest["model_rules"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["arch"] == "flito")
            .map(|r| PluginModelRule {
                plugin: serde_json::from_value(serde_json::json!("graft.mesh3d")).unwrap(),
                spec: serde_json::from_value(r.clone()).unwrap(),
            })
            .collect();
        assert_eq!(rules.len(), 1, "the 3D pack declares one FLiTo folder rule");
        let index = root.with_extension("index.json");
        let reg = ModelRegistry::open(
            vec![ModelRoot {
                path: root.clone(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            index.clone(),
        )
        .unwrap();
        reg.set_plugin_rules(rules);
        reg.scan().unwrap();
        let folders = reg.list(&ModelQuery {
            folder: Some(true),
            ..ModelQuery::default()
        });
        assert_eq!(
            folders.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            ["mesh_models/flito_1step_diffusers"]
        );
        let d = &folders[0].detected;
        assert_eq!(d.kind.as_str(), "mesh_model");
        assert_eq!(d.arch.as_ref().map(|a| a.as_str()), Some("flito"));
        assert!(d.unsupported.is_none(), "{:?}", d.unsupported);
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&index);
    }

    /// The speech pack's own rules on the folders its models come in: spaCy, Chatterbox and Perth have no
    /// config.json; Florence-2 has Whisper's four files but its config says florence2, so it is no Whisper;
    /// a Cohere Transcribe folder is an stt model of its own arch; a VoxCPM2 folder (its config says architecture, no model_type) is a tts one; so is an OmniVoice folder (model_type omnivoice, its audio tokenizer inside).
    #[test]
    fn the_speech_pack_rules_find_their_folders_and_no_florence_whisper() {
        let root =
            std::env::temp_dir().join(format!("graft-registry-speech-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // A safetensors file gets a readable (empty) header, so its folder is no unfinished download.
        let put = |f: &str, body: &str| {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            if f.ends_with(".safetensors") {
                let mut bytes = 2u64.to_le_bytes().to_vec();
                bytes.extend_from_slice(b"{}");
                std::fs::write(&p, bytes).unwrap();
            } else {
                std::fs::write(&p, body).unwrap();
            }
        };
        for f in ["meta.json", "config.cfg", "tagger/model"] {
            put(&format!("tts/en_core_web_sm/{f}"), "{}");
        }
        for f in [
            "ve.safetensors",
            "t3_cfg.safetensors",
            "s3gen.safetensors",
            "tokenizer.json",
        ] {
            put(&format!("tts/chatterbox/{f}"), "{}");
        }
        // Cohere Transcribe: its config says cohere_asr_v2, it has no preprocessor_config.json, and its word-timing tokenizer is in a subfolder.
        put(
            "stt/cohere-transcribe-2.0/config.json",
            "{\"model_type\": \"cohere_asr_v2\"}",
        );
        for f in [
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
            "alignment_tokenizer/tokenizer.json",
        ] {
            put(&format!("stt/cohere-transcribe-2.0/{f}"), "{}");
        }
        put(
            "tts/voxcpm2/config.json",
            "{\"architecture\": \"voxcpm2\", \"lm_config\": {}}",
        );
        for f in [
            "model.safetensors",
            "audiovae.pth",
            "tokenizer.json",
            "tokenizer_config.json",
        ] {
            put(&format!("tts/voxcpm2/{f}"), "{}");
        }
        put(
            "tts/omnivoice/config.json",
            "{\"model_type\": \"omnivoice\", \"llm_config\": {}}",
        );
        for f in [
            "model.safetensors",
            "tokenizer.json",
            "audio_tokenizer/config.json",
            "audio_tokenizer/model.safetensors",
        ] {
            put(&format!("tts/omnivoice/{f}"), "{}");
        }
        put("tts/perth-implicit/perth_net_250000.pth.tar", "x");
        put("tts/perth-implicit/hparams.yaml", "x");
        for (dir, model_type) in [
            ("stt/whisper-large-v3-turbo", "whisper"),
            ("shared-te/Florence-2-large", "florence2"),
        ] {
            put(
                &format!("{dir}/config.json"),
                &format!("{{\"model_type\": \"{model_type}\"}}"),
            );
            for f in [
                "model.safetensors",
                "preprocessor_config.json",
                "tokenizer.json",
            ] {
                put(&format!("{dir}/{f}"), "{}");
            }
        }
        let manifest = crate::read_manifest(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../python/plugins/graft-tts"),
        )
        .unwrap();
        let index = root.with_extension("index.json");
        let reg = ModelRegistry::open(
            vec![ModelRoot {
                path: root.clone(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            index.clone(),
        )
        .unwrap();
        reg.set_plugin_rules(
            manifest
                .model_rules
                .iter()
                .map(|spec| PluginModelRule {
                    plugin: manifest.name.clone(),
                    spec: spec.clone(),
                })
                .collect(),
        );
        reg.scan().unwrap();
        let folders: Vec<(String, String, String)> = reg
            .list(&ModelQuery {
                folder: Some(true),
                ..ModelQuery::default()
            })
            .into_iter()
            .filter(|e| e.detected.unsupported.is_none())
            .map(|e| {
                let arch = e
                    .detected
                    .arch
                    .map(|a| a.as_str().to_owned())
                    .unwrap_or_default();
                (e.name, e.detected.kind.as_str().to_owned(), arch)
            })
            .collect();
        let want = [
            ("stt/cohere-transcribe-2.0", "stt", "cohere_stt"),
            ("stt/whisper-large-v3-turbo", "stt", "whisper_stt"),
            ("tts/chatterbox", "tts", "chatterbox"),
            ("tts/en_core_web_sm", "g2p_model", "spacy_en"),
            ("tts/omnivoice", "tts", "omnivoice"),
            ("tts/perth-implicit", "watermark", "perth"),
            ("tts/voxcpm2", "tts", "voxcpm2"),
        ];
        assert_eq!(
            folders,
            want.map(|(a, b, c)| (a.to_owned(), b.to_owned(), c.to_owned()))
        );
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&index);
    }

    /// Writes a safetensors file holding zero-filled F16 tensors of these names and shapes.
    fn safetensors(path: &std::path::Path, tensors: &[(&str, &[u64])]) {
        let mut header = serde_json::Map::new();
        let mut at = 0u64;
        for (name, shape) in tensors {
            let bytes = shape.iter().product::<u64>() * 2;
            header.insert(
                (*name).to_owned(),
                serde_json::json!({"dtype": "F16", "shape": shape, "data_offsets": [at, at + bytes]}),
            );
            at += bytes;
        }
        let text = serde_json::Value::Object(header).to_string();
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(text.as_bytes());
        out.resize(out.len() + at as usize, 0);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, out).unwrap();
    }

    /// A registry over `root` with the rules of these plugins' manifests, scanned.
    fn scanned(root: &std::path::Path, plugins: &[&str]) -> (ModelRegistry, std::path::PathBuf) {
        let index = root.with_extension("index.json");
        let reg = ModelRegistry::open(
            vec![ModelRoot {
                path: root.to_path_buf(),
                layout: RootLayout::Comfy,
                read_only: true,
            }],
            index.clone(),
        )
        .unwrap();
        let mut rules = Vec::new();
        for p in plugins {
            let manifest = crate::read_manifest(
                &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../python/plugins")
                    .join(p),
            )
            .unwrap();
            rules.extend(manifest.model_rules.iter().map(|spec| PluginModelRule {
                plugin: manifest.name.clone(),
                spec: spec.clone(),
            }));
        }
        reg.set_plugin_rules(rules);
        reg.scan().unwrap();
        (reg, index)
    }

    fn query(kind: &str, arch: &str, folder: bool) -> ModelQuery {
        ModelQuery {
            kind: Some(kind.into()),
            arch: Some(arch.into()),
            folder: Some(folder),
            ..ModelQuery::default()
        }
    }

    /// The music and stems packs' files as their releases ship them: the ACE Music V1 Flash repo (`dit/` and `lm/`
    /// below a top-level config.json), a Stable Audio 3 checkpoint (DiT and its SAME autoencoder in one file) and the
    /// Demucs v4 pickles. Each fills the slot its loader has.
    #[test]
    fn the_music_and_stems_pack_files_fill_their_slots() {
        let root =
            std::env::temp_dir().join(format!("graft-registry-music-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let put = |f: &str, body: &[u8]| {
            let p = root.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, body).unwrap();
        };
        let flash = "music/ace-music-v1-flash";
        for f in [
            "config.json",
            "dit/config.json",
            "dit/tokenizer/tokenizer.json",
            "lm/tokenizer.json",
            "lm/config.json",
        ] {
            put(&format!("{flash}/{f}"), b"{}");
        }
        safetensors(
            &root.join(format!("{flash}/dit/weights.safetensors")),
            &[
                ("model.embeddings.ace_music_token_embed.weight", &[32768, 1]),
                ("lyrics_encoder.embed_tokens.weight", &[4, 1]),
            ],
        );
        safetensors(
            &root.join(format!("{flash}/lm/model.safetensors")),
            &[("model.language_model.embed_tokens.weight", &[280845, 1])],
        );
        safetensors(
            &root.join(format!("{flash}/lm/loop/weights.safetensors")),
            &[("loop.weight", &[1])],
        );
        safetensors(
            &root.join(format!("{flash}/decoder/weights.safetensors")),
            &[
                ("bottleneck_block.conv1.weight", &[1, 128]),
                ("output_conv.weight", &[2, 7, 7, 1]),
                ("decoder_stream.0.transposed_conv.weight", &[1, 4, 4, 1]),
            ],
        );
        safetensors(
            &root.join("music/stable_audio_3_small_music.safetensors"),
            &[
                ("model.model.transformer.rotary_pos_emb.inv_freq", &[16]),
                ("model.model.transformer.memory_tokens", &[4, 8]),
                (
                    "model.model.transformer.layers.0.to_scale_shift_gate",
                    &[48],
                ),
                (
                    "model.model.transformer.layers.0.to_local_embed.0.weight",
                    &[8, 4],
                ),
                ("pretransform.model.bottleneck.running_std", &[1]),
                (
                    "pretransform.model.encoder.layers.0.transformers.0.self_attn.to_qkv.weight",
                    &[12, 4],
                ),
                (
                    "pretransform.model.decoder.layers.3.transformers.0.self_attn.to_qkv.weight",
                    &[12, 4],
                ),
            ],
        );
        put("stems/htdemucs/955717e8-8726e21a.th", b"x");
        for f in [
            "f7e0c4bc-ba3fe64a.th",
            "d12395a8-e57c48e6.th",
            "92cfc3b6-ef3bcb9c.th",
            "04573f0d-f3cf25b2.th",
        ] {
            put(&format!("stems/htdemucs_ft/{f}"), b"x");
        }
        let (reg, index) = scanned(&root, &["graft-music", "graft-stems"]);
        let names = |q: &ModelQuery| {
            reg.list(q)
                .into_iter()
                .filter(|e| e.detected.unsupported.is_none())
                .map(|e| e.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            names(&query("diffusion_model", "ace_flash", true)),
            [format!("{flash}/dit")]
        );
        assert_eq!(
            names(&query("llm", "ace_flash_lm", true)),
            [format!("{flash}/lm")]
        );
        assert_eq!(
            names(&query("vae", "ace_flash", false)),
            [format!("{flash}/decoder/weights.safetensors")]
        );
        let sa3 = "music/stable_audio_3_small_music.safetensors";
        assert_eq!(
            names(&query("diffusion_model", "stable_audio", false)),
            [sa3]
        );
        let vae = reg.list(&query("vae", "stable_audio", false));
        assert_eq!(
            vae.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(),
            [sa3]
        );
        assert_eq!(vae[0].detected.capabilities, ["encoder"]);
        // The full list has the file once, as its DiT.
        let all = reg.list(&ModelQuery::default());
        assert_eq!(all.iter().filter(|e| e.name == sa3).count(), 1);
        assert_eq!(names(&query("stems", "demucs", false)).len(), 5);
        // A reference to the checkpoint as its autoencoder resolves to that role, by name and by hash.
        let as_vae = graft_types::ModelRef {
            sha256: None,
            name: sa3.into(),
            kind: graft_types::ModelKind::new("vae"),
            arch: None,
            size: None,
            folder: false,
            sources: Vec::new(),
        };
        assert_eq!(
            reg.resolve(&as_vae)
                .map(|e| e.detected.kind.as_str().to_owned())
                .as_deref(),
            Some("vae")
        );
        // Open slots of the example graphs' loaders take them.
        let mut doc: graft_graph::GraphDoc = serde_json::from_value(serde_json::json!({
            "format": "graft.graph", "version": 1, "id": "0193f2b0-6a1c-7e42-9b85-3c5d7e9f1a21",
            "nodes": {
                "dit": {"type": "graft.music@1.1/LoadStableAudio3Model", "inputs": {"file": {"value": {"name": "*small*music*", "kind": "diffusion_model", "arch": "stable_audio"}}}},
                "vae": {"type": "graft.music@1.0/LoadStableAudio3VAE", "inputs": {"vae": {"value": {"name": "*small*music*", "kind": "vae", "arch": "stable_audio"}}}},
                "flash": {"type": "graft.music@1.1/LoadAceFlashModel", "inputs": {"folder": {"value": {"name": "*", "kind": "diffusion_model", "arch": "ace_flash", "folder": true}}}},
                "lm": {"type": "graft.music@1.0/LoadAceFlashLM", "inputs": {"lm": {"value": {"name": "*", "kind": "llm", "arch": "ace_flash_lm", "folder": true}}}},
                "demucs": {"type": "graft.stems@1.0/DemucsStems", "inputs": {"model": {"value": {"name": "*htdemucs_ft*", "kind": "stems", "arch": "demucs"}}}}
            }
        }))
        .unwrap();
        let models = reg.list(&ModelQuery::default());
        assert_eq!(crate::fill_open_slots(&mut doc, &models), 5);
        let picked = |node: &str, port: &str| match doc.nodes[&graft_types::NodeId::new(node)]
            .inputs[&graft_types::PortName::new(port)]
            .clone()
        {
            graft_graph::Input::Const { value } => (
                value["name"].as_str().unwrap().to_owned(),
                value["kind"].as_str().unwrap().to_owned(),
            ),
            other => panic!("{other:?}"),
        };
        assert_eq!(picked("vae", "vae"), (sa3.to_owned(), "vae".to_owned()));
        assert_eq!(
            picked("dit", "file"),
            (sa3.to_owned(), "diffusion_model".to_owned())
        );
        assert_eq!(picked("flash", "folder").0, format!("{flash}/dit"));
        assert_eq!(picked("lm", "lm").0, format!("{flash}/lm"));
        assert!(
            picked("demucs", "model")
                .0
                .starts_with("stems/htdemucs_ft/")
        );
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&index);
    }
}
