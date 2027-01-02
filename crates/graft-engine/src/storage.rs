//! The room Graft takes on the disk while it runs: the session's temporary files (previews, Pick candidates, what
//! nodes pass on as files) and the disk cache, both with a limit, and the space that stays free for everything else.
//!
//! When a job ends, those of its temporary files that are no output and that no cached result names are deleted.
//! Over the limit the previews of the oldest ended jobs go. With less free space than `keep_free` the previews go
//! first, then the oldest entries of the disk cache; when that is not enough the queue pauses, and goes on by itself
//! once there is room.
//!
//! A file stays while something uses it: a running job, a cached result a running job reads, a node of an open
//! document that shows it, a client that just asked for it (`lease`), a viewer (`hold_files`). Only entries of this
//! engine's own session folder are deleted, listed from the folder itself: a link in it is removed, never followed.

use crate::{
    cache::Item,
    exec::Outs,
    jobs::{JobId, OutputKind, OutputRecord},
    runtime::{Inner, Runtime},
    value::Ident,
};
use graft_compile::CacheKey;
use graft_types::PortName;
use graft_types::fs_util::size_label;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    ffi::OsString,
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, RwLock, Weak},
    time::{Duration, Instant},
};
use tokio::sync::{Notify, broadcast};

const GB: u64 = 1_000_000_000;
/// How long the files a client was told about stay for it.
const LEASE: Duration = Duration::from_secs(300);
/// A transfer between engine and worker takes seconds: a file of one this old was left behind.
const TRANSFER_AGE: Duration = Duration::from_secs(3600);
/// How often the free space is looked at while jobs run or the queue is paused.
const LOOK_EVERY: Duration = Duration::from_millis(if cfg!(test) { 40 } else { 5000 });
/// The outputs folder can lie on a disk of its own, where Graft has nothing to delete: the queue pauses there only
/// when the disk is as good as full.
const OUTPUTS_FLOOR: u64 = GB;
/// Formats that name other files beside them: their node's other files stay with them.
const NAMES_OTHERS: [&str; 6] = ["gltf", "obj", "usda", "usd", "html", "m3u8"];

/// How much the temporary files and the disk cache may take, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StorageLimits {
    /// The session's temporary files. 0: only what is in use stays.
    pub temp: u64,
    /// The disk cache. 0: nothing is written to it.
    pub cache: u64,
    /// Free space that stays on the disk. 0: not looked at, and the queue never pauses for it.
    pub keep_free: u64,
}

impl Default for StorageLimits {
    fn default() -> Self {
        Self {
            temp: 5 * GB,
            cache: 20 * GB,
            keep_free: 10 * GB,
        }
    }
}

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct StorageUse {
    pub bytes: u64,
    pub limit: u64,
}

/// What Graft holds on the disk, and whether the queue waits for room.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StorageState {
    /// Temporary files of this session: previews and what nodes pass on as files.
    pub temp: StorageUse,
    /// The disk cache: results kept for later sessions.
    pub cache: StorageUse,
    /// The free space Graft leaves, and what is free on the disk of the data folder now.
    pub keep_free: u64,
    pub free: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<QueuePause>,
}

/// Why the queue starts no job.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct QueuePause {
    pub reason: PauseReason,
    /// A sentence for the user.
    pub message: String,
    /// For `disk_space`: the folder whose disk is short of it, what is free there and what must be (else empty and 0).
    #[serde(default)]
    pub folder: PathBuf,
    #[serde(default)]
    pub free: u64,
    #[serde(default)]
    pub needed: u64,
    /// For `fault`: what stopped the runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fault: Option<QueueFault>,
}

/// A fault that would stop every run that waits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct QueueFault {
    /// The run that failed last.
    pub job: JobId,
    /// The environment whose Python did not start; none when two runs in a row had the same error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker: Option<String>,
    /// The cause in plain words, and as it was reported.
    pub why: String,
    pub error: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PauseReason {
    /// Too little room: the queue goes on by itself when there is enough again.
    DiskSpace,
    /// The person paused it: it goes on when they resume it.
    User,
    /// An agent paused it.
    Agent,
    /// Python does not start, or two runs in a row had the same error: it goes on when somebody resumes it.
    Fault,
}

/// What a Clear did.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StorageCleared {
    pub bytes: u64,
    /// Afterwards: files in use stay.
    pub after: StorageState,
}

/// The storage picture changed; `removed` are the previews that went.
#[derive(Clone, Debug)]
pub struct StorageChange {
    pub state: StorageState,
    pub removed: Vec<PathBuf>,
}

/// The open documents (`JobSpec.doc`) and the files their nodes name.
#[derive(Clone, Debug, Default)]
pub struct OpenDocuments {
    pub docs: HashSet<String>,
    pub files: Vec<PathBuf>,
}

type Documents = Arc<dyn Fn() -> OpenDocuments + Send + Sync>;
type FreeSpace = Arc<dyn Fn(&Path) -> Option<u64> + Send + Sync>;

/// Files of a job folder that belong together: a picture and its manifest, a clip and its poster. Their names are the
/// same up to the first dot.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Unit {
    job: String,
    stem: String,
}

fn stem(name: &str) -> &str {
    match name.find('.') {
        Some(0) | None => name,
        Some(at) => &name[..at],
    }
}

/// `t12-` of `t12-3`: the task that wrote the file (`ctx.temp_path`).
fn task(stem: &str) -> Option<&str> {
    let end = stem.find('-')?;
    let digits = stem[..end].strip_prefix('t')?;
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then(|| &stem[..=end])
}

#[derive(Default)]
struct Piece {
    names: Vec<OsString>,
    bytes: u64,
    /// The files among them that the job recorded as outputs.
    shown: Vec<PathBuf>,
    output: bool,
}

/// The folder of an ended job.
struct Folder {
    job: String,
    pieces: BTreeMap<String, Piece>,
}

impl Folder {
    fn bytes(&self) -> u64 {
        self.pieces.values().map(|p| p.bytes).sum()
    }
}

#[derive(Default)]
struct Book {
    /// Ended jobs with files, oldest first.
    ended: VecDeque<Folder>,
    /// Temporary files waiting and running jobs name in their graph, and those a running one shows as its outputs.
    reads: HashMap<JobId, HashSet<Unit>>,
    /// What each node of a document showed last: (document, node path) → its job and files.
    shown: HashMap<(String, String), (JobId, HashSet<Unit>)>,
    held: HashMap<String, HashSet<Unit>>,
    leased: Vec<(Instant, Unit)>,
    /// Bytes in the session folder that belong to no ended job, when last measured.
    live: u64,
}

pub(crate) struct Storage {
    root: PathBuf,
    /// The same without links, once it is there.
    real: OnceLock<PathBuf>,
    limits: Mutex<StorageLimits>,
    /// The queue pauses below this even when `keep_free` is more.
    pause_below: Option<u64>,
    /// Shared while a cached result is taken for a job, alone while files are deleted.
    pub gate: RwLock<()>,
    book: Mutex<Book>,
    paused: Mutex<Option<QueuePause>>,
    /// One look at the free space at a time.
    looking: Mutex<()>,
    pub resumed: Notify,
    documents: Mutex<Option<Documents>>,
    free: Mutex<FreeSpace>,
    changes: broadcast::Sender<StorageChange>,
}

/// How much to delete.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Goal {
    Limit,
    Bytes(u64),
    /// Everything nothing uses.
    All,
}

/// The size of a file, or of everything in a folder; links count as themselves.
fn tree_size(path: &Path) -> u64 {
    let Ok(meta) = path.symlink_metadata() else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    let inside = std::fs::read_dir(path).into_iter().flatten().flatten();
    inside.map(|e| tree_size(&e.path())).sum()
}

fn is_folder(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|m| m.is_dir())
}

/// Deletes one entry of a job folder. A file somebody has open on Windows stays until the next time.
fn delete(path: &Path) -> bool {
    let gone = match path.symlink_metadata() {
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(path),
        // A link to a folder is removed as a folder on Windows.
        Ok(_) => std::fs::remove_file(path).or_else(|_| std::fs::remove_dir(path)),
        Err(e) => Err(e),
    };
    match gone {
        Ok(()) => true,
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

impl Storage {
    pub fn new(root: PathBuf, limits: StorageLimits, pause_below: Option<u64>) -> Self {
        Self {
            root,
            real: OnceLock::new(),
            limits: Mutex::new(limits),
            pause_below,
            gate: RwLock::default(),
            book: Mutex::default(),
            paused: Mutex::default(),
            looking: Mutex::default(),
            resumed: Notify::new(),
            documents: Mutex::default(),
            free: Mutex::new(Arc::new(graft_registry::download::free_bytes)),
            changes: broadcast::channel(256).0,
        }
    }

    pub fn limits(&self) -> StorageLimits {
        *crate::lock(&self.limits)
    }

    pub fn paused(&self) -> Option<QueuePause> {
        crate::lock(&self.paused).clone()
    }

    #[cfg(test)]
    pub fn set_free(&self, free: impl Fn(&Path) -> Option<u64> + Send + Sync + 'static) {
        *crate::lock(&self.free) = Arc::new(free);
    }

    pub fn free(&self, dir: &Path) -> Option<u64> {
        let free = crate::lock(&self.free).clone();
        free(dir)
    }

    fn real_root(&self) -> &Path {
        if let Some(real) = self.real.get() {
            return real;
        }
        match graft_types::fs_util::canonicalize(&self.root) {
            Ok(real) => self.real.get_or_init(|| real),
            // Not made yet.
            Err(_) => &self.root,
        }
    }

    /// Which files of the session folder `path` belongs to; none outside it.
    fn unit(&self, path: &Path) -> Option<Unit> {
        let inside = path.strip_prefix(&self.root);
        // What another app opened comes by its real path, with the links on the way to the data folder resolved.
        let inside = inside.or_else(|_| path.strip_prefix(self.real_root()));
        let mut parts = inside.ok()?.components();
        match (parts.next()?, parts.next()?) {
            (Component::Normal(job), Component::Normal(name)) => Some(Unit {
                job: job.to_str()?.to_owned(),
                stem: stem(name.to_str()?).to_owned(),
            }),
            _ => None,
        }
    }

    fn units<'a>(&self, paths: impl IntoIterator<Item = &'a Path>) -> HashSet<Unit> {
        paths.into_iter().filter_map(|p| self.unit(p)).collect()
    }

    /// A job that has not ended uses these files.
    pub fn reads<'a>(&self, job: &JobId, paths: impl IntoIterator<Item = &'a Path>) {
        let units = self.units(paths);
        if !units.is_empty() {
            let mut book = crate::lock(&self.book);
            book.reads.entry(job.clone()).or_default().extend(units);
        }
    }

    /// A job that never ran is over.
    pub fn forget(&self, job: &JobId) {
        crate::lock(&self.book).reads.remove(job);
    }

    /// A node of a document shows these outputs of `job` now, in place of those of the job before.
    pub fn shows(&self, doc: &str, node: &str, job: &JobId, outputs: &[OutputRecord]) {
        let units = self.units(outputs.iter().map(|o| o.path.as_path()));
        let mut book = crate::lock(&self.book);
        let entry = book
            .shown
            .entry((doc.to_owned(), node.to_owned()))
            .or_insert_with(|| (job.clone(), HashSet::new()));
        if entry.0 != *job {
            *entry = (job.clone(), HashSet::new());
        }
        entry.1.extend(units);
    }

    fn lease<'a>(&self, paths: impl IntoIterator<Item = &'a Path>) {
        let until = Instant::now() + LEASE;
        let units = self.units(paths);
        let mut book = crate::lock(&self.book);
        book.leased.retain(|(_, u)| !units.contains(u));
        book.leased.extend(units.into_iter().map(|u| (until, u)));
    }

    /// What is in the folder of a job that ended.
    fn measure(&self, job: &JobId) -> Folder {
        let dir = self.root.join(&job.0);
        // The names of an output node's files end in the last characters of the job id (`SinkCtx.filename_prefix`).
        let tail = job.0.char_indices().rev().nth(7).map_or(0, |(at, _)| at);
        let sink = format!("-{}", &job.0[tail..]);
        let mut pieces: BTreeMap<String, Piece> = BTreeMap::new();
        if is_folder(&dir) {
            for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let name = e.file_name();
                let text = name.to_string_lossy().into_owned();
                let piece = pieces.entry(stem(&text).to_owned()).or_default();
                piece.bytes += tree_size(&e.path());
                piece.output |= text.contains(&sink);
                piece.names.push(name);
            }
        }
        Folder {
            job: job.0.clone(),
            pieces,
        }
    }

    /// Deletes one piece of an ended job's folder; false when a part of it could not be deleted.
    fn remove(&self, job: &str, piece: &Piece) -> bool {
        let dir = self.root.join(job);
        // The folder itself could have become a link to somewhere else.
        let mut all = is_folder(&dir);
        if all {
            for name in &piece.names {
                all &= delete(&dir.join(name));
            }
        }
        all
    }

    /// Files of transfers whose worker stopped before it read them.
    fn drop_old_transfers(&self) {
        for e in std::fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .flatten()
        {
            let old = |m: std::fs::Metadata| {
                m.is_file()
                    && m.modified()
                        .is_ok_and(|t| t.elapsed().is_ok_and(|a| a > TRANSFER_AGE))
            };
            if e.file_name().to_string_lossy().starts_with("xfer-") && e.metadata().is_ok_and(old) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }

    /// Bytes in the session folder that belong to no ended job.
    fn measure_live(&self) -> u64 {
        let ended: HashSet<String> = {
            let book = crate::lock(&self.book);
            book.ended.iter().map(|f| f.job.clone()).collect()
        };
        let entries = std::fs::read_dir(&self.root)
            .into_iter()
            .flatten()
            .flatten();
        let others = entries.filter(|e| !ended.contains(&*e.file_name().to_string_lossy()));
        others.map(|e| tree_size(&e.path())).sum()
    }
}

/// What must stay.
struct Keep {
    units: HashSet<Unit>,
    /// Files any cached result names.
    cached: HashSet<Unit>,
}

impl Inner {
    /// Called with the gate held alone; `open` was asked for before.
    fn keep(&self, open: Option<&OpenDocuments>) -> Keep {
        let s = &self.storage;
        let (mut units, mut cached) = (HashSet::new(), HashSet::new());
        self.memory.visit(&mut |needed, outs: &Outs| {
            for v in outs.values() {
                v.files(&mut |path| {
                    if let Some(u) = s.unit(Path::new(path)) {
                        if needed {
                            units.insert(u.clone());
                        }
                        cached.insert(u);
                    }
                });
            }
        });
        let mut book = crate::lock(&s.book);
        let now = Instant::now();
        book.leased.retain(|(until, _)| *until > now);
        if let Some(open) = open {
            book.shown.retain(|(doc, _), _| open.docs.contains(doc));
            units.extend(s.units(open.files.iter().map(PathBuf::as_path)));
        }
        units.extend(book.shown.values().flat_map(|(_, u)| u).cloned());
        units.extend(book.reads.values().flatten().cloned());
        units.extend(book.held.values().flatten().cloned());
        units.extend(book.leased.iter().map(|(_, u)| u.clone()));
        Keep { units, cached }
    }

    fn open_documents(&self) -> Option<OpenDocuments> {
        let ask = crate::lock(&self.storage.documents).clone();
        ask.map(|f| f())
    }

    /// Deletes temporary files of ended jobs, the oldest first; gives the bytes and the previews that went.
    fn trim(&self, goal: Goal) -> (u64, Vec<PathBuf>) {
        let s = &self.storage;
        s.drop_old_transfers();
        let live = s.measure_live();
        let need = {
            let mut book = crate::lock(&s.book);
            book.live = live;
            let total = live + book.ended.iter().map(Folder::bytes).sum::<u64>();
            match goal {
                Goal::Limit => total.saturating_sub(s.limits().temp),
                Goal::Bytes(n) => n,
                Goal::All => u64::MAX,
            }
        };
        if need == 0 {
            return (0, Vec::new());
        }
        // A job that ended a moment ago is what somebody looks at now.
        let spare = usize::from(goal != Goal::All);
        let mut freed = 0;
        self.delete_where(|c| {
            // A folder that was begun goes whole.
            let go = c.newer >= spare && (freed < need || c.begun);
            if go {
                freed += c.folder.pieces[c.name].bytes;
            }
            go
        })
    }

    /// Deletes the pieces `pick` accepts among those nothing uses.
    fn delete_where(&self, mut pick: impl FnMut(Candidate<'_>) -> bool) -> (u64, Vec<PathBuf>) {
        let s = &self.storage;
        let open = self.open_documents();
        let _alone = s.gate.write().unwrap_or_else(|e| e.into_inner());
        let keep = self.keep(open.as_ref());
        let mut book = crate::lock(&s.book);
        let (mut freed, mut removed) = (0, Vec::new());
        let count = book.ended.len();
        for (at, folder) in book.ended.iter_mut().enumerate() {
            let mut begun = false;
            let mut go = Vec::new();
            for name in folder.pieces.keys() {
                let unit = Unit {
                    job: folder.job.clone(),
                    stem: name.clone(),
                };
                let candidate = Candidate {
                    folder,
                    name,
                    cached: &keep.cached,
                    newer: count - 1 - at,
                    begun,
                };
                if !keep.units.contains(&unit) && pick(candidate) {
                    begun = true;
                    go.push(name.clone());
                }
            }
            for name in go {
                if s.remove(&folder.job, &folder.pieces[&name])
                    && let Some(piece) = folder.pieces.remove(&name)
                {
                    freed += piece.bytes;
                    removed.extend(piece.shown);
                }
            }
            if folder.pieces.is_empty() {
                let _ = std::fs::remove_dir(s.root.join(&folder.job));
            }
        }
        book.ended.retain(|f| !f.pieces.is_empty());
        (freed, removed)
    }

    /// Deletes what ended jobs left that is no output and that no cached result names.
    fn sweep(&self) -> u64 {
        let left = |f: &Folder| f.pieces.values().any(|p| !p.output);
        if !crate::lock(&self.storage.book).ended.iter().any(left) {
            return 0;
        }
        let gone = self.delete_where(|c| {
            let named = |stem: &str| {
                let job = c.folder.job.clone();
                let stem = stem.to_owned();
                c.cached.contains(&Unit { job, stem })
            };
            if c.folder.pieces[c.name].output || named(c.name) {
                return false;
            }
            // A model that names its parts, written by the same task.
            !task(c.name).is_some_and(|t| {
                c.folder.pieces.iter().any(|(other, p)| {
                    let names_others = |n: &OsString| {
                        let ext = Path::new(n).extension().and_then(|e| e.to_str());
                        ext.is_some_and(|e| NAMES_OTHERS.contains(&e.to_ascii_lowercase().as_str()))
                    };
                    task(other) == Some(t)
                        && (p.output || named(other))
                        && p.names.iter().any(names_others)
                })
            })
        });
        gone.0
    }

    /// A job has ended and its outputs are complete: files it no longer needs go, and the limit holds again.
    pub(crate) fn job_files_done(&self, job: &JobId, outputs: &[OutputRecord]) {
        let s = &self.storage;
        let folder = s.measure(job);
        {
            let mut book = crate::lock(&s.book);
            book.reads.remove(job);
            if !folder.pieces.is_empty() {
                book.ended.push_back(folder);
            } else if is_folder(&s.root.join(&job.0)) {
                let _ = std::fs::remove_dir(s.root.join(&job.0));
            }
            for o in outputs.iter().filter(|o| o.kind == OutputKind::Preview) {
                // An output from the cache lies in the folder of the job that made it.
                let Some(unit) = s.unit(&o.path) else {
                    continue;
                };
                let folder = book.ended.iter_mut().find(|f| f.job == unit.job);
                if let Some(piece) = folder.and_then(|f| f.pieces.get_mut(&unit.stem)) {
                    piece.output = true;
                    if !piece.shown.contains(&o.path) {
                        piece.shown.push(o.path.clone());
                    }
                }
            }
        }
        self.sweep();
        let (freed, removed) = self.trim(Goal::Limit);
        if freed > 0 {
            self.log(
                "info",
                "storage",
                format!(
                    "removed {} of old previews: temporary files are kept up to {}",
                    size_label(freed),
                    size_label(s.limits().temp)
                ),
            );
        }
        self.storage_changed(removed);
    }

    pub(crate) fn storage_changed(&self, removed: Vec<PathBuf>) {
        let state = self.storage_state();
        let _ = self.storage.changes.send(StorageChange { state, removed });
    }

    /// The picture from the last measurements.
    fn storage_state(&self) -> StorageState {
        let s = &self.storage;
        let limits = s.limits();
        let temp = {
            let book = crate::lock(&s.book);
            book.live + book.ended.iter().map(Folder::bytes).sum::<u64>()
        };
        StorageState {
            temp: StorageUse {
                bytes: temp,
                limit: limits.temp,
            },
            cache: StorageUse {
                bytes: self.disk.known(),
                limit: limits.cache,
            },
            keep_free: limits.keep_free,
            free: s.free(&s.root),
            paused: self.pause(),
        }
    }

    /// Writes a result to the disk cache when it fits under the limit and beside the reserve; its size, or 0.
    /// `again`: in the place of the entry that is there.
    pub(crate) fn store(
        &self,
        key: &CacheKey,
        ports: Vec<(PortName, Item, Ident)>,
        warnings: Vec<String>,
        again: bool,
    ) -> std::io::Result<u64> {
        let need = ports.iter().map(|(_, item, _)| item.bytes()).sum();
        if !self.disk.takes(need) {
            return Ok(0);
        }
        if !self.room_for(need) {
            return Err(std::io::ErrorKind::StorageFull.into());
        }
        match again {
            true => self.disk.replace(key, ports, warnings),
            false => self.disk.store(key, ports, warnings),
        }
    }

    /// Makes `need` bytes of room above the reserve on the disk of the cache; false when there is none.
    fn room_for(&self, need: u64) -> bool {
        let s = &self.storage;
        let keep = s.limits().keep_free;
        if keep == 0 {
            return true;
        }
        let wanted = keep.saturating_add(need);
        let there = || s.free(&self.config.cache_dir).unwrap_or(u64::MAX);
        let ours = {
            let book = crate::lock(&s.book);
            self.disk.known() + book.ended.iter().map(Folder::bytes).sum::<u64>()
        };
        // Nothing goes when all of it would not be enough.
        if there().saturating_add(ours) >= wanted {
            self.free_up(wanted);
        }
        there() >= wanted
    }

    /// Deletes previews, then cache entries, until `wanted` bytes are free on their disks or nothing is left to go.
    fn free_up(&self, wanted: u64) {
        let s = &self.storage;
        let short = |dir: &Path| match s.free(dir) {
            Some(free) => wanted.saturating_sub(free),
            None => 0,
        };
        let previews = short(&s.root);
        if previews > 0 {
            let (freed, removed) = self.trim(Goal::Bytes(previews));
            if freed > 0 {
                let what = format!(
                    "the disk is short of space: removed {} of previews",
                    size_label(freed)
                );
                self.log("info", "storage", what);
                self.storage_changed(removed);
            }
        }
        let cached = short(&self.config.cache_dir);
        if cached > 0 {
            let freed = self.disk.free_up(cached);
            if freed > 0 {
                let what = format!(
                    "the disk is short of space: removed {} of the disk cache",
                    size_label(freed)
                );
                self.log("info", "storage", what);
                self.storage_changed(Vec::new());
            }
        }
    }

    /// Looks at the free space: deletes what may go when there is too little, and pauses the queue or lets it go on.
    /// `outputs`: where the next job, or the one that ended, saves. True when jobs may start.
    pub(crate) fn make_room(&self, outputs: Option<&Path>) -> bool {
        let s = &self.storage;
        let _one = crate::lock(&s.looking);
        let keep = s.limits().keep_free;
        let floor = s.pause_below.map_or(keep, |most| keep.min(most));
        if keep > 0 {
            self.free_up(keep);
        }
        let before = s.paused();
        // The folder that was short stays under watch until it is not.
        let short_before = before.as_ref().map(|p| p.folder.clone());
        let sessions = s.root.parent().unwrap_or(&s.root);
        let own = [sessions, &self.config.cache_dir].map(|d| (d.to_path_buf(), floor));
        let saved = outputs
            .map(Path::to_path_buf)
            .into_iter()
            .chain(short_before);
        let saved = saved
            .filter(|d| !own.iter().any(|(o, _)| o == d))
            .map(|d| (d, floor.min(OUTPUTS_FLOOR)));
        let short = own.iter().cloned().chain(saved).find_map(|(dir, needed)| {
            let free = s.free(&dir)?;
            (free < needed).then_some((dir, free, needed))
        });
        // With nothing waiting there is nothing to pause: the next job looks again.
        let waits = !crate::lock(&self.queue).is_empty() || self.turns.jobs_wait();
        let now = short.filter(|_| waits).map(|(folder, free, needed)| QueuePause {
            reason: PauseReason::DiskSpace,
            message: format!(
                "Paused: disk space. {} is free on the disk {}, and Graft keeps {} free. Free some space, or lower that limit in Preferences > Storage; the queue then goes on by itself.",
                size_label(free),
                // Where Graft keeps its own data says nothing to most people.
                match own.iter().any(|(d, _)| *d == folder) {
                    true => "with Graft's data".to_owned(),
                    false => format!("of {}", folder.display()),
                },
                size_label(needed),
            ),
            folder,
            free,
            needed,
            fault: None,
        });
        let go = now.is_none();
        *crate::lock(&s.paused) = now.clone();
        self.hold_turns();
        if before.is_some() != now.is_some() {
            match &now {
                Some(p) => self.log("warning", "queue", p.message.clone()),
                None => self.log(
                    "info",
                    "queue",
                    "There is room on the disk again: the queue goes on".into(),
                ),
            }
            self.storage_changed(Vec::new());
        }
        if go {
            s.resumed.notify_waiters();
        }
        go
    }
}

/// Files of an ended job that nothing uses.
struct Candidate<'a> {
    folder: &'a Folder,
    /// The piece of the folder.
    name: &'a str,
    /// Files any cached result names.
    cached: &'a HashSet<Unit>,
    /// Jobs that ended after this one.
    newer: usize,
    /// Another piece of the same folder goes already.
    begun: bool,
}

/// Runs `f` where it may wait for the disk.
pub(crate) async fn off_thread<T: Send + 'static>(
    inner: &Arc<Inner>,
    f: impl FnOnce(&Inner) -> T + Send + 'static,
) -> Option<T> {
    let inner = inner.clone();
    tokio::task::spawn_blocking(move || f(&inner)).await.ok()
}

/// Looks at the free space while jobs run and while the queue is paused.
pub(crate) async fn watch(inner: Weak<Inner>) {
    if let Some(inner) = inner.upgrade() {
        off_thread(&inner, |i| i.disk.usage()).await;
    }
    let mut tick = tokio::time::interval(LOOK_EVERY);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        let Some(inner) = inner.upgrade() else { break };
        if inner.storage.paused().is_some() || inner.turns.job_runs() {
            let outputs = inner.outputs_dir();
            off_thread(&inner, move |i| i.make_room(Some(&outputs))).await;
        }
    }
}

impl Runtime {
    /// What Graft holds on the disk, measured now.
    pub async fn storage(&self) -> StorageState {
        off_thread(&self.inner, |i| {
            let live = i.storage.measure_live();
            crate::lock(&i.storage.book).live = live;
            i.disk.usage();
            i.storage_state()
        })
        .await
        .unwrap_or_default()
    }

    /// The storage picture after every job, Clear, change of the limits, pause and resume.
    pub fn subscribe_storage(&self) -> broadcast::Receiver<StorageChange> {
        self.inner.storage.changes.subscribe()
    }

    pub fn storage_limits(&self) -> StorageLimits {
        self.inner.storage.limits()
    }

    /// New limits hold from this call on, whenever its answer is awaited: of two calls the later one counts.
    pub fn set_storage_limits(
        &self,
        limits: StorageLimits,
    ) -> impl Future<Output = StorageState> + Send + use<> {
        *crate::lock(&self.inner.storage.limits) = limits;
        self.inner.disk.set_limit(limits.cache);
        let inner = self.inner.clone();
        async move {
            off_thread(&inner, |i| {
                let (_, removed) = i.trim(Goal::Limit);
                i.disk.enforce();
                i.make_room(None);
                i.storage_changed(removed);
                i.storage_state()
            })
            .await
            .unwrap_or_default()
        }
    }

    /// Deletes every temporary file nothing uses.
    pub async fn clear_temp(&self) -> StorageCleared {
        off_thread(&self.inner, |i| {
            let (bytes, removed) = i.trim(Goal::All);
            i.make_room(None);
            i.storage_changed(removed);
            StorageCleared {
                bytes,
                after: i.storage_state(),
            }
        })
        .await
        .unwrap_or_default()
    }

    /// Empties the disk cache: those results are computed again when they are needed.
    pub async fn clear_disk_cache(&self) -> StorageCleared {
        off_thread(&self.inner, |i| {
            let bytes = i.disk.free_up(u64::MAX);
            i.make_room(None);
            i.storage_changed(Vec::new());
            StorageCleared {
                bytes,
                after: i.storage_state(),
            }
        })
        .await
        .unwrap_or_default()
    }

    /// Asked before files are deleted: which documents are open (`JobSpec.doc`), and the files they name. What a node
    /// of an open document shows stays. Without it every document counts as open.
    pub fn set_open_documents(&self, f: impl Fn() -> OpenDocuments + Send + Sync + 'static) {
        *crate::lock(&self.inner.storage.documents) = Some(Arc::new(f));
    }

    /// `owner` (a viewer) shows these files: they stay until it names others.
    pub fn hold_files(&self, owner: &str, files: &[PathBuf]) {
        let s = &self.inner.storage;
        let units = s.units(files.iter().map(PathBuf::as_path));
        crate::lock(&s.book).held.insert(owner.to_owned(), units);
    }

    /// A client was told about these files: they stay for five minutes.
    pub fn lease_files(&self, outputs: &[OutputRecord]) {
        let paths = outputs.iter().map(|o| o.path.as_path());
        self.inner.storage.lease(paths);
    }
}

/// Marks the previews whose file is gone.
pub(crate) fn mark_removed(outputs: &mut [OutputRecord]) {
    for o in outputs {
        o.removed = o.kind == OutputKind::Preview && !o.path.exists();
    }
}

#[cfg(test)]
#[path = "storage_tests.rs"]
pub(crate) mod tests;
