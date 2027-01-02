//! What made each output: the run manifest of every run that saved something, kept in Graft's own data folder
//! (`<data>/output-records/`), so that nothing but the output has to lie in the outputs folder.
//!
//! - `runs/<run>.json.gz`: the manifest, once for all outputs of the run.
//! - `files.jsonl`: which file came from which run, with its size, time and sha256. Every change adds a line, so an
//!   engine that ends in the middle of one loses nothing, and two engines on one data folder can both write.
//! - `open/<run>.json`: the newest manifests as plain JSON, for programs that read the file an answer names
//!   (`OutputRecord.manifest`). [`present`] writes one that made room for newer ones again.
//!
//! [`details`] is the one way to read what made a file: the manifest beside it (`<file>.graft-manifest.json`: outputs of
//! older versions, files from others, and with `[outputs] details_file` on), then these records, then what a PNG holds.
//!
//! A record belongs to a file, not to a name. A file with another size or time is compared by its sha256 first: another
//! program's file of the same name does not get the details of the one before, and a file that was moved or renamed
//! outside Graft gets its own back.

use crate::manifest::{MANIFEST_FORMAT, RunManifest, sidecar_path};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use graft_types::fs_util;
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{DeserializeSeed, Error as _, IgnoredAny, MapAccess, Visitor},
};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs::{self, File, Metadata},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// How long the record of a file that is gone stays: it may come back from the trash, or turn up in another folder.
const GONE_FOR: Duration = Duration::from_secs(30 * 24 * 3600);
/// A run's record without files is this old before it goes: another engine may be about to write its lines.
const UNUSED_FOR: Duration = Duration::from_secs(24 * 3600);
/// Plain copies kept, and what they may take together.
const OPEN_KEEP: usize = 200;
const OPEN_BYTES: u64 = 64 << 20;
/// Larger files are not read to find out whether they were moved here.
const SEARCH_MOST: u64 = 1 << 30;
/// A list of files reads at most this much of a file it does not know.
const LIST_MOST: u64 = 4 << 20;
/// Nor while somebody waits for the answer.
const AT_HAND_MOST: u64 = 16 << 20;
/// A manifest is never larger.
const TEXT_MOST: u64 = 256 << 20;
/// Time stamps this close are the same one: a memory stick keeps two seconds.
const SAME_TIME: u64 = 2000;

/// One line of `files.jsonl`: a file (with `r`), or what became of it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Line {
    /// The path, and the sha256 of its content: together they name the entry.
    p: String,
    h: String,
    /// The run.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    r: String,
    /// Bytes, and when it was last written (milliseconds).
    #[serde(default, skip_serializing_if = "is_zero")]
    s: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    m: u64,
    /// Where its disk was mounted.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    on: String,
    /// Since when it is gone (seconds); 0: it is there again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gone: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    drop: bool,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

#[derive(Serialize, Deserialize)]
struct Head {
    format: String,
    /// Another one after every rewrite.
    id: String,
}

#[derive(Default)]
struct Book {
    entries: Vec<Option<Line>>,
    /// The file that is at a path now.
    by_path: HashMap<String, usize>,
    /// Every entry, also of a file whose name another one took, by path and content.
    by_content: HashMap<(String, String), usize>,
    by_size: HashMap<u64, Vec<usize>>,
    /// How far `files.jsonl` was read, which one it was, and the lines in it.
    read: u64,
    changed: Option<SystemTime>,
    id: String,
    lines: usize,
    /// Files that were compared and are nobody's: (size, time).
    strangers: HashMap<String, (u64, u64)>,
}

/// The name a path goes by: letters in lower case where the system does not tell them apart.
fn key(path: &str) -> String {
    if cfg!(windows) {
        path.replace('/', "\\").to_lowercase()
    } else {
        path.to_owned()
    }
}

impl Book {
    fn take(&mut self, line: Line) {
        self.lines += 1;
        let name = key(&line.p);
        let content = (name.clone(), line.h.clone());
        let before = self.by_content.get(&content).copied();
        if line.r.is_empty() {
            let Some(at) = before else { return };
            if line.drop {
                self.remove(at);
            } else if let Some(e) = &mut self.entries[at] {
                e.gone = line.gone.filter(|s| *s > 0);
            }
            return;
        }
        self.strangers.remove(&name);
        if let Some(at) = before {
            self.remove(at);
        }
        // A file with other content that had this name keeps its entry: it may have been moved away, and is found by
        // its content then.
        let at = self.entries.len();
        self.by_size.entry(line.s).or_default().push(at);
        self.by_path.insert(name, at);
        self.by_content.insert(content, at);
        self.entries.push(Some(line));
    }

    fn remove(&mut self, at: usize) {
        let Some(old) = self.entries[at].take() else {
            return;
        };
        if let Some(same) = self.by_size.get_mut(&old.s) {
            same.retain(|i| *i != at);
        }
        let name = key(&old.p);
        if self.by_path.get(&name) == Some(&at) {
            self.by_path.remove(&name);
        }
        self.by_content.remove(&(name, old.h));
    }

    fn at(&self, path: &str) -> Option<&Line> {
        self.entries[*self.by_path.get(&key(path))?].as_ref()
    }

    fn live(&self) -> impl Iterator<Item = &Line> {
        self.entries.iter().flatten()
    }
}

fn now() -> u64 {
    secs(SystemTime::now())
}

fn secs(at: SystemTime) -> u64 {
    at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn written(about: &Metadata) -> u64 {
    let since = about
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    since.map_or(0, |d| d.as_millis() as u64)
}

/// Disks: whether the one a file lay on is connected.
#[cfg(unix)]
mod disk {
    use std::os::unix::fs::MetadataExt;
    use std::path::{Path, PathBuf};

    fn device(path: &Path) -> Option<u64> {
        path.metadata().ok().map(|m| m.dev())
    }

    /// The topmost folder on the same disk as the nearest folder above `path` that is there.
    pub fn mount(path: &Path) -> Option<PathBuf> {
        let mut top = path.ancestors().skip(1).find(|p| p.is_dir())?;
        let on = device(top)?;
        while let Some(above) = top.parent().filter(|p| device(p) == Some(on)) {
            top = above;
        }
        Some(top.to_path_buf())
    }

    pub fn connected(on: &Path) -> bool {
        match on.parent() {
            None => true,
            Some(above) => device(on).is_some() && device(on) != device(above),
        }
    }
}

#[cfg(not(unix))]
mod disk {
    use std::path::{Path, PathBuf};

    pub fn mount(path: &Path) -> Option<PathBuf> {
        path.ancestors()
            .last()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
    }

    pub fn connected(on: &Path) -> bool {
        on.is_dir()
    }
}

/// What made a file, and where that was read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Details {
    /// A [`RunManifest`] as JSON.
    pub text: String,
    pub from: DetailsFrom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailsFrom {
    /// The manifest file beside the output.
    Beside,
    /// Graft's own record.
    Kept,
    /// The PNG itself.
    Inside,
}

impl DetailsFrom {
    /// For a message: "the details file beside it".
    pub fn place(self) -> &'static str {
        match self {
            Self::Beside => "the details file beside it",
            Self::Kept => "Graft's record of it",
            Self::Inside => "what the picture holds",
        }
    }
}

/// What made the file at `path`: from the manifest beside it, else from Graft's own `records`, else from the PNG itself.
/// None: nobody knows. It may read the whole file (when it changed or moved), so never on the UI thread.
pub fn details(records: Option<&Records>, path: &Path) -> io::Result<Option<Details>> {
    details_or(records, path, || {
        let png = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("png"));
        png.then(|| crate::png_meta::manifest_from_png(path).ok().flatten())
            .flatten()
    })
}

/// The same, for who has read the PNG already: `inside` gives what it holds.
pub fn details_or(
    records: Option<&Records>,
    path: &Path,
    inside: impl FnOnce() -> Option<String>,
) -> io::Result<Option<Details>> {
    look(records, path, u64::MAX, inside)
}

/// What made the file at `path` for somebody who waits for it: a file that would have to be compared and is not small counts
/// as not known.
pub fn details_at_hand(
    records: Option<&Records>,
    path: &Path,
    inside: impl FnOnce() -> Option<String>,
) -> Option<Details> {
    look(records, path, AT_HAND_MOST, inside).ok()?
}

/// `most`: a larger file is not read to compare it.
fn look(
    records: Option<&Records>,
    path: &Path,
    most: u64,
    inside: impl FnOnce() -> Option<String>,
) -> io::Result<Option<Details>> {
    let found = |text, from| Ok(Some(Details { text, from }));
    match fs::read_to_string(sidecar_path(path)) {
        Ok(text) if speaks_of(&text, path, most) => return found(text, DetailsFrom::Beside),
        // The file was replaced: what lies beside it is about the one before.
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    if let Some(text) = records.and_then(|r| r.text_of(path, most)) {
        return found(text, DetailsFrom::Kept);
    }
    match inside() {
        Some(text) => found(text, DetailsFrom::Inside),
        None => Ok(None),
    }
}

/// Whether Graft made the file at `path`, for a list of many: one with a manifest beside it, one in the `records`, or a PNG
/// that says so itself. Only small files are read.
pub fn is_output(records: Option<&Records>, path: &Path, about: &Metadata) -> bool {
    sidecar_path(path).is_file()
        || records.is_some_and(|r| r.knows(path, about))
        || crate::png_meta::carries_manifest(path)
}

/// Whether the manifest `text` beside `path` is about the file that is there now: the file is not newer than it, or it
/// is one of its outputs by content. One that cannot be read counts, so that the reader says what is wrong with it.
fn speaks_of(text: &str, path: &Path, most: u64) -> bool {
    let time = |p: &Path| fs::metadata(p).ok().map(|m| written(&m));
    let (Some(file), Some(beside)) = (time(path), time(&sidecar_path(path))) else {
        return true;
    };
    if file <= beside + SAME_TIME {
        return true;
    }
    let Ok(about) = serde_json::from_str::<Outputs>(text) else {
        return true;
    };
    let known = about.outputs.iter().filter(|o| !o.sha256.is_empty());
    let known: HashSet<&str> = known.map(|o| o.sha256.as_str()).collect();
    let small = || fs::metadata(path).is_ok_and(|m| m.len() <= most);
    known.is_empty()
        || small() && fs_util::sha256_file(path, None).is_ok_and(|h| known.contains(h.as_str()))
}

/// The part of a manifest that names its files.
#[derive(Deserialize)]
struct Outputs {
    #[serde(default)]
    outputs: Vec<OutputName>,
}

#[derive(Deserialize)]
struct OutputName {
    #[serde(default)]
    sha256: String,
}

/// The id of the workflow in a manifest, or in another record that holds one as `graph`. It is read only as far as that.
pub fn workflow_of(text: impl Read) -> Option<String> {
    struct Look<'a> {
        found: &'a mut Option<String>,
        in_graph: bool,
    }

    impl<'de> DeserializeSeed<'de> for Look<'_> {
        type Value = ();
        fn deserialize<D: Deserializer<'de>>(self, from: D) -> Result<(), D::Error> {
            from.deserialize_map(self)
        }
    }

    impl<'de> Visitor<'de> for Look<'_> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a record with a graph")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
            while let Some(key) = map.next_key::<String>()? {
                match (self.in_graph, key.as_str()) {
                    (true, "id") => {
                        *self.found = Some(map.next_value()?);
                        return Err(A::Error::custom("the rest is not needed"));
                    }
                    (false, "graph") => {
                        let (found, in_graph) = (self.found, true);
                        return map.next_value_seed(Look { found, in_graph });
                    }
                    _ => drop(map.next_value::<IgnoredAny>()?),
                }
            }
            Ok(())
        }
    }

    let mut found = None;
    let (look, in_graph) = (&mut found, false);
    let mut json = serde_json::Deserializer::from_reader(io::BufReader::new(text));
    let _ = Look {
        found: look,
        in_graph,
    }
    .deserialize(&mut json);
    found.filter(|id| !id.is_empty())
}

const RUNS: &str = "runs";
const OPEN: &str = "open";

/// Makes sure that the manifest an `OutputRecord` names is there to be read, and gives its path again.
pub fn present(manifest: &Path) -> PathBuf {
    if !manifest.exists()
        && let Some(text) = packed(manifest).and_then(|gz| unpack(&gz).ok())
    {
        let _ = fs_util::write_atomic(manifest, text.as_bytes());
    }
    manifest.to_path_buf()
}

/// The manifest an `OutputRecord` names, also when its plain copy made room for newer ones.
pub fn named_by_record(manifest: &Path) -> Option<String> {
    let plain = fs::read_to_string(manifest).ok();
    plain.or_else(|| unpack(&packed(manifest)?).ok())
}

/// `open/<run>.json` → `runs/<run>.json.gz`.
fn packed(plain: &Path) -> Option<PathBuf> {
    let open = plain
        .parent()
        .filter(|p| p.file_name().is_some_and(|n| n == OPEN))?;
    let name = plain.file_name()?.to_str()?;
    Some(open.with_file_name(RUNS).join(format!("{name}.gz")))
}

fn unpack(gz: &Path) -> io::Result<String> {
    let mut text = String::new();
    GzDecoder::new(io::BufReader::new(File::open(gz)?))
        .take(TEXT_MOST)
        .read_to_string(&mut text)?;
    Ok(text)
}

/// A file a run saved, for [`Records::keep`].
pub struct Kept<'a> {
    pub path: &'a Path,
    pub sha256: &'a str,
}

/// What a clean-up did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Swept {
    /// Files and runs whose records went.
    pub files: usize,
    pub runs: usize,
}

/// Graft's own records of outputs. Everything here reads or writes files: off the UI thread.
pub struct Records {
    dir: PathBuf,
    beside: AtomicBool,
    book: Mutex<Book>,
    /// The real paths of folders looked at a moment ago: a list asks for thousands of files of one folder.
    folders: Mutex<HashMap<PathBuf, (Instant, PathBuf)>>,
}

impl Records {
    /// The records in `dir`; nothing is read or made before it is needed. `beside`: also write the manifest beside each
    /// output.
    pub fn open(dir: PathBuf, beside: bool) -> Self {
        Self {
            dir,
            beside: AtomicBool::new(beside),
            book: Mutex::default(),
            folders: Mutex::default(),
        }
    }

    /// The path as the records name it: its folder without links, so that a file is the same however it was reached.
    fn named(&self, path: &Path) -> String {
        let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else {
            return path.to_string_lossy().into_owned();
        };
        let mut known = crate::lock(&self.folders);
        known.retain(|_, (at, _)| at.elapsed() < Duration::from_secs(2));
        let real = match known.get(folder) {
            Some((_, real)) => real.join(name),
            None => match fs_util::canonicalize(folder) {
                Ok(real) => {
                    let whole = real.join(name);
                    known.insert(folder.to_path_buf(), (Instant::now(), real));
                    whole
                }
                // Its disk is not connected.
                Err(_) => path.to_path_buf(),
            },
        };
        real.to_string_lossy().into_owned()
    }

    /// Whether runs write a manifest beside each output too.
    pub fn beside(&self) -> bool {
        self.beside.load(Ordering::Relaxed)
    }

    /// From the next run on.
    pub fn set_beside(&self, on: bool) {
        self.beside.store(on, Ordering::Relaxed);
    }

    /// The plain manifest of a run.
    pub(crate) fn plain(&self, run: &str) -> PathBuf {
        self.dir.join(OPEN).join(format!("{run}.json"))
    }

    fn packed(&self, run: &str) -> PathBuf {
        self.dir.join(RUNS).join(format!("{run}.json.gz"))
    }

    fn index(&self) -> PathBuf {
        self.dir.join("files.jsonl")
    }

    /// Reads what was added to `files.jsonl` since the last time, by this engine or another.
    fn refresh(&self, book: &mut Book) -> io::Result<()> {
        let mut file = match File::open(self.index()) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                *book = Book::default();
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let about = file.metadata()?;
        let (length, changed) = (about.len(), about.modified().ok());
        if length == book.read && changed.is_some() && changed == book.changed {
            return Ok(());
        }
        // The head says whether it is still the same file.
        let mut head = [0u8; 120];
        let n = file.read(&mut head)?;
        let first = head[..n].split(|b| *b == b'\n').next().unwrap_or_default();
        let id = serde_json::from_slice::<Head>(first)
            .map(|h| h.id)
            .unwrap_or_default();
        if id != book.id || length < book.read {
            *book = Book {
                id,
                ..Book::default()
            };
        }
        book.changed = changed;
        file.seek(SeekFrom::Start(book.read))?;
        let mut new = Vec::new();
        file.read_to_end(&mut new)?;
        // A line still being written is read the next time.
        let whole = new.iter().rposition(|b| *b == b'\n').map_or(0, |at| at + 1);
        for line in new[..whole].split(|b| *b == b'\n') {
            // A line that was cut off when the computer went down says nothing, and the ones after it do.
            if let Ok(line) = serde_json::from_slice::<Line>(line) {
                book.take(line);
            }
        }
        book.read += whole as u64;
        Ok(())
    }

    fn book(&self) -> std::sync::MutexGuard<'_, Book> {
        let mut book = crate::lock(&self.book);
        if let Err(e) = self.refresh(&mut book) {
            tracing::warn!("the records of outputs cannot be read: {e}");
        }
        book
    }

    /// One writer at a time, in every engine on this data folder.
    fn writing(&self) -> io::Result<File> {
        fs::create_dir_all(&self.dir)?;
        let lock = File::create(self.dir.join("lock"))?;
        lock.lock()?;
        Ok(lock)
    }

    fn head() -> String {
        let id = uuid::Uuid::now_v7().simple().to_string();
        let head = Head {
            format: "graft.output-records".into(),
            id,
        };
        serde_json::to_string(&head).unwrap_or_default() + "\n"
    }

    fn add(&self, lines: &[Line]) -> io::Result<()> {
        if lines.is_empty() {
            return Ok(());
        }
        let _one = self.writing()?;
        let mut file = File::options()
            .read(true)
            .append(true)
            .create(true)
            .open(self.index())?;
        let length = file.metadata()?.len();
        let mut text = if length == 0 {
            Self::head()
        } else {
            String::new()
        };
        if length > 0 {
            let mut last = [0u8];
            file.seek(SeekFrom::End(-1))?;
            file.read_exact(&mut last)?;
            if last != *b"\n" {
                text.push('\n');
            }
        }
        for line in lines {
            text += &serde_json::to_string(line)?;
            text.push('\n');
        }
        file.write_all(text.as_bytes())?;
        file.sync_data()
    }

    fn line(&self, path: &Path, sha256: &str, run: &str) -> io::Result<Line> {
        let about = fs::metadata(path)?;
        let p = self.named(path);
        let on = disk::mount(Path::new(&p));
        Ok(Line {
            r: run.to_owned(),
            s: about.len(),
            m: written(&about),
            on: on
                .map(|d| d.to_string_lossy().into_owned())
                .unwrap_or_default(),
            p,
            h: sha256.to_owned(),
            ..Line::default()
        })
    }

    /// Keeps the manifest `text` of `run` for these files.
    pub fn keep(&self, run: &str, text: &str, files: &[Kept<'_>]) -> io::Result<()> {
        self.pack(run, text)?;
        // One that is gone already needs none.
        let lines = files
            .iter()
            .filter_map(|f| self.line(f.path, f.sha256, run).ok());
        self.add(&lines.collect::<Vec<_>>())?;
        fs_util::write_atomic(&self.plain(run), text.as_bytes())?;
        self.trim();
        Ok(())
    }

    /// The manifest of a run, by its job. No output is read.
    pub fn of_run(&self, job: &str) -> Option<String> {
        plain_name(job)
            .then(|| unpack(&self.packed(job)).ok())
            .flatten()
    }

    /// The workflows of the runs that were written down until `until`.
    pub fn workflows(&self, until: SystemTime) -> BTreeSet<String> {
        let runs = fs::read_dir(self.dir.join(RUNS)).into_iter().flatten();
        let old = |e: &fs::DirEntry| {
            let written = e.metadata().and_then(|m| m.modified());
            written.is_ok_and(|at| at <= until)
        };
        runs.flatten()
            .filter(old)
            .filter_map(|e| workflow_of(GzDecoder::new(File::open(e.path()).ok()?)))
            .collect()
    }

    /// The files of a run that are still where it saved them.
    pub fn files_of(&self, job: &str) -> Vec<PathBuf> {
        let book = self.book();
        let of_run = book.live().filter(|e| e.r == job && e.gone.is_none());
        let named = of_run.filter(|e| book.at(&e.p).is_some_and(|now| now.h == e.h));
        let paths = named.map(|e| PathBuf::from(&e.p));
        paths.filter(|p| p.is_file()).collect()
    }

    fn pack(&self, run: &str, text: &str) -> io::Result<()> {
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(text.as_bytes())?;
        fs_util::write_atomic(&self.packed(run), &gz.finish()?)
    }

    /// The oldest plain copies go.
    fn trim(&self) {
        let Ok(all) = fs::read_dir(self.dir.join(OPEN)) else {
            return;
        };
        let mut all: Vec<(SystemTime, u64, PathBuf)> = all
            .flatten()
            .filter_map(|e| {
                let about = e.metadata().ok()?;
                Some((about.modified().ok()?, about.len(), e.path()))
            })
            .collect();
        all.sort_by(|a, b| b.cmp(a));
        let mut bytes = 0;
        for (n, (_, size, path)) in all.into_iter().enumerate() {
            bytes += size;
            if n > 0 && (n >= OPEN_KEEP || bytes > OPEN_BYTES) {
                let _ = fs::remove_file(path);
            }
        }
    }

    /// The workflow the PNG at `path` carries. A picture this computer made gets the paths back that its record has, also
    /// when it was moved; another computer has the names only.
    pub fn graph_of_picture(&self, path: &Path) -> io::Result<Option<String>> {
        let Some(text) = crate::png_meta::graph_from_png(path)? else {
            return Ok(None);
        };
        Ok(Some(self.with_paths(path, text)))
    }

    /// The same for the graph `text` that was read from the picture already.
    pub fn with_paths(&self, path: &Path, text: String) -> String {
        let full = self.text_of(path, SEARCH_MOST).and_then(|record| {
            let mut record: serde_json::Value = serde_json::from_str(&record).ok()?;
            Some(record.get_mut("graph")?.take())
        });
        let (Some(full), Ok(mut graph)) = (full, serde_json::from_str::<serde_json::Value>(&text))
        else {
            return text;
        };
        let was = graph.clone();
        crate::shared::full_again(&mut graph, &full);
        if graph == was {
            return text;
        }
        graph.to_string()
    }

    /// The plain manifest of the run that made `path`, when that is known without reading the file.
    pub fn plain_of(&self, path: &Path) -> Option<PathBuf> {
        let about = fs::metadata(path).ok()?;
        let book = self.book();
        let e = book.at(&self.named(path))?;
        (e.s == about.len() && e.m == written(&about)).then(|| self.plain(&e.r))
    }

    /// The run of the file at `path`. `most`: larger files are not read to compare them; `own_most`: nor those a run saved
    /// under this name.
    fn run_of(&self, path: &Path, most: u64, own_most: u64) -> Option<String> {
        let about = fs::metadata(path).ok().filter(Metadata::is_file)?;
        let (name, size, time) = (self.named(path), about.len(), written(&about));
        // One that is known by its name may be read whatever its size.
        let (own, same) = {
            let book = self.book();
            let own = book.at(&name).filter(|e| e.s == size).cloned();
            if let Some(e) = own.as_ref().filter(|e| e.m == time) {
                return Some(e.r.clone());
            }
            if book.strangers.get(&key(&name)) == Some(&(size, time)) {
                return None;
            }
            let same = book.by_size.get(&size).into_iter().flatten();
            let same: Vec<Line> = same.filter_map(|i| book.entries[*i].clone()).collect();
            (own, same)
        };
        if same.is_empty() || size > if own.is_some() { own_most } else { most } {
            return None;
        }
        let sha = fs_util::sha256_file(path, None).ok()?;
        let Some(e) = same.iter().find(|e| e.h == sha) else {
            crate::lock(&self.book)
                .strangers
                .insert(key(&name), (size, time));
            return None;
        };
        // From now on it is known here; where it was it is forgotten, unless it was copied.
        let mut lines = vec![self.line(path, &sha, &e.r).ok()?];
        let moved = same
            .iter()
            .filter(|o| o.h == sha && key(&o.p) != key(&name));
        lines.extend(moved.filter(|o| deleted(o, &self.dir)).map(|o| Line {
            p: o.p.clone(),
            h: sha.clone(),
            drop: true,
            ..Line::default()
        }));
        if let Err(e) = self.add(&lines) {
            tracing::warn!("the record of a moved output: {e}");
        }
        Some(e.r.clone())
    }

    fn text_of(&self, path: &Path, most: u64) -> Option<String> {
        let run = self.run_of(path, most.min(SEARCH_MOST), most)?;
        match unpack(&self.packed(&run)) {
            Ok(text) => Some(text),
            Err(e) => {
                tracing::warn!("the record of {}: {e}", path.display());
                None
            }
        }
    }

    /// Whether a run saved the file at `path`: cheap for files that are where a run saved them. A large
    /// file that came from elsewhere counts when a file of its size and kind is gone.
    fn knows(&self, path: &Path, about: &Metadata) -> bool {
        let (name, size) = (self.named(path), about.len());
        {
            let book = self.book();
            if book
                .at(&name)
                .is_some_and(|e| e.s == size && e.m == written(about))
            {
                return true;
            }
            if size > LIST_MOST {
                let kind = |p: &str| Path::new(p).extension().map(|e| e.to_ascii_lowercase());
                let same = book.by_size.get(&size).into_iter().flatten();
                let mut same = same.filter_map(|i| book.entries[*i].as_ref());
                return same.any(|e| kind(&e.p) == kind(&name) && !Path::new(&e.p).exists());
            }
        }
        self.run_of(path, LIST_MOST, LIST_MOST).is_some()
    }

    /// Graft moved or copied a file: its record goes along.
    pub fn sent(&self, from: &Path, to: &Path, moved: bool) {
        let Ok(about) = fs::metadata(to) else { return };
        let Some(e) = self.book().at(&self.named(from)).cloned() else {
            return;
        };
        // Otherwise it was another file; it is compared by its content when somebody asks.
        if e.s != about.len() || e.m.abs_diff(written(&about)) > SAME_TIME {
            return;
        }
        let Ok(line) = self.line(to, &e.h, &e.r) else {
            return;
        };
        let mut lines = vec![line];
        if moved {
            lines.push(Line {
                p: e.p,
                h: e.h,
                drop: true,
                ..Line::default()
            });
        }
        if let Err(e) = self.add(&lines) {
            tracing::warn!("the record of {}: {e}", to.display());
        }
    }

    /// Takes the manifest file beside `output` into the records, and reads it back. An error says why it must stay: it is
    /// no manifest of Graft's, or not about this file.
    pub fn adopt(&self, output: &Path) -> Result<(), String> {
        let text = fs::read_to_string(sidecar_path(output)).map_err(|e| e.to_string())?;
        let about: RunManifest =
            serde_json::from_str(&text).map_err(|_| "it is no details file of Graft's")?;
        if about.format != MANIFEST_FORMAT {
            return Err("it is no details file of Graft's".into());
        }
        let sha = fs_util::sha256_file(output, None).map_err(|e| e.to_string())?;
        let name = output.file_name().map(|n| n.to_string_lossy().into_owned());
        let outputs = &about.outputs;
        let same = outputs.iter().any(|o| o.sha256 == sha)
            || outputs
                .iter()
                .any(|o| o.sha256.is_empty() && Some(&o.file) == name.as_ref());
        if !same {
            return Err("the output was changed after it was saved".into());
        }
        let run = match unpack(&self.packed(&about.job)) {
            Ok(kept) if plain_name(&about.job) && kept == text => about.job.clone(),
            _ => format!("x{}", &blake3::hash(text.as_bytes()).to_hex()[..32]),
        };
        let fail = |e: io::Error| e.to_string();
        if !self.packed(&run).exists() {
            self.pack(&run, &text).map_err(fail)?;
        }
        self.add(&[self.line(output, &sha, &run).map_err(fail)?])
            .map_err(fail)?;
        match self.text_of(output, u64::MAX) {
            Some(kept) if kept == text => Ok(()),
            _ => Err("Graft's record of it does not read back the same".into()),
        }
    }

    /// Forgets files that are gone for good, and the runs none of whose files is left. What lies on a disk that is not
    /// connected stays.
    pub fn sweep(&self) -> io::Result<Swept> {
        self.sweep_at(now())
    }

    fn sweep_at(&self, now: u64) -> io::Result<Swept> {
        let all: Vec<(Line, bool)> = {
            let book = self.book();
            let here = |e: &Line| book.at(&e.p).is_some_and(|o| o.h == e.h);
            book.live().map(|e| (e.clone(), here(e))).collect()
        };
        let mut lines = Vec::new();
        let mut done = Swept::default();
        for (e, here) in all {
            let gone = !here || deleted(&e, &self.dir);
            let told = |gone, drop| Line {
                p: e.p.clone(),
                h: e.h.clone(),
                gone,
                drop,
                ..Line::default()
            };
            match (gone, e.gone) {
                (true, None) => lines.push(told(Some(now), false)),
                (true, Some(since)) if since + GONE_FOR.as_secs() < now => {
                    done.files += 1;
                    lines.push(told(None, true));
                }
                (false, Some(_)) => lines.push(told(Some(0), false)),
                _ => {}
            }
        }
        self.add(&lines)?;
        let _one = self.writing()?;
        let mut book = self.book();
        let used: HashSet<String> = book.live().map(|e| format!("{}.json.gz", e.r)).collect();
        for e in fs::read_dir(self.dir.join(RUNS))
            .into_iter()
            .flatten()
            .flatten()
        {
            let old = e
                .metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|t| secs(t) + UNUSED_FOR.as_secs() < now);
            if old
                && !used.contains(&*e.file_name().to_string_lossy())
                && fs_util::remove_file(&e.path()).is_ok()
            {
                done.runs += 1;
            }
        }
        if book.lines > 2 * book.live().count() + 1000 {
            self.rewrite(&mut book)?;
        }
        Ok(done)
    }

    /// One line per file again. Under the lock.
    fn rewrite(&self, book: &mut Book) -> io::Result<()> {
        let mut text = Self::head();
        // In the order they came: of two files that had one name the later one has it.
        for e in book.live() {
            text += &serde_json::to_string(e)?;
            text.push('\n');
        }
        fs_util::write_atomic(&self.index(), text.as_bytes())?;
        self.refresh(book)
    }
}

/// A job id as Graft makes them: it names a file here.
fn plain_name(run: &str) -> bool {
    !run.is_empty() && run.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Whether the file is gone although its disk is there.
fn deleted(e: &Line, own: &Path) -> bool {
    let path = Path::new(&e.p);
    match path.symlink_metadata() {
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        _ => return false,
    }
    let on = PathBuf::from(&e.on);
    if e.on.is_empty() || !disk::connected(&on) {
        return false;
    }
    // With its folder gone as well it may be another disk in the same place; Graft's own is always the right one.
    path.parent().is_some_and(Path::is_dir)
        || (disk::mount(path).as_ref() == Some(&on) && disk::mount(&own.join(RUNS)) == Some(on))
}

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;
