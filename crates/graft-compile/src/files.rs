//! Input files (`File` constants) enter cache keys with their content hash, so an edited input at the
//! same path never hits a stale entry (`docs/contracts/core-api.md` §6).

use graft_types::{FileRef, NodeSpec, PortName, Reach, Sha256, reach::OUTSIDE};
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::SystemTime,
};

/// Content hashes of the input files a document names: files under one input folder (relative
/// paths) or at absolute paths, hashed when first seen and again whenever their size or modification time changes.
pub struct InputDir {
    root: PathBuf,
    seen: Seen,
    known: Option<KnownHashes>,
    /// What the workflow may read; everything for one made here.
    reach: Option<Arc<Reach>>,
    /// Files of the library of assets, which the workflow names by what they are.
    library: Mutex<BTreeSet<PathBuf>>,
    watch: Arc<OnceLock<Watch>>,
    /// Stands in front of every read of a file for its hash.
    #[cfg(test)]
    reading: Arc<OnceLock<Watch>>,
}

/// Told of each file before the disk is asked about it.
pub type Watch = Box<dyn Fn(&Path) + Send + Sync>;

/// The hash of a file that somebody has already and that never changes, by its path.
pub type KnownHashes = Arc<dyn Fn(&Path) -> Option<Sha256> + Send + Sync>;

/// Hash per file with the size and modification time it was taken at; shared by [`InputDir::at`]. Each file has a lock of
/// its own, held while it is read.
type Seen = Arc<Mutex<HashMap<PathBuf, Arc<Mutex<Option<Hashed>>>>>>;

type Hashed = (u64, Option<SystemTime>, Sha256);

impl InputDir {
    /// `root`: the document's input folder, which relative paths are read from.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            seen: Arc::default(),
            known: None,
            reach: None,
            library: Mutex::default(),
            watch: Arc::default(),
            #[cfg(test)]
            reading: Arc::default(),
        }
    }

    /// For a workflow that came from elsewhere: nothing else is read, and nothing else is looked at on the disk.
    pub fn reading(mut self, reach: Option<Arc<Reach>>) -> Self {
        self.reach = reach;
        self
    }

    /// What the plan may read: that, and the files of assets that were looked up.
    pub(crate) fn reads(&self) -> Option<Arc<Reach>> {
        let library = self.library.lock().unwrap_or_else(|e| e.into_inner());
        let reach = self.reach.as_deref()?.clone();
        Some(Arc::new(reach.with(library.iter().cloned())))
    }

    /// The library of assets has this file: the workflow may read it wherever it is.
    pub(crate) fn of_library(&self, path: &Path) {
        if self.reach.is_some() {
            let mut library = self.library.lock().unwrap_or_else(|e| e.into_inner());
            library.insert(path.to_owned());
        }
    }

    /// Calls `watch` with each file before the disk is asked about it, here and in every [`Self::at`]. The first one stays.
    pub fn watched(&self, watch: Watch) {
        let _ = self.watch.set(watch);
    }

    /// Whether the file is there.
    pub fn is_file(&self, path: &Path) -> bool {
        self.ask(path);
        path.is_file()
    }

    fn ask(&self, path: &Path) {
        if let Some(watch) = self.watch.get() {
            watch(path);
        }
    }

    /// Whether the text at this input names a file or folder the workflow may not read.
    pub(crate) fn refuses(&self, spec: &NodeSpec, port: &PortName, text: &str) -> bool {
        (self.reach.as_ref()).is_some_and(|r| r.refuses(spec, port, text, Some(&self.root)))
    }

    fn outside(&self, path: &Path) -> bool {
        let library = self.library.lock().unwrap_or_else(|e| e.into_inner());
        (self.reach.as_ref()).is_some_and(|r| !library.contains(path) && !r.allows(path))
    }

    /// Files that `known` knows are not read for their hash.
    pub fn with_known(mut self, known: KnownHashes) -> Self {
        self.known = Some(known);
        self
    }

    /// The same hashes for another input folder (a file is hashed once however many compiles read it).
    pub fn at(&self, root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            seen: self.seen.clone(),
            known: self.known.clone(),
            reach: None,
            library: Mutex::default(),
            watch: self.watch.clone(),
            #[cfg(test)]
            reading: self.reading.clone(),
        }
    }

    pub fn path_of(&self, file: &FileRef) -> PathBuf {
        file.resolve_in(&self.root)
    }

    /// The folder a node reads, when `text` names a relative one: inside this input folder, as relative
    /// input files are. `None` for an empty text, a full path or a folder of a Windows computer named on
    /// another system (the node reports that one as missing).
    pub fn folder_of(&self, text: &str) -> Option<PathBuf> {
        if graft_types::folder::resolve(&self.root, text).is_err() {
            return None;
        }
        let dir = graft_types::folder::typed(text)?;
        dir.is_relative().then(|| self.root.join(dir))
    }

    /// The SHA-256 of the file a reference names, or why it cannot be read.
    pub fn hash_of(&self, file: &FileRef) -> Result<Sha256, String> {
        let path = self.path_of(file);
        if self.outside(&path) {
            let why = self.reach.as_ref().map_or(OUTSIDE, |r| r.why_not(&path));
            return Err(format!("it {why}"));
        }
        self.ask(&path);
        let meta = std::fs::metadata(&path).map_err(|e| e.to_string())?;
        if !meta.is_file() {
            return Err("not a file".into());
        }
        if let Some(sha) = self.known.as_ref().and_then(|known| known(&path)) {
            return Ok(sha);
        }
        let stamp = (meta.len(), meta.modified().ok());
        let slot = {
            let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
            seen.entry(path.clone()).or_default().clone()
        };
        let mut seen = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((len, mtime, sha)) = &*seen
            && (*len, *mtime) == stamp
            && stamp.1.is_some()
        {
            return Ok(sha.clone());
        }
        #[cfg(test)]
        if let Some(reading) = self.reading.get() {
            reading(&path);
        }
        let sha = graft_types::fs_util::sha256_file(&path, None)
            .map(Sha256::new)
            .map_err(|e| e.to_string())?;
        *seen = Some((stamp.0, stamp.1, sha.clone()));
        Ok(sha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_whose_hash_is_known_is_not_read() {
        let dir = std::env::temp_dir().join(format!("graft-known-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["known.png", "other.png"] {
            std::fs::write(dir.join(name), "content").unwrap();
        }
        let sha = Sha256::new("ab".repeat(32));
        let known = sha.clone();
        let files = InputDir::new(&dir).with_known(Arc::new(move |p| {
            p.ends_with("known.png").then(|| known.clone())
        }));
        let hash = |files: &InputDir, name: &str| {
            files.hash_of(&serde_json::from_value(serde_json::json!({"path": name})).unwrap())
        };
        assert_eq!(hash(&files, "known.png").unwrap(), sha);
        assert_eq!(hash(&files.at(&dir), "known.png").unwrap(), sha);
        assert_ne!(hash(&files, "other.png").unwrap(), sha);
        // One that is gone is missing, whoever knew it.
        std::fs::remove_file(dir.join("known.png")).unwrap();
        assert!(hash(&files, "known.png").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_large_file_being_read_holds_up_nobody_else() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        };
        let dir = std::env::temp_dir().join(format!("graft-hashing-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["small.png", "large.png"] {
            std::fs::write(dir.join(name), name).unwrap();
        }
        let files = Arc::new(InputDir::new(&dir));
        let file = |name: &str| -> FileRef {
            serde_json::from_value(serde_json::json!({"path": name})).unwrap()
        };
        files.hash_of(&file("small.png")).unwrap();
        let (started, starts) = mpsc::channel();
        let (go, wait) = mpsc::channel::<()>();
        let (wait, reads) = (Mutex::new(wait), Arc::new(AtomicUsize::new(0)));
        let count = reads.clone();
        let _ = files.reading.set(Box::new(move |_| {
            count.fetch_add(1, Ordering::SeqCst);
            started.send(()).unwrap();
            let _ = wait.lock().unwrap().recv();
        }));
        let ask = |name: &'static str| {
            let (files, file) = (files.clone(), file(name));
            let (done, answer) = mpsc::channel();
            std::thread::spawn(move || done.send(files.hash_of(&file).is_ok()));
            answer
        };
        let first = ask("large.png");
        starts.recv().unwrap();
        let soon = std::time::Duration::from_secs(5);
        assert_eq!(
            ask("small.png").recv_timeout(soon),
            Ok(true),
            "the known one"
        );
        let second = ask("large.png");
        // It waits for the first, and does not read.
        assert!(
            starts
                .recv_timeout(std::time::Duration::from_millis(200))
                .is_err()
        );
        drop(go);
        assert!(first.recv_timeout(soon).unwrap() && second.recv_timeout(soon).unwrap());
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
