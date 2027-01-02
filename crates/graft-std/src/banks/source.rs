//! Where banks come from, with the limits and path rules that keep a document from reading what it
//! should not: bank names are relative paths without `..` or hidden parts, files must stay inside
//! their folder after symlinks are resolved, and a file is read only up to [`MAX_BANK_BYTES`].

use super::parse_bank;
use crate::NodeError;
use graft_graph::Bank;
use graft_types::{FileRef, Reach, Sha256};
use sha2::Digest;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Component, Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

/// Largest bank file that is read.
pub(crate) const MAX_BANK_BYTES: u64 = 8 * 1024 * 1024;

type Entries = Arc<Vec<String>>;

enum DocBank {
    Embedded(Entries),
    File {
        name: String,
        sha256: Option<Sha256>,
    },
}

/// The banks one compile or run can see. Parsed files are kept until their size or modification time
/// changes, so one source can serve many compiles.
pub struct BankSource {
    document: BTreeMap<String, DocBank>,
    dirs: Vec<PathBuf>,
    input_dir: Option<PathBuf>,
    /// The files a workflow that came from elsewhere may read.
    reach: Option<Arc<Reach>>,
    cache: Mutex<HashMap<PathBuf, ((u64, Option<SystemTime>), Entries)>>,
    warnings: Mutex<Vec<String>>,
}

fn invalid(msg: String) -> NodeError {
    NodeError::Invalid(msg)
}

/// A name that stays inside its folder: relative, no `..`, no hidden parts.
fn safe_relative(name: &str) -> bool {
    !name.is_empty()
        && Path::new(name)
            .components()
            .all(|c| matches!(c, Component::Normal(p) if !p.to_string_lossy().starts_with('.')))
}

impl BankSource {
    /// Banks from `dirs` (the configured wildcard folders, first match wins).
    pub fn new(dirs: Vec<PathBuf>) -> Self {
        Self {
            document: BTreeMap::new(),
            dirs,
            input_dir: None,
            reach: None,
            cache: Mutex::default(),
            warnings: Mutex::default(),
        }
    }

    /// No folders and no document banks.
    pub fn empty() -> Self {
        Self::new(Vec::new())
    }

    /// Adds the document's `banks` section; its names win over folder files.
    pub fn with_document(mut self, banks: &BTreeMap<String, Bank>) -> Self {
        self.document = banks
            .iter()
            .map(|(name, b)| {
                let bank = match b {
                    Bank::Embedded { entries, .. } => DocBank::Embedded(Arc::new(entries.clone())),
                    Bank::Ref { name, sha256, .. } => DocBank::File {
                        name: name.clone(),
                        sha256: sha256.clone(),
                    },
                };
                (name.clone(), bank)
            })
            .collect();
        self
    }

    /// The folder relative `File` paths (`RandomChoice.bank_file`) resolve against.
    pub fn with_input_dir(mut self, dir: PathBuf) -> Self {
        self.input_dir = Some(dir);
        self
    }

    /// For a workflow that came from elsewhere: no other input file is read.
    pub fn reading(mut self, reach: Option<Arc<Reach>>) -> Self {
        self.reach = reach;
        self
    }

    /// Entries of the bank `name` (`__name__`; `/` selects a subfolder): the document first, then
    /// `<folder>/<name>.txt`. `None` when no source has it.
    pub fn lookup(&self, name: &str) -> Result<Option<Entries>, NodeError> {
        match self.document.get(name) {
            Some(DocBank::Embedded(entries)) => return Ok(Some(entries.clone())),
            Some(DocBank::File { name: file, sha256 }) => {
                return self.document_file(name, file, sha256.as_ref()).map(Some);
            }
            None => {}
        }
        if !safe_relative(name) {
            return Err(invalid(format!("{name:?} is not a valid bank name")));
        }
        for dir in &self.dirs {
            if let Some((entries, _)) = self.read_in(dir, &format!("{name}.txt"))? {
                return Ok(Some(entries));
            }
        }
        Ok(None)
    }

    /// Entries of an input file (`RandomChoice.bank_file`): relative to the input folder, absolute as given.
    pub(crate) fn file_entries(&self, f: &FileRef) -> Result<Entries, NodeError> {
        let path = Path::new(&f.path);
        let whole = f.resolve_in(self.input_dir.as_deref().unwrap_or(Path::new("")));
        if let Some(reach) = self.reach.as_ref().filter(|r| !r.allows(&whole)) {
            let why = reach.why_not(&whole);
            return Err(invalid(format!("bank file {} {why}", f.path)));
        }
        let found = if path.is_absolute() {
            self.read_path(path, None, &f.path)?
        } else {
            let dir = self.input_dir.as_deref().ok_or_else(|| {
                invalid(format!(
                    "{} is relative but there is no input folder",
                    f.path
                ))
            })?;
            let rel = FileRef::portable_path(&f.path);
            if !safe_relative(&rel) {
                return Err(invalid(format!("{:?} leaves the input folder", f.path)));
            }
            self.read_in(dir, &rel)?
        };
        found
            .map(|(e, _)| e)
            .ok_or_else(|| invalid(format!("bank file {} does not exist", f.path)))
    }

    /// Problems that do not stop a run (a referenced bank file whose hash differs), once each.
    pub fn take_warnings(&self) -> Vec<String> {
        std::mem::take(&mut *self.warnings.lock().expect("warnings lock"))
    }

    fn document_file(
        &self,
        bank: &str,
        file: &str,
        sha256: Option<&Sha256>,
    ) -> Result<Entries, NodeError> {
        if !safe_relative(file) {
            return Err(invalid(format!(
                "bank {bank} names {file:?}, which is not a plain file name"
            )));
        }
        for dir in &self.dirs {
            if let Some((entries, content)) = self.read_in(dir, file)? {
                if let Some(want) = sha256 {
                    let have = format!("{:x}", sha2::Sha256::digest(&content));
                    if have != want.as_str() {
                        let mut w = self.warnings.lock().expect("warnings lock");
                        let msg = format!(
                            "bank {bank}: {file} differs from the file the document was saved with"
                        );
                        if !w.contains(&msg) {
                            w.push(msg);
                        }
                    }
                }
                return Ok(entries);
            }
        }
        Err(invalid(format!(
            "bank {bank}: file {file} is not in the wildcard folders"
        )))
    }

    /// `rel` inside `root`, refused when symlinks lead out of it.
    fn read_in(&self, root: &Path, rel: &str) -> Result<Option<(Entries, Vec<u8>)>, NodeError> {
        self.read_path(&root.join(rel), Some(root), rel)
    }

    /// `label` names the file in errors (never its folder).
    fn read_path(
        &self,
        path: &Path,
        root: Option<&Path>,
        label: &str,
    ) -> Result<Option<(Entries, Vec<u8>)>, NodeError> {
        let meta = match std::fs::metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        if let Some(root) = root {
            let real = path.canonicalize()?;
            if !real.starts_with(root.canonicalize()?) {
                return Err(invalid(format!("{label} leaves its folder")));
            }
        }
        if !meta.is_file() || meta.len() > MAX_BANK_BYTES {
            return Err(invalid(format!(
                "{label} is not a bank file of at most {} MiB",
                MAX_BANK_BYTES >> 20
            )));
        }
        let stamp = (meta.len(), meta.modified().ok());
        let bytes = std::fs::read(path)?;
        let mut cache = self.cache.lock().expect("bank cache lock");
        if let Some((s, entries)) = cache.get(path)
            && *s == stamp
        {
            return Ok(Some((entries.clone(), bytes)));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| invalid(format!("{label} is not UTF-8 text")))?;
        let entries = Arc::new(parse_bank(text));
        cache.insert(path.to_owned(), (stamp, entries.clone()));
        Ok(Some((entries, bytes)))
    }
}
