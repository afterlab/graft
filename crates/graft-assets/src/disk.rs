//! Files of the library: where they are, how one is written so that a crash or a full disk leaves nothing half, and the
//! one place that deletes. Everything here stays inside the assets folder; a file of the user is only ever read.

use crate::{Result, ops::is_sha};
use graft_types::{
    AssetError, AssetFile, AssetId, Sha256,
    fs_util::{self, hex},
};
use sha2::{Digest, Sha256 as Hasher};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::SystemTime,
};

/// Start of the name of a file that is still being written.
const PART: &str = ".part-";

pub(crate) fn io_error(what: &Path, e: &io::Error) -> AssetError {
    AssetError::Io {
        message: format!("{}: {e}", what.display()),
    }
}

/// The folders of a library.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub root: PathBuf,
}

impl Layout {
    pub fn items(&self) -> PathBuf {
        self.root.join("items")
    }
    pub fn deleted(&self) -> PathBuf {
        self.root.join("deleted")
    }
    pub fn before(&self) -> PathBuf {
        self.root.join("before")
    }
    pub fn files(&self) -> PathBuf {
        self.root.join("files")
    }
    pub fn lock(&self) -> PathBuf {
        self.root.join("lock")
    }

    /// The copy of a file: `files/<first 16 hex digits>/<name>`, as `inputs/` beside a workflow.
    pub fn copy(&self, sha: &Sha256, name: &str) -> PathBuf {
        self.files().join(&sha.as_str()[..16]).join(name)
    }

    /// Where a file of an asset is: the copy, or the user's own.
    pub fn path_of(&self, f: &AssetFile) -> PathBuf {
        match &f.link {
            Some(link) => link.path.clone(),
            None => self.copy(&f.sha256, &f.name),
        }
    }
}

/// The last part of a path written on any system, as a file name that works on all of them.
pub(crate) fn safe_name(path: &str) -> String {
    let last = path.rsplit(['/', '\\']).next().unwrap_or_default();
    let clean = |c: char| {
        if c.is_control() || r#"<>:"|?*"#.contains(c) {
            '_'
        } else {
            c
        }
    };
    let name: String = last.chars().map(clean).collect();
    let name = name
        .trim_start_matches(['.', ' '])
        .trim_end_matches(['.', ' ']);
    let (stem, ext) = match name.rfind('.') {
        Some(at) if name.len() - at <= 16 => name.split_at(at),
        _ => (name, ""),
    };
    // File systems allow 255 bytes; Windows allows 260 characters for the whole path.
    let mut short = String::new();
    for c in stem.chars().take(80) {
        if short.len() + c.len_utf8() > 180 {
            break;
        }
        short.push(c);
    }
    let stem = short.trim_end_matches(['.', ' ']);
    let base = stem.split('.').next().unwrap_or_default().trim_end();
    let device = |names: &[&str]| names.iter().any(|n| base.eq_ignore_ascii_case(n));
    let numbered = |n: &str| {
        base.get(..3).is_some_and(|b| b.eq_ignore_ascii_case(n))
            && matches!(
                &base[3..],
                "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
    };
    if stem.is_empty() {
        format!("file{ext}")
    } else if device(&["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"])
        || numbered("COM")
        || numbered("LPT")
    {
        format!("_{stem}{ext}")
    } else {
        format!("{stem}{ext}")
    }
}

/// A folder's entries are on the disk once it is synced; Windows does this by itself.
fn sync_folder(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

/// Writes a file whole or not at all, and has it on the disk when it returns.
pub(crate) fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    fs_util::write_atomic(path, bytes)?;
    sync_folder(path.parent().unwrap_or(path))
}

/// A file that is being written into the library; it goes with the value unless it was kept.
pub(crate) struct Part {
    path: PathBuf,
    kept: bool,
}

impl Drop for Part {
    fn drop(&mut self) {
        if !self.kept {
            let _ = fs_util::remove_file(&self.path);
        }
    }
}

/// What was copied: its hash and size, and the file until it has its place.
pub(crate) struct Copied {
    part: Part,
    pub sha256: Sha256,
    pub bytes: u64,
}

impl Copied {
    pub fn path(&self) -> &Path {
        &self.part.path
    }

    /// Gives it its place. True: the library did not have it (or only a damaged copy).
    pub fn keep(mut self, layout: &Layout, name: &str) -> io::Result<bool> {
        let to = layout.copy(&self.sha256, name);
        if fs_util::sha256_file(&to, None).is_ok_and(|s| s == self.sha256.as_str()) {
            return Ok(false);
        }
        let dir = to.parent().expect("a folder of its own");
        fs::create_dir_all(dir)?;
        fs_util::rename(&self.part.path, &to)?;
        self.part.kept = true;
        sync_folder(dir)?;
        sync_folder(&layout.files())?;
        Ok(true)
    }
}

/// Copies what `from` gives into the library, at most `limit` bytes of it.
pub(crate) fn copy_in(layout: &Layout, from: &mut dyn Read, limit: u64) -> io::Result<Copied> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = layout.files();
    fs::create_dir_all(&dir)?;
    let part = Part {
        path: dir.join(format!(
            "{PART}{}-{}",
            uuid::Uuid::now_v7().simple(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        )),
        kept: false,
    };
    let mut to = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part.path)?;
    let (mut hasher, mut bytes, mut buf) = (Hasher::new(), 0u64, vec![0u8; 1 << 20]);
    loop {
        let n = match from.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        bytes += n as u64;
        if bytes > limit {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "it is larger than it says",
            ));
        }
        hasher.update(&buf[..n]);
        to.write_all(&buf[..n])?;
    }
    to.sync_all()?;
    Ok(Copied {
        part,
        sha256: Sha256::new(hex(&hasher.finalize())),
        bytes,
    })
}

/// Opens a file of the user to read it. Only a plain file: a pipe would never end.
pub(crate) fn open_source(path: &Path) -> Result<(File, fs::Metadata)> {
    let bad = |message: String| AssetError::BadFile {
        path: path.to_owned(),
        message,
    };
    let shown = path.display();
    let meta = fs::metadata(path).map_err(|e| bad(format!("{shown}: {e}")))?;
    if !meta.is_file() {
        return Err(bad(format!("{shown} is not a file")));
    }
    let file = File::open(path).map_err(|e| bad(format!("{shown}: {e}")))?;
    let meta = file.metadata().map_err(|e| bad(format!("{shown}: {e}")))?;
    Ok((file, meta))
}

/// Seconds since 1970 with nine decimals, as an item keeps the time of a linked file.
pub(crate) fn mtime(meta: &fs::Metadata) -> String {
    let since = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .unwrap_or_default();
    format!("{}.{:09}", since.as_secs(), since.subsec_nanos())
}

/// Makes the folders of a library that are not there, for good.
pub(crate) fn make_folders(layout: &Layout) -> io::Result<()> {
    let dirs = [
        layout.items(),
        layout.deleted(),
        layout.before(),
        layout.files(),
    ];
    if dirs.iter().all(|d| d.is_dir()) {
        return Ok(());
    }
    for d in dirs {
        fs::create_dir_all(d)?;
    }
    sync_folder(&layout.root)
}

/// The lock of the library, held by one writer of all processes; the system lets go of it when a process ends.
pub(crate) struct Lock {
    _file: File,
}

pub(crate) fn lock(layout: &Layout) -> io::Result<Lock> {
    fs::create_dir_all(&layout.root)?;
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(layout.lock())?;
    file.lock()?;
    Ok(Lock { _file: file })
}

/// Deletes one file of the library, given by the parts of its path below the root. Nothing else in this crate deletes
/// there. A folder on the way that is a link leads out of the library: nothing is deleted then.
pub(crate) fn remove(layout: &Layout, parts: &[&str]) -> io::Result<()> {
    let mut path = layout.root.clone();
    for (i, part) in parts.iter().enumerate() {
        let plain =
            !part.is_empty() && !part.contains(['/', '\\', ':']) && !matches!(*part, "." | "..");
        if !plain {
            return Err(io::Error::other(format!(
                "{part:?} is not a file of the library"
            )));
        }
        path.push(part);
        let kind = match fs::symlink_metadata(&path) {
            Ok(meta) => meta.file_type(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        let last = i + 1 == parts.len();
        if (last && kind.is_dir()) || (!last && !kind.is_dir()) {
            return Err(io::Error::other(format!(
                "{} is not as expected",
                path.display()
            )));
        }
    }
    fs_util::remove_file(&path)
}

/// Removes a folder of the library when it is empty.
pub(crate) fn remove_empty(layout: &Layout, parts: &[&str]) {
    let path = parts.iter().fold(layout.root.clone(), |p, s| p.join(s));
    if fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
        let _ = fs::remove_dir(path);
    }
}

/// The names in a folder of the library. A folder that is not there is empty; one that cannot be read is an error.
pub(crate) fn names(dir: &Path) -> io::Result<Vec<String>> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut out = Vec::new();
    for e in entries {
        // A name that is no Unicode is not one Graft gave.
        if let Ok(name) = e?.file_name().into_string() {
            out.push(name);
        }
    }
    Ok(out)
}

/// `as_….json`: the id.
pub(crate) fn item_id(name: &str) -> Option<AssetId> {
    name.strip_suffix(".json")
        .filter(|id| AssetId::is_valid(id))
        .map(AssetId::new)
}

pub(crate) fn is_part(name: &str) -> bool {
    name.starts_with(PART)
}

pub(crate) fn is_copy_folder(name: &str) -> bool {
    name.len() == 16 && is_sha(&name.repeat(4))
}
