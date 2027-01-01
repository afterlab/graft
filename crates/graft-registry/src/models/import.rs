//! Putting one file of the user's into a model folder: told apart from every other file while that goes on, never over
//! another file, and whole or not at all.

use super::hash::Go;
use graft_types::{Sha256, fs_util};
use serde::{Deserialize, Serialize};
use sha2::Digest;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

/// Which file it is and how it looked: another file in its place, or one that was written to, has another stamp.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStamp {
    pub size: u64,
    /// Nanoseconds since 1970.
    mtime_ns: u64,
    /// The drive, and the file on it.
    id: (u64, u64),
}

impl FileStamp {
    /// Of the regular file at `path`, which is opened on Windows only, and not for reading. `None` for anything else.
    pub fn of(path: &Path) -> Option<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // No access at all: enough to ask what it is.
            let file = OpenOptions::new().access_mode(0).open(path).ok()?;
            Self::of_open(&file)
        }
        #[cfg(not(windows))]
        Self::from(&fs::metadata(path).ok()?, None)
    }

    fn of_open(file: &File) -> Option<Self> {
        #[cfg(windows)]
        let id = Some(windows::id(file)?);
        #[cfg(not(windows))]
        let id = None;
        Self::from(&file.metadata().ok()?, id)
    }

    fn from(meta: &fs::Metadata, id: Option<(u64, u64)>) -> Option<Self> {
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            id.or(Some((meta.dev(), meta.ino())))
        };
        meta.is_file().then_some(Self {
            size: meta.len(),
            mtime_ns: super::walk::mtime_ns(meta) as u64,
            id: id.unwrap_or_default(),
        })
    }
}

/// Why a file was not brought in. What was there before is there as it was.
#[derive(Debug)]
pub enum ImportError {
    /// The file is not the one it was: gone, another one, or written to.
    Changed,
    /// Another file has the name by now.
    Taken,
    /// The same content is here already.
    Same(Sha256),
    Stopped,
    DiskFull,
    Io(io::Error),
}

impl From<io::Error> for ImportError {
    fn from(e: io::Error) -> Self {
        match e.kind() {
            io::ErrorKind::AlreadyExists => Self::Taken,
            io::ErrorKind::Interrupted => Self::Stopped,
            io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => Self::DiskFull,
            _ => Self::Io(e),
        }
    }
}

/// Goes with the value unless it was put in place.
struct Part<'a>(&'a Path);

impl Drop for Part<'_> {
    fn drop(&mut self) {
        let _ = fs_util::remove_file(self.0);
    }
}

/// A copy of `from`.
pub struct Import<'a> {
    /// Links followed.
    pub from: &'a Path,
    pub stamp: &'a FileStamp,
    /// Beside `to`, hidden from a scan. What an earlier try left there goes.
    pub part: &'a Path,
    pub to: &'a Path,
    /// Read what was written once more and compare: the source is to be removed after this.
    pub check: bool,
}

impl Import<'_> {
    /// Copies the file and gives its hash. `known`: whether that content is here already, which ends it.
    pub fn copy(&self, known: &dyn Fn(&Sha256) -> bool, go: Go) -> Result<Sha256, ImportError> {
        let mut source = open_same(self.from, self.stamp)?;
        let _ = fs_util::remove_file(self.part);
        let mut file = match File::create_new(self.part) {
            // Not the name of the model.
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(ImportError::Io(io::Error::other(e.to_string())));
            }
            other => other?,
        };
        let part = Part(self.part);
        let (hash, size) = copy_hashed(&mut source, &mut file, go)?;
        file.sync_all()?;
        drop(file);
        let same = |s: Option<FileStamp>| s.as_ref() == Some(self.stamp);
        if size != self.stamp.size
            || !same(FileStamp::of_open(&source))
            || !same(FileStamp::of(self.from))
        {
            return Err(ImportError::Changed);
        }
        drop(source);
        if known(&hash) {
            return Err(ImportError::Same(hash));
        }
        if self.check && super::hash::hash_file_while(self.part, go)? != hash {
            let e = "what was written is not what was read: the drive may be failing";
            return Err(ImportError::Io(io::Error::other(e)));
        }
        put_new(self.part, self.to)?;
        // The part has become the model.
        std::mem::forget(part);
        Ok(hash)
    }
}

/// Moves the file on its own drive. `Io` with `CrossesDevices` when `to` is on another one.
pub fn move_file(from: &Path, stamp: &FileStamp, to: &Path) -> Result<(), ImportError> {
    drop(open_same(from, stamp)?);
    put_new(from, to)?;
    if FileStamp::of(to).as_ref() == Some(stamp) {
        return Ok(());
    }
    // Another file was put there between the look and the move: it goes back.
    put_new(to, from)?;
    Err(ImportError::Changed)
}

/// Removes the source of a copy that is in place, if it is still the file that was copied.
pub fn remove_source(from: &Path, stamp: &FileStamp) -> Result<(), ImportError> {
    if FileStamp::of(from).as_ref() != Some(stamp) {
        return Err(ImportError::Changed);
    }
    Ok(fs_util::remove_file(from)?)
}

/// A link at `to`. Windows makes a second name of the same file where it does not allow a symbolic link, which works on
/// one drive only. Never a copy.
pub fn link_file(from: &Path, stamp: &FileStamp, to: &Path) -> Result<(), ImportError> {
    if FileStamp::of(from).as_ref() != Some(stamp) {
        return Err(ImportError::Changed);
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(from, to)?;
    #[cfg(windows)]
    {
        const ERROR_PRIVILEGE_NOT_HELD: i32 = 1314;
        match std::os::windows::fs::symlink_file(from, to) {
            Err(e) if e.raw_os_error() == Some(ERROR_PRIVILEGE_NOT_HELD) => {
                fs::hard_link(from, to)?;
            }
            other => other?,
        }
    }
    Ok(())
}

/// Opens the file for reading if it is the one that was looked at.
fn open_same(path: &Path, stamp: &FileStamp) -> Result<File, ImportError> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // No link and no pipe that came there since is followed or waited for.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = match fs_util::retry_busy(|| options.open(path)) {
        Err(_) if FileStamp::of(path).as_ref() != Some(stamp) => return Err(ImportError::Changed),
        other => other?,
    };
    match FileStamp::of_open(&file).as_ref() == Some(stamp) {
        true => Ok(file),
        false => Err(ImportError::Changed),
    }
}

/// Copies to the end and hashes on the way. `go` is asked before each piece, with the bytes of the one before.
fn copy_hashed(from: &mut dyn Read, to: &mut dyn Write, go: Go) -> io::Result<(Sha256, u64)> {
    let mut hasher = sha2::Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    let (mut last, mut size) = (0, 0);
    loop {
        if !go(last) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
        }
        let n = match from.read(&mut buf) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                last = 0;
                continue;
            }
            other => other?,
        };
        if n == 0 {
            to.flush()?;
            return Ok((Sha256::new(fs_util::hex(&hasher.finalize())), size));
        }
        to.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        last = n as u64;
        size += last;
    }
}

/// Renames, and fails with `AlreadyExists` when there is something at `to`, whoever put it there and when.
fn put_new(from: &Path, to: &Path) -> io::Result<()> {
    #[cfg(windows)]
    return fs_util::retry_busy(|| windows::move_new(from, to));
    #[cfg(target_os = "linux")]
    match linux_move_new(from, to) {
        // The file system cannot (some network and FUSE ones).
        Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOSYS)) => {}
        other => return other,
    }
    #[cfg(not(windows))]
    put_new_by_name(from, to)
}

#[cfg(target_os = "linux")]
fn linux_move_new(from: &Path, to: &Path) -> io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let c = |p: &Path| CString::new(p.as_os_str().as_bytes()).map_err(io::Error::other);
    let (from, to) = (c(from)?, c(to)?);
    // SAFETY: two NUL-terminated paths that live until the call returns.
    let failed = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    match failed {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// The same where the system has no such rename: a second name, then the first one goes. Where files have one name only
/// the new name is claimed by an empty file, which the rename replaces.
#[cfg(not(windows))]
fn put_new_by_name(from: &Path, to: &Path) -> io::Result<()> {
    match fs::hard_link(from, to) {
        Ok(()) => fs::remove_file(from).inspect_err(|_| drop(fs::remove_file(to))),
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::AlreadyExists | io::ErrorKind::CrossesDevices
            ) =>
        {
            Err(e)
        }
        Err(_) => {
            drop(File::create_new(to)?);
            fs::rename(from, to).inspect_err(|_| drop(fs::remove_file(to)))
        }
    }
}

#[cfg(windows)]
mod windows {
    use std::{
        fs::File,
        io,
        os::windows::{ffi::OsStrExt, io::AsRawHandle},
        path::Path,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };

    pub fn id(file: &File) -> Option<(u64, u64)> {
        // SAFETY: an open handle and an out-parameter of the right size.
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
            return None;
        }
        let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
        Some((info.dwVolumeSerialNumber.into(), index))
    }

    /// Without the flag that replaces, and without the one that copies to another drive.
    pub fn move_new(from: &Path, to: &Path) -> io::Result<()> {
        let wide = |p: &Path| -> Vec<u16> {
            p.as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect()
        };
        let (from, to) = (wide(from), wide(to));
        // SAFETY: two NUL-terminated paths that live until the call returns.
        match unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } {
            0 => Err(io::Error::last_os_error()),
            _ => Ok(()),
        }
    }
}

/// Whether a text is one part of a path that every system takes as it stands and a scan of the folder sees.
pub fn is_safe_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default().trim_end();
    let stem = stem.to_ascii_uppercase();
    let numbered = |n: &str| {
        let rest = stem.strip_prefix(n).unwrap_or_default();
        let mut c = rest.chars();
        matches!(
            (c.next(), c.next()),
            (Some('0'..='9' | '¹' | '²' | '³'), None)
        )
    };
    let device = matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    );
    !name.is_empty()
        && name.len() <= 200
        && !name.starts_with(['.', ' '])
        && !name.ends_with(['.', ' '])
        && !name
            .chars()
            .any(|c| c.is_control() || r#"/\<>:"|?*"#.contains(c))
        && !device
        && !numbered("COM")
        && !numbered("LPT")
}

/// A name near `name` that nothing in `dir` has: `flux-2.safetensors`.
pub fn free_name(dir: &Path, name: &str) -> String {
    let (stem, ext) = name.rsplit_once('.').unwrap_or((name, ""));
    (2..)
        .map(|n| match ext {
            "" => format!("{stem}-{n}"),
            _ => format!("{stem}-{n}.{ext}"),
        })
        .find(|n| !is_taken(&dir.join(n)))
        .expect("a number is free")
}

/// Whether there is anything at `path`, a link that leads nowhere too.
pub fn is_taken(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

/// Whether this user may make files in `dir`, or in the folder it would be made in. Asks, and writes nothing.
pub fn can_write(dir: &Path) -> bool {
    let Some(there) = dir.ancestors().find(|d| d.exists()) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let Ok(c) = std::ffi::CString::new(there.as_os_str().as_bytes()) else {
            return false;
        };
        // SAFETY: a NUL-terminated path that lives until the call returns.
        there.is_dir() && unsafe { libc::access(c.as_ptr(), libc::W_OK | libc::X_OK) } == 0
    }
    // Windows tells only by trying.
    #[cfg(not(unix))]
    there.is_dir()
}

/// Where the part of an import lies until it is whole.
pub fn part_path(to: &Path, id: &str) -> PathBuf {
    to.with_file_name(format!(".graft-import-{id}.part"))
}

#[cfg(test)]
#[path = "import_tests.rs"]
mod tests;
