//! Linux: an AppImage runs from a mount that moves on every start, but a Python environment installs the SDK and the worker
//! from a path that has to stay put. So the Python side and the examples of the package are copied to a folder in
//! `~/.local/share/graft-app` and used from there.
//!
//! Every build has a copy of its own, named after the version and its content, and holds a lock on it for as long as it
//! runs. Another Graft, older or newer, or another build of the same version, never writes into it, and removes only
//! copies nobody holds; what the user saved in one moves out first ([`super::leave_version`]). A Graft up to 0.1.4 held
//! no lock: its copy (the plain version number) stays while a Graft of another package runs.
//!
//! What goes missing in the copy is put back from the package ([`put_back`]).

use super::{FILE_LIST, KEPT, Place, Record, known, moves::Plan, there};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Error, ErrorKind},
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
};

/// In a copy that is complete. Another name than that of the old copies, which every Graft up to 0.1.4 removes.
pub(super) const STAMP: &str = ".graft-copy";
/// The stamp of a copy made by a Graft up to 0.1.4.
const OLD_STAMP: &str = ".bundle";
/// What of the package is copied.
const PARTS: [&str; 2] = ["python", "examples"];
/// A copy that is being made.
const HALF: &str = ".half-";

/// The copy this Graft runs from, and the package it came from.
struct Copy {
    package: PathBuf,
    share: PathBuf,
    folder: PathBuf,
    /// Held until the program ends; none on a disk without locks.
    _held: Option<File>,
}

static OURS: Mutex<Option<Copy>> = Mutex::new(None);

/// Gives this Graft its copy of `package` (the folder of its program) in `share` (`~/.local/share`), made when it is
/// not there, holds it until the program ends and removes the copies nobody uses. The folder it is in.
pub fn hold_copy(package: &Path, share: &Path, version: &str) -> io::Result<PathBuf> {
    let copy = Copy::take(package, share, version, &|| other_graft_runs(package))?;
    let folder = copy.folder.clone();
    *OURS.lock().unwrap_or_else(PoisonError::into_inner) = Some(copy);
    Ok(folder)
}

/// Puts back from the package what is missing in this Graft's copy of its Python side, and with `changed` also the
/// files that are not as Graft ships them (they move to the user's files first). How many files it was. An error when
/// this Graft runs from no copy, or when the disk refuses.
pub fn put_back(changed: bool) -> io::Result<usize> {
    let ours = OURS.lock().unwrap_or_else(PoisonError::into_inner);
    let none = || Error::new(ErrorKind::Unsupported, "this Graft runs from no copy");
    ours.as_ref().ok_or_else(none)?.put_back(changed)
}

/// The folder of this Graft's copy and the one of its package.
pub(crate) fn ours() -> Option<(PathBuf, PathBuf)> {
    let ours = OURS.lock().unwrap_or_else(PoisonError::into_inner);
    ours.as_ref().map(|c| (c.folder.clone(), c.package.clone()))
}

impl Copy {
    fn take(
        package: &Path,
        share: &Path,
        version: &str,
        others: &dyn Fn() -> bool,
    ) -> io::Result<Self> {
        let base = share.join("graft-app");
        std::fs::create_dir_all(&base)?;
        // One Graft at a time makes, takes and removes copies.
        let turn = locked(&base.join("copies.lock"), File::lock)?;
        let name = format!("{version}-{}", print_of(package)?);
        let folder = base.join(&name);
        let held = locked(&lock_of(&folder), File::lock_shared)?;
        let copy = Self {
            package: package.to_path_buf(),
            share: share.to_path_buf(),
            folder,
            _held: held,
        };
        if there(&copy.folder) {
            // Complete once. What went missing since is put back before anything of it is used.
            copy.put_back(false)?;
        } else {
            copy.make(&base, &name)?;
        }
        // Without locks nobody can tell which copies are used.
        if turn.is_some() && copy._held.is_some() {
            copy.clean(&base, others);
        }
        Ok(copy)
    }

    fn make(&self, base: &Path, name: &str) -> io::Result<()> {
        let half = base.join(format!("{HALF}{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&half);
        let made = files_of(&self.package)
            .and_then(|files| {
                let put = |rel: &PathBuf| copy_file(&self.package.join(rel), &half.join(rel));
                files.iter().try_for_each(put)
            })
            .and_then(|()| std::fs::write(half.join(STAMP), name))
            .and_then(|()| std::fs::rename(&half, &self.folder));
        if made.is_err() {
            let _ = std::fs::remove_dir_all(&half);
        }
        made
    }

    /// Removes the copies nobody uses.
    fn clean(&self, base: &Path, others: &dyn Fn() -> bool) {
        let mut old = Vec::new();
        for entry in std::fs::read_dir(base).into_iter().flatten().flatten() {
            let dir = entry.path();
            if dir == self.folder {
                continue;
            }
            // Whatever else is in here is not Graft's.
            if dir.join(STAMP).is_file() {
                let lock = lock_of(&dir);
                let free = File::create(&lock).is_ok_and(|file| {
                    file.try_lock().is_ok() && super::leave_version(&dir, &self.share)
                });
                if free {
                    let _ = std::fs::remove_file(&lock);
                }
            } else if entry.file_name().to_string_lossy().starts_with(HALF) {
                // Cut off: nobody else makes one now.
                let _ = std::fs::remove_dir_all(&dir);
            } else if dir.join(OLD_STAMP).is_file() {
                old.push(dir);
            }
        }
        if !old.is_empty() && !others() {
            for dir in old {
                super::leave_version(&dir, &self.share);
            }
        }
    }

    fn put_back(&self, changed: bool) -> io::Result<usize> {
        let mut missing = Vec::new();
        let mut edited = Vec::new();
        for rel in files_of(&self.package)? {
            let (ours, here) = (self.package.join(&rel), self.folder.join(&rel));
            if !there(&here) {
                missing.push(rel);
            } else if changed && !same(&ours, &here)? {
                edited.push(rel);
            }
        }
        self.keep(&edited)?;
        for rel in missing.iter().chain(&edited) {
            copy_file(&self.package.join(rel), &self.folder.join(rel))?;
        }
        let count = missing.len() + edited.len();
        if count > 0 {
            let name = self.folder.file_name().unwrap_or_default();
            std::fs::write(self.folder.join(STAMP), name.as_encoded_bytes())?;
            tracing::warn!(
                target: "graft",
                "{count} of Graft's own files were missing or changed in {}: they are as shipped again",
                self.folder.display()
            );
        }
        Ok(count)
    }

    /// Files of Graft with another content may be the user's work: they move to their files, as before an update.
    fn keep(&self, edited: &[PathBuf]) -> io::Result<()> {
        if edited.is_empty() {
            return Ok(());
        }
        let place = Place::of_versions(&self.share);
        let _lock = place.lock();
        let kept = place.home.join(KEPT);
        let mut plan = Plan::default();
        for rel in edited {
            let from = self.folder.join(rel);
            // A file that was cut to nothing is nobody's work.
            if from.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
                plan.add_edited(from.clone(), from, kept.join(rel), true)?;
            }
        }
        let mut record = Record::read(&place.state);
        record.todo.extend(plan.steps);
        record.go_on();
        record.write(&place.state)
    }
}

/// The lock of a copy, beside it: in it, it would be one more file to tell from the user's.
fn lock_of(folder: &Path) -> PathBuf {
    let mut name = folder.file_name().unwrap_or_default().to_os_string();
    name.push(".lock");
    folder.with_file_name(name)
}

/// The file, locked; none on a disk that knows no locks.
fn locked(path: &Path, lock: impl Fn(&File) -> io::Result<()>) -> io::Result<Option<File>> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)?;
    match lock(&file) {
        Ok(()) => Ok(Some(file)),
        Err(e) if e.kind() == ErrorKind::Unsupported => Ok(None),
        Err(e) => Err(e),
    }
}

/// The files of the package that are copied, as paths in it.
fn files_of(package: &Path) -> io::Result<Vec<PathBuf>> {
    fn walk(package: &Path, dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
        for entry in std::fs::read_dir(package.join(dir))? {
            let entry = entry?;
            let rel = dir.join(entry.file_name());
            if entry.metadata()?.is_dir() {
                walk(package, &rel, out)?;
            } else {
                out.push(rel);
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for part in PARTS.iter().filter(|part| package.join(part).is_dir()) {
        walk(package, Path::new(part), &mut out)?;
    }
    if package.join(FILE_LIST).is_file() {
        out.push(FILE_LIST.into());
    }
    out.sort();
    Ok(out)
}

/// Eight digits that are others for every content: of the list of files, which has the content of each, and of their
/// sizes; of the files themselves in a package without a list.
fn print_of(package: &Path) -> io::Result<String> {
    let list = package.join(FILE_LIST);
    let listed = list.is_file();
    let mut sum = Sha256::new();
    if listed {
        sum.update(std::fs::read(&list)?);
    }
    for rel in files_of(package)? {
        let path = package.join(&rel);
        sum.update(rel.to_string_lossy().as_bytes());
        match listed {
            true => sum.update(path.metadata()?.len().to_le_bytes()),
            false => sum.update(known::content(&path)?.as_bytes()),
        }
    }
    let mut hex = graft_types::fs_util::hex(&sum.finalize());
    hex.truncate(8);
    Ok(hex)
}

fn same(a: &Path, b: &Path) -> io::Result<bool> {
    let size = |p: &Path| p.metadata().map(|m| (m.is_file(), m.len()));
    Ok(size(a)? == size(b)? && std::fs::read(a)? == std::fs::read(b)?)
}

/// Under another name first: a worker that starts meanwhile never reads half a file.
fn copy_file(from: &Path, to: &Path) -> io::Result<()> {
    let dir = to.parent().unwrap_or(Path::new("/"));
    std::fs::create_dir_all(dir)?;
    let mut half = to.file_name().unwrap_or_default().to_os_string();
    half.push(format!(".{}.half", std::process::id()));
    let half = dir.join(half);
    let done = std::fs::copy(from, &half).and_then(|_| std::fs::rename(&half, to));
    if done.is_err() {
        let _ = std::fs::remove_file(&half);
    }
    done
}

/// Whether a Graft of another package runs. In doubt none does: its program can be read by whoever started it.
fn other_graft_runs(package: &Path) -> bool {
    let procs = std::fs::read_dir("/proc").into_iter().flatten().flatten();
    procs
        .filter_map(|entry| std::fs::read_link(entry.path().join("exe")).ok())
        .filter_map(|exe| exe.parent().map(Path::to_path_buf))
        .any(|dir| dir != package && dir.join("python/graft-worker").is_dir())
}

#[cfg(test)]
mod tests {
    use super::{super::tests::*, *};
    use std::fs;

    const OLD: &str = "0.1.4";
    const WORKER: &str = "python/graft-worker/w.py";

    struct Two {
        root: PathBuf,
        share: PathBuf,
    }

    impl Drop for Two {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    impl Two {
        fn new(name: &str) -> Self {
            let root =
                std::env::temp_dir().join(format!("graft-copies-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            let share = root.join("share");
            Self { root, share }
        }

        /// A package whose worker says `text`.
        fn package(&self, name: &str, text: &str) -> PathBuf {
            let dir = self.root.join(name);
            let files = [
                (WORKER, text),
                ("python/plugins/p/p.py", "pack"),
                ("examples/a.graft", "a"),
            ];
            let mut list = format!("graft files {}\n", files.len());
            for (path, text) in files {
                put(&dir.join(path), text);
                list += &format!("{} {path}\n", known::content(&dir.join(path)).unwrap());
            }
            put(&dir.join(FILE_LIST), &list);
            dir
        }

        fn take(&self, package: &Path, version: &str) -> Copy {
            Copy::take(package, &self.share, version, &|| false).unwrap()
        }

        fn kept(&self, rel: &str) -> PathBuf {
            self.share.join("graft").join(KEPT).join(rel)
        }
    }

    #[test]
    fn a_copy_in_use_is_neither_replaced_nor_removed() {
        let t = Two::new("use");
        let (a, b, c) = (
            t.package("a", "one"),
            t.package("b", "two"),
            t.package("c", "six"),
        );
        let first = t.take(&a, "0.1.5");
        // Another build of the same version with files of the same size, then another version.
        let second = t.take(&b, "0.1.5");
        let third = t.take(&c, "0.1.6");
        assert_eq!(read(first.folder.join(WORKER)), "one");
        assert_eq!(read(second.folder.join(WORKER)), "two");
        let folder = first.folder.clone();
        // Two of one build share their copy, and one that ends leaves it to the other.
        let again = t.take(&a, "0.1.5");
        assert_eq!(again.folder, folder);
        drop(first);
        drop(second);
        drop(third);
        let fourth = t.take(&c, "0.1.6");
        assert_eq!(read(folder.join(WORKER)), "one");
        assert!(
            !t.share
                .join("graft-app")
                .join(format!("0.1.5-{}", print_of(&b).unwrap()))
                .exists()
        );
        // With nobody left it goes, and its lock with it.
        drop(again);
        t.take(&c, "0.1.6");
        assert!(!folder.exists() && !lock_of(&folder).exists());
        assert!(fourth.folder.is_dir());
    }

    #[test]
    fn what_the_user_saved_in_a_copy_moves_out_before_it_goes() {
        let t = Two::new("own");
        let (a, b) = (t.package("a", "one"), t.package("b", "two"));
        let first = t.take(&a, "0.1.5");
        put(&first.folder.join("examples/mine.graft"), "mine");
        put(&first.folder.join(WORKER), "edited");
        drop(first);
        t.take(&b, "0.1.6");
        assert_eq!(read(t.kept("examples/mine.graft")), "mine");
        assert_eq!(read(t.kept(WORKER)), "edited");
    }

    #[test]
    fn the_copy_of_a_graft_without_locks_stays_while_one_runs() {
        let t = Two::new("old");
        let a = t.package("a", "one");
        let old = t.share.join("graft-app").join(OLD);
        put(&old.join(WORKER), "old");
        put(&old.join(OLD_STAMP), "");
        put(&t.share.join("graft-app/other/file"), "not Graft's");
        put(&t.share.join("graft-app/.half-1/python/x"), "cut off");
        let copy = Copy::take(&a, &t.share, OLD, &|| true).unwrap();
        assert_eq!(read(old.join(WORKER)), "old");
        // The old ones know theirs by this stamp, and remove every one that is not of their version.
        assert!(!copy.folder.join(OLD_STAMP).exists());
        t.take(&a, OLD);
        assert!(!old.exists());
        assert!(t.share.join("graft-app/other/file").is_file());
        assert!(!t.share.join("graft-app/.half-1").exists());
    }

    #[test]
    fn what_went_missing_or_broke_is_put_back() {
        let t = Two::new("back");
        let a = t.package("a", "one");
        let copy = t.take(&a, "0.1.5");
        assert_eq!(copy.put_back(true).unwrap(), 0);
        fs::remove_dir_all(copy.folder.join("python/graft-worker")).unwrap();
        put(&copy.folder.join("examples/a.graft"), "edited");
        assert_eq!(copy.put_back(false).unwrap(), 1);
        assert_eq!(read(copy.folder.join(WORKER)), "one");
        assert_eq!(read(copy.folder.join("examples/a.graft")), "edited");
        // All of it, with what was edited among the user's files; an empty file is not.
        put(&copy.folder.join(WORKER), "");
        assert_eq!(copy.put_back(true).unwrap(), 2);
        assert_eq!(read(copy.folder.join(WORKER)), "one");
        assert_eq!(read(t.kept("examples/a.graft")), "edited");
        assert!(!t.kept(WORKER).exists());
        // The whole folder, as an older Graft takes it away.
        fs::remove_dir_all(&copy.folder).unwrap();
        assert!(copy.put_back(false).unwrap() > 3);
        assert_eq!(read(copy.folder.join(WORKER)), "one");
    }
}
