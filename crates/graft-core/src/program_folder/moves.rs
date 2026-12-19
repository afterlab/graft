//! Moving files out of the way: what goes where, one rename each, never over anything.

use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    io,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Step {
    /// The path settings know it by.
    pub was: PathBuf,
    /// Where it is.
    pub from: PathBuf,
    pub to: PathBuf,
    /// A file of Graft the user edited, in a program that goes on running when the update fails: it gets a second
    /// name (a hard link) instead of a new one.
    #[serde(default)]
    pub stays: bool,
}

/// What to move. Where a name is taken the new one gets a number, and two folders of one name become one.
#[derive(Default)]
pub(super) struct Plan {
    pub steps: Vec<Step>,
    /// Edited files that were kept before, with the same content.
    pub twins: Vec<PathBuf>,
    /// Folders that go entry by entry, because one of that name is there: empty afterwards.
    merged: Vec<PathBuf>,
    taken: HashSet<PathBuf>,
}

/// Why a step failed, and the file it failed at.
#[derive(Debug)]
pub(super) struct Blocked {
    pub path: PathBuf,
    pub error: io::Error,
}

/// Whether anything has this name, a broken link too.
pub(super) fn there(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

impl Plan {
    pub fn add(&mut self, was: PathBuf, from: PathBuf, to: PathBuf) -> io::Result<()> {
        let is_dir = |p: &Path| p.symlink_metadata().is_ok_and(|m| m.is_dir());
        if is_dir(&from) && is_dir(&to) {
            for entry in std::fs::read_dir(&from)? {
                let name = entry?.file_name();
                self.add(was.join(&name), from.join(&name), to.join(&name))?;
            }
            self.merged.push(from);
            return Ok(());
        }
        let to = self.free(&to);
        self.push(was, from, to, false);
        Ok(())
    }

    /// An edited file of Graft; nothing to do when it was kept before.
    pub fn add_edited(
        &mut self,
        was: PathBuf,
        from: PathBuf,
        to: PathBuf,
        stays: bool,
    ) -> io::Result<()> {
        let content = super::known::content(&from)?;
        for to in names(&to) {
            if self.taken.contains(&key(&to)) {
                continue;
            }
            if !there(&to) {
                self.push(was, from, to, stays);
                break;
            }
            if to.is_file() && super::known::content(&to)? == content {
                self.twins.push(from);
                break;
            }
        }
        Ok(())
    }

    /// After the steps: removes the folders whose content has moved.
    pub fn tidy(&self) {
        for dir in &self.merged {
            let _ = std::fs::remove_dir(dir);
        }
    }

    fn push(&mut self, was: PathBuf, from: PathBuf, to: PathBuf, stays: bool) {
        self.taken.insert(key(&to));
        self.steps.push(Step {
            was,
            from,
            to,
            stays,
        });
    }

    fn free(&self, to: &Path) -> PathBuf {
        names(to)
            .find(|p| !there(p) && !self.taken.contains(&key(p)))
            .unwrap_or_else(|| to.to_path_buf())
    }
}

/// Windows does not tell `A` from `a`.
fn key(path: &Path) -> PathBuf {
    path.to_string_lossy().to_lowercase().into()
}

/// `a.txt`, `a (2).txt`, `a (3).txt`…
pub(super) fn names(path: &Path) -> impl Iterator<Item = PathBuf> {
    let (stem, end) = match (path.is_dir(), path.file_stem(), path.extension()) {
        (false, Some(stem), Some(ext)) => (
            stem.to_string_lossy().into_owned(),
            format!(".{}", ext.to_string_lossy()),
        ),
        _ => (
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            String::new(),
        ),
    };
    let path = path.to_path_buf();
    (1..10_000).map(move |n| match n {
        1 => path.clone(),
        _ => path.with_file_name(format!("{stem} ({n}){end}")),
    })
}

/// One step. Doing it again does nothing, so a run that was cut off is simply run again.
pub(super) fn take(step: &Step) -> Result<(), Blocked> {
    let blocked = |error| Blocked {
        path: in_use(&step.from).unwrap_or_else(|| step.from.clone()),
        error,
    };
    if !there(&step.from) || step.stays && there(&step.to) {
        return Ok(());
    }
    // A rename replaces a file that is there.
    if there(&step.to) {
        return Err(Blocked {
            path: step.to.clone(),
            error: io::Error::new(io::ErrorKind::AlreadyExists, "it is there already"),
        });
    }
    if let Some(dir) = step.to.parent() {
        std::fs::create_dir_all(dir).map_err(blocked)?;
    }
    // Disks without links (FAT) have the rename.
    if step.stays && std::fs::hard_link(&step.from, &step.to).is_ok() {
        return Ok(());
    }
    graft_types::fs_util::rename(&step.from, &step.to).map_err(blocked)
}

/// Every step or none: when one fails those before it are undone. With the failure come the steps that could not
/// be undone.
pub(super) fn all(steps: &[Step]) -> Result<(), (Blocked, Vec<Step>)> {
    for (i, step) in steps.iter().enumerate() {
        if let Err(blocked) = take(step) {
            let mut stuck = Vec::new();
            for done in steps[..i].iter().rev() {
                // The second name of an edited file may stay: the next time it is found there.
                if !there(&done.from)
                    && there(&done.to)
                    && graft_types::fs_util::rename(&done.to, &done.from).is_err()
                {
                    stuck.push(done.clone());
                }
            }
            return Err((blocked, stuck));
        }
    }
    Ok(())
}

/// The first file in `path` another program has open.
#[cfg(windows)]
fn in_use(path: &Path) -> Option<PathBuf> {
    use std::os::windows::fs::OpenOptionsExt;
    let meta = path.symlink_metadata().ok()?;
    if meta.is_dir() {
        return std::fs::read_dir(path)
            .ok()?
            .flatten()
            .find_map(|e| in_use(&e.path()));
    }
    const SHARING_VIOLATION: i32 = 32;
    const LOCK_VIOLATION: i32 = 33;
    std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(path)
        .is_err_and(|e| matches!(e.raw_os_error(), Some(SHARING_VIOLATION | LOCK_VIOLATION)))
        .then(|| path.to_path_buf())
}

#[cfg(not(windows))]
fn in_use(_: &Path) -> Option<PathBuf> {
    None
}
