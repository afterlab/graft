//! The trash of the system. What went in together comes back together, and nothing is ever written over.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Whether a file can be brought back from here on this system: macOS does not say what is in its trash.
pub const UNDO: bool = cfg!(not(target_os = "macos"));

/// The time to give to [`Bin::restore`] for what is deleted from now on. The trash writes whole seconds, some systems
/// rounded down.
pub fn now() -> i64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.as_secs() as i64) - 2
}

/// Where deleted files go.
#[derive(Clone, Debug, Default)]
pub enum Bin {
    #[default]
    System,
    /// A folder, for tests: no test fills the trash of the person who runs it.
    Folder(PathBuf),
}

impl Bin {
    /// Moves the files to the trash of the disk they lie on. Never copies them to another disk: a model is tens of GB.
    pub fn delete(&self, paths: &[PathBuf]) -> Result<(), String> {
        match self {
            Self::System => {
                if system::of_a_test().is_none() {
                    paths.iter().try_for_each(|p| own_trash(p))?;
                }
                system::delete(paths)
            }
            Self::Folder(dir) => {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                let mut all = paths.iter();
                all.try_for_each(|p| std::fs::rename(p, place(dir, p)))
                    .map_err(|e| e.to_string())
            }
        }
    }

    /// Puts each group back, its first file first; one whose first file is not in the trash any more is left out. An
    /// error when none could come back, or a new file has taken the place of one.
    pub fn restore(&self, groups: &[Vec<PathBuf>], since: i64) -> Result<(), String> {
        if let Some(taken) = groups
            .iter()
            .flatten()
            .find(|p| p.symlink_metadata().is_ok())
        {
            return Err(format!("There is a new {} in its place", taken.display()));
        }
        match self {
            Self::System => system::restore(groups, since),
            Self::Folder(dir) => {
                let mut all = groups.iter().flatten();
                all.try_for_each(|p| std::fs::rename(place(dir, p), p))
                    .map_err(|e| e.to_string())
            }
        }
    }

    /// Which of the groups, each with its time, are still in the trash.
    pub fn holds(&self, groups: &[(&Path, i64)]) -> Vec<bool> {
        match self {
            Self::System => system::holds(groups),
            Self::Folder(dir) => groups.iter().map(|(p, _)| place(dir, p).exists()).collect(),
        }
    }
}

fn place(dir: &Path, path: &Path) -> PathBuf {
    dir.join(blake3::hash(path.to_string_lossy().as_bytes()).to_hex()[..24].to_owned())
}

/// Whether the disk of a file has a trash of its own that can be written to.
#[cfg(target_os = "linux")]
fn own_trash(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    let disk = |p: &Path| p.metadata().ok().map(|m| m.dev());
    let user = directories::UserDirs::new();
    let Some((home, folder)) = user.as_ref().map(|u| u.home_dir()).zip(path.parent()) else {
        return Ok(());
    };
    let on = disk(folder);
    let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from);
    let data = data.unwrap_or_else(|| home.join(".local/share"));
    if on.is_none() || on == disk(home) || on == disk(&data) {
        return Ok(());
    }
    let folder = graft_types::fs_util::canonicalize(folder).map_err(|e| e.to_string())?;
    let same = folder.ancestors().take_while(|p| disk(p) == on);
    let Some(top) = same.last() else {
        return Ok(());
    };
    let Ok(uid) = home.metadata().map(|m| m.uid()) else {
        return Ok(());
    };
    let trash = top.join(format!(".Trash-{uid}"));
    if trash.is_dir() || top.join(".Trash").is_dir() {
        return Ok(());
    }
    let made = std::fs::DirBuilder::new().mode(0o700).create(&trash);
    made.map_err(|_| {
        format!(
            "The disk at {} has no trash, and Graft may not make one there. Delete the file in your file manager",
            top.display()
        )
    })
}

#[cfg(not(target_os = "linux"))]
fn own_trash(_: &Path) -> Result<(), String> {
    Ok(())
}

/// The system's own trash. In a test it is a folder, so that none fills the trash of the person who runs it; the one test
/// that is about the real one sets `GRAFT_TRASH_TEST`.
pub mod system {
    use super::Bin;
    use std::path::{Path, PathBuf};

    pub(super) fn of_a_test() -> Option<Bin> {
        let home = graft_types::test_run::home()?;
        let real = std::env::var_os("GRAFT_TRASH_TEST").is_some();
        (!real).then(|| Bin::Folder(home.join("trash")))
    }

    pub fn delete(paths: &[PathBuf]) -> Result<(), String> {
        if let Some(bin) = of_a_test() {
            return bin.delete(paths);
        }
        trash::delete_all(paths).map_err(|e| e.to_string())
    }

    /// The trash can name a folder by its real place where the file was found through a link.
    #[cfg(not(target_os = "macos"))]
    fn real(p: &Path) -> Option<PathBuf> {
        let dir = graft_types::fs_util::canonicalize(p.parent()?).ok()?;
        Some(dir.join(p.file_name()?))
    }

    #[cfg(not(target_os = "macos"))]
    pub fn restore(groups: &[Vec<PathBuf>], since: i64) -> Result<(), String> {
        if let Some(bin) = of_a_test() {
            return bin.restore(groups, since);
        }
        let list = trash::os_limited::list().map_err(|e| e.to_string())?;
        let mut places: std::collections::HashMap<PathBuf, (usize, usize)> = Default::default();
        for (group, files) in groups.iter().enumerate() {
            for (at, path) in files.iter().enumerate() {
                places.extend(real(path).map(|p| (p, (group, at))));
                places.insert(path.clone(), (group, at));
            }
        }
        // The newest of each: an older file of the same name can lie in the trash too.
        let mut found: Vec<Vec<Option<trash::TrashItem>>> =
            groups.iter().map(|files| vec![None; files.len()]).collect();
        for item in list.into_iter().filter(|i| i.time_deleted >= since) {
            let from = item.original_path();
            if let Some((group, at)) = places
                .get(&from)
                .or_else(|| places.get(&real(&from)?))
                .copied()
                && found[group][at]
                    .as_ref()
                    .is_none_or(|f| f.time_deleted <= item.time_deleted)
            {
                found[group][at] = Some(item);
            }
        }
        // What belongs to a file comes back only with it.
        found.retain(|files| files[0].is_some());
        if found.is_empty() {
            return Err("it is no longer in the trash".into());
        }
        trash::os_limited::restore_all(found.into_iter().flatten().flatten())
            .map_err(|e| e.to_string())
    }

    #[cfg(target_os = "macos")]
    pub fn restore(_: &[Vec<PathBuf>], _: i64) -> Result<(), String> {
        Err("take it out of the Trash in the Finder".into())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn holds(files: &[(&Path, i64)]) -> Vec<bool> {
        if files.is_empty() {
            return Vec::new();
        }
        if let Some(bin) = of_a_test() {
            return bin.holds(files);
        }
        let list = trash::os_limited::list().unwrap_or_default();
        let has = |path: &Path, since: i64| {
            let real = real(path);
            let mut all = list.iter().filter(|i| i.time_deleted >= since);
            all.any(|i| {
                let from = i.original_path();
                from == path || Some(&from) == real.as_ref()
            })
        };
        files.iter().map(|(p, since)| has(p, *since)).collect()
    }

    #[cfg(target_os = "macos")]
    pub fn holds(files: &[(&Path, i64)]) -> Vec<bool> {
        vec![false; files.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_test_has_a_trash_of_its_own() {
        let home = graft_types::test_run::home().expect("this is a test");
        let file = home.join("deleted.txt");
        std::fs::create_dir_all(home).unwrap();
        std::fs::write(&file, "x").unwrap();
        let (group, since) = (vec![file.clone()], now());
        Bin::System.delete(&group).unwrap();
        assert!(!file.exists());
        assert_eq!(std::fs::read_dir(home.join("trash")).unwrap().count(), 1);
        assert_eq!(Bin::System.holds(&[(&file, since)]), [true]);
        Bin::System.restore(&[group], since).unwrap();
        assert!(file.exists());
        std::fs::remove_file(&file).unwrap();
    }
}
