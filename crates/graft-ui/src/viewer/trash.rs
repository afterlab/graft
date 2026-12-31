//! Deleting an output moves it to the system's trash with what Graft wrote beside it, and Undo takes it out again. Where
//! the system does not say what is in its trash (macOS) there is no Undo here, only the trash itself.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::item;

/// Whether Undo can bring a file back on this system.
pub const UNDO: bool = cfg!(not(target_os = "macos"));

/// What went to the trash together, and when (seconds since 1970, as the trash writes it).
#[derive(Clone, Debug)]
pub struct Trashed {
    paths: Vec<PathBuf>,
    since: i64,
}

/// The output at `path` and what goes with it: its manifest, and the poster, maps and textures Graft saved beside it. A
/// material's folder goes whole when nothing of the person's own lies in it. A file from elsewhere goes alone.
pub fn together(path: &Path) -> Vec<PathBuf> {
    let sidecar = item::sidecar_of(path);
    let mut files = vec![path.to_path_buf()];
    if sidecar.exists() {
        files.extend(item::output_files(path).into_iter().filter(|p| p.exists()));
        files.push(sidecar);
    }
    if path.file_name().is_some_and(|n| n == "material.json")
        && let Some(folder) = path.parent()
        && let Ok(inside) = std::fs::read_dir(folder)
    {
        let ours: std::collections::HashSet<_> = item::output_files(path).into_iter().chain(files.clone()).collect();
        if inside.flatten().all(|f| ours.contains(&f.path())) {
            return vec![folder.to_path_buf()];
        }
    }
    files
}

/// Moves the output to the trash. A file that is gone already is fine: nothing to bring back then.
pub fn discard(path: &Path) -> Result<Option<Trashed>, String> {
    let paths: Vec<PathBuf> = together(path).into_iter().filter(|p| p.symlink_metadata().is_ok()).collect();
    if paths.is_empty() {
        return Ok(None);
    }
    // The trash writes whole seconds, some systems rounded down.
    let since = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64) - 2;
    bin::delete(&paths)?;
    Ok(Some(Trashed { paths, since }))
}

/// Puts everything back where it was. Nothing is written over: a new file of the same name keeps its place.
pub fn restore(trashed: &Trashed) -> Result<(), String> {
    if let Some(taken) = trashed.paths.iter().find(|p| p.exists()) {
        return Err(format!("there is a new {} in its place", taken.display()));
    }
    bin::restore(trashed)
}

#[cfg(not(test))]
mod bin {
    pub use super::system::{delete, restore};
}

/// The system's own trash.
#[cfg_attr(test, allow(dead_code))]
mod system {
    use super::Trashed;
    use std::path::PathBuf;

    pub fn delete(paths: &[PathBuf]) -> Result<(), String> {
        trash::delete_all(paths).map_err(|e| e.to_string())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn restore(trashed: &Trashed) -> Result<(), String> {
        let list = trash::os_limited::list().map_err(|e| e.to_string())?;
        // The newest of each: an older file of the same name can lie in the trash too.
        let mut found: Vec<Option<trash::TrashItem>> = vec![None; trashed.paths.len()];
        for item in list.into_iter().filter(|i| i.time_deleted >= trashed.since) {
            let from = item.original_path();
            if let Some(at) = trashed.paths.iter().position(|p| same(p, &from))
                && found[at].as_ref().is_none_or(|f| f.time_deleted <= item.time_deleted)
            {
                found[at] = Some(item);
            }
        }
        if found[0].is_none() {
            return Err("it is no longer in the trash".into());
        }
        trash::os_limited::restore_all(found.into_iter().flatten()).map_err(|e| e.to_string())
    }

    /// The trash can name a folder by its real place where the output was found through a link.
    #[cfg(not(target_os = "macos"))]
    fn same(ours: &std::path::Path, theirs: &std::path::Path) -> bool {
        let real = |p: &std::path::Path| Some(graft_types::fs_util::canonicalize(p.parent()?).ok()?.join(p.file_name()?));
        ours == theirs || real(ours).is_some_and(|p| Some(p) == real(theirs))
    }

    #[cfg(target_os = "macos")]
    pub fn restore(_: &Trashed) -> Result<(), String> {
        Err("take it out of the Trash in the Finder".into())
    }
}

/// The tests' trash: a folder beside what is deleted, so no test fills the trash of the person who runs it.
#[cfg(test)]
mod bin {
    use super::Trashed;
    use std::path::{Path, PathBuf};

    fn place(path: &Path) -> PathBuf {
        let name = path.file_name().unwrap().to_string_lossy();
        path.with_file_name("test-trash").join(name.as_ref())
    }

    pub fn delete(paths: &[PathBuf]) -> Result<(), String> {
        for p in paths {
            std::fs::create_dir_all(place(p).parent().unwrap()).map_err(|e| e.to_string())?;
            std::fs::rename(p, place(p)).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn restore(trashed: &Trashed) -> Result<(), String> {
        trashed.paths.iter().try_for_each(|p| std::fs::rename(place(p), p)).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-trash-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn left(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        names.retain(|n| n != "test-trash");
        names.sort();
        names
    }

    #[test]
    fn an_output_goes_with_its_manifest_and_comes_back() {
        let dir = dir("pair");
        let (file, other) = (dir.join("a.png"), dir.join("b.png"));
        for path in [&file, &item::sidecar_of(&file), &other] {
            std::fs::write(path, b"x").unwrap();
        }
        let gone = discard(&file).unwrap().unwrap();
        assert_eq!(left(&dir), ["b.png"], "nothing else is touched");
        assert!(discard(&file).unwrap().is_none(), "gone already is fine");
        std::fs::write(&file, b"new").unwrap();
        assert!(restore(&gone).is_err(), "a new file is never written over");
        std::fs::remove_file(&file).unwrap();
        restore(&gone).unwrap();
        assert_eq!(left(&dir), ["a.png", "a.png.graft-manifest.json", "b.png"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Deleting a saved material takes its maps and its folder with it, but never a file of the person's own.
    #[test]
    fn a_material_goes_with_its_folder() {
        let dir = dir("material");
        for (name, extra) in [("brick_00001", false), ("brick_00002", true)] {
            let json = crate::media::material::load::tests::material(&dir.join(name), "opengl", &[("ao", [200; 3])]);
            std::fs::write(item::sidecar_of(&json), b"{}").unwrap();
            if extra {
                std::fs::write(dir.join(name).join("notes.txt"), b"mine").unwrap();
            }
            let gone = discard(&json).unwrap().unwrap();
            if extra {
                assert_eq!(left(&dir.join(name)), ["notes.txt"]);
            } else {
                assert!(!dir.join(name).exists());
                restore(&gone).unwrap();
                assert!(json.exists());
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A mesh Graft saved goes with everything written beside it; one from elsewhere goes alone.
    #[test]
    fn a_mesh_goes_with_its_poster_and_textures() {
        let dir = dir("mesh");
        let files = ["cup.obj", "cup.mtl", "cup.obj.png", "cup_base_color.png", "own.obj", "own.mtl"].map(|f| dir.join(f));
        for path in files.iter().chain([&item::sidecar_of(&files[0])]) {
            std::fs::write(path, b"x").unwrap();
        }
        discard(&files[0]).unwrap();
        discard(&files[4]).unwrap();
        assert_eq!(left(&dir), ["own.mtl"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The system's own trash, there and back. On Linux in a process of its own with a data folder of its own, so the
    /// person's trash stays as it is.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn the_systems_trash_gives_back_what_it_took() {
        const NAME: &str = "viewer::trash::tests::the_systems_trash_gives_back_what_it_took";
        if cfg!(target_os = "linux") && std::env::var_os("GRAFT_TRASH_TEST").is_none() {
            let data = dir("data");
            let run = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"])
                .env("GRAFT_TRASH_TEST", "1")
                .env("XDG_DATA_HOME", &data)
                .output()
                .unwrap();
            assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stdout));
            assert!(data.join("Trash").exists(), "it went to the trash of that data folder");
            std::fs::remove_dir_all(&data).unwrap();
            return;
        }
        let dir = dir("system");
        let file = dir.join("grüße 1.png");
        for path in [&file, &item::sidecar_of(&file)] {
            std::fs::write(path, b"x").unwrap();
        }
        let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 - 2;
        let trashed = Trashed { paths: together(&file), since };
        system::delete(&trashed.paths).unwrap();
        assert!(left(&dir).is_empty());
        system::restore(&trashed).unwrap();
        assert_eq!(left(&dir).len(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
