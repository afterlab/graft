//! Deleting an output moves it to the system's trash with what Graft wrote beside it, and Undo takes it out again. Where
//! the system does not say what is in its trash (macOS) there is no Undo here, only the trash itself. Graft's record of an output
//! stays for a month, so one that comes back has its details.

use std::path::{Path, PathBuf};

use graft_engine::records::Records;

use super::item;

pub use graft_core::trash_bin::UNDO;

/// What went to the trash together, and when (seconds since 1970, as the trash writes it).
#[derive(Clone, Debug)]
pub struct Trashed {
    /// The files of each output, its own first.
    outputs: Vec<Vec<PathBuf>>,
    since: i64,
}

/// What came of throwing several outputs away.
#[derive(Debug, Default)]
pub struct Thrown {
    /// None when nothing went (they were all gone, or all failed).
    pub trashed: Option<Trashed>,
    /// Those that are not in their place any more.
    pub gone: Vec<PathBuf>,
    /// Those that stayed, each with the reason.
    pub failed: Vec<(PathBuf, String)>,
}

/// Moves every output to the trash that lets itself be moved.
pub fn discard_all(records: Option<&Records>, outputs: &[PathBuf]) -> Thrown {
    let mut thrown = Thrown::default();
    for path in outputs {
        match discard(records, path) {
            Ok(trashed) => {
                thrown.gone.push(path.clone());
                let Some(trashed) = trashed else { continue };
                match &mut thrown.trashed {
                    Some(all) => all.outputs.extend(trashed.outputs),
                    none => *none = Some(trashed),
                }
            }
            Err(e) => thrown.failed.push((path.clone(), e)),
        }
    }
    thrown
}

/// The output at `path` and what goes with it: its manifest, and the poster, maps and textures Graft saved beside it. A
/// material's folder goes whole when nothing of the person's own lies in it. A file from elsewhere goes alone.
pub fn together(records: Option<&Records>, path: &Path) -> Vec<PathBuf> {
    let sidecar = item::sidecar_of(path);
    let mut files = vec![path.to_path_buf()];
    if item::is_output(records, path) {
        files.extend(item::output_files(path).into_iter().filter(|p| p.exists()));
        files.extend(Some(sidecar).filter(|p| p.exists()));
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
pub fn discard(records: Option<&Records>, path: &Path) -> Result<Option<Trashed>, String> {
    let paths: Vec<PathBuf> = together(records, path).into_iter().filter(|p| p.symlink_metadata().is_ok()).collect();
    if paths.is_empty() {
        return Ok(None);
    }
    let since = graft_core::trash_bin::now();
    bin::delete(&paths)?;
    Ok(Some(Trashed { outputs: vec![paths], since }))
}

/// Puts everything back where it was. Nothing is written over: a new file of the same name keeps its place, and the output
/// that was there stays in the trash. An error when none could come back.
pub fn restore(trashed: &Trashed) -> Result<(), String> {
    let taken = |files: &Vec<PathBuf>| files.iter().find(|p| p.exists()).cloned();
    let free: Vec<Vec<PathBuf>> = trashed.outputs.iter().filter(|files| taken(files).is_none()).cloned().collect();
    if let (true, Some(taken)) = (free.is_empty(), trashed.outputs.iter().find_map(taken)) {
        return Err(format!("there is a new {} in its place", taken.display()));
    }
    bin::restore(&Trashed { outputs: free, since: trashed.since })
}

/// Files of Graft's own that the user had tidied up.
pub(crate) fn to_trash(files: &[PathBuf]) -> Result<(), String> {
    bin::delete(files)
}

#[cfg(not(test))]
mod bin {
    use super::Trashed;
    pub use graft_core::trash_bin::system::delete;

    pub fn restore(trashed: &Trashed) -> Result<(), String> {
        graft_core::trash_bin::system::restore(&trashed.outputs, trashed.since)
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
        trashed.outputs.iter().flatten().try_for_each(|p| std::fs::rename(place(p), p)).map_err(|e| e.to_string())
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
        let gone = discard(None, &file).unwrap().unwrap();
        assert_eq!(left(&dir), ["b.png"], "nothing else is touched");
        assert!(discard(None, &file).unwrap().is_none(), "gone already is fine");
        std::fs::write(&file, b"new").unwrap();
        assert!(restore(&gone).is_err(), "a new file is never written over");
        std::fs::remove_file(&file).unwrap();
        restore(&gone).unwrap();
        assert_eq!(left(&dir), ["a.png", "a.png.graft-manifest.json", "b.png"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Many at once, and back: a new file in the place of one keeps it, the others return.
    #[test]
    fn many_go_and_come_back_together() {
        let dir = dir("many");
        let files: Vec<PathBuf> = (0..5).map(|n| dir.join(format!("{n}.png"))).collect();
        for path in &files[..4] {
            std::fs::write(path, b"x").unwrap();
            std::fs::write(item::sidecar_of(path), b"x").unwrap();
        }
        let thrown = discard_all(None, &files);
        assert_eq!((thrown.gone.len(), thrown.failed.len(), left(&dir).len()), (5, 0, 0));
        std::fs::write(&files[0], b"new").unwrap();
        restore(&thrown.trashed.unwrap()).unwrap();
        assert_eq!(std::fs::read(&files[0]).unwrap(), b"new");
        assert!(!item::sidecar_of(&files[0]).exists(), "the settings of the old one are not those of the new one");
        assert!(files[1..4].iter().all(|p| p.exists() && item::sidecar_of(p).exists()));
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
            let gone = discard(None, &json).unwrap().unwrap();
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
        discard(None, &files[0]).unwrap();
        discard(None, &files[4]).unwrap();
        assert_eq!(left(&dir), ["own.mtl"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The system's own trash, there and back, in a process of its own: on Linux with a data folder of its own, so the
    /// person's trash stays as it is.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn the_systems_trash_gives_back_what_it_took() {
        const NAME: &str = "viewer::trash::tests::the_systems_trash_gives_back_what_it_took";
        if std::env::var_os("GRAFT_TRASH_TEST").is_none() {
            let data = dir("data");
            let run = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"])
                .env("GRAFT_TRASH_TEST", "1")
                .env("XDG_DATA_HOME", &data)
                .output()
                .unwrap();
            assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stdout));
            if cfg!(target_os = "linux") {
                assert!(data.join("Trash").exists(), "it went to the trash of that data folder");
            }
            std::fs::remove_dir_all(&data).unwrap();
            return;
        }
        let dir = dir("system");
        let file = dir.join("grüße 1.png");
        for path in [&file, &item::sidecar_of(&file)] {
            std::fs::write(path, b"x").unwrap();
        }
        use graft_core::trash_bin::system;
        let trashed = Trashed { outputs: vec![together(None, &file)], since: graft_core::trash_bin::now() };
        system::delete(&trashed.outputs[0]).unwrap();
        assert!(left(&dir).is_empty());
        system::restore(&trashed.outputs, trashed.since).unwrap();
        assert_eq!(left(&dir).len(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
