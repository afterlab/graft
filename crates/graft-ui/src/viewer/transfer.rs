//! Copies or moves outputs into a folder, each with what Graft wrote beside it. Nothing is ever written over: an output
//! whose name is taken gets a number, and one made of several files that name each other stays where it is.

use std::io;
use std::path::{Path, PathBuf};

use graft_engine::records::Records;

use super::item;

/// One output that arrived: its file before and after, and every file of it.
#[derive(Clone, Debug)]
pub struct Sent {
    pub from: PathBuf,
    pub to: PathBuf,
    files: Vec<(PathBuf, PathBuf)>,
}

#[derive(Debug, Default)]
pub struct Outcome {
    pub sent: Vec<Sent>,
    /// The names of those that stayed, each with the reason.
    pub failed: Vec<(String, String)>,
}

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Where every file of the output at `path` goes, the output first.
fn plan(records: Option<&Records>, path: &Path, dir: &Path) -> Result<Vec<(PathBuf, PathBuf)>, String> {
    let sidecar = item::sidecar_of(path);
    let mut files = vec![path.to_path_buf()];
    if item::is_output(records, path) {
        files.extend(item::output_files(path).into_iter().filter(|p| p.is_file()));
        files.extend(Some(sidecar.clone()).filter(|p| p.exists()));
    }
    // A saved material is a folder of its own.
    let dir = match path.parent().and_then(Path::file_name) {
        Some(folder) if name_of(path) == "material.json" => dir.join(folder),
        _ => dir.to_path_buf(),
    };
    let taken = |files: &[(PathBuf, PathBuf)]| files.iter().find(|(_, to)| to.symlink_metadata().is_ok()).map(|(_, to)| name_of(to));
    let beside = |files: &[PathBuf]| files.iter().map(|f| (f.clone(), dir.join(f.file_name().unwrap_or_default()))).collect::<Vec<_>>();
    let as_named = beside(&files);
    let Some(name) = taken(&as_named) else { return Ok(as_named) };
    if files.iter().any(|f| f != path && *f != sidecar) {
        return Err(format!("there is a {name} already"));
    }
    let (stem, ext) = (path.file_stem().unwrap_or_default().to_string_lossy(), path.extension().map(|e| format!(".{}", e.to_string_lossy())));
    for n in 2..10_000 {
        let to = dir.join(format!("{stem}-{n}{}", ext.as_deref().unwrap_or_default()));
        let numbered: Vec<_> = files.iter().map(|f| (f.clone(), if *f == sidecar { item::sidecar_of(&to) } else { to.clone() })).collect();
        if taken(&numbered).is_none() {
            return Ok(numbered);
        }
    }
    Err(format!("there is a {name} already"))
}

/// Copies one file. It never lands on another, and keeps the time it was written: the order and the marks go by it.
fn copy(from: &Path, to: &Path) -> io::Result<()> {
    let mut source = std::fs::File::open(from)?;
    let mut target = std::fs::File::options().write(true).create_new(true).open(to)?;
    let done = io::copy(&mut source, &mut target);
    if done.is_ok()
        && let Ok(at) = source.metadata().and_then(|m| m.modified())
    {
        let _ = target.set_modified(at);
    }
    done.map(|_| ()).inspect_err(|_| {
        let _ = std::fs::remove_file(to);
    })
}

fn move_one(from: &Path, to: &Path) -> io::Result<()> {
    if to.symlink_metadata().is_ok() {
        return Err(io::ErrorKind::AlreadyExists.into());
    }
    if std::fs::rename(from, to).is_ok() {
        return Ok(());
    }
    // Another disk.
    copy(from, to)?;
    std::fs::remove_file(from).inspect_err(|_| {
        let _ = std::fs::remove_file(to);
    })
}

/// All files of one output, or none of them.
fn send_one(records: Option<&Records>, path: &Path, dir: &Path, moves: bool) -> Result<Sent, String> {
    if !path.is_file() {
        return Err("it is no longer there".into());
    }
    let real = |p: &Path| graft_types::fs_util::canonicalize(p).ok();
    if moves && path.parent().and_then(real) == real(dir) {
        return Err("it is in that folder already".into());
    }
    let files = plan(records, path, dir)?;
    let folder = files[0].1.parent().unwrap_or(dir);
    std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    for (n, (from, to)) in files.iter().enumerate() {
        let done = if moves { move_one(from, to) } else { copy(from, to) };
        if let Err(e) = done {
            for (from, to) in &files[..n] {
                let _ = if moves { move_one(to, from) } else { std::fs::remove_file(to) };
            }
            let _ = std::fs::remove_dir(folder);
            return Err(e.to_string());
        }
    }
    if moves
        && name_of(path) == "material.json"
        && let Some(folder) = path.parent()
    {
        // Only when nothing of the person's own lies in it.
        let _ = std::fs::remove_dir(folder);
    }
    if let Some(records) = records {
        records.sent(path, &files[0].1, moves);
    }
    Ok(Sent { from: path.to_path_buf(), to: files[0].1.clone(), files })
}

/// Sends `paths` into `dir`. Off the UI thread.
pub fn send(records: Option<&Records>, paths: &[PathBuf], dir: &Path, moves: bool) -> Outcome {
    let mut outcome = Outcome::default();
    for path in paths {
        match send_one(records, path, dir, moves) {
            Ok(sent) => outcome.sent.push(sent),
            Err(why) => outcome.failed.push((name_of(path), why)),
        }
    }
    outcome
}

/// Moves them back to where they were; those that could not go back are named.
pub fn take_back(records: Option<&Records>, sent: &[Sent]) -> Outcome {
    let mut outcome = Outcome::default();
    for s in sent {
        let back = || -> io::Result<()> {
            if let Some(folder) = s.from.parent() {
                std::fs::create_dir_all(folder)?;
            }
            for (n, (from, to)) in s.files.iter().enumerate() {
                if let Err(e) = move_one(to, from) {
                    for (from, to) in &s.files[..n] {
                        let _ = move_one(from, to);
                    }
                    return Err(e);
                }
            }
            Ok(())
        };
        match back() {
            Ok(()) => {
                if let Some(records) = records {
                    records.sent(&s.to, &s.from, true);
                }
                outcome.sent.push(s.clone());
            }
            Err(e) => outcome.failed.push((name_of(&s.to), e.to_string())),
        }
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dirs(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("graft-transfer-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (from, to) = (dir.join("from"), dir.join("to"));
        std::fs::create_dir_all(&from).unwrap();
        std::fs::create_dir_all(&to).unwrap();
        (dir, from, to)
    }

    fn left(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    #[test]
    fn an_output_goes_with_its_settings_and_never_over_another() {
        let (dir, from, to) = dirs("pair");
        let a = from.join("a.png");
        std::fs::write(&a, b"new").unwrap();
        std::fs::write(item::sidecar_of(&a), b"{}").unwrap();
        std::fs::write(to.join("a.png"), b"old").unwrap();
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(5000);
        std::fs::File::options().write(true).open(&a).unwrap().set_modified(old).unwrap();

        let copied = send(None, std::slice::from_ref(&a), &to, false);
        assert!(copied.failed.is_empty() && a.exists());
        assert_eq!(left(&to), ["a-2.png", "a-2.png.graft-manifest.json", "a.png"]);
        assert_eq!(std::fs::read(to.join("a.png")).unwrap(), b"old");
        let kept = std::fs::metadata(to.join("a-2.png")).unwrap().modified().unwrap();
        assert!(kept.duration_since(old).unwrap_or_default().as_secs() < 3, "it keeps its time");

        let moved = send(None, std::slice::from_ref(&a), &to, true);
        assert_eq!((moved.sent[0].to.clone(), left(&from).len()), (to.join("a-3.png"), 0));
        assert!(take_back(None, &moved.sent).failed.is_empty());
        assert_eq!(left(&from), ["a.png", "a.png.graft-manifest.json"]);
        assert_eq!(left(&to).len(), 3);
        // Moving to where it is changes nothing.
        assert_eq!(send(None, std::slice::from_ref(&a), &from, true).failed.len(), 1);
        assert_eq!(left(&from).len(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An OBJ names its material file: a number would tear them apart.
    #[test]
    fn files_that_name_each_other_go_together_or_stay() {
        let (dir, from, to) = dirs("mesh");
        let cup = from.join("cup.obj");
        for path in [&cup, &from.join("cup.mtl"), &item::sidecar_of(&cup), &to.join("cup.mtl")] {
            std::fs::write(path, b"x").unwrap();
        }
        let refused = send(None, std::slice::from_ref(&cup), &to, true);
        assert!(refused.failed[0].1.contains("cup.mtl"), "{refused:?}");
        assert_eq!((left(&from).len(), left(&to).len()), (3, 1));
        std::fs::remove_file(to.join("cup.mtl")).unwrap();
        assert_eq!(send(None, std::slice::from_ref(&cup), &to, true).sent.len(), 1);
        assert_eq!((left(&from).len(), left(&to).len()), (0, 3));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_material_takes_its_folder_along() {
        let (dir, from, to) = dirs("material");
        let json = crate::media::material::load::tests::material(&from.join("brick"), "opengl", &[("ao", [200; 3])]);
        std::fs::write(item::sidecar_of(&json), b"{}").unwrap();
        let moved = send(None, std::slice::from_ref(&json), &to, true);
        assert!(moved.failed.is_empty() && !from.join("brick").exists(), "{moved:?}");
        assert!(crate::media::material::load::load(&to.join("brick/material.json")).is_ok());
        assert!(take_back(None, &moved.sent).failed.is_empty() && json.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
