//! What the Workflows tree does to files: names that are free, new folders and workflows, and copies. Moving and
//! renaming go through the canvas (`CanvasView::move_files`), which knows the open workflows.

use graft_graph::GraphDoc;
use graft_types::{docfile, fs_util};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::canvas::copy_title;

/// The first of "Name", "Name 2", "Name 3"... that is not in `dir`; `ending` is the extension with its dot.
fn free(dir: &Path, name: &str, ending: &str) -> PathBuf {
    std::iter::once(format!("{name}{ending}"))
        .chain((2..).map(|n| format!("{name} {n}{ending}")))
        .map(|n| dir.join(n))
        .find(|p| !p.exists())
        .unwrap_or_else(|| dir.join(name))
}

fn said<T>(path: &Path, result: std::io::Result<T>) -> Result<T, String> {
    result.map_err(|e| format!("Could not make {}: {e}", path.display()))
}

pub fn new_folder(dir: &Path) -> Result<PathBuf, String> {
    let path = free(dir, "New Folder", "");
    said(&path, std::fs::create_dir_all(&path))?;
    Ok(path)
}

/// An empty workflow in `dir`, which is made when it is not there yet.
pub fn new_workflow(dir: &Path) -> Result<PathBuf, String> {
    said(dir, std::fs::create_dir_all(dir))?;
    let path = free(dir, "Untitled", docfile::SUFFIX);
    let doc = GraphDoc::new(&docfile::stem(&path).unwrap_or_default());
    said(
        &path,
        fs_util::write_atomic(&path, doc.to_json_pretty().as_bytes()),
    )?;
    Ok(path)
}

/// A copy beside the workflow: "Poster copy", "Poster copy 2"...
pub fn duplicate(file: &Path, trust: Option<&graft_core::PublishTrust>) -> Result<PathBuf, String> {
    let dir = file.parent().unwrap_or(Path::new("."));
    let taken: HashSet<String> = super::scan::read_dir(dir)
        .into_iter()
        .map(|e| e.name)
        .collect();
    let name = copy_title(&docfile::stem(file).unwrap_or_default(), &taken);
    let path = free(dir, &name, docfile::SUFFIX);
    let copied = std::fs::read_to_string(file).and_then(|text| {
        // A document of its own, not the same one twice; what cannot be read is copied as it is.
        let text = match GraphDoc::load(&text) {
            Ok(mut doc) => {
                let from = std::mem::replace(&mut doc.id, GraphDoc::new("").id);
                doc.meta.title = name.clone();
                // The copy came from where the workflow came from.
                if let Some(trust) = trust {
                    trust.copied(&from, &doc, None);
                }
                doc.to_json_pretty()
            }
            Err(_) => text,
        };
        fs_util::write_atomic(&path, text.as_bytes())
    });
    said(&path, copied)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_files_take_the_next_free_name() {
        let dir = std::env::temp_dir().join(format!("graft-new-files-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let names = |made: [Result<PathBuf, String>; 2]| {
            made.map(|p| {
                p.unwrap()
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
        };
        assert_eq!(
            names([new_workflow(&dir), new_workflow(&dir)]),
            ["Untitled.graft", "Untitled 2.graft"]
        );
        assert_eq!(
            names([new_folder(&dir), new_folder(&dir)]),
            ["New Folder", "New Folder 2"]
        );
        let file = dir.join("Untitled.graft");
        assert_eq!(
            names([duplicate(&file, None), duplicate(&file, None)]),
            ["Untitled copy.graft", "Untitled copy 2.graft"]
        );
        let id = |name: &str| {
            GraphDoc::load(&std::fs::read_to_string(dir.join(name)).unwrap())
                .unwrap()
                .id
        };
        assert_ne!(id("Untitled.graft"), id("Untitled copy.graft"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
