//! Files on their way into the library: what was dropped, chosen or pasted, looked at before anything is stored.

use gpui_kit::{App, ClipboardEntry, ClipboardItem, ImageFormat};
use graft_assets::Look;
use graft_core::LocalEngine;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Of a dropped folder at most so many files are taken.
const FOLDER_MOST: usize = 50;

/// What was found of the files somebody gave.
#[derive(Default)]
pub struct Looked {
    pub files: Vec<(PathBuf, Look)>,
    /// Why others were not taken, one sentence each.
    pub refused: Vec<String>,
}

/// Whether a drop is something to import: a file of assets, or the card of a character.
pub fn is_bundle(path: &Path) -> bool {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let name = name.to_lowercase();
    name.ends_with(".assets.zip")
        || name == "character.json"
        || path.join("character.json").is_file()
}

/// The files of `paths`, a folder standing for those in it.
fn each(paths: Vec<PathBuf>) -> (Vec<PathBuf>, Vec<String>) {
    let (mut files, mut refused) = (Vec::new(), Vec::new());
    for path in paths {
        if !path.is_dir() {
            files.push(path);
            continue;
        }
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let mut inside: Vec<PathBuf> = std::fs::read_dir(&path)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        inside.sort();
        if inside.is_empty() {
            refused.push(format!("The folder {name} has no files in it."));
        }
        if inside.len() > FOLDER_MOST {
            refused.push(format!(
                "The folder {name} has {} files; the first {FOLDER_MOST} were taken.",
                inside.len()
            ));
            inside.truncate(FOLDER_MOST);
        }
        files.extend(inside);
    }
    (files, refused)
}

/// Looks at the files in the background, in their order.
pub fn look(engine: Arc<LocalEngine>, paths: Vec<PathBuf>) -> async_channel::Receiver<Looked> {
    crate::rt::spawn(async move {
        let work = move || {
            let (files, refused) = each(paths);
            let mut out = Looked {
                refused,
                ..Looked::default()
            };
            for path in files {
                match engine.asset_library().look(&path) {
                    Ok(look) => out.files.push((path, look)),
                    Err(e) => {
                        let name = path.file_name().unwrap_or_default().to_string_lossy();
                        out.refused.push(format!(
                            "{name} was not taken: {}",
                            super::words::problem(&e)
                        ));
                    }
                }
            }
            out
        };
        tokio::task::spawn_blocking(work).await.unwrap_or_default()
    })
}

/// The files on the clipboard, and which of them were written for it: a copied picture is no file yet.
pub fn pasted(item: &ClipboardItem, engine: &LocalEngine) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let (mut paths, mut made) = (Vec::new(), Vec::new());
    for entry in item.entries() {
        match entry {
            ClipboardEntry::Image(image) if image.format != ImageFormat::Svg => {
                let dir = engine.config.data_dir.join("assets").join("pasted");
                match crate::canvas::write_new(
                    &image.bytes,
                    &dir,
                    "pasted",
                    image.format.extension(),
                ) {
                    Ok(path) => {
                        paths.push(path.clone());
                        made.push(path);
                    }
                    Err(e) => tracing::warn!("the pasted picture was not kept: {e}"),
                }
            }
            ClipboardEntry::ExternalPaths(files) => paths.extend_from_slice(files.paths()),
            // On Wayland, files copied in a file manager arrive as their addresses.
            ClipboardEntry::String(text) => {
                paths.extend(crate::assistant::attach::files_of(text.text()))
            }
            _ => {}
        }
    }
    (paths, made)
}

/// Where the file dialogs begin.
pub fn start_dir(cx: &App) -> PathBuf {
    let pictures =
        directories::UserDirs::new().and_then(|d| d.picture_dir().map(Path::to_path_buf));
    pictures
        .filter(|p| p.is_dir())
        .or_else(|| super::canvas(cx).map(|c| c.read(cx).inputs_folder()))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::{each, is_bundle};

    #[test]
    fn a_folder_stands_for_its_files_and_a_card_is_imported() {
        let dir = std::env::temp_dir().join(format!("graft-asset-drop-{}", std::process::id()));
        let of = |n: &str| dir.join(n);
        std::fs::create_dir_all(of("empty")).unwrap();
        for f in ["b.png", "a.png", ".hidden"] {
            std::fs::write(of(f), "x").unwrap();
        }
        let (files, refused) = each(vec![dir.clone(), of("empty")]);
        assert_eq!(files, [of("a.png"), of("b.png")]);
        assert_eq!(refused.len(), 1, "{refused:?}");
        assert!(!is_bundle(&dir) && !is_bundle(&of("a.zip")) && is_bundle(&of("Mira.Assets.zip")));
        std::fs::write(of("character.json"), "{}").unwrap();
        assert!(is_bundle(&dir) && is_bundle(&of("character.json")));
        std::fs::remove_dir_all(&dir).ok();
    }
}
