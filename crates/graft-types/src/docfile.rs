//! Workflow file names. A workflow is saved as `<name>.graft` (JSON inside, the same format id). Files named
//! `<name>.graft.json` (the extension of the first releases) and `<name>.leaxer.json` (from before the rename)
//! still open; saving one writes `<name>.graft` next to it, and the old file is left alone.

use std::path::{Path, PathBuf};

/// The extension of a workflow file, without the dot.
pub const EXT: &str = "graft";
/// The same with the dot.
pub const SUFFIX: &str = ".graft";
/// The extension the first releases used for workflows (still read).
pub const OLD_SUFFIX: &str = ".graft.json";
/// The name of the workflow inside a bundle.
pub const BUNDLE_DOC: &str = "workflow.graft";
/// The names it had in bundles of the first releases and of before the rename (still read).
pub const OLD_BUNDLE_DOCS: [&str; 2] = ["workflow.graft.json", crate::legacy::OLD_BUNDLE_DOC];

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// Whether `path` names a workflow by its extension: `.graft`, or an old `.graft.json` / `.leaxer.json`.
pub fn is_workflow_file(path: &Path) -> bool {
    let name = name_of(path);
    name.ends_with(SUFFIX) || name.ends_with(OLD_SUFFIX) || name.ends_with(crate::legacy::OLD_DOC_SUFFIX)
}

/// A file's name for titles: a workflow loses its whole extension (`.graft`, or an old `.graft.json` /
/// `.leaxer.json`), any other file its last one.
pub fn stem(path: impl AsRef<Path>) -> Option<String> {
    let path = path.as_ref();
    let name = path.file_name()?.to_string_lossy().into_owned();
    let lower = name.to_lowercase();
    for ext in [OLD_SUFFIX, crate::legacy::OLD_DOC_SUFFIX, SUFFIX] {
        if lower.ends_with(ext) && name.len() > ext.len()
            && let Some(head) = name.get(..name.len() - ext.len())
        {
            return Some(head.to_owned());
        }
    }
    path.file_stem().map(|s| s.to_string_lossy().into_owned())
}

/// Where a workflow is written when asked to save to `path`: an old `.graft.json` or `.leaxer.json` name
/// becomes `.graft`; every other path stays as it is.
pub fn save_path(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let lower = name.to_lowercase();
    for old in [OLD_SUFFIX, crate::legacy::OLD_DOC_SUFFIX] {
        if lower.ends_with(old) && name.len() > old.len() {
            return path.with_file_name(format!("{}{SUFFIX}", &name[..name.len() - old.len()]));
        }
    }
    path.to_path_buf()
}

/// Whether `name` is the workflow inside a bundle, by any of its names.
pub fn is_bundle_doc(name: &str) -> bool {
    name == BUNDLE_DOC || OLD_BUNDLE_DOCS.contains(&name)
}

/// The workflow file inside the bundle folder `dir`: the current name when present, else an old one.
pub fn bundle_doc_in(dir: &Path) -> PathBuf {
    std::iter::once(BUNDLE_DOC).chain(OLD_BUNDLE_DOCS).map(|n| dir.join(n)).find(|p| p.exists()).unwrap_or_else(|| dir.join(BUNDLE_DOC))
}
