//! Workflow file names. A workflow is saved as `<name>.graft` (JSON inside, the same format id). Files named
//! `<name>.graft.json` (the extension of the first releases) still open; saving one writes `<name>.graft` next
//! to it, and the old file is left alone.

use std::path::{Path, PathBuf};

/// The extension of a workflow file, without the dot.
pub const EXT: &str = "graft";
/// The same with the dot.
pub const SUFFIX: &str = ".graft";
/// The extension the first releases used for workflows (still read).
pub const OLD_SUFFIX: &str = ".graft.json";
/// The name of the workflow inside a bundle.
pub const BUNDLE_DOC: &str = "workflow.graft";
/// The name it had in bundles of the first releases (still read).
pub(crate) const OLD_BUNDLE_DOCS: [&str; 1] = ["workflow.graft.json"];

fn name_of(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

/// Whether `path` names a workflow by its extension: `.graft`, or an old `.graft.json`.
pub fn is_workflow_file(path: &Path) -> bool {
    let name = name_of(path);
    name.ends_with(SUFFIX) || name.ends_with(OLD_SUFFIX)
}

/// The path a document is known by: canonical (absolute, symlinks resolved) when the file exists, else
/// absolute. A document opened by a relative path (`graft x.graft`) resolves its relative inputs against
/// its own folder this way, and the same file opened twice is found as one tab.
pub fn canonical(path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    // The plain form on Windows (not `\\?\C:\…`): this path is shown in titles and recent files and
    // resolves the document's relative inputs.
    crate::fs_util::canonicalize(path)
        .or_else(|_| std::path::absolute(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

/// The name a run of a workflow goes by in the Queue, everywhere a run starts (the app, the command line, an
/// agent): the graph's own title (`meta.title`, unless empty or "Untitled"), else the document's file name,
/// else "Untitled".
pub fn run_title(meta_title: &str, path: Option<&Path>) -> String {
    if !meta_title.is_empty() && meta_title != "Untitled" {
        return meta_title.to_owned();
    }
    path.and_then(stem).unwrap_or_else(|| "Untitled".to_owned())
}

/// A file's name for titles: a workflow loses its whole extension (`.graft`, or an old `.graft.json`), any
/// other file its last one.
pub fn stem(path: impl AsRef<Path>) -> Option<String> {
    let path = path.as_ref();
    let name = path.file_name()?.to_string_lossy().into_owned();
    let lower = name.to_lowercase();
    for ext in [OLD_SUFFIX, SUFFIX] {
        if lower.ends_with(ext)
            && name.len() > ext.len()
            && let Some(head) = name.get(..name.len() - ext.len())
        {
            return Some(head.to_owned());
        }
    }
    path.file_stem().map(|s| s.to_string_lossy().into_owned())
}

/// Where a workflow is written when asked to save to `path`: an old `.graft.json` name becomes `.graft`;
/// every other path stays as it is.
pub fn save_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let lower = name.to_lowercase();
    if lower.ends_with(OLD_SUFFIX) && name.len() > OLD_SUFFIX.len() {
        return path.with_file_name(format!(
            "{}{SUFFIX}",
            &name[..name.len() - OLD_SUFFIX.len()]
        ));
    }
    path.to_path_buf()
}

/// Whether `name` is the workflow inside a bundle, by any of its names.
pub fn is_bundle_doc(name: &str) -> bool {
    name == BUNDLE_DOC || OLD_BUNDLE_DOCS.contains(&name)
}

/// The workflow file inside the bundle folder `dir`: the current name when present, else an old one.
pub fn bundle_doc_in(dir: &Path) -> PathBuf {
    std::iter::once(BUNDLE_DOC)
        .chain(OLD_BUNDLE_DOCS)
        .map(|n| dir.join(n))
        .find(|p| p.exists())
        .unwrap_or_else(|| dir.join(BUNDLE_DOC))
}

/// Why `name` cannot name a workflow file or folder, on any of the systems a workflow may be opened on (the tab's
/// Rename, the Workflows panel and the `tidy_workflow` tool ask the same).
pub fn name_problem(name: &str) -> Option<String> {
    if name.is_empty() {
        return Some("It needs a name.".into());
    }
    let bad = name.chars().find(|c| {
        c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
    });
    if let Some(c) = bad {
        return Some(format!("A file name cannot hold “{}”.", c.escape_default()));
    }
    (name.starts_with('.') || name.ends_with('.'))
        .then(|| "A name cannot start or end with a dot.".into())
}

/// The first of "Poster copy", "Poster copy 2", "Poster copy 3"... that is not `taken`.
pub fn copy_title(title: &str, taken: impl Fn(&str) -> bool) -> String {
    let base = match title.rsplit_once(" copy") {
        Some((head, n)) if n.is_empty() || n.trim().parse::<u32>().is_ok() => head,
        _ => title,
    };
    std::iter::once(format!("{base} copy"))
        .chain((2..).map(|n| format!("{base} copy {n}")))
        .find(|t| !taken(t))
        .unwrap_or_default()
}

/// The path of workflow file `old` under another name in its folder, with the ending it has.
pub fn renamed(old: &Path, name: &str) -> PathBuf {
    let file = old
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = stem(old).unwrap_or_default();
    let ending = file.get(stem.len()..).unwrap_or(SUFFIX);
    old.with_file_name(format!("{name}{ending}"))
}
