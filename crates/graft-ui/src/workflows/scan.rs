//! What is on disk for the Workflows and Templates panels: the recent files, the folders of the tree, all
//! workflows below a folder (for its search), and the shipped examples.

use graft_types::docfile;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::folds::{self, Folds};
use crate::editor::{MAX_GRAPH_BYTES, read_bounded};

/// The recent files listed.
const RECENT: usize = 6;
/// A search looks at no more folders and files than this, so opening a whole drive stays usable.
const WALK_MAX: usize = 50_000;

/// A workflow or a folder in the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub path: PathBuf,
    /// The file name, for a workflow without its extension.
    pub name: String,
    pub folder: bool,
}

impl Entry {
    pub fn file(path: PathBuf) -> Self {
        Self {
            name: docfile::stem(&path).unwrap_or_default(),
            path,
            folder: false,
        }
    }
}

/// The folders and workflows directly in `dir`: folders first, by name. Other files and hidden ones are left out,
/// a link to a folder, which
/// may lead back here, and the outputs of a project.
pub fn read_dir(dir: &Path) -> Vec<Entry> {
    let project = dir.join(graft_core::project::FILE).is_file();
    let mut list: Vec<Entry> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| {
            let e = e.ok()?;
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || (project && name == graft_core::project::OUTPUTS) {
                return None;
            }
            match e.file_type().ok()?.is_dir() {
                true => Some(Entry {
                    path: e.path(),
                    name,
                    folder: true,
                }),
                false => (docfile::is_workflow_file(&e.path()) && e.path().is_file())
                    .then(|| Entry::file(e.path())),
            }
        })
        .collect();
    list.sort_by_cached_key(|e| (!e.folder, e.name.to_lowercase(), e.path.clone()));
    list
}

/// Every workflow in `dir` and the folders below it.
pub(crate) fn walk(dir: &Path) -> Vec<PathBuf> {
    let (mut open, mut files, mut seen) = (vec![dir.to_path_buf()], Vec::new(), 0);
    while let Some(dir) = open.pop() {
        for e in read_dir(&dir) {
            seen += 1;
            match e.folder {
                true => open.push(e.path),
                false => files.push(e.path),
            }
        }
        if seen > WALK_MAX {
            tracing::warn!(
                "{} holds too many files: not all were searched",
                dir.display()
            );
            break;
        }
    }
    files
}

/// A folder at the top of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Root {
    pub path: PathBuf,
    pub name: String,
    /// The workflows folder of Preferences: always there.
    pub own: bool,
    /// It keeps the outputs of its workflows (a project).
    pub project: bool,
}

/// The tree as it is on disk: the recent files, the top folders, and what is in every open one.
#[derive(Clone, Debug, Default)]
pub struct Found {
    /// Newest first; the folder of a file whose name is there twice.
    pub recent: Vec<(PathBuf, String, Option<String>)>,
    pub roots: Vec<Root>,
    pub dirs: HashMap<PathBuf, Vec<Entry>>,
}

/// Reads the recent files and the open folders; `own` is the workflows folder and `held` folders that are open
/// whatever the folds say.
pub fn load(ui_dir: &Path, own: &Path, folds: &Folds, held: &[PathBuf]) -> Found {
    let recent: Vec<(String, Option<PathBuf>)> = crate::start::RecentStore::in_dir(ui_dir)
        .load()
        .into_iter()
        .take(RECENT)
        .map(|r| {
            let shipped = crate::start::templates::is_shipped(&r.path);
            (
                crate::start::templates::display_name(Some(&r.path), &r.title, shipped),
                Some(r.path),
            )
        })
        .collect();
    let notes = crate::canvas::tell_apart(&recent);
    let recent = recent
        .into_iter()
        .zip(notes)
        .filter_map(|((name, path), note)| Some((path?, name, note)))
        .collect();
    let root = |path: PathBuf, own: bool| Root {
        name: path.file_name().map_or_else(
            || path.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        ),
        project: path.join(graft_core::project::FILE).is_file(),
        path,
        own,
    };
    let own = docfile::canonical(own);
    let opened = graft_core::project::opened(ui_dir)
        .into_iter()
        .filter(|p| *p != own)
        .map(|p| root(p, false));
    let roots: Vec<Root> = std::iter::once(root(own.clone(), true))
        .chain(opened)
        .collect();
    let mut dirs = HashMap::new();
    let mut todo: Vec<PathBuf> = roots.iter().map(|r| r.path.clone()).collect();
    while let Some(dir) = todo.pop() {
        let list = read_dir(&dir);
        let open = |p: &PathBuf| folds.is_open(&folds::dir(p), false) || held.contains(p);
        todo.extend(
            list.iter()
                .filter(|e| e.folder && open(&e.path))
                .map(|e| e.path.clone()),
        );
        dirs.insert(dir, list);
    }
    Found {
        recent,
        roots,
        dirs,
    }
}

/// A shipped example.
#[derive(Clone, Debug)]
pub struct Example {
    pub path: PathBuf,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
}

impl Example {
    /// The lower-case text the search looks in: the name, the task and the file's own name.
    pub fn key(&self) -> String {
        let file = self.path.file_stem().unwrap_or_default().to_string_lossy();
        format!("{} {} {file}", self.title, self.tags.join(" ")).to_lowercase()
    }
}

/// The title, description and tags of a graph file, read without building the graph.
fn read(path: PathBuf) -> Option<Example> {
    let text = read_bounded(&path, MAX_GRAPH_BYTES, "a workflow").ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    if value.get("format").and_then(|f| f.as_str()) != Some("graft.graph") {
        return None;
    }
    let meta = value.get("meta");
    let text_of = |key: &str| {
        meta.and_then(|m| m.get(key))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_owned()
    };
    let title = crate::start::templates::display_name(Some(&path), &text_of("title"), true);
    let tags = meta.and_then(|m| m.get("tags")).and_then(|t| t.as_array());
    let tags = tags
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    Some(Example {
        path,
        title,
        description: text_of("description"),
        tags,
    })
}

/// The graphs of the examples folder, in the form documents are opened under.
pub fn examples() -> Vec<Example> {
    let dir = crate::start::templates::examples_dir();
    let files = dir.as_deref().map(read_dir).unwrap_or_default();
    files
        .into_iter()
        .filter(|e| !e.folder)
        .filter_map(|e| read(docfile::canonical(e.path)))
        .collect()
}
