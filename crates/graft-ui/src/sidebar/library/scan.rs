//! The workflows on disk the Library lists: recent files and the examples folder.

use std::path::{Path, PathBuf};

use crate::editor::{MAX_GRAPH_BYTES, read_bounded};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Recent,
    Example,
}

#[derive(Clone, Debug)]
pub struct Flow {
    pub path: PathBuf,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub source: Source,
}

impl Flow {
    /// The lower-case text the search looks in.
    pub fn key(&self) -> String {
        format!(
            "{} {} {} {}",
            self.title,
            self.description,
            self.tags.join(" "),
            self.path.display()
        )
        .to_lowercase()
    }
}

/// The title, description and tags of a graph file, read without building the graph.
fn read(path: &Path, source: Source) -> Option<Flow> {
    let text = read_bounded(path, MAX_GRAPH_BYTES, "a graph").ok()?;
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
    let mut title = text_of("title");
    if title.is_empty() {
        title = graft_types::docfile::stem(path).unwrap_or_else(|| "Workflow".to_owned());
    }
    let tags = meta
        .and_then(|m| m.get("tags"))
        .and_then(|t| t.as_array())
        .map(|t| {
            t.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    Some(Flow {
        path: path.to_path_buf(),
        title,
        description: text_of("description"),
        tags,
        source,
    })
}

/// The recent files (newest first) and then the examples folder's graphs by name. A file is listed once.
pub fn load(ui_dir: Option<&Path>) -> Vec<Flow> {
    let mut out: Vec<Flow> = Vec::new();
    if let Some(dir) = ui_dir {
        for r in crate::start::RecentStore::in_dir(dir).load() {
            if let Some(flow) = read(&r.path, Source::Recent) {
                out.push(flow);
            }
        }
    }
    if let Some(dir) = crate::start::templates::examples_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map(|rd| rd.filter_map(Result::ok).map(|e| e.path()).collect())
            .unwrap_or_default();
        files.retain(|p| p.extension().is_some_and(|e| e == "graft"));
        files.sort();
        for path in files {
            let path = graft_types::docfile::canonical(path);
            if out.iter().any(|f| f.path == path) {
                continue;
            }
            if let Some(flow) = read(&path, Source::Example) {
                out.push(flow);
            }
        }
    }
    out
}
