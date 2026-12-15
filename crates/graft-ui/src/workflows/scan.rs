//! The workflows on disk the Workflows panel lists: recent files, the project folders and the examples folder.

use graft_core::project::{self, Project};
use std::path::{Path, PathBuf};

use crate::editor::{MAX_GRAPH_BYTES, read_bounded};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Recent,
    /// A workflow file inside the project folder at this path.
    Project(PathBuf),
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

/// The graph files directly in `dir`, by name, in the form documents are opened under.
fn graphs(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(Result::ok).map(|e| e.path()).collect())
        .unwrap_or_default();
    files.retain(|p| p.extension().is_some_and(|e| e == "graft"));
    files.sort();
    files
        .into_iter()
        .map(graft_types::docfile::canonical)
        .collect()
}

/// The user's recent files (newest first), the graphs of every project folder and the examples folder's graphs
/// by name, each file once: a recent file of a project is listed with its project, first, and a recent example
/// with the examples. Also the projects: the registered ones, then those holding a recent file.
pub fn load(ui_dir: Option<&Path>) -> (Vec<Flow>, Vec<Project>) {
    load_from(ui_dir, crate::start::templates::examples_dir().as_deref())
}

fn load_from(ui_dir: Option<&Path>, examples: Option<&Path>) -> (Vec<Flow>, Vec<Project>) {
    let mut out: Vec<Flow> = Vec::new();
    let mut projects = ui_dir.map(project::registered).unwrap_or_default();
    let recent = ui_dir.map(|dir| crate::start::RecentStore::in_dir(dir).load());
    for r in recent.into_iter().flatten() {
        if examples.is_some_and(|dir| r.path.parent() == Some(dir)) {
            continue;
        }
        let home = r
            .path
            .parent()
            .and_then(project::root_of)
            .and_then(|root| project::read(&root));
        let source = match &home {
            Some(p) => Source::Project(p.path.clone()),
            None => Source::Recent,
        };
        if let Some(flow) = read(&r.path, source) {
            projects.extend(home.filter(|p| !projects.iter().any(|q| q.path == p.path)));
            out.push(flow);
        }
    }
    for p in &projects {
        for path in graphs(&p.path) {
            if !out.iter().any(|f| f.path == path) {
                out.extend(read(&path, Source::Project(p.path.clone())));
            }
        }
    }
    for path in examples.map(graphs).unwrap_or_default() {
        if !out.iter().any(|f| f.path == path) {
            out.extend(read(&path, Source::Example));
        }
    }
    (out, projects)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_listed_once_with_its_project_or_the_examples() {
        let dir = std::env::temp_dir().join(format!("graft-flows-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir = graft_types::fs_util::canonicalize(&dir).unwrap();
        let (ui, shoot, examples) = (dir.join("ui"), dir.join("shoot"), dir.join("examples"));
        std::fs::create_dir_all(&examples).unwrap();
        project::create(&shoot, "Shoot").unwrap();
        project::register(&ui, &shoot).unwrap();
        let graph = |path: PathBuf| {
            std::fs::write(&path, r#"{"format":"graft.graph","meta":{}}"#).unwrap();
            path
        };
        let (own, in_project) = (graph(dir.join("own.graft")), graph(shoot.join("b.graft")));
        graph(shoot.join("a.graft"));
        let example = graph(examples.join("e.graft"));
        let store = crate::start::RecentStore::in_dir(&ui);
        for path in [&own, &in_project, &example] {
            store.push(path, "");
        }
        let (flows, projects) = load_from(Some(&ui), Some(&examples));
        assert_eq!(projects.len(), 1);
        let home = Source::Project(projects[0].path.clone());
        let listed: Vec<_> = flows
            .iter()
            .map(|f| (f.title.as_str(), f.source.clone()))
            .collect();
        assert_eq!(
            listed,
            [
                ("b", home.clone()),
                ("own", Source::Recent),
                ("a", home),
                ("e", Source::Example)
            ]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
