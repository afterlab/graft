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
    /// The end of its folder, where another file has the same name (see `tell_apart`).
    pub folder: Option<String>,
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
    // The name tabs give it: the title for an example, the file name for the user's own files.
    let title = crate::start::templates::display_name(
        Some(path),
        &text_of("title"),
        source == Source::Example,
    );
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
        folder: None,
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
        // One file once, however the list wrote its path (a link, a relative or an old form).
        let path = graft_types::docfile::canonical(&r.path);
        if examples.is_some_and(|dir| path.parent() == Some(dir))
            || out.iter().any(|f| f.path == path)
        {
            continue;
        }
        let home = path
            .parent()
            .and_then(project::root_of)
            .and_then(|root| project::read(&root));
        let source = match &home {
            Some(p) => Source::Project(p.path.clone()),
            None => Source::Recent,
        };
        if let Some(flow) = read(&path, source) {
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
    let names: Vec<(String, Option<PathBuf>)> = out
        .iter()
        .map(|f| (f.title.clone(), Some(f.path.clone())))
        .collect();
    for (flow, folder) in out.iter_mut().zip(crate::canvas::tell_apart(&names)) {
        flow.folder = folder;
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

    #[test]
    fn a_file_shows_once_under_its_file_name_and_equal_names_show_their_folder() {
        let dir = std::env::temp_dir().join(format!("graft-names-{}", std::process::id()));
        let dir = {
            std::fs::create_dir_all(&dir).unwrap();
            graft_types::fs_util::canonicalize(&dir).unwrap()
        };
        let (ui, examples) = (dir.join("ui"), dir.join("examples"));
        let (one, two) = (dir.join("client a"), dir.join("client b"));
        for d in [&examples, &one, &two] {
            std::fs::create_dir_all(d).unwrap();
        }
        let graph = |path: PathBuf, title: &str| {
            std::fs::write(
                &path,
                format!(r#"{{"format":"graft.graph","meta":{{"title":"{title}"}}}}"#),
            )
            .unwrap();
            path
        };
        let (a, b) = (
            graph(one.join("poster.graft"), "Lighthouse"),
            graph(two.join("poster.graft"), "Lighthouse"),
        );
        let example = graph(examples.join("krea-raw.graft"), "Krea Raw");
        let store = crate::start::RecentStore::in_dir(&ui);
        store.push(&a, "");
        store.push(&b, "");
        store.push(&example, "");
        // The same file once more, written as a path with a detour in it.
        let detour = one.join("..").join("client a").join("poster.graft");
        let mut list = store.load();
        list.push(crate::start::Recent {
            path: detour,
            title: String::new(),
            opened: 0,
        });
        std::fs::write(ui.join("recent.json"), serde_json::to_vec(&list).unwrap()).unwrap();
        let (flows, _) = load_from(Some(&ui), Some(&examples));
        let shown: Vec<_> = flows
            .iter()
            .map(|f| (f.title.as_str(), f.folder.as_deref()))
            .collect();
        assert_eq!(
            shown,
            [
                ("poster", Some("client b")),
                ("poster", Some("client a")),
                ("Krea Raw", None)
            ],
            "your files by file name, a file once, equal names with their folder, an example by its title"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
