//! The starter graphs shipped with the app (`assets/templates/`, embedded) and how one becomes a new
//! document: a fresh id and, where the engine knows model files, real files in place of the
//! placeholder model names.

use graft_graph::{GraphDoc, Input};
use graft_registry::ModelEntry;
use serde_json::Value;

macro_rules! embedded {
    ($($file:literal),* $(,)?) => {
        &[$(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/templates/", $file, ".graft"))),*]
    };
}

const FILES: &[&str] = embedded!["sdxl-text-to-image", "sdxl-vpred", "sdxl-hires-fix", "sdxl-lora", "flux-dev", "flux-schnell"];

#[derive(Clone, Debug)]
pub struct Template {
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub graph: GraphDoc,
    /// Model inputs the template names (kind, arch), for the card's "needs" line.
    pub needs: Vec<String>,
}

/// Every embedded template that parses (a broken one is logged and left out).
pub fn templates() -> Vec<Template> {
    FILES
        .iter()
        .filter_map(|text| match GraphDoc::load(text) {
            Ok(graph) => Some(Template::new(graph)),
            Err(e) => {
                tracing::error!("an embedded template does not load: {e}");
                None
            }
        })
        .collect()
}

fn model_slots(graph: &GraphDoc) -> Vec<(String, String, Option<String>)> {
    let mut out = Vec::new();
    for node in graph.nodes.values() {
        for (port, input) in &node.inputs {
            if let Input::Const { value } = input
                && let (Some(kind), Some(_)) = (value.get("kind").and_then(Value::as_str), value.get("name")) {
                    out.push((port.to_string(), kind.to_owned(), value.get("arch").and_then(Value::as_str).map(str::to_owned)));
                }
        }
    }
    out
}

impl Template {
    fn new(graph: GraphDoc) -> Self {
        let mut needs: Vec<String> = Vec::new();
        for (_, kind, arch) in model_slots(&graph) {
            let label = match arch {
                Some(a) => format!("{} {}", crate::models::arch_label(&a), crate::display::words(&kind)),
                None => crate::display::words(&kind),
            };
            if !needs.contains(&label) {
                needs.push(label);
            }
        }
        Self { title: graph.meta.title.clone(), description: graph.meta.description.clone(), tags: graph.meta.tags.clone(), needs, graph }
    }

    /// A new document from the template: fresh id, model slots filled from `models` where a
    /// supported file of the right kind and architecture exists.
    pub fn instantiate(&self, models: &[ModelEntry]) -> GraphDoc {
        let mut graph = self.graph.clone();
        graph.id = uuid::Uuid::now_v7().to_string();
        graft_registry::fill_open_slots(&mut graph, models);
        graph
    }
}

/// The folder of shipped example workflows: beside the Python root `GRAFT_PYTHON_ROOT` names, beside the
/// program (`examples`, `../share/graft/examples`, a few levels up in a checkout), else the source tree's.
pub fn examples_dir() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let here = exe.parent()?;
    // Beside a Python root named by GRAFT_PYTHON_ROOT first (a checkout's, or the copy an AppImage keeps).
    let root = std::env::var_os("GRAFT_PYTHON_ROOT").map(|r| std::path::PathBuf::from(r).join("../examples"));
    let near = root
        .into_iter()
        .chain(here.ancestors().take(5).map(|d| d.join("examples")))
        .chain([here.join("../share/graft/examples")]);
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    // Plain form (not `\\?\C:\…` on Windows): documents opened from here show and record this path.
    near.chain([source]).find(|d| d.join("sdxl-basic.graft").is_file()).and_then(|d| graft_types::fs_util::canonicalize(&d).ok())
}

/// Where File > Open starts: `dir`, or the examples folder when `dir` is only the working directory (nothing
/// opened or saved yet), so a first-time user finds the examples.
pub fn open_dir(dir: std::path::PathBuf) -> std::path::PathBuf {
    if std::env::current_dir().is_ok_and(|cwd| cwd == dir) { examples_dir().unwrap_or(dir) } else { dir }
}
