//! Reading graphs from files and PNGs, and parsing `--input` / `--set` arguments.

use crate::exit::{CliError, CliResult};
use graft_graph::GraphDoc;
use std::{collections::BTreeMap, path::Path};

pub fn is_png(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
}

/// The graph embedded in a Graft PNG, as text: with its files' paths when this computer made the picture.
pub fn png_graph_text(path: &Path) -> CliResult<String> {
    let data = crate::engine::load_config()?.data_dir;
    graft_engine::Records::open(data.join("output-records"), false)
        .graph_of_picture(path)
        .map_err(|e| CliError::failed(format!("{}: {e}", path.display())))?
        .ok_or_else(|| CliError::failed(format!("{} carries no Graft graph", path.display())))
}

/// A graph file, or the graph restored from a PNG (with a fresh graph id, like opening it).
pub fn load_graph(path: &Path) -> CliResult<GraphDoc> {
    if is_png(path) {
        let text = png_graph_text(path)?;
        return Ok(parse(&text, path)?.with_new_id());
    }
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
    {
        return Err(CliError::failed(format!(
            "{} is a workflow bundle: unpack it with `graft graph import {}`, then use the workflow.graft it prints",
            path.display(),
            path.display()
        )));
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| CliError::failed(format!("{}: {e}", path.display())))?;
    let doc = parse(&text, path)?;
    Ok(anchor_files(doc, path))
}

/// Relative input files of a graph read from a file (node values and interface defaults) are relative
/// to that file's folder (a bundle's `inputs/…`), not to where the command runs: they are made absolute
/// when the file is there.
fn anchor_files(doc: GraphDoc, path: &Path) -> GraphDoc {
    let Some(dir) = std::path::absolute(path)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    else {
        return doc;
    };
    let Ok(mut value) = serde_json::to_value(&doc) else {
        return doc;
    };
    fn walk(v: &mut serde_json::Value, dir: &Path, in_value: bool) {
        match v {
            serde_json::Value::Object(map) => {
                if in_value && let Some(serde_json::Value::String(p)) = map.get_mut("path") {
                    let candidate = dir.join(&*p);
                    if Path::new(p.as_str()).is_relative() && candidate.is_file() {
                        *p = candidate.to_string_lossy().into_owned();
                    }
                }
                for (k, child) in map.iter_mut() {
                    walk(child, dir, in_value || k == "value" || k == "default");
                }
            }
            serde_json::Value::Array(items) => {
                items.iter_mut().for_each(|c| walk(c, dir, in_value))
            }
            _ => {}
        }
    }
    walk(&mut value, &dir, false);
    serde_json::from_value(value).unwrap_or(doc)
}

fn parse(text: &str, path: &Path) -> CliResult<GraphDoc> {
    GraphDoc::load(text).map_err(|e| CliError::failed(format!("{}: {e}", path.display())))
}

/// A command-line value: JSON when it parses (numbers, booleans, lists, quoted text), else plain text.
fn value(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap_or_else(|_| serde_json::Value::String(text.to_owned()))
}

fn split<'a>(arg: &'a str, flag: &str, shape: &str) -> CliResult<(&'a str, &'a str)> {
    arg.split_once('=')
        .filter(|(k, _)| !k.is_empty())
        .ok_or_else(|| CliError::usage(format!("{flag} {arg:?}: expected {shape}")))
}

/// A file given on the command line (`{"path": "photo.png"}`) is relative to where the command
/// runs, like any shell argument: made absolute when the file is there.
fn from_cwd(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(serde_json::Value::String(p)) = v.as_object_mut().and_then(|m| m.get_mut("path"))
        && Path::new(p.as_str()).is_relative()
        && let Ok(abs) = std::path::absolute(&*p)
        && abs.exists()
    {
        *p = abs.to_string_lossy().into_owned();
    }
    v
}

pub fn inputs(args: &[String]) -> CliResult<BTreeMap<graft_types::PortName, serde_json::Value>> {
    args.iter()
        .map(|a| split(a, "--input", "name=value").map(|(k, v)| (k.into(), from_cwd(value(v)))))
        .collect()
}

pub fn sets(args: &[String]) -> CliResult<Vec<(String, serde_json::Value)>> {
    args.iter()
        .map(|a| {
            let (k, v) = split(a, "--set", "node:port=<json>")?;
            if !k.contains(':') {
                return Err(CliError::usage(format!(
                    "--set {a:?}: expected node:port=<json>"
                )));
            }
            Ok((k.to_owned(), from_cwd(value(v))))
        })
        .collect()
}

pub fn cache_mode(s: &str) -> CliResult<graft_core::CacheMode> {
    match s {
        "use" => Ok(graft_core::CacheMode::Use),
        "refresh" => Ok(graft_core::CacheMode::Refresh),
        "off" => Ok(graft_core::CacheMode::Off),
        _ => Err(CliError::usage(format!(
            "--cache {s:?}: expected use, refresh or off"
        ))),
    }
}

/// Folders the graph's nodes read (a `folder` widget on a node that is not an output node): a relative one
/// written in the file is relative to the file's folder, like its input files; one given with `--set` is
/// relative to where the command runs, like any shell argument. Both are made absolute here. An output
/// node's folder is left as written: a relative one is inside the outputs folder.
pub async fn anchor_folders(
    api: &dyn graft_core::EngineApi,
    request: &mut graft_core::RunRequest,
    path: &Path,
) {
    let graft_core::RunRequest { source, set, .. } = request;
    let graft_core::GraphSource::Graph { graph, .. } = source else {
        return;
    };
    let Some(dir) = std::path::absolute(path)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    else {
        return;
    };
    let cwd = std::env::current_dir().ok();
    let ids: Vec<graft_types::NodeId> = graph.nodes.keys().cloned().collect();
    for id in ids {
        let Some(node) = graph.nodes.get_mut(&id) else {
            continue;
        };
        let Ok(spec) = api.describe_node(node.ty.clone()).await else {
            continue;
        };
        if spec.output_node {
            continue;
        }
        let folders = spec
            .inputs
            .iter()
            .filter(|p| matches!(p.widget, Some(graft_types::WidgetHint::Folder {})));
        for port in folders {
            if let Some(graft_graph::Input::Const { value }) = node.inputs.get_mut(&port.name) {
                anchor_folder(value, &dir);
            }
            let target = format!("{}:{}", id.0, port.name.as_str());
            for (_, value) in set.iter_mut().filter(|(t, _)| *t == target) {
                if let Some(cwd) = &cwd {
                    anchor_folder(value, cwd);
                }
            }
        }
    }
}

/// The files and folders a workflow names that are not in the folder its own file `path` is in, each once: a run from the
/// command line reads them without a question. What the command itself sets is not among them, and what only the run
/// makes up is not known here.
pub async fn outside_files(
    api: &dyn graft_core::EngineApi,
    request: &graft_core::RunRequest,
    path: &Path,
) -> Vec<String> {
    use graft_graph::Input;
    use graft_types::{FileRef, Reach, reach};
    let graft_core::GraphSource::Graph { graph, .. } = &request.source else {
        return Vec::new();
    };
    let Some(dir) = std::path::absolute(path)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    else {
        return Vec::new();
    };
    fn files(v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::Array(items) => items.iter().for_each(|v| files(v, out)),
            serde_json::Value::Object(map) => {
                // A model is named by its place in the library, not by a path.
                out.extend(map.get("path").and_then(|p| p.as_str()).map(str::to_owned));
            }
            _ => {}
        }
    }
    let mut named = Vec::new();
    let root = graph
        .nodes
        .iter()
        .map(|(id, n)| (Some(id), n, &graph.nodes));
    let inner = graph.subgraphs.values();
    let inner = inner.flat_map(|s| s.nodes.iter().map(|(_, n)| (None, n, &s.nodes)));
    for (id, node, beside) in root.chain(inner) {
        let spec = api.describe_node(node.ty.clone()).await.ok();
        for (port, input) in &node.inputs {
            let target = id.map(|id| format!("{}:{}", id.0, port.as_str()));
            if request.set.iter().any(|(t, _)| Some(t) == target.as_ref()) {
                continue;
            }
            let folder = spec.as_ref().is_some_and(|s| reach::reads_path(s, port));
            let font = spec.as_ref().is_some_and(|s| reach::names_font(s, port));
            let mut text = |v: &serde_json::Value| {
                let text = v
                    .as_str()
                    .filter(|t| folder || (font && reach::font_path(t)));
                let text = text.and_then(graft_types::folder::typed);
                named.extend(text.map(|p| p.to_string_lossy().into_owned()));
            };
            match input {
                Input::Const { value } => {
                    text(value);
                    files(value, &mut named);
                }
                // A text wired in: what the node it comes from holds.
                Input::Link { from } => {
                    let from = beside
                        .get(&from.node)
                        .into_iter()
                        .flat_map(|n| n.inputs.values());
                    for input in from {
                        if let Input::Const { value } = input
                            && value.as_str().is_some_and(FileRef::is_absolute_anywhere)
                        {
                            text(value);
                        }
                    }
                }
            }
        }
    }
    let defaults = graph.subgraphs.values().flat_map(|s| &s.inputs);
    defaults
        .filter_map(|i| i.default.as_ref())
        .for_each(|v| files(v, &mut named));
    let assets = graph.assets.values().flat_map(|a| &a.files);
    named.extend(assets.filter_map(|f| f.path.clone()));
    let inside = Reach::new(Some(&dir), []);
    let whole = named.iter().map(|p| {
        FileRef {
            path: p.clone(),
            sha256: None,
        }
        .resolve_in(&dir)
    });
    let outside: std::collections::BTreeSet<String> = whole
        .flat_map(|p| {
            let mut all = inside.named_outside(&p);
            all.extend((!inside.holds(&p)).then_some(p));
            all
        })
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    outside.into_iter().collect()
}

/// A relative folder text as the folder of that name inside `dir`.
fn anchor_folder(value: &mut serde_json::Value, dir: &Path) {
    if let Some(text) = value.as_str()
        && let Some(folder) = graft_types::folder::typed(text)
        && folder.is_relative()
        && let Ok(abs) = graft_types::folder::resolve(dir, text)
    {
        *value = serde_json::Value::String(abs.to_string_lossy().into_owned());
    }
}
