//! Reading graphs from files and PNGs, and parsing `--input` / `--set` arguments.

use crate::exit::{CliError, CliResult};
use leaxer_graph::GraphDoc;
use std::{collections::BTreeMap, path::Path};

pub fn is_png(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))
}

/// The graph embedded in a Leaxer PNG, as text.
pub fn png_graph_text(path: &Path) -> CliResult<String> {
    leaxer_engine::png_meta::graph_from_png(path)
        .map_err(|e| CliError::failed(format!("{}: {e}", path.display())))?
        .ok_or_else(|| CliError::failed(format!("{} carries no Leaxer graph", path.display())))
}

/// A graph file, or the graph restored from a PNG (with a fresh graph id, like opening it).
pub fn load_graph(path: &Path) -> CliResult<GraphDoc> {
    if is_png(path) {
        let text = png_graph_text(path)?;
        return Ok(parse(&text, path)?.with_new_id());
    }
    let text = std::fs::read_to_string(path).map_err(|e| CliError::failed(format!("{}: {e}", path.display())))?;
    parse(&text, path)
}

fn parse(text: &str, path: &Path) -> CliResult<GraphDoc> {
    GraphDoc::load(text).map_err(|e| CliError::failed(format!("{}: {e}", path.display())))
}

/// A command-line value: JSON when it parses (numbers, booleans, lists, quoted text), else plain text.
fn value(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap_or_else(|_| serde_json::Value::String(text.to_owned()))
}

fn split<'a>(arg: &'a str, flag: &str, shape: &str) -> CliResult<(&'a str, &'a str)> {
    arg.split_once('=').filter(|(k, _)| !k.is_empty()).ok_or_else(|| CliError::usage(format!("{flag} {arg:?}: expected {shape}")))
}

pub fn inputs(args: &[String]) -> CliResult<BTreeMap<leaxer_types::PortName, serde_json::Value>> {
    args.iter()
        .map(|a| split(a, "--input", "name=value").map(|(k, v)| (k.into(), value(v))))
        .collect()
}

pub fn sets(args: &[String]) -> CliResult<Vec<(String, serde_json::Value)>> {
    args.iter()
        .map(|a| {
            let (k, v) = split(a, "--set", "node:port=<json>")?;
            if !k.contains(':') {
                return Err(CliError::usage(format!("--set {a:?}: expected node:port=<json>")));
            }
            Ok((k.to_owned(), value(v)))
        })
        .collect()
}

pub fn cache_mode(s: &str) -> CliResult<leaxer_core::CacheMode> {
    match s {
        "use" => Ok(leaxer_core::CacheMode::Use),
        "refresh" => Ok(leaxer_core::CacheMode::Refresh),
        "off" => Ok(leaxer_core::CacheMode::Off),
        _ => Err(CliError::usage(format!("--cache {s:?}: expected use, refresh or off"))),
    }
}
