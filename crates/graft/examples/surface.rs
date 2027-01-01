//! Prints what the program promises for 0.1.x as JSON: its command line, the MCP tools, what both answer, and every
//! built-in node as the registry resolves it (the Rust packs, the Python packs of this checkout and their subgraph nodes).
//! `tools/freeze.py` compares it with the frozen snapshots.
//!
//!     cargo run -p graft --example surface

#[allow(dead_code)]
#[path = "../src/cli.rs"]
mod cli;
#[allow(dead_code)]
#[path = "../src/diag.rs"]
mod diag;
#[allow(dead_code)]
#[path = "../src/exit.rs"]
mod exit;
#[allow(dead_code)]
#[path = "../src/json_out.rs"]
mod json_out;

use clap::{Arg, ArgAction, Command, CommandFactory};
use graft_core::types::{ArchId, FileRef, ModelRef, PluginManifest, SeedSpec};
use graft_registry::NodeRegistry;
use serde_json::{Map, Value, json};
use std::path::PathBuf;

/// `--yes`, `-o` for an option that has only a short name, `<GRAPH>` for an argument given by its place.
fn arg_name(arg: &Arg) -> String {
    match (arg.get_long(), arg.get_short()) {
        (Some(long), _) => format!("--{long}"),
        (None, Some(short)) => format!("-{short}"),
        (None, None) => format!("<{}>", arg.get_id().as_str().to_uppercase()),
    }
}

fn argument(arg: &Arg) -> Value {
    let mut out = Map::new();
    if let Some(place) = arg.get_index() {
        out.insert("place".into(), json!(place));
    }
    if let (Some(_), Some(short)) = (arg.get_long(), arg.get_short()) {
        out.insert("short".into(), json!(format!("-{short}")));
    }
    if let Some(names) = arg.get_all_aliases() {
        let names: Vec<String> = names.iter().map(|n| format!("--{n}")).collect();
        out.insert("aliases".into(), json!(names));
    }
    out.insert("value".into(), json!(arg.get_action().takes_values()));
    let many = arg.get_num_args().is_some_and(|n| n.max_values() > 1);
    if many || matches!(arg.get_action(), ArgAction::Append) {
        out.insert("many".into(), json!(true));
    }
    if arg.is_required_set() {
        out.insert("required".into(), json!(true));
    }
    if arg.get_action().takes_values() {
        if let Some(value) = arg.get_default_values().first() {
            out.insert("default".into(), json!(value.to_string_lossy()));
        }
        let choices = arg.get_possible_values();
        if !choices.is_empty() {
            let names: Vec<&str> = choices.iter().map(|c| c.get_name()).collect();
            out.insert("choices".into(), json!(names));
        }
    }
    Value::Object(out)
}

fn commands(at: &str, command: &Command, out: &mut Map<String, Value>) {
    let args: Map<String, Value> = command
        .get_arguments()
        .filter(|a| {
            use ArgAction::{Help, HelpLong, HelpShort, Version};
            !matches!(a.get_action(), Help | HelpLong | HelpShort | Version)
        })
        .map(|a| (arg_name(a), argument(a)))
        .collect();
    let aliases: Vec<&str> = command.get_all_aliases().collect();
    let mut entry = json!({ "args": args });
    if !aliases.is_empty() {
        entry["aliases"] = json!(aliases);
    }
    out.insert(at.to_owned(), entry);
    for sub in command.get_subcommands().filter(|s| s.get_name() != "help") {
        commands(&format!("{at} {}", sub.get_name()), sub, out);
    }
}

struct NoModels;
impl graft_core::graph::ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

/// The manifests with every node in `nodes`, the subgraph nodes with the ports their document gives them.
fn packs() -> Vec<PluginManifest> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins");
    let builtin = vec![graft_std::std_manifest(), graft_std::flow_manifest()];
    let registry = NodeRegistry::load(builtin, &[root]).expect("the packs of this checkout");
    assert!(registry.disabled().is_empty(), "{:?}", registry.disabled());
    let graphs = registry.subgraph_specs(&NoModels);
    let mut out = Vec::new();
    for plugin in registry.plugins() {
        let mut m = (*plugin.manifest).clone();
        for s in &m.subgraph_nodes {
            let spec = graphs.iter().find(|(p, g)| *p == m.name && g.id == s.id);
            let (_, spec) = spec.unwrap_or_else(|| panic!("{}/{} has no spec", m.name, s.id));
            m.nodes.push((**spec).clone());
        }
        out.push(m);
    }
    out
}

fn main() {
    let mut command = cli::Cli::command();
    command.build();
    let mut cli = Map::new();
    commands("graft", &command, &mut cli);
    let tools: Map<String, Value> = graft_mcp::tools::static_tools()
        .into_iter()
        .map(|t| (t.name.to_string(), json!(*t.input_schema)))
        // What it takes is the promise; a client is told the rare edits in words.
        .chain([
            (
                "edit_graph".to_owned(),
                graft_mcp::tools::whole_edit_graph_schema(),
            ),
            (
                "set_selection".to_owned(),
                graft_mcp::tools::whole_set_selection_schema(),
            ),
        ])
        .collect();
    let versions = json!({
        "graph": graft_core::graph::GraphDoc::new("").version,
        "plugin-manifest": graft_core::types::MANIFEST_VERSION,
        "worker protocol": graft_protocol::PROTOCOL_VERSION.0,
    });
    let prints: Map<String, Value> = json_out::schemas()
        .into_iter()
        .map(|(command, schema)| (command.to_owned(), schema.to_value()))
        .collect();
    let values = json!({
        "model": json_out::schema::<ModelRef>(), "file": json_out::schema::<FileRef>(), "seed": json_out::schema::<SeedSpec>(),
    });
    let surface = json!({
        "cli": cli, "mcp": tools, "packs": packs(), "versions": versions, "values": values,
        "prints": prints, "answers": graft_mcp::results::schemas(), "exit_codes": json!(exit::CODES.into_iter().collect::<std::collections::BTreeMap<_, _>>()),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&surface).expect("plain JSON")
    );
}
