//! `cargo xtask schema [all|core|workers]`: write the committed schemas under `protocol/`. Each lane
//! regenerates the schemas of its own types in the commit that changes them (core: plugin manifest,
//! graph, edit transaction; workers: worker protocol); `schema all` rewrites them all.
//! `cargo xtask python-protocol [check]`: generate (or verify) the Python protocol module from the schema.
//! `cargo xtask check-tokens`: raw design literals check (`tokens.rs`, owned by the app lane).
//! `cargo xtask check-manifest <file>`: parse a generated plugin manifest with the Rust types.
//! `cargo xtask check-graph <file>`: parse a graph document with the Rust types.
//! `cargo xtask check-packs`: every built-in pack (pyproject.toml and manifest) has the app's version.

mod pyproto;
mod tokens;

use std::{
    fs,
    path::{Path, PathBuf},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn write_schema(name: &str, schema: schemars::Schema) -> anyhow::Result<()> {
    let path = root().join("protocol").join(name);
    fs::create_dir_all(path.parent().expect("protocol dir"))?;
    fs::write(&path, serde_json::to_string_pretty(&schema)? + "\n")?;
    println!("wrote {}", path.strip_prefix(root())?.display());
    Ok(())
}

fn schema(which: &str) -> anyhow::Result<()> {
    let (core, workers) = match which {
        "all" => (true, true),
        "core" => (true, false),
        "workers" => (false, true),
        _ => anyhow::bail!("schema set must be all, core or workers"),
    };
    if workers {
        write_schema("worker.schema.json", graft_protocol::worker_schema())?;
    }
    if core {
        write_schema(
            "plugin-manifest.schema.json",
            schemars::schema_for!(graft_types::PluginManifest),
        )?;
        write_schema(
            "graph.schema.json",
            schemars::schema_for!(graft_graph::GraphDoc),
        )?;
        write_schema(
            "edit-transaction.schema.json",
            schemars::schema_for!(graft_graph::Transaction),
        )?;
    }
    Ok(())
}

/// Parse a generated `graft-plugin.json` with the Rust types (SDK ↔ host agreement).
fn check_manifest(path: &str) -> anyhow::Result<()> {
    let m: graft_types::PluginManifest = serde_json::from_str(&fs::read_to_string(path)?)?;
    println!(
        "{} {}: {} node(s), manifest_hash {}",
        m.name,
        m.version,
        m.nodes.len(),
        m.manifest_hash
    );
    Ok(())
}

/// Parse a graph document with the Rust types and print a summary (format agreement only; typing
/// and validation belong to `graft validate`).
fn check_graph(path: &str) -> anyhow::Result<()> {
    let g = graft_graph::GraphDoc::from_json(&fs::read_to_string(path)?)?;
    let links = g
        .nodes
        .values()
        .flat_map(|n| n.inputs.values())
        .filter(|i| matches!(i, graft_graph::Input::Link { .. }))
        .count();
    println!(
        "{}: {} nodes, {} links, {} interface inputs",
        g.meta.title,
        g.nodes.len(),
        links,
        g.interface.inputs.len()
    );
    Ok(())
}

/// A pack's version says which app it came with: plugins and documents that require `graft.core ^0.1` mean it.
fn check_packs(root: &Path) -> anyhow::Result<()> {
    let app = env!("CARGO_PKG_VERSION");
    let (mut checked, mut wrong) = (0, Vec::new());
    let mut packs: Vec<PathBuf> = fs::read_dir(root.join("python/plugins"))?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    packs.sort();
    for pack in packs
        .iter()
        .filter(|p| p.join("graft-plugin.json").is_file())
    {
        checked += 1;
        let manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(pack.join("graft-plugin.json"))?)?;
        let project = fs::read_to_string(pack.join("pyproject.toml"))?;
        let project = project.lines().find_map(|l| {
            let value = l.strip_prefix("version")?.trim_start().strip_prefix('=')?;
            Some(value.trim().trim_matches('"').to_owned())
        });
        let found = [
            ("graft-plugin.json", manifest["version"].as_str()),
            ("pyproject.toml", project.as_deref()),
        ];
        for (file, version) in found.into_iter().filter(|(_, v)| *v != Some(app)) {
            let file = pack.strip_prefix(root)?.join(file);
            let version = version.unwrap_or("no version");
            wrong.push(format!("{}: {version}", file.display()));
        }
    }
    anyhow::ensure!(checked > 0, "no built-in pack found");
    anyhow::ensure!(
        wrong.is_empty(),
        "the app is {app}, and these packs are not:\n{}",
        wrong.join("\n")
    );
    println!("{checked} packs have the app's version {app}");
    Ok(())
}

const USAGE: &str = "usage: cargo xtask <schema [all|core|workers] | python-protocol [check] | check-tokens | check-manifest <file> | check-graph <file> | check-packs>";

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["-h" | "--help" | "help"] => {
            println!("{USAGE}");
            Ok(())
        }
        ["schema"] => schema("all"),
        ["schema", which] => schema(which),
        ["python-protocol"] => pyproto::run(&root(), false),
        ["python-protocol", "check"] => pyproto::run(&root(), true),
        ["check-tokens"] => tokens::check(&root()),
        ["check-manifest", path] => check_manifest(path),
        ["check-graph", path] => check_graph(path),
        ["check-packs"] => check_packs(&root()),
        _ => anyhow::bail!(USAGE),
    }
}
