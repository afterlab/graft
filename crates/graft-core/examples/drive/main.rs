//! Engine facade transcripts, on the CPU with the diagnostic worker plugin.
//!
//! `cargo run -p graft-core --example drive -- [scenario…]`; scenarios (default: all, in this order):
//! `config` (the layers and which one won), `sdxl` (the SDXL example opened with its models missing:
//! diagnostics, a refused run), `docs` (edits from three origins, selection, undo/redo, events),
//! `run` (a primitives graph, then a diagnostic-worker graph twice with events printed), `oom` (an out-of-memory failure, its one-click fix applied to the open document), `recovery`
//! (autosave file, a "crash", restore), `recipes` (the recipes folder and its watcher), `approvals`
//! (the headless policy through real runs and direct requests), `keychain` (store, read back, delete a
//! dummy secret), `tabs` (several open documents, each with its own history; active; close),
//! `subgraph` (a plugin subgraph node compiled: FaceDetailer, optional ports), `previews` (PreviewText and PreviewAny, `node_outputs` events), `saveimage` (core SaveImage's pattern-typed files: concrete mime, the finished manifest embedded), `portable` (inputs stored relative on save, a moved folder, `file.missing` and Locate), `bundle`
//! (export and import of a workflow with its inputs, zip and folder; refusals). Uses `GRAFT_DATA_DIR` and `GRAFT_OUTPUT_DIR`; run with `CUDA_VISIBLE_DEVICES=`.

mod files;
mod mergepick;
mod previews;
mod saveimage;
mod scenarios;
mod subgraph;
mod support;

use support::say;

const ALL: [&str; 15] = [
    "config",
    "sdxl",
    "subgraph",
    "docs",
    "tabs",
    "portable",
    "bundle",
    "run",
    "previews",
    "saveimage",
    "oom",
    "recovery",
    "recipes",
    "approvals",
    "keychain",
];

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let picked: Vec<&str> = args.iter().map(String::as_str).collect();
    let run: Vec<&str> = if picked.is_empty() {
        ALL.to_vec()
    } else {
        picked
    };
    say(format!(
        "CUDA_VISIBLE_DEVICES={:?}",
        std::env::var("CUDA_VISIBLE_DEVICES").ok()
    ));
    for name in run {
        println!("\n=== {name} ===");
        match name {
            "config" => scenarios::layers(),
            "sdxl" => scenarios::sdxl().await,
            "subgraph" => subgraph::subgraph().await,
            "docs" => scenarios::docs().await,
            "tabs" => files::tabs().await,
            "portable" => files::portable().await,
            "bundle" => files::bundle().await,
            "run" => scenarios::run().await,
            "previews" => previews::previews().await,
            "saveimage" => saveimage::saveimage().await,
            "mergepick" => mergepick::mergepick().await,
            "oom" => scenarios::oom().await,
            "recovery" => scenarios::recovery().await,
            "recipes" => scenarios::recipes().await,
            "approvals" => scenarios::approvals().await,
            "keychain" => scenarios::keychain().await,
            other => anyhow::bail!("unknown scenario {other:?}; known: {ALL:?}"),
        }
    }
    Ok(())
}
