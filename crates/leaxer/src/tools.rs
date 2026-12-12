//! The smaller subcommands: validate, nodes, models, env, graph.

use crate::{
    cli::{EnvCmd, GraphCmd, ModelsCmd, NodesCmd},
    diag,
    engine::{self, Mode},
    exit::{self, CliError, CliResult},
    graph_io,
};
use leaxer_core::{graph::GraphDoc, GraphSource, ModelQuery, NodeQuery};
use std::path::{Path, PathBuf};

fn print_json<T: serde::Serialize>(value: &T) {
    println!("{}", serde_json::to_string_pretty(value).unwrap_or_default());
}

pub async fn validate(graph: PathBuf, json: bool) -> CliResult {
    let doc = graph_io::load_graph(&graph)?;
    let session = engine::open(Mode::Auto, false, "leaxer validate", engine::load_config()?).await?;
    let result = session.api.validate(GraphSource::Graph { graph: doc }).await;
    session.close().await;
    let diagnostics = result?;
    diag::print(&diagnostics, json);
    Ok(if diagnostics.has_errors() { exit::INVALID } else { exit::OK })
}

pub async fn nodes(cmd: NodesCmd) -> CliResult {
    let session = engine::open(Mode::Auto, false, "leaxer nodes", engine::load_config()?).await?;
    let result = match cmd {
        NodesCmd::List { json } => session.api.search_nodes(NodeQuery::default()).await.map(|nodes| {
            if json {
                print_json(&nodes);
            } else {
                for n in nodes {
                    println!("{}\t{}\t{}", n.ty, n.category, n.title);
                }
            }
        }),
        NodesCmd::Describe { ty } => {
            let ty = ty.parse().map_err(|e| CliError::usage(format!("{ty:?}: not a node type id ({e})")))?;
            session.api.describe_node(ty).await.map(|spec| print_json(&spec))
        }
    };
    session.close().await;
    Ok(result.map(|()| exit::OK)?)
}

pub async fn models(cmd: ModelsCmd) -> CliResult {
    let config = engine::load_config()?;
    match cmd {
        ModelsCmd::Hash { file } => {
            let sha = leaxer_registry::hash_file(&file, None).map_err(|e| CliError::failed(format!("{}: {e}", file.display())))?;
            println!("{sha}");
            Ok(exit::OK)
        }
        ModelsCmd::Scan => {
            let session = engine::open(Mode::Auto, false, "leaxer models", config).await?;
            let Some(local) = session.local.clone() else {
                session.close().await;
                println!("the running engine keeps the model index current by itself (it watches the model folders)");
                return Ok(exit::OK);
            };
            let report = local.scan_models().await;
            session.close().await;
            let r = report?;
            println!("{} files: {} new, {} changed, {} removed, {} unreadable, {} to hash", r.files, r.new, r.changed, r.removed, r.unreadable, r.pending_hash);
            Ok(exit::OK)
        }
        ModelsCmd::List { kind, json } => {
            let session = engine::open(Mode::Auto, false, "leaxer models", config).await?;
            let models = session.api.list_models(ModelQuery { kind, ..ModelQuery::default() }).await;
            session.close().await;
            let models = models?;
            if json {
                print_json(&models);
            }
            for m in models.iter().filter(|_| !json) {
                let text = |v: &dyn erased::Text| v.text();
                println!("{}\t{}\t{}\t{} MiB", m.name, text(&m.detected.kind), m.detected.arch.as_ref().map(|a| text(a)).unwrap_or_default(), m.size >> 20);
            }
            Ok(exit::OK)
        }
    }
}

/// Display text of the registry's string newtypes without naming each type.
mod erased {
    pub trait Text {
        fn text(&self) -> String;
    }
    impl<T: serde::Serialize> Text for T {
        fn text(&self) -> String {
            match serde_json::to_value(self) {
                Ok(serde_json::Value::String(s)) => s,
                Ok(other) => other.to_string(),
                Err(_) => String::new(),
            }
        }
    }
}

pub async fn env(cmd: EnvCmd) -> CliResult {
    crate::env_cmd::run(cmd).await
}

pub async fn graph(cmd: GraphCmd) -> CliResult {
    match cmd {
        GraphCmd::FromPng { png, o } => {
            let doc = GraphDoc::load(&graph_io::png_graph_text(&png)?).map_err(|e| CliError::failed(format!("{}: {e}", png.display())))?;
            write_graph(&doc, &o)?;
            eprintln!("wrote {}", o.display());
            Ok(exit::OK)
        }
        GraphCmd::Migrate { input, o } => {
            let mut doc = graph_io::load_graph(&input)?;
            let local = engine::local_only(engine::load_config()?)?;
            let rewritten = leaxer_graph::migrate_document(&mut doc, &*local.registry());
            local.shutdown().await;
            eprintln!("{} node(s) migrated", rewritten.len());
            match o {
                Some(o) => write_graph(&doc, &o)?,
                None => println!("{}", doc.to_json_pretty()),
            }
            Ok(exit::OK)
        }
    }
}

fn write_graph(doc: &GraphDoc, path: &Path) -> CliResult<()> {
    std::fs::write(path, doc.to_json_pretty()).map_err(|e| CliError::failed(format!("{}: {e}", path.display())))
}
