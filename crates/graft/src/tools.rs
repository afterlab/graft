//! The smaller subcommands: validate, nodes, models, env, graph.

use crate::{
    cli::{EnvCmd, GraphCmd, ModelsCmd, NodesCmd},
    diag,
    engine::{self, Mode},
    exit::{self, CliError, CliResult},
    graph_io, json_out,
};
use graft_core::{DocSource, GraphSource, ModelQuery, NodeQuery, graph::GraphDoc};
use std::path::{Path, PathBuf};

pub async fn validate(graph: PathBuf, json: bool) -> CliResult {
    let doc = graph_io::load_graph(&graph)?;
    let session = engine::open(Mode::Auto, false, "graft validate", engine::load_config()?).await?;
    let result = session
        .api
        .validate(GraphSource::Graph { graph: doc })
        .await;
    session.close().await;
    let diagnostics = result?;
    diag::print(&diagnostics, json);
    Ok(if diagnostics.has_errors() {
        exit::INVALID
    } else {
        exit::OK
    })
}

pub async fn nodes(cmd: NodesCmd) -> CliResult {
    let session = engine::open(Mode::Auto, false, "graft nodes", engine::load_config()?).await?;
    let result = match cmd {
        NodesCmd::List { json } => {
            session
                .api
                .search_nodes(NodeQuery::default())
                .await
                .map(|nodes| {
                    if json {
                        json_out::nodes_list(&nodes);
                    } else {
                        for n in nodes {
                            println!("{}\t{}\t{}", n.ty, n.category, n.title);
                        }
                    }
                })
        }
        NodesCmd::Describe { ty } => {
            let ty = match graft_core::resolve_node_type(&*session.api, &ty).await {
                Ok(t) => t,
                Err(e) => {
                    session.close().await;
                    return Err(CliError::usage(format!("{ty:?}: {e}")));
                }
            };
            session
                .api
                .describe_node(ty)
                .await
                .map(|spec| json_out::nodes_describe(&spec))
        }
    };
    session.close().await;
    Ok(result.map(|()| exit::OK)?)
}

pub async fn models(cmd: ModelsCmd) -> CliResult {
    let config = engine::load_config()?;
    match cmd {
        ModelsCmd::Hash { file } => {
            let sha = if file.is_dir() {
                let files = graft_registry::folder_files(&file).ok_or_else(|| {
                    CliError::failed(format!(
                        "{}: too many files for a model folder",
                        file.display()
                    ))
                })?;
                graft_registry::hash_folder(&file, &files, &|_, _, _| None, None)
            } else {
                graft_registry::hash_file(&file, None)
            };
            println!(
                "{}",
                sha.map_err(|e| CliError::failed(format!("{}: {e}", file.display())))?
            );
            Ok(exit::OK)
        }
        ModelsCmd::Declared { json } => crate::models_cmd::declared(json).await,
        ModelsCmd::Download {
            plugin,
            model,
            yes,
            json,
        } => crate::models_cmd::download(plugin, model, yes, json).await,
        ModelsCmd::Cancel { plugin, model } => crate::models_cmd::cancel(plugin, model).await,
        ModelsCmd::Token { cmd } => crate::models_cmd::token(cmd),
        ModelsCmd::Scan => {
            let session = engine::open(Mode::Auto, false, "graft models", config).await?;
            let Some(local) = session.local.clone() else {
                session.close().await;
                println!(
                    "the running engine keeps the model index current by itself (it watches the model folders)"
                );
                return Ok(exit::OK);
            };
            let report = local.scan_models().await;
            session.close().await;
            let r = report?;
            println!(
                "{} files: {} new, {} changed, {} removed, {} unreadable, {} to hash",
                r.files, r.new, r.changed, r.removed, r.unreadable, r.pending_hash
            );
            Ok(exit::OK)
        }
        ModelsCmd::List {
            kind,
            folders,
            files,
            json,
        } => {
            let session = engine::open(Mode::Auto, false, "graft models", config).await?;
            let folder = if folders {
                Some(true)
            } else if files {
                Some(false)
            } else {
                None
            };
            let models = session
                .api
                .list_models(ModelQuery {
                    kind,
                    folder,
                    ..ModelQuery::default()
                })
                .await;
            session.close().await;
            let models = models?;
            if json {
                json_out::models_list(&models);
            }
            for m in models.iter().filter(|_| !json) {
                let what = if m.is_folder() {
                    format!("folder, {} files", m.folder.as_ref().map_or(0, |f| f.files))
                } else {
                    "file".into()
                };
                let state = m
                    .detected
                    .unsupported
                    .as_ref()
                    .map(|u| format!("\tunsupported: {u}"))
                    .unwrap_or_default();
                println!(
                    "{}\t{}\t{}\t{}\t{what}{state}",
                    m.name,
                    text(&m.detected.kind),
                    m.detected.arch.as_ref().map(text).unwrap_or_default(),
                    graft_types::fs_util::size_label(m.size)
                );
            }
            Ok(exit::OK)
        }
    }
}

/// Display text of the registry's string newtypes without naming each type.
fn text(v: &impl serde::Serialize) -> String {
    match serde_json::to_value(v) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(other) => other.to_string(),
        Err(_) => String::new(),
    }
}

pub async fn env(cmd: EnvCmd) -> CliResult {
    crate::env_cmd::run(cmd).await
}

pub async fn graph(cmd: GraphCmd) -> CliResult {
    match cmd {
        GraphCmd::Export {
            graph,
            out,
            vendor_plugins,
        } => export(graph, out, vendor_plugins).await,
        GraphCmd::Import { bundle, into } => import(bundle, into).await,
        GraphCmd::FromPng { png, output } => {
            if output.exists() {
                return Err(CliError::failed(format!(
                    "{} already exists: choose another file or remove it first",
                    output.display()
                )));
            }
            let doc = GraphDoc::load(&graph_io::png_graph_text(&png)?)
                .map_err(|e| CliError::failed(format!("{}: {e}", png.display())))?;
            write_graph(&doc, &output)?;
            eprintln!("wrote {}", output.display());
            Ok(exit::OK)
        }
        GraphCmd::Migrate { input, output } => {
            let mut doc = graph_io::load_graph(&input)?;
            let local = engine::local_only(engine::load_config()?)?;
            let rewritten = graft_graph::migrate_document(&mut doc, &*local.registry());
            local.shutdown().await;
            eprintln!("{} node(s) migrated", rewritten.len());
            match output {
                Some(file) => write_graph(&doc, &file)?,
                None => println!("{}", doc.to_json_pretty()),
            }
            Ok(exit::OK)
        }
    }
}

/// Absolute paths: the engine that serves the request may be the app, in another working directory.
fn absolute(path: &Path) -> CliResult<PathBuf> {
    std::path::absolute(path).map_err(|e| CliError::failed(format!("{}: {e}", path.display())))
}

async fn export(graph: PathBuf, out: PathBuf, vendor_plugins: bool) -> CliResult {
    let (graph, out) = (absolute(&graph)?, absolute(&out)?);
    let session = engine::open(
        Mode::Auto,
        false,
        "graft graph export",
        engine::load_config()?,
    )
    .await?;
    let source = if graph_io::is_png(&graph) {
        DocSource::Png { path: graph }
    } else {
        DocSource::Path { path: graph }
    };
    let result = async {
        // Opening a file that is open already returns that document: leave it open afterwards.
        let open_before: Vec<_> = session
            .api
            .list_documents()
            .await?
            .into_iter()
            .map(|d| d.doc)
            .collect();
        let doc = session.api.open_document(source).await?;
        let report = session
            .api
            .export_workflow_with(
                doc.clone(),
                out,
                graft_core::ExportOptions {
                    vendor_plugins,
                    ..Default::default()
                },
            )
            .await;
        if !open_before.contains(&doc) {
            let _ = session.api.close_document(doc).await;
        }
        report
    }
    .await;
    session.close().await;
    match result {
        Ok(report) => {
            let inputs = report
                .files
                .iter()
                .filter(|f| f.path != graft_core::bundle::BUNDLE_DOC)
                .count();
            println!(
                "{}: the workflow and {inputs} input file(s), {} bytes",
                report.path.display(),
                report.bytes
            );
            for f in &report.files {
                println!(
                    "  {}\t{}\t{} bytes",
                    f.path,
                    &f.sha256.as_str()[..12.min(f.sha256.as_str().len())],
                    f.bytes
                );
            }
            for p in &report.plugins {
                println!("  vendored plugin {p}");
            }
            Ok(exit::OK)
        }
        Err(graft_core::CoreError::Invalid { diagnostics }) => {
            diag::print(&diagnostics, false);
            Err(CliError::failed(
                "the workflow cannot be exported: input files are missing (see above)",
            ))
        }
        Err(e) => Err(e.into()),
    }
}

async fn import(bundle: PathBuf, into: Option<PathBuf>) -> CliResult {
    let bundle = absolute(&bundle)?;
    let into = into.as_deref().map(absolute).transpose()?;
    let session = engine::open(
        Mode::Auto,
        false,
        "graft graph import",
        engine::load_config()?,
    )
    .await?;
    let result = async {
        let doc = session.api.import_workflow(bundle, into).await?;
        let info = session
            .api
            .list_documents()
            .await?
            .into_iter()
            .find(|d| d.doc == doc);
        // The bundle's plugins are installed, their environments not built: say which need it.
        if let Ok(check) = session
            .api
            .check_plugins(graft_core::GraphSource::Doc { doc: doc.clone() })
            .await
        {
            crate::plugin_cmd::print_env_lines(&session.api, &check.satisfied).await;
            let path = info
                .as_ref()
                .and_then(|i| i.path.as_ref())
                .map(|p| p.display().to_string());
            eprint!("{}", check.hint(path.as_deref()));
        }
        // In the app the imported workflow stays open as a tab; otherwise it was opened only to unpack it.
        if !session.app {
            let _ = session.api.close_document(doc).await;
        }
        Ok::<_, graft_core::CoreError>(info)
    }
    .await;
    session.close().await;
    let info = result?;
    match info.and_then(|i| i.path) {
        Some(path) => println!("{}", path.display()),
        None => println!("imported"),
    }
    Ok(exit::OK)
}

fn write_graph(doc: &GraphDoc, path: &Path) -> CliResult<()> {
    std::fs::write(path, doc.to_json_pretty())
        .map_err(|e| CliError::failed(format!("{}: {e}", path.display())))
}
