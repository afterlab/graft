//! `graft plugin add | update | pin | versions | sync` for git sources: resolve, show repository,
//! version and commit, ask, then install exactly that commit.

use crate::{
    exit::{self, CliError, CliResult},
    graph_io,
    plugin_cmd::{open, print_action, source_text},
};
use graft_core::{
    gitsrc::GitSource, graph::Origin, AddPlugin, GraphSource, InstallSource, NeedState, PluginCheck, PluginSync, ResolvePlugin, ResolvedPlugin,
};
use std::{io::BufRead, path::PathBuf};

fn short(c: &str) -> &str {
    &c[..c.len().min(12)]
}

/// Asks on stderr and reads one line from stdin; `--yes` answers for the user. No answer (end of
/// input) is a no.
pub fn confirm(question: &str, yes: bool) -> bool {
    if yes {
        eprintln!("{question} yes (--yes)");
        return true;
    }
    eprint!("{question} [y/N] ");
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    let ok = matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes");
    if !ok {
        eprintln!("not installed");
    }
    ok
}

fn show(r: &ResolvedPlugin) {
    println!("repository  {}", r.repo);
    if let Some(sub) = &r.subdir {
        println!("folder      {sub}");
    }
    println!("version     {} (asked for {})", r.resolution.label(), r.resolution.requested);
    println!("commit      {}", r.resolution.commit);
    println!("fetch from  {}", r.url);
    println!("{}", if r.in_store { "already in the plugin store: nothing to download" } else { "will be downloaded into the plugin store" });
}

/// `graft plugin add <git source>`.
pub async fn add(source: String, version: Option<String>, pin: bool, yes: bool) -> CliResult {
    let session = open("graft plugin add").await?;
    let result = async {
        let resolved = session.api.resolve_plugin(ResolvePlugin { source: source.clone(), version: version.clone() }).await?;
        show(&resolved);
        if !confirm("Install this plugin? It runs its own code with your permissions.", yes) {
            return Ok(None);
        }
        let req = AddPlugin { version: Some(resolved.resolution.requested.clone()), commit: Some(resolved.resolution.commit.clone()), pin, origin: Origin::Cli, ..AddPlugin::new(source) };
        session.api.add_plugin(req).await.map(Some)
    }
    .await;
    session.close().await;
    match result {
        Ok(Some(action)) => {
            print_action("add", &action);
            Ok(exit::OK)
        }
        Ok(None) => Ok(exit::FAILED),
        Err(e) => Err(e.into()),
    }
}

/// The installed plugin's record when it is a git install in the store.
async fn git_record(name: &str) -> CliResult<Option<InstallSource>> {
    let session = open("graft plugin").await?;
    let plugins = session.api.list_plugins().await;
    session.close().await;
    Ok(plugins?.into_iter().find(|p| p.name == name && p.active).and_then(|p| p.source).filter(|s| s.store))
}

pub async fn is_git_install(name: &str) -> CliResult<bool> {
    Ok(git_record(name).await?.is_some())
}

/// `graft plugin update <name> [--to v]` and `graft plugin pin <name> <v>`.
pub async fn change(name: String, to: Option<String>, pin: bool, yes: bool) -> CliResult {
    let Some(record) = git_record(&name).await? else {
        return Err(CliError::failed(format!("{name} is not a plugin installed from git (`graft plugin list` shows where each comes from)")));
    };
    let src = GitSource::parse_with_url(&record.location, record.url.as_deref()).map_err(CliError::failed)?;
    let target = match to {
        Some(v) => v,
        None => graft_core::update_target(record.pinned, record.branch.as_deref(), record.version.as_deref().unwrap_or("latest")).map_err(|e| CliError::failed(format!("{name}: {e}")))?,
    };
    let session = open(if pin { "graft plugin pin" } else { "graft plugin update" }).await?;
    let result = async {
        let resolved = session.api.resolve_plugin(ResolvePlugin { source: src.install_arg(), version: Some(target.clone()) }).await?;
        let current = record.commit.clone().unwrap_or_default();
        let now = record.tag.clone().or(record.branch.clone()).unwrap_or_else(|| short(&current).to_owned());
        println!("{name}: installed {now} (commit {current})");
        if resolved.resolution.commit == current && record.pinned == pin {
            println!("{name} is already at {} (commit {}): nothing to do", resolved.resolution.label(), resolved.resolution.commit);
            return Ok(None);
        }
        show(&resolved);
        let verb = if pin { "Pin" } else { "Update" };
        if !confirm(&format!("{verb} {name} to {} (commit {})?", resolved.resolution.label(), short(&resolved.resolution.commit)), yes) {
            return Ok(None);
        }
        let req = AddPlugin {
            version: Some(resolved.resolution.requested.clone()),
            commit: Some(resolved.resolution.commit.clone()),
            replace: true,
            pin,
            origin: Origin::Cli,
            ..AddPlugin::new(src.install_arg())
        };
        session.api.add_plugin(req).await.map(Some)
    }
    .await;
    session.close().await;
    match result {
        Ok(Some(action)) => {
            print_action("update", &action);
            Ok(exit::OK)
        }
        Ok(None) => Ok(exit::OK),
        Err(e) => Err(e.into()),
    }
}

/// `graft plugin versions <source>`.
pub async fn versions(source: String, json: bool) -> CliResult {
    let session = open("graft plugin versions").await?;
    let result = session.api.plugin_versions(source).await;
    session.close().await;
    let v = result?;
    if json {
        println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default());
        return Ok(exit::OK);
    }
    println!("{} ({})", v.source, v.url);
    for t in &v.versions.tags {
        println!("tag     {}\t{}", t.name, t.commit);
    }
    for b in &v.versions.branches {
        let default = if v.versions.default_branch.as_deref() == Some(b.name.as_str()) { " (default)" } else { "" };
        println!("branch  {}{default}\t{}", b.name, b.commit);
    }
    Ok(exit::OK)
}

fn print_needs(check: &PluginCheck) {
    for n in &check.needs {
        let state = match n.state {
            NeedState::Missing => "missing".to_owned(),
            NeedState::Different => format!("installed at {} ({})", n.installed_version.as_deref().unwrap_or("?"), n.installed_commit.as_deref().map(short).unwrap_or("-")),
        };
        println!("{}\t{state}", n.name);
        println!("  repository  {}", n.source);
        println!("  version     {}", n.version);
        println!("  commit      {}", n.commit.as_deref().unwrap_or("-"));
        if n.in_store {
            println!("  already in the plugin store (no download)");
        }
        if n.install.is_none() {
            println!("  Graft cannot install it from the workflow");
        }
    }
}

/// `graft plugin sync <workflow>`.
pub async fn sync(workflow: PathBuf, yes: bool) -> CliResult {
    let graph = graph_io::load_graph(&workflow)?;
    let session = open("graft plugin sync").await?;
    let result = async {
        let check = session.api.check_plugins(GraphSource::Graph { graph: graph.clone() }).await?;
        if check.needs.is_empty() {
            println!("every plugin {} uses is installed as recorded ({})", workflow.display(), check.satisfied.join(", "));
            return Ok(None);
        }
        print_needs(&check);
        if !check.needs.iter().any(|n| n.install.is_some()) {
            return Ok(Some(None));
        }
        if !confirm("Install these plugins exactly as the workflow records them? They run their own code with your permissions.", yes) {
            return Ok(Some(None));
        }
        let report = session.api.sync_plugins(PluginSync { graph: GraphSource::Graph { graph }, approved: true, origin: Origin::Cli }).await?;
        Ok(Some(Some(report)))
    }
    .await;
    session.close().await;
    match result {
        Ok(None) => Ok(exit::OK),
        Ok(Some(None)) => Ok(exit::FAILED),
        Ok(Some(Some(report))) => {
            for p in &report.installed {
                println!("installed {} {}: {}", p.name, p.version, source_text(p));
            }
            for (name, why) in &report.failed {
                eprintln!("could not install {name}: {why}");
            }
            if report.remaining.needs.is_empty() {
                println!("{} has every plugin it needs", workflow.display());
                Ok(exit::OK)
            } else {
                eprint!("{}", report.remaining.hint(None));
                Ok(exit::FAILED)
            }
        }
        Err(e) => Err(e),
    }
}

/// `graft run` on a workflow with missing or different plugins: the exact commands, then fail.
pub async fn run_check(api: &std::sync::Arc<dyn graft_core::EngineApi>, graph: &graft_core::graph::GraphDoc, path: &std::path::Path) -> CliResult<()> {
    let check = match api.check_plugins(GraphSource::Graph { graph: graph.clone() }).await {
        Ok(c) => c,
        // An engine that cannot check (an older app): run as before.
        Err(_) => return Ok(()),
    };
    if check.needs.is_empty() {
        return Ok(());
    }
    Err(CliError::new(exit::INVALID, format!("{} needs plugins that are not installed as it records:\n{}", path.display(), check.hint(Some(&path.display().to_string())).trim_end())))
}
