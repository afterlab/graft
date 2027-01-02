//! `graft plugin add | update | pin | versions | sync` for git sources: resolve, show repository,
//! version and commit, ask, then install exactly that commit.

use crate::{
    exit::{self, CliError, CliResult},
    graph_io, json_out,
    plugin_cmd::{open, print_action, print_env_lines, source_text},
};
use graft_core::{
    AddPlugin, GraphSource, InstallSource, NeedState, PluginCheck, PluginSync, ResolvePlugin,
    ResolvedPlugin, gitsrc::GitSource, graph::Origin,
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
        eprintln!("cancelled: nothing was changed");
    }
    ok
}

fn show(r: &ResolvedPlugin) {
    println!("repository  {}", r.repo);
    if let Some(sub) = &r.subdir {
        println!("folder      {sub}");
    }
    println!(
        "version     {} (asked for {})",
        r.resolution.label(),
        r.resolution.requested
    );
    println!("commit      {}", r.resolution.commit);
    println!("fetch from  {}", r.url);
    println!(
        "{}",
        if r.in_store {
            "already in the plugin store: nothing to download"
        } else {
            "will be downloaded into the plugin store"
        }
    );
}

/// What the plugin at the commit can do, read from its files and shown before the one question.
async fn review(
    session: &crate::engine::Session,
    source: &str,
    resolved: &ResolvedPlugin,
) -> Result<(), graft_core::CoreError> {
    let caps = session
        .api
        .plugin_capabilities(graft_core::CapabilityRequest {
            source: source.to_owned(),
            commit: resolved.resolution.commit.clone(),
        })
        .await?;
    println!(
        "capabilities ({} Python file{} read, nothing was run):",
        caps.files_read,
        if caps.files_read == 1 { "" } else { "s" }
    );
    for line in caps.lines() {
        println!("  {line}");
    }
    if caps.capabilities.is_empty() {
        println!("  none found");
    }
    Ok(())
}

/// `graft plugin gc`: lists the plugin versions in the store that no plugins.lock entry or open document uses, with their size, and deletes them after asking.
pub async fn gc(yes: bool) -> CliResult {
    let session = open("graft plugin gc").await?;
    let result = async {
        let plan = session.api.plugin_gc(false, Origin::Cli).await?;
        if plan.entries.is_empty() {
            println!(
                "nothing to remove: {} plugin version{} in the store, all in use",
                plan.kept,
                if plan.kept == 1 { "" } else { "s" }
            );
            return Ok(None);
        }
        for e in &plan.entries {
            println!(
                "{}  {}  {}",
                e.source,
                short(&e.commit),
                graft_types::fs_util::size_label(e.bytes)
            );
        }
        println!(
            "{} unused version{}, {} ({} in use stay)",
            plan.entries.len(),
            if plan.entries.len() == 1 { "" } else { "s" },
            graft_types::fs_util::size_label(plan.bytes),
            plan.kept
        );
        if !confirm("Remove them from the plugin store?", yes) {
            return Ok(None);
        }
        session.api.plugin_gc(true, Origin::Cli).await.map(Some)
    }
    .await;
    session.close().await;
    match result {
        Ok(Some(done)) => {
            println!(
                "removed {} version{}, freed {}",
                done.entries.len(),
                if done.entries.len() == 1 { "" } else { "s" },
                graft_types::fs_util::size_label(done.bytes)
            );
            Ok(exit::OK)
        }
        Ok(None) => Ok(exit::OK),
        Err(e) => Err(e.into()),
    }
}

/// `graft plugin add <git source>`.
pub async fn add(source: String, version: Option<String>, pin: bool, yes: bool) -> CliResult {
    let session = open("graft plugin add").await?;
    let result = async {
        let resolved = session.api.resolve_plugin(ResolvePlugin { source: source.clone(), version: version.clone() }).await?;
        // Checked before anything is fetched or asked.
        if let Some(p) = installed_from(&session, &resolved.source).await? {
            let at = p.source.as_ref().map(|s| s.tag.clone().or(s.branch.clone()).unwrap_or_else(|| short(s.commit.as_deref().unwrap_or_default()).to_owned())).unwrap_or_default();
            return Err(CliError::failed(format!("{} is already installed from {} at {at}: `graft plugin update {}` or `graft plugin pin {} <version>` changes it", p.name, resolved.source, p.name, p.name)));
        }
        show(&resolved);
        review(&session, &source, &resolved).await?;
        if !confirm("Install this plugin? It runs its own code with your permissions.", yes) {
            forget_fetch(&session, &resolved);
            return Ok(None);
        }
        let req = AddPlugin { version: Some(resolved.resolution.requested.clone()), commit: Some(resolved.resolution.commit.clone()), pin, origin: Origin::Cli, ..AddPlugin::new(source) };
        Ok(Some(session.api.add_plugin(req).await?))
    }
    .await;
    session.close().await;
    match result? {
        Some(action) => {
            print_action("add", &action);
            Ok(exit::OK)
        }
        None => Ok(exit::FAILED),
    }
}

/// The active plugin installed from the git source `source` (its identity), if any.
async fn installed_from(
    session: &crate::engine::Session,
    source: &str,
) -> CliResult<Option<graft_core::PluginInfo>> {
    let plugins = session.api.list_plugins().await?;
    Ok(plugins.into_iter().find(|p| {
        p.active
            && p.source
                .as_ref()
                .is_some_and(|s| s.store && s.location == source)
    }))
}

/// After a cancelled question: the store entry the review fetched goes again (nothing else used it).
fn forget_fetch(session: &crate::engine::Session, resolved: &ResolvedPlugin) {
    if resolved.in_store {
        return;
    }
    let Ok(src) = GitSource::parse(&resolved.source) else {
        return;
    };
    let root = graft_core::gitsrc::store::store_root(&session.config.data_dir);
    let dir = graft_core::gitsrc::store::entry_dir(
        &session.config.data_dir,
        &src,
        &resolved.resolution.commit,
    );
    // An entry of a Graft before 0.1.7 is fetched anew although a plugin uses it.
    if !dir.is_dir() || graft_core::gitsrc::lock::in_use(&session.config.data_dir, &dir) {
        return;
    }
    if let Err(e) = graft_core::gitsrc::store::remove_entry(&dir) {
        tracing::warn!("plugin store {}: {e}", dir.display());
        return;
    }
    let mut parent = dir.parent().map(PathBuf::from);
    while let Some(p) = parent.filter(|p| *p != root && std::fs::remove_dir(p).is_ok()) {
        parent = p.parent().map(PathBuf::from);
    }
}

/// The installed plugin's record when it is a git install in the store.
async fn git_record(name: &str) -> CliResult<Option<InstallSource>> {
    let session = open("graft plugin").await?;
    let plugins = session.api.list_plugins().await;
    session.close().await;
    Ok(plugins?
        .into_iter()
        .find(|p| p.name == name && p.active)
        .and_then(|p| p.source)
        .filter(|s| s.store))
}

pub async fn is_git_install(name: &str) -> CliResult<bool> {
    Ok(git_record(name).await?.is_some())
}

/// `graft plugin update <name> [--to v]` and `graft plugin pin <name> <v>`.
pub async fn change(name: String, to: Option<String>, pin: bool, yes: bool) -> CliResult {
    let Some(record) = git_record(&name).await? else {
        return Err(CliError::failed(format!(
            "{name} is not a plugin installed from git (`graft plugin list` shows where each comes from)"
        )));
    };
    let src = GitSource::parse_with_url(&record.location, record.url.as_deref())
        .map_err(CliError::failed)?;
    let target = match to {
        Some(v) => v,
        // Pinned, or installed at an exact version: update leaves it alone (a script updating every plugin goes on).
        None => match graft_core::update_target(
            record.pinned,
            record.branch.as_deref(),
            record.version.as_deref().unwrap_or("latest"),
        ) {
            Ok(v) => v,
            Err(why) => {
                println!("{name}: not updated: {}", why.replace("<name>", &name));
                return Ok(exit::OK);
            }
        },
    };
    let session = open(if pin {
        "graft plugin pin"
    } else {
        "graft plugin update"
    })
    .await?;
    let result = async {
        let resolved = session
            .api
            .resolve_plugin(ResolvePlugin {
                source: src.install_arg(),
                version: Some(target.clone()),
            })
            .await?;
        let current = record.commit.clone().unwrap_or_default();
        let now = record
            .tag
            .clone()
            .or(record.branch.clone())
            .unwrap_or_else(|| short(&current).to_owned());
        println!("{name}: installed {now} (commit {current})");
        // Code out of a bundle gives way to the repository's, at the same commit too.
        if resolved.resolution.commit == current && record.pinned == pin && record.bundle.is_none()
        {
            println!(
                "{name} is already at {} (commit {}): nothing to do",
                resolved.resolution.label(),
                resolved.resolution.commit
            );
            return Ok(None);
        }
        show(&resolved);
        review(&session, &src.install_arg(), &resolved).await?;
        let verb = if pin { "Pin" } else { "Update" };
        if !confirm(
            &format!(
                "{verb} {name} to {} (commit {})? It runs its own code with your permissions.",
                resolved.resolution.label(),
                short(&resolved.resolution.commit)
            ),
            yes,
        ) {
            forget_fetch(&session, &resolved);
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
        json_out::plugin_versions(&v);
        return Ok(exit::OK);
    }
    println!("{} ({})", v.source, v.url);
    for t in &v.versions.tags {
        println!("tag     {}\t{}", t.name, t.commit);
    }
    for b in &v.versions.branches {
        let default = if v.versions.default_branch.as_deref() == Some(b.name.as_str()) {
            " (default)"
        } else {
            ""
        };
        println!("branch  {}{default}\t{}", b.name, b.commit);
    }
    Ok(exit::OK)
}

fn print_needs(check: &PluginCheck) {
    for n in &check.needs {
        let state = match n.state {
            NeedState::Missing => "missing".to_owned(),
            NeedState::Different => format!(
                "installed at {} ({})",
                n.installed_version.as_deref().unwrap_or("?"),
                n.installed_commit.as_deref().map(short).unwrap_or("-")
            ),
        };
        println!("{}\t{state}", n.name);
        println!("  repository  {}", n.address());
        println!("  version     {}", n.version);
        println!("  commit      {}", n.commit.as_deref().unwrap_or("-"));
        if n.in_store {
            println!("  already in the plugin store (no download)");
        }
        if n.install.is_none() {
            println!("  {}", n.why_manual());
        }
    }
}

/// `graft plugin sync <workflow>`.
pub async fn sync(workflow: PathBuf, yes: bool) -> CliResult {
    let graph = GraphSource::Graph {
        graph: graph_io::load_graph(&workflow)?,
        // Where a bundle has the plugin sources it brings.
        dir: std::path::absolute(&workflow)
            .ok()
            .and_then(|p| p.parent().map(PathBuf::from)),
    };
    let session = open("graft plugin sync").await?;
    let result = async {
        let check = session.api.check_plugins(graph.clone()).await?;
        if check.needs.is_empty() {
            println!("every plugin {} uses is installed as recorded ({})", workflow.display(), check.satisfied.join(", "));
            print_env_lines(&session.api, &check.satisfied).await;
            return Ok(None);
        }
        print_needs(&check);
        if !check.needs.iter().any(|n| n.install.is_some()) {
            return Ok(Some(None));
        }
        if !confirm("Install these plugins exactly as the workflow records them? They run their own code with your permissions.", yes) {
            return Ok(Some(None));
        }
        let report = session.api.sync_plugins(PluginSync { graph, approved: true, origin: Origin::Cli }).await?;
        let names: Vec<String> = report.installed.iter().map(|p| p.name.clone()).chain(report.remaining.satisfied.iter().cloned()).collect();
        for p in &report.installed {
            println!("installed {} {}: {}", p.name, p.version, source_text(p));
        }
        print_env_lines(&session.api, &names).await;
        Ok(Some(Some(report)))
    }
    .await;
    session.close().await;
    match result {
        Ok(None) => Ok(exit::OK),
        Ok(Some(None)) => Ok(exit::FAILED),
        Ok(Some(Some(report))) => {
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
pub async fn run_check(
    api: &std::sync::Arc<dyn graft_core::EngineApi>,
    graph: &graft_core::graph::GraphDoc,
    path: &std::path::Path,
) -> CliResult<()> {
    let check = match api.check_plugins(GraphSource::graph(graph.clone())).await {
        Ok(c) => c,
        // An engine that cannot check (an older app): run as before.
        Err(_) => return Ok(()),
    };
    if check.needs.is_empty() {
        return Ok(());
    }
    Err(CliError::new(
        exit::INVALID,
        format!(
            "{} needs plugins that are not installed as it records:\n{}",
            path.display(),
            check.hint(Some(&path.display().to_string())).trim_end()
        ),
    ))
}
