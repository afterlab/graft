//! `graft plugin new | add | list | update | remove | reload`.

use crate::{
    cli::PluginCmd,
    engine::{self, Mode, Session},
    exit::{self, CliError, CliResult},
    scaffold,
};
use graft_core::{
    AddPlugin, ChangeKind, PluginAction, PluginInfo, PluginIssue, ReloadOptions, ReloadReport,
};
use graft_registry::Severity;
use std::path::{Path, PathBuf};

pub async fn run(cmd: PluginCmd) -> CliResult {
    match cmd {
        PluginCmd::New {
            name,
            dir,
            no_build,
        } => new(&name, dir, no_build).await,
        PluginCmd::List { json } => list(json).await,
        PluginCmd::Add {
            source,
            link,
            version,
            pin,
            yes,
        } => {
            let source = local_source(&source);
            let folder =
                Path::new(&source).is_dir() && graft_core::gitsrc::local_repo(&source).is_none();
            if folder || link {
                if !crate::plugin_git_cmd::confirm(
                    &format!(
                        "Install the plugin folder {source}{}?",
                        if link { " (linked)" } else { "" }
                    ),
                    yes,
                ) {
                    return Ok(exit::FAILED);
                }
                return act(
                    "add",
                    AddOrName::Add(AddPlugin {
                        link,
                        ..AddPlugin::new(source)
                    }),
                )
                .await;
            }
            crate::plugin_git_cmd::add(source, version, pin, yes).await
        }
        PluginCmd::Versions { source, json } => {
            crate::plugin_git_cmd::versions(local_source(&source), json).await
        }
        PluginCmd::Pin { name, version, yes } => {
            crate::plugin_git_cmd::change(name, Some(version), true, yes).await
        }
        PluginCmd::Sync { workflow, yes } => crate::plugin_git_cmd::sync(workflow, yes).await,
        PluginCmd::Update { name, to, yes } => {
            if crate::plugin_git_cmd::is_git_install(&name).await? {
                return crate::plugin_git_cmd::change(name, to, false, yes).await;
            }
            act("update", AddOrName::Update(name)).await
        }
        PluginCmd::Gc { yes } => crate::plugin_git_cmd::gc(yes).await,
        PluginCmd::Remove { name } => act("remove", AddOrName::Remove(name)).await,
        PluginCmd::Reload {
            plugins,
            no_regenerate,
            json,
        } => reload(plugins, no_regenerate, json).await,
    }
}

/// A path on the command line is made absolute (the engine may be another process), keeping a
/// `//subdir` and an `@version`; URLs and git paths stay as given.
fn local_source(source: &str) -> String {
    if source.contains("://")
        || source.starts_with("git@")
        || !graft_core::gitsrc::is_local_path(source)
    {
        return source.to_owned();
    }
    let (path, version) = graft_core::gitsrc::split_version(source);
    let (repo, subdir) = match path.split_once("//") {
        Some((repo, sub)) if !repo.is_empty() => (repo, Some(sub)),
        _ => (path, None),
    };
    let Ok(abs) = std::path::absolute(repo) else {
        return source.to_owned();
    };
    let mut out = abs.to_string_lossy().into_owned();
    if let Some(sub) = subdir {
        out = format!("{out}//{sub}");
    }
    if let Some(v) = version {
        out = format!("{out}@{v}");
    }
    out
}

enum AddOrName {
    Add(AddPlugin),
    Update(String),
    Remove(String),
}

pub(crate) async fn open(label: &str) -> CliResult<Session> {
    engine::open(Mode::Auto, false, label, engine::load_config()?).await
}

async fn act(verb: &str, what: AddOrName) -> CliResult {
    let session = open(&format!("graft plugin {verb}")).await?;
    let result = match what {
        AddOrName::Add(req) => session.api.add_plugin(req).await,
        AddOrName::Update(name) => session.api.update_plugin(name).await,
        AddOrName::Remove(name) => session.api.remove_plugin(name).await,
    };
    session.close().await;
    let action = result?;
    print_action(verb, &action);
    Ok(exit::OK)
}

pub(crate) fn print_action(verb: &str, action: &PluginAction) {
    if let Some(note) = &action.note {
        println!("{note}");
        return;
    }
    match &action.plugin {
        Some(p) => {
            let source = p
                .source
                .as_ref()
                .map(|s| {
                    format!(
                        " from {:?} {}{}",
                        s.kind,
                        s.location,
                        s.commit
                            .as_deref()
                            .map(|c| format!(" @ {}", &c[..c.len().min(10)]))
                            .unwrap_or_default()
                    )
                })
                .unwrap_or_default();
            println!(
                "{} {} {}{source}: {} node type(s)",
                if verb == "update" {
                    "updated"
                } else {
                    "installed"
                },
                p.name,
                p.version,
                p.nodes
            );
            if let Some(e) = &p.environment {
                println!("{}", env_line(e, &p.name));
            }
        }
        None => println!("removed"),
    }
    print_report(&action.report);
}

/// An environment's state and, when it is not ready, the command that builds it.
fn env_line(e: &graft_core::PluginEnvInfo, plugin: &str) -> String {
    if e.state == "ready" {
        return format!("environment {} is ready", e.id);
    }
    format!(
        "environment {} is {}: `graft env sync {plugin}` builds it (or the first run asks)",
        e.id, e.state
    )
}

/// The environment line of every environment the named plugins use (once each), after an install
/// that does not build environments (plugin sync, bundle import).
pub(crate) async fn print_env_lines(
    api: &std::sync::Arc<dyn graft_core::EngineApi>,
    names: &[String],
) {
    let Ok(plugins) = api.list_plugins().await else {
        return;
    };
    let mut seen = std::collections::BTreeSet::new();
    for p in plugins
        .iter()
        .filter(|p| p.active && names.contains(&p.name))
    {
        if let Some(e) = p.environment.as_ref().filter(|e| seen.insert(e.id.clone())) {
            eprintln!("{}", env_line(e, &p.name));
        }
    }
}

fn print_report(r: &ReloadReport) {
    for c in r
        .changes
        .iter()
        .filter(|c| c.change != ChangeKind::Unchanged)
    {
        println!(
            "  {:?}\t{}\t{} -> {}",
            c.change,
            c.plugin,
            c.before.as_deref().unwrap_or("-"),
            c.after.as_deref().unwrap_or("-")
        );
    }
    for name in &r.regenerated {
        println!("  rebuilt the manifest of {name}");
    }
    for env in &r.restarted_workers {
        println!(
            "  stopped the worker of environment {env} (the next run starts it on the new code)"
        );
    }
    for i in &r.issues {
        eprintln!("  {}", issue_line(i));
    }
}

fn issue_line(i: &PluginIssue) -> String {
    let who = i
        .plugin
        .clone()
        .or_else(|| i.root.as_ref().map(|r| r.display().to_string()))
        .unwrap_or_default();
    format!("{:?} {who}: {}", i.severity, i.message)
        .replace("Warning", "warning")
        .replace("Error", "error")
        .replace("Info", "note")
}

async fn reload(plugins: Vec<String>, no_regenerate: bool, json: bool) -> CliResult {
    let session = open("graft plugin reload").await?;
    let result = session
        .api
        .reload_plugins(ReloadOptions {
            plugins,
            regenerate: !no_regenerate,
        })
        .await;
    session.close().await;
    let report = result?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        println!("reloaded: {} node type(s) available", report.nodes);
        print_report(&report);
    }
    Ok(
        if report.issues.iter().any(|i| i.severity == Severity::Error) {
            exit::FAILED
        } else {
            exit::OK
        },
    )
}

async fn list(json: bool) -> CliResult {
    let session = open("graft plugin list").await?;
    let result = session.api.list_plugins().await;
    session.close().await;
    let plugins = result?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&plugins).unwrap_or_default()
        );
        return Ok(exit::OK);
    }
    println!("NAME\tVERSION\tSOURCE\tENVIRONMENT\tNODES\tERRORS");
    for p in &plugins {
        let errors = p
            .issues
            .iter()
            .filter(|i| i.severity >= Severity::Warning)
            .count();
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}",
            p.name,
            p.version,
            source_text(p),
            env_text(p),
            p.nodes,
            if p.active {
                errors.to_string()
            } else {
                format!("{errors} (disabled)")
            }
        );
    }
    for p in &plugins {
        for i in p.issues.iter().filter(|i| i.severity >= Severity::Warning) {
            eprintln!("{}: {}", p.name, i.message);
        }
    }
    Ok(exit::OK)
}

pub(crate) fn source_text(p: &PluginInfo) -> String {
    use graft_core::{PluginOrigin, SourceKind};
    match (&p.origin, &p.source) {
        (PluginOrigin::Builtin, _) => "built-in".into(),
        (PluginOrigin::Pack, _) => "plugin folder".into(),
        (PluginOrigin::User, Some(s)) => {
            let kind = match s.kind {
                SourceKind::Git => "git",
                SourceKind::Path => "path",
                SourceKind::Link => "link",
            };
            let version = s
                .tag
                .as_deref()
                .or(s.branch.as_deref())
                .map(|v| format!(" {v}"))
                .unwrap_or_default();
            let pinned = if s.pinned { " (pinned)" } else { "" };
            format!(
                "{kind} {}{version}{}{pinned}",
                s.location,
                s.commit
                    .as_deref()
                    .map(|c| format!(" @{}", &c[..c.len().min(12)]))
                    .unwrap_or_default()
            )
        }
        (PluginOrigin::User, None) => "installed".into(),
    }
}

fn env_text(p: &PluginInfo) -> String {
    p.environment
        .as_ref()
        .map_or_else(|| "-".into(), |e| format!("{} {}", e.id, e.state))
}

async fn new(name: &str, dir: Option<PathBuf>, no_build: bool) -> CliResult {
    if !graft_registry::is_plugin_name(name) {
        return Err(CliError::usage(format!(
            "{name:?} is not a plugin name: dotted lower case, e.g. acme.hello (letters, digits, _)"
        )));
    }
    let parent = match dir {
        Some(d) => d,
        None => std::env::current_dir()?,
    };
    let folder = parent.join(name);
    if folder.exists() {
        return Err(CliError::failed(format!(
            "{} already exists",
            folder.display()
        )));
    }
    let names = scaffold::Names::new(name);
    for (rel, text) in scaffold::files(&names) {
        let path = folder.join(rel);
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(&path, text)
            .map_err(|e| CliError::failed(format!("{}: {e}", path.display())))?;
    }
    println!("created {}", folder.display());
    if no_build {
        println!(
            "manifest not built: run `graft plugin reload` inside an installed copy, or `python -m graft build-manifest {}` in the plugin's environment",
            folder.display()
        );
    } else if let Err(e) = build(name, &folder).await {
        eprintln!(
            "graft: the plugin was created but its manifest could not be built: {}",
            e.message
        );
        eprintln!(
            "graft: build the environment with `graft env sync {name}` (it needs the folder on GRAFT_PLUGIN_DIRS or installed), then `graft plugin reload`"
        );
        return Ok(exit::FAILED);
    }
    println!(
        "next: graft plugin add --link {}   then   graft run {}",
        folder.display(),
        folder.join("example.graft").display()
    );
    Ok(exit::OK)
}

/// Builds the new plugin's environment (naming the plugin on the command line is the consent for what
/// that downloads, like `graft env sync`) and its manifest.
async fn build(name: &str, folder: &Path) -> CliResult {
    let mut config = engine::load_config()?;
    let mut roots = config.plugin_roots();
    roots.push(folder.to_path_buf());
    config.plugin_dirs = roots;
    // The new folder is the author's: its manifest is built in it (the scaffold commits it).
    config.manifest_in_place.push(folder.to_path_buf());
    let local = engine::local_only(config)?;
    let envs = local.runtime().workers.envs.clone();
    if let Some(env) = envs.env_of(name) {
        envs.allow_downloads(&env);
    }
    let mut events = envs.subscribe();
    let progress = tokio::spawn(async move {
        while let Some(e) = events.recv().await {
            match e.line {
                Some(line) => eprintln!("[{}] {line}", e.env.0),
                None => eprintln!("[{}] {}", e.env.0, e.phase),
            }
        }
    });
    let report = local
        .reload(ReloadOptions {
            plugins: vec![name.to_owned()],
            regenerate: true,
        })
        .await;
    // The manifest names uv.lock: write it with the environment's Python (the plugin pins nothing yet).
    let locked = match envs.env_of(name) {
        Some(env) => {
            let python = envs
                .info(&env)
                .map_or_else(|| "3.13".to_owned(), |i| i.python_version);
            envs.lock_plugin(&env, folder, &python)
                .await
                .map_err(|e| e.to_string())
        }
        None => Err("the plugin has no environment".into()),
    };
    progress.abort();
    local.shutdown().await;
    let report = report?;
    match locked {
        Ok(()) => println!("wrote {}", folder.join("uv.lock").display()),
        Err(e) => eprintln!(
            "graft: uv.lock not written ({e}); run `uv lock` in {}",
            folder.display()
        ),
    }
    if !report.regenerated.iter().any(|n| n == name) {
        let why = report
            .issues
            .iter()
            .filter(|i| i.plugin.as_deref() == Some(name))
            .map(|i| i.message.clone())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(CliError::failed(if why.is_empty() {
            "the manifest was not rebuilt".into()
        } else {
            why
        }));
    }
    let manifest =
        graft_registry::read_manifest(folder).map_err(|e| CliError::failed(e.to_string()))?;
    println!(
        "built {} ({} node type(s))",
        folder.join(graft_registry::MANIFEST_FILE).display(),
        manifest.nodes.len()
    );
    Ok(exit::OK)
}
