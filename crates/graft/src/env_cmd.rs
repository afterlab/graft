//! `graft env status | plan | sync | gc`. `sync` shows the same steps as the app's setup screen, as text:
//! the plan with sizes and the disk check, then live progress per step.

use crate::{
    cli::EnvCmd,
    engine::{self, Mode},
    exit::{self, CliError, CliResult},
    json_out::{self, EnvEntry, EnvPlan, EnvStatus, EnvStep, NamedVersion, OldEntry, TurnedOff},
    plugin_git_cmd::confirm,
};
use graft_core::{
    EnvInfo, EnvState, LocalEngine, OldEnv, SetupFailure, SetupPlan, SetupProgress, StepKey,
    StepState,
};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

pub async fn run(cmd: EnvCmd) -> CliResult {
    let config = engine::load_config()?;
    match cmd {
        EnvCmd::Status { json: true } => {
            let local = engine::local_only(config)?;
            json_out::env_status(&status(&local).await?);
            local.shutdown().await;
            Ok(exit::OK)
        }
        EnvCmd::Status { json: false } => {
            let local = engine::local_only(config)?;
            let envs = local.environments();
            if envs.is_empty() {
                eprintln!("{}", no_environments(&local.config));
            }
            for env in envs {
                let plugins: Vec<String> = env
                    .plugins
                    .iter()
                    .map(|p| format!("{} {}", p.name, p.version))
                    .collect();
                println!(
                    "{}\t{:?}\t{}\t{}\t{}",
                    env.id.0,
                    env.state,
                    env.python_version,
                    env.python.display(),
                    plugins.join(", ")
                );
                for note in &env.notes {
                    eprintln!("note: {note}");
                }
            }
            for d in local.registry().disabled() {
                eprintln!("turned off: {} {}: {}", d.name, d.version, d.reason);
            }
            let old = local.old_environments().await?;
            if !old.is_empty() {
                eprintln!("old: {}; `graft env gc` removes them", sum(&old));
            }
            local.shutdown().await;
            Ok(exit::OK)
        }
        EnvCmd::Plan { json } => {
            let local = engine::local_only(config)?;
            let plan = local.runtime().workers.envs.setup_plan(true, None).await;
            if json {
                json_out::env_plan(&plan_json(plan));
            } else {
                print_plan(&plan);
            }
            local.shutdown().await;
            Ok(exit::OK)
        }
        EnvCmd::Sync {
            plugin,
            verbose,
            yes,
        } => sync(config, plugin, verbose, yes).await,
        EnvCmd::Gc { yes } => gc(config, yes).await,
    }
}

/// How many environments, and their size: "up to", since the files they share with uv's cache stay there.
fn sum(old: &[OldEnv]) -> String {
    let s = if old.len() == 1 { "" } else { "s" };
    let bytes = old.iter().map(|e| e.bytes).sum();
    format!(
        "{} unused environment{s}, up to {}",
        old.len(),
        size_label(bytes)
    )
}

/// `graft env gc`: lists the environments that no plugin uses, with their size, and deletes them after asking. The
/// engine lock is taken, so no other Graft builds or runs one meanwhile.
async fn gc(config: graft_core::Config, yes: bool) -> CliResult {
    let session = engine::open(Mode::Headless, true, "graft env gc", config).await?;
    let local = session
        .local
        .clone()
        .expect("headless start has a local engine");
    let result = async {
        let old = local.old_environments().await?;
        if old.is_empty() {
            println!("nothing to remove: every environment is in use");
            return Ok(None);
        }
        for e in &old {
            println!("{}  up to {}  {}", e.id, size_label(e.bytes), e.plugins.join(", "));
        }
        println!("{}", sum(&old));
        let question = "Remove them? Going back to the older version of Graft or its plugins builds them again.";
        if !confirm(question, yes) {
            return Ok(None);
        }
        // A Graft that was started while the question stood there has taken over, and may be an older one.
        if let Some(server) = &session.server
            && tokio::time::timeout(Duration::ZERO, server.handed_over())
                .await
                .is_ok()
        {
            return Err(CliError::failed(
                "Graft was opened meanwhile, nothing was removed: use Preferences > Python and Media there",
            ));
        }
        let ids = old.into_iter().map(|e| e.id).collect();
        Ok(Some(local.remove_old_environments(ids).await?))
    }
    .await;
    drop(local);
    session.close().await;
    if let Some(removed) = result? {
        println!("removed {}", sum(&removed));
    }
    Ok(exit::OK)
}

async fn status(local: &LocalEngine) -> CliResult<EnvStatus> {
    Ok(EnvStatus {
        environments: local.environments().into_iter().map(entry).collect(),
        turned_off: (local.registry().disabled().iter())
            .map(|d| TurnedOff {
                name: d.name.to_string(),
                version: d.version.to_string(),
                reason: d.reason.clone(),
            })
            .collect(),
        old: (local.old_environments().await?.into_iter())
            .map(|e| OldEntry {
                id: e.id,
                path: e.dir,
                bytes: e.bytes,
                plugins: e.plugins,
            })
            .collect(),
    })
}

fn entry(env: EnvInfo) -> EnvEntry {
    let (state, error) = match env.state {
        EnvState::Missing => ("missing", None),
        EnvState::Syncing => ("syncing", None),
        EnvState::Ready => ("ready", None),
        EnvState::Outdated => ("outdated", None),
        EnvState::Disabled => ("disabled", None),
        EnvState::Failed { message } => ("failed", Some(message)),
    };
    EnvEntry {
        id: env.id.0,
        state: state.into(),
        error,
        python: env.python,
        python_version: env.python_version,
        group: env.group,
        torch_index: env.torch_index,
        plugins: (env.plugins.into_iter())
            .map(|p| NamedVersion {
                name: p.name,
                version: p.version,
            })
            .collect(),
        notes: env.notes,
    }
}

fn plan_json(plan: SetupPlan) -> EnvPlan {
    EnvPlan {
        ready: plan.is_ready(),
        download_bytes: plan.download_bytes,
        disk_needed: plan.disk_needed,
        disk_free: plan.disk_free,
        ffmpeg: plan.ffmpeg.is_none(),
        steps: (plan.steps.into_iter())
            .map(|s| EnvStep {
                step: match s.key {
                    StepKey::Uv => "uv",
                    StepKey::Python => "python",
                    StepKey::Torch => "torch",
                    StepKey::Packages => "packages",
                    StepKey::Install => "install",
                }
                .into(),
                title: s.title,
                detail: s.detail,
                bytes: s.bytes,
                exact: s.exact,
                needed: s.needed,
            })
            .collect(),
        disk_path: plan.disk_path,
        warnings: plan.warnings,
        notes: plan.build.into_iter().chain(plan.notes).collect(),
    }
}

/// No plugin needs Python: says where plugins were looked for.
fn no_environments(config: &graft_core::Config) -> String {
    let roots: Vec<String> = config
        .plugin_roots()
        .iter()
        .map(|r| r.display().to_string())
        .collect();
    format!(
        "no Python environments: no plugin in {} needs one",
        if roots.is_empty() {
            "any plugin folder".into()
        } else {
            roots.join(", ")
        }
    )
}

use graft_types::fs_util::size_label;

fn label(key: StepKey) -> &'static str {
    match key {
        StepKey::Uv => "uv",
        StepKey::Python => "python",
        StepKey::Torch => "pytorch",
        StepKey::Packages => "packages",
        StepKey::Install => "install",
    }
}

fn print_plan(plan: &SetupPlan) {
    if plan.is_ready() {
        eprintln!("Python environments are ready; nothing to download.");
        print_offers(plan);
        return;
    }
    eprintln!("Graft Python setup: what will be downloaded");
    for step in &plan.steps {
        let size = if !step.needed {
            "already here".to_string()
        } else if step.bytes == 0 {
            String::new()
        } else if step.exact {
            size_label(step.bytes)
        } else {
            format!("about {}", size_label(step.bytes))
        };
        eprintln!("  {:<44} {:>16}  {}", step.title, size, step.detail);
    }
    eprintln!(
        "  {:<44} {:>16}",
        "Total download",
        size_label(plan.download_bytes)
    );
    match plan.disk_free {
        Some(free) => eprintln!(
            "Disk: needs about {} free on {}; {} free{}",
            size_label(plan.disk_needed),
            plan.disk_path.display(),
            size_label(free),
            if plan.disk_ok() { "" } else { " (NOT ENOUGH)" }
        ),
        None => eprintln!(
            "Disk: free space on {} could not be read",
            plan.disk_path.display()
        ),
    }
    if let Some(build) = &plan.build {
        eprintln!("{build}");
    }
    for warning in &plan.warnings {
        eprintln!("warning: {warning}");
    }
    for note in &plan.notes {
        eprintln!("note: {note}");
    }
    print_offers(plan);
}

/// The optional extras the app's setup screen offers (today ffmpeg, for video and audio).
fn print_offers(plan: &SetupPlan) {
    if let Some(offer) = &plan.ffmpeg {
        let size = if offer.downloadable && offer.bytes > 0 {
            format!(" (about {})", size_label(offer.bytes))
        } else {
            String::new()
        };
        eprintln!(
            "ffmpeg: not found; video and audio nodes need it{size}. {}",
            offer.hint
        );
    }
}

fn print_failure(f: &SetupFailure) {
    eprintln!("error: {}", f.title);
    eprintln!("  {}", f.hint);
    let lines: Vec<&str> = f.detail.lines().filter(|l| !l.trim().is_empty()).collect();
    if !lines.is_empty() {
        eprintln!("  details:");
        for line in &lines[lines.len().saturating_sub(12)..] {
            eprintln!("    {line}");
        }
    }
    eprintln!("Run `graft env sync` again to retry; finished downloads are kept.");
}

/// Prints a step when its state or text changes, and its bytes at most every two seconds.
#[derive(Default)]
struct Printer {
    last: BTreeMap<StepKey, (StepState, Option<String>, Instant)>,
}

impl Printer {
    fn show(&mut self, p: &SetupProgress) {
        let now = Instant::now();
        let changed = match self.last.get(&p.step) {
            Some((state, current, at)) => {
                *state != p.state
                    || (*current != p.current
                        && now.duration_since(*at) > Duration::from_millis(400))
                    || now.duration_since(*at) > Duration::from_secs(2)
            }
            None => true,
        };
        if !changed {
            return;
        }
        self.last.insert(p.step, (p.state, p.current.clone(), now));
        let state = match p.state {
            StepState::Waiting => "waiting",
            StepState::Running => "running",
            StepState::Done => "done",
            StepState::Skipped => "skipped",
            StepState::Failed => "FAILED",
        };
        let bytes = if p.total > 0 {
            let pct = (p.done as f64 / p.total as f64 * 100.0).min(100.0);
            format!(
                " {} of {}{} ({pct:.0}%)",
                size_label(p.done),
                if p.exact { "" } else { "about " },
                size_label(p.total)
            )
        } else {
            String::new()
        };
        let current = p
            .current
            .as_deref()
            .map(|c| format!(" - {c}"))
            .unwrap_or_default();
        eprintln!("[{:<8}] {state}{bytes}{current}", label(p.step));
    }
}

/// Naming an environment on the command line is consent for what building it downloads, except for one built on demand:
/// that one asks its question first (`--yes` answers it). The engine lock is taken (headless), so this never races the
/// app's own environment builds.
async fn sync(
    config: graft_core::Config,
    plugin: Option<String>,
    verbose: bool,
    yes: bool,
) -> CliResult {
    let session = engine::open(Mode::Headless, true, "graft env sync", config).await?;
    let local = session
        .local
        .clone()
        .expect("headless start has a local engine");
    let envs = local.runtime().workers.envs.clone();
    if envs.status().is_empty() {
        let message = no_environments(&local.config);
        session.close().await;
        return Err(CliError::failed(message));
    }
    let targets = match &plugin {
        Some(p) => match envs.env_of(p) {
            Some(env) => Some(vec![env]),
            None => {
                let registry = local.registry();
                let off = registry.disabled().iter().find(|d| d.name.as_str() == p);
                let message = match off {
                    Some(d) => format!("plugin {p} is turned off: {}", d.reason),
                    None => format!("no environment plans plugin {p:?}"),
                };
                session.close().await;
                return Err(CliError::failed(message));
            }
        },
        None => None,
    };
    let plan = envs.setup_plan(true, targets.as_deref()).await;
    print_plan(&plan);
    let asks = !plan.is_ready() && (targets.iter().flatten()).any(|id| envs.is_on_demand(id));
    if asks && !confirm("Build it?", yes) {
        session.close().await;
        return Ok(exit::OK);
    }
    let mut progress = envs.subscribe_progress();
    let printer = tokio::spawn(async move {
        let mut printer = Printer::default();
        while let Some(p) = progress.recv().await {
            printer.show(&p);
        }
    });
    let lines = verbose.then(|| {
        let mut events = envs.subscribe();
        tokio::spawn(async move {
            while let Some(e) = events.recv().await {
                if let Some(line) = e.line {
                    eprintln!("    uv [{}] {line}", e.env.0);
                }
            }
        })
    });
    let started = Instant::now();
    let result = envs.setup(targets.as_deref()).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    printer.abort();
    if let Some(l) = lines {
        l.abort();
    }
    let code = match result {
        Ok(built) => {
            for info in built {
                println!(
                    "{}\t{:?}\t{}",
                    info.id.0,
                    info.state,
                    info.torch_index.unwrap_or_default()
                );
            }
            eprintln!(
                "Setup finished in {:.0} s.",
                started.elapsed().as_secs_f64()
            );
            exit::OK
        }
        Err(f) => {
            print_failure(&f);
            exit::FAILED
        }
    };
    session.close().await;
    Ok(code)
}
