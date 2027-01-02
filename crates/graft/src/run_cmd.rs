//! `graft run`: submit a graph, follow it, print results, map the outcome to an exit code.

use crate::{
    batch,
    cli::RunArgs,
    engine::{self, Mode, Session},
    exit::{self, CliError, CliResult},
    graph_io, json_out,
};
use graft_core::{
    ApprovalDecision, EngineApi, EngineEvent, GraphSource, JobId, JobSnapshot, JobStatus,
    NodeRunState, RunRequest, RunTargets, graph::Origin,
};
use graft_engine::RunEvent;
use graft_types::folder;
use std::{
    collections::HashSet,
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

pub async fn run(args: RunArgs) -> CliResult {
    if args.skip_existing && args.each.is_none() && args.watch.is_none() {
        return Err(CliError::usage("--skip-existing needs --each or --watch"));
    }
    let mut graph = graph_io::load_graph(&args.graph)?;
    // The Queue names the run the way the app does: the graph's title, else the file's name.
    if graph.meta.title.is_empty() && Path::new(&args.graph).is_file() {
        graph.meta.title = graft_types::docfile::run_title("", Some(Path::new(&args.graph)));
    }
    let batch = if args.each.is_some() || args.watch.is_some() {
        Some(batch::file_input(&graph, args.each_input.as_deref())?)
    } else {
        None
    };
    // Resolved before the run starts: a bad pattern or CSV fails now, not after the engine is up.
    let files = match (&batch, args.each.as_deref()) {
        (Some(input), Some(spec)) => Some(batch::items(spec, input)?),
        _ => None,
    };
    let mut request = RunRequest {
        source: GraphSource::graph(graph),
        inputs: graph_io::inputs(&args.inputs)?,
        set: graph_io::sets(&args.sets)?,
        targets: targets(&args.targets),
        count: args.count,
        priority: 0,
        approvals: args.grants(),
        cache: graph_io::cache_mode(&args.cache)?,
        hold: Default::default(),
        values: Default::default(),
        origin: Origin::Cli,
    };
    let mut config = engine::load_config()?;
    if let Some(out) = &args.out {
        let out = std::path::absolute(out)?;
        folder::ready(&out).map_err(CliError::failed)?;
        config.outputs_dir = out;
    } else if let Some(out) = project_outputs(&args.graph) {
        // A workflow inside a project folder writes to `<project>/outputs`, as it does in the app.
        folder::ready(&out).map_err(CliError::failed)?;
        config.outputs_dir = out;
    }
    let mode = Mode::from_flags(args.attach, args.headless);
    let session = engine::open(mode, true, "graft run", config).await?;
    graph_io::anchor_folders(&*session.api, &mut request, Path::new(&args.graph)).await;
    if let GraphSource::Graph { graph, .. } = &request.source
        && let Err(e) = crate::plugin_git_cmd::run_check(&session.api, graph, &args.graph).await
    {
        session.close().await;
        return Err(e);
    }
    // What the run does not stop for (a changed bank or input file), from the pre-flight `graft validate` shares;
    // ports this command sets are left out, their values are not the file's.
    for file in graph_io::outside_files(&*session.api, &request, Path::new(&args.graph)).await {
        eprintln!("reads outside the workflow's folder: {file}");
    }
    // The run reads every file the workflow names, so the look ahead is not at this workflow as the app knows it.
    let ahead = match &request.source {
        GraphSource::Graph { graph, .. } => GraphSource::graph(graph.clone().with_new_id()),
        other => other.clone(),
    };
    if let Ok(found) = session.api.validate(ahead).await {
        let overridden = |d: &&graft_core::graph::Diagnostic| {
            request.set.iter().any(|(target, _)| {
                d.node
                    .as_ref()
                    .zip(d.port.as_ref())
                    .is_some_and(|(n, p)| *target == format!("{}:{}", n.0, p.0))
            })
        };
        for d in found
            .0
            .iter()
            .filter(|d| d.severity == graft_core::graph::Severity::Warning)
            .filter(|d| !overridden(d))
        {
            eprintln!("{}", crate::diag::line(d));
        }
    }
    if !args.json {
        eprintln!(
            "{}",
            if session.local.is_some() {
                "running headless"
            } else if session.app {
                "attached to the running app"
            } else {
                "attached to a running headless engine"
            }
        );
    }
    let outcome = match (&batch, files) {
        (Some(input), Some(files)) => each(&session, &request, input, files, &args).await,
        (Some(input), None) => watch(&session, &request, input, &args).await,
        _ => follow(&session, request, &args).await,
    };
    session.close().await;
    outcome
}

/// `<project>/outputs` when the graph file sits in a project folder (or up to four folders below one).
fn project_outputs(graph: &Path) -> Option<std::path::PathBuf> {
    let dir = std::path::absolute(graph).ok()?.parent()?.to_path_buf();
    graft_core::project::outputs_dir(&dir)
}

/// The nodes of the graph that name their saved files (a `filename_prefix` input): a batch run sets it
/// to the input file's stem.
async fn prefix_nodes(session: &Session, request: &RunRequest) -> Vec<String> {
    let GraphSource::Graph { graph, .. } = &request.source else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for (id, node) in graph.nodes.iter() {
        if let Ok(spec) = session.api.describe_node(node.ty.clone()).await
            && spec
                .inputs
                .iter()
                .any(|p| p.name.as_str() == "filename_prefix")
        {
            found.push(id.0.to_string());
        }
    }
    found
}

/// Where the save nodes of a batch write: the folder each one names (`--set node:folder=…` first), else `out`.
fn save_dirs(base: &RunRequest, nodes: &[String], out: &Path) -> Vec<std::path::PathBuf> {
    let GraphSource::Graph { graph, .. } = &base.source else {
        return vec![out.to_path_buf()];
    };
    let own = |id: &str| {
        let target = format!("{id}:folder");
        let set = base.set.iter().find(|(t, _)| **t == target);
        let set = set.map(|(_, v)| v.as_str().unwrap_or_default().to_owned());
        set.or_else(|| {
            let (_, node) = graph.nodes.iter().find(|(n, _)| n.0 == *id)?;
            match node.inputs.iter().find(|(p, _)| p.as_str() == "folder")?.1 {
                graft_core::graph::Input::Const { value } => value.as_str().map(str::to_owned),
                _ => None,
            }
        })
    };
    let dirs = nodes.iter().map(|id| own(id).unwrap_or_default());
    let mut dirs: Vec<_> = dirs
        .filter_map(|text| folder::resolve(out, &text).ok())
        .collect();
    dirs.push(out.to_path_buf());
    dirs
}

/// One batch file: skipped when its outputs exist (`--skip-existing`), else a run with the file as the
/// input and its stem as the filename prefix. A failure is reported and returned, not raised.
async fn one(
    session: &Session,
    base: &RunRequest,
    input: &str,
    prefixed: &[String],
    file: &Path,
    row: Option<&batch::Item>,
    args: &RunArgs,
) -> u8 {
    let stem = batch::stem(file);
    let out_dir = args
        .out
        .clone()
        .unwrap_or_else(|| session.config.outputs_dir.clone());
    if args.skip_existing
        && save_dirs(base, prefixed, &out_dir)
            .iter()
            .any(|d| batch::has_outputs(d, &stem))
    {
        eprintln!("skipping {}: outputs exist", file.display());
        return exit::OK;
    }
    let mut request = base.clone();
    if let Some(row) = row {
        request
            .inputs
            .extend(row.inputs.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    let abs = std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf());
    request.inputs.insert(
        input.into(),
        serde_json::json!({ "path": abs.to_string_lossy() }),
    );
    request.set.extend(
        prefixed
            .iter()
            .map(|n| (format!("{n}:filename_prefix"), serde_json::json!(stem))),
    );
    request.count = 1;
    eprintln!("== {}", file.display());
    match follow(session, request, args).await {
        Ok(code) => code,
        Err(e) => {
            eprintln!("graft: {}: {}", file.display(), e.message);
            e.code
        }
    }
}

/// The worse of two exit codes: cancelled stops everything, then failed.
fn worst(a: u8, b: u8) -> u8 {
    if a == exit::CANCELLED || b == exit::CANCELLED {
        exit::CANCELLED
    } else {
        a.max(b)
    }
}

async fn each(
    session: &Session,
    base: &RunRequest,
    input: &str,
    files: Vec<batch::Item>,
    args: &RunArgs,
) -> CliResult {
    let prefixed = prefix_nodes(session, base).await;
    let (mut code, mut failed) = (exit::OK, 0);
    for (at, item) in files.iter().enumerate() {
        let before = machine_fault();
        let c = one(
            session,
            base,
            input,
            &prefixed,
            &item.file,
            Some(item),
            args,
        )
        .await;
        if c == exit::FAILED || c == exit::INVALID {
            failed += 1;
        }
        code = worst(code, c);
        if code == exit::CANCELLED {
            break;
        }
        let left = files.len() - at - 1;
        if left > 0 && before.is_some() && before == machine_fault() {
            eprintln!(
                "stopped: two files in a row had the same error, and the others would too. {left} files are not run; --skip-existing goes on from here when it is put right"
            );
            break;
        }
    }
    if failed > 0 {
        eprintln!("{failed} of {} files failed", files.len());
    }
    Ok(code)
}

async fn watch(session: &Session, base: &RunRequest, input: &str, args: &RunArgs) -> CliResult {
    let dir = args.watch.as_deref().unwrap_or(Path::new("."));
    let mut watcher = batch::Watcher::new(args, dir)?;
    let prefixed = prefix_nodes(session, base).await;
    eprintln!("watching {} (Ctrl-C stops)", dir.display());
    let mut code = exit::OK;
    loop {
        for file in watcher.poll() {
            let c = one(session, base, input, &prefixed, &file, None, args).await;
            code = worst(code, c);
            if c == exit::CANCELLED {
                return Ok(exit::CANCELLED);
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(2)) => {}
            _ = tokio::signal::ctrl_c() => return Ok(if code == exit::OK { exit::OK } else { code }),
        }
    }
}

fn targets(names: &[String]) -> RunTargets {
    match names {
        [] => RunTargets::AllOutputs,
        [one] if one == "interface" => RunTargets::Interface,
        names => RunTargets::Nodes(names.to_vec()),
    }
}

async fn follow(session: &Session, request: RunRequest, args: &RunArgs) -> CliResult {
    let api = session.api.clone();
    let events = api.subscribe();
    // Ctrl-C before the jobs exist (the run waits for the Python setup in the app) stops it: dropping the call
    // takes the question back.
    let ids = tokio::select! {
        ids = api.run(request) => ids?,
        _ = tokio::signal::ctrl_c() => {
            eprintln!("cancelled");
            return Ok(exit::CANCELLED);
        }
    };
    let mut pending: HashSet<JobId> = ids.iter().cloned().collect();
    let mut printer = Printer {
        ids: ids.clone(),
        json: args.json,
        logs: args.logs,
        last_memory: None,
        paused: false,
    };
    let mut tick = tokio::time::interval(Duration::from_millis(1500));
    let mut interrupts = 0u32;
    while !pending.is_empty() {
        tokio::select! {
            event = events.recv() => match event {
                Ok(event) => {
                    printer.event(&event);
                    if let EngineEvent::Run { run: RunEvent::JobFinished { job, .. } } = &event {
                        pending.remove(job);
                    }
                    // Nobody can resume the queue of an engine that ends with this command.
                    if session.local.is_some() && faulty(&event) {
                        eprintln!("the {} runs that wait are not run", pending.len());
                        for job in &pending {
                            let _ = api.cancel(job.clone()).await;
                        }
                    }
                }
                Err(_) => return Err(CliError::failed("the engine closed the event stream")),
            },
            _ = tick.tick() => {
                // Fallback when an event was missed (a reconnect, a handover): ask for the state.
                for job in pending.clone() {
                    let Ok(snap) = api.job_status(job.clone()).await else {
                        continue;
                    };
                    if finished(&snap) {
                        printer.synth_finished(&snap);
                        pending.remove(&job);
                    } else if snap.status == JobStatus::Queued {
                        // It can have been paused before this command came.
                        printer.pause(snap.paused.as_deref());
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                interrupts += 1;
                if interrupts > 1 {
                    eprintln!("interrupted again: killing workers");
                    std::process::exit(i32::from(exit::CANCELLED));
                }
                eprintln!("interrupted: cancelling (press Ctrl-C again to kill the workers)");
                for job in &pending {
                    let _ = api.cancel(job.clone()).await;
                }
            }
        }
    }
    report(&api, &ids, session, args).await
}

/// The queue paused because its runs cannot go on.
fn faulty(event: &EngineEvent) -> bool {
    matches!(event, EngineEvent::Storage { state, .. }
        if state.paused.as_ref().is_some_and(|p| p.reason == graft_core::PauseReason::Fault))
}

/// The error of the last run, when it is one that every file would have: Python does not start, or its packages are
/// not right. `--each` and `--watch` queue one file at a time, so the queue has nothing to keep.
static MACHINE_FAULT: Mutex<Option<String>> = Mutex::new(None);

fn note_fault(snap: &JobSnapshot) {
    let error = snap.error.as_ref();
    let machine =
        error.filter(|e| ["worker_crashed", "dependency", "protocol"].contains(&e.kind.as_str()));
    let now = machine.map(|e| e.message.clone());
    *MACHINE_FAULT.lock().unwrap_or_else(PoisonError::into_inner) = now;
}

fn machine_fault() -> Option<String> {
    let fault = MACHINE_FAULT.lock();
    fault.unwrap_or_else(PoisonError::into_inner).clone()
}

fn finished(snap: &JobSnapshot) -> bool {
    matches!(
        snap.status,
        JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled
    )
}

async fn report(
    api: &Arc<dyn EngineApi>,
    ids: &[JobId],
    session: &Session,
    args: &RunArgs,
) -> CliResult {
    let (mut failed, mut cancelled) = (false, false);
    // Saved files by path; text results (Preview Text) by their text. Other previews live in the
    // session folder, which goes away with the command, so they are only in --json.
    let mut lines = Vec::new();
    for id in ids {
        let snap = api.job_status(id.clone()).await?;
        if snap.status != JobStatus::Cancelled {
            note_fault(&snap);
        }
        match snap.status {
            JobStatus::Failed => {
                failed = true;
                if let Some(err) = &snap.error {
                    let at = err
                        .node
                        .as_deref()
                        .map(|n| format!(" at node {n}"))
                        .unwrap_or_default();
                    eprintln!("job {} failed{at}: [{}] {}", id.0, err.kind, err.message);
                    if let Some(detail) = &err.detail {
                        eprintln!("  {detail}");
                    }
                    if err.fix.is_some() {
                        eprintln!(
                            "  a one-click fix exists (e.g. a lower memory mode); the app offers it, or edit the graph's loader input"
                        );
                    }
                } else {
                    eprintln!("job {} failed", id.0);
                }
            }
            JobStatus::Cancelled => cancelled = true,
            _ => {}
        }
        for out in &snap.outputs {
            match (out.kind, &out.text) {
                (graft_core::OutputKind::Saved, _) => lines.push(
                    copy_if_attached(&out.path, args, session)?
                        .display()
                        .to_string(),
                ),
                (_, Some(text)) => lines.push(format!("{}: {text}", out.node)),
                _ => {}
            }
        }
    }
    if !args.json {
        for l in lines {
            println!("{l}");
        }
    }
    Ok(if failed {
        exit::FAILED
    } else if cancelled {
        eprintln!("cancelled");
        exit::CANCELLED
    } else {
        exit::OK
    })
}

/// An attached run writes into the engine's own outputs folder; `--out` then copies the files.
fn copy_if_attached(
    path: &Path,
    args: &RunArgs,
    session: &Session,
) -> CliResult<std::path::PathBuf> {
    let (Some(out), None) = (&args.out, &session.local) else {
        return Ok(path.to_path_buf());
    };
    std::fs::create_dir_all(out)?;
    let name = path
        .file_name()
        .ok_or_else(|| CliError::failed(format!("output {} has no file name", path.display())))?;
    let target = out.join(name);
    std::fs::copy(path, &target)?;
    Ok(target)
}

/// "memory: VRAM 8.70 of 25.27 GB used, RAM ..., resident: name (gpu, 6.81 GB, keep loaded), ..." (a GB of memory is
/// 2^30 bytes, as the status bar has it)
fn memory_line(m: &graft_core::MemoryState) -> String {
    let size = graft_types::fs_util::memory_label;
    let gb = |b: u64| b as f64 / f64::from(1 << 30);
    let mem = |u: &Option<graft_core::MemUse>| {
        u.map_or_else(
            || "n/a".to_owned(),
            |u| format!("{:.2} of {:.2} GB used", gb(u.used), gb(u.total)),
        )
    };
    let models: Vec<String> = m
        .models
        .iter()
        .map(|r| {
            format!(
                "{} ({}, {}{}{})",
                r.label,
                format!("{:?}", r.tier).to_lowercase(),
                size(r.bytes),
                if r.in_use { ", in use" } else { "" },
                match r.residency {
                    graft_core::Residency::Auto => "",
                    graft_core::Residency::KeepLoaded => ", keep loaded",
                    graft_core::Residency::UnloadAfterUse => ", unload after use",
                }
            )
        })
        .collect();
    let results = m.results;
    let on_card = if results.vram_bytes > 0 {
        format!(", {} of VRAM", size(results.vram_bytes))
    } else {
        String::new()
    };
    format!(
        "memory: VRAM {}, RAM {}, pinned host {}; {} cached results: {} of RAM (at most {}){on_card}; resident: {}",
        mem(&m.vram),
        mem(&m.ram),
        size(m.pinned_host_bytes),
        results.entries,
        size(results.ram_bytes),
        size(results.ram_limit),
        if models.is_empty() {
            "none".to_owned()
        } else {
            models.join(", ")
        }
    )
}

struct Printer {
    ids: Vec<JobId>,
    json: bool,
    /// Log and worker-state events carry no job id; they are shown only on request.
    logs: bool,
    /// The last memory line printed (the picture repeats after every worker report).
    last_memory: Option<String>,
    /// The queue is paused, and that was said.
    paused: bool,
}

impl Printer {
    fn tag(&self, job: &JobId) -> Option<String> {
        let idx = self.ids.iter().position(|j| j == job)?;
        Some(if self.ids.len() > 1 {
            format!("[{}/{}] ", idx + 1, self.ids.len())
        } else {
            String::new()
        })
    }

    fn pause(&mut self, why: Option<&str>) {
        if std::mem::replace(&mut self.paused, why.is_some()) != why.is_some() && !self.json {
            eprintln!("{}", why.unwrap_or("the queue goes on"));
        }
    }

    fn event(&mut self, event: &EngineEvent) {
        // A pause is said once, and once more when it is over.
        if let EngineEvent::Storage { state, .. } = event {
            let now = state.paused.as_ref().map(|p| p.message.as_str());
            if !self.json {
                return self.pause(now);
            }
            if std::mem::replace(&mut self.paused, now.is_some()) == now.is_some() {
                return;
            }
        }
        if self.json {
            return self.json_line(event);
        }
        match event {
            EngineEvent::Run { run } => self.run_event(run),
            EngineEvent::ApprovalRequested { req } => {
                eprintln!("approval requested: {}", req.summary)
            }
            EngineEvent::ApprovalResolved {
                decision: ApprovalDecision::Denied { reason },
                ..
            } => {
                eprintln!(
                    "approval denied: {}",
                    reason.as_deref().unwrap_or("not approved")
                );
            }
            EngineEvent::Memory { state } if self.logs => {
                let line = memory_line(state);
                if self.last_memory.as_deref() != Some(line.as_str()) {
                    eprintln!("{line}");
                    self.last_memory = Some(line);
                }
            }
            _ => {}
        }
    }

    fn run_event(&self, run: &RunEvent) {
        match run {
            RunEvent::JobStarted { job } => {
                if let Some(t) = self.tag(job) {
                    eprintln!("{t}job {} started", job.0);
                }
            }
            RunEvent::Log {
                level,
                source,
                message,
            } if self.logs => eprintln!("[{level}] {source}: {message}"),
            RunEvent::WorkerState { env, state } if self.logs => eprintln!("worker {env}: {state}"),
            // With --logs the log line says it.
            RunEvent::NodeWarning { job, node, message } if !self.logs => {
                if let Some(t) = self.tag(job) {
                    eprintln!("{t}{node}: warning: {message}");
                }
            }
            RunEvent::NodeHeld { job, held } => {
                if let Some(t) = self.tag(job) {
                    eprintln!("{t}{}: held. {}", held.node, held.why);
                }
            }
            RunEvent::NodeState { job, node, state } => {
                let Some(t) = self.tag(job) else { return };
                match state {
                    NodeRunState::Cached => eprintln!("{t}{node}: cached"),
                    NodeRunState::Running { activity, .. } if activity.is_empty() => {
                        eprintln!("{t}{node}: running")
                    }
                    NodeRunState::Running { activity, .. } => {
                        eprintln!("{t}{node}: running ({activity})")
                    }
                    NodeRunState::Done { ms } => eprintln!("{t}{node}: done in {ms} ms"),
                    NodeRunState::Failed { message } => eprintln!("{t}{node}: failed: {message}"),
                    NodeRunState::Skipped => eprintln!("{t}{node}: skipped"),
                    NodeRunState::Cancelled => eprintln!("{t}{node}: cancelled"),
                    NodeRunState::Queued => {}
                }
            }
            _ => {}
        }
    }

    /// One `EngineEvent` per line for this run's jobs (previews and what a node streams are left out, the result follows; logs only with --logs).
    fn json_line(&self, event: &EngineEvent) {
        let ours = match event {
            EngineEvent::Run { run } => match run {
                RunEvent::NodePreview { .. }
                | RunEvent::NodeAudio { .. }
                | RunEvent::NodeText { .. }
                | RunEvent::NodeImage { .. } => false,
                RunEvent::Log { .. } | RunEvent::WorkerState { .. } => self.logs,
                RunEvent::JobQueued { job, .. }
                | RunEvent::JobStarted { job }
                | RunEvent::NodeState { job, .. }
                | RunEvent::NodeProgress { job, .. }
                | RunEvent::NodeWarning { job, .. }
                | RunEvent::NodeHeld { job, .. }
                | RunEvent::NodeOutputs { job, .. }
                | RunEvent::JobFinished { job, .. } => self.ids.contains(job),
            },
            EngineEvent::ApprovalRequested { .. }
            | EngineEvent::ApprovalResolved { .. }
            | EngineEvent::Storage { .. } => true,
            EngineEvent::Memory { .. } => self.logs,
            _ => false,
        };
        if ours {
            json_out::run(event);
        }
    }

    /// The final event for a job whose own event was missed.
    fn synth_finished(&self, snap: &JobSnapshot) {
        if !self.json {
            return;
        }
        let run = RunEvent::JobFinished {
            job: snap.job.clone(),
            status: snap.status,
            outputs: snap.outputs.clone(),
            error: snap.error.clone(),
        };
        json_out::run(&EngineEvent::Run { run });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_memory_line_shows_the_results_next_to_the_models() {
        let mut m = graft_core::MemoryState {
            ram: Some(graft_core::MemUse {
                used: 20 << 30,
                total: 64 << 30,
            }),
            ..Default::default()
        };
        m.results.entries = 7;
        m.results.ram_bytes = 444 << 20;
        m.results.ram_limit = 8 << 30;
        let line = memory_line(&m);
        assert!(line.contains("RAM 20.00 of 64.00 GB used"), "{line}");
        assert!(line.contains("7 cached results: 444 MB"), "{line}");
        assert!(line.contains("(at most 8.0 GB)"), "{line}");
        assert!(!line.contains("of VRAM"), "{line}");
        m.results.vram_bytes = 1_000_000_000;
        assert!(memory_line(&m).contains("of VRAM"));
    }
}
