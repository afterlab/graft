//! `leaxer run`: submit a graph, follow it, print results, map the outcome to an exit code.

use crate::{
    cli::RunArgs,
    engine::{self, Mode, Session},
    exit::{self, CliError, CliResult},
    graph_io,
};
use leaxer_core::{
    graph::Origin, ApprovalDecision, EngineApi, EngineEvent, GraphSource, JobId, JobSnapshot, JobStatus, NodeRunState, RunRequest, RunTargets,
};
use leaxer_engine::RunEvent;
use std::{collections::HashSet, path::Path, sync::Arc, time::Duration};

pub async fn run(args: RunArgs) -> CliResult {
    let graph = graph_io::load_graph(&args.graph)?;
    let request = RunRequest {
        source: GraphSource::Graph { graph },
        inputs: graph_io::inputs(&args.inputs)?,
        set: graph_io::sets(&args.sets)?,
        targets: targets(&args.targets),
        count: args.count.max(1),
        priority: 0,
        // Side-effect nodes run only when the user asked for them on this command line.
        approve_effects: args.approve.iter().any(|g| g.kind == leaxer_core::ApprovalKindTag::SideEffect),
        approvals: args.approve.clone(),
        cache: graph_io::cache_mode(&args.cache)?,
        origin: Origin::Cli,
    };
    let mut config = engine::load_config()?;
    if let Some(out) = &args.out {
        std::fs::create_dir_all(out)?;
        config.outputs_dir = std::path::absolute(out)?;
    }
    let mode = Mode::from_flags(args.attach, args.headless);
    let session = engine::open(mode, true, "leaxer run", config).await?;
    if !args.json {
        eprintln!("{}", if session.local.is_some() { "running headless" } else if session.app { "attached to the running app" } else { "attached to a running headless engine" });
    }
    let outcome = follow(&session, request, &args).await;
    session.close().await;
    outcome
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
    let ids = api.run(request).await?;
    let mut pending: HashSet<JobId> = ids.iter().cloned().collect();
    let mut printer = Printer { ids: ids.clone(), json: args.json, logs: args.logs };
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
                }
                Err(_) => return Err(CliError::failed("the engine closed the event stream")),
            },
            _ = tick.tick() => {
                // Fallback when an event was missed (a reconnect, a handover): ask for the state.
                for job in pending.clone() {
                    if let Ok(snap) = api.job_status(job.clone()).await && finished(&snap) {
                        printer.synth_finished(&snap);
                        pending.remove(&job);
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

fn finished(snap: &JobSnapshot) -> bool {
    matches!(snap.status, JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled)
}

async fn report(api: &Arc<dyn EngineApi>, ids: &[JobId], session: &Session, args: &RunArgs) -> CliResult {
    let (mut failed, mut cancelled) = (false, false);
    let mut paths = Vec::new();
    for id in ids {
        let snap = api.job_status(id.clone()).await?;
        match snap.status {
            JobStatus::Failed => {
                failed = true;
                if let Some(err) = &snap.error {
                    let at = err.node.as_deref().map(|n| format!(" at node {n}")).unwrap_or_default();
                    eprintln!("job {} failed{at}: [{}] {}", id.0, err.kind, err.message);
                    if let Some(detail) = &err.detail {
                        eprintln!("  {detail}");
                    }
                    if err.fix.is_some() {
                        eprintln!("  a one-click fix exists (e.g. a lower memory mode); the app offers it, or edit the graph's loader input");
                    }
                } else {
                    eprintln!("job {} failed", id.0);
                }
            }
            JobStatus::Cancelled => cancelled = true,
            _ => {}
        }
        for out in &snap.outputs {
            paths.push(copy_if_attached(&out.path, args, session)?);
        }
    }
    if !args.json {
        for p in paths {
            println!("{}", p.display());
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
fn copy_if_attached(path: &Path, args: &RunArgs, session: &Session) -> CliResult<std::path::PathBuf> {
    let (Some(out), None) = (&args.out, &session.local) else { return Ok(path.to_path_buf()) };
    std::fs::create_dir_all(out)?;
    let name = path.file_name().ok_or_else(|| CliError::failed(format!("output {} has no file name", path.display())))?;
    let target = out.join(name);
    std::fs::copy(path, &target)?;
    Ok(target)
}

struct Printer {
    ids: Vec<JobId>,
    json: bool,
    /// Log and worker-state events carry no job id; they are shown only on request.
    logs: bool,
}

impl Printer {
    fn tag(&self, job: &JobId) -> Option<String> {
        let idx = self.ids.iter().position(|j| j == job)?;
        Some(if self.ids.len() > 1 { format!("[{}/{}] ", idx + 1, self.ids.len()) } else { String::new() })
    }

    fn event(&mut self, event: &EngineEvent) {
        if self.json {
            return self.json_line(event);
        }
        match event {
            EngineEvent::Run { run } => self.run_event(run),
            EngineEvent::ApprovalRequested { req } => eprintln!("approval requested: {}", req.summary),
            EngineEvent::ApprovalResolved { decision: ApprovalDecision::Denied { reason }, .. } => {
                eprintln!("approval denied: {}", reason.as_deref().unwrap_or("not approved"));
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
            RunEvent::Log { level, source, message } if self.logs => eprintln!("[{level}] {source}: {message}"),
            RunEvent::WorkerState { env, state } if self.logs => eprintln!("worker {env}: {state}"),
            RunEvent::NodeState { job, node, state } => {
                let Some(t) = self.tag(job) else { return };
                match state {
                    NodeRunState::Cached => eprintln!("{t}{node}: cached"),
                    NodeRunState::Running { activity, .. } => eprintln!("{t}{node}: running ({activity})"),
                    NodeRunState::Done { ms } => eprintln!("{t}{node}: done in {ms} ms"),
                    NodeRunState::Failed { message } => eprintln!("{t}{node}: failed: {message}"),
                    NodeRunState::Skipped => eprintln!("{t}{node}: skipped"),
                    NodeRunState::Queued => {}
                }
            }
            _ => {}
        }
    }

    /// One `EngineEvent` per line for this run's jobs (previews carry pixels and are left out; logs only with --logs).
    fn json_line(&self, event: &EngineEvent) {
        let ours = match event {
            EngineEvent::Run { run } => match run {
                RunEvent::NodePreview { .. } => false,
                RunEvent::Log { .. } | RunEvent::WorkerState { .. } => self.logs,
                RunEvent::JobQueued { job }
                | RunEvent::JobStarted { job }
                | RunEvent::NodeState { job, .. }
                | RunEvent::NodeProgress { job, .. }
                | RunEvent::NodeOutputs { job, .. }
                | RunEvent::JobFinished { job, .. } => self.ids.contains(job),
            },
            EngineEvent::ApprovalRequested { .. } | EngineEvent::ApprovalResolved { .. } => true,
            _ => false,
        };
        if ours && let Ok(line) = serde_json::to_string(event) {
            println!("{line}");
        }
    }

    /// The final event for a job whose own event was missed.
    fn synth_finished(&self, snap: &JobSnapshot) {
        if !self.json {
            return;
        }
        let run = RunEvent::JobFinished { job: snap.job.clone(), status: snap.status.clone(), outputs: snap.outputs.clone(), error: snap.error.clone() };
        if let Ok(line) = serde_json::to_string(&EngineEvent::Run { run }) {
            println!("{line}");
        }
    }
}
