//! Shared set-up and printing for the `drive` transcripts.

use graft_core::*;
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc, time::Instant};

pub fn repo_root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

pub fn say(text: impl AsRef<str>) {
    let t = T0.get_or_init(Instant::now).elapsed().as_secs_f64();
    println!("[{t:7.3}s] {}", text.as_ref());
}

/// The layered configuration (the development layer comes from the environment), with the plugin
/// folders of this checkout; `models` false drops the model roots so every model file is missing.
pub fn config(models: bool) -> Config {
    let cwd = std::env::current_dir().expect("cwd");
    let (mut config, _) = Config::load_from(&Layers::discover(&cwd)).expect("configuration");
    let root = repo_root();
    config.plugin_dirs = [
        "python/plugins/graft-core-nodes",
        "python/plugins/graft-detect",
        "python/graft-worker/plugins/graft-diag",
    ]
    .map(|p| root.join(p))
    .to_vec();
    if !models {
        config.models.roots.clear();
    }
    config.recipes_dir = Some(config.data_dir.join("drive-recipes"));
    config.recovery.interval_secs = 1;
    config
}

/// The configuration without the detect plugin: the worker scenarios build and start the same
/// environment as the diagnostic plugin's (the core pack and the diagnostic nodes).
pub fn worker_config() -> Config {
    let mut cfg = config(false);
    cfg.plugin_dirs.retain(|p| !p.ends_with("graft-detect"));
    cfg
}

/// The CLI's consent for the environment build the first worker run needs.
pub fn cli_grants() -> Vec<ApprovalGrant> {
    vec!["sync_environment".parse().expect("grant")]
}

pub fn start(config: Config, headless: bool) -> Arc<LocalEngine> {
    LocalEngine::start(config, headless).expect("engine start")
}

/// Prints the engine's events; progress is thinned out and previews are only counted.
pub fn print_events(engine: &LocalEngine) -> tokio::task::JoinHandle<()> {
    let rx = engine.subscribe();
    tokio::spawn(async move {
        while let Ok(ev) = rx.recv().await {
            match ev {
                EngineEvent::DocChanged {
                    doc,
                    revision,
                    origin,
                    label,
                    changes,
                } => say(format!(
                    "event doc_changed {} rev {revision} origin {origin:?} label {:?} (+{} nodes, -{} nodes, {} inputs)",
                    doc.0,
                    label.unwrap_or_default(),
                    changes.nodes_added.len(),
                    changes.nodes_removed.len(),
                    changes.inputs_changed.len()
                )),
                EngineEvent::DocOpened { doc } => say(format!("event doc_opened {}", doc.0)),
                EngineEvent::DocClosed { doc } => say(format!("event doc_closed {}", doc.0)),
                EngineEvent::SelectionChanged { doc } => {
                    say(format!("event selection_changed {}", doc.0))
                }
                EngineEvent::ModelsChanged => say("event models_changed"),
                EngineEvent::FoldersChanged => say("event folders_changed"),
                EngineEvent::RecipesChanged => say("event recipes_changed"),
                EngineEvent::AssetsChanged { ids } => {
                    say(format!("event assets_changed {}", ids.len()))
                }
                EngineEvent::ApprovalRequested { req } => say(format!(
                    "event approval_requested {} {}: {}",
                    req.id,
                    req.kind.tag(),
                    req.summary
                )),
                EngineEvent::ApprovalResolved { id, decision } => {
                    say(format!("event approval_resolved {id}: {decision:?}"))
                }
                EngineEvent::Run { run } => print_run(run),
                EngineEvent::PluginsChanged => say("event plugins_changed"),
                EngineEvent::ModelDownload { progress } => say(format!(
                    "event model_download {}/{}: {:?} {} of {} bytes",
                    progress.plugin,
                    progress.model,
                    progress.state,
                    progress.done_bytes,
                    progress.total_bytes
                )),
                EngineEvent::Preparation { preparation: p } => say(format!(
                    "event preparation {}: {:?}, {} of {} bytes",
                    p.title, p.state, p.done_bytes, p.total_bytes
                )),
                EngineEvent::Storage { state, removed } => say(format!(
                    "event storage: temp {} bytes, cache {} bytes, {} preview(s) removed, paused: {}",
                    state.temp.bytes,
                    state.cache.bytes,
                    removed.len(),
                    state.paused.is_some()
                )),
                EngineEvent::OutputsMarked { paths, mark } => {
                    say(format!("event {} output(s) marked: {mark:?}", paths.len()))
                }
                EngineEvent::Memory { state } => say(format!(
                    "event memory: vram {:?}, {} model(s) resident, pinned host {} MiB",
                    state.vram.map(|v| (v.used >> 20, v.total >> 20)),
                    state.models.len(),
                    state.pinned_host_bytes >> 20
                )),
            }
        }
    })
}

fn print_run(run: graft_engine::RunEvent) {
    use graft_engine::RunEvent::*;
    match run {
        JobQueued { job, .. } => say(format!("event job_queued {}", job.0)),
        JobStarted { job } => say(format!("event job_started {}", job.0)),
        JobFinished {
            job,
            status,
            outputs,
            error,
        } => say(format!(
            "event job_finished {} {status:?} outputs={} error={:?}",
            job.0,
            outputs.len(),
            error.map(|e| e.message)
        )),
        NodeState { node, state, .. } => say(format!("event node {node}: {}", state_text(&state))),
        NodeProgress {
            node,
            step,
            total,
            activity,
            ..
        } if step == total => say(format!("event progress {node} {activity} {step}/{total}")),
        NodeProgress { .. } => {}
        NodeHeld { held, .. } => say(format!("event held {}: {}", held.node, held.why)),
        NodePreview {
            node,
            step,
            width,
            height,
            ..
        } => say(format!("event preview {node} step {step} {width}x{height}")),
        NodeAudio {
            node, port, pcm, ..
        } => say(format!("event audio {node}.{port}: {} bytes", pcm.len())),
        NodeText {
            node, port, text, ..
        } => say(format!("event text {node}.{port}: {text:?}")),
        NodeImage {
            node,
            port,
            index,
            width,
            height,
            ..
        } => say(format!(
            "event image {node}.{port}: picture {index}, {width}x{height}"
        )),
        WorkerState { env, state } => say(format!("event worker {env}: {state}")),
        NodeWarning { node, message, .. } => say(format!("event warning {node}: {message}")),
        NodeOutputs { node, outputs, .. } => say(format!(
            "event node_outputs {node}: {}",
            outputs
                .iter()
                .map(|o| format!(
                    "{}:{} {} {} bytes meta {}",
                    o.port, o.index, o.mime, o.bytes, o.meta
                ))
                .collect::<Vec<_>>()
                .join("; ")
        )),
        Log {
            level,
            source,
            message,
        } if !source.starts_with("worker:") => say(format!(
            "log {level} {source}: {}",
            message.chars().take(140).collect::<String>()
        )),
        Log { .. } => {}
    }
}

pub fn state_text(s: &NodeRunState) -> String {
    match s {
        NodeRunState::Done { ms } => format!("done {ms} ms"),
        NodeRunState::Failed { message } => format!("failed: {message}"),
        NodeRunState::Running {
            step,
            total,
            activity,
        } => format!("running {activity} {step}/{total}"),
        other => format!("{other:?}").to_lowercase(),
    }
}

pub fn summary(s: &JobSnapshot) {
    say(format!("RESULT job {} {:?}", s.job.0, s.status));
    if let Some(e) = &s.error {
        say(format!(
            "       error kind={} node={:?}: {}",
            e.kind, e.node, e.message
        ));
    }
    for (node, state) in &s.nodes {
        say(format!("       node {node:<24} {}", state_text(state)));
    }
    for o in &s.outputs {
        say(format!(
            "       output {}:{} {} {} bytes {}x{}",
            o.node,
            o.port,
            o.path.display(),
            o.bytes,
            o.width.unwrap_or(0),
            o.height.unwrap_or(0)
        ));
    }
}

pub fn graph(id: u32, title: &str, nodes: Value) -> graft_graph::GraphDoc {
    let text = json!({"format": "graft.graph", "version": 1, "id": format!("0193c6a8-0000-7000-8000-0000000d7{id:03x}"), "meta": {"title": title}, "nodes": nodes});
    graft_graph::GraphDoc::load(&text.to_string()).expect("graph")
}

pub fn run_request(source: GraphSource, origin: graft_graph::Origin) -> RunRequest {
    RunRequest {
        source,
        inputs: Default::default(),
        set: Vec::new(),
        targets: RunTargets::AllOutputs,
        count: 1,
        priority: 0,
        approvals: Vec::new(),
        cache: CacheMode::Use,
        hold: Default::default(),
        values: Default::default(),
        origin,
    }
}
