//! Shared helpers for the supervisor transcripts: a timestamped printer, the pool set-up from the
//! repository's plugins, and `Execute` frames for the diagnostic nodes.

use leaxer_protocol::*;
use leaxer_types::{PluginManifest, PortName, Type};
use leaxer_workers::*;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

static T0: OnceLock<Instant> = OnceLock::new();
/// Log lines received (all of them) and whether they are printed.
pub static LOG_LINES: AtomicU64 = AtomicU64::new(0);
pub static QUIET_LOGS: AtomicBool = AtomicBool::new(false);

pub fn say(text: impl AsRef<str>) {
    let t = T0.get_or_init(Instant::now).elapsed().as_secs_f64();
    println!("[{t:8.3}s] {}", text.as_ref());
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repository root")
}

/// The configured data dir (per lane) or a folder under the system temp dir.
pub fn data_dir() -> PathBuf {
    std::env::var_os("LEAXER_DATA_DIR").map(PathBuf::from).unwrap_or_else(|| std::env::temp_dir().join("leaxer-supervisor-demo"))
}

pub fn load_manifest(dir: &Path) -> (PluginManifest, PathBuf) {
    let text = std::fs::read_to_string(dir.join("leaxer-plugin.json")).expect("plugin manifest");
    (serde_json::from_str(&text).expect("manifest parses"), dir.to_path_buf())
}

/// The core pack and the diagnostic plugin, as the registry would hand them over.
pub fn plugins() -> Vec<(PluginManifest, PathBuf)> {
    let root = repo_root();
    vec![load_manifest(&root.join("python/plugins/leaxer-core")), load_manifest(&root.join("python/leaxer-worker/plugins/leaxer-diag"))]
}

pub fn config(data: &Path) -> WorkersConfig {
    let dir = |name: &str| {
        let d = data.join("worker").join(name);
        std::fs::create_dir_all(&d).expect("worker dir");
        d.to_string_lossy().into_owned()
    };
    WorkersConfig::new(WorkerDirs { temp: dir("temp"), cache: dir("cache"), outputs: dir("outputs") })
}

/// A pool over the planned environments, with transcript printers for lifecycle and log lines.
pub fn pool(config: WorkersConfig) -> (Arc<WorkerPool>, EnvId) {
    pool_with(config, &plugins())
}

/// `pool` over the given plugins; the environment returned is the one serving `leaxer.diag`.
pub fn pool_with(config: WorkersConfig, plugins: &[(PluginManifest, PathBuf)]) -> (Arc<WorkerPool>, EnvId) {
    let envs = Arc::new(EnvManager::new(UvLocator::from_env(), data_dir()));
    let planned = envs.plan(plugins);
    let env = envs.env_of("leaxer.diag").expect("diag plugin planned");
    let info = planned.iter().find(|e| e.id == env).expect("planned env");
    say(format!("environment {env}: group {} plugins [{}] state {:?}", info.group, info.plugins.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", "), info.state));
    let pool = Arc::new(WorkerPool::new(config, envs));
    let mut life = pool.subscribe();
    tokio::spawn(async move {
        while let Some((env, state)) = life.recv().await {
            match &state {
                WorkerLifecycle::Crashed { last_stderr, .. } => say(format!("lifecycle {env}: {state}; last stderr: {:?}", last_stderr.iter().rev().take(3).rev().collect::<Vec<_>>())),
                _ => say(format!("lifecycle {env}: {state}")),
            }
        }
    });
    let mut logs = pool.subscribe_logs();
    tokio::spawn(async move {
        while let Some((env, line)) = logs.recv().await {
            LOG_LINES.fetch_add(1, Ordering::Relaxed);
            if !QUIET_LOGS.load(Ordering::Relaxed) || line.starts_with("host:") {
                say(format!("log    worker:{env} | {}", line.chars().take(140).collect::<String>()));
            }
        }
    });
    (pool, env)
}

/// Node entries and output names from the diag manifest.
pub fn diag_node(node: &str) -> (String, String, Vec<PortName>) {
    let (manifest, _) = load_manifest(&repo_root().join("python/leaxer-worker/plugins/leaxer-diag"));
    let spec = manifest.nodes.iter().find(|n| n.id == node).unwrap_or_else(|| panic!("diag node {node}"));
    let entry = spec.implementations.first().expect("implementation").entry.clone();
    (format!("{}@{}/{}", manifest.name, spec.version, spec.id), entry, spec.outputs.iter().map(|o| o.name.clone()).collect())
}

pub fn exec(task: TaskId, node: &str, inputs: &[(&str, &str, Value)]) -> Execute {
    let (node_type, entry, want) = diag_node(node);
    let inputs: BTreeMap<PortName, ValueDesc> = inputs
        .iter()
        .map(|(name, ty, value)| {
            let ty = Type::from_str(ty).unwrap_or_else(|e| panic!("type {ty}: {e:?}"));
            (PortName::new(*name), ValueDesc { ty, repr: ValueRepr::Inline { value: value.clone() }, meta: ValueMeta::None })
        })
        .collect();
    Execute {
        task,
        job: "demo".into(),
        node_path: format!("n{task}"),
        node_type,
        entry,
        inputs,
        want,
        cache_key: None,
        preview: PreviewSpec { enabled: false, max_side: 320, min_interval_ms: 250 },
        hints: ExecHints::default(),
        sink: None,
        effect: None,
    }
}

/// Run a task, printing its events; returns the outcome.
pub async fn run(handle: &WorkerHandle, req: Execute) -> Result<TaskOutcome, WorkerError> {
    let task = req.task;
    say(format!("host   -> execute task {task} {} on pid {}", req.node_type, handle.pid()));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let printer = tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            match ev {
                TaskEvent::Started => say(format!("task {task}: started")),
                TaskEvent::Progress(p) => say(format!("task {task}: progress {} {}/{}", p.activity, p.step, p.total)),
                TaskEvent::Preview(p) => say(format!("task {task}: preview {}x{}", p.width, p.height)),
                TaskEvent::Log(l) => say(format!("task {task}: log {} {}", l.level, l.message)),
            }
        }
    });
    let outcome = handle.execute(req, tx).await;
    let _ = printer.await;
    say(format!("task {task}: {}", describe(&outcome)));
    outcome
}

pub fn describe(outcome: &Result<TaskOutcome, WorkerError>) -> String {
    match outcome {
        Ok(TaskOutcome::Done { outputs, stats }) => {
            let outs: Vec<String> = outputs
                .iter()
                .map(|(k, v)| match &v.repr {
                    ValueRepr::Inline { value } => format!("{}={}", k.as_str(), value),
                    ValueRepr::Resident { id, worker, descriptor } => format!("{}=resident#{id}@{worker} descriptor={} meta={:?}", k.as_str(), descriptor.is_some(), v.meta),
                    other => format!("{}={:?}", k.as_str(), std::mem::discriminant(other)),
                })
                .collect();
            format!("DONE in {} ms: {}", stats.ms, outs.join(", "))
        }
        Ok(TaskOutcome::Failed(e)) => {
            let detail: Vec<&str> = e.detail.as_deref().unwrap_or("").lines().collect();
            let tail = detail.iter().rev().take(4).rev().cloned().collect::<Vec<_>>();
            format!("FAILED kind={:?} message={:?} hint={:?} detail ({} lines, last: {:?})", e.kind, e.message, e.hint, detail.len(), tail)
        }
        Ok(TaskOutcome::Cancelled) => "CANCELLED".into(),
        Err(e) => format!("ERROR {e}"),
    }
}

/// A folder under `LEAXER_SCRATCH_DIR` (else the system temp dir) for scratch plugins.
pub fn scratch(name: &str) -> PathBuf {
    std::env::var_os("LEAXER_SCRATCH_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir).join(name)
}

/// Copy a plugin folder (sources, manifest, lock), skipping bytecode caches.
pub fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let (src, dst) = (entry.path(), to.join(entry.file_name()));
        if entry.file_type()?.is_dir() {
            if entry.file_name() != "__pycache__" {
                copy_dir(&src, &dst)?;
            }
        } else {
            std::fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

/// `kill -<sig> <pid>` (the demo plays the user, the OOM killer or a debugger).
pub fn signal(pid: u32, sig: &str) {
    let status = std::process::Command::new("kill").arg(format!("-{sig}")).arg(pid.to_string()).status().expect("kill");
    say(format!("demo   kill -{sig} {pid} -> {status}"));
}

pub async fn sleep_s(s: f64) {
    tokio::time::sleep(Duration::from_secs_f64(s)).await;
}
