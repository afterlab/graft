//! Shared helpers for the supervisor transcripts: a timestamped printer, the pool set-up from the
//! repository's plugins, and `Execute` frames for the diagnostic nodes.

use graft_protocol::*;
use graft_types::{PluginManifest, PortName, Type};
use graft_workers::*;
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
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

/// The configured data dir (per lane) or a folder under the system temp dir.
pub fn data_dir() -> PathBuf {
    std::env::var_os("GRAFT_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("graft-supervisor-demo"))
}

pub fn load_manifest(dir: &Path) -> (PluginManifest, PathBuf) {
    let text = std::fs::read_to_string(dir.join("graft-plugin.json")).expect("plugin manifest");
    (
        serde_json::from_str(&text).expect("manifest parses"),
        dir.to_path_buf(),
    )
}

/// The core pack and the diagnostic plugin, as the registry would hand them over.
pub fn plugins() -> Vec<(PluginManifest, PathBuf)> {
    let root = repo_root();
    vec![
        load_manifest(&root.join("python/plugins/graft-core-nodes")),
        load_manifest(&root.join("python/graft-worker/plugins/graft-diag")),
    ]
}

pub fn config(data: &Path) -> WorkersConfig {
    let dir = |name: &str| {
        let d = data.join("worker").join(name);
        std::fs::create_dir_all(&d).expect("worker dir");
        d.to_string_lossy().into_owned()
    };
    WorkersConfig::new(WorkerDirs {
        temp: dir("temp"),
        cache: dir("cache"),
        outputs: dir("outputs"),
    })
}

/// A pool over the planned environments, with transcript printers for lifecycle and log lines.
pub fn pool(config: WorkersConfig) -> (Arc<WorkerPool>, EnvId) {
    pool_with(config, &plugins())
}

/// `pool` over the given plugins; the environment returned is the one serving `graft.diag`.
pub fn pool_with(
    config: WorkersConfig,
    plugins: &[(PluginManifest, PathBuf)],
) -> (Arc<WorkerPool>, EnvId) {
    let envs = Arc::new(EnvManager::new(UvLocator::from_env(), data_dir()));
    let planned = envs.plan(plugins);
    let env = envs.env_of("graft.diag").expect("diag plugin planned");
    let info = planned.iter().find(|e| e.id == env).expect("planned env");
    say(format!(
        "environment {env}: group {} plugins [{}] state {:?}",
        info.group,
        info.plugins
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>()
            .join(", "),
        info.state
    ));
    let pool = Arc::new(WorkerPool::new(config, envs));
    let mut life = pool.subscribe();
    tokio::spawn(async move {
        while let Some((env, state)) = life.recv().await {
            match &state {
                WorkerLifecycle::Crashed { last_stderr, .. } => say(format!(
                    "lifecycle {env}: {state}; last stderr: {:?}",
                    last_stderr.iter().rev().take(3).rev().collect::<Vec<_>>()
                )),
                _ => say(format!("lifecycle {env}: {state}")),
            }
        }
    });
    let mut logs = pool.subscribe_logs();
    tokio::spawn(async move {
        while let Some((env, line)) = logs.recv().await {
            LOG_LINES.fetch_add(1, Ordering::Relaxed);
            if !QUIET_LOGS.load(Ordering::Relaxed) || line.starts_with("host:") {
                say(format!(
                    "log    worker:{env} | {}",
                    line.chars().take(140).collect::<String>()
                ));
            }
        }
    });
    (pool, env)
}

/// Node entries and output names from the diag manifest.
pub fn diag_node(node: &str) -> (String, String, Vec<PortName>) {
    let (manifest, _) = load_manifest(&repo_root().join("python/graft-worker/plugins/graft-diag"));
    let spec = manifest
        .nodes
        .iter()
        .find(|n| n.id == node)
        .unwrap_or_else(|| panic!("diag node {node}"));
    let entry = spec
        .implementations
        .first()
        .expect("implementation")
        .entry
        .clone();
    (
        format!("{}@{}/{}", manifest.name, spec.version, spec.id),
        entry,
        spec.outputs.iter().map(|o| o.name.clone()).collect(),
    )
}

pub fn exec(task: TaskId, node: &str, inputs: &[(&str, &str, Value)]) -> Execute {
    let (node_type, entry, want) = diag_node(node);
    let inputs: BTreeMap<PortName, ValueDesc> = inputs
        .iter()
        .map(|(name, ty, value)| {
            let ty = Type::from_str(ty).unwrap_or_else(|e| panic!("type {ty}: {e:?}"));
            (
                PortName::new(*name),
                ValueDesc {
                    ty,
                    repr: ValueRepr::Inline {
                        value: value.clone(),
                    },
                    meta: ValueMeta::None,
                },
            )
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
        preview: PreviewSpec {
            enabled: false,
            max_side: 320,
            min_interval_ms: 250,
            method: String::new(),
        },
        hints: ExecHints::default(),
        outputs_dir: None,
        model_roots: Vec::new(),
        sink: None,
        effect: None,
        hold: None,
    }
}

/// Run a task, printing its events; returns the outcome.
pub async fn run(handle: &WorkerHandle, req: Execute) -> Result<TaskOutcome, WorkerError> {
    let task = req.task;
    say(format!(
        "host   -> execute task {task} {} on pid {}",
        req.node_type,
        handle.pid()
    ));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let printer = tokio::spawn(async move {
        while let Some(ev) = rx.recv().await {
            match ev {
                TaskEvent::Started => say(format!("task {task}: started")),
                TaskEvent::Progress(p) => say(format!(
                    "task {task}: progress {} {}/{}",
                    p.activity, p.step, p.total
                )),
                TaskEvent::Preview(p) => {
                    say(format!("task {task}: preview {}x{}", p.width, p.height))
                }
                TaskEvent::AudioChunk(c) => say(format!(
                    "task {task}: audio chunk {} {} Hz x{}",
                    c.port, c.sample_rate, c.channels
                )),
                TaskEvent::TextChunk(c) => say(format!("task {task}: {} {:?}", c.port, c.text)),
                TaskEvent::ImageChunk(c) => {
                    say(format!("task {task}: {} picture {}", c.port, c.index))
                }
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
                    ValueRepr::Resident {
                        id,
                        worker,
                        descriptor,
                    } => format!(
                        "{}=resident#{id}@{worker} descriptor={} meta={:?}",
                        k.as_str(),
                        descriptor.is_some(),
                        v.meta
                    ),
                    other => format!("{}={:?}", k.as_str(), std::mem::discriminant(other)),
                })
                .collect();
            format!("DONE in {} ms: {}", stats.ms, outs.join(", "))
        }
        Ok(TaskOutcome::Returned { result, stats }) => {
            format!("RETURNED in {} ms: {result}", stats.ms)
        }
        Ok(TaskOutcome::Failed(e)) => {
            let detail: Vec<&str> = e.detail.as_deref().unwrap_or("").lines().collect();
            let tail = detail
                .iter()
                .rev()
                .take(4)
                .rev()
                .cloned()
                .collect::<Vec<_>>();
            format!(
                "FAILED kind={:?} message={:?} hint={:?} detail ({} lines, last: {:?})",
                e.kind,
                e.message,
                e.hint,
                detail.len(),
                tail
            )
        }
        Ok(TaskOutcome::Cancelled) => "CANCELLED".into(),
        Err(e) => format!("ERROR {e}"),
    }
}

/// A folder under `GRAFT_SCRATCH_DIR` (else the system temp dir) for scratch plugins.
pub fn scratch(name: &str) -> PathBuf {
    std::env::var_os("GRAFT_SCRATCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(name)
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

/// A scratch copy of the core pack (same plugin name, so the same environment id) whose lock can
/// pin another version of one package, the way a plugin update changes it.
pub struct ScratchCore {
    pub dir: PathBuf,
    lock_file: PathBuf,
    original: String,
    package: &'static str,
    locked: &'static str,
}

impl ScratchCore {
    /// Copies the core pack to `<scratch>/<name>/graft-core`; its lock must pin `package locked`.
    pub fn new(name: &str, package: &'static str, locked: &'static str) -> anyhow::Result<Self> {
        let dir = scratch(name).join("graft-core");
        let _ = std::fs::remove_dir_all(&dir);
        copy_dir(&repo_root().join("python/plugins/graft-core-nodes"), &dir)?;
        let lock_file = dir.join("uv.lock");
        let original = std::fs::read_to_string(&lock_file)?;
        let core = Self {
            dir,
            lock_file,
            original,
            package,
            locked,
        };
        anyhow::ensure!(
            core.original.contains(&core.entry(locked)),
            "the core lock no longer pins {package} {locked}"
        );
        say(format!(
            "scratch copy of graft.core (same plugin name, so the same environment id); its lock pins {package} {locked}"
        ));
        Ok(core)
    }

    /// The core pack and the diagnostic plugin, with the scratch copy in place of the core pack.
    pub fn plugins(&self) -> Vec<(PluginManifest, PathBuf)> {
        let mut plugins = plugins();
        plugins[0] = load_manifest(&self.dir);
        plugins
    }

    /// Rewrite the lock to pin `version` instead of the original one.
    pub fn pin(&self, version: &str) -> std::io::Result<()> {
        std::fs::write(
            &self.lock_file,
            self.original
                .replace(&self.entry(self.locked), &self.entry(version)),
        )
    }

    pub fn restore(&self) -> std::io::Result<()> {
        std::fs::write(&self.lock_file, &self.original)
    }

    fn entry(&self, version: &str) -> String {
        format!("name = \"{}\"\nversion = \"{version}\"", self.package)
    }
}

/// Re-plan and print the environment's state and lock hash.
pub fn replan(pool: &WorkerPool, plugins: &[(PluginManifest, PathBuf)], env: &EnvId) {
    let info = pool
        .envs
        .plan(plugins)
        .into_iter()
        .find(|i| &i.id == env)
        .expect("planned");
    say(format!(
        "   plan: env {} state={:?} lock_hash={:?}",
        info.id,
        info.state,
        short(&info.lock_hash)
    ));
}

/// The first 16 hex digits of a hash (all of it when shorter).
pub fn short(hash: &str) -> &str {
    &hash[..hash.len().min(16)]
}

/// Print environment build phases and uv output lines until aborted.
pub fn print_env_events(envs: &EnvManager) -> tokio::task::JoinHandle<()> {
    let mut events = envs.subscribe();
    tokio::spawn(async move {
        while let Some(ev) = events.recv().await {
            match ev.line {
                Some(line) => say(format!("env {} uv | {line}", ev.env)),
                None => say(format!("env {} phase {}", ev.env, ev.phase)),
            }
        }
    })
}

/// `kill -<sig> <pid>` (the demo plays the user, the OOM killer or a debugger).
pub fn signal(pid: u32, sig: &str) {
    let status = std::process::Command::new("kill")
        .arg(format!("-{sig}"))
        .arg(pid.to_string())
        .status()
        .expect("kill");
    say(format!("demo   kill -{sig} {pid} -> {status}"));
}

pub async fn sleep_s(s: f64) {
    tokio::time::sleep(Duration::from_secs_f64(s)).await;
}
