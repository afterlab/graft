//! Set-up for the runtime transcripts: the node registry (`graft.std`, `graft.flow`, the demo plugin
//! below, the core pack and the diagnostic worker plugin), a worker pool on the CPU, a runtime, the
//! compile closure each job carries, and a printer for run events.

use graft_compile::{
    CompileOptions, InputDir, JsonSeedState, ModelResolver, ResolvedModel, Targets, compile,
};
use graft_engine::*;
use graft_graph::{GraphDoc, LoadReport, ModelTypes, Session, SpecSource};
use graft_protocol::WorkerDirs;
use graft_registry::{ModelRegistry, NodeRegistry};
use graft_std::{Args, BankSource, NodeError, RValue, RustCtx, RustNode, StdFolder};
use graft_types::*;
use graft_workers::{EnvManager, UvLocator, WorkerPool, WorkersConfig};
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

static T0: OnceLock<Instant> = OnceLock::new();
static QUIET: AtomicBool = AtomicBool::new(false);

pub fn say(text: impl AsRef<str>) {
    let t = T0.get_or_init(Instant::now).elapsed().as_secs_f64();
    println!("[{t:8.3}s] {}", text.as_ref());
    let _ = std::io::stdout().flush();
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

/// `GRAFT_DATA_DIR` (per lane) or a temp folder; environments are built under it.
pub fn data_dir() -> PathBuf {
    std::env::var_os("GRAFT_DATA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("graft-runtime-demo"))
}

pub fn outputs_dir() -> PathBuf {
    std::env::var_os("GRAFT_OUTPUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir().join("outputs"))
        .join("runtime_demo")
}

/// Where this demo keeps its runtime state (cache, ledger, session temp, notifications).
pub fn demo_dir() -> PathBuf {
    data_dir().join("runtime-demo")
}

/// The demo plugin: a side-effect node and a viewer, implemented in Rust below.
fn demo_manifest() -> PluginManifest {
    serde_json::from_value(json!({
        "manifest_version": 1, "name": "graft.demo", "version": "0.1.0", "title": "Runtime demo nodes", "license": "",
        "sdk": ">=0.1, <0.2", "environment": null, "manifest_hash": "demo", "code_hash": "",
        "nodes": [
            {"id": "Notify", "version": "1.0", "title": "Notify (side effect)", "category": "demo",
             "description": "Appends its text to the demo's notification log.",
             "inputs": [{"name": "text", "ty": "String"}], "outputs": [{"name": "receipt", "ty": "String"}],
             "implementations": [{"worker": "rust", "entry": "demo.notify"}],
             "effect": {"kind": "notify", "requires_approval": false}, "resources": {"device": "cpu"}},
            {"id": "MemorySettings", "version": "1.0", "title": "Memory settings (loader stand-in)", "category": "demo",
             "description": "Stands in for a model loader's memory_mode input (no diagnostic worker node has one): passes its step count on.",
             "inputs": [{"name": "memory_mode", "ty": "String", "default": "auto",
                         "constraints": {"choices": ["auto", "gpu", "model_offload", "sequential_offload"]}, "widget": {"select": {}}},
                        {"name": "steps", "ty": "Int", "default": 3}],
             "outputs": [{"name": "steps", "ty": "Int"}],
             "implementations": [{"worker": "rust", "entry": "demo.memory"}], "pure": false, "resources": {"device": "cpu"}},
            {"id": "Delay", "version": "1.0", "title": "Delay", "category": "demo",
             "description": "Waits its input in milliseconds, then passes it on.",
             "inputs": [{"name": "ms", "ty": "Int"}], "outputs": [{"name": "ms", "ty": "Int"}],
             "implementations": [{"worker": "rust", "entry": "demo.delay"}], "pure": false, "resources": {"device": "cpu"}},
            {"id": "Record", "version": "1.0", "title": "Record value (output)", "category": "demo",
             "description": "Appends its value to the demo's order log, as a numbering Save node would write its next file.",
             "inputs": [{"name": "value", "ty": "Int"}], "outputs": [{"name": "receipt", "ty": "String"}],
             "implementations": [{"worker": "rust", "entry": "demo.record"}], "output_node": true, "resources": {"device": "cpu"}},
            {"id": "ShowText", "version": "1.0", "title": "Show value", "category": "demo",
             "inputs": [{"name": "value", "ty": "T"}], "outputs": [],
             "implementations": [{"worker": "rust", "entry": "demo.show"}],
             "type_params": [{"name": "T", "kind": {"type": {}}}], "output_node": true, "resources": {"device": "cpu"}}
        ]
    }))
    .expect("demo manifest")
}

fn text_of(v: Option<&RValue>) -> String {
    match v {
        Some(RValue::Const(ConstValue::String(s))) => s.clone(),
        Some(RValue::Const(c)) => serde_json::to_string(c).unwrap_or_default(),
        Some(RValue::List(items)) => format!(
            "[{}]",
            items
                .iter()
                .map(|i| text_of(Some(i)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Some(RValue::Handle { ty, .. }) => format!("<{ty} in a worker>"),
        None => "<nothing>".into(),
    }
}

pub fn order_log() -> PathBuf {
    demo_dir().join("order.log")
}

fn delay(_: &RustCtx<'_>, inputs: &Args<'_>) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let ms = match inputs.0.get(&PortName::new("ms")) {
        Some(RValue::Const(ConstValue::Int(ms))) => *ms,
        _ => 0,
    };
    std::thread::sleep(std::time::Duration::from_millis(ms.max(0) as u64));
    Ok([(PortName::new("ms"), RValue::Const(ConstValue::Int(ms)))].into())
}

fn record(ctx: &RustCtx<'_>, inputs: &Args<'_>) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let value = text_of(inputs.0.get(&PortName::new("value")));
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(order_log())?;
    writeln!(f, "{value}")?;
    say(format!("RECORD  {} {value}", ctx.node_path));
    Ok([(
        PortName::new("receipt"),
        RValue::string(format!("recorded {value}")),
    )]
    .into())
}

pub fn notify_log() -> PathBuf {
    demo_dir().join("notifications.log")
}

/// Where the diagnostic `EffectWrite` leaves one file per performed effect (the worker's temp folder).
pub fn diag_effect_dir() -> PathBuf {
    demo_dir().join("worker").join("temp").join("effects")
}

fn notify(ctx: &RustCtx<'_>, inputs: &Args<'_>) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    let text = text_of(inputs.0.get(&PortName::new("text")));
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(notify_log())?;
    writeln!(f, "{} {text}", ctx.node_path)?;
    say(format!(
        "EFFECT  {} sent a notification: {text}",
        ctx.node_path
    ));
    Ok([(
        PortName::new("receipt"),
        RValue::string(format!(
            "sent {}",
            text.chars().take(16).collect::<String>()
        )),
    )]
    .into())
}

fn memory(ctx: &RustCtx<'_>, inputs: &Args<'_>) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    say(format!(
        "RUST    {} memory_mode = {}",
        ctx.node_path,
        text_of(inputs.0.get(&PortName::new("memory_mode")))
    ));
    let steps = inputs
        .0
        .get(&PortName::new("steps"))
        .cloned()
        .unwrap_or(RValue::Const(ConstValue::Int(0)));
    Ok([(PortName::new("steps"), steps)].into())
}

fn show(ctx: &RustCtx<'_>, inputs: &Args<'_>) -> Result<BTreeMap<PortName, RValue>, NodeError> {
    if !QUIET.load(Ordering::Relaxed) {
        say(format!(
            "SHOW    {} = {}",
            ctx.node_path,
            text_of(inputs.0.get(&PortName::new("value")))
        ));
    }
    Ok(BTreeMap::new())
}

static DEMO_NODES: LazyLock<Vec<(&'static str, RustNode)>> = LazyLock::new(|| {
    let m = demo_manifest();
    let spec = |id: &str| {
        m.nodes
            .iter()
            .find(|n| n.id == id)
            .expect("demo node")
            .clone()
    };
    vec![
        (
            "demo.notify",
            RustNode {
                spec: spec("Notify"),
                run: notify,
                want: None,
            },
        ),
        (
            "demo.memory",
            RustNode {
                spec: spec("MemorySettings"),
                run: memory,
                want: None,
            },
        ),
        (
            "demo.delay",
            RustNode {
                spec: spec("Delay"),
                run: delay,
                want: None,
            },
        ),
        (
            "demo.record",
            RustNode {
                spec: spec("Record"),
                run: record,
                want: None,
            },
        ),
        (
            "demo.show",
            RustNode {
                spec: spec("ShowText"),
                run: show,
                want: None,
            },
        ),
    ]
});

fn demo_node(entry: &str) -> Option<&'static RustNode> {
    DEMO_NODES.iter().find(|(e, _)| *e == entry).map(|(_, n)| n)
}

/// The registry's specs, with the diagnostic `TensorSource` declared `cache: disk` (the core pack's
/// disk-cached nodes need real models; this stands in for them so the disk cache can be shown on CPU).
pub struct Specs {
    pub registry: NodeRegistry,
    disk_source: bool,
}

impl Specs {
    fn disk_cached(&self, plugin: &PluginName, s: Arc<NodeSpec>) -> Arc<NodeSpec> {
        if self.disk_source && plugin.as_str() == "graft.diag" && s.id == "TensorSource" {
            let mut s = (*s).clone();
            s.cache = CachePolicy::Disk;
            return Arc::new(s);
        }
        s
    }
}

impl SpecSource for Specs {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let s = self.registry.spec(ty)?;
        match ty {
            NodeTypeRef::Plugin { plugin, .. } => Some(self.disk_cached(plugin, s)),
            NodeTypeRef::Subgraph(_) => Some(s),
        }
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        self.registry.arch_parent(arch)
    }
    fn latent(&self, arch: &ArchId) -> Option<LatentSpec> {
        self.registry.latent(arch)
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        SpecSource::versions(&self.registry, plugin, name)
            .into_iter()
            .map(|s| self.disk_cached(plugin, s))
            .collect()
    }
    fn subgraph_versions(&self, plugin: &PluginName, name: &str) -> Vec<SubgraphNodeSpec> {
        self.registry.subgraph_versions(plugin, name)
    }
    fn renamed(&self, plugin: &PluginName, name: &str) -> Option<String> {
        self.registry.renamed(plugin, name)
    }
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<GraphDoc>> {
        self.registry.subgraph_node(ty)
    }
}

/// No model files in these graphs.
struct NoModels;

impl ModelResolver for NoModels {
    fn resolve(&self, _: &ModelRef) -> Option<ResolvedModel> {
        None
    }
}

impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

fn registry() -> NodeRegistry {
    let root = repo_root();
    let builtin = vec![
        graft_std::std_manifest(),
        graft_std::flow_manifest(),
        demo_manifest(),
    ];
    let roots = [
        root.join("python/plugins/graft-core-nodes"),
        root.join("python/graft-worker/plugins/graft-diag"),
    ];
    NodeRegistry::load(builtin, &roots).expect("plugin roots are readable")
}

#[derive(Clone)]
pub struct Options {
    pub approve_downloads: bool,
    pub run_order: RunOrder,
    pub ram_budget_mb: Option<u64>,
    /// Print no events.
    pub quiet: bool,
    /// The diagnostic `TensorSource` is `cache: disk`.
    pub disk_source: bool,
    /// The result cache's limits, when not this machine's defaults.
    pub results: Option<ResultLimits>,
}

pub struct Demo {
    pub rt: Runtime,
    specs: Arc<Specs>,
    seeds: Arc<JsonSeedState>,
    printer: tokio::task::JoinHandle<()>,
}

impl Demo {
    pub fn start(opts: Options) -> Self {
        let data = data_dir();
        let worker_dir = |name: &str| {
            let d = demo_dir().join("worker").join(name);
            std::fs::create_dir_all(&d).expect("worker dir");
            d.to_string_lossy().into_owned()
        };
        let wc = WorkersConfig::new(WorkerDirs {
            temp: worker_dir("temp"),
            cache: worker_dir("cache"),
            outputs: worker_dir("outputs"),
        });
        wc.settings.lock().unwrap().ram_budget_bytes = opts.ram_budget_mb.map(|mb| mb << 20);
        let envs = Arc::new(EnvManager::new(UvLocator::from_env(), data));
        let pool = Arc::new(WorkerPool::new(wc, envs));
        let specs = Arc::new(Specs {
            registry: registry(),
            disk_source: opts.disk_source,
        });
        let models = Arc::new(
            ModelRegistry::open(Vec::new(), demo_dir().join("model-index.json"))
                .expect("model registry"),
        );
        let mut cfg = RuntimeConfig::new(&demo_dir(), outputs_dir());
        cfg.run_order = opts.run_order;
        cfg.results = opts.results.unwrap_or(cfg.results);
        let rt = Runtime::new(cfg, Arc::new(specs.registry.clone()), models, pool);
        rt.set_rust_nodes(demo_node);
        if opts.approve_downloads {
            // The demo's environments are approved to download what their builds need.
            for env in rt.workers.envs.status() {
                rt.workers.envs.allow_downloads(&env.id);
            }
        }
        let seeds = Arc::new(JsonSeedState::in_memory());
        rt.set_seed_state(seeds.clone());
        QUIET.store(opts.quiet, Ordering::Relaxed);
        let printer = if opts.quiet {
            tokio::spawn(async {})
        } else {
            print_events(&rt)
        };
        Self {
            rt,
            specs,
            seeds,
            printer,
        }
    }

    pub fn job(&self, doc: &GraphDoc, cache: CacheMode) -> JobSpec {
        let (specs, seeds, doc2) = (self.specs.clone(), self.seeds.clone(), doc.clone());
        let (hashes, envs) = (self.rt.impl_hashes(), self.rt.environments());
        let input_dir = demo_dir().join("inputs");
        let dir2 = input_dir.clone();
        JobSpec {
            job: JobId::fresh(),
            title: doc.meta.title.clone(),
            compile: Box::new(move || {
                let files = InputDir::new(dir2);
                let folder = StdFolder::new(BankSource::new(Vec::new()).with_document(&doc2.banks));
                let opts = CompileOptions {
                    targets: Targets::AllOutputs,
                    inputs: BTreeMap::new(),
                    set: Vec::new(),
                    seeds: &seeds,
                    run_index: 0,
                    models: &NoModels,
                    files: &files,
                    folder: &folder,
                    impl_hashes: &hashes,
                    environments: &envs,
                };
                let plan = compile(&doc2, &*specs, &opts);
                if std::env::var_os("RUNTIME_DEMO_PLANS").is_some() {
                    match &plan {
                        Ok(p) => println!("{}", p.render()),
                        Err(d) => println!("{d:?}"),
                    }
                }
                plan
            }),
            priority: 0,
            cache,
            input_dir: Some(input_dir),
            outputs_dir: None,
            batch: None,
            doc: None,
            files: Vec::new(),
            holding: Default::default(),
            by: None,
            values: Default::default(),
            shown: Default::default(),
        }
    }

    /// An editing session on a document over the demo's specs (applies fix transactions, shows port types).
    pub fn session(&self, doc: &GraphDoc) -> (Session, LoadReport) {
        Session::new(doc.clone(), self.specs.clone(), Arc::new(NoModels))
    }

    /// Runs a graph to its end and prints the result.
    pub async fn run(&self, doc: &GraphDoc, cache: CacheMode) -> JobSnapshot {
        let id = self.rt.enqueue(self.job(doc, cache));
        let snap = self.rt.wait(&id).await.expect("job exists");
        summary(&self.rt, &snap);
        snap
    }

    pub async fn stop(self) {
        self.rt.shutdown().await;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        self.printer.abort();
    }
}

pub fn summary(rt: &Runtime, s: &JobSnapshot) {
    let m = rt.manifest(&s.job);
    let cache = m
        .as_ref()
        .map(|m| format!("cache hits {} misses {}", m.cache.hits, m.cache.misses))
        .unwrap_or_default();
    say(format!("RESULT  job {} {:?}; {cache}", s.job.0, s.status));
    if let Some(e) = &s.error {
        say(format!(
            "        error kind={} node={:?}: {}",
            e.kind, e.node, e.message
        ));
        for l in e
            .detail
            .iter()
            .flat_map(|d| d.lines())
            .rev()
            .take(6)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            say(format!("        | {l}"));
        }
    }
    for (node, state) in &s.nodes {
        say(format!("        node {node:<28} {}", state_text(state)));
    }
    for o in &s.outputs {
        let sha = file_sha(&o.path);
        say(format!(
            "        output {} {}:{} {} {} bytes {}x{} sha256 {}",
            o.node,
            o.port,
            o.index,
            o.path.file_name().unwrap_or_default().to_string_lossy(),
            o.bytes,
            o.width.unwrap_or(0),
            o.height.unwrap_or(0),
            &sha[..16]
        ));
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

pub fn file_sha(path: &Path) -> String {
    use sha2::Digest;
    std::fs::read(path)
        .map(|b| {
            sha2::Sha256::digest(&b)
                .iter()
                .map(|x| format!("{x:02x}"))
                .collect()
        })
        .unwrap_or_else(|_| "-".repeat(64))
}

fn print_events(rt: &Runtime) -> tokio::task::JoinHandle<()> {
    let mut rx = rt.subscribe();
    tokio::spawn(async move {
        loop {
            let Some(ev) = rx.recv().await else { break };
            match ev {
                RunEvent::JobQueued { job, .. } => say(format!("event   job_queued {}", job.0)),
                RunEvent::JobStarted { job } => say(format!("event   job_started {}", job.0)),
                RunEvent::JobFinished {
                    job,
                    status,
                    outputs,
                    error,
                } => say(format!(
                    "event   job_finished {} {status:?} outputs={} error={:?}",
                    job.0,
                    outputs.len(),
                    error.map(|e| e.message)
                )),
                RunEvent::NodeState { node, state, .. } => {
                    say(format!("event   node {node}: {}", state_text(&state)))
                }
                RunEvent::NodeProgress {
                    node,
                    step,
                    total,
                    activity,
                    ..
                } if step == total || step % 10 == 0 => {
                    say(format!("event   progress {node} {activity} {step}/{total}"))
                }
                RunEvent::NodeProgress { .. } => {}
                RunEvent::NodeHeld { held, .. } => {
                    say(format!("event   held {}: {}", held.node, held.why))
                }
                RunEvent::NodePreview {
                    node,
                    step,
                    width,
                    height,
                    ..
                } => say(format!(
                    "event   preview {node} step {step} {width}x{height}"
                )),
                RunEvent::WorkerState { env, state } => {
                    say(format!("event   worker {env}: {state}"))
                }
                RunEvent::NodeAudio {
                    node,
                    sample_rate,
                    channels,
                    pcm,
                    ..
                } => say(format!(
                    "event   audio {node}: {} frames at {sample_rate} Hz",
                    pcm.len() / 4 / (channels.max(1) as usize)
                )),
                RunEvent::NodeText {
                    node, port, text, ..
                } => say(format!("event   text {node}.{port}: {text:?}")),
                RunEvent::NodeImage {
                    node, port, index, ..
                } => say(format!("event   image {node}.{port}: picture {index}")),
                RunEvent::NodeWarning { node, message, .. } => {
                    say(format!("event   warning {node}: {message}"))
                }
                RunEvent::NodeOutputs { node, outputs, .. } => say(format!(
                    "event   node_outputs {node}: {} file(s)",
                    outputs.len()
                )),
                RunEvent::Log {
                    level,
                    source,
                    message,
                } => {
                    if source.starts_with("worker:") && level == "info" {
                        say(format!(
                            "log     {source} | {}",
                            message.chars().take(120).collect::<String>()
                        ));
                    } else {
                        say(format!("log     {level} {source}: {message}"));
                    }
                }
            }
        }
    })
}
