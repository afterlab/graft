//! In-process engine: owns documents, registries, the runtime and the tokio runtime.
//!
//! One module per concern, all adding to [`LocalEngine`]: `docs` (documents and sessions),
//! `recovery` (autosave), `recipes`, `run` (jobs), `again` (runs made again), `journal` (runs that have not ended), `approve` (approval queue and policy), `api` (the
//! `EngineApi` implementation, a thin layer over the others).

mod again;
mod api;
mod approve;
mod assets;
mod brought;
mod bundle;
mod check;
mod details;
mod docs;
mod downloads;
mod elsewhere;
#[cfg(test)]
mod elsewhere_tests;
mod fetch;
mod folders;
mod gitgc;
mod gitplug;
mod iface;
mod import;
mod install;
mod installed;
mod journal;
#[cfg(windows)]
mod junction;
mod numbers;
mod own_parts;
mod plugins;
mod portable;
mod prefs;
mod prepare;
mod previews;
mod ran_before;
mod reading;
mod recipes;
mod recovery;
mod requires;
mod resolver;
mod results;
mod run;
mod runs;
mod sets;
mod setup;
mod step;
mod storage;
mod tabs;
mod take_over;

pub use again::KeptRun;
pub use assets::ffmpeg;
pub use brought::{Brought, Change};
pub use check::RunCheck;
pub use details::{OldDetails, TidiedDetails};
pub use docs::Renamer;
pub use folders::FolderProblems;
pub(crate) use install::{link_dir, remove_link};
pub use installed::folder_kept;
pub use journal::{HeldRun, RunPlace};
pub use portable::{FileTarget, file_name};

use crate::{
    ApprovalRequest, CoreError, DocId, EngineEvent, EventStream, JobId, RunConsent,
    credentials::CredentialStore, hub::EventHub, remembered::RememberedStore, save_folders,
    util::lock,
};
use docs::DocTable;
use graft_compile::JsonSeedState;
use graft_engine::{JobStatus, OutputKind, RunEvent, Runtime, RuntimeConfig, limits};
use graft_graph::Session;
use graft_protocol::WorkerDirs;
use graft_registry::{ModelRegistry, NodeRegistry, SharedRegistry};
use graft_types::PluginName;
use graft_workers::{EnvInfo, EnvManager, UvLocator, WorkerPool, WorkersConfig};
use resolver::RegistryModels;
use std::{
    any::Any,
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex, Weak},
    time::Duration,
};
use tokio::sync::oneshot;

use crate::Config;

pub struct LocalEngine {
    pub config: Config,
    /// Headless engines (CLI, MCP without an app) never ask: they honour remembered approvals and the
    /// CLI grants of the requesting job, and deny everything else.
    pub headless: bool,
    pub(crate) runtime: Runtime,
    pub(crate) nodes: Arc<SharedRegistry>,
    /// Plugin reloads and installs run one at a time.
    pub(crate) plugin_ops: tokio::sync::Mutex<()>,
    pub(crate) models: Arc<ModelRegistry>,
    pub(crate) resolver: Arc<RegistryModels>,
    pub(crate) seeds: Arc<JsonSeedState>,
    pub(crate) hub: Arc<EventHub>,
    pub(crate) docs: Mutex<DocTable>,
    /// Why unsaved work is not being kept ([`Self::recovery_trouble`]).
    unkept: tokio::sync::watch::Sender<Option<String>>,
    /// Recovery copies that lie beside their workflows, by document id.
    beside: Mutex<std::collections::BTreeMap<String, std::path::PathBuf>>,
    pub(crate) remembered: RememberedStore,
    /// Keep and Reject marks on outputs.
    pub(crate) marks: Arc<crate::OutputMarks>,
    pub(crate) pending: Mutex<HashMap<String, Pending>>,
    pub(crate) consents: Arc<Mutex<HashMap<JobId, RunConsent>>>,
    /// What the jobs that did not succeed were made of, to make them again.
    runs: again::Runs,
    /// Failed and cancelled runs among them.
    ended: Mutex<again::Ended>,
    /// The person's runs that have not ended, also for the next session.
    journal: Arc<journal::Journal>,
    pub(crate) recipes: Arc<recipes::RecipeBook>,
    pub(crate) credentials: CredentialStore,
    /// The user's library of assets.
    pub(crate) assets: assets::AssetsPart,
    /// When models were used, and which are in the trash.
    pub(crate) shelf: installed::Shelf,
    /// Content hashes of input files, cached by (size, mtime).
    pub(crate) file_hashes: graft_compile::InputDir,
    /// Model files on their way, whoever asked for them.
    pub(crate) transfers: fetch::Transfers,
    /// Workflows being prepared (`prepare`).
    pub(crate) preparing: prepare::Preparing,
    /// Folder watchers (recipes); dropping the engine stops them.
    watchers: Mutex<Vec<Box<dyn Any + Send>>>,
    /// The model folders' watcher, replaced when the folders change.
    pub(crate) model_watch: Mutex<Option<Box<dyn Any + Send>>>,
    /// The download and model folders in use (the outputs folder in use is the runtime's).
    pub(crate) folders: Mutex<folders::Folders>,
    /// Ask or Allow per kind of approval (config `[approvals]`, Preferences > Agents and Approvals).
    pub(crate) policy: Mutex<crate::ApprovalsSection>,
    /// Agents attached over MCP and the switch that lets them attach.
    pub(crate) agents: Arc<crate::AgentPresence>,
    pub(crate) handle: tokio::runtime::Handle,
    /// This engine, for tasks and compile closures that must not keep it alive.
    pub(crate) me: Weak<LocalEngine>,
    /// The engine's own runtime (`None` after shutdown). Never dropped inside an async context.
    owned: Mutex<Option<tokio::runtime::Runtime>>,
    /// Who renames a workflow's file when an agent asks (the app's tabs), else the engine itself.
    pub(crate) renamer: Mutex<Option<Renamer>>,
    /// Who reads the workflows of other programs (the app's windows).
    pub(crate) importer: Mutex<Option<crate::Importer>>,
    /// The cards of each scope as a window drew them last, with the workflow they were drawn from.
    pub(crate) drawn: Mutex<HashMap<(DocId, graft_graph::Scope), docs::Drawn>>,
}

/// An approval raised in the app and waiting for the user.
pub(crate) struct Pending {
    pub req: ApprovalRequest,
    pub answer: oneshot::Sender<crate::ApprovalDecision>,
}

/// The engine's runtime while the engine is built: a start that fails inside an async command may not wait for
/// it (tokio panics then, and hides why the start failed).
struct OwnedRuntime(Option<tokio::runtime::Runtime>);

impl Drop for OwnedRuntime {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

impl LocalEngine {
    /// Builds the registries, the worker supervisor and the runtime, and starts the background tasks
    /// (event forwarding, recovery autosave, recipe and model watchers). Safe to call from inside or
    /// outside a tokio runtime: the engine runs on a multi-thread runtime of its own.
    pub fn start(mut config: Config, headless: bool) -> crate::Result<Arc<Self>> {
        let writable = || -> std::io::Result<()> {
            std::fs::create_dir_all(&config.data_dir)?;
            std::fs::create_dir_all(config.wildcards_folder())?;
            let probe = format!(".graft-write-test-{}", std::process::id());
            let probe = config.data_dir.join(probe);
            std::fs::write(&probe, b"")?;
            graft_types::fs_util::remove_file(&probe)
        };
        writable().map_err(|e| {
            crate::util::other(graft_types::folder::cannot_write(&config.data_dir, &e))
        })?;
        let folders = folders::Folders::open(&mut config);
        let owned = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .thread_name("graft-engine")
            .enable_all()
            .build()
            .map_err(|e| crate::util::io_err("tokio runtime", e))?;
        let handle = owned.handle().clone();
        let mut owned = OwnedRuntime(Some(owned));
        let _enter = handle.enter();

        let nodes = Arc::new(SharedRegistry::new(load_nodes(&config)?));
        let models = Arc::new(
            ModelRegistry::open(
                folders.roots(&config),
                config.data_dir.join("model-index.json"),
            )
            .map_err(|e| crate::util::io_err("model index", e))?,
        );
        let mut rc = RuntimeConfig::new(&config.data_dir, config.outputs_dir.clone());
        let pool = Arc::new(WorkerPool::new(
            workers_config(&config, &rc.temp_dir)?,
            Arc::new(EnvManager::new(
                UvLocator {
                    explicit: config.uv.clone(),
                },
                config.data_dir.clone(),
            )),
        ));
        rc.disk_cache_bytes = config.cache.disk_gb.saturating_mul(1_000_000_000);
        rc.temp_bytes = config.storage.temp_bytes();
        rc.details_file = config.outputs.details_file;
        rc.keep_free_bytes = config.storage.keep_free_bytes();
        // A command on a small disk makes room like the app, and stops only when the disk is as good as full.
        rc.pause_below = headless.then_some(1_000_000_000);
        rc.results = config.cache.result_limits(limits::machine_ram());
        rc.wildcard_dirs = config.wildcard_folders();
        let runtime = Runtime::with_registry(rc, nodes.clone(), models.clone(), pool);
        // Plugins may add detection rules for the architectures they load and declare models they
        // download; set before the first scan, and after the runtime turned off plugins that cannot run.
        models.set_plugin_rules(nodes.get().model_rules());
        models.set_declared(nodes.get().declared_models());
        // The publishing nodes run in this process and read the variables at the moment of sending.
        runtime.set_rust_nodes(graft_publish::node);
        graft_publish::install(Arc::new(crate::Variables::for_config(&config)));
        let seeds = Arc::new(
            JsonSeedState::open(config.data_dir.join("seed-state.json"))
                .map_err(|e| crate::util::io_err("seed state", e))?,
        );
        runtime.set_seed_state(seeds.clone());

        let hub = Arc::new(EventHub::default());
        let assets = assets::AssetsPart::new(&config, models.clone());
        let library = assets.library.clone();
        let file_hashes = graft_compile::InputDir::new(std::path::PathBuf::new())
            .with_known(Arc::new(move |path| library.known_hash(path)));
        let engine = Arc::new_cyclic(|me| Self {
            me: me.clone(),
            resolver: Arc::new(RegistryModels(models.clone())),
            remembered: RememberedStore::new(&config.data_dir),
            marks: Arc::new(crate::OutputMarks::open(&config.ui_folder())),
            recipes: Arc::new(recipes::RecipeBook::new(config.recipes_folder())),
            consents: Arc::default(),
            runs: Arc::default(),
            ended: Mutex::default(),
            journal: Arc::new(match headless {
                true => journal::Journal::none(),
                false => journal::Journal::open(config.ui_folder().join("open-runs")),
            }),
            plugin_ops: tokio::sync::Mutex::new(()),
            pending: Mutex::default(),
            docs: Mutex::default(),
            credentials: CredentialStore::default(),
            assets,
            shelf: installed::Shelf::new(&config.data_dir),
            transfers: Default::default(),
            preparing: Default::default(),
            file_hashes,
            watchers: Mutex::default(),
            model_watch: Mutex::default(),
            folders: Mutex::new(folders),
            policy: Mutex::new(config.approvals),
            agents: Arc::new(crate::AgentPresence::new(config.agents.allow_attach)),
            owned: Mutex::new(owned.0.take()),
            renamer: Mutex::default(),
            importer: Mutex::default(),
            drawn: Mutex::default(),
            unkept: Default::default(),
            beside: Mutex::default(),
            headless,
            handle: handle.clone(),
            runtime,
            nodes,
            models,
            seeds,
            hub,
            config,
        });
        engine.log_registry_problems();
        engine.make_recovery_key();
        engine.take_recent();
        engine.take_runs();
        engine.spawn_event_forwarder();
        engine.spawn_memory_forwarder();
        engine.spawn_storage_forwarder();
        engine.mend_workers();
        engine.spawn_failed_plugins();
        engine.spawn_replanned();
        engine.spawn_autosave();
        engine.spawn_record_clean_up();
        engine.start_watchers();
        engine.start_assets();
        if headless {
            // A command reads the index right away: bring it up to date with the model folders and the
            // plugins' rules first (cheap when nothing changed), so no `graft models scan` is needed.
            engine.scan_now();
        } else {
            engine.spawn_model_scan();
            engine.load_preparations();
            // The Models panel offers the sizes this card has room for.
            let me = engine.me.clone();
            handle.spawn(async move {
                if let Some(engine) = me.upgrade() {
                    engine.know_room().await;
                }
            });
        }
        Ok(engine)
    }

    /// Synchronous access for the UI's render path (drawing never awaits).
    pub fn with_session<R>(&self, doc: &DocId, f: impl FnOnce(&mut Session) -> R) -> Option<R> {
        lock(&self.docs)
            .docs
            .get_mut(doc)
            .map(|entry| f(&mut entry.session))
    }

    /// The node registry as it is now (a plugin reload replaces it; ask again after `PluginsChanged`).
    pub fn registry(&self) -> Arc<NodeRegistry> {
        self.nodes.get()
    }

    pub fn models(&self) -> Arc<ModelRegistry> {
        self.models.clone()
    }

    /// The runtime underneath (queue, caches, manifests); clients go through `EngineApi`.
    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// The engine's own tokio runtime, for work of the app that has none.
    pub fn handle(&self) -> &tokio::runtime::Handle {
        &self.handle
    }

    /// The OS keychain facade.
    pub fn credentials(&self) -> &CredentialStore {
        &self.credentials
    }

    /// Preferences > Variables: the variables workflows read through the Variable node (secrets in the
    /// keychain). The store reads its file on every call, so a change applies to the next run.
    pub fn variables(&self) -> crate::Variables {
        crate::Variables::for_config(&self.config)
    }

    /// Which workflows were made here, and what one from elsewhere may do (its question comes before the first run).
    pub fn publish_trust(&self) -> crate::PublishTrust {
        crate::PublishTrust::new(&self.config.data_dir)
    }

    /// The state of every planned worker environment (Ready, Missing, Outdated, Disabled, …).
    pub fn environments(&self) -> Vec<EnvInfo> {
        self.runtime.workers.envs.status()
    }

    /// Waits until a job has finished.
    pub async fn wait_job(&self, job: &JobId) -> crate::Result<graft_engine::JobSnapshot> {
        let snapshot = self
            .runtime
            .wait(job)
            .await
            .ok_or_else(|| CoreError::UnknownJob { job: job.clone() })?;
        self.checkpoints_saved(&snapshot.outputs).await;
        Ok(snapshot)
    }

    /// Rescans the model roots now (the watcher does it after changes) and starts hashing new files.
    pub async fn scan_models(&self) -> crate::Result<graft_registry::ScanReport> {
        let report = self.rescan().await?;
        self.hub.publish(EngineEvent::ModelsChanged);
        Ok(report)
    }

    async fn rescan(&self) -> crate::Result<graft_registry::ScanReport> {
        let models = self.models.clone();
        tokio::task::spawn_blocking(move || {
            let report = models.scan();
            if report.is_ok() {
                drop(models.start_hashing(2, |_| {}));
            }
            report
        })
        .await
        .map_err(|e| crate::util::other(e.to_string()))?
        .map_err(|e| crate::util::io_err("model scan", e))
    }

    /// Writes a last recovery pass, stops the workers and the watchers. Documents with unsaved
    /// changes keep their recovery files, so the next start can offer them.
    pub async fn shutdown(&self) {
        // The events of jobs that ended a moment ago may still be on their way.
        for job in self.journal.open_jobs() {
            let status = self.runtime.snapshot(&job).map(|s| s.status);
            if let Some(status @ (JobStatus::Succeeded | JobStatus::Failed)) = status {
                self.journal
                    .ended(&job, true, status == JobStatus::Succeeded);
            }
        }
        self.journal.close();
        self.write_recovery();
        self.stop_preparations().await;
        lock(&self.watchers).clear();
        lock(&self.model_watch).take();
        self.runtime.shutdown().await;
        self.journal.release();
    }

    fn log_registry_problems(&self) {
        let nodes = self.nodes.get();
        for d in nodes.diagnostics() {
            match d.severity {
                graft_registry::Severity::Error => tracing::error!("plugins: {}", d.message),
                graft_registry::Severity::Warning => tracing::warn!("plugins: {}", d.message),
                graft_registry::Severity::Info => tracing::info!("plugins: {}", d.message),
            }
        }
        for d in nodes.disabled() {
            tracing::warn!("plugin {} {} is disabled: {}", d.name, d.version, d.reason);
        }
    }

    /// Run events become `EngineEvent::Run`; a finished job drops its consent. Folders files were saved into
    /// besides the outputs folder are remembered for the Outputs panel.
    fn spawn_event_forwarder(&self) {
        let (me, ui_dir) = (self.me.clone(), self.config.ui_folder());
        let (mut rx, hub, consents, runs, journal) = (
            self.runtime.subscribe(),
            self.hub.clone(),
            self.consents.clone(),
            self.runs.clone(),
            self.journal.clone(),
        );
        self.handle.spawn(async move {
            // While one of them goes, the content of new models is not read.
            let mut going = BTreeSet::new();
            while let Some(event) = rx.recv().await {
                match &event {
                    RunEvent::JobStarted { job } => {
                        going.insert(job.clone());
                        if let Some(engine) = me.upgrade() {
                            engine.models.hold_hashing(true);
                            engine.run_uses(job);
                        }
                    }
                    RunEvent::JobFinished { job, .. } if going.remove(job) && going.is_empty() => {
                        if let Some(engine) = me.upgrade() {
                            engine.models.hold_hashing(false);
                        }
                    }
                    _ => {}
                }
                if let RunEvent::JobFinished {
                    job,
                    outputs,
                    status,
                    ..
                } = &event
                {
                    // Before anything else, so that a crash now does not offer a run again that has ended.
                    let well = *status == JobStatus::Succeeded;
                    journal.ended(job, *status != JobStatus::Cancelled, well);
                    lock(&consents).remove(job);
                    if *status == JobStatus::Succeeded {
                        lock(&runs).remove(job);
                    } else if let Some(engine) = me.upgrade() {
                        engine.ended_badly(job.clone());
                    }
                    let usual = me.upgrade().map(|e| e.outputs_folder());
                    let saved = outputs.iter().filter(|o| o.kind == OutputKind::Saved);
                    // Checkpoints a merge node wrote are in the model pickers before the run is seen to end.
                    if let Some(engine) = me.upgrade() {
                        engine.checkpoints_saved(outputs).await;
                    }
                    let dirs: BTreeSet<_> = saved.filter_map(|o| o.path.parent()).collect();
                    for dir in dirs.into_iter().filter(|d| usual.as_deref() != Some(*d)) {
                        if let Err(e) = save_folders::remember(&ui_dir, dir) {
                            tracing::warn!("the folder list of the Outputs panel: {e}");
                        }
                    }
                }
                hub.publish(EngineEvent::Run { run: event });
            }
        });
    }

    /// Memory pictures become `EngineEvent::Memory` (status bar, resident-model card).
    fn spawn_memory_forwarder(&self) {
        let (mut rx, hub) = (self.runtime.subscribe_memory(), self.hub.clone());
        let me = self.me.clone();
        self.handle.spawn(async move {
            let mut told: HashMap<String, std::time::Instant> = HashMap::new();
            loop {
                match rx.recv().await {
                    Ok(state) => {
                        // Once a minute is enough to say when a model was used.
                        told.retain(|_, at| at.elapsed() < Duration::from_secs(60));
                        let used = state.models.iter().filter(|m| m.in_use);
                        let used = used.filter(|m| !told.contains_key(&m.label));
                        let new: Vec<String> = used.map(|m| m.label.clone()).collect();
                        if let Some(engine) = me.upgrade().filter(|_| !new.is_empty()) {
                            let now = std::time::Instant::now();
                            told.extend(new.iter().map(|name| (name.clone(), now)));
                            tokio::task::spawn_blocking(move || engine.loaded_uses(&new));
                        }
                        hub.publish(EngineEvent::Memory { state })
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        });
    }

    /// A plugin a worker could not load is disabled with the worker's reason, with those that need it, until
    /// the plugins are read again (Reload Plugins, a restart). The environments stay as planned.
    fn spawn_failed_plugins(&self) {
        let mut rx = self.runtime.workers.subscribe_failed_plugins();
        let me = self.me.clone();
        self.handle.spawn(async move {
            while let Some((env, failed)) = rx.recv().await {
                let Some(engine) = me.upgrade() else { break };
                // A reload that ran meanwhile stopped that worker: what it said is out of date.
                let _guard = engine.plugin_ops.lock().await;
                if engine.runtime.workers.live(&env).is_none() {
                    continue;
                }
                // Files of Graft's own changed under it: they are back, and a new worker loads them.
                if own_parts::put_back(true) {
                    engine.runtime.workers.stop(&env).await;
                    engine.reread_nodes();
                    continue;
                }
                let failed: Vec<_> = failed
                    .into_iter()
                    .map(|f| {
                        tracing::error!("plugin {} is disabled: {}", f.plugin, f.error.message);
                        (PluginName::new(&f.plugin), f.error.message)
                    })
                    .collect();
                engine.nodes.update(|reg| reg.without(&failed));
                engine.hub.publish(EngineEvent::PluginsChanged);
            }
        });
    }

    /// A build found plugins that cannot run beside those they need: they are turned off, with the reason.
    fn spawn_replanned(&self) {
        let mut rx = self.runtime.workers.envs.subscribe_replanned();
        let me = self.me.clone();
        self.handle.spawn(async move {
            while rx.recv().await.is_some() {
                let Some(engine) = me.upgrade() else { break };
                let _guard = engine.plugin_ops.lock().await;
                engine.runtime.plan_environments();
                engine.use_plugin_models();
                engine.hub.publish(EngineEvent::PluginsChanged);
            }
        });
    }

    fn spawn_autosave(self: &Arc<Self>) {
        let secs = self.config.recovery.interval_secs;
        if secs == 0 {
            return;
        }
        let me: Weak<Self> = Arc::downgrade(self);
        self.handle.spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(secs));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            tick.tick().await;
            loop {
                tick.tick().await;
                let Some(engine) = me.upgrade() else { break };
                let _ = tokio::task::spawn_blocking(move || engine.write_recovery()).await;
            }
        });
    }

    fn start_watchers(&self) {
        let mut watchers = lock(&self.watchers);
        match self.start_recipe_watcher() {
            Ok(w) => watchers.push(Box::new(w)),
            Err(e) => tracing::warn!("recipes folder is not watched: {e}"),
        }
        drop(watchers);
        self.watch_models();
    }

    /// (Re)starts the watcher of the model folders.
    pub(crate) fn watch_models(&self) {
        let hub = self.hub.clone();
        let watcher: Option<Box<dyn Any + Send>> =
            match self.models.watch(Duration::from_millis(500), move |_| {
                hub.publish(EngineEvent::ModelsChanged)
            }) {
                Ok(w) => Some(Box::new(w)),
                Err(e) => {
                    tracing::warn!("model folders are not watched: {e}");
                    None
                }
            };
        *lock(&self.model_watch) = watcher;
    }

    fn scan_now(&self) {
        match self.models.scan() {
            Ok(_) => drop(self.models.start_hashing(2, |_| {})),
            Err(e) => tracing::warn!("model scan: {e}"),
        }
    }

    fn spawn_model_scan(&self) {
        let (models, hub) = (self.models.clone(), self.hub.clone());
        self.handle.spawn_blocking(move || match models.scan() {
            Ok(_) => {
                drop(models.start_hashing(2, |_| {}));
                hub.publish(EngineEvent::ModelsChanged);
            }
            Err(e) => tracing::warn!("model scan: {e}"),
        });
    }

    /// A new subscription (also `EngineApi::subscribe`).
    pub(crate) fn stream(&self) -> EventStream {
        self.hub.subscribe()
    }
}

impl Drop for LocalEngine {
    fn drop(&mut self) {
        // The model index is not written while the process ends (a leftover temporary file otherwise).
        self.models.close();
        // Dropping a tokio runtime inside an async context panics; hand it to a background shutdown.
        if let Some(rt) = lock(&self.owned).take() {
            rt.shutdown_background();
        }
    }
}

/// The nodes of Graft and of the plugins. Files of Graft's own that are missing or broken are put back first, when this
/// Graft has them in its package: another one may have removed its copy.
pub(crate) fn load_nodes(config: &Config) -> crate::Result<NodeRegistry> {
    if !config.plugin_dirs.is_empty() {
        return read_nodes(config);
    }
    own_parts::put_back(false);
    let registry = read_nodes(config)?;
    match own_parts::broken(&registry) && own_parts::put_back(true) {
        true => read_nodes(config),
        false => Ok(registry),
    }
}

fn read_nodes(config: &Config) -> crate::Result<NodeRegistry> {
    let builtin = vec![graft_std::std_manifest(), graft_std::flow_manifest()];
    let roots = config.plugin_roots();
    let opts = graft_registry::LoadOptions {
        manifest_cache: Some(config.manifest_cache_dir()),
        sdk_root: graft_workers::find_python_root().map(|root| root.join("graft-sdk")),
        sdk_version: Some(graft_types::SDK_VERSION.parse().expect("a version")),
    };
    let mut registry = NodeRegistry::load_with(builtin, &roots, &opts)
        .map_err(|e| crate::util::other(format!("plugins: {e}")))?;
    // The UI shows this note (registry diagnostics); the CLI refuses to start without the packs.
    if let Some(message) = config.missing_packs() {
        registry.push_diagnostic(graft_registry::PluginDiagnostic {
            severity: graft_registry::Severity::Error,
            plugin: None,
            root: None,
            message,
        });
    }
    Ok(registry)
}

/// Worker temp files (previews, transfers) go to the session folder, `<temp>/<job>/` per job, and are
/// removed with it.
fn workers_config(config: &Config, temp: &std::path::Path) -> crate::Result<WorkersConfig> {
    let cache = config.data_dir.join("worker").join("cache");
    for d in [temp, cache.as_path()] {
        std::fs::create_dir_all(d).map_err(|e| crate::util::io_err(d.display(), e))?;
    }
    let text = |p: &std::path::Path| p.to_string_lossy().into_owned();
    let mut wc = WorkersConfig::new(WorkerDirs {
        temp: text(temp),
        cache: text(&cache),
        outputs: text(&config.outputs_dir),
    });
    wc.idle_timeout = config.workers.idle_timeout;
    {
        let mut settings = lock(&wc.settings);
        let workers = &config.workers;
        workers.apply_memory(&config.cache, limits::machine_ram(), &mut settings);
        settings.device_index = workers.device_index;
        settings.vram_budget_bytes = workers.vram_budget_mb.map(|mb| mb << 20);
        settings.attention = workers.attention.clone();
        settings.preview_method = config.preview.method.clone();
    }
    *lock(&wc.preview) = config.preview.spec();
    let mut env = config
        .media
        .with_managed(&config.data_dir.join("bin"))
        .worker_env(|var| std::env::var_os(var));
    env.extend(config.workers.worker_env());
    *lock(&wc.live_env) = env;
    Ok(wc)
}
