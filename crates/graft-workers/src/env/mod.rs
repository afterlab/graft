//! uv-managed Python and environments. Short paths for MAX_PATH: `<data>/py` (managed Python),
//! `<data>/e/<8 hex>` (one generated project and its `.venv` per environment), `<data>/uvc` (uv
//! cache). A plugin shares the environment of the plugins it requires; others are grouped by
//! `EnvironmentSpec.group` (`plan`). One worker per environment.
//! Creating or updating an environment runs under a file lock; uv runs offline unless downloads
//! were approved, so nothing is fetched behind the user's back.

mod failure;
pub mod ffmpeg;
mod old;
mod plan;
mod progress;
mod project;
mod ranges;
mod refit;
mod roots;
#[cfg(test)]
mod set_tests;
mod setup;
mod sizes;
mod uv;
pub mod uv_pin;

pub use ffmpeg::FfmpegOffer;
pub use old::{Keep, OldEnv};
pub use roots::{find_python_root, python_root_candidates};
pub use setup::{
    FailureKind, PlanStep, SetupFailure, SetupPlan, SetupProgress, StepKey, StepState,
    torch_set_label,
};
pub use uv::UvLocator;

use crate::fanout::Fanout;
use graft_types::{PluginManifest, WorkerKind};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{Mutex, atomic::AtomicUsize},
    time::Duration,
};
use tokio::sync::mpsc;
use uv::{FileLock, Uv, UvFailure};

#[derive(
    Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct EnvId(pub String);

impl std::fmt::Display for EnvId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A plugin as an environment loads it (`Init.plugins`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EnvPlugin {
    pub name: String,
    pub version: String,
    pub root: PathBuf,
    /// The plugin's lockfile (`environment.lock`, default `uv.lock`).
    pub lock: PathBuf,
    pub manifest_hash: String,
    /// `None` when the manifest was not read from a file (tests and demos).
    #[serde(default)]
    pub interface_hash: Option<String>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EnvInfo {
    pub id: EnvId,
    pub dir: PathBuf,
    pub python: PathBuf,
    pub group: String,
    pub kind: WorkerKind,
    /// `3.13`.
    pub python_version: String,
    pub plugins: Vec<EnvPlugin>,
    /// The package versions it is built with, from the plugins' locks.
    #[serde(skip)]
    pub(crate) pins: plan::Pins,
    /// The plugins' PyTorch wheel-set preferences, in order (`cu130`, `cu128`, `cpu`).
    pub torch_indexes: Vec<String>,
    /// The wheel set chosen for this machine when the environment was built.
    pub torch_index: Option<String>,
    /// blake3 of the generated lock; recorded in manifests.
    pub lock_hash: String,
    /// Planning notes for the UI (a plugin split off by a dependency clash, an unreadable lock).
    pub notes: Vec<String>,
    /// Built only on demand: never by the first-run setup, always after a question ([`EnvManager::on_demand_question`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_demand: Option<graft_types::OnDemand>,
    pub state: EnvState,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvState {
    Missing,
    Syncing,
    Ready,
    /// Built, but the plugins' manifests or locks changed since: the generated project no longer
    /// matches what `graft-env.json` records. `ensure` (or `WorkerPool::sync_env`) rebuilds it.
    Outdated,
    /// Three crashes in 60 s; the user's next run re-enables it. Kept whatever happens to the
    /// environment meanwhile (a re-plan finding it outdated or missing, a rebuild, a failed
    /// rebuild): only `EnvManager::set_disabled(env, false)` lifts it.
    Disabled,
    Failed {
        message: String,
    },
}

/// Progress of an environment build: a phase change (`line = None`) or one line of uv output.
#[derive(Clone, Debug)]
pub struct EnvEvent {
    pub env: EnvId,
    /// `python` | `project` | `lock` | `sync` | `ready` | `failed`.
    pub phase: String,
    pub line: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum EnvError {
    #[error("uv not found; set GRAFT_UV or install uv")]
    UvMissing,
    /// A download or install failed in a way the user can act on (offline, proxy, disk full).
    #[error("{0}")]
    Setup(SetupFailure),
    #[error("uv failed: {0}")]
    Uv(String),
    #[error("dependency conflict in group {group}: {detail}")]
    Conflict { group: String, detail: String },
    #[error("building environment {env} needs downloads ({step}); approve downloads to continue")]
    DownloadRequired { env: EnvId, step: String },
    /// No versions suited every plugin of the environment. Those that do not fit were turned off or moved, and the
    /// environments are planned anew: this one is gone, the others run.
    #[error("{0}")]
    Replanned(String),
    #[error("unknown environment {0}; plan the plugins first")]
    Unknown(EnvId),
    #[error("environments of kind {0:?} are declared but not supported in this build")]
    Unsupported(WorkerKind),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// What `graft-env.json` records next to a built environment.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct BuiltState {
    inputs_hash: String,
    lock_hash: String,
    torch_index: Option<String>,
}

const STATE_FILE: &str = "graft-env.json";

pub struct EnvManager {
    pub uv: UvLocator,
    pub data_dir: PathBuf,
    /// Directory holding the `graft-sdk` and `graft-worker` projects every environment installs.
    pub python_root: PathBuf,
    /// uv's cache (`<data>/uvc`; `GRAFT_UV_CACHE_DIR` overrides it).
    pub cache_dir: PathBuf,
    /// How a setup plan tries whether two folders can share a file; tests put another in.
    link: fn(&Path, &Path) -> std::io::Result<()>,
    /// Environments built in this process whose note could not be written, by folder: they are ready all the same.
    unnoted: Mutex<BTreeMap<PathBuf, BuiltState>>,
    /// Environments whose next build the user approved, so it may download (`allow_downloads`).
    /// `ensure` uses the approval up, whether it built or found the environment ready.
    approved: Mutex<BTreeSet<EnvId>>,
    envs: Mutex<BTreeMap<EnvId, EnvInfo>>,
    /// What the last plan was made of, and the plugins it left out, with the reason.
    planned: Mutex<(Vec<(PluginManifest, PathBuf)>, Vec<(String, String)>)>,
    /// What earlier builds found out about plugins that share an environment (`<data>/e/fits.json`).
    fits: Mutex<plan::Fits>,
    replanned: Fanout<()>,
    /// Environments disabled after repeated crashes. The source of truth for `EnvState::Disabled`:
    /// it outlives re-plans and builds, so the state never depends on what the disk check finds.
    /// Locked after `envs` when both are needed, never the other way round.
    disabled: Mutex<BTreeSet<EnvId>>,
    events: Fanout<EnvEvent>,
    /// Structured setup progress (the setup screen, `graft env sync`).
    progress: Fanout<SetupProgress>,
    /// Setups running now: downloads are allowed while any is.
    setup_active: AtomicUsize,
    /// One uv download at a time in this process (a file lock covers other processes).
    uv_fetch: tokio::sync::Mutex<()>,
    /// The package index mirror and the offline switch of Preferences, for every uv run.
    network: Mutex<Vec<(String, String)>>,
}

/// Drops the build approval of an environment when `ensure` returns.
struct UsedApproval<'a>(&'a EnvManager, &'a EnvId);

impl Drop for UsedApproval<'_> {
    fn drop(&mut self) {
        crate::lock(&self.0.approved).remove(self.1);
    }
}

/// Attempts of a uv step that failed on the network; each continues from uv's cache.
const NET_ATTEMPTS: u32 = 4;

impl EnvManager {
    pub fn new(uv: UvLocator, data_dir: PathBuf) -> Self {
        let cache_dir = std::env::var_os("GRAFT_UV_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| data_dir.join("uvc"));
        Self {
            uv,
            python_root: default_python_root(),
            cache_dir,
            link: |from, to| std::fs::hard_link(from, to),
            unnoted: Mutex::default(),
            fits: Mutex::new(refit::read_fits(&data_dir)),
            data_dir,
            approved: Mutex::default(),
            envs: Mutex::default(),
            planned: Mutex::default(),
            replanned: Fanout::default(),
            disabled: Mutex::default(),
            events: Fanout::default(),
            progress: Fanout::default(),
            setup_active: AtomicUsize::new(0),
            uv_fetch: tokio::sync::Mutex::new(()),
            network: Mutex::default(),
        }
    }

    /// The variables every uv run from now on gets (a package index mirror, `UV_OFFLINE`).
    pub fn set_network(&self, vars: Vec<(String, String)>) {
        *crate::lock(&self.network) = vars;
    }

    /// Lets the next build of `env` download (Python, wheels): the user approved that build. Builds
    /// run offline otherwise, unless a setup is running.
    pub fn allow_downloads(&self, env: &EnvId) {
        crate::lock(&self.approved).insert(env.clone());
    }

    pub fn subscribe(&self) -> mpsc::UnboundedReceiver<EnvEvent> {
        self.events.subscribe()
    }

    /// Plan environments for the installed plugins (`plan::group`); [`Self::turned_off`] then names the plugins that
    /// can run in none. Plugins without a Python side may be in the list: they pass on what they require. An
    /// environment already built for the same inputs is reported `Ready`; one built from other
    /// inputs (a plugin's lock or dependencies changed) `Outdated`. A disabled environment stays
    /// `Disabled` across re-plans whatever the disk check finds (`Ready`, `Outdated` or
    /// `Missing`); `set_disabled(env, false)` re-checks it.
    pub fn plan(&self, plugins: &[(PluginManifest, PathBuf)]) -> Vec<EnvInfo> {
        let planned = plan::group(plugins, &self.data_dir, &crate::lock(&self.fits));
        *crate::lock(&self.planned) = (plugins.to_vec(), planned.off);
        let mut envs = crate::lock(&self.envs);
        envs.clear();
        for mut info in planned.envs {
            self.check_built(&mut info);
            self.keep_disabled(&mut info);
            envs.insert(info.id.clone(), info);
        }
        envs.values().cloned().collect()
    }

    /// The plugins the last plan left out because they cannot run beside those they need, with the reason. Plugins that
    /// build on one of them are left out too and not listed.
    pub fn turned_off(&self) -> Vec<(String, String)> {
        crate::lock(&self.planned).1.clone()
    }

    /// Sent when a build found that plugins do not go together and the environments were planned anew.
    pub fn subscribe_replanned(&self) -> mpsc::UnboundedReceiver<()> {
        self.replanned.subscribe()
    }

    /// Compare the environment on disk with the current inputs: `Ready` (with the recorded lock
    /// hash and wheel set) when the project generated now, for the wheel set it was built with,
    /// hashes to what `graft-env.json` records; `Outdated` when it differs; `Missing` when
    /// nothing was built. The driver check for the wheel set is left to `ensure` (it is async).
    /// What the environment in `dir` was built from.
    fn built(&self, dir: &Path) -> Option<BuiltState> {
        let kept = crate::lock(&self.unnoted).get(dir).cloned();
        kept.or_else(|| read_state(dir))
    }

    fn check_built(&self, info: &mut EnvInfo) {
        info.lock_hash.clear();
        info.torch_index = None;
        let Some(built) = self.built(&info.dir).filter(|_| info.python.is_file()) else {
            info.state = EnvState::Missing;
            return;
        };
        if self.is_current(info, built.torch_index.as_deref(), &built) {
            info.lock_hash = built.lock_hash;
            info.torch_index = built.torch_index;
            info.state = EnvState::Ready;
        } else {
            info.state = EnvState::Outdated;
        }
    }

    /// `built` was made from the inputs `info` has now, by this version of Graft or an earlier one.
    fn is_current(&self, info: &EnvInfo, torch_index: Option<&str>, built: &BuiltState) -> bool {
        [project::Locks::Required, project::Locks::Before]
            .into_iter()
            .filter_map(|locks| project::generate(info, &self.python_root, torch_index, locks).ok())
            .any(|p| inputs_hash(&p.text) == built.inputs_hash)
    }

    pub fn info(&self, env: &EnvId) -> Option<EnvInfo> {
        crate::lock(&self.envs).get(env).cloned()
    }

    pub fn status(&self) -> Vec<EnvInfo> {
        crate::lock(&self.envs).values().cloned().collect()
    }

    /// The environment that serves a plugin.
    pub fn env_of(&self, plugin: &str) -> Option<EnvId> {
        crate::lock(&self.envs)
            .values()
            .find(|e| e.plugins.iter().any(|p| p.name == plugin))
            .map(|e| e.id.clone())
    }

    /// Mark an environment disabled (three crashes in 60 s; the pool calls this), or re-enable it:
    /// it is then `Ready`, `Outdated` or `Missing` again, whichever the environment on disk is.
    pub(crate) fn set_disabled(&self, env: &EnvId, disabled: bool) {
        let mut envs = crate::lock(&self.envs);
        let changed = {
            let mut set = crate::lock(&self.disabled);
            if disabled {
                set.insert(env.clone())
            } else {
                set.remove(env)
            }
        };
        if let Some(info) = envs.get_mut(env).filter(|_| changed) {
            if disabled {
                info.state = EnvState::Disabled;
            } else if info.state == EnvState::Disabled {
                self.check_built(info);
            }
        }
    }

    /// Forgets an environment's build (Preferences > Python and Media > Rebuild): removes its build record and its
    /// `.venv`, so it reads Missing and the next setup builds it from scratch (uv's cache keeps that quick).
    /// Callers stop its worker first (`WorkerPool::stop`).
    pub fn reset(&self, env: &EnvId) -> std::io::Result<()> {
        let Some(info) = self.info(env) else {
            return Ok(());
        };
        crate::lock(&self.unnoted).remove(&info.dir);
        match std::fs::remove_file(info.dir.join(STATE_FILE)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        let venv = info.dir.join(".venv");
        if venv.is_dir() {
            // Retried on Windows: the worker just stopped, and python.exe and its DLLs stay locked until
            // the process has fully gone.
            graft_types::fs_util::remove_dir_all(&venv)?;
        }
        let mut envs = crate::lock(&self.envs);
        if let Some(i) = envs.get_mut(env) {
            self.check_built(i);
            self.keep_disabled(i);
        }
        Ok(())
    }

    /// Overrides the state an environment check or build arrived at while the environment is disabled.
    fn keep_disabled(&self, info: &mut EnvInfo) {
        if crate::lock(&self.disabled).contains(&info.id) {
            info.state = EnvState::Disabled;
        }
    }

    /// Install uv-managed Python if needed, write the aggregate project, `uv lock`, `uv sync --frozen`.
    /// A no-op when the environment on disk was built from the same inputs (wheel set included), so
    /// it is cheap enough to call before every worker start. Callers stop the environment's worker
    /// first (Windows file locks): `WorkerPool::sync_env` does both. A disabled environment stays
    /// disabled through the build, a successful one or a failed one (only `set_disabled(env, false)`
    /// lifts that); a failure is still returned as the error.
    ///
    /// When uv finds no versions that suit all its plugins, those that do not fit beside Graft's are found, turned off or
    /// moved, and the rest goes on ([`EnvError::Replanned`] when this environment is another one after that). With another
    /// PyTorch wheel set than the one of the locks, the locked versions are then only preferred.
    pub async fn ensure(&self, env: &EnvId) -> Result<EnvInfo, EnvError> {
        // The approval covers this one call, whatever it finds.
        let _used = UsedApproval(self, env);
        use project::Locks::{Preferred, Required};
        let conflict = match self.ensure_planned(env, Required).await {
            Err(e @ EnvError::Conflict { .. }) => e,
            other => return other,
        };
        let changed = self.refit(env).await?;
        let Some(info) = self.info(env) else {
            return Err(changed.map_or(conflict, EnvError::Replanned));
        };
        if changed.is_some() {
            match self.ensure_planned(env, Required).await {
                Err(EnvError::Conflict { .. }) => {}
                other => return other,
            }
        }
        if !self.other_set(&info).await {
            return Err(conflict);
        }
        let line = "The plugins' locked versions do not all go with this build of PyTorch: trying once more with them as preferences only.";
        tracing::warn!(target: "graft_workers::setup", "Python setup of environment {env}: {line}");
        self.events.send(EnvEvent {
            env: env.clone(),
            phase: "lock".into(),
            line: Some(line.into()),
        });
        self.ensure_planned(env, Preferred).await
    }

    /// The plugins' locks were made with another PyTorch wheel set than the one this machine gets.
    async fn other_set(&self, info: &EnvInfo) -> bool {
        let machine = project::Machine::probe().await;
        let set = project::choose_torch_index(&info.torch_indexes, &machine);
        let locks = project::Locks::Required;
        project::generate(info, &self.python_root, set.as_deref(), locks)
            .is_ok_and(|p| p.wishes.is_some())
    }

    async fn ensure_planned(
        &self,
        env: &EnvId,
        locks: project::Locks,
    ) -> Result<EnvInfo, EnvError> {
        let info = self
            .info(env)
            .ok_or_else(|| EnvError::Unknown(env.clone()))?;
        if info.kind != WorkerKind::Python {
            return Err(EnvError::Unsupported(info.kind));
        }
        let _guard =
            FileLock::acquire(self.data_dir.join("e").join(format!("{}.lock", env.0))).await?;
        let machine = project::Machine::probe().await;
        let torch_index = project::choose_torch_index(&info.torch_indexes, &machine);
        let generate =
            |locks| project::generate(&info, &self.python_root, torch_index.as_deref(), locks);
        // What the environment is made from is the same whether the locked versions are required or preferred.
        let required = generate(project::Locks::Required)?;
        let inputs_hash = inputs_hash(&required.text);
        let project = match locks {
            project::Locks::Required => required,
            locks => generate(locks)?,
        };
        if let Some(built) = self
            .built(&info.dir)
            .filter(|b| info.python.is_file() && self.is_current(&info, torch_index.as_deref(), b))
        {
            return Ok(self.update(&info, |i| {
                i.lock_hash = built.lock_hash;
                i.torch_index = built.torch_index;
                i.state = EnvState::Ready;
            }));
        }
        // Whether it was ever built, before the build takes the record away.
        let never_built = self.built(&info.dir).is_none();
        crate::lock(&self.unnoted).remove(&info.dir);
        self.update(&info, |i| i.state = EnvState::Syncing);
        let mut unfinished = Unfinished {
            envs: self,
            info: &info,
            dropped: true,
        };
        let another_try = project.wishes.is_some() && locks == project::Locks::Required;
        let result = self
            .build(&info, &project, torch_index.as_deref(), another_try)
            .await;
        unfinished.dropped = false;
        drop(unfinished);
        match result {
            Ok(lock_hash) => {
                let built = BuiltState {
                    inputs_hash,
                    lock_hash: lock_hash.clone(),
                    torch_index: torch_index.clone(),
                };
                let note = info.dir.join(STATE_FILE);
                let text = serde_json::to_vec_pretty(&built).unwrap_or_default();
                if let Err(e) = graft_types::fs_util::write_atomic(&note, &text) {
                    let line = format!(
                        "The environment is ready, but Graft could not write {}: {e}. The next start sets it up again from what is already there.",
                        note.display()
                    );
                    tracing::warn!(target: "graft_workers::setup", "Python setup of environment {env}: {line}");
                    self.events.send(EnvEvent {
                        env: env.clone(),
                        phase: "ready".into(),
                        line: Some(line),
                    });
                    crate::lock(&self.unnoted).insert(info.dir.clone(), built);
                }
                self.phase(env, "ready");
                Ok(self.update(&info, |i| {
                    i.lock_hash = lock_hash;
                    i.torch_index = torch_index;
                    i.state = EnvState::Ready;
                }))
            }
            Err(e) => {
                if another_try && matches!(e, EnvError::Conflict { .. }) {
                    tracing::warn!(target: "graft_workers::setup", "Python setup of environment {env}: the versions of the plugins' locks do not all go with this build of PyTorch: {e}");
                } else {
                    self.phase(env, "failed");
                    // The whole error (uv's output tail with its exit code, the I/O error) goes to the log
                    // (`graft.log` in the app), not only the dialog's one line.
                    tracing::error!(target: "graft_workers::setup", "Python setup of environment {env} failed: {e}");
                }
                // An environment that was never built stays "not set up" (Missing): the failed attempt is
                // the caller's error to report, not a state of an environment that does not exist yet.
                self.update(&info, |i| {
                    i.state = if never_built {
                        EnvState::Missing
                    } else {
                        EnvState::Failed {
                            message: e.to_string(),
                        }
                    }
                });
                Err(e)
            }
        }
    }

    async fn build(
        &self,
        info: &EnvInfo,
        project: &project::Project,
        torch_index: Option<&str>,
        another_try: bool,
    ) -> Result<String, EnvError> {
        let env = &info.id;
        let track = progress::Tracker::new(self, env.clone());
        let result = self.build_steps(info, project, torch_index, &track).await;
        match &result {
            Ok(_) => track.finished(),
            // Another try with other versions follows.
            Err(EnvError::Conflict { .. }) if another_try => {}
            Err(e) => track.failed(&self.to_failure(EnvError::Uv(e.to_string())).headline()),
        }
        result
    }

    async fn build_steps(
        &self,
        info: &EnvInfo,
        project: &project::Project,
        torch_index: Option<&str>,
        track: &progress::Tracker<'_>,
    ) -> Result<String, EnvError> {
        let env = &info.id;
        let uv = Uv {
            exe: self.uv_exe(env).await?,
            vars: self.uv_vars(env, &info.python_version),
        };
        let on_line = |line: &str| {
            self.events.send(EnvEvent {
                env: env.clone(),
                phase: "uv".into(),
                line: Some(line.to_string()),
            });
            track.line(line);
        };

        self.phase(env, "python");
        track.phase(progress::Phase::Python);
        {
            let _py = FileLock::acquire(self.data_dir.join("py.lock")).await?;
            std::fs::create_dir_all(self.data_dir.join("py"))?;
            // No shims on PATH, no Windows registry entry: the managed Python stays private to Graft.
            let args = [
                "python",
                "install",
                "--no-bin",
                "--no-registry",
                &info.python_version,
            ];
            self.run_retrying(
                &uv,
                &args,
                &self.data_dir,
                &on_line,
                track,
                info,
                "install Python",
            )
            .await?;
        }
        track.python_done();

        self.phase(env, "project");
        std::fs::create_dir_all(&info.dir)?;
        write_if_changed(&info.dir.join("pyproject.toml"), &project.text)?;
        if let Some(wishes) = &project.wishes {
            graft_types::fs_util::write_atomic(&info.dir.join("uv.lock"), wishes.as_bytes())?;
        }
        if let Some(ix) = torch_index {
            on_line(&format!("PyTorch wheel set: {ix}"));
        }

        self.phase(env, "lock");
        track.phase(progress::Phase::Lock);
        self.run_retrying(&uv, &["lock"], &info.dir, &on_line, track, info, "lock")
            .await?;
        track
            .locked(&info.dir.join("uv.lock"), &info.dir, &info.python_version)
            .await;
        // From here on the packages change: a build that stops half-way must not pass for the one recorded.
        if let Some(mut built) = read_state(&info.dir) {
            built.inputs_hash.clear();
            let text = serde_json::to_vec_pretty(&built).unwrap_or_default();
            graft_types::fs_util::write_atomic(&info.dir.join(STATE_FILE), &text)?;
        }
        self.phase(env, "sync");
        track.phase(progress::Phase::Sync);
        let sync = self.run_retrying(
            &uv,
            &["sync", "--frozen"],
            &info.dir,
            &on_line,
            track,
            info,
            "sync",
        );
        tokio::pin!(sync);
        loop {
            tokio::select! {
                done = &mut sync => break done?,
                () = tokio::time::sleep(Duration::from_secs(2)) => track.arriving().await,
            }
        }
        if !info.python.is_file() {
            return Err(EnvError::Uv(format!(
                "uv sync finished but {} is missing",
                info.python.display()
            )));
        }
        let lock = std::fs::read(info.dir.join("uv.lock"))?;
        Ok(blake3::hash(&lock).to_hex().to_string())
    }

    /// Run a uv step; when it fails on the network (and downloads are allowed) wait and run it
    /// again: uv keeps every package it finished in its cache, so the retry continues from there.
    #[allow(clippy::too_many_arguments)]
    async fn run_retrying(
        &self,
        uv: &Uv,
        args: &[&str],
        cwd: &Path,
        on_line: &(dyn Fn(&str) + Sync),
        track: &progress::Tracker<'_>,
        info: &EnvInfo,
        step: &str,
    ) -> Result<(), EnvError> {
        let mut attempt = 1;
        loop {
            match uv.run(args, cwd, on_line).await {
                Ok(()) => return Ok(()),
                Err(f) => {
                    let err = classify(&info.id, &info.group, step, f, &self.data_dir);
                    let transient = matches!(&err, EnvError::Setup(s) if s.kind.is_transient());
                    if !transient || attempt >= NET_ATTEMPTS || !self.downloads_allowed(&info.id) {
                        return Err(err);
                    }
                    let wait = if cfg!(test) {
                        Duration::ZERO
                    } else {
                        Duration::from_secs([5, 15, 30][(attempt as usize - 1).min(2)])
                    };
                    let why = match &err {
                        EnvError::Setup(f) => format!(" ({})", f.reason()),
                        _ => String::new(),
                    };
                    tracing::warn!(target: "graft_workers::setup", "Python setup of environment {}: {step} failed{why}; retrying in {} s, attempt {} of {NET_ATTEMPTS}", info.id, wait.as_secs(), attempt + 1);
                    let note = format!(
                        "Connection lost during {step}{why}; retrying in {} s (attempt {} of {NET_ATTEMPTS}). Finished downloads are kept.",
                        wait.as_secs(),
                        attempt + 1
                    );
                    on_line(&note);
                    track.notice(&note);
                    tokio::time::sleep(wait).await;
                    track.resuming();
                    attempt += 1;
                }
            }
        }
    }

    /// `uv lock` in a plugin's own folder (a new scaffold), with Graft's uv and managed Python.
    pub async fn lock_plugin(
        &self,
        env: &EnvId,
        dir: &Path,
        python_version: &str,
    ) -> Result<(), EnvError> {
        let uv = Uv {
            exe: self.uv_exe(env).await?,
            vars: self.uv_vars(env, python_version),
        };
        uv.run(&["lock"], dir, &|_| {})
            .await
            .map_err(|f| EnvError::Uv(f.tail))
    }

    fn uv_vars(&self, env: &EnvId, python_version: &str) -> Vec<(String, String)> {
        let path = |p: &Path| p.to_string_lossy().into_owned();
        let mut vars = vec![
            ("UV_CACHE_DIR".into(), path(&self.cache_dir)),
            (
                "UV_PYTHON_INSTALL_DIR".into(),
                path(&self.data_dir.join("py")),
            ),
            ("UV_PYTHON_PREFERENCE".into(), "only-managed".into()),
            ("UV_PYTHON".into(), python_version.into()),
            ("UV_NO_CONFIG".into(), "1".into()),
            ("UV_NO_PROGRESS".into(), "1".into()),
        ];
        vars.extend(crate::lock(&self.network).iter().cloned());
        if !self.downloads_allowed(env) {
            vars.push(("UV_OFFLINE".into(), "1".into()));
        }
        vars
    }

    fn phase(&self, env: &EnvId, phase: &str) {
        self.events.send(EnvEvent {
            env: env.clone(),
            phase: phase.into(),
            line: None,
        });
    }

    /// Apply a state change from a build; a disabled environment stays `Disabled` (`keep_disabled`). The plugins may have
    /// been planned anew meanwhile: an environment that is no longer in the plan is not put back into it.
    fn update(&self, built: &EnvInfo, f: impl FnOnce(&mut EnvInfo)) -> EnvInfo {
        let mut envs = crate::lock(&self.envs);
        let mut gone = built.clone();
        let info = envs.get_mut(&built.id).unwrap_or(&mut gone);
        f(info);
        self.keep_disabled(info);
        info.clone()
    }
}

/// A build whose caller stopped waiting (uv goes with it): the environment is what it was before.
struct Unfinished<'a> {
    envs: &'a EnvManager,
    info: &'a EnvInfo,
    dropped: bool,
}

impl Drop for Unfinished<'_> {
    fn drop(&mut self) {
        if self.dropped {
            let before = self.info.state.clone();
            self.envs.update(self.info, |i| i.state = before);
        }
    }
}

/// [`find_python_root`], else the first folder searched (an error then names it).
fn default_python_root() -> PathBuf {
    find_python_root()
        .or_else(|| python_root_candidates().into_iter().next())
        .unwrap_or_else(|| PathBuf::from("python"))
}

/// blake3 of the generated project text: what `graft-env.json` records as `inputs_hash`.
fn inputs_hash(project_text: &str) -> String {
    blake3::hash(project_text.as_bytes()).to_hex().to_string()
}

fn read_state(dir: &Path) -> Option<BuiltState> {
    serde_json::from_slice(&std::fs::read(dir.join(STATE_FILE)).ok()?).ok()
}

fn write_if_changed(path: &Path, text: &str) -> std::io::Result<()> {
    if std::fs::read_to_string(path).ok().as_deref() != Some(text) {
        graft_types::fs_util::write_atomic(path, text.as_bytes())?;
    }
    Ok(())
}

/// Offline failures (downloads not allowed) become an approval request; resolver failures a group
/// conflict; network, disk and certificate trouble a [`SetupFailure`] the user can act on.
fn classify(env: &EnvId, group: &str, step: &str, f: UvFailure, data_dir: &Path) -> EnvError {
    let t = f.tail.to_ascii_lowercase();
    if t.contains("offline")
        || t.contains("network connectivity is disabled")
        || t.contains("network was disabled")
    {
        return EnvError::DownloadRequired {
            env: env.clone(),
            step: step.into(),
        };
    }
    if t.contains("no solution found") {
        return EnvError::Conflict {
            group: group.into(),
            detail: f.tail,
        };
    }
    match failure::classify(failure::error_part(&f.tail)) {
        FailureKind::Other | FailureKind::Conflict => EnvError::Uv(f.tail),
        kind => EnvError::Setup(failure::failure(kind, f.tail, data_dir)),
    }
}

#[cfg(all(test, unix))]
mod retry_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    pub(crate) fn fake_uv(dir: &Path, script: &str) -> PathBuf {
        let path = dir.join("uv");
        let probe = r#"[ "$1" = --probe ] && exit 0"#;
        std::fs::write(&path, format!("#!/bin/sh\n{probe}\n{script}\n")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        // A process that another test starts meanwhile holds the file open for writing until its own exec, and running it
        // fails with "text file busy" until then.
        for _ in 0..200 {
            match std::process::Command::new(&path).arg("--probe").status() {
                Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(std::time::Duration::from_millis(10))
                }
                _ => break,
            }
        }
        path
    }

    fn info(dir: &Path) -> EnvInfo {
        EnvInfo {
            id: EnvId("test".into()),
            dir: dir.to_path_buf(),
            python: dir.join("python"),
            group: "core".into(),
            kind: WorkerKind::Python,
            python_version: "3.13".into(),
            plugins: Vec::new(),
            pins: Default::default(),
            torch_indexes: Vec::new(),
            torch_index: None,
            lock_hash: String::new(),
            notes: Vec::new(),
            on_demand: None,
            state: EnvState::Missing,
        }
    }

    // Drops the download on its first try, finishes on the second (a count file beside the script).
    const DROPS_ONCE: &str = r#"n=$(cat "$0.count" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$0.count"
if [ $n -lt 2 ]; then echo "Downloading torch" ; echo "error: Failed to download \`torch\`" >&2; echo "  Caused by: error decoding response body" >&2; exit 2; fi
exit 0"#;
    const ALWAYS_503: &str = r#"n=$(cat "$0.count" 2>/dev/null || echo 0); echo $((n+1)) > "$0.count"
echo "error: Failed to fetch: \`https://example.invalid/simple/torch/\`" >&2
echo "  Caused by: HTTP status server error (503 Service Unavailable) for url (https://example.invalid/simple/torch/)" >&2
exit 2"#;

    async fn run(tag: &str, script: &str) -> (Result<(), EnvError>, u32, Vec<String>) {
        let dir = std::env::temp_dir().join(format!("graft-retry-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let exe = fake_uv(&dir, script);
        let manager = EnvManager::new(UvLocator::default(), dir.clone());
        let info = info(&dir);
        manager.allow_downloads(&info.id);
        let track = progress::Tracker::new(&manager, info.id.clone());
        let lines = std::sync::Mutex::new(Vec::new());
        let on_line = |l: &str| crate::lock(&lines).push(l.to_string());
        let uv = Uv {
            exe: exe.clone(),
            vars: Vec::new(),
        };
        let result = manager
            .run_retrying(
                &uv,
                &["sync", "--frozen"],
                &dir,
                &on_line,
                &track,
                &info,
                "sync",
            )
            .await;
        let count = std::fs::read_to_string(dir.join("uv.count"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (result, count, lines.into_inner().unwrap())
    }

    /// What was built is there and works, whether or not Graft can note it down.
    #[tokio::test]
    async fn an_environment_whose_note_cannot_be_written_is_ready() {
        let dir = std::env::temp_dir().join(format!("graft-note-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let env_dir = dir.join("env");
        // A folder where the note goes: it cannot be written.
        std::fs::create_dir_all(env_dir.join(STATE_FILE).join("taken")).unwrap();
        let exe = fake_uv(
            &dir,
            r#"case "$1" in lock) : > uv.lock;; sync) : > python; echo >> "$0.syncs";; esac"#,
        );
        let mut manager = EnvManager::new(UvLocator::default(), dir.clone());
        manager.uv.explicit = Some(exe);
        let mut events = manager.subscribe();
        let info = info(&env_dir);
        crate::lock(&manager.envs).insert(info.id.clone(), info.clone());
        manager.allow_downloads(&info.id);
        let built = manager.ensure(&info.id).await.expect("it is built");
        assert_eq!(built.state, EnvState::Ready);
        assert_eq!(manager.info(&info.id).unwrap().state, EnvState::Ready);
        let mut said = Vec::new();
        while let Ok(e) = events.try_recv() {
            said.extend(e.line);
        }
        assert!(said.iter().any(|l| l.contains(STATE_FILE)), "{said:?}");
        // It is not built again for the next run.
        manager.ensure(&info.id).await.expect("it is there");
        let syncs = std::fs::read_to_string(dir.join("uv.syncs")).unwrap();
        assert_eq!(syncs.lines().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_dropped_download_is_retried_by_itself() {
        let (result, count, lines) = run("once", DROPS_ONCE).await;
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(count, 2);
        assert!(
            lines.iter().any(|l| l.starts_with("Connection lost during sync (error decoding response body")),
            "{lines:?}"
        );
    }

    #[tokio::test]
    async fn a_failure_that_stays_names_its_cause() {
        let (result, count, _) = run("503", ALWAYS_503).await;
        assert_eq!(count, NET_ATTEMPTS);
        let Err(EnvError::Setup(f)) = result else {
            panic!("{result:?}")
        };
        assert_eq!(f.kind, FailureKind::Interrupted);
        let headline = f.headline();
        assert!(
            headline.contains("503") && headline.ends_with("(uv sync --frozen, exit status: 2)"),
            "{headline}"
        );
        assert!(
            f.detail
                .contains("HTTP status server error (503 Service Unavailable)")
        );
    }
}
