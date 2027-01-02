//! First-run setup of the Python side: what will be downloaded (uv when none is found, the managed
//! Python, PyTorch for this machine's GPU, the plugins' dependencies) with sizes and a disk check
//! ([`EnvManager::setup_plan`]), and the setup itself ([`EnvManager::setup`]) with structured
//! per-step progress ([`SetupProgress`], read from uv's output). The app's setup screen and
//! `graft env sync` both drive these.

use super::failure;
pub use super::failure::{FailureKind, SetupFailure};
use super::{EnvError, EnvId, EnvInfo, EnvManager, EnvState, project, sizes, uv_pin};
use graft_types::fs_util::size_label;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A setup step, the same across environments (sizes are summed).
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum StepKey {
    Uv,
    Python,
    Torch,
    Packages,
    Install,
}

impl StepKey {
    pub const ALL: [StepKey; 5] = [
        Self::Uv,
        Self::Python,
        Self::Torch,
        Self::Packages,
        Self::Install,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepState {
    Waiting,
    Running,
    Done,
    /// Nothing to do (already present).
    Skipped,
    Failed,
}

/// One line of the setup screen before it starts.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PlanStep {
    pub key: StepKey,
    pub title: String,
    pub detail: String,
    /// Bytes to download.
    pub bytes: u64,
    /// `false` when some size is an estimate.
    pub exact: bool,
    pub packages: usize,
    /// `false`: already present, nothing to do.
    pub needed: bool,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SetupPlan {
    pub steps: Vec<PlanStep>,
    pub envs: Vec<EnvId>,
    pub download_bytes: u64,
    /// Space the downloads and the unpacked environment need (a safe over-estimate).
    pub disk_needed: u64,
    pub disk_free: Option<u64>,
    pub disk_path: PathBuf,
    pub notes: Vec<String>,
    /// Things the user should read before setting up (shown above the button, not in Details).
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Which PyTorch build this computer gets, and why (one line; nothing for the CPU build, which is a warning).
    #[serde(default)]
    pub build: Option<String>,
    /// No ffmpeg was found: the setup offers one. Not part of `is_ready` (ffmpeg is optional).
    #[serde(default)]
    pub ffmpeg: Option<super::ffmpeg::FfmpegOffer>,
}

impl SetupPlan {
    /// Nothing to download or build.
    pub fn is_ready(&self) -> bool {
        self.envs.is_empty() && !self.steps.iter().any(|s| s.needed)
    }

    /// How much it downloads, in words: "about 1.2 GB of Python packages to download".
    pub fn download_label(&self) -> String {
        let needed = || self.steps.iter().filter(|s| s.needed);
        let exact = !self.steps.is_empty() && needed().all(|s| s.exact);
        match (self.download_bytes, exact) {
            (0, true) => "everything it needs is already downloaded".into(),
            (0, false) => "it downloads Python packages; how much is not known".into(),
            (n, _) => format!(
                "{}{} of Python packages to download",
                if exact { "" } else { "about " },
                size_label(n)
            ),
        }
    }

    pub fn disk_ok(&self) -> bool {
        self.disk_free.is_none_or(|free| free >= self.disk_needed)
    }

    pub fn step(&self, key: StepKey) -> Option<&PlanStep> {
        self.steps.iter().find(|s| s.key == key)
    }
}

/// Live state of one step.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SetupProgress {
    pub env: Option<EnvId>,
    pub step: StepKey,
    pub state: StepState,
    pub done: u64,
    pub total: u64,
    /// `false` while the total is an estimate.
    pub exact: bool,
    /// What happens now (`Downloading torch (529 MiB)`, a retry notice).
    pub current: Option<String>,
}

/// Unpacked wheels take about twice their download (measured on the PyTorch environments); uv's
/// cache holds one unpacked copy, and an environment another only where it cannot share that one.
const UNPACK_FACTOR: u64 = 2;
const DISK_MARGIN: u64 = 2 << 30;

/// Packages only a CUDA build of PyTorch installs (its CUDA libraries and compiler): a CPU environment
/// gets none of them, whatever a CUDA lock lists.
fn cuda_only(name: &str) -> bool {
    name.starts_with("nvidia-") || name.starts_with("cuda-") || name == "triton"
}

/// Human label of a PyTorch wheel set (`cu130` → `CUDA 13.0`).
pub fn torch_set_label(set: &str) -> String {
    match set.strip_prefix("cu") {
        Some(d) if d.len() >= 3 => format!("CUDA {}.{}", &d[..d.len() - 1], &d[d.len() - 1..]),
        _ if set == "cpu" => "CPU only".into(),
        _ => set.to_string(),
    }
}

impl EnvManager {
    pub(crate) fn bin_dir(&self) -> PathBuf {
        self.data_dir.join("bin")
    }

    /// Downloads are allowed: the user approved this environment's build, or a setup is running.
    pub(crate) fn downloads_allowed(&self, env: &EnvId) -> bool {
        crate::lock(&self.approved).contains(env) || self.setup_active.load(Ordering::SeqCst) > 0
    }

    pub fn subscribe_progress(&self) -> tokio::sync::mpsc::UnboundedReceiver<SetupProgress> {
        self.progress.subscribe()
    }

    pub(crate) fn report(&self, p: SetupProgress) {
        self.progress.send(p);
    }

    /// A uv that is already here: `GRAFT_UV`, bundled, on PATH, or fetched before.
    pub(crate) fn find_uv(&self) -> Option<PathBuf> {
        self.uv
            .locate()
            .ok()
            .or_else(|| uv_pin::fetched(&self.bin_dir()))
    }

    /// The uv to run: found, else the pinned release downloaded into `<data>/bin` (when downloads
    /// are allowed). An explicit `GRAFT_UV` that does not exist is an error, never replaced.
    pub(crate) async fn uv_exe(&self, env: &EnvId) -> Result<PathBuf, EnvError> {
        match self.uv.locate() {
            Ok(p) => return Ok(p),
            Err(e) if self.uv.explicit.is_some() => return Err(e),
            Err(_) => {}
        }
        let bin = self.bin_dir();
        if let Some(p) = uv_pin::fetched(&bin) {
            return Ok(p);
        }
        if !self.downloads_allowed(env) {
            return uv_pin::any_fetched(&bin).ok_or_else(|| EnvError::DownloadRequired {
                env: env.clone(),
                step: "download uv".into(),
            });
        }
        let _one = self.uv_fetch.lock().await;
        let _cross_process = super::uv::FileLock::acquire(bin.join("uv.lock")).await?;
        if let Some(p) = uv_pin::fetched(&bin) {
            return Ok(p);
        }
        let size = uv_pin::this_platform().map_or(0, |a| a.size);
        let step = |state, done, current: Option<String>| SetupProgress {
            env: Some(env.clone()),
            step: StepKey::Uv,
            state,
            done,
            total: size,
            exact: true,
            current,
        };
        self.report(step(
            StepState::Running,
            0,
            Some(format!("Downloading uv {}", uv_pin::UV_VERSION)),
        ));
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Result<u64, String>>();
        let dir = bin.clone();
        let mut job = tokio::task::spawn_blocking(move || {
            let (p, n) = (tx.clone(), tx);
            uv_pin::fetch_uv(&dir, &move |done, _| drop(p.send(Ok(done))), &move |line| {
                drop(n.send(Err(line.to_string())))
            })
        });
        let result = loop {
            tokio::select! {
                msg = rx.recv() => match msg {
                    Some(Ok(done)) => self.report(step(StepState::Running, done, Some(format!("Downloading uv {}", uv_pin::UV_VERSION)))),
                    Some(Err(line)) => {
                        self.events.send(super::EnvEvent { env: env.clone(), phase: "uv".into(), line: Some(line.clone()) });
                        self.report(step(StepState::Running, 0, Some(line)));
                    }
                    None => {}
                },
                res = &mut job => break res.map_err(|e| EnvError::Uv(e.to_string()))?,
            }
        };
        match result {
            Ok(exe) => {
                self.report(step(
                    StepState::Done,
                    size,
                    Some(format!("uv {} verified", uv_pin::UV_VERSION)),
                ));
                Ok(exe)
            }
            Err(f) => {
                self.report(step(StepState::Failed, 0, Some(f.title.clone())));
                Err(EnvError::Setup(f))
            }
        }
    }

    /// What a setup of every environment that is not ready (or of `only` those) would download, with
    /// sizes and the disk check. `None` leaves out the environments built on demand; one that `only` names has its question
    /// among the warnings. `probe` measures wheels the locks list without a size (one HEAD request each).
    pub async fn setup_plan(&self, probe: bool, only: Option<&[EnvId]>) -> SetupPlan {
        let mut plan = self.plan_downloads(probe, only).await;
        if let crate::host::Driver::Found { version, .. } = crate::host::driver_async().await
            && let Some(w) = crate::host::sysmem_fallback_warning(&version, cfg!(windows))
        {
            plan.warnings.push(w);
        }
        plan.ffmpeg = super::ffmpeg::offer(&self.bin_dir());
        plan
    }

    /// Downloads ffmpeg into Graft's own folder (Windows) when the user accepted the offer; returns
    /// the `ffmpeg` and `ffprobe` paths.
    pub async fn install_ffmpeg(&self) -> Result<(PathBuf, PathBuf), SetupFailure> {
        let bin = self.bin_dir();
        let dir = bin.clone();
        tokio::task::spawn_blocking(move || {
            super::ffmpeg::install(
                &dir,
                &|_, _| {},
                &|line| tracing::info!(target: "graft::setup", "ffmpeg: {line}"),
            )
        })
        .await
        .unwrap_or_else(|e| {
            Err(failure::failure(
                FailureKind::Other,
                format!("the ffmpeg download stopped: {e}"),
                &bin,
            ))
        })
    }

    async fn plan_downloads(&self, probe: bool, only: Option<&[EnvId]>) -> SetupPlan {
        let envs: Vec<EnvInfo> = match only {
            Some(ids) => (self.unbuilt().into_iter())
                .filter(|e| ids.contains(&e.id))
                .collect(),
            None => self.first_run(),
        };
        let mut steps = Vec::new();
        let off = self.turned_off().into_iter();
        let mut notes: Vec<String> = off
            .map(|(name, why)| format!("plugin {name} is turned off: {why}"))
            .collect();
        if only.is_none() {
            for e in self.unbuilt().iter().filter(|e| e.on_demand.is_some()) {
                let plugins: Vec<&str> = e.plugins.iter().map(|p| p.name.as_str()).collect();
                notes.push(format!(
                    "{} is set up when a workflow uses it, or by `graft env sync {}`",
                    plugins.join(", "),
                    plugins.first().copied().unwrap_or_default()
                ));
            }
        }
        // The question an environment built on demand is built after: above the button.
        let mut warnings: Vec<String> = (envs.iter())
            .filter_map(|e| self.on_demand_question(&e.id))
            .collect();
        let uv_needed = self.find_uv().is_none() && !envs.is_empty();
        let archive = uv_pin::this_platform();
        steps.push(PlanStep {
            key: StepKey::Uv,
            title: format!("uv {} (package manager)", uv_pin::UV_VERSION),
            detail: if uv_needed {
                "Downloaded once into Graft's data folder and checked against a built-in sha256"
                    .into()
            } else {
                "Already available".into()
            },
            bytes: if uv_needed {
                archive.map_or(0, |a| a.size)
            } else {
                0
            },
            exact: true,
            packages: 0,
            needed: uv_needed,
        });
        let py_dir = self.data_dir.join("py");
        let versions: std::collections::BTreeSet<String> =
            envs.iter().map(|e| e.python_version.clone()).collect();
        let missing_py: Vec<&String> = versions
            .iter()
            .filter(|v| !sizes::python_installed(&py_dir, v))
            .collect();
        steps.push(PlanStep {
            key: StepKey::Python,
            title: format!("Python {} (private copy)", versions.iter().cloned().collect::<Vec<_>>().join(", ")),
            detail: "Managed by Graft in its own folder; a Python on this system is never used or changed".into(),
            bytes: sizes::PYTHON_ESTIMATE * missing_py.len() as u64,
            exact: false,
            packages: 0,
            needed: !missing_py.is_empty(),
        });

        let (mut torch, mut deps): (Vec<sizes::Package>, Vec<sizes::Package>) =
            (Vec::new(), Vec::new());
        let mut torch_title = String::from("PyTorch");
        let mut cuda = false;
        // Some environment asks for a CUDA build: a CPU choice then means no usable driver.
        let mut wants_gpu = false;
        let mut plugins: Vec<String> = Vec::new();
        // Why the CPU build was chosen where a CUDA one was wanted, once, for Details.
        let mut no_cuda: Option<String> = None;
        let mut build: Option<String> = None;
        // uv's cache downloads a wheel once for every environment that installs it.
        let mut downloading: std::collections::BTreeSet<(String, String)> =
            std::collections::BTreeSet::new();
        let mut installs: Vec<(String, String, bool)> = Vec::new();
        let cache = self.cache_dir.clone();
        let pythons = versions.iter().cloned().collect::<Vec<_>>();
        let cached = tokio::task::spawn_blocking(move || {
            (pythons.into_iter())
                .map(|v| (v.clone(), sizes::cached(&cache, &v)))
                .collect::<std::collections::BTreeMap<_, _>>()
        })
        .await
        .unwrap_or_default();
        let machine = project::Machine::probe().await;
        for env in &envs {
            let set = project::choose_torch_index(&env.torch_indexes, &machine);
            let env_cuda = set.as_deref().is_some_and(|s| s.starts_with("cu"));
            let env_wants_gpu = env.torch_indexes.iter().any(|s| s.starts_with("cu"));
            if env_wants_gpu && !env_cuda && no_cuda.is_none() {
                let (plain, why) = project::no_cuda_reason(&env.torch_indexes, &machine);
                notes.extend(why);
                no_cuda = Some(plain);
            }
            build =
                build.or_else(|| project::build_line(&env.torch_indexes, set.as_deref(), &machine));
            cuda |= env_cuda;
            wants_gpu |= env_wants_gpu;
            let installed = sizes::installed(&env.dir, &env.python_version, &py_dir);
            let mut seen = std::collections::BTreeSet::new();
            let locks = env.plugins.iter().map(|p| p.lock.clone()).chain(
                ["graft-sdk", "graft-worker"]
                    .iter()
                    .map(|r| self.python_root.join(r).join("uv.lock")),
            );
            for lock in locks {
                for mut p in sizes::lock_packages(&lock, &env.python_version) {
                    if !seen.insert(p.name.clone())
                        || installed.contains(&(p.name.clone(), p.version.clone()))
                    {
                        continue;
                    }
                    // The CPU build needs none of the CUDA wheels a CUDA lock lists (on Linux they come
                    // from PyPI as torch's dependencies, not from the PyTorch index): not downloaded.
                    if set.as_deref() == Some("cpu") && cuda_only(&p.name) {
                        continue;
                    }
                    // A pin from another wheel set is re-resolved: its size is only an estimate.
                    if p.torch_index
                        && set
                            .as_deref()
                            .is_some_and(|s| !p.version.ends_with(&format!("+{s}")))
                    {
                        p.bytes = None;
                        p.url = None;
                    }
                    if p.name == "torch" {
                        let version = match &set {
                            Some(set) if p.torch_index => {
                                project::release_in(set, &p.name, &p.version)
                            }
                            _ => p.version.clone(),
                        };
                        torch_title = format!("PyTorch {version}");
                        if let Some(s) = &set {
                            torch_title.push_str(&format!(" ({} build, {s})", torch_set_label(s)));
                        }
                    }
                    installs.push((p.name.clone(), p.version.clone(), p.torch_index));
                    let held = (cached.get(&env.python_version)).is_some_and(|c| {
                        c.contains(&(p.name.clone(), p.version.clone(), p.torch_index))
                    });
                    if held || !downloading.insert((p.name.clone(), p.version.clone())) {
                        continue;
                    }
                    if sizes::is_torch(&p.name) {
                        torch.push(p)
                    } else {
                        deps.push(p)
                    }
                }
            }
            plugins.extend(env.plugins.iter().map(|p| p.name.clone()));
            notes.extend(env.notes.iter().cloned());
        }
        let measured = tokio::task::spawn_blocking(move || {
            let a = sizes::fill_sizes(&mut torch, probe, cuda);
            let b = sizes::fill_sizes(&mut deps, probe, cuda);
            (torch, a, deps, b)
        })
        .await;
        if let Some(why) = no_cuda {
            warnings.push(format!(
                "Graft will install the CPU build of PyTorch, which is many times slower than a graphics card. {why}"
            ));
        }
        let Ok((torch, torch_exact, deps, deps_exact)) = measured else {
            notes.push("sizes could not be measured".into());
            return self.empty_plan(notes);
        };
        let sum = |v: &[sizes::Package]| v.iter().map(|p| p.bytes.unwrap_or(0)).sum::<u64>();
        let torch_detail = if cuda {
            "GPU build matched to this machine's NVIDIA driver, with its CUDA libraries"
        } else if wants_gpu {
            "No usable NVIDIA GPU or driver found (the reason is shown above the button): the CPU build"
        } else if torch.is_empty() {
            "Not needed: the plugins being set up do not use the GPU"
        } else {
            "CPU build: the plugins being set up do not need the GPU"
        };
        steps.push(PlanStep {
            key: StepKey::Torch,
            title: torch_title,
            detail: format!("{torch_detail} ({} packages)", torch.len()),
            bytes: sum(&torch),
            exact: torch_exact,
            packages: torch.len(),
            needed: !torch.is_empty(),
        });
        plugins.sort();
        plugins.dedup();
        steps.push(PlanStep {
            key: StepKey::Packages,
            title: "Plugin dependencies".into(),
            detail: format!(
                "{} packages for {}",
                deps.len(),
                if plugins.is_empty() {
                    "the worker".into()
                } else {
                    plugins.join(", ")
                }
            ),
            bytes: sum(&deps),
            exact: deps_exact,
            packages: deps.len(),
            needed: !deps.is_empty(),
        });
        let download: u64 = steps.iter().filter(|s| s.needed).map(|s| s.bytes).sum();
        steps.push(PlanStep {
            key: StepKey::Install,
            title: "Install into a private environment".into(),
            detail: format!(
                "{} environment{} under {}",
                envs.len(),
                if envs.len() == 1 { "" } else { "s" },
                self.data_dir.join("e").display()
            ),
            bytes: 0,
            exact: true,
            packages: 0,
            needed: !envs.is_empty(),
        });
        // Where an environment cannot share the files of uv's unpacked cache, it unpacks its own copy of what it installs.
        let by_name: std::collections::BTreeMap<(&str, &str), u64> = torch
            .iter()
            .chain(&deps)
            .map(|p| ((p.name.as_str(), p.version.as_str()), p.bytes.unwrap_or(0)))
            .collect();
        let own_copies = !envs.is_empty() && !self.shares_with_cache();
        let installed_bytes: u64 = installs
            .iter()
            .filter(|_| own_copies)
            .map(|(n, v, _)| by_name.get(&(n.as_str(), v.as_str())).copied().unwrap_or(0))
            .sum();
        let disk_needed = if envs.is_empty() {
            0
        } else {
            (download + installed_bytes) * UNPACK_FACTOR + DISK_MARGIN
        };
        SetupPlan {
            steps,
            envs: envs.iter().map(|e| e.id.clone()).collect(),
            download_bytes: download,
            disk_needed,
            disk_free: graft_registry::download::free_bytes(&self.data_dir),
            disk_path: self.data_dir.clone(),
            notes,
            warnings,
            build,
            ..Default::default()
        }
    }

    /// Whether an environment's files can be those of uv's cache: on one drive that can link (uv then clones or links
    /// them). Tried with a small file, in the nearest folders that are there.
    fn shares_with_cache(&self) -> bool {
        static TRIAL: AtomicUsize = AtomicUsize::new(0);
        if std::env::var("UV_LINK_MODE").is_ok_and(|m| m == "copy") {
            return false;
        }
        let there = |p: &Path| p.ancestors().find(|a| a.is_dir()).map(Path::to_path_buf);
        let (Some(cache), Some(envs)) = (there(&self.cache_dir), there(&self.data_dir.join("e")))
        else {
            return false;
        };
        let name = format!(
            ".graft-link-{}-{}",
            std::process::id(),
            TRIAL.fetch_add(1, Ordering::Relaxed)
        );
        let (from, to) = (cache.join(&name), envs.join(format!("{name}-to")));
        let linked = std::fs::write(&from, b"x").is_ok() && (self.link)(&from, &to).is_ok();
        let _ = std::fs::remove_file(&to);
        let _ = std::fs::remove_file(&from);
        linked
    }

    fn empty_plan(&self, notes: Vec<String>) -> SetupPlan {
        SetupPlan {
            steps: Vec::new(),
            envs: Vec::new(),
            download_bytes: 0,
            disk_needed: 0,
            disk_free: graft_registry::download::free_bytes(&self.data_dir),
            disk_path: self.data_dir.clone(),
            notes,
            ..Default::default()
        }
    }

    /// [`Self::setup_plan`] of the first-run environments and also `extra` (environments built on demand that runs asked for).
    pub async fn setup_plan_with(&self, probe: bool, extra: &[EnvId]) -> SetupPlan {
        match self.with_first_run(extra) {
            None => self.setup_plan(probe, None).await,
            Some(ids) => self.setup_plan(probe, Some(&ids)).await,
        }
    }

    /// [`Self::setup`] of the first-run environments and also `extra` (environments built on demand that runs asked for).
    pub async fn setup_with(&self, extra: &[EnvId]) -> Result<Vec<EnvInfo>, SetupFailure> {
        match self.with_first_run(extra) {
            None => self.setup(None).await,
            Some(ids) => self.setup(Some(&ids)).await,
        }
    }

    fn with_first_run(&self, extra: &[EnvId]) -> Option<Vec<EnvId>> {
        if extra.is_empty() {
            return None;
        }
        let mut ids: Vec<EnvId> = self.first_run().into_iter().map(|e| e.id).collect();
        ids.extend(
            extra
                .iter()
                .filter(|e| !ids.contains(e))
                .cloned()
                .collect::<Vec<_>>(),
        );
        Some(ids)
    }

    /// The question an environment built on demand ([`EnvInfo::on_demand`]) is built after: the package with its version and
    /// size on this machine (from the plugins' locks), what it is, its licence, and that it comes only for the workflows that
    /// use the plugin. `None` for every other environment.
    pub fn on_demand_question(&self, env: &EnvId) -> Option<String> {
        let info = self.info(env)?;
        let wanted = info.on_demand.as_ref()?;
        let found = (info.plugins.iter())
            .flat_map(|p| sizes::lock_packages(&p.lock, &info.python_version))
            .find(|p| p.name == wanted.package);
        let version = found.as_ref().map(|p| format!(" {}", p.version));
        let size = found.and_then(|p| {
            // The same two places the plan looks in, so that both say the same.
            let (py_dir, python) = (self.data_dir.join("py"), &info.python_version);
            let held = sizes::cached(&self.cache_dir, python).contains(&(
                p.name.clone(),
                p.version.clone(),
                p.torch_index,
            ));
            let installed = sizes::installed(&info.dir, python, &py_dir);
            if held || installed.contains(&(p.name.clone(), p.version.clone())) {
                return Some(", already downloaded".into());
            }
            p.bytes.map(|b| format!(", {} to download", size_label(b)))
        });
        let plugins: Vec<&str> = info.plugins.iter().map(|p| p.name.as_str()).collect();
        let plugins = plugins.join(", ");
        Some(format!(
            "{plugins} needs {}{} ({}{}, licence {}). It is downloaded only for the workflows that use {plugins}, into an \
             environment of its own.",
            wanted.package,
            version.unwrap_or_default(),
            wanted.why,
            size.unwrap_or_default(),
            wanted.license
        ))
    }

    /// Built only on demand ([`EnvInfo::on_demand`]).
    pub fn is_on_demand(&self, env: &EnvId) -> bool {
        self.info(env).is_some_and(|e| e.on_demand.is_some())
    }

    /// Build every environment that is not ready but those built on demand (or `only` those): disk check, uv, then each
    /// environment. Downloads are allowed while it runs; network failures are retried by the steps.
    pub async fn setup(&self, only: Option<&[EnvId]>) -> Result<Vec<EnvInfo>, SetupFailure> {
        self.setup_active.fetch_add(1, Ordering::SeqCst);
        struct Release<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let _release = Release(&self.setup_active);
        let plan = self.setup_plan(false, only).await;
        if !plan.disk_ok() {
            let free = plan.disk_free.unwrap_or(0);
            let detail = format!(
                "needs about {} free on {}, {} free",
                size_label(plan.disk_needed),
                plan.disk_path.display(),
                size_label(free)
            );
            return Err(failure::failure(
                FailureKind::DiskFull,
                detail,
                &self.data_dir,
            ));
        }
        let targets: Vec<EnvId> = match only {
            Some(ids) => ids.to_vec(),
            None => plan.envs.clone(),
        };
        let Some(first) = targets.first() else {
            return Ok(Vec::new());
        };
        if self.find_uv().is_some() {
            self.report(SetupProgress {
                env: None,
                step: StepKey::Uv,
                state: StepState::Skipped,
                done: 0,
                total: 0,
                exact: true,
                current: None,
            });
        }
        self.uv_exe(first).await.map_err(|e| {
            let f = self.to_failure(e);
            tracing::error!(target: "graft_workers::setup", "Python setup failed getting uv: {f}");
            f
        })?;
        let mut built = Vec::new();
        let mut queue = std::collections::VecDeque::from(targets);
        while let Some(env) = queue.pop_front() {
            match self.ensure(&env).await {
                // A plugin did not fit and is turned off: the setup of everything goes on with the new plan.
                Err(EnvError::Replanned(what)) if only.is_none() => {
                    tracing::warn!(target: "graft_workers::setup", "{what}");
                    queue = self.first_run().into_iter().map(|e| e.id).collect();
                }
                result => built.push(result.map_err(|e| self.to_failure(e))?),
            }
        }
        Ok(built)
    }

    /// The environments a setup of everything builds: those that are not ready, except the ones built on demand.
    fn first_run(&self) -> Vec<EnvInfo> {
        let mut envs = self.unbuilt();
        envs.retain(|e| e.on_demand.is_none());
        envs
    }

    /// The Python environments that are not ready.
    fn unbuilt(&self) -> Vec<EnvInfo> {
        let mut envs = self.status();
        envs.retain(|e| {
            e.kind == graft_types::WorkerKind::Python
                && !matches!(e.state, EnvState::Ready | EnvState::Disabled)
        });
        envs
    }

    pub(crate) fn to_failure(&self, e: EnvError) -> SetupFailure {
        match e {
            EnvError::Setup(f) => f,
            EnvError::Conflict { detail, .. } | EnvError::Replanned(detail) => {
                failure::failure(FailureKind::Conflict, detail, &self.data_dir)
            }
            other => {
                let text = other.to_string();
                failure::failure(
                    failure::classify(failure::error_part(&text)),
                    text,
                    &self.data_dir,
                )
            }
        }
    }
}
