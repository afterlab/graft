//! The first-run Python setup, as the app's setup screen drives it: the plan (sizes, disk check),
//! the setup itself on the engine's runtime, and its progress streams.

use super::LocalEngine;
use graft_workers::{EnvEvent, EnvId, EnvInfo, EnvState, SetupFailure, SetupPlan, SetupProgress};
use tokio::sync::mpsc::UnboundedReceiver;

/// The plugin whose environment the assistant's model runs in.
const CORE_PACK: &str = "graft.core";

impl LocalEngine {
    /// Some Python environment is missing, outdated or failed: the setup screen has work to show. One built on demand
    /// waits for a workflow that needs it.
    pub fn needs_env_setup(&self) -> bool {
        self.environments().iter().any(|e| {
            e.kind == graft_types::WorkerKind::Python
                && e.on_demand.is_none()
                && matches!(
                    e.state,
                    EnvState::Missing | EnvState::Outdated | EnvState::Failed { .. }
                )
        })
    }

    /// [`Self::only_updates_left`], and Graft may go online to fetch it.
    pub fn setup_is_update(&self) -> bool {
        self.only_updates_left() && !self.network().offline
    }

    /// Preferences keep Graft from going online.
    pub fn works_offline(&self) -> bool {
        self.network().offline
    }

    /// Whether all that is left to set up is what an update of Graft's own packs changed in environments that were built
    /// before. (A plugin of somebody else that changed is a question for the person.)
    pub fn only_updates_left(&self) -> bool {
        let packs = crate::builtin_pack_roots();
        self.outdated_only(|e| {
            let mut plugins = e.plugins.iter();
            plugins.all(|p| packs.iter().any(|root| p.root.starts_with(root)))
        })
    }

    /// The same with plugins of anybody: Python is there, and some of its parts are not the ones the plugins ask for now.
    pub fn python_is_outdated(&self) -> bool {
        self.outdated_only(|_| true)
    }

    fn outdated_only(&self, of: impl Fn(&EnvInfo) -> bool) -> bool {
        let mut open = self.environments().into_iter().filter(|e| {
            e.kind == graft_types::WorkerKind::Python
                && e.on_demand.is_none()
                && !matches!(e.state, EnvState::Ready | EnvState::Disabled)
        });
        let first = open.next();
        first
            .into_iter()
            .chain(open)
            .all(|e| e.state == EnvState::Outdated && of(&e))
            && self.needs_env_setup()
    }

    /// What the setup would download, sizes measured where the locks have none (estimated while
    /// Graft works offline). Runs on the engine's runtime, so any executor may await it.
    pub async fn env_setup_plan(&self) -> SetupPlan {
        self.env_setup_plan_with(Vec::new()).await
    }

    /// [`Self::env_setup_plan`], and also the environments built on demand in `extra` (those runs are waiting for), each
    /// with its question among the warnings.
    pub async fn env_setup_plan_with(&self, extra: Vec<EnvId>) -> SetupPlan {
        let probe = !self.network().offline;
        let envs = self.runtime.workers.envs.clone();
        let configured = self
            .config
            .media
            .ffmpeg
            .as_ref()
            .is_some_and(|p| p.is_file());
        match self
            .handle
            .spawn(async move { envs.setup_plan_with(probe, &extra).await })
            .await
        {
            Ok(mut plan) => {
                // An ffmpeg named in the config needs no offer.
                if configured {
                    plan.ffmpeg = None;
                }
                plan
            }
            Err(e) => {
                tracing::warn!("setup plan: {e}");
                SetupPlan {
                    steps: Vec::new(),
                    envs: Vec::new(),
                    download_bytes: 0,
                    disk_needed: 0,
                    disk_free: None,
                    disk_path: self.config.data_dir.clone(),
                    notes: vec![e.to_string()],
                    ..Default::default()
                }
            }
        }
    }

    /// Start building every environment that is not ready. Pressing the setup screen's button is
    /// the user's consent for the downloads it listed.
    pub fn start_env_setup(&self) -> tokio::task::JoinHandle<Result<Vec<EnvInfo>, SetupFailure>> {
        self.start_env_setup_with(Vec::new())
    }

    /// [`Self::start_env_setup`], and also the environments built on demand in `extra`: the button that asked showed their
    /// questions ([`Self::env_setup_plan_with`]).
    pub fn start_env_setup_with(
        &self,
        extra: Vec<EnvId>,
    ) -> tokio::task::JoinHandle<Result<Vec<EnvInfo>, SetupFailure>> {
        let (envs, me) = (self.runtime.workers.envs.clone(), self.me.clone());
        self.handle.spawn(async move {
            let done = envs.setup_with(&extra).await;
            go_on(&me, done.is_ok()).await;
            done
        })
    }

    /// The environments built on demand among those an approval request names (`ApprovalKind::SyncEnvironment`'s `env`,
    /// one id or several joined by ", ").
    pub fn on_demand_envs(&self, named: &str) -> Vec<EnvId> {
        let envs = &self.runtime.workers.envs;
        (named.split(", ").map(|id| EnvId(id.trim().to_owned())))
            .filter(|id| envs.is_on_demand(id))
            .collect()
    }

    /// The environment Graft's own core pack runs in, which the assistant's model needs: `None` before the plugins are planned.
    pub fn core_env(&self) -> Option<EnvInfo> {
        let has_core = |e: &EnvInfo| e.plugins.iter().any(|p| p.name == CORE_PACK);
        self.environments().into_iter().find(has_core)
    }

    /// What the setup of the core pack's environment alone would download: not the other packs' environments.
    pub async fn core_setup_plan(&self) -> SetupPlan {
        let probe = !self.network().offline;
        let envs = self.runtime.workers.envs.clone();
        let only: Vec<EnvId> = self.core_env().map(|e| e.id).into_iter().collect();
        let plan = self
            .handle
            .spawn(async move { envs.setup_plan(probe, Some(&only)).await })
            .await;
        plan.unwrap_or_else(|e| SetupPlan {
            notes: vec![e.to_string()],
            disk_path: self.config.data_dir.clone(),
            ..Default::default()
        })
    }

    /// Builds the core pack's environment alone. The button that asked is the consent for what [`Self::core_setup_plan`]
    /// listed.
    pub fn start_core_setup(&self) -> tokio::task::JoinHandle<Result<Vec<EnvInfo>, SetupFailure>> {
        let envs = self.runtime.workers.envs.clone();
        let only: Vec<EnvId> = self.core_env().map(|e| e.id).into_iter().collect();
        let me = self.me.clone();
        self.handle.spawn(async move {
            let done = envs.setup(Some(&only)).await;
            go_on(&me, done.is_ok()).await;
            done
        })
    }

    /// Download ffmpeg (Windows) into Graft's folder, and hand it to the running workers and the
    /// media viewers' config. The paths are returned for the app to configure its own viewers.
    pub fn install_ffmpeg(
        &self,
    ) -> tokio::task::JoinHandle<Result<(std::path::PathBuf, std::path::PathBuf), SetupFailure>>
    {
        let envs = self.runtime.workers.envs.clone();
        let live = self.runtime.workers.config.live_env.clone();
        let host_env = self.config.media.clone();
        let library = self.asset_library().clone();
        self.handle.spawn(async move {
            let (ffmpeg, ffprobe) = envs.install_ffmpeg().await?;
            let mut media = host_env;
            media.ffmpeg.get_or_insert(ffmpeg.clone());
            media.ffprobe.get_or_insert(ffprobe.clone());
            crate::config::replace_vars(
                &mut crate::util::lock(&live),
                &crate::MediaSection::VARS,
                media.worker_env(|var| std::env::var_os(var)),
            );
            Self::set_asset_tools(&library, &media);
            Ok((ffmpeg, ffprobe))
        })
    }

    /// Structured per-step progress of every environment build.
    pub fn env_setup_progress(&self) -> UnboundedReceiver<SetupProgress> {
        self.runtime.workers.envs.subscribe_progress()
    }

    /// uv's own output lines and phase changes.
    pub fn env_setup_lines(&self) -> UnboundedReceiver<EnvEvent> {
        self.runtime.workers.envs.subscribe()
    }
}

/// Python was set up: a queue that waited because it did not start goes on.
async fn go_on(engine: &std::sync::Weak<LocalEngine>, done: bool) {
    if let Some(engine) = engine.upgrade().filter(|_| done) {
        let fault = engine.queue_pause().and_then(|p| p.fault);
        if fault.is_some_and(|f| f.worker.is_some()) {
            engine.resume_fault().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    /// Every environment as an older version of its plugins left it.
    fn build_older(engine: &LocalEngine) {
        let python = |e: &EnvInfo| e.kind == graft_types::WorkerKind::Python;
        let envs = engine.environments();
        for env in envs.iter().filter(|e| python(e) && e.on_demand.is_none()) {
            std::fs::create_dir_all(env.python.parent().expect("a folder")).expect("a folder");
            std::fs::write(&env.python, b"").expect("a file");
            let built =
                serde_json::json!({"inputs_hash": "old", "lock_hash": "old", "torch_index": null});
            std::fs::write(env.dir.join("graft-env.json"), built.to_string()).expect("a record");
        }
    }

    /// A plugin of somebody else that changed is not set up without a question, and it is an update all the same.
    #[test]
    fn a_changed_plugin_of_somebody_else_is_an_update_that_asks() {
        let dir = std::env::temp_dir().join(format!("graft-setup-foreign-{}", std::process::id()));
        let theirs = dir.join("plugins/theirs");
        std::fs::create_dir_all(&theirs).expect("a folder");
        let manifest = serde_json::json!({
            "manifest_version": 1, "name": "some.body", "version": "0.1.0", "title": "Theirs", "license": "",
            "sdk": ">=0.1, <0.2", "nodes": [], "manifest_hash": "",
            "environment": {"kind": "python", "python": "3.13", "group": "torch"}
        });
        let project = "[project]\nname = \"x\"\ndependencies = []\n";
        let lock = "version = 1\n[[package]]\nname = \"x\"\nversion = \"0\"\nsource = { virtual = \".\" }\n";
        for (file, text) in [
            ("graft-plugin.json", manifest.to_string().as_str()),
            ("pyproject.toml", project),
            ("uv.lock", lock),
        ] {
            std::fs::write(theirs.join(file), text).expect("a file");
        }
        let start = || {
            let config = Config {
                data_dir: dir.join("data"),
                outputs_dir: dir.join("out"),
                plugin_dirs: vec![dir.join("plugins")],
                network_file: Some(dir.join("data/network.toml")),
                ..Config::defaults()
            };
            LocalEngine::start(config, true).expect("an engine")
        };
        let engine = start();
        assert!(engine.needs_env_setup());
        build_older(&engine);
        drop(engine);
        let engine = start();
        assert!(engine.python_is_outdated() && !engine.only_updates_left());
        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Environments of Graft's own packs that were built from older locks are an update; a missing one is not.
    #[test]
    fn older_environments_of_our_packs_are_an_update() {
        let dir = std::env::temp_dir().join(format!("graft-setup-update-{}", std::process::id()));
        let start = || {
            let config = Config {
                data_dir: dir.join("data"),
                outputs_dir: dir.join("out"),
                plugin_dirs: crate::builtin_pack_roots(),
                network_file: Some(dir.join("data/network.toml")),
                ..Config::defaults()
            };
            LocalEngine::start(config, true).expect("an engine")
        };
        let engine = start();
        assert!(engine.needs_env_setup() && !engine.setup_is_update());
        assert!(!engine.python_is_outdated());
        build_older(&engine);
        drop(engine);
        let engine = start();
        assert!(engine.needs_env_setup() && engine.setup_is_update());
        drop(engine);
        std::fs::write(dir.join("data/network.toml"), "offline = true\n").expect("settings");
        assert!(
            !start().setup_is_update() && start().only_updates_left(),
            "not when Graft may not go online"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
