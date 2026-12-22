//! The first-run Python setup, as the app's setup screen drives it: the plan (sizes, disk check),
//! the setup itself on the engine's runtime, and its progress streams.

use super::LocalEngine;
use graft_workers::{EnvEvent, EnvId, EnvInfo, EnvState, SetupFailure, SetupPlan, SetupProgress};
use tokio::sync::mpsc::UnboundedReceiver;

/// The plugin whose environment the assistant's model runs in.
const CORE_PACK: &str = "graft.core";

impl LocalEngine {
    /// Some Python environment is missing, outdated or failed: the setup screen has work to show.
    pub fn needs_env_setup(&self) -> bool {
        self.environments().iter().any(|e| {
            e.kind == graft_types::WorkerKind::Python
                && matches!(
                    e.state,
                    EnvState::Missing | EnvState::Outdated | EnvState::Failed { .. }
                )
        })
    }

    /// What the setup would download, sizes measured where the locks have none (estimated while
    /// Graft works offline). Runs on the engine's runtime, so any executor may await it.
    pub async fn env_setup_plan(&self) -> SetupPlan {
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
            .spawn(async move { envs.setup_plan(probe, None).await })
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
        let envs = self.runtime.workers.envs.clone();
        self.handle.spawn(async move { envs.setup(None).await })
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
        self.handle
            .spawn(async move { envs.setup(Some(&only)).await })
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
