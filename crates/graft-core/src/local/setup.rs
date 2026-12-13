//! The first-run Python setup, as the app's setup screen drives it: the plan (sizes, disk check),
//! the setup itself on the engine's runtime, and its progress streams.

use super::LocalEngine;
use graft_workers::{EnvEvent, EnvInfo, EnvState, SetupFailure, SetupPlan, SetupProgress};
use tokio::sync::mpsc::UnboundedReceiver;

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

    /// What the setup would download, sizes measured where the locks have none. Runs on the
    /// engine's runtime, so any executor may await it.
    pub async fn env_setup_plan(&self) -> SetupPlan {
        let envs = self.runtime.workers.envs.clone();
        match self
            .handle
            .spawn(async move { envs.setup_plan(true, None).await })
            .await
        {
            Ok(plan) => plan,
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

    /// Structured per-step progress of every environment build.
    pub fn env_setup_progress(&self) -> UnboundedReceiver<SetupProgress> {
        self.runtime.workers.envs.subscribe_progress()
    }

    /// uv's own output lines and phase changes.
    pub fn env_setup_lines(&self) -> UnboundedReceiver<EnvEvent> {
        self.runtime.workers.envs.subscribe()
    }
}
