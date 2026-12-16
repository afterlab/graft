//! What Preferences changes on a running engine: the approval settings, the agents switch, the media
//! programs and an environment rebuild (`folders` has the folders).

use super::LocalEngine;
use crate::{AgentPresence, ApprovalsSection, MediaSection, util::lock};
use std::sync::Arc;

impl LocalEngine {
    /// Ask or Allow per kind (Preferences > Approvals); every later request follows it.
    pub fn approval_policy(&self) -> ApprovalsSection {
        *lock(&self.policy)
    }

    pub fn set_approval_policy(&self, policy: ApprovalsSection) {
        *lock(&self.policy) = policy;
    }

    /// The agents attached over MCP and the switch that lets them attach (the IPC server shares it).
    pub fn agents(&self) -> Arc<AgentPresence> {
        self.agents.clone()
    }

    /// The ffmpeg and ffprobe the media nodes use: every worker started from now on gets them as
    /// `GRAFT_FFMPEG` / `GRAFT_FFPROBE` (a running worker keeps what it started with).
    pub fn set_media(&self, media: &MediaSection) {
        let env = media.worker_env(|var| std::env::var_os(var));
        tracing::info!(
            "media programs for new workers: {}",
            if env.is_empty() {
                "found on PATH".to_owned()
            } else {
                env.iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        let mut live = lock(&self.runtime.workers.config.live_env);
        let kept: Vec<_> = live
            .iter()
            .filter(|(k, _)| crate::config::WORKER_SETTING_VARS.contains(&k.as_str()))
            .cloned()
            .collect();
        *live = env;
        live.extend(kept);
    }

    /// The attention backend and torch.compile mode every worker started from now on gets (`GRAFT_ATTENTION`
    /// / `GRAFT_COMPILE`); a running worker keeps what it started with.
    pub fn set_worker_env(&self, workers: &crate::config::WorkersSection) {
        let mut live = lock(&self.runtime.workers.config.live_env);
        live.retain(|(k, _)| !crate::config::WORKER_SETTING_VARS.contains(&k.as_str()));
        live.extend(workers.worker_env());
    }

    /// Stops the environment's worker and forgets its build, so the setup screen builds it again.
    pub async fn reset_environment(&self, env: &str) -> crate::Result<()> {
        let id = graft_workers::EnvId(env.to_owned());
        self.runtime.workers.stop(&id).await;
        let envs = self.runtime.workers.envs.clone();
        tokio::task::spawn_blocking(move || envs.reset(&id))
            .await
            .map_err(|e| crate::util::other(e.to_string()))?
            .map_err(|e| crate::util::io_err(format!("environment {env}"), e))
    }
}
