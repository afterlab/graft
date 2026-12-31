//! What Preferences changes on a running engine: the approval settings, the agents switch, the media
//! programs, the previews, the mirrors and an environment rebuild (`folders` has the folders).

use super::LocalEngine;
use crate::config::{CacheSection, PreviewSection, WorkersSection};
use crate::sources::NetworkSettings;
use crate::{AgentPresence, ApprovalsSection, MediaSection, util::lock};
use graft_workers::{Keep, OldEnv};
use std::sync::Arc;

impl LocalEngine {
    /// Ask or Allow per kind (Preferences > Agents and Approvals); every later request follows it.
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
        Self::set_asset_tools(self.asset_library(), media);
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
        self.set_live_env(&MediaSection::VARS, env);
    }

    fn set_live_env(&self, names: &[&str], vars: Vec<(String, String)>) {
        let mut live = lock(&self.runtime.workers.config.live_env);
        crate::config::replace_vars(&mut live, names, vars);
    }

    /// The step previews of every task that starts from now on.
    pub fn set_preview(&self, preview: &PreviewSection) {
        *lock(&self.runtime.workers.config.preview) = preview.spec();
    }

    /// The mirrors and the offline switch for Python: uv gets them at its next run, workers at their next
    /// start. A variable the user set outside Graft wins.
    pub fn set_network(&self, net: &NetworkSettings) {
        let free = |vars: Vec<(&str, String)>| -> Vec<(String, String)> {
            vars.into_iter()
                .filter(|(k, _)| std::env::var_os(k).is_none())
                .map(|(k, v)| (k.to_owned(), v))
                .collect()
        };
        self.set_live_env(&["HF_ENDPOINT"], free(net.worker_env()));
        self.runtime.workers.envs.set_network(free(net.uv_env()));
    }

    /// Whether a worker runs (with the settings it started with).
    pub fn workers_running(&self) -> bool {
        !self.runtime.workers.live_envs().is_empty()
    }

    /// Stops the running workers, so the next run starts them with the settings of now. Refused while a
    /// job runs.
    pub async fn restart_workers(&self) -> Result<(), String> {
        let mut issues = Vec::new();
        self.stop_workers(self.runtime.workers.live_envs(), &mut issues)
            .await;
        match issues.is_empty() {
            true => Ok(()),
            false => Err("A run is going: restart the workers when it is done.".into()),
        }
    }

    /// The attention backend and torch.compile mode every worker started from now on gets (`GRAFT_ATTENTION`
    /// / `GRAFT_COMPILE`); a running worker keeps what it started with.
    pub fn set_worker_env(&self, workers: &crate::config::WorkersSection) {
        self.set_live_env(&crate::config::WorkersSection::VARS, workers.worker_env());
    }

    /// How models use the card, and what models and results may take of the memory. The limits of the results hold at
    /// once; a running worker keeps the rest until it starts again.
    pub fn set_memory(&self, workers: &WorkersSection, cache: &CacheSection) {
        let ram = graft_engine::limits::machine_ram();
        workers.apply_memory(cache, ram, &mut lock(&self.runtime.workers.config.settings));
        self.runtime.set_result_limits(cache.result_limits(ram));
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

    /// The environments that nothing uses any more, with their sizes: those of an earlier Graft or of another set of
    /// plugins. One whose plugin is only turned off is not among them.
    pub async fn old_environments(&self) -> crate::Result<Vec<OldEnv>> {
        let (envs, keep) = (self.runtime.workers.envs.clone(), self.keep_environments());
        tokio::task::spawn_blocking(move || envs.old(&keep))
            .await
            .map_err(|e| crate::util::other(e.to_string()))
    }

    /// Removes the old environments `ids` (the user agreed) and gives back those that were still unused.
    pub async fn remove_old_environments(&self, ids: Vec<String>) -> crate::Result<Vec<OldEnv>> {
        let _ops = self.plugin_ops.lock().await;
        let (envs, keep) = (self.runtime.workers.envs.clone(), self.keep_environments());
        tokio::task::spawn_blocking(move || envs.remove_old(&ids, &keep))
            .await
            .map_err(|e| crate::util::other(e.to_string()))?
            .map_err(|e| crate::util::io_err("old Python environments", e))
    }

    fn keep_environments(&self) -> Keep {
        let workers = &self.runtime.workers;
        let off = self.registry();
        let off = off.disabled().iter().map(|d| d.name.to_string());
        let unfit = workers.envs.turned_off().into_iter().map(|(name, _)| name);
        Keep {
            plugins: off.chain(unfit).collect(),
            running: workers.live_envs().into_iter().collect(),
        }
    }
}
