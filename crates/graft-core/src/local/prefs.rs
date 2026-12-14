//! What Preferences changes on a running engine: the approval settings, the agents switch, the model
//! folders (the registry rescans), the media programs and an environment rebuild.

use super::LocalEngine;
use crate::{AgentPresence, ApprovalsSection, EngineEvent, MediaSection, util::lock};
use graft_registry::ModelRoot;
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

    /// The model folders the user configured, without Graft's own (downloads) folder.
    pub fn model_folders(&self) -> Vec<ModelRoot> {
        let own = self.config.models_folder();
        self.models
            .roots()
            .into_iter()
            .filter(|r| r.path != own)
            .collect()
    }

    /// Replaces the configured model folders (Graft's own folder stays last), rescans them and watches
    /// the new set. The Models dialog and pickers update through `ModelsChanged`.
    pub fn set_model_folders(&self, roots: Vec<ModelRoot>) {
        let own = self.config.models_folder();
        let mut all: Vec<ModelRoot> = roots.into_iter().filter(|r| r.path != own).collect();
        all.push(ModelRoot {
            path: own,
            layout: Default::default(),
            read_only: false,
        });
        self.models.set_roots(all);
        self.watch_models();
        let (models, hub) = (self.models.clone(), self.hub.clone());
        self.handle.spawn_blocking(move || match models.scan() {
            Ok(_) => {
                drop(models.start_hashing(2, |_| {}));
                hub.publish(EngineEvent::ModelsChanged);
            }
            Err(e) => tracing::warn!("model scan: {e}"),
        });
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
