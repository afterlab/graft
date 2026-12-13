//! What Preferences changes on a running engine: the approval settings, the agents switch, the model
//! folders (the registry rescans) and an environment rebuild.

use super::LocalEngine;
use crate::{util::lock, AgentPresence, ApprovalsSection, EngineEvent};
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
        self.models.roots().into_iter().filter(|r| r.path != own).collect()
    }

    /// Replaces the configured model folders (Graft's own folder stays last), rescans them and watches
    /// the new set. The Models dialog and pickers update through `ModelsChanged`.
    pub fn set_model_folders(&self, roots: Vec<ModelRoot>) {
        let own = self.config.models_folder();
        let mut all: Vec<ModelRoot> = roots.into_iter().filter(|r| r.path != own).collect();
        all.push(ModelRoot { path: own, layout: Default::default(), read_only: false });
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
