//! Graft's own Python side (the SDK, the worker, the built-in packs) as this engine finds it. An AppImage uses a copy of it
//! ([`crate::program_folder`]), and a copy can lose files: an older Graft removes those of other versions, whoever uses
//! them. What is gone or broken is put back from the package and loaded again without a question; the open workflows
//! keep every node meanwhile. Only when that is not possible is it a fault to tell, with [`LocalEngine::repair_python`].

use super::LocalEngine;
use crate::{Result, plugins::ReloadOptions, util::other};
use graft_registry::{NodeRegistry, Severity};
use graft_workers::{EnvId, WorkerError};

/// What a Repair that did not help says.
const STILL_MISSING: &str = "Graft's own parts are still missing. Install Graft again: your workflows, models and settings stay as they are";

/// Puts the files back, those with another content too when `changed`. True: some were missing or changed.
pub(super) fn put_back(changed: bool) -> bool {
    #[cfg(target_os = "linux")]
    match crate::program_folder::put_back(changed) {
        Ok(count) => return count > 0,
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {}
        Err(e) => tracing::error!("Graft's own files could not be put back: {e}"),
    }
    let _ = changed;
    false
}

/// Whether a built-in pack of the package is not loaded as it should be.
pub(super) fn broken(registry: &NodeRegistry) -> bool {
    #[cfg(target_os = "linux")]
    if let Some((folder, package)) = crate::program_folder::ours() {
        let here = folder.join("python/plugins");
        // The registry has folders in their plain form.
        let here = graft_types::fs_util::canonicalize(&here).unwrap_or(here);
        let ours = |root: &Option<std::path::PathBuf>| {
            (root.as_deref()).is_some_and(|r| r.starts_with(&here))
        };
        let shipped = graft_registry::plugin_dirs(&package.join("python/plugins")).len();
        let loaded = registry.plugins().filter(|p| ours(&p.root)).count();
        let bad = |d: &graft_registry::PluginDiagnostic| d.severity == Severity::Error;
        return loaded < shipped
            || registry
                .diagnostics()
                .iter()
                .any(|d| bad(d) && ours(&d.root));
    }
    let _ = (registry, Severity::Error);
    false
}

impl LocalEngine {
    /// A worker did not start. True: files of Graft were missing or changed and are back, so it is worth another try.
    pub(super) async fn mend(&self) -> bool {
        let _ops = self.plugin_ops.lock().await;
        let back = tokio::task::spawn_blocking(|| put_back(true)).await;
        if !back.unwrap_or(false) {
            return false;
        }
        // While they were gone the packs may have been dropped.
        self.reread_nodes();
        true
    }

    /// The registry as the plugin folders are now. Called with `plugin_ops` held.
    pub(super) fn reread_nodes(&self) {
        match self.load_registry() {
            Ok(registry) => {
                self.install_registry(registry);
                self.hub.publish(crate::EngineEvent::PluginsChanged);
            }
            Err(e) => tracing::error!("plugins: {e}"),
        }
    }

    /// A worker that does not start has the engine look after Graft's own files and tries once more.
    pub(super) fn mend_workers(&self) {
        let me = self.me.clone();
        self.runtime.set_mender(move || {
            let me = me.clone();
            Box::pin(async move {
                match me.upgrade() {
                    Some(engine) => engine.mend().await,
                    None => false,
                }
            })
        });
    }

    /// Repair, when Python does not start or Graft's own parts are missing: puts them back, reads the plugins again and
    /// starts the worker of `env` as a trial. The error says what is still wrong.
    pub async fn repair_python(&self, env: Option<&str>) -> Result<()> {
        self.mend().await;
        let env = env.map(|e| EnvId(e.to_owned()));
        if let Some(env) = &env {
            self.runtime.workers.stop(env).await;
            self.runtime.workers.enable(env);
        }
        self.reload(ReloadOptions::default()).await?;
        if let Some(why) = self.config.missing_packs() {
            tracing::error!("{why}");
            return Err(other(STILL_MISSING));
        }
        // With other plugins the environment may be another one: the next run finds its own.
        let env = env.filter(|e| self.runtime.workers.envs.info(e).is_some());
        if let Some(env) = env {
            let tried = self.runtime.workers.ensure(&env).await;
            tried.map_err(|e: WorkerError| other(e.to_string()))?;
        }
        Ok(())
    }
}
