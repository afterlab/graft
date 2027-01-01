//! Listing and reloading plugins (`EngineApi::list_plugins`, `reload_plugins`).

use super::LocalEngine;
use crate::{
    EngineEvent, Result,
    plugins::*,
    util::{io_err, other},
};
use graft_registry::{NodeRegistry, Severity, cached_manifest_path, read_plugin_manifest};
use graft_workers::{EnvId, EnvInfo, EnvState};
use std::{collections::BTreeMap, path::Path, time::Duration};

pub(super) const SOURCE_FILE: &str = ".graft-source.json";

/// How long a manifest rebuild may take (importing the plugin's dependencies is the slow part).
const REGENERATE_TIMEOUT: Duration = Duration::from_secs(180);

/// The install record of a plugin folder: inside it, or (a linked folder is the developer's own) next to it.
pub(super) fn read_source(root: &Path) -> Option<InstallSource> {
    let beside = || {
        Some(root.parent()?.join(format!(
            ".{}.source.json",
            root.file_name()?.to_string_lossy()
        )))
    };
    let read = |p: &Path| serde_json::from_slice(&std::fs::read(p).ok()?).ok();
    read(&root.join(SOURCE_FILE)).or_else(|| read(&beside()?))
}

fn state_name(state: &EnvState) -> String {
    format!("{state:?}")
        .split([' ', '{'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn env_info(env: &EnvInfo) -> PluginEnvInfo {
    let message = match &env.state {
        EnvState::Failed { message } => Some(message.clone()),
        _ => None,
    };
    PluginEnvInfo {
        id: env.id.0.clone(),
        state: state_name(&env.state),
        group: env.group.clone(),
        python: env.python_version.clone(),
        message,
    }
}

impl LocalEngine {
    fn origin_of(&self, root: Option<&Path>) -> PluginOrigin {
        match root {
            None => PluginOrigin::Builtin,
            Some(r) if r.starts_with(self.config.user_plugin_dir()) => PluginOrigin::User,
            Some(_) => PluginOrigin::Pack,
        }
    }

    /// The install record of a plugin folder: its own record, else its `plugins.lock` entry.
    pub(crate) fn source_for(&self, root: Option<&Path>) -> Option<InstallSource> {
        let root = root?;
        read_source(root).or_else(|| {
            self.store_entry_of(root)
                .map(|(_, e)| super::gitplug::lock_source(&e))
        })
    }

    /// Everything the registry found, one entry per plugin folder (plugins in use, disabled ones and
    /// folders whose manifest cannot be read).
    pub fn plugin_infos(&self) -> Vec<PluginInfo> {
        let reg = self.nodes.get();
        let envs = self.runtime.workers.envs.clone();
        let issues_of = |name: Option<&str>, root: Option<&Path>| -> Vec<PluginIssue> {
            reg.diagnostics()
                .iter()
                .filter(|d| match (name, d.plugin.as_ref()) {
                    (Some(n), Some(p)) => {
                        p.as_str() == n
                            && (root.is_none() || d.root.as_deref() == root || d.root.is_none())
                    }
                    _ => {
                        name.is_none()
                            && d.plugin.is_none()
                            && d.root.is_some()
                            && d.root.as_deref() == root
                    }
                })
                .map(|d| PluginIssue {
                    severity: d.severity,
                    plugin: d.plugin.as_ref().map(|p| p.to_string()),
                    root: d.root.clone(),
                    message: d.message.clone(),
                })
                .collect()
        };
        let mut out = Vec::new();
        for p in reg.plugins() {
            let m = &p.manifest;
            let root = p.root.clone();
            let nodes = reg
                .latest_nodes()
                .filter(|(plugin, _)| **plugin == m.name)
                .count();
            out.push(PluginInfo {
                name: m.name.to_string(),
                version: m.version.to_string(),
                title: m.title.clone(),
                origin: self.origin_of(root.as_deref()),
                source: self.source_for(root.as_deref()),
                environment: envs
                    .env_of(m.name.as_str())
                    .and_then(|id| envs.info(&id))
                    .map(|e| env_info(&e)),
                issues: issues_of(Some(m.name.as_str()), root.as_deref()),
                root,
                nodes,
                active: true,
            });
        }
        for d in reg.disabled() {
            out.push(PluginInfo {
                name: d.name.to_string(),
                version: d.version.to_string(),
                title: String::new(),
                origin: self.origin_of(d.root.as_deref()),
                source: self.source_for(d.root.as_deref()),
                environment: None,
                issues: issues_of(Some(d.name.as_str()), d.root.as_deref()),
                root: d.root.clone(),
                nodes: 0,
                active: false,
            });
        }
        // Folders with a manifest that cannot be read have no plugin name at all.
        let mut seen: Vec<&Path> = Vec::new();
        for d in reg.diagnostics().iter().filter(|d| d.plugin.is_none()) {
            let Some(root) = d.root.as_deref() else {
                continue;
            };
            if seen.contains(&root) {
                continue;
            }
            seen.push(root);
            out.push(PluginInfo {
                name: root
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                version: String::new(),
                title: String::new(),
                origin: self.origin_of(Some(root)),
                source: read_source(root),
                environment: None,
                issues: issues_of(None, Some(root)),
                root: Some(root.to_path_buf()),
                nodes: 0,
                active: false,
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub(super) fn load_registry(&self) -> Result<NodeRegistry> {
        super::load_nodes(&self.config)
    }

    /// Makes `registry` the one in use and re-plans the Python environments.
    pub(super) fn install_registry(&self, registry: NodeRegistry) {
        self.nodes.replace(registry);
        self.runtime.plan_environments();
        self.use_plugin_models();
    }

    /// Tells the model registry what the plugins in use say about models.
    pub(super) fn use_plugin_models(&self) {
        let registry = self.nodes.get();
        let rules = registry.model_rules();
        let declared = registry.declared_models();
        // A plugin's model detection rules (or declared models) changed: detect the model files again.
        let rules_changed = self.models.set_plugin_rules(rules);
        if self.models.set_declared(declared) | rules_changed {
            self.spawn_model_scan();
        }
    }

    fn plugin_envs(&self, reg: &NodeRegistry) -> BTreeMap<String, String> {
        let envs = &self.runtime.workers.envs;
        reg.plugins()
            .filter_map(|p| {
                Some((
                    p.manifest.name.to_string(),
                    envs.env_of(p.manifest.name.as_str())?.0,
                ))
            })
            .collect()
    }

    /// Re-reads every plugin folder. Manifests whose code changed are rebuilt first (in the plugin's own
    /// environment), then the registry is replaced, and the workers of changed plugins are stopped so
    /// the next run starts them on the new code.
    pub async fn reload(&self, opts: ReloadOptions) -> Result<ReloadReport> {
        let _guard = self.plugin_ops.lock().await;
        let before = self.nodes.get();
        let before_envs = self.plugin_envs(&before);
        let mut report = ReloadReport::default();

        self.install_registry(self.load_registry()?);
        if opts.regenerate {
            report.regenerated = self
                .regenerate_manifests(&opts.plugins, &mut report.issues)
                .await;
            if !report.regenerated.is_empty() {
                self.install_registry(self.load_registry()?);
            }
        }
        let after = self.nodes.get();
        let after_envs = self.plugin_envs(&after);

        let mut stop: Vec<EnvId> = Vec::new();
        let names: std::collections::BTreeSet<String> = before
            .plugins()
            .chain(after.plugins())
            .map(|p| p.manifest.name.to_string())
            .collect();
        for name in names {
            let plugin = |reg: &NodeRegistry| {
                reg.plugins()
                    .find(|p| p.manifest.name.as_str() == name)
                    .map(|p| (p.manifest.version.to_string(), p.impl_hash.clone()))
            };
            let (old, new) = (plugin(&before), plugin(&after));
            let change = match (&old, &new) {
                (None, Some(_)) => ChangeKind::Added,
                (Some(_), None) => ChangeKind::Removed,
                (Some(a), Some(b)) if a.1 != b.1 => ChangeKind::Updated,
                _ => ChangeKind::Unchanged,
            };
            // Also when only another plugin changed: that can give a plugin another environment, and the worker of the
            // one it left would keep its memory for nothing.
            let (env, env_now) = (before_envs.get(&name), after_envs.get(&name));
            if change != ChangeKind::Unchanged || env != env_now {
                stop.extend(env.into_iter().chain(env_now).map(|e| EnvId(e.clone())));
            }
            report.changes.push(PluginChange {
                plugin: name,
                change,
                before: old.map(|o| o.0),
                after: new.map(|n| n.0),
            });
        }
        stop.sort();
        stop.dedup();
        report.restarted_workers = self.stop_workers(stop, &mut report.issues).await;

        report.nodes = after.latest_nodes().count();
        for d in after
            .diagnostics()
            .iter()
            .filter(|d| d.severity >= Severity::Warning)
        {
            report.issues.push(PluginIssue {
                severity: d.severity,
                plugin: d.plugin.as_ref().map(|p| p.to_string()),
                root: d.root.clone(),
                message: d.message.clone(),
            });
        }
        for d in after.disabled() {
            report.issues.push(PluginIssue {
                severity: Severity::Error,
                plugin: Some(d.name.to_string()),
                root: d.root.clone(),
                message: format!("disabled: {}", d.reason),
            });
        }
        self.hub.publish(EngineEvent::PluginsChanged);
        Ok(report)
    }

    /// Stops the workers of `envs` that are running; none while a job runs (stopping would kill it).
    pub(super) async fn stop_workers(
        &self,
        envs: Vec<EnvId>,
        issues: &mut Vec<PluginIssue>,
    ) -> Vec<String> {
        let pool = &self.runtime.workers;
        let live: Vec<EnvId> = pool
            .workers()
            .into_iter()
            .map(|w| w.env)
            .filter(|e| envs.contains(e))
            .collect();
        if live.is_empty() {
            return Vec::new();
        }
        let busy = self.runtime.jobs().iter().any(|j| {
            matches!(
                j.status,
                graft_engine::JobStatus::Running | graft_engine::JobStatus::Compiling
            )
        });
        if busy {
            issues.push(PluginIssue {
                severity: Severity::Warning,
                plugin: None,
                root: None,
                message: "a job is running: the workers of changed plugins keep their old code until they restart; reload again when it ends".into(),
            });
            return Vec::new();
        }
        for env in &live {
            pool.stop(env).await;
        }
        live.into_iter().map(|e| e.0).collect()
    }

    /// Rebuilds the manifest of every plugin (or of the named ones) whose manifest does not describe its
    /// code any more, by running the SDK in the plugin's environment. Returns the plugins rebuilt.
    async fn regenerate_manifests(
        &self,
        only: &[String],
        issues: &mut Vec<PluginIssue>,
    ) -> Vec<String> {
        let reg = self.nodes.get();
        let envs = self.runtime.workers.envs.clone();
        let mut done = Vec::new();
        for p in reg.plugins() {
            let (Some(root), name) = (p.root.clone(), p.manifest.name.to_string()) else {
                continue;
            };
            let named = only.contains(&name);
            if !only.is_empty() && !named {
                continue;
            }
            let Some(env) = envs.env_of(&name) else {
                continue;
            };
            let cache = self.config.manifest_cache_dir();
            let stale = match read_plugin_manifest(&root, Some(&cache)) {
                Ok(m) => !m.current,
                Err(_) => continue,
            };
            // The store is immutable: a git plugin ships the manifest its author built.
            if root.starts_with(crate::gitsrc::store::store_root(&self.config.data_dir)) {
                if stale {
                    issues.push(PluginIssue { severity: Severity::Warning, plugin: Some(name.clone()), root: Some(root.clone()), message: "its committed manifest does not match its code; ask its author to rebuild and commit graft-plugin.json".into() });
                }
                continue;
            }
            if !stale && !named {
                continue;
            }
            let fail = |severity, message: String| PluginIssue {
                severity,
                plugin: Some(name.clone()),
                root: Some(root.clone()),
                message,
            };
            let info = match envs.ensure(&env).await {
                Ok(info) => info,
                Err(e) => {
                    issues.push(fail(Severity::Warning, format!("its manifest is out of date but its environment is not usable ({e}); run `graft env sync {name}` and reload again")));
                    continue;
                }
            };
            // Built-in packs (a checkout or an install) and configured plugin folders are not ours to
            // change: their rebuilt manifest goes to the data folder, and the registry loads it from there.
            let out = (!self.config.manifest_writable_in_place(&root))
                .then(|| cached_manifest_path(&cache, &root));
            match build_manifest(&info.python, &root, out.as_deref()).await {
                Ok(line) => {
                    tracing::info!("plugin {name}: {line}");
                    done.push(name);
                }
                Err(e) => issues.push(fail(
                    Severity::Error,
                    format!("cannot rebuild the manifest: {e}"),
                )),
            }
        }
        done
    }
}

/// `python -m graft build-manifest <root> [--out <file>]` with the plugin environment's interpreter.
async fn build_manifest(python: &Path, root: &Path, out: Option<&Path>) -> Result<String> {
    let mut cmd = tokio::process::Command::new(python);
    cmd.args(["-m", "graft", "build-manifest"]).arg(root);
    if let Some(file) = out {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir).map_err(|e| io_err(dir.display(), e))?;
        }
        cmd.arg("--out").arg(file);
    }
    // UTF-8 mode, as the workers have: the SDK prints the manifest's path, which on Windows lies under
    // the user's folder; a name outside the ANSI code page (cp1252) would make that print fail.
    cmd.env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONUTF8", "1")
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    // Windows: python.exe is a console program; started from the windowed app it would open a console.
    graft_types::process::hide_console(cmd.as_std_mut());
    let out = tokio::time::timeout(REGENERATE_TIMEOUT, cmd.output())
        .await
        .map_err(|_| other("timed out"))?
        .map_err(|e| io_err(python.display(), e))?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned());
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let tail: Vec<&str> = stderr.lines().rev().take(6).collect();
    Err(other(
        tail.into_iter().rev().collect::<Vec<_>>().join(" | "),
    ))
}

#[cfg(test)]
#[path = "plugins_tests.rs"]
mod tests;
