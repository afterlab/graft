//! Git plugin installs: resolve a requested version to a commit, ask, fetch into the commit-addressed
//! store, and make it the active one in `plugins.lock` (contract: core-api.md §7a).

use super::LocalEngine;
use crate::{
    ApprovalDecision, ApprovalKind, ApprovalRequest, CoreError, PluginVersions, ResolvePlugin,
    ResolvedPlugin, Result,
    gitsrc::{
        GitSource, lock, store,
        versions::{self, RemoteVersions, Resolution, Resolved},
    },
    plugins::*,
    util::{other, rfc3339_now, short_id},
};
use graft_graph::Origin;
use std::path::{Path, PathBuf};

/// One git plugin to install (from `add_plugin`, an update, or a workflow's `requires.plugins`).
#[derive(Clone, Debug)]
pub(crate) struct GitInstall {
    pub src: GitSource,
    pub version: Option<String>,
    pub commit: Option<String>,
    /// The content hash a workflow records. Whoever wrote the workflow wrote it, so it says nothing about files from the
    /// repository (the commit does); a copy in a bundle must have it.
    pub recorded_hash: Option<String>,
    pub replace: bool,
    pub pin: bool,
}

/// A resolved install, ready to be agreed to and fetched.
#[derive(Clone, Debug)]
pub(crate) struct Planned {
    pub install: GitInstall,
    pub resolution: Resolution,
    /// The copy in a bundle, when the repository cannot be reached.
    pub copy: Option<BundleCopy>,
}

/// The files of a plugin's repository that lie beside a workflow, as a bundle brought them.
#[derive(Clone, Debug)]
pub(crate) struct BundleCopy {
    pub dir: PathBuf,
    /// The name of the bundle: of the folder its workflow is in.
    pub bundle: String,
    pub hash: String,
}

/// Why there is no plan.
#[derive(Debug)]
pub(crate) enum NoPlan {
    /// The repository did not answer: there is no network, or no such repository for this user.
    Unreachable(String),
    Other(String),
}

impl From<String> for NoPlan {
    fn from(why: String) -> Self {
        Self::Other(why)
    }
}

impl std::fmt::Display for NoPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Self::Unreachable(why) | Self::Other(why)) = self;
        f.write_str(why)
    }
}

fn list(src: &GitSource) -> std::result::Result<RemoteVersions, NoPlan> {
    versions::list(&src.url).map_err(NoPlan::Unreachable)
}

impl Planned {
    pub fn summary(&self) -> String {
        format!(
            "{} {} (commit {})",
            self.install.src.install_arg(),
            self.resolution.label(),
            self.resolution.commit
        )
    }
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> std::result::Result<T, String> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| other(e.to_string()))?
        .map_err(other)
}

/// Resolves a version against a remote (blocking: runs git).
fn resolve_blocking(
    data_dir: &Path,
    src: &GitSource,
    remote: &RemoteVersions,
    version: Option<&str>,
) -> std::result::Result<Resolution, String> {
    match versions::resolve(remote, version)? {
        Resolved::Done(r) => Ok(r),
        Resolved::Commit(abbrev) => {
            let commit = if versions::is_full_commit(&abbrev) {
                abbrev.clone()
            } else {
                store::full_commit(data_dir, &src.url, &abbrev)?
            };
            Ok(Resolution {
                requested: version.unwrap_or("latest").to_owned(),
                tag: tag_at(remote, &commit),
                branch: None,
                commit,
            })
        }
    }
}

/// The newest semver tag pointing at `commit`.
fn tag_at(remote: &RemoteVersions, commit: &str) -> Option<String> {
    remote
        .tags
        .iter()
        .find(|t| t.commit == commit && versions::tag_semver(&t.name).is_some())
        .map(|t| t.name.clone())
}

/// Plans one install: what commit, with which tag or branch. A known commit that is in the store
/// already needs no network (an earlier install): the remote is asked only for the tag of
/// a request that does not name one (`latest`, `v1`), and an unreachable remote is no error then.
fn plan_blocking(data_dir: &Path, install: GitInstall) -> std::result::Result<Planned, NoPlan> {
    let version = install.version.clone();
    if let Some(commit) = install
        .commit
        .clone()
        .filter(|c| versions::is_full_commit(c))
    {
        let offline = Resolution {
            requested: version.clone().unwrap_or_else(|| commit.clone()),
            tag: version
                .clone()
                .filter(|v| versions::tag_semver(v).is_some()),
            branch: None,
            commit: commit.clone(),
        };
        let in_store = store::has(data_dir, &install.src, &commit);
        let names_commit = version
            .as_deref()
            .is_none_or(|v| commit.starts_with(&v.to_ascii_lowercase()));
        if in_store && (offline.tag.is_some() || names_commit) {
            return Ok(Planned {
                install,
                resolution: offline,
                copy: None,
            });
        }
        let remote = match list(&install.src) {
            Ok(remote) => remote,
            Err(_) if in_store => {
                return Ok(Planned {
                    install,
                    resolution: offline,
                    copy: None,
                });
            }
            Err(e) => return Err(e),
        };
        let tag = version
            .as_deref()
            .and_then(|v| {
                remote
                    .tags
                    .iter()
                    .find(|t| t.name == v && t.commit == commit)
            })
            .map(|t| t.name.clone())
            .or_else(|| tag_at(&remote, &commit));
        let branch = version
            .as_deref()
            .and_then(|v| {
                remote
                    .branches
                    .iter()
                    .find(|b| b.name == v && b.commit == commit)
            })
            .map(|b| b.name.clone());
        return Ok(Planned {
            install,
            resolution: Resolution {
                tag,
                branch,
                ..offline
            },
            copy: None,
        });
    }
    let remote = list(&install.src)?;
    let mut resolution = resolve_blocking(data_dir, &install.src, &remote, version.as_deref())?;
    if let Some(expected) = install.commit.as_deref()
        && !resolution
            .commit
            .starts_with(&expected.to_ascii_lowercase())
    {
        return Err(format!(
            "{} {} now resolves to commit {}, not the {expected} you agreed to: ask again",
            install.src.install_arg(),
            resolution.requested,
            resolution.commit
        )
        .into());
    }
    if resolution.tag.is_none() && resolution.branch.is_none() {
        resolution.tag = tag_at(&remote, &resolution.commit);
    }
    Ok(Planned {
        install,
        resolution,
        copy: None,
    })
}

fn unsafe_lines(caps: &crate::PluginCapabilities) -> Vec<String> {
    let risky = caps.capabilities.iter().filter(|c| c.risky);
    risky
        .map(|c| format!("{}: {}", c.title, c.detail))
        .collect()
}

impl LocalEngine {
    /// The tags and branches of a plugin's repository.
    pub(crate) async fn plugin_versions_of(&self, source: String) -> Result<PluginVersions> {
        let (src, _) = crate::gitsrc::from_user_input(&source).map_err(other)?;
        let url = src.url.clone();
        let versions = blocking(move || versions::list(&url)).await?;
        Ok(PluginVersions {
            source: src.id(),
            url: src.url,
            versions,
        })
    }

    /// What installing `source@version` would install, without installing anything.
    pub(crate) async fn resolve_plugin_req(&self, req: ResolvePlugin) -> Result<ResolvedPlugin> {
        let (src, at) = crate::gitsrc::from_user_input(&req.source).map_err(other)?;
        let install = GitInstall {
            src,
            version: req.version.or(at),
            commit: None,
            recorded_hash: None,
            replace: false,
            pin: false,
        };
        let planned = self.plan(install).await?;
        let src = &planned.install.src;
        Ok(ResolvedPlugin {
            source: src.id(),
            repo: src.repo_id(),
            subdir: src.subdir.clone(),
            url: src.url.clone(),
            in_store: store::has(&self.config.data_dir, src, &planned.resolution.commit),
            resolution: planned.resolution,
        })
    }

    /// What the plugin at `req.commit` can do. The commit is fetched into the store when needed (inert files).
    pub(crate) async fn plugin_capabilities_of(
        &self,
        req: crate::CapabilityRequest,
    ) -> Result<crate::PluginCapabilities> {
        let (src, _) = crate::gitsrc::from_user_input(&req.source).map_err(other)?;
        let data = self.config.data_dir.clone();
        let commit = req.commit.clone();
        blocking(move || {
            let (dir, _) = store::ensure(&data, &src, &commit)?;
            crate::plugin_caps::scan_plugin(&src.plugin_root(&dir), Some(&commit))
        })
        .await
    }

    pub(crate) async fn plan(&self, install: GitInstall) -> Result<Planned> {
        let plan = self.plan_or_why(install).await?;
        plan.map_err(|why| other(why.to_string()))
    }

    pub(crate) async fn plan_or_why(
        &self,
        install: GitInstall,
    ) -> Result<std::result::Result<Planned, NoPlan>> {
        let data = self.config.data_dir.clone();
        tokio::task::spawn_blocking(move || plan_blocking(&data, install))
            .await
            .map_err(|e| other(e.to_string()))
    }

    /// The plan to use the copy of `install` that a bundle put into `folder`, beside its workflow. None: there is none.
    /// `Err`: there is one that cannot be used.
    pub(crate) async fn plan_copy(
        &self,
        folder: &Path,
        install: GitInstall,
    ) -> Result<Option<Planned>> {
        let (Some(commit), Some(hash)) = (
            (install.commit.clone()).filter(|c| versions::is_full_commit(c)),
            install.recorded_hash.clone(),
        ) else {
            return Ok(None);
        };
        let dir = folder
            .join(super::requires::VENDOR_DIR)
            .join(install.src.named_rel(&commit));
        if !dir.is_dir() {
            return Ok(None);
        }
        let (copy, want) = (dir.clone(), hash.clone());
        blocking(move || match store::content_hash(&copy) {
            Ok(hash) if hash == want => Ok(()),
            Ok(_) => Err(store::OTHER_COPY.to_owned()),
            Err(e) => Err(format!("{}: {e}", copy.display())),
        })
        .await?;
        let requested = install.version.clone().unwrap_or_else(|| commit.clone());
        let bundle = folder.file_name().unwrap_or_default().to_string_lossy();
        Ok(Some(Planned {
            resolution: Resolution {
                tag: Some(requested.clone()).filter(|v| versions::tag_semver(v).is_some()),
                requested,
                branch: None,
                commit,
            },
            copy: Some(BundleCopy {
                dir,
                bundle: bundle.into_owned(),
                hash,
            }),
            install,
        }))
    }

    /// Asks whether the code of a plugin may come out of a bundle, as its repository cannot be reached (`why`). Only the
    /// user's own answer in the app counts, each time: whoever made the bundle wrote the files and their hash.
    pub(crate) async fn consent_to_copy(
        &self,
        origin: &Origin,
        planned: &Planned,
        copy: &BundleCopy,
        why: &str,
    ) -> Result<()> {
        let source = planned.install.src.install_arg();
        let (root, commit) = (
            planned.install.src.plugin_root(&copy.dir),
            planned.resolution.commit.clone(),
        );
        let caps = blocking(move || crate::plugin_caps::scan_plugin(&root, Some(&commit))).await?;
        let summary = format!(
            "{} {}: This code comes from the bundle {}, not from {source}",
            caps.name,
            planned.resolution.label(),
            copy.bundle
        );
        let req = ApprovalRequest {
            id: short_id('a'),
            kind: ApprovalKind::InstallFromBundle {
                name: caps.name.clone(),
                bundle: copy.bundle.clone(),
                source: source.clone(),
            },
            summary,
            details: serde_json::json!({
                "plugins": [{
                    "source": source, "version": planned.resolution.label(), "commit": planned.resolution.commit,
                    "unsafe_capabilities": unsafe_lines(&caps),
                }],
                "why": why,
            }),
            origin: origin.clone(),
        };
        match self.request_approval_with(req, None).await? {
            ApprovalDecision::Approved { .. } => Ok(()),
            ApprovalDecision::Denied { reason } => Err(CoreError::Denied {
                reason: reason.unwrap_or_else(|| "not approved".into()),
            }),
        }
    }

    /// Asks before third-party code is installed. The app and the user's own command line ask the
    /// user themselves (they send the commit they showed); every other request goes through the
    /// approval queue (a headless engine denies it with the command that would install it).
    pub(crate) async fn consent(
        &self,
        origin: &Origin,
        asked: bool,
        plans: &[Planned],
    ) -> Result<()> {
        if asked && matches!(origin, Origin::Ui | Origin::Cli) {
            return Ok(());
        }
        let summary = plans
            .iter()
            .map(Planned::summary)
            .collect::<Vec<_>>()
            .join("; ");
        // Reading the capabilities fetches into the store; a denial removes what was fetched for it.
        let fetched: Vec<_> = plans
            .iter()
            .map(|p| store::entry_dir(&self.config.data_dir, &p.install.src, &p.resolution.commit))
            .filter(|d| !d.is_dir())
            .collect();
        let mut shown = Vec::new();
        for p in plans {
            let caps = self
                .plugin_capabilities_of(crate::CapabilityRequest {
                    source: p.install.src.install_arg(),
                    commit: p.resolution.commit.clone(),
                })
                .await
                .ok();
            shown.push(serde_json::json!({
                "source": p.install.src.install_arg(), "version": p.resolution.label(), "commit": p.resolution.commit,
                "unsafe_capabilities": caps.as_ref().map(unsafe_lines),
            }));
        }
        let details = serde_json::json!({ "plugins": shown });
        let req = ApprovalRequest {
            id: short_id('a'),
            kind: ApprovalKind::InstallPlugin {
                name: summary.clone(),
            },
            summary: summary.clone(),
            details,
            origin: origin.clone(),
        };
        match self.request_approval_with(req, None).await? {
            ApprovalDecision::Approved { .. } => Ok(()),
            ApprovalDecision::Denied { reason } => {
                for dir in fetched.iter().filter(|d| d.is_dir()) {
                    if let Err(e) = store::remove_entry(dir) {
                        tracing::warn!("plugin store {}: {e}", dir.display());
                    }
                }
                let commands = plans
                    .iter()
                    .map(|p| {
                        format!(
                            "graft plugin add {}@{}",
                            install_source(&p.install.src),
                            p.resolution.commit
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                Err(CoreError::Denied {
                    reason: format!(
                        "{} (to install it yourself: {commands}, or Window > Plugins in the app)",
                        reason.unwrap_or_else(|| "not approved".into())
                    ),
                })
            }
        }
    }

    /// Fetches every planned plugin into the store (or takes the agreed copy of a bundle), checks its manifest and makes it active in
    /// `plugins.lock`; then reloads once. Returns the names installed.
    pub(crate) async fn place(
        &self,
        plans: Vec<Planned>,
    ) -> Result<(Vec<String>, crate::ReloadReport)> {
        let _ops = self.plugin_ops.lock().await;
        let data = self.config.data_dir.clone();
        let mut lock_file = lock::read(&data);
        let mut names = Vec::new();
        for planned in plans {
            let (p, data2) = (planned.clone(), data.clone());
            let fresh = planned.copy.is_none()
                && !store::entry_dir(&data, &planned.install.src, &planned.resolution.commit)
                    .is_dir();
            let (dir, hash) = blocking(move || {
                let Some(copy) = &p.copy else {
                    return store::ensure(&data2, &p.install.src, &p.resolution.commit);
                };
                let from = store::EntryOrigin {
                    hash: copy.hash.clone(),
                    address: p.install.src.install_arg(),
                    commit: p.resolution.commit.clone(),
                    bundle: Some(copy.bundle.clone()),
                };
                let dir = store::keep_bundle_copy(&data2, &copy.dir, &from)?;
                Ok((dir, from.hash))
            })
            .await?;
            let root = planned.install.src.plugin_root(&dir);
            let manifest = match super::install::read_plugin(&root, &planned.install.src.id()) {
                Ok(m) => m,
                Err(e) => {
                    // Not a plugin (or not at that folder): a store entry fetched just now goes again.
                    if fresh {
                        let _ = store::remove_entry(&dir);
                    }
                    return Err(e);
                }
            };
            let name = manifest.name.to_string();
            self.check_name_free(&name, &lock_file, planned.install.replace)?;
            let src = &planned.install.src;
            let pinned = planned.install.pin
                || lock_file
                    .plugins
                    .get(&name)
                    .is_some_and(|e| e.pinned && !planned.install.replace);
            lock_file.plugins.insert(
                name.clone(),
                lock::LockEntry {
                    source: src.id(),
                    url: src.recorded_url(),
                    version: planned.resolution.requested.clone(),
                    tag: planned.resolution.tag.clone(),
                    branch: planned.resolution.branch.clone(),
                    commit: planned.resolution.commit.clone(),
                    hash,
                    pinned,
                    installed: rfc3339_now(),
                    bundle: planned.copy.as_ref().map(|c| c.bundle.clone()),
                },
            );
            names.push(name);
        }
        lock::write(&data, &lock_file)?;
        drop(_ops);
        let report = self
            .reload(ReloadOptions {
                regenerate: false,
                ..ReloadOptions::default()
            })
            .await?;
        Ok((names, report))
    }

    /// A git plugin may take a name only Graft's own packs or another install do not use.
    fn check_name_free(
        &self,
        name: &str,
        lock_file: &lock::PluginsLock,
        replace: bool,
    ) -> Result<()> {
        if let Some(existing) = lock_file.plugins.get(name) {
            if replace {
                return Ok(());
            }
            return Err(CoreError::Denied {
                reason: format!(
                    "{name} is already installed ({} {}): `graft plugin update {name}` or `graft plugin pin {name} <version>` changes it",
                    existing.source,
                    existing.label()
                ),
            });
        }
        let reg = self.nodes.get();
        if let Some(p) = reg.plugins().find(|p| p.manifest.name.as_str() == name) {
            let from = p
                .root
                .as_ref()
                .map_or("Graft itself".to_owned(), |r| r.display().to_string());
            return Err(CoreError::Denied {
                reason: format!("a plugin named {name} is already provided by {from}"),
            });
        }
        if self.config.user_plugin_dir().join(name).exists() {
            return Err(CoreError::Denied {
                reason: format!(
                    "{name} is installed as a folder of its own: `graft plugin remove {name}` first"
                ),
            });
        }
        Ok(())
    }

    /// `add_plugin` for a git source.
    pub(crate) async fn add_git_plugin(
        &self,
        req: AddPlugin,
        src: GitSource,
        at: Option<String>,
    ) -> Result<PluginAction> {
        let install = GitInstall {
            src,
            version: req.version.clone().or(at),
            commit: req.commit.clone(),
            recorded_hash: None,
            replace: req.replace,
            pin: req.pin,
        };
        let planned = self.plan(install).await?;
        self.consent(
            &req.origin,
            req.commit.is_some(),
            std::slice::from_ref(&planned),
        )
        .await?;
        let (names, report) = self.place(vec![planned]).await?;
        Ok(PluginAction {
            plugin: names
                .first()
                .and_then(|n| self.plugin_infos().into_iter().find(|p| &p.name == n)),
            report,
            note: None,
        })
    }

    /// `update_plugin` for a store plugin: the newest version its recorded request allows.
    pub(crate) async fn update_git_plugin(
        &self,
        name: &str,
        entry: lock::LockEntry,
    ) -> Result<PluginAction> {
        let target = match crate::plugin_git::update_target(
            entry.pinned,
            entry.branch.as_deref(),
            &entry.version,
        ) {
            Ok(t) => t,
            // Pinned or installed at an exact version: nothing to do, as `graft plugin update` says.
            Err(why) => {
                let note = format!("{name}: not updated: {}", why.replace("<name>", name));
                return Ok(PluginAction {
                    plugin: self.plugin_infos().into_iter().find(|p| p.name == name),
                    report: ReloadReport::default(),
                    note: Some(note),
                });
            }
        };
        let src = entry.git_source().map_err(other)?;
        let planned = self
            .plan(GitInstall {
                src,
                version: Some(target),
                commit: None,
                recorded_hash: None,
                replace: true,
                pin: false,
            })
            .await?;
        // Code out of a bundle gives way to the repository's, at the same commit too.
        if planned.resolution.commit == entry.commit && entry.bundle.is_none() {
            let report = self
                .reload(ReloadOptions {
                    regenerate: false,
                    ..ReloadOptions::default()
                })
                .await?;
            return Ok(PluginAction {
                plugin: self.plugin_infos().into_iter().find(|p| p.name == name),
                report,
                note: None,
            });
        }
        self.consent(&Origin::System, false, std::slice::from_ref(&planned))
            .await?;
        let (_, report) = self.place(vec![planned]).await?;
        Ok(PluginAction {
            plugin: self.plugin_infos().into_iter().find(|p| p.name == name),
            report,
            note: None,
        })
    }

    /// `remove_plugin` for a store plugin: it leaves `plugins.lock`; the store keeps the files
    /// (another workflow may want that commit again).
    pub(crate) async fn remove_git_plugin(&self, name: &str) -> Result<PluginAction> {
        {
            let _ops = self.plugin_ops.lock().await;
            let mut lock_file = lock::read(&self.config.data_dir);
            lock_file.plugins.remove(name);
            lock::write(&self.config.data_dir, &lock_file)?;
        }
        let report = self
            .reload(ReloadOptions {
                regenerate: false,
                ..ReloadOptions::default()
            })
            .await?;
        Ok(PluginAction {
            plugin: None,
            report,
            note: None,
        })
    }

    /// The lock entry of a plugin folder inside the store.
    pub(crate) fn store_entry_of(&self, root: &Path) -> Option<(String, lock::LockEntry)> {
        if !store::holds(&self.config.data_dir, root) {
            return None;
        }
        lock::entry_for_root(&self.config.data_dir, root)
    }
}

pub(crate) fn install_source(src: &GitSource) -> String {
    src.install_arg()
}

/// The install record of a store plugin, as `PluginInfo.source` shows it.
pub(crate) fn lock_source(e: &lock::LockEntry) -> InstallSource {
    InstallSource {
        kind: SourceKind::Git,
        location: e.source.clone(),
        commit: Some(e.commit.clone()),
        installed: e.installed.clone(),
        version: Some(e.version.clone()),
        tag: e.tag.clone(),
        branch: e.branch.clone(),
        url: e.url.clone(),
        hash: Some(e.hash.clone()),
        pinned: e.pinned,
        store: true,
        bundle: e.bundle.clone(),
    }
}

#[cfg(test)]
#[path = "plugin_code_tests.rs"]
mod tests;
