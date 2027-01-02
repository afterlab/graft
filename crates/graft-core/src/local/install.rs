//! Installing, updating and removing plugins in the user's plugin folder.
//!
//! A plugin is installed as `<data>/plugins/<plugin name>/`. A git source is cloned there (update pulls
//! it), a plain folder is copied (update copies it again), a link points at the developer's own folder.
//! What was installed from where is recorded in `.graft-source.json` inside the folder. The plugin's
//! Python environment is not built here: it is built through the usual approval at the first run, or by
//! `graft env sync`.

use super::{
    LocalEngine,
    plugins::{SOURCE_FILE, read_source},
};
use crate::{
    CoreError, Result,
    plugins::*,
    util::{io_err, other, rfc3339_now, short_id, write_atomic},
};
use graft_registry::{is_plugin_name, read_manifest};
use graft_types::PluginManifest;
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// Folders never copied from a plugin folder (version control, caches, environments, build output).
const SKIP: &[&str] = &[
    ".git",
    "__pycache__",
    ".venv",
    "node_modules",
    "target",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
];

fn looks_like_url(s: &str) -> bool {
    s.contains("://") || s.starts_with("git@") || (s.ends_with(".git") && !Path::new(s).exists())
}

fn git(args: &[&str], cwd: Option<&Path>) -> Result<String> {
    let mut cmd = Command::new("git");
    // The files exactly as committed: Git for Windows converts line endings by default
    // (core.autocrlf=true), and a `.py` file with CRLF no longer matches the committed manifest's
    // code_hash, so each add rebuilt it. The plugin store clones the same way (gitsrc/store.rs).
    cmd.args(["-c", "core.autocrlf=false", "-c", "core.eol=lf"])
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .stdin(Stdio::null());
    // Windows: no console window over the app for each git call.
    graft_types::process::hide_console(&mut cmd);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let out = cmd
        .output()
        .map_err(|e| other(format!("cannot run git: {e}")))?;
    if out.status.success() {
        return Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned());
    }
    let err = String::from_utf8_lossy(&out.stderr);
    Err(other(format!(
        "git {}: {}",
        args.first().copied().unwrap_or_default(),
        err.lines()
            .rfind(|l| !l.trim().is_empty())
            .unwrap_or("failed")
    )))
}

fn head_commit(dir: &Path) -> Option<String> {
    git(&["rev-parse", "HEAD"], Some(dir)).ok()
}

fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        let (src, dst) = (entry.path(), to.join(&name));
        let ty = entry.file_type()?;
        if ty.is_dir() {
            if !SKIP.contains(&name.to_string_lossy().as_ref()) {
                copy_tree(&src, &dst)?;
            }
        } else if ty.is_file() && !name.to_string_lossy().ends_with(".pyc") {
            std::fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

/// A plugin folder ready to be moved into place.
struct Fetched {
    dir: PathBuf,
    manifest: PluginManifest,
    source: InstallSource,
}

pub(crate) fn read_plugin(dir: &Path, what: &str) -> Result<PluginManifest> {
    if !dir.join(graft_registry::MANIFEST_FILE).is_file() {
        return Err(other(format!(
            "{what} has no {}: a plugin folder needs one (`python -m graft build-manifest <folder>` writes it; commit it)",
            graft_registry::MANIFEST_FILE
        )));
    }
    let manifest =
        read_manifest(dir).map_err(|e| other(format!("{what}: cannot read the manifest: {e}")))?;
    if !is_plugin_name(manifest.name.as_str()) {
        return Err(other(format!(
            "{what}: {:?} is not a dotted lower-case plugin name",
            manifest.name.as_str()
        )));
    }
    Ok(manifest)
}

/// Gets the plugin into a staging folder under `stage_root` (same filesystem as the final place).
fn fetch(req: &AddPlugin, stage_root: &Path) -> Result<Fetched> {
    std::fs::create_dir_all(stage_root).map_err(|e| io_err(stage_root.display(), e))?;
    let stage = stage_root.join(format!(".staging-{}", short_id('s')));
    let local = Path::new(&req.source);
    let (kind, location) = if looks_like_url(&req.source) {
        (SourceKind::Git, req.source.clone())
    } else if local.is_dir() {
        let abs = std::path::absolute(local).map_err(|e| io_err(local.display(), e))?;
        let location = abs.to_string_lossy().into_owned();
        if req.link {
            (SourceKind::Link, location)
        } else if abs.join(".git").exists() {
            (SourceKind::Git, location)
        } else {
            (SourceKind::Path, location)
        }
    } else {
        return Err(other(format!(
            "{:?} is neither a git URL nor an existing folder",
            req.source
        )));
    };
    let cleanup = |e: CoreError| {
        let _ = std::fs::remove_dir_all(&stage);
        e
    };
    match kind {
        SourceKind::Git => {
            let depth: &[&str] = if looks_like_url(&location) {
                &["--depth", "1"]
            } else {
                &[]
            };
            let stage_text = stage.to_string_lossy().into_owned();
            let mut args = vec!["clone", "--quiet"];
            args.extend(depth);
            args.extend([location.as_str(), stage_text.as_str()]);
            git(&args, None).map_err(cleanup)?;
        }
        SourceKind::Path => {
            copy_tree(Path::new(&location), &stage).map_err(|e| cleanup(io_err(&location, e)))?
        }
        SourceKind::Link => {
            std::fs::create_dir_all(&stage).map_err(|e| io_err(stage.display(), e))?;
        }
    }
    let probe = if kind == SourceKind::Link {
        Path::new(&location)
    } else {
        stage.as_path()
    };
    let manifest = read_plugin(probe, &req.source).map_err(cleanup)?;
    let commit = (kind == SourceKind::Git)
        .then(|| head_commit(&stage))
        .flatten();
    let source = InstallSource {
        kind,
        location,
        commit,
        installed: rfc3339_now(),
        version: None,
        tag: None,
        branch: None,
        url: None,
        hash: None,
        pinned: false,
        store: false,
        bundle: None,
    };
    Ok(Fetched {
        dir: stage,
        manifest,
        source,
    })
}

fn write_source(dir: &Path, source: &InstallSource) -> Result<()> {
    let text = serde_json::to_vec_pretty(source).map_err(|e| other(e.to_string()))?;
    write_atomic(&dir.join(SOURCE_FILE), &text).map_err(|e| io_err(dir.display(), e))
}

impl LocalEngine {
    fn installed_root(&self, name: &str) -> Result<PathBuf> {
        let info = self
            .plugin_infos()
            .into_iter()
            .find(|p| p.name == name)
            .ok_or_else(|| other(format!("no plugin named {name:?}")))?;
        match (info.origin, info.root) {
            (PluginOrigin::User, Some(root)) => Ok(root),
            (PluginOrigin::User, None) => Err(other(format!("plugin {name} has no folder"))),
            (PluginOrigin::Builtin, _) => Err(CoreError::Denied {
                reason: format!("{name} is built into Graft"),
            }),
            (PluginOrigin::Pack, _) => Err(CoreError::Denied {
                reason: format!(
                    "{name} comes from a plugin folder that is not Graft's own install folder (`graft plugin add`): change or remove it there"
                ),
            }),
        }
    }

    fn info_of(&self, name: &str) -> Option<PluginInfo> {
        self.plugin_infos()
            .into_iter()
            .find(|p| p.name == name && p.active)
            .or_else(|| self.plugin_infos().into_iter().find(|p| p.name == name))
    }

    pub(crate) async fn add_plugin_from(&self, req: AddPlugin) -> Result<PluginAction> {
        // Git sources (paths, URLs, local repositories) go to the commit-addressed store; plain
        // folders are copied and links point at the developer's folder, as before.
        // `/repo//plugins/x` names a folder of a local repository: a git source, not a folder copy.
        let plain_folder =
            Path::new(&req.source).is_dir() && crate::gitsrc::local_repo(&req.source).is_none();
        if !plain_folder && !req.link {
            let (src, at) = crate::gitsrc::from_user_input(&req.source).map_err(other)?;
            return self.add_git_plugin(req, src, at).await;
        }
        let user_dir = self.config.user_plugin_dir();
        let fetched = {
            let (req, user_dir) = (req.clone(), user_dir.clone());
            tokio::task::spawn_blocking(move || fetch(&req, &user_dir))
                .await
                .map_err(|e| other(e.to_string()))??
        };
        let name = fetched.manifest.name.to_string();
        let target = user_dir.join(&name);
        let refuse = |why: String| {
            let _ = std::fs::remove_dir_all(&fetched.dir);
            Err(CoreError::Denied { reason: why })
        };
        if target.exists() || target.symlink_metadata().is_ok() {
            return refuse(format!(
                "{name} is already installed: `graft plugin update {name}` refreshes it, `graft plugin remove {name}` removes it"
            ));
        }
        if let Some(other_plugin) = self.nodes.get().plugin(&fetched.manifest.name)
            && other_plugin.root.as_deref() != Some(target.as_path())
        {
            let from = other_plugin
                .root
                .as_ref()
                .map_or("Graft itself".to_owned(), |r| r.display().to_string());
            return refuse(format!(
                "a plugin named {name} is already provided by {from}"
            ));
        }
        let placed = if fetched.source.kind == SourceKind::Link {
            let _ = std::fs::remove_dir_all(&fetched.dir);
            link_dir(Path::new(&fetched.source.location), &target)
        } else {
            write_source(&fetched.dir, &fetched.source)?;
            // Retried on Windows: a folder cannot be renamed while a scanner reads a file just copied into it.
            graft_types::fs_util::rename(&fetched.dir, &target)
        };
        placed.map_err(|e| io_err(target.display(), e))?;
        if fetched.source.kind == SourceKind::Link {
            // Linked folders keep their record next to them, not inside the developer's folder.
            let record = user_dir.join(format!(".{name}.source.json"));
            if let Err(e) = write_atomic(
                &record,
                &serde_json::to_vec_pretty(&fetched.source).unwrap_or_default(),
            ) {
                tracing::warn!(
                    "{}: {e}; update and remove will not know where {name} came from",
                    record.display()
                );
            }
        }
        let report = self.reload(ReloadOptions::default()).await?;
        Ok(PluginAction {
            plugin: self.info_of(&name),
            report,
            note: None,
        })
    }

    pub(crate) async fn update_plugin_named(&self, name: String) -> Result<PluginAction> {
        let root = self.installed_root(&name)?;
        if let Some((_, entry)) = self.store_entry_of(&root) {
            return self.update_git_plugin(&name, entry).await;
        }
        let source = read_source(&root)
            .or_else(|| linked_source(&self.config.user_plugin_dir(), &name))
            .ok_or_else(|| {
                other(format!(
                    "{name} has no install record; remove it and add it again"
                ))
            })?;
        // Windows: a folder cannot be renamed while the plugin's worker holds a file in it open (a `.pyd`,
        // a memory-mapped weights file), for as long as the worker lives; stop it first.
        let mut issues = Vec::new();
        if source.kind != SourceKind::Link {
            self.stop_plugin_workers(&name, &mut issues).await;
        }
        {
            let (root, source, user_dir) =
                (root.clone(), source.clone(), self.config.user_plugin_dir());
            tokio::task::spawn_blocking(move || refresh(&root, &source, &user_dir))
                .await
                .map_err(|e| other(e.to_string()))??;
        }
        let mut report = self.reload(ReloadOptions::default()).await?;
        report.issues.extend(issues);
        Ok(PluginAction {
            plugin: self.info_of(&name),
            report,
            note: None,
        })
    }

    /// Stops the workers of `name`'s environment (none while a job runs, which then says so in `issues`).
    async fn stop_plugin_workers(&self, name: &str, issues: &mut Vec<PluginIssue>) {
        if let Some(env) = self.runtime.workers.envs.env_of(name) {
            self.stop_workers(vec![env], issues).await;
        }
    }

    pub(crate) async fn remove_plugin_named(&self, name: String) -> Result<PluginAction> {
        let root = self.installed_root(&name)?;
        if self.store_entry_of(&root).is_some() {
            return self.remove_git_plugin(&name).await;
        }
        let env_before = self.runtime.workers.envs.env_of(&name);
        // Windows: deleting the folder while the worker holds a file in it would fail half-way and
        // leave a broken plugin; stop it first.
        let mut issues = Vec::new();
        self.stop_plugin_workers(&name, &mut issues).await;
        let meta = root
            .symlink_metadata()
            .map_err(|e| io_err(root.display(), e))?;
        if meta.file_type().is_symlink() {
            remove_link(&root).map_err(|e| io_err(root.display(), e))?;
            let _ = std::fs::remove_file(
                self.config
                    .user_plugin_dir()
                    .join(format!(".{name}.source.json")),
            );
        } else {
            graft_types::fs_util::remove_dir_all(&root).map_err(|e| io_err(root.display(), e))?;
        }
        let mut report = self
            .reload(ReloadOptions {
                regenerate: false,
                ..ReloadOptions::default()
            })
            .await?;
        report.issues.extend(issues);
        // The plugin's own environment has no use any more (retried on Windows: its workers just stopped).
        if let Some(env) = env_before
            && self.runtime.workers.envs.info(&env).is_none()
        {
            let _ =
                graft_types::fs_util::remove_dir_all(&self.config.data_dir.join("e").join(&env.0));
        }
        Ok(PluginAction {
            plugin: None,
            report,
            note: None,
        })
    }
}

#[cfg(unix)]
pub(crate) fn link_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(from, to)
}

/// A symbolic link where Windows allows one (Developer Mode, an administrator), else a junction, which
/// every user may make: without Developer Mode `--link` used to fail with ERROR_PRIVILEGE_NOT_HELD.
/// A junction only points at a local drive, so a network folder still needs Developer Mode.
#[cfg(windows)]
pub(crate) fn link_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    const ERROR_PRIVILEGE_NOT_HELD: i32 = 1314;
    const ASK: &str = "turn on Developer Mode (Settings > System > For developers) or use an administrator prompt, or add the folder without --link (Graft keeps a copy)";
    match std::os::windows::fs::symlink_dir(from, to) {
        Err(e) if e.raw_os_error() == Some(ERROR_PRIVILEGE_NOT_HELD) => {
            if let Some(what) = super::junction::not_local(from) {
                return Err(std::io::Error::new(
                    e.kind(),
                    format!(
                        "Windows allows a folder link to {what} only with Developer Mode on; {ASK}"
                    ),
                ));
            }
            super::junction::create(from, to).map_err(|j| {
                std::io::Error::new(
                    j.kind(),
                    format!("Windows refused a folder link ({e}) and a junction ({j}); {ASK}"),
                )
            })
        }
        other => other,
    }
}

/// Removes a folder link (not what it points to). Windows removes a folder symlink or a junction as a
/// folder (`remove_dir`); `remove_file` there fails with "Access is denied".
pub(crate) fn remove_link(link: &Path) -> std::io::Result<()> {
    if cfg!(windows) {
        graft_types::fs_util::retry_busy(|| std::fs::remove_dir(link))
    } else {
        std::fs::remove_file(link)
    }
}

fn linked_source(user_dir: &Path, name: &str) -> Option<InstallSource> {
    serde_json::from_slice(&std::fs::read(user_dir.join(format!(".{name}.source.json"))).ok()?).ok()
}

/// Brings an installed plugin up to date with where it came from.
fn refresh(root: &Path, source: &InstallSource, user_dir: &Path) -> Result<()> {
    match source.kind {
        SourceKind::Link => Ok(()),
        SourceKind::Git => {
            // A reload may have rebuilt the manifest (and written a lock file) in this clone: those are ours, not the author's.
            for args in [
                &["checkout", "--", graft_registry::MANIFEST_FILE][..],
                &["clean", "-fq", "--", "uv.lock"],
            ] {
                if let Err(e) = git(args, Some(root)) {
                    tracing::warn!("git {} in {}: {e}", args.join(" "), root.display());
                }
            }
            git(&["pull", "--quiet", "--ff-only"], Some(root))?;
            let updated = InstallSource {
                commit: head_commit(root),
                installed: rfc3339_now(),
                ..source.clone()
            };
            write_source(root, &updated)
        }
        SourceKind::Path => {
            let from = Path::new(&source.location);
            if !from.is_dir() {
                return Err(other(format!("{} no longer exists", from.display())));
            }
            let stage = user_dir.join(format!(".staging-{}", short_id('s')));
            copy_tree(from, &stage).map_err(|e| io_err(from.display(), e))?;
            read_plugin(&stage, &source.location).inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&stage);
            })?;
            write_source(
                &stage,
                &InstallSource {
                    installed: rfc3339_now(),
                    ..source.clone()
                },
            )?;
            let old = user_dir.join(format!(".old-{}", short_id('o')));
            // Retried on Windows, where a folder with a file open in it cannot be renamed for that moment.
            let rename = graft_types::fs_util::rename;
            rename(root, &old).map_err(|e| io_err(root.display(), e))?;
            if let Err(e) = rename(&stage, root) {
                return Err(match rename(&old, root) {
                    Ok(()) => io_err(root.display(), e),
                    Err(back) => other(format!(
                        "{}: {e}; putting the previous copy back from {} failed too: {back}",
                        root.display(),
                        old.display()
                    )),
                });
            }
            let _ = graft_types::fs_util::remove_dir_all(&old);
            Ok(())
        }
    }
}
