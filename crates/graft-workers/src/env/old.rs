//! Environments nothing uses any more: an environment is named after the plugins in it, so a new version of Graft with
//! another set of plugins builds a new one beside the old. They are never removed by themselves, going back to the
//! version before uses its environment again.

use super::{EnvId, EnvManager, STATE_FILE, uv::FileLock};
use std::{
    collections::BTreeSet,
    io,
    path::{Path, PathBuf},
};

/// The folder of a build that was tried beside an environment, and of one that is being removed.
const TRY: &str = ".try";

/// A folder below `<data>/e` that Graft made and no plan uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OldEnv {
    /// The name of the folder.
    pub id: String,
    pub dir: PathBuf,
    /// The size of its files. Removing it frees at most this: files it shares with uv's cache stay there.
    pub bytes: u64,
    /// The plugins it was built for; empty when its project does not say.
    pub plugins: Vec<String>,
}

/// What must stay besides the environments of the present plan.
#[derive(Clone, Debug, Default)]
pub struct Keep {
    /// Plugins that are installed and turned off.
    pub plugins: BTreeSet<String>,
    /// Environments a worker runs from.
    pub running: BTreeSet<EnvId>,
}

impl EnvManager {
    /// The environments nothing uses, with their sizes. Empty while no environment is planned: with no plugins read,
    /// every one would look old.
    pub fn old(&self, keep: &Keep) -> Vec<OldEnv> {
        let mut old = self.unused(keep);
        for env in &mut old {
            env.bytes = dir_bytes(&env.dir);
        }
        old
    }

    /// Removes those of `ids` that are still unused, and gives them back.
    pub fn remove_old(&self, ids: &[String], keep: &Keep) -> io::Result<Vec<OldEnv>> {
        let root = self.data_dir.join("e");
        if !is_real_dir(&root) {
            return Ok(Vec::new());
        }
        let building = || io::Error::other("a Python environment is being built");
        let _tries = FileLock::try_acquire(&root.join("fits.lock"))?.ok_or_else(building)?;
        let mut removed = Vec::new();
        // The tried builds first: an environment takes the name of its own on the way out.
        let (tried, whole): (Vec<_>, Vec<_>) = ids.iter().partition(|id| id.ends_with(TRY));
        for id in tried.into_iter().chain(whole) {
            let base = id.strip_suffix(TRY).unwrap_or(id);
            if !is_env_name(base) {
                continue;
            }
            let _build =
                FileLock::try_acquire(&root.join(format!("{base}.lock")))?.ok_or_else(building)?;
            // Looked at again now that no build can start in it.
            let Some(mut env) = self.unused_one(&root.join(id), keep) else {
                continue;
            };
            env.bytes = dir_bytes(&env.dir);
            // Renamed first: on Windows that fails while a program runs from it, with nothing removed yet, and what a
            // stopped removal leaves is found again.
            let gone = root.join(format!("{base}{TRY}"));
            if env.dir != gone {
                if gone.symlink_metadata().is_ok() {
                    graft_types::fs_util::remove_dir_all(&gone)?;
                }
                graft_types::fs_util::rename(&env.dir, &gone)?;
            }
            graft_types::fs_util::remove_dir_all(&gone)?;
            tracing::info!("removed the old Python environment {}", env.dir.display());
            removed.push(env);
        }
        Ok(removed)
    }

    fn unused(&self, keep: &Keep) -> Vec<OldEnv> {
        let root = self.data_dir.join("e");
        // A linked folder may serve another data folder too.
        if !is_real_dir(&root) {
            return Vec::new();
        }
        let trying = is_locked(&root.join("fits.lock"));
        let mut found: Vec<OldEnv> = std::fs::read_dir(&root)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name().into_string().ok()?;
                let base = name.strip_suffix(TRY);
                let busy = (base.is_some() && trying)
                    || is_locked(&root.join(format!("{}.lock", base.unwrap_or(&name))));
                if busy {
                    None
                } else {
                    self.unused_one(&entry.path(), keep)
                }
            })
            .collect();
        found.sort_by(|a, b| a.id.cmp(&b.id));
        found
    }

    /// `dir` as an old environment, unless something uses it or Graft did not make it.
    fn unused_one(&self, dir: &Path, keep: &Keep) -> Option<OldEnv> {
        let id = dir.file_name()?.to_str()?.to_owned();
        let base = id.strip_suffix(TRY);
        if !is_env_name(base.unwrap_or(&id)) || !is_real_dir(dir) {
            return None;
        }
        let project = std::fs::read_to_string(dir.join("pyproject.toml")).unwrap_or_default();
        let plugins = plugins_of(&project);
        if base.is_none() {
            if !dir.join(STATE_FILE).is_file() {
                return None;
            }
            let env = EnvId(id.clone());
            let envs = crate::lock(&self.envs);
            if envs.is_empty() || envs.contains_key(&env) || keep.running.contains(&env) {
                return None;
            }
            // Turned on again, the plugin gets this environment back.
            let off = !keep.plugins.is_empty()
                && (plugins.is_empty() || plugins.iter().any(|p| keep.plugins.contains(p)));
            if off {
                return None;
            }
        }
        Some(OldEnv {
            id,
            dir: dir.to_path_buf(),
            bytes: 0,
            plugins,
        })
    }
}

/// `<8 hex>`, as `plan` names them.
fn is_env_name(name: &str) -> bool {
    name.len() == 8
        && name
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_real_dir(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|m| m.is_dir())
}

fn is_locked(path: &Path) -> bool {
    path.is_file() && matches!(FileLock::try_acquire(path), Ok(None))
}

/// The plugins named in the description of a generated project (`project::generate` writes it).
fn plugins_of(project: &str) -> Vec<String> {
    let description = project
        .parse::<toml::Table>()
        .ok()
        .and_then(|t| Some(t.get("project")?.get("description")?.as_str()?.to_owned()))
        .unwrap_or_default();
    let names = description
        .split_once("): ")
        .and_then(|(_, rest)| rest.strip_suffix(super::project::DESCRIPTION_END));
    names
        .into_iter()
        .flat_map(|n| n.split(", "))
        .map(str::to_owned)
        .collect()
}

/// The files below `dir`; links are not followed.
fn dir_bytes(dir: &Path) -> u64 {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_bytes(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
            _ => 0,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::{UvLocator, plan::tests::Folders, project::DESCRIPTION_END};
    use super::*;

    fn manager(dir: &Folders) -> EnvManager {
        let m = EnvManager::new(UvLocator::default(), dir.dir.join("data"));
        std::fs::create_dir_all(m.data_dir.join("e")).unwrap();
        m.plan(&dir.plugins);
        m
    }

    /// An environment folder as a build leaves it: 1000 bytes in its `.venv`.
    fn built(m: &EnvManager, id: &str, plugins: &str) -> PathBuf {
        let dir = m.data_dir.join("e").join(id);
        std::fs::create_dir_all(dir.join(".venv/lib")).unwrap();
        std::fs::write(dir.join(".venv/lib/a.bin"), [0; 1000]).unwrap();
        let project = format!(
            "[project]\nname = \"graft-env-{id}\"\ndescription = \"Graft environment {id} (group torch): {plugins}{DESCRIPTION_END}\"\n"
        );
        std::fs::write(dir.join("pyproject.toml"), project).unwrap();
        std::fs::write(dir.join(STATE_FILE), "{}").unwrap();
        dir
    }

    fn ids(old: &[OldEnv]) -> Vec<&str> {
        old.iter().map(|e| e.id.as_str()).collect()
    }

    fn all(m: &EnvManager) -> Vec<String> {
        let names = std::fs::read_dir(m.data_dir.join("e")).unwrap().flatten();
        names
            .filter(|e| !e.path().is_file())
            .map(|e| e.file_name().into_string().unwrap())
            .collect()
    }

    #[test]
    fn only_what_no_plan_uses_is_old_and_only_that_is_removed() {
        let dir = Folders::with_core("old").add("acme.alone", "other", &[], &[], &[]);
        let m = manager(&dir);
        let used = m.status();
        assert_eq!(used.len(), 2);
        for env in &used {
            built(&m, &env.id.0, "graft.core");
        }
        built(&m, "0000aaaa", "graft.core, graft.gone");
        // What Graft did not make, or has no record of.
        let theirs = m.data_dir.join("e/0000bbbb");
        std::fs::create_dir_all(theirs.join(".venv")).unwrap();
        for name in ["my notes", "0000AAAA1", "0000aaaa.bak"] {
            let dir = built(&m, name, "graft.core");
            assert!(dir.is_dir());
        }
        for tried in ["0000aaaa.try", "0000cccc.try"] {
            std::fs::create_dir_all(m.data_dir.join("e").join(tried)).unwrap();
        }

        let keep = Keep::default();
        let old = m.old(&keep);
        assert_eq!(ids(&old), ["0000aaaa", "0000aaaa.try", "0000cccc.try"]);
        assert!(
            old[0].bytes >= 1000 && old[0].bytes < 2000,
            "{}",
            old[0].bytes
        );
        assert_eq!(old[0].plugins, ["graft.core", "graft.gone"]);

        let before = all(&m).len();
        let mut every: Vec<String> = all(&m).into_iter().chain(["../data".into()]).collect();
        every.sort();
        let removed = m.remove_old(&every, &keep).unwrap();
        assert_eq!(removed.len(), 3);
        assert_eq!(all(&m).len(), before - 3);
        assert!(used.iter().all(|e| e.dir.join(STATE_FILE).is_file()));
        assert!(theirs.join(".venv").is_dir());
        assert_eq!(m.old(&keep), []);
    }

    #[test]
    fn the_environment_of_a_plugin_that_is_turned_off_stays() {
        let dir = Folders::with_core("turned-off");
        let m = manager(&dir);
        built(&m, "0000aaaa", "graft.core, acme.off");
        built(&m, "0000bbbb", "graft.core, acme.gone");
        let unnamed = built(&m, "0000cccc", "graft.core");
        std::fs::write(unnamed.join("pyproject.toml"), "").unwrap();
        let keep = Keep {
            plugins: ["acme.off".to_string()].into(),
            ..Keep::default()
        };
        assert_eq!(ids(&m.old(&keep)), ["0000bbbb"]);
        let asked = ["0000aaaa".to_string(), "0000cccc".to_string()];
        assert_eq!(m.remove_old(&asked, &keep).unwrap(), []);
        assert!(unnamed.is_dir());
        assert_eq!(m.old(&Keep::default()).len(), 3, "no plugin is off");
    }

    #[test]
    fn one_in_use_or_being_built_stays() {
        let dir = Folders::with_core("busy");
        let m = manager(&dir);
        built(&m, "0000aaaa", "graft.core");
        std::fs::create_dir_all(m.data_dir.join("e/0000bbbb.try")).unwrap();
        let running = Keep {
            running: [EnvId("0000aaaa".into())].into(),
            ..Keep::default()
        };
        assert_eq!(ids(&m.old(&running)), ["0000bbbb.try"]);

        let keep = Keep::default();
        let ask = |id: &str| m.remove_old(&[id.to_string()], &keep);
        let lock = |name: &str| {
            let path = m.data_dir.join("e").join(name);
            FileLock::try_acquire(&path).unwrap().unwrap()
        };
        let building = lock("0000aaaa.lock");
        assert_eq!(ids(&m.old(&keep)), ["0000bbbb.try"]);
        assert!(ask("0000aaaa").is_err());
        drop(building);
        let trying = lock("fits.lock");
        assert_eq!(ids(&m.old(&keep)), ["0000aaaa"]);
        assert!(ask("0000bbbb.try").is_err());
        drop(trying);
        assert_eq!(m.old(&keep).len(), 2);
        assert_eq!(all(&m).len(), 2);
    }

    #[test]
    fn with_nothing_planned_nothing_is_old() {
        let m = manager(&Folders::new("nothing"));
        built(&m, "0000aaaa", "graft.core");
        assert_eq!(m.old(&Keep::default()), []);
        let asked = ["0000aaaa".to_string()];
        assert_eq!(m.remove_old(&asked, &Keep::default()).unwrap(), []);
        std::fs::remove_dir_all(&m.data_dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn links_are_not_followed() {
        use std::os::unix::fs::symlink;
        let dir = Folders::with_core("links");
        let m = manager(&dir);
        let outside = dir.dir.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("model.bin"), [0; 50_000]).unwrap();
        let old = built(&m, "0000aaaa", "graft.core");
        symlink(&outside, old.join(".venv/models")).unwrap();
        let elsewhere = dir.dir.join("elsewhere");
        std::fs::rename(built(&m, "0000bbbb", "graft.core"), &elsewhere).unwrap();
        symlink(&elsewhere, m.data_dir.join("e/0000bbbb")).unwrap();

        let keep = Keep::default();
        let found = m.old(&keep);
        assert_eq!(ids(&found), ["0000aaaa"]);
        assert!(found[0].bytes < 2000);
        let asked = ["0000aaaa".to_string(), "0000bbbb".to_string()];
        assert_eq!(m.remove_old(&asked, &keep).unwrap().len(), 1);
        assert!(!old.exists() && outside.join("model.bin").is_file());
        assert!(elsewhere.join(STATE_FILE).is_file());

        // The folder of the environments itself is a link: it may serve another data folder too.
        built(&m, "0000cccc", "graft.core");
        let (e, real) = (m.data_dir.join("e"), dir.dir.join("real"));
        std::fs::rename(&e, &real).unwrap();
        symlink(&real, &e).unwrap();
        assert_eq!(m.old(&keep), []);
        assert_eq!(m.remove_old(&["0000cccc".to_string()], &keep).unwrap(), []);
    }
}
