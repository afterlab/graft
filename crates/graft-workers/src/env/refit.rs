//! When uv finds no versions for an environment that several plugins share: which of them do not fit. uv is asked for the
//! lock of Graft's own plugins alone, then with one more plugin each time. A plugin that does not go with the ones before
//! it first gives up its locked versions (its ranges are what it needs, the lock only what it was tested with); when that
//! does not help it is turned off, or gets an environment of its own when it builds on nothing here. What was found is
//! kept in `<data>/e/fits.json`, so Graft knows it at the next start.

use super::{
    EnvError, EnvId, EnvInfo, EnvManager, classify,
    plan::{self, Fit, Fits, is_own},
    project,
    uv::{FileLock, Uv},
};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

fn fits_file(data_dir: &Path) -> PathBuf {
    data_dir.join("e").join("fits.json")
}

pub(super) fn read_fits(data_dir: &Path) -> Fits {
    std::fs::read(fits_file(data_dir))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

impl EnvManager {
    /// Finds the plugins of `env` that do not fit, keeps the answer and plans anew. Says what changed, or `None` when no
    /// plugin is to blame (one plugin alone, or Graft's own, cannot be installed).
    pub(super) async fn refit(&self, env: &EnvId) -> Result<Option<String>, EnvError> {
        let Some(info) = self.info(env) else {
            return Ok(None);
        };
        let plugins = crate::lock(&self.planned).0.clone();
        let guests: Vec<String> = plan::placed_order(&plugins)
            .into_iter()
            .filter(|n| !is_own(n) && info.plugins.iter().any(|p| &p.name == n))
            .collect();
        let _guard = FileLock::acquire(self.data_dir.join("e").join("fits.lock")).await?;
        let uv = Uv {
            exe: self.uv_exe(env).await?,
            vars: self.uv_vars(env, &info.python_version),
        };
        let machine = project::Machine::probe().await;
        let mut fits = crate::lock(&self.fits).clone();
        let before = fits.clone();
        // Graft's own plugins of this environment first, then each guest beside those that fit.
        let own = info.plugins.iter().find(|p| is_own(&p.name));
        let steps = own
            .map(|p| p.name.clone())
            .into_iter()
            .chain(guests.clone());
        let mut out: BTreeSet<&String> = guests.iter().collect();
        // Graft's own plugins (or the first of the others) may need other versions than they lock themselves, with
        // another PyTorch wheel set than theirs. That is no fault of the plugins after them.
        let mut locks = project::Locks::Required;
        for name in steps {
            out.remove(&name);
            let some: Vec<_> = plugins
                .iter()
                .filter(|(m, _)| !out.iter().any(|n| n.as_str() == m.name.as_str()))
                .cloned()
                .collect();
            loop {
                let plan = plan::group(&some, &self.data_dir, &fits);
                let here = |e: &&EnvInfo| e.plugins.iter().any(|p| p.name == name);
                let Some(with) = plan.envs.iter().find(here) else {
                    break; // turned off
                };
                let key = plan.keys.get(&name);
                let first = is_own(&name) || key.is_none();
                let torch = project::choose_torch_index(&with.torch_indexes, &machine);
                let project = project::generate(with, &self.python_root, torch.as_deref(), locks)?;
                let other_set = project.wishes.is_some();
                if first && !is_own(&name) && !other_set {
                    break; // it shares with nobody before it
                }
                let why = match self.try_lock(&uv, &info, &project).await {
                    Ok(()) => break,
                    Err(EnvError::Conflict { .. })
                        if first && other_set && locks == project::Locks::Required =>
                    {
                        locks = project::Locks::Preferred;
                        continue;
                    }
                    Err(EnvError::Conflict { detail, .. }) => because(&detail),
                    Err(e) => return Err(e),
                };
                let Some(key) = key.filter(|_| !is_own(&name)) else {
                    return Ok(None); // Graft's own plugins alone
                };
                let by_range = matches!(fits.get(&name), Some((k, Fit::Ranges)) if k == key);
                let fit = if by_range {
                    Fit::None(why)
                } else {
                    Fit::Ranges
                };
                fits.insert(name.clone(), (key.clone(), fit));
            }
        }
        if fits == before {
            return Ok(None);
        }
        graft_types::fs_util::write_atomic(
            &fits_file(&self.data_dir),
            &serde_json::to_vec_pretty(&fits).unwrap_or_default(),
        )?;
        *crate::lock(&self.fits) = fits;
        let off_before = self.turned_off();
        let envs = self.plan(&plugins);
        if self.info(env).is_none() {
            // Nothing was installed there: only the project uv refused.
            if super::read_state(&info.dir).is_none() {
                let _ = graft_types::fs_util::remove_dir_all(&info.dir);
            }
        }
        self.replanned.send(());
        let off = self.turned_off();
        let off = off.iter().filter(|o| !off_before.contains(o));
        let mut said: Vec<String> = off
            .map(|(name, why)| format!("plugin {name} is turned off: {why}"))
            .collect();
        let notes = envs.iter().flat_map(|e| &e.notes);
        said.extend(notes.filter(|n| !info.notes.contains(n)).cloned());
        said.push("The other plugins are not affected: run again.".into());
        Ok(Some(said.join("\n")))
    }

    /// `uv lock` of `text` in a folder beside the environment, which stays as it is.
    async fn try_lock(
        &self,
        uv: &Uv,
        info: &EnvInfo,
        project: &project::Project,
    ) -> Result<(), EnvError> {
        let dir = self.data_dir.join("e").join(format!("{}.try", info.id));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("pyproject.toml"), &project.text)?;
        if let Some(wishes) = &project.wishes {
            std::fs::write(dir.join("uv.lock"), wishes)?;
        }
        let result = uv.run(&["lock"], &dir, &|_| {}).await;
        let _ = graft_types::fs_util::remove_dir_all(&dir);
        result.map_err(|f| classify(&info.id, &info.group, "lock", f, &self.data_dir))
    }
}

/// What uv says is in the way, in one line: the facts of `Because a==1 depends on b<2 and your project depends on a==1, we
/// can conclude that ... And because your project depends on b==2.8, we can conclude that ...`.
fn because(detail: &str) -> String {
    let words: Vec<&str> = detail.split_whitespace().collect();
    let facts: Vec<String> = words
        .join(" ")
        .split(", we can conclude that")
        .filter_map(|part| part.split_once("ecause ").map(|(_, fact)| fact.to_string()))
        .collect();
    let text = facts
        .join("; ")
        .replace("your project depends on", "the environment has");
    let short: String = text.chars().take(500).collect();
    format!("{}.", short.trim_end_matches('.'))
}

#[cfg(all(test, unix))]
mod tests {
    use super::super::{EnvState, UvLocator, plan::tests::Folders, retry_tests::fake_uv};
    use super::*;

    /// scipy 1.14.0 and any badpkg do not go with Graft's numpy; a sync puts an interpreter there.
    const UV: &str = r#"
refuse() { echo "  x No solution found when resolving dependencies:" >&2; echo "  cause: Because $1 depends on numpy<2.3 and your project depends on $1, we can conclude that your project depends on numpy<2.3." >&2; echo "         And because your project depends on numpy==2.3.0, we can conclude that your project's requirements are unsatisfiable." >&2; exit 1; }
case "$1" in
lock) grep -q "scipy==1.14.0" pyproject.toml && refuse scipy==1.14.0; grep -q badpkg pyproject.toml && refuse badpkg==1.0; echo lock > uv.lock ;;
sync) [ -e "$0.fail" ] && { echo "error: no space" >&2; exit 2; }; mkdir -p .venv/bin; echo > .venv/bin/python ;;
esac
exit 0"#;

    fn manager(dir: &Folders) -> EnvManager {
        let uv = UvLocator {
            explicit: Some(dir.dir.join("uv")),
        };
        EnvManager::new(uv, dir.dir.join("data"))
    }

    fn states(m: &EnvManager) -> Vec<(String, EnvState)> {
        let names = |e: &EnvInfo| {
            let n: Vec<&str> = e.plugins.iter().map(|p| p.name.as_str()).collect();
            n.join(" ")
        };
        m.status()
            .iter()
            .map(|e| (names(e), e.state.clone()))
            .collect()
    }

    #[tokio::test]
    async fn a_plugin_whose_lock_does_not_go_with_grafts_runs_on_its_ranges() {
        let dir = Folders::with_core("ranges").add(
            "acme.depth",
            "torch",
            &["graft.core"],
            &["scipy>=1.13"],
            &[("scipy", "1.14.0")],
        );
        fake_uv(&dir.dir, UV);
        let m = manager(&dir);
        m.plan(&dir.plugins);
        let env = m.env_of("acme.depth").unwrap();
        let built = m.ensure(&env).await.unwrap();
        assert_eq!(built.state, EnvState::Ready);
        let text = std::fs::read_to_string(built.dir.join("pyproject.toml")).unwrap();
        assert!(
            text.contains("scipy>=1.13") && !text.contains("scipy=="),
            "{text}"
        );
        assert_eq!(m.turned_off(), []);
        // The next start finds the same environment ready.
        let m = manager(&dir);
        assert_eq!(m.plan(&dir.plugins)[0].state, EnvState::Ready);
    }

    #[tokio::test]
    async fn a_plugin_that_cannot_be_installed_beside_graft_leaves_the_others_as_they_were() {
        let mut dir = Folders::with_core("off");
        fake_uv(&dir.dir, UV);
        let m = manager(&dir);
        m.plan(&dir.plugins);
        m.ensure(&m.env_of("graft.core").unwrap()).await.unwrap();

        dir = dir
            .add(
                "acme.bad",
                "torch",
                &["graft.core"],
                &["badpkg"],
                &[("badpkg", "1.0")],
            )
            .add("acme.good", "torch", &["graft.core"], &[], &[])
            .add(
                "acme.alone",
                "torch",
                &[],
                &["badpkg"],
                &[("badpkg", "1.0")],
            );
        let mut replanned = m.subscribe_replanned();
        m.plan(&dir.plugins);
        let env = m.env_of("acme.bad").unwrap();
        assert_eq!(m.env_of("graft.core"), Some(env.clone()));
        let error = m.ensure(&env).await.unwrap_err().to_string();
        assert!(
            error.starts_with("plugin acme.bad is turned off: its packages and those of Graft have no versions that go together: badpkg==1.0 depends on numpy<2.3 and the environment has badpkg==1.0; the environment has numpy==2.3.0. Look for a newer version of acme.bad."),
            "{error}"
        );
        assert!(
            error.contains("acme.alone has its own environment: "),
            "{error}"
        );
        assert!(replanned.try_recv().is_ok());
        assert_eq!(m.turned_off().len(), 1);
        assert!(!dir.dir.join("data/e").join(&env.0).exists());
        assert!(!dir.dir.join("data/e").join(format!("{env}.try")).exists());

        // Told once, it is known at the next start too; without the plugins Graft's environment is used again.
        let m = manager(&dir);
        m.plan(&dir.plugins);
        assert_eq!(m.turned_off()[0].0, "acme.bad");
        let mut now = states(&m);
        now.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            now,
            [
                ("acme.alone".to_string(), EnvState::Missing),
                ("graft.core acme.good".to_string(), EnvState::Missing)
            ]
        );
        assert_eq!(m.plan(&dir.plugins[..2])[0].state, EnvState::Ready);
    }

    /// The setup of everything goes on without the plugin.
    #[tokio::test]
    async fn the_setup_goes_on_without_a_plugin_that_does_not_fit() {
        let dir = Folders::with_core("setup").add(
            "acme.bad",
            "torch",
            &["graft.core"],
            &["badpkg"],
            &[("badpkg", "1.0")],
        );
        fake_uv(&dir.dir, UV);
        let m = manager(&dir);
        m.plan(&dir.plugins);
        // Not `setup`: it wants several free GB.
        assert!(matches!(
            m.ensure(&m.env_of("acme.bad").unwrap()).await,
            Err(EnvError::Replanned(_))
        ));
        let built = m.ensure(&m.env_of("graft.core").unwrap()).await.unwrap();
        assert_eq!(built.plugins.len(), 1);
        assert_eq!(states(&m), [("graft.core".to_string(), EnvState::Ready)]);
    }

    /// The packages changed half-way, so the old record must not call the environment ready when the old inputs return.
    #[tokio::test]
    async fn a_build_that_stops_half_way_is_never_taken_for_the_one_before() {
        let dir = Folders::with_core("half");
        fake_uv(&dir.dir, UV);
        let m = manager(&dir);
        m.plan(&dir.plugins);
        let env = m.env_of("graft.core").unwrap();
        m.ensure(&env).await.unwrap();
        let lock = dir.plugins[0].1.join("uv.lock");
        let old = std::fs::read_to_string(&lock).unwrap();
        std::fs::write(&lock, old.replace("2.9.1", "2.9.2")).unwrap();
        std::fs::write(dir.dir.join("uv.fail"), "").unwrap();
        assert_eq!(m.plan(&dir.plugins)[0].state, EnvState::Outdated);
        assert!(m.ensure(&env).await.is_err());
        std::fs::write(&lock, old).unwrap();
        assert_eq!(m.plan(&dir.plugins)[0].state, EnvState::Outdated);
        std::fs::remove_file(dir.dir.join("uv.fail")).unwrap();
        assert_eq!(m.ensure(&env).await.unwrap().state, EnvState::Ready);
    }
}
