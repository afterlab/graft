//! Structured progress of one environment build, read from uv's output lines: the Python download,
//! then per step (PyTorch, other packages) the bytes of the packages uv reports as downloaded
//! against the sizes in the environment's own lock, then the install.

use super::setup::{SetupProgress, StepKey, StepState};
use super::{EnvId, EnvManager, plan::normalize, sizes};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Mutex,
    time::{Duration, SystemTime},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Python,
    Lock,
    Sync,
}

#[derive(Default)]
struct Group {
    done: u64,
    total: u64,
    exact: bool,
    active: Vec<String>,
    finished: BTreeSet<String>,
    /// About what has arrived of the packages on their way, and the most that was told: a bar does not go back.
    arriving: u64,
    told: u64,
}

struct State {
    /// A phase began (a failure before that, fetching uv, is not this tracker's to report).
    started: bool,
    phase: Phase,
    sizes: BTreeMap<String, u64>,
    python: Group,
    torch: Group,
    deps: Group,
}

pub(crate) struct Tracker<'a> {
    mgr: &'a EnvManager,
    env: EnvId,
    since: SystemTime,
    state: Mutex<State>,
}

/// The clock that dates files runs a few milliseconds behind the one a program asks.
const FILE_CLOCK: Duration = Duration::from_millis(100);

/// Packages unpack to about this many times their download.
const UNPACKED: u64 = 2;

impl Group {
    fn far(&self) -> u64 {
        match self.total {
            0 => self.done,
            total => (self.done + self.arriving).min(total),
        }
    }
}

/// The bytes in the folders uv unpacks into now; those from before `since` are left from a setup that was stopped.
fn unfinished(cache: &Path, since: SystemTime) -> u64 {
    fn size(dir: &Path) -> u64 {
        let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
        let sizes = entries.map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => size(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map_or(0, |m| m.len()),
            _ => 0,
        });
        sizes.sum()
    }
    let entries = std::fs::read_dir(cache).into_iter().flatten().flatten();
    let now = entries.filter(|e| {
        e.file_name().to_string_lossy().starts_with(".tmp")
            && (e.metadata().and_then(|m| m.modified())).is_ok_and(|at| at >= since)
    });
    now.map(|e| size(&e.path())).sum()
}

/// `34.0MiB`, `512.3KiB`, `1.2GiB`, `900B` as uv prints them.
fn parse_size(text: &str) -> Option<u64> {
    let t = text.trim();
    let split = t.find(|c: char| c.is_ascii_alphabetic())?;
    let (num, unit) = t.split_at(split);
    let n: f64 = num.trim().parse().ok()?;
    let mult = match unit {
        "B" => 1.0,
        "KiB" => 1024.0,
        "MiB" => 1024.0 * 1024.0,
        "GiB" => 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some((n * mult) as u64)
}

/// `Downloading torch (529.0MiB)` → (`torch`, size); also uv's Python line with its `(download)`.
fn downloading(line: &str) -> Option<(String, Option<u64>)> {
    let rest = line.trim().strip_prefix("Downloading ")?;
    let name = rest.split_whitespace().next()?.to_string();
    let size = rest
        .rsplit_once('(')
        .and_then(|(_, s)| parse_size(s.trim_end_matches(')')));
    Some((name, size))
}

/// `Downloading torch, nvidia-cublas, triton and 5 more`.
fn active_text(active: &[String]) -> String {
    match active.len() {
        0 => String::new(),
        n if n <= 3 => format!("Downloading {}", active.join(", ")),
        n => format!("Downloading {} and {} more", active[..3].join(", "), n - 3),
    }
}

fn downloaded(line: &str) -> Option<String> {
    Some(
        line.trim()
            .strip_prefix("Downloaded ")?
            .split_whitespace()
            .next()?
            .to_string(),
    )
}

impl<'a> Tracker<'a> {
    pub(crate) fn new(mgr: &'a EnvManager, env: EnvId) -> Self {
        let state = State {
            started: false,
            phase: Phase::Python,
            sizes: BTreeMap::new(),
            python: Group::default(),
            torch: Group::default(),
            deps: Group::default(),
        };
        Self {
            mgr,
            env,
            since: SystemTime::now() - FILE_CLOCK,
            state: Mutex::new(state),
        }
    }

    /// uv names a package when it begins and when it is whole, and one of them can take minutes. In between, what it has
    /// unpacked so far (in `.tmp…` of its cache) says about how far it is.
    pub(crate) async fn arriving(&self) {
        let (cache, since) = (self.mgr.cache_dir.clone(), self.since);
        let unpacked = tokio::task::spawn_blocking(move || unfinished(&cache, since)).await;
        let mut left = unpacked.unwrap_or(0) / UNPACKED;
        let mut s = crate::lock(&self.state);
        let State {
            sizes, torch, deps, ..
        } = &mut *s;
        for (key, g) in [(StepKey::Torch, torch), (StepKey::Packages, deps)] {
            if g.active.is_empty() {
                continue;
            }
            let on = g.active.iter().filter_map(|n| sizes.get(n)).sum::<u64>();
            // The rest comes when uv says that they are whole.
            g.arriving = left.min(on / 100 * 95);
            left -= g.arriving;
            let far = g.far();
            if far > g.told {
                g.told = far;
                self.send(key, StepState::Running, g, Some(active_text(&g.active)));
            }
        }
    }

    fn send(&self, step: StepKey, state: StepState, g: &Group, current: Option<String>) {
        self.mgr.report(SetupProgress {
            env: Some(self.env.clone()),
            step,
            state,
            done: g.far().max(g.told),
            total: g.total,
            exact: g.exact,
            current,
        });
    }

    pub(crate) fn phase(&self, phase: Phase) {
        let mut s = crate::lock(&self.state);
        s.phase = phase;
        s.started = true;
        match phase {
            Phase::Python => self.send(
                StepKey::Python,
                StepState::Running,
                &s.python,
                Some("Checking the managed Python".into()),
            ),
            Phase::Lock => {
                self.send(
                    StepKey::Torch,
                    StepState::Running,
                    &s.torch,
                    Some("Resolving package versions".into()),
                );
                self.send(
                    StepKey::Packages,
                    StepState::Running,
                    &s.deps,
                    Some("Resolving package versions".into()),
                );
            }
            Phase::Sync => {}
        }
        drop(s);
    }

    pub(crate) fn python_done(&self) {
        let mut s = crate::lock(&self.state);
        let state = if s.python.total == 0 {
            StepState::Skipped
        } else {
            StepState::Done
        };
        s.python.done = s.python.total;
        self.send(StepKey::Python, state, &s.python, None);
    }

    /// The environment's lock exists: the exact packages and sizes the sync will download.
    pub(crate) async fn locked(&self, lock: &Path, env_dir: &Path, python: &str) {
        let (lock, dir, py, cache) = (
            lock.to_path_buf(),
            env_dir.to_path_buf(),
            python.to_string(),
            self.mgr.cache_dir.clone(),
        );
        let python_dir = self.mgr.data_dir.join("py");
        let packages = tokio::task::spawn_blocking(move || {
            let have = sizes::installed(&dir, &py, &python_dir);
            let cached = sizes::cached(&cache, &py);
            let mut todo: Vec<sizes::Package> = sizes::lock_packages(&lock, &py)
                .into_iter()
                .filter(|p| {
                    let key = (p.name.clone(), p.version.clone());
                    !have.contains(&key) && !cached.contains(&(key.0, key.1, p.torch_index))
                })
                .collect();
            let cuda = todo.iter().any(|p| p.name.starts_with("nvidia-"));
            let exact = sizes::fill_sizes(&mut todo, true, cuda);
            (todo, exact)
        })
        .await;
        let Ok((packages, exact)) = packages else {
            return;
        };
        let mut s = crate::lock(&self.state);
        s.sizes = sizes::size_map(&packages);
        let (mut torch, mut deps) = (
            Group {
                exact,
                ..Group::default()
            },
            Group {
                exact: true,
                ..Group::default()
            },
        );
        for p in &packages {
            let g = if sizes::is_torch(&p.name) {
                &mut torch
            } else {
                &mut deps
            };
            g.total += p.bytes.unwrap_or(0);
        }
        s.torch = torch;
        s.deps = deps;
        let (t, d) = (
            packages.iter().filter(|p| sizes::is_torch(&p.name)).count(),
            packages
                .iter()
                .filter(|p| !sizes::is_torch(&p.name))
                .count(),
        );
        self.send(
            StepKey::Torch,
            if t == 0 {
                StepState::Skipped
            } else {
                StepState::Waiting
            },
            &s.torch,
            Some(format!("{t} packages to download")),
        );
        self.send(
            StepKey::Packages,
            if d == 0 {
                StepState::Skipped
            } else {
                StepState::Waiting
            },
            &s.deps,
            Some(format!("{d} packages to download")),
        );
    }

    /// A retry notice (connection lost) on the step that is running. Downloads in flight are gone:
    /// the retry announces again what it downloads.
    pub(crate) fn notice(&self, text: &str) {
        let mut guard = crate::lock(&self.state);
        guard.torch.active.clear();
        guard.deps.active.clear();
        let s = &*guard;
        match s.phase {
            Phase::Python => self.send(
                StepKey::Python,
                StepState::Running,
                &s.python,
                Some(text.into()),
            ),
            _ => {
                self.send(
                    StepKey::Torch,
                    StepState::Running,
                    &s.torch,
                    Some(text.into()),
                );
                self.send(
                    StepKey::Packages,
                    StepState::Running,
                    &s.deps,
                    Some(text.into()),
                );
            }
        }
    }

    /// The retry after a notice starts.
    pub(crate) fn resuming(&self) {
        self.notice(
            "Connection back: resuming downloads (finished packages are not downloaded again)",
        );
    }

    pub(crate) fn line(&self, line: &str) {
        let mut s = crate::lock(&self.state);
        let s = &mut *s;
        if s.phase == Phase::Python {
            if let Some((_, size)) = downloading(line) {
                s.python.total = size.unwrap_or(sizes::PYTHON_ESTIMATE);
                s.python.exact = size.is_some();
                self.send(
                    StepKey::Python,
                    StepState::Running,
                    &s.python,
                    Some(line.trim().to_string()),
                );
            } else if downloaded(line).is_some() {
                s.python.done = s.python.total;
                self.send(
                    StepKey::Python,
                    StepState::Running,
                    &s.python,
                    Some("Unpacking Python".into()),
                );
            }
            return;
        }
        if s.phase != Phase::Sync {
            return;
        }
        let t = line.trim();
        if let Some((name, size)) = downloading(t) {
            let name = normalize(&name);
            let torch = sizes::is_torch(&name);
            if !s.sizes.contains_key(&name) {
                let bytes = size.unwrap_or(0);
                s.sizes.insert(name.clone(), bytes);
                if torch {
                    s.torch.total += bytes
                } else {
                    s.deps.total += bytes
                }
            }
            let (key, g) = if torch {
                (StepKey::Torch, &mut s.torch)
            } else {
                (StepKey::Packages, &mut s.deps)
            };
            if !g.active.contains(&name) {
                g.active.push(name);
            }
            let current = active_text(&g.active);
            self.send(key, StepState::Running, g, Some(current));
        } else if let Some(name) = downloaded(t) {
            let name = normalize(&name);
            let bytes = s.sizes.get(&name).copied().unwrap_or(0);
            let (key, g) = if sizes::is_torch(&name) {
                (StepKey::Torch, &mut s.torch)
            } else {
                (StepKey::Packages, &mut s.deps)
            };
            g.active.retain(|n| *n != name);
            if g.finished.insert(name.clone()) {
                g.done += bytes;
                g.arriving = g.arriving.saturating_sub(bytes);
            }
            let current = if g.active.is_empty() {
                format!("Downloaded {name}")
            } else {
                active_text(&g.active)
            };
            self.send(key, StepState::Running, g, Some(current));
        } else if t.starts_with("Prepared ") || t.starts_with("Audited ") {
            for (key, g) in [
                (StepKey::Torch, &mut s.torch),
                (StepKey::Packages, &mut s.deps),
            ] {
                g.done = g.total;
                g.active.clear();
                self.send(
                    key,
                    if g.total == 0 {
                        StepState::Skipped
                    } else {
                        StepState::Done
                    },
                    g,
                    None,
                );
            }
            let install = Group::default();
            if t.starts_with("Audited ") {
                self.send(
                    StepKey::Install,
                    StepState::Done,
                    &install,
                    Some(t.to_string()),
                );
            } else {
                self.send(
                    StepKey::Install,
                    StepState::Running,
                    &install,
                    Some("Installing packages".into()),
                );
            }
        } else if t.starts_with("Installed ") {
            self.send(
                StepKey::Install,
                StepState::Running,
                &Group::default(),
                Some(t.to_string()),
            );
        } else if t.starts_with("Building ") || t.starts_with("Built ") {
            self.send(
                StepKey::Packages,
                StepState::Running,
                &s.deps,
                Some(t.to_string()),
            );
        }
    }

    pub(crate) fn finished(&self) {
        let mut guard = crate::lock(&self.state);
        let s = &mut *guard;
        for (key, g) in [
            (StepKey::Torch, &mut s.torch),
            (StepKey::Packages, &mut s.deps),
        ] {
            if g.done < g.total {
                g.done = g.total;
                self.send(key, StepState::Done, g, None);
            }
        }
        self.send(
            StepKey::Install,
            StepState::Done,
            &Group::default(),
            Some("Environment ready".into()),
        );
    }

    pub(crate) fn failed(&self, message: &str) {
        let s = crate::lock(&self.state);
        if !s.started {
            return;
        }
        let (key, g) = match s.phase {
            Phase::Python => (StepKey::Python, &s.python),
            Phase::Lock => (StepKey::Packages, &s.deps),
            Phase::Sync if s.torch.done < s.torch.total => (StepKey::Torch, &s.torch),
            Phase::Sync if s.deps.done < s.deps.total => (StepKey::Packages, &s.deps),
            Phase::Sync => (StepKey::Install, &s.deps),
        };
        self.send(key, StepState::Failed, g, Some(message.to_string()));
        // Both began with the lock; the one that waits for it does not go on.
        if s.phase == Phase::Lock {
            self.send(StepKey::Torch, StepState::Waiting, &s.torch, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One package is most of the download: its row must move while uv says nothing.
    #[tokio::test]
    async fn a_package_on_its_way_moves_the_bar_and_what_a_stopped_setup_left_does_not() {
        let dir = std::env::temp_dir().join(format!("graft-arriving-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let manager = EnvManager::new(Default::default(), dir.clone());
        let put = |folder: &str, bytes: usize| {
            let at = manager.cache_dir.join(folder).join("torch/lib");
            std::fs::create_dir_all(&at).unwrap();
            std::fs::write(at.join("part.so"), vec![0u8; bytes]).unwrap();
        };
        put(".tmpOld", 50_000);
        tokio::time::sleep(FILE_CLOCK * 3).await;
        let track = Tracker::new(&manager, EnvId("e".into()));
        let mut told = manager.subscribe_progress();
        track.phase(Phase::Sync);
        track.line("Downloading torch (9.8KiB)");
        assert_eq!(told.try_recv().unwrap().done, 0);
        put(".tmpNew", 8_000);
        track.arriving().await;
        let p = told.try_recv().unwrap();
        assert_eq!((p.step, p.done, p.total), (StepKey::Torch, 4_000, 10_035));
        // Never whole before uv says so, and never back.
        put(".tmpNew", 80_000);
        track.arriving().await;
        assert_eq!(told.try_recv().unwrap().done, 9_500);
        std::fs::remove_dir_all(manager.cache_dir.join(".tmpNew")).unwrap();
        track.arriving().await;
        track.line("Downloaded torch");
        assert_eq!(told.try_recv().unwrap().done, 10_035);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
