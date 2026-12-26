//! Structured progress of one environment build, read from uv's output lines: the Python download,
//! then per step (PyTorch, other packages) the bytes of the packages uv reports as downloaded
//! against the sizes in the environment's own lock, then the install.

use super::setup::{SetupProgress, StepKey, StepState};
use super::{EnvId, EnvManager, plan::normalize, sizes};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Mutex,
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
    state: Mutex<State>,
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
            state: Mutex::new(state),
        }
    }

    fn send(&self, step: StepKey, state: StepState, g: &Group, current: Option<String>) {
        self.mgr.report(SetupProgress {
            env: Some(self.env.clone()),
            step,
            state,
            done: g.done,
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
    }
}
