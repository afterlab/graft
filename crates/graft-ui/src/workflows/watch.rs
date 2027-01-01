//! Follows the folders of the Workflows tree on disk. On Linux every open folder is watched by itself (a watch on
//! a big folder with all below it would take thousands); the other systems watch a top folder whole, which costs
//! them nothing and, on Windows, keeps no folder inside it from being renamed.

use notify::event::ModifyKind;
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use super::scan::Found;

pub struct Watch {
    watcher: RecommendedWatcher,
    dirs: HashSet<PathBuf>,
}

/// Whether the tree may look different after this: something came, went or got another name, and it is not just
/// one of the files the tree does not show.
fn matters(e: &notify::Event) -> bool {
    let kind = match e.kind {
        EventKind::Access(_) => false,
        EventKind::Modify(kind) => matches!(kind, ModifyKind::Name(_) | ModifyKind::Any),
        _ => true,
    };
    kind && e
        .paths
        .iter()
        .any(|p| graft_types::docfile::is_workflow_file(p) || !p.is_file())
}

impl Watch {
    /// Calls `changed` from another thread at every change; none when the system has no watcher to give.
    pub fn new(changed: impl Fn() + Send + 'static) -> Option<Self> {
        let watcher = notify::recommended_watcher(move |e: notify::Result<notify::Event>| {
            if e.is_ok_and(|e| matters(&e)) {
                changed();
            }
        });
        match watcher {
            Ok(watcher) => Some(Self {
                watcher,
                dirs: HashSet::new(),
            }),
            Err(e) => {
                tracing::warn!("the workflow folders are not watched: {e}");
                None
            }
        }
    }

    /// Watches one folder, and not what is in the folders inside it.
    pub fn of_folder(dir: &Path, changed: impl Fn() + Send + 'static) -> Option<Self> {
        let mut watch = Self::new(changed)?;
        match watch.watcher.watch(dir, RecursiveMode::NonRecursive) {
            Ok(()) => Some(watch),
            Err(e) => {
                tracing::warn!("{} is not watched: {e}", dir.display());
                None
            }
        }
    }

    /// Watches the folders of `found`, and no others.
    pub fn follow(&mut self, found: &Found) {
        let each = cfg!(target_os = "linux");
        let now: HashSet<PathBuf> = match each {
            true => found.dirs.keys().filter(|d| d.is_dir()).cloned().collect(),
            false => found
                .roots
                .iter()
                .map(|r| r.path.clone())
                .filter(|d| d.is_dir())
                .collect(),
        };
        for gone in self.dirs.difference(&now) {
            let _ = self.watcher.unwatch(gone);
        }
        let mode = if each {
            RecursiveMode::NonRecursive
        } else {
            RecursiveMode::Recursive
        };
        self.dirs.retain(|d| now.contains(d));
        for dir in now {
            if self.dirs.contains(&dir) {
                continue;
            }
            match self.watcher.watch(&dir, mode) {
                Ok(()) => {
                    self.dirs.insert(dir);
                }
                Err(e) => tracing::warn!("{} is not watched: {e}", dir.display()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_change_made_outside_is_told() {
        let dir = std::env::temp_dir().join(format!("graft-watch-tree-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir = graft_types::docfile::canonical(&dir);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut watch = Watch::new(move || {
            tx.send(()).ok();
        })
        .expect("a watcher");
        let mut found = Found::default();
        found.roots.push(super::super::scan::Root {
            path: dir.clone(),
            name: String::new(),
            own: true,
            project: false,
        });
        found.dirs.insert(dir.clone(), Vec::new());
        watch.follow(&found);
        std::fs::write(dir.join("new.graft"), "{}").unwrap();
        assert!(
            rx.recv_timeout(Duration::from_secs(10)).is_ok(),
            "a new workflow"
        );
        std::thread::sleep(Duration::from_millis(300));
        while rx.try_recv().is_ok() {}
        std::fs::write(dir.join("picture.png"), "x").unwrap();
        assert!(
            rx.recv_timeout(Duration::from_millis(500)).is_err(),
            "not a file the tree shows"
        );
        std::fs::create_dir(dir.join("shots")).unwrap();
        assert!(
            rx.recv_timeout(Duration::from_secs(10)).is_ok(),
            "a new folder"
        );
        drop(watch);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
