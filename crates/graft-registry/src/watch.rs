//! A debounced recursive folder watcher shared by the model and plugin registries.

use crate::RegistryError;
use notify::{RecommendedWatcher, RecursiveMode, Watcher};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::mpsc::{self, RecvTimeoutError},
    thread::JoinHandle,
    time::Duration,
};

/// Calls `on_change` with the (filtered) changed paths once events have been quiet for `debounce`.
/// Dropping the watcher stops the thread.
pub struct FolderWatcher {
    watcher: Option<RecommendedWatcher>,
    thread: Option<JoinHandle<()>>,
}

impl FolderWatcher {
    pub fn start(
        paths: &[PathBuf],
        debounce: Duration,
        filter: impl Fn(&Path) -> bool + Send + 'static,
        mut on_change: impl FnMut(Vec<PathBuf>) + Send + 'static,
    ) -> Result<Self, RegistryError> {
        let (tx, rx) = mpsc::channel::<notify::Result<notify::Event>>();
        let mut watcher = notify::recommended_watcher(move |ev| {
            let _ = tx.send(ev);
        })
        .map_err(|e| RegistryError::Watch {
            path: PathBuf::new(),
            message: e.to_string(),
        })?;
        for p in paths {
            watcher
                .watch(p, RecursiveMode::Recursive)
                .map_err(|e| RegistryError::Watch {
                    path: p.clone(),
                    message: e.to_string(),
                })?;
        }
        let thread = std::thread::Builder::new()
            .name("graft-folder-watch".into())
            .spawn(move || {
                let mut pending: BTreeSet<PathBuf> = BTreeSet::new();
                loop {
                    let wait = if pending.is_empty() {
                        Duration::from_secs(3600)
                    } else {
                        debounce
                    };
                    match rx.recv_timeout(wait) {
                        // Reading a file is not a change: a scan that reads the headers it watches would otherwise wake itself up forever.
                        Ok(Ok(event)) if matches!(event.kind, notify::EventKind::Access(_)) => {}
                        Ok(Ok(event)) => {
                            pending.extend(event.paths.into_iter().filter(|p| filter(p)))
                        }
                        Ok(Err(_)) => {}
                        Err(RecvTimeoutError::Timeout) if !pending.is_empty() => {
                            on_change(std::mem::take(&mut pending).into_iter().collect())
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }
            })
            .map_err(RegistryError::Io)?;
        Ok(Self {
            watcher: Some(watcher),
            thread: Some(thread),
        })
    }
}

impl Drop for FolderWatcher {
    fn drop(&mut self) {
        // Dropping the watcher closes the channel, which ends the thread.
        self.watcher.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
