//! A debounced recursive folder watcher shared by the model and plugin registries.

use crate::RegistryError;
use notify::{EventKind, RecommendedWatcher, RecursiveMode, Watcher, event::ModifyKind};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// While changes go on without a pause they are told at the latest after this many quiet times.
const LATEST: u32 = 20;

/// Calls `on_change` with the (filtered) changed paths once those have been quiet for `debounce`, or after twenty times
/// as long when they do not stop. What the filter leaves out counts for nothing. The list is empty when the system lost
/// count of the changes.
/// Dropping the watcher stops the thread.
pub struct FolderWatcher {
    watcher: Option<RecommendedWatcher>,
    tell: Option<Sender<Heard>>,
    /// The watched folders, and whether they are still heard: not once they went away or got another name.
    folders: Arc<Mutex<BTreeMap<PathBuf, bool>>>,
    thread: Option<JoinHandle<()>>,
}

enum Heard {
    Event(notify::Result<notify::Event>),
    /// Somebody else saw this change.
    Changed(PathBuf),
}

impl FolderWatcher {
    pub fn start(
        paths: &[PathBuf],
        debounce: Duration,
        filter: impl Fn(&Path) -> bool + Send + 'static,
        on_change: impl FnMut(Vec<PathBuf>) + Send + 'static,
    ) -> Result<Self, RegistryError> {
        let (tell, heard) = mpsc::channel::<Heard>();
        let (tx, folders) = (
            tell.clone(),
            Arc::<Mutex<BTreeMap<PathBuf, bool>>>::default(),
        );
        let known = folders.clone();
        let watcher = notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
            let mut known = known.lock().expect("watched folders");
            for path in ended(&event) {
                if let Some(heard) = known.get_mut(path) {
                    *heard = false;
                }
            }
            drop(known);
            let _ = tx.send(Heard::Event(event));
        })
        .map_err(|e| RegistryError::Watch {
            path: PathBuf::new(),
            message: e.to_string(),
        })?;
        let thread = std::thread::Builder::new()
            .name("graft-folder-watch".into())
            .spawn(move || settle(&heard, debounce, filter, on_change))
            .map_err(RegistryError::Io)?;
        let mut all = Self {
            watcher: Some(watcher),
            tell: Some(tell),
            folders,
            thread: Some(thread),
        };
        for p in paths {
            all.add(p)?;
        }
        Ok(all)
    }

    /// Watches one more folder.
    pub(crate) fn add(&mut self, path: &Path) -> Result<(), RegistryError> {
        let Some(watcher) = &mut self.watcher else {
            return Ok(());
        };
        let set = |heard| {
            let mut folders = self.folders.lock().expect("watched folders");
            folders.insert(path.to_path_buf(), heard);
        };
        set(true);
        watcher.watch(path, RecursiveMode::Recursive).map_err(|e| {
            set(false);
            RegistryError::Watch {
                path: path.to_path_buf(),
                message: e.to_string(),
            }
        })
    }

    /// Whether changes in a folder that was added are heard.
    pub(crate) fn hears(&self, path: &Path) -> bool {
        let folders = self.folders.lock().expect("watched folders");
        folders.get(path).copied().unwrap_or(false)
    }

    /// Stops watching a folder, also one that is not there any more.
    pub(crate) fn leave(&mut self, path: &Path) {
        if let Some(watcher) = &mut self.watcher {
            let _ = watcher.unwatch(path);
        }
        let mut folders = self.folders.lock().expect("watched folders");
        folders.remove(path);
    }

    /// As if a change at `path` had been heard.
    pub(crate) fn changed(&self, path: &Path) {
        if let Some(tell) = &self.tell {
            let _ = tell.send(Heard::Changed(path.to_path_buf()));
        }
    }
}

/// The paths nothing is heard from after this, if they are watched ones: gone, renamed, or the system gave up on them.
fn ended(event: &notify::Result<notify::Event>) -> &[PathBuf] {
    let gone = |kind| {
        matches!(
            kind,
            EventKind::Remove(_) | EventKind::Modify(ModifyKind::Name(_))
        )
    };
    match event {
        Ok(e) if gone(e.kind) => &e.paths,
        Ok(_) => &[],
        Err(e) => &e.paths,
    }
}

/// Until nobody can tell anything any more: waits for a change that counts, then for the quiet after it.
fn settle(
    heard: &Receiver<Heard>,
    debounce: Duration,
    filter: impl Fn(&Path) -> bool,
    mut on_change: impl FnMut(Vec<PathBuf>),
) {
    let mut pending: BTreeSet<PathBuf> = BTreeSet::new();
    // When the first and the last of the changes that wait came.
    let mut since: Option<(Instant, Instant)> = None;
    loop {
        let next = match since {
            None => heard.recv().map_err(|_| RecvTimeoutError::Disconnected),
            Some((first, last)) => {
                let due = (last + debounce).min(first + debounce * LATEST);
                match due.saturating_duration_since(Instant::now()) {
                    Duration::ZERO => Err(RecvTimeoutError::Timeout),
                    left => heard.recv_timeout(left),
                }
            }
        };
        let counts = match next {
            // Reading a file is not a change: a scan that reads the headers it watches would otherwise wake itself up forever.
            Ok(Heard::Event(Ok(event))) if matches!(event.kind, EventKind::Access(_)) => false,
            Ok(Heard::Event(Ok(event))) => {
                let lost_count = event.need_rescan();
                let mut ours = event.paths.into_iter().filter(|p| filter(p)).peekable();
                let any = ours.peek().is_some();
                pending.extend(ours);
                any || lost_count
            }
            Ok(Heard::Event(Err(_))) => false,
            Ok(Heard::Changed(path)) => {
                pending.insert(path);
                true
            }
            Err(RecvTimeoutError::Timeout) => {
                since = None;
                on_change(std::mem::take(&mut pending).into_iter().collect());
                false
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        if counts {
            let now = Instant::now();
            since = Some((since.map_or(now, |(first, _)| first), now));
        }
    }
}

impl Drop for FolderWatcher {
    fn drop(&mut self) {
        // Without the watcher and the sender the channel closes, which ends the thread.
        self.watcher.take();
        self.tell.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
#[path = "watch_tests.rs"]
mod tests;
