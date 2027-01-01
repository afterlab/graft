//! The run options (notifications, keep awake, run on change), kept in `run-options.json` in the data folder.

use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct RunOptions {
    /// A short chime when the queue is done.
    pub sound: bool,
    /// An OS notification when the queue is done.
    pub notification: bool,
    /// Notify only while Graft is not the window in front.
    pub only_in_background: bool,
    /// Keep the computer from sleeping while a run goes.
    pub keep_awake: bool,
    /// Run the workflow again a moment after an edit.
    pub run_on_change: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            sound: true,
            notification: true,
            only_in_background: true,
            keep_awake: true,
            run_on_change: false,
        }
    }
}

/// The options and their file. Whoever asks first reads the file, so no order of the start-up can put the defaults
/// in its place.
struct Kept {
    find: fn() -> PathBuf,
    file: OnceLock<PathBuf>,
    state: Mutex<Option<RunOptions>>,
}

static KEPT: Kept =
    Kept::new(|| crate::layout_store::resolve_data_dir(None).join("run-options.json"));

impl Kept {
    const fn new(find: fn() -> PathBuf) -> Self {
        Self {
            find,
            file: OnceLock::new(),
            state: Mutex::new(None),
        }
    }

    fn with<R>(&self, f: impl FnOnce(&mut RunOptions, &Path) -> R) -> R {
        let path = self.file.get_or_init(self.find);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let options = state.get_or_insert_with(|| {
            let text = std::fs::read_to_string(path).ok();
            text.and_then(|t| serde_json::from_str(&t).ok())
                .unwrap_or_default()
        });
        f(options, path)
    }

    fn update(&self, change: impl FnOnce(&mut RunOptions)) -> std::io::Result<()> {
        self.with(|options, path| {
            change(options);
            store(path, options)
                .inspect_err(|e| tracing::warn!("could not save the run options: {e}"))
        })
    }
}

pub(crate) fn get() -> RunOptions {
    KEPT.with(|options, _| options.clone())
}

/// Change the options and save them. They hold until Graft quits also when they could not be saved.
pub(crate) fn update(change: impl FnOnce(&mut RunOptions)) -> std::io::Result<()> {
    KEPT.update(change)
}

/// Replaces the file as a whole: a disk that is full leaves the old options, not half a file.
fn store(path: &Path, options: &RunOptions) -> std::io::Result<()> {
    graft_types::fs_util::write_atomic(path, &serde_json::to_vec_pretty(options)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writing over the file itself would empty it first: with no space left the options are then lost.
    #[test]
    fn the_run_options_are_replaced_as_a_whole() {
        let dir = std::env::temp_dir().join(format!("graft-run-options-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, old) = (dir.join("run-options.json"), dir.join("old"));
        std::fs::write(&path, "old").unwrap();
        std::fs::hard_link(&path, &old).unwrap();
        store(&path, &RunOptions::default()).unwrap();
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "old");
        assert!(std::fs::read_to_string(&path).unwrap().contains("sound"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The Run menu asks for an option before anything else of the start-up ran (0.1.4 then showed the defaults for
    /// the whole session, and wrote them over the file at the next change).
    #[test]
    fn whoever_asks_first_gets_what_the_file_says() {
        fn file() -> PathBuf {
            std::env::temp_dir().join(format!("graft-first-ask-{}.json", std::process::id()))
        }
        std::fs::write(file(), r#"{"sound":false,"keep_awake":false}"#).unwrap();
        let kept = Kept::new(file);
        let first = kept.with(|o, _| o.clone());
        assert!(!first.sound && !first.keep_awake && first.notification);
        kept.update(|o| o.run_on_change = true).unwrap();
        let after = Kept::new(file).with(|o, _| o.clone());
        assert_eq!(
            after,
            RunOptions {
                run_on_change: true,
                ..first
            }
        );
        std::fs::remove_file(file()).unwrap();
    }
}
