//! What made each output: whether that is also written beside it (`[outputs] details_file`, Preferences > General), and
//! the details files of older versions, which the user can have tidied up. Reading it is
//! [`graft_engine::records::details`].

use super::LocalEngine;
use crate::{project, save_folders};
use graft_engine::{Records, manifest::sidecar_path};
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

/// The clean-up of records whose outputs are gone waits until Graft has started, and comes again in a long session.
const CLEAN_UP_AFTER: Duration = Duration::from_secs(60);
const CLEAN_UP_EVERY: Duration = Duration::from_secs(12 * 3600);
/// Files that go to the trash together.
const AT_ONCE: usize = 50;

/// The details files beside outputs that [`LocalEngine::tidy_details`] would take in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OldDetails {
    /// The outputs they lie beside.
    pub outputs: Vec<PathBuf>,
    /// The details files together.
    pub bytes: u64,
    /// The folders they are in.
    pub folders: usize,
}

/// What came of tidying up.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TidiedDetails {
    /// How many went to the trash, and their size.
    pub files: usize,
    pub bytes: u64,
    /// The outputs whose details file stayed, each with the reason.
    pub stayed: Vec<(PathBuf, String)>,
    /// It was stopped; the rest is as it was.
    pub stopped: bool,
}

impl LocalEngine {
    /// Graft's own records of what made each output.
    pub fn records(&self) -> &Arc<Records> {
        self.runtime.records()
    }

    /// Whether runs write a details file beside each output.
    pub fn details_file(&self) -> bool {
        self.records().beside()
    }

    /// From the next run on. The config file is the caller's to write.
    pub fn set_details_file(&self, on: bool) {
        self.records().set_beside(on);
    }

    /// The details files beside the outputs in the folders Graft knows: the outputs folder, every project's, and those it
    /// saved into. It looks at the disk: off the UI thread.
    pub fn old_details(&self) -> OldDetails {
        let ui = self.config.ui_folder();
        let projects = project::registered(&ui).into_iter();
        let mut dirs = vec![self.outputs_folder()];
        dirs.extend(projects.map(|p| p.path.join(project::OUTPUTS)));
        dirs.extend(save_folders::remembered(&ui));
        let mut found = OldDetails::default();
        let mut seen = std::collections::HashSet::new();
        for dir in dirs {
            let real = graft_types::fs_util::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
            if !seen.insert(real) {
                continue;
            }
            let before = found.outputs.len();
            for output in crate::marks::candidates(&dir) {
                let file = sidecar_path(&output);
                if output.is_file() && is_manifest(&file) {
                    found.bytes += file.metadata().map_or(0, |m| m.len());
                    found.outputs.push(output);
                }
            }
            found.folders += usize::from(found.outputs.len() > before);
        }
        found
    }

    /// Takes the details file beside each of `outputs` into Graft's records and, when it reads back the same, hands it to
    /// `trash`. `go` hears how many are done and ends the work with `false`. The user asked for it and said yes; it reads
    /// every output: off the UI thread.
    pub fn tidy_details(
        &self,
        outputs: &[PathBuf],
        trash: &dyn Fn(&[PathBuf]) -> Result<(), String>,
        go: &dyn Fn(usize) -> bool,
    ) -> TidiedDetails {
        let mut done = TidiedDetails::default();
        let mut n = 0;
        for some in outputs.chunks(AT_ONCE) {
            let mut taken: Vec<(PathBuf, PathBuf, u64)> = Vec::new();
            for output in some {
                if !go(n) {
                    done.stopped = true;
                    break;
                }
                n += 1;
                let file = sidecar_path(output);
                match self.records().adopt(output) {
                    Ok(()) => {
                        let bytes = file.metadata().map_or(0, |m| m.len());
                        taken.push((output.clone(), file, bytes));
                    }
                    Err(why) => done.stayed.push((output.clone(), why)),
                }
            }
            let files: Vec<PathBuf> = taken.iter().map(|(_, f, _)| f.clone()).collect();
            let thrown = match files.is_empty() {
                true => Ok(()),
                false => trash(&files),
            };
            // A trash that failed may have taken some of them.
            for (output, file, bytes) in taken {
                if file.exists() {
                    let why = thrown.as_ref().err().cloned();
                    let why = why.unwrap_or_else(|| "it did not go to the trash".into());
                    done.stayed.push((output, why));
                } else {
                    done.files += 1;
                    done.bytes += bytes;
                }
            }
            if done.stopped {
                break;
            }
        }
        self.runtime.details_taken_in();
        go(n);
        done
    }

    pub(super) fn spawn_record_clean_up(&self) {
        let records = Arc::downgrade(self.records());
        self.handle.spawn(async move {
            tokio::time::sleep(CLEAN_UP_AFTER).await;
            while let Some(records) = records.upgrade() {
                match tokio::task::spawn_blocking(move || records.sweep()).await {
                    Ok(Ok(gone)) if gone.runs > 0 => {
                        tracing::info!(
                            "records of {} runs whose outputs are gone: removed",
                            gone.runs
                        );
                    }
                    Ok(Err(e)) => tracing::warn!("the records of outputs: {e}"),
                    _ => {}
                }
                tokio::time::sleep(CLEAN_UP_EVERY).await;
            }
        });
    }
}

/// Whether the file is a manifest of Graft's, by its first bytes: `format` comes first in every one it wrote.
fn is_manifest(file: &Path) -> bool {
    let mut start = Vec::new();
    let read = std::fs::File::open(file).and_then(|f| f.take(200).read_to_end(&mut start));
    read.is_ok() && String::from_utf8_lossy(&start).contains("\"graft.manifest\"")
}

#[cfg(test)]
#[path = "details_tests.rs"]
mod tests;
