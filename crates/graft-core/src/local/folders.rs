//! The folders a running engine writes to and searches, changed from Preferences and used at once: the outputs
//! folder, the download folder and the model folders.

use super::LocalEngine;
use crate::{Config, EngineEvent, save_folders, util::lock};
use graft_registry::{ModelQuery, ModelRoot};
use graft_types::folder;
use std::path::{Path, PathBuf};

pub(crate) struct Folders {
    /// Where models are downloaded.
    downloads: PathBuf,
    /// The model folders the user listed.
    listed: Vec<ModelRoot>,
    /// Where workflows are kept.
    workflows: PathBuf,
    /// The outputs folder in use: its `merges` folder is searched for models.
    outputs: PathBuf,
    /// The `merges` folders of other outputs folders (a project's) that merged checkpoints were saved into.
    merges: Vec<PathBuf>,
    problems: FolderProblems,
}

/// Where Merge Checkpoints and Bake LoRAs save when their folder is empty: `merges` in the outputs folder.
pub const MERGES_FOLDER: &str = "merges";

/// Why a configured folder is not the one in use: it could not be opened at the start, so Graft's own one is.
#[derive(Clone, Debug, Default)]
pub struct FolderProblems {
    pub outputs: Option<String>,
    pub downloads: Option<String>,
}

impl Folders {
    /// Opens the configured folders. One that cannot be written to (a drive that is gone) is replaced by
    /// Graft's own in `config`, so the engine starts.
    pub fn open(config: &mut Config) -> Self {
        let mut problems = FolderProblems::default();
        if let Err(e) = folder::ready(&config.outputs_dir) {
            config.outputs_dir = config.data_dir.join("outputs");
            problems.outputs = Some(fallback(&e, "Files are saved to", &config.outputs_dir));
        }
        if let Err(e) = folder::ready(&config.download_folder()) {
            config.models.download_dir = None;
            let own = config.own_models();
            problems.downloads = Some(fallback(&e, "Models are downloaded to", &own));
        }
        for dir in [&config.outputs_dir, &config.download_folder()] {
            let _ = std::fs::create_dir_all(dir);
        }
        for problem in [&problems.outputs, &problems.downloads]
            .into_iter()
            .flatten()
        {
            tracing::warn!("{problem}");
        }
        Self {
            downloads: config.download_folder(),
            listed: config.models.roots.clone(),
            workflows: config.workflows_folder(),
            outputs: config.outputs_dir.clone(),
            merges: save_folders::merge_folders(&config.ui_folder()),
            problems,
        }
    }

    pub fn roots(&self, config: &Config) -> Vec<ModelRoot> {
        let usual = self.outputs.join(MERGES_FOLDER);
        let merges: Vec<PathBuf> = std::iter::once(usual)
            .chain(self.merges.iter().cloned())
            .collect();
        config.model_roots(&self.listed, &self.downloads, &merges)
    }
}

fn fallback(error: &str, what: &str, own: &Path) -> String {
    format!("{error}. {what} {} instead.", own.display())
}

impl LocalEngine {
    /// Where workflows outside a project save their files.
    pub fn outputs_folder(&self) -> PathBuf {
        self.runtime.outputs_dir()
    }

    /// Runs that start from now on save into `dir` (checked by the caller: `graft_types::folder::accept`). The
    /// Outputs panel keeps listing the folder before it.
    pub fn set_outputs_folder(&self, dir: PathBuf) {
        let before = self.outputs_folder();
        {
            let mut folders = lock(&self.folders);
            folders.problems.outputs = None;
            folders.outputs = dir.clone();
        }
        self.search_model_folders();
        if before == dir {
            return;
        }
        if let Err(e) = save_folders::remember(&self.config.ui_folder(), &before) {
            tracing::warn!("the folder list of the Outputs panel: {e}");
        }
        tracing::info!("outputs folder: {}", dir.display());
        self.runtime.set_outputs_dir(dir);
        self.hub.publish(EngineEvent::FoldersChanged);
    }

    /// The folder workflows are saved in unless another one is chosen. It may not be there yet.
    pub fn workflows_folder(&self) -> PathBuf {
        lock(&self.folders).workflows.clone()
    }

    /// New workflows are saved in `dir` from now on. The files in the folder before it stay there.
    pub fn set_workflows_folder(&self, dir: PathBuf) {
        lock(&self.folders).workflows = dir;
        self.hub.publish(EngineEvent::FoldersChanged);
    }

    /// Where models are downloaded.
    pub fn download_folder(&self) -> PathBuf {
        lock(&self.folders).downloads.clone()
    }

    /// Downloads that start from now on go to `dir` (checked by the caller), which is searched for models like
    /// the others. The folder before it stays searched: when it holds models and is not searched anyway it joins
    /// the model folders, and is returned for the config.
    pub fn set_download_folder(&self, dir: PathBuf) -> Option<ModelRoot> {
        let kept = {
            let mut folders = lock(&self.folders);
            folders.problems.downloads = None;
            if folders.downloads == dir {
                return None;
            }
            let before = std::mem::replace(&mut folders.downloads, dir);
            let searched = folders.roots(&self.config);
            let has_models = || {
                let models = self.models.list(&ModelQuery::default());
                models.iter().any(|m| m.path.starts_with(&before))
            };
            let kept = (!searched.iter().any(|r| folder::same(&r.path, &before)) && has_models())
                .then(|| ModelRoot {
                    path: before,
                    layout: Default::default(),
                    read_only: true,
                });
            folders.listed.extend(kept.clone());
            tracing::info!("download folder: {}", folders.downloads.display());
            kept
        };
        self.search_model_folders();
        self.hub.publish(EngineEvent::FoldersChanged);
        kept
    }

    /// The configured folders that could not be opened at the start and were not changed since.
    pub fn folder_problems(&self) -> FolderProblems {
        lock(&self.folders).problems.clone()
    }

    /// The model folders the user listed (the download folder too, when it is one of them).
    pub fn model_folders(&self) -> Vec<ModelRoot> {
        lock(&self.folders).listed.clone()
    }

    /// Replaces the listed model folders, rescans them and watches the new set. The Models panel and pickers
    /// update through `ModelsChanged`.
    pub fn set_model_folders(&self, listed: Vec<ModelRoot>) {
        lock(&self.folders).listed = listed;
        self.search_model_folders();
    }

    fn search_model_folders(&self) {
        self.use_model_roots();
        self.spawn_model_scan();
    }

    fn use_model_roots(&self) {
        let roots = lock(&self.folders).roots(&self.config);
        self.models.set_roots(roots);
        self.watch_models();
    }

    /// A job ended: when it saved checkpoints (a merge node says so in the file's metadata, `model_file`), the model
    /// folders are scanned before this returns, and the default `merges` folder (`model_root`) joins them.
    pub(crate) async fn checkpoints_saved(&self, outputs: &[graft_engine::OutputRecord]) {
        let made = |o: &&graft_engine::OutputRecord| {
            o.kind == graft_engine::OutputKind::Saved
                && o.meta.get("model_file").is_some_and(|v| v == true)
        };
        if !outputs.iter().any(|o| made(&o)) {
            return;
        }
        let roots: std::collections::BTreeSet<PathBuf> = outputs
            .iter()
            .filter(made)
            .filter_map(|o| Some(PathBuf::from(o.meta.get("model_root")?.as_str()?)))
            .collect();
        self.use_merged_checkpoints(&roots.into_iter().collect::<Vec<_>>())
            .await;
    }

    /// Merged or baked checkpoints were saved: their `merges` folders (`dirs`, when the node used its default)
    /// are searched for models from now on and kept for the next start, and the folders are scanned before this
    /// returns, so the files are in the pickers when the run is seen to end.
    pub(crate) async fn use_merged_checkpoints(&self, dirs: &[PathBuf]) {
        for dir in dirs {
            let new = {
                let mut folders = lock(&self.folders);
                let new = !folders.merges.iter().any(|d| folder::same(d, dir));
                if new {
                    folders.merges.push(dir.clone());
                }
                new
            };
            if new && let Err(e) = save_folders::remember_merges(&self.config.ui_folder(), dir) {
                tracing::warn!("the merge folders: {e}");
            }
        }
        // The folder may have been made by this very run.
        self.use_model_roots();
        if let Err(e) = self.scan_models().await {
            tracing::warn!("model scan: {e}");
        }
    }
}

#[cfg(test)]
#[path = "folders_tests.rs"]
mod tests;
