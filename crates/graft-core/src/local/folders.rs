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
    problems: FolderProblems,
}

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
            problems,
        }
    }

    pub fn roots(&self, config: &Config) -> Vec<ModelRoot> {
        config.model_roots(&self.listed, &self.downloads)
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
        lock(&self.folders).problems.outputs = None;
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

    /// Replaces the listed model folders, rescans them and watches the new set. The Models dialog and pickers
    /// update through `ModelsChanged`.
    pub fn set_model_folders(&self, listed: Vec<ModelRoot>) {
        lock(&self.folders).listed = listed;
        self.search_model_folders();
    }

    fn search_model_folders(&self) {
        let roots = lock(&self.folders).roots(&self.config);
        self.models.set_roots(roots);
        self.watch_models();
        self.spawn_model_scan();
    }
}

#[cfg(test)]
#[path = "folders_tests.rs"]
mod tests;
