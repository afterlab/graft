//! Changing the outputs folder and the download folder from the window (Preferences, the Models panel):
//! checked first, used at once, kept in the user's config file.

use gpui_kit::{App, PathPromptOptions, Task};
use graft_core::LocalEngine;
use graft_types::folder;
use std::path::{Path, PathBuf};

use crate::prefs::store;

pub const NOT_KEPT: &str =
    "This system names no config folder, so the change lasts until Graft quits.";

/// Saves go to the folder `text` names from now on (empty: Graft's own). The answer is the folder in use.
pub fn set_outputs(
    engine: &LocalEngine,
    config: Option<&Path>,
    text: &str,
) -> Result<PathBuf, String> {
    let chosen = folder::typed(text)
        .map(|_| folder::accept(text))
        .transpose()?;
    let dir = chosen
        .clone()
        .unwrap_or_else(|| engine.config.data_dir.join("outputs"));
    folder::ready(&dir)?;
    engine.set_outputs_folder(dir.clone());
    store::update(config.ok_or(NOT_KEPT)?, |doc| match &chosen {
        Some(p) => doc["outputs_dir"] = toml_edit::value(p.to_string_lossy().into_owned()),
        None => {
            doc.remove("outputs_dir");
        }
    })?;
    Ok(dir)
}

/// New workflows are saved in the folder `text` names from now on (empty: the default in the documents). It is made
/// at the first save.
pub fn set_workflows(
    engine: &LocalEngine,
    config: Option<&Path>,
    text: &str,
) -> Result<PathBuf, String> {
    let chosen = folder::typed(text)
        .map(|_| folder::accept(text))
        .transpose()?;
    let mut now = engine.config.clone();
    now.workflows_dir = chosen.clone();
    let dir = now.workflows_folder();
    engine.set_workflows_folder(dir.clone());
    store::update(config.ok_or(NOT_KEPT)?, |doc| match &chosen {
        Some(p) => doc["workflows_dir"] = toml_edit::value(p.to_string_lossy().into_owned()),
        None => {
            doc.remove("workflows_dir");
        }
    })?;
    Ok(dir)
}

/// Models are downloaded to the folder `text` names from now on (empty: Graft's own).
pub fn set_downloads(
    engine: &LocalEngine,
    config: Option<&Path>,
    text: &str,
) -> Result<PathBuf, String> {
    let chosen = folder::typed(text)
        .map(|_| folder::accept(text))
        .transpose()?;
    let dir = chosen.clone().unwrap_or_else(|| engine.config.own_models());
    folder::ready(&dir)?;
    let before = engine.set_download_folder(dir.clone());
    store::update(config.ok_or(NOT_KEPT)?, |doc| {
        store::set_path(doc, "models", "download_dir", chosen.as_deref());
        if let Some(root) = &before {
            store::add_root(doc, root);
        }
    })?;
    Ok(dir)
}

/// The system's folder dialog: the folder chosen, `None` when it was cancelled, or why it did not open.
pub fn pick(cx: &mut App) -> Task<Result<Option<PathBuf>, String>> {
    ask(false, "folder", cx)
}

/// The same for one file.
pub fn pick_file(cx: &mut App) -> Task<Result<Option<PathBuf>, String>> {
    ask(true, "file", cx)
}

fn ask(files: bool, what: &'static str, cx: &mut App) -> Task<Result<Option<PathBuf>, String>> {
    let picked = cx.prompt_for_paths(PathPromptOptions {
        files,
        directories: !files,
        multiple: false,
        prompt: Some("Choose".into()),
    });
    cx.spawn(async move |_| {
        let failed = |why: String| {
            format!("The {what} dialog did not open ({why}). Type the {what} instead.")
        };
        match picked.await {
            Ok(Ok(paths)) => Ok(paths.and_then(|p| p.into_iter().next())),
            Ok(Err(e)) => Err(failed(e.to_string())),
            Err(_) => Err(failed("no answer".into())),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_core::Config;

    #[test]
    fn a_folder_set_in_the_window_is_used_now_and_after_a_restart() {
        let dir = std::env::temp_dir().join(format!("graft-set-folders-{}", std::process::id()));
        let file = dir.join("config.toml");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&file, "# mine\n[models]\nroots = []\n").unwrap();
        let load = || {
            let layers = graft_core::config::Layers {
                user_file: Some(file.clone()),
                ..Default::default()
            };
            let mut config = Config::load_from(&layers).unwrap().0;
            config.data_dir = dir.join("data");
            config
        };
        let engine = LocalEngine::start(load(), true).unwrap();
        // As Explorer's "Copy as path" gives it.
        let (outputs, models) = (dir.join("My Outputs"), dir.join("My Models"));
        set_outputs(&engine, Some(&file), &format!("\"{}\"", outputs.display())).unwrap();
        set_downloads(&engine, Some(&file), &format!(" {}/ ", models.display())).unwrap();
        assert_eq!(
            (engine.outputs_folder(), engine.download_folder()),
            (outputs.clone(), models.clone())
        );

        // A folder that cannot be used changes nothing.
        assert!(set_downloads(&engine, Some(&file), "models").is_err());
        assert_eq!(engine.download_folder(), models);
        drop(engine);

        let engine = LocalEngine::start(load(), true).unwrap();
        assert_eq!(
            (engine.outputs_folder(), engine.download_folder()),
            (outputs, models)
        );
        assert!(std::fs::read_to_string(&file).unwrap().contains("# mine"));

        // Empty: Graft's own folders again.
        set_outputs(&engine, Some(&file), "").unwrap();
        set_downloads(&engine, Some(&file), " ").unwrap();
        assert_eq!(engine.outputs_folder(), dir.join("data").join("outputs"));
        assert!(!std::fs::read_to_string(&file).unwrap().contains("_dir"));
        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_download_folder_before_joins_the_model_folders_of_the_config() {
        let mut doc: toml_edit::DocumentMut =
            "[models]\nroots = [{ path = \"/a\" }]\n".parse().unwrap();
        let root = graft_registry::ModelRoot {
            path: "/b".into(),
            layout: Default::default(),
            read_only: true,
        };
        store::add_root(&mut doc, &root);
        let read: toml::Table = doc.to_string().parse().unwrap();
        let roots = read["models"]["roots"].as_array().unwrap();
        let paths: Vec<_> = roots.iter().map(|r| r["path"].as_str().unwrap()).collect();
        assert_eq!(paths, ["/a", "/b"]);
    }
}
