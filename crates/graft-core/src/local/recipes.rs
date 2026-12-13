//! The recipes folder: graphs with `meta.recipe` published as one-form tools (MCP
//! `recipe_<slug>`). The folder is watched; a change clears the cache and sends `RecipesChanged`.

use super::LocalEngine;
use crate::{CoreError, EngineEvent, RecipeInfo, Result, hub::EventHub, util::lock};
use graft_graph::GraphDoc;
use graft_registry::FolderWatcher;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

pub(crate) struct RecipeBook {
    dir: PathBuf,
    cache: Mutex<Option<Vec<(RecipeInfo, bool)>>>,
}

impl RecipeBook {
    pub fn new(dir: PathBuf) -> Self {
        Self {
            dir,
            cache: Mutex::new(None),
        }
    }

    pub(crate) fn invalidate(&self) {
        *lock(&self.cache) = None;
    }

    /// Every recipe in the folder, published or not, with its `publish` flag.
    fn all(&self) -> Vec<(RecipeInfo, bool)> {
        let mut cache = lock(&self.cache);
        cache.get_or_insert_with(|| scan(&self.dir)).clone()
    }

    pub fn published(&self) -> Vec<RecipeInfo> {
        self.all()
            .into_iter()
            .filter(|(_, publish)| *publish)
            .map(|(info, _)| info)
            .collect()
    }

    pub fn find(&self, slug: &str) -> Option<RecipeInfo> {
        self.all()
            .into_iter()
            .map(|(info, _)| info)
            .find(|r| r.slug == slug)
    }
}

fn is_graph_file(path: &Path) -> bool {
    let visible = !path
        .file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with('.'));
    visible
        && (graft_types::docfile::is_workflow_file(path)
            || path.extension().is_some_and(|e| e == "json"))
}

fn scan(dir: &Path) -> Vec<(RecipeInfo, bool)> {
    let Ok(read) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = read
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_graph_file(p))
        .collect();
    paths.sort();
    let mut out: Vec<(RecipeInfo, bool)> = Vec::new();
    for path in paths {
        let doc = match std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|t| GraphDoc::load(&t).map_err(|e| e.to_string()))
        {
            Ok(doc) => doc,
            Err(e) => {
                tracing::warn!("recipes: {}: {e}", path.display());
                continue;
            }
        };
        let Some(recipe) = doc.meta.recipe.clone() else {
            continue;
        };
        if out.iter().any(|(r, _)| r.slug == recipe.slug) {
            tracing::warn!(
                "recipes: {}: slug {:?} is already used by another recipe; skipped",
                path.display(),
                recipe.slug
            );
            continue;
        }
        let title = if doc.meta.title.is_empty() {
            recipe.slug.clone()
        } else {
            doc.meta.title.clone()
        };
        let description = if recipe.description.is_empty() {
            doc.meta.description.clone()
        } else {
            recipe.description.clone()
        };
        out.push((
            RecipeInfo {
                slug: recipe.slug,
                title,
                description,
                path,
                interface: doc.interface.clone(),
            },
            recipe.publish,
        ));
    }
    out
}

impl LocalEngine {
    pub(super) fn start_recipe_watcher(
        &self,
    ) -> std::result::Result<FolderWatcher, graft_registry::RegistryError> {
        let dir = self.recipes.dir.clone();
        std::fs::create_dir_all(&dir)?;
        let (book, hub): (Arc<RecipeBook>, Arc<EventHub>) =
            (self.recipes.clone(), self.hub.clone());
        FolderWatcher::start(
            &[dir],
            Duration::from_millis(300),
            is_graph_file,
            move |_| {
                book.invalidate();
                hub.publish(EngineEvent::RecipesChanged);
            },
        )
    }

    /// The recipes with `meta.recipe.publish`, in file-name order.
    pub(crate) fn recipes(&self) -> Vec<RecipeInfo> {
        self.recipes.published()
    }

    /// A recipe's graph, read fresh from its file.
    pub(crate) fn recipe_graph(&self, slug: &str) -> Result<(GraphDoc, PathBuf)> {
        let info = self.recipes.find(slug).ok_or_else(|| CoreError::Other {
            message: format!("no recipe {slug:?} in the recipes folder"),
        })?;
        Ok((super::docs::read_graph(&info.path)?, info.path))
    }
}
