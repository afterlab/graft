//! Recipes: the starter templates tagged `recipe` (upscale, vary, refine, face fix). A picture's menu in the
//! Outputs panel lists them, and so does an output node's context menu once the node has shown an image;
//! picking one opens it as a new workflow with that image wired into its image input. The recipes are ordinary
//! templates in `assets/templates/` (a template joins the list by carrying the tag), so they show in the
//! Templates panel too.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use gpui_kit::*;
use graft_engine::{OutputKind, OutputRecord};
use graft_graph::{GraphDoc, Input};
use graft_registry::ModelEntry;
use graft_types::{InPortRef, NodeTypeRef, PortName};

use crate::mounts::Section;
use crate::start::templates::{Template, templates};

/// The tag that makes a template a recipe.
pub const TAG: &str = "recipe";

/// The interface input a recipe reads its image through; without one, its first Load Image node's `file`.
const IMAGE_INPUT: &str = "image";

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// The recipe templates in file-name order (parsed once).
pub fn recipes() -> &'static [Template] {
    static RECIPES: OnceLock<Vec<Template>> = OnceLock::new();
    RECIPES.get_or_init(|| {
        templates()
            .into_iter()
            .filter(|t| t.tags.iter().any(|g| g.eq_ignore_ascii_case(TAG)))
            .collect()
    })
}

/// The start of a recipe's file name; what follows says what it does (`recipe-face-fix`).
const FILE_PREFIX: &str = "recipe-";

/// The menu label of recipe `ix`: the action in its file name ("Face fix"), since a menu on a picture says what
/// happens to it. The workflow's own title names its model first, for the Templates panel.
pub fn title(ix: usize) -> String {
    recipes().get(ix).map(label).unwrap_or_default()
}

fn label(recipe: &Template) -> String {
    let Some(action) = recipe.name.strip_prefix(FILE_PREFIX) else {
        return recipe.title.clone();
    };
    let action = action.replace('-', " ");
    let mut letters = action.chars();
    letters.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(letters).collect()
    })
}

/// The image an output node produced that a recipe should read: a saved file before a preview, the first of a
/// batch, and only a file that still exists.
pub fn pick_image(records: &[OutputRecord]) -> Option<PathBuf> {
    records
        .iter()
        .filter(|r| r.mime.starts_with("image/") && r.path.is_file())
        .min_by_key(|r| (!matches!(r.kind, OutputKind::Saved), r.index))
        .map(|r| r.path.clone())
}

/// Recipe `ix` as a new document reading `image`: model slots filled from `models` as for any template, then
/// every input the recipe's `image` interface input binds (else its first Load Image node's `file`) set to the
/// file. `None` when the recipe does not exist or has no image input.
pub fn open(ix: usize, image: &Path, models: &[ModelEntry]) -> Option<GraphDoc> {
    let recipe = recipes().get(ix)?;
    let mut graph = recipe.instantiate(models);
    let mut targets: Vec<InPortRef> = graph
        .interface
        .inputs
        .iter()
        .filter(|i| i.port.name.as_str() == IMAGE_INPUT)
        .flat_map(|i| i.bind.iter().cloned())
        .collect();
    if targets.is_empty() {
        let first = graph
            .nodes
            .iter()
            .find(|(_, n)| is_load_image(&n.ty))
            .map(|(id, _)| id.clone());
        targets.extend(first.map(|node| InPortRef {
            node,
            port: PortName::new("file"),
        }));
    }
    let value = serde_json::json!({ "path": image.to_string_lossy() });
    let mut wired = 0;
    for target in &targets {
        if let Some(node) = graph.nodes.get_mut(&target.node) {
            node.inputs.insert(
                target.port.clone(),
                Input::Const {
                    value: value.clone(),
                },
            );
            wired += 1;
        }
    }
    if wired == 0 {
        tracing::warn!("recipe {} has no image input", recipe.name);
        return None;
    }
    if let Some(name) = image.file_name() {
        graph.meta.title = format!("{}: {}", title(ix), name.to_string_lossy());
    }
    tracing::info!("recipe {} opened with {}", recipe.name, image.display());
    Some(graph)
}

fn is_load_image(ty: &NodeTypeRef) -> bool {
    matches!(ty, NodeTypeRef::Plugin { plugin, name, .. } if plugin.as_str() == "graft.core" && name == "LoadImage")
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{label, open, recipes, title};

    fn labels() -> Vec<String> {
        (0..recipes().len()).map(title).collect()
    }

    #[test]
    fn menus_name_the_action_and_the_panel_the_workflow() {
        assert_eq!(labels(), ["Face fix", "Refine", "Upscale", "Vary"]);
        for recipe in recipes() {
            assert_eq!(recipe.title, recipe.graph.meta.title);
            assert_ne!(recipe.title, label(recipe), "the panel's title");
        }
    }

    #[test]
    fn a_recipe_opens_under_its_action_and_the_picture() {
        for (ix, label) in labels().iter().enumerate() {
            let graph = open(ix, Path::new("/pictures/harbour.png"), &[]).expect("an image input");
            assert_eq!(graph.meta.title, format!("{label}: harbour.png"));
        }
    }

    #[test]
    fn a_recipe_without_the_file_prefix_goes_by_its_title() {
        let mut recipe = recipes()[0].clone();
        recipe.name = "relight".into();
        recipe.title = "Relight".into();
        assert_eq!(label(&recipe), "Relight");
    }
}
