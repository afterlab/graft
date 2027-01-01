//! Bringing a model file of the user's into Graft's model folders, and finding the file a workflow means
//! (contract: core-api.md §12).

use graft_graph::Origin;
use graft_registry::{ModelEntry, ModelQuery};
use graft_types::{ArchId, ModelKind};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// What [`crate::EngineApi::find_models`] looks for.
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelFind {
    #[serde(default)]
    pub query: ModelQuery,
    /// A model's name as a workflow has it: only files that could be it, the surest first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolve: Option<String>,
    /// Look at the folders again first.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rescan: bool,
}

/// How sure it is that a file is the one a workflow names.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ModelMatch {
    /// The same content, or the same name and kind and nothing that speaks against it. Only this is filled in by itself.
    Exact,
    /// The same family and kind, and a name close to it.
    Compatible,
    /// Only the name is close.
    Similar,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FoundModel {
    pub model: ModelEntry,
    /// With [`ModelFind::resolve`].
    #[serde(default, rename = "match", skip_serializing_if = "Option::is_none")]
    pub fits: Option<ModelMatch>,
}

/// How a model file gets into the folder.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ImportHow {
    #[default]
    Copy,
    /// The file leaves its place.
    Move,
    /// The file stays where it is.
    Link,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportModel {
    /// One file, by its whole path.
    pub path: PathBuf,
    /// Needed when the file does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// One of [`ImportReport::folders`]; the one for its kind when left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder: Option<PathBuf>,
    /// The file's new name; its own when left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub how: ImportHow,
    /// Ask the user and do it. Without it nothing changes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub start: bool,
    pub origin: Origin,
}

/// What the file is and where it would go; after `start` what became of it.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportReport {
    pub found: ImportFound,
    /// Where it can go, the best first.
    pub folders: Vec<ImportFolder>,
    /// The same file, when it is here already: nothing needs to be brought in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub same: Vec<ModelEntry>,
    /// The name it gets in the folder.
    pub name: String,
    /// The model as Graft lists it now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelEntry>,
    /// A long copy goes on in the background: its id in `list_preparations`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preparation: Option<String>,
}

/// What a model file says about itself.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportFound {
    pub kind: Option<ModelKind>,
    pub arch: Option<ArchId>,
    pub dtype: Option<String>,
    pub size: u64,
    /// A pickle file: it was not opened, and it can run code when it is loaded.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub can_run_code: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImportFolder {
    pub path: PathBuf,
    pub kind: ModelKind,
    pub free_bytes: Option<u64>,
}
