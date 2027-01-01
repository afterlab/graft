//! Workflows beside each other: copies, files of other programs, and what is different (contract: core-api.md §12). Added
//! in 0.1.6.

use crate::DocId;
use graft_graph::{Changes, Revision};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// A workflow file that was opened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpenedFile {
    pub doc: DocId,
    /// Of a ComfyUI workflow: what could not be taken over, a line each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub left_out: Vec<String>,
}

/// A file of the workflows folder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SavedWorkflow {
    /// The name its tab would show.
    pub title: String,
    pub path: PathBuf,
    /// RFC 3339, UTC.
    pub modified: String,
}

/// What a document is compared with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CompareWith {
    Doc {
        doc: DocId,
    },
    File {
        path: PathBuf,
    },
    /// Its own file as it was saved last.
    Saved,
}

/// What is different: `changes` lead from the other workflow to this one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Compared {
    /// The revision of the document that was compared.
    pub revision: Revision,
    pub changes: Changes,
}

/// A document that was closed.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
pub struct PutAway {
    /// It had unsaved changes: Graft keeps them and offers them at its next start.
    pub kept: bool,
}
