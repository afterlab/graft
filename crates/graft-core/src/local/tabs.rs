//! Workflows beside each other: copies, files of other programs, what is different, closing without losing work.

use super::LocalEngine;
use crate::{CompareWith, Compared, DocId, OpenedFile, PutAway, Result, SavedWorkflow, not_built};
use std::path::PathBuf;

impl LocalEngine {
    pub(super) async fn open_file(&self, _path: PathBuf) -> Result<OpenedFile> {
        Err(not_built("open_workflow"))
    }

    pub(super) async fn copied(&self, _doc: DocId) -> Result<DocId> {
        Err(not_built("copy_document"))
    }

    pub(super) async fn compare(&self, _doc: DocId, _with: CompareWith) -> Result<Compared> {
        Err(not_built("compare_document"))
    }

    pub(super) async fn saved_workflows(&self) -> Result<Vec<SavedWorkflow>> {
        Err(not_built("list_workflows"))
    }

    pub(super) async fn close_and_keep(&self, _doc: DocId) -> Result<PutAway> {
        Err(not_built("put_away"))
    }
}
