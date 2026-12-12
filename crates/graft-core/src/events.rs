//! Engine events: document changes from any origin plus runtime events.

use crate::{ApprovalDecision, ApprovalRequest, DocId};
use graft_engine::RunEvent;
use graft_graph::{ChangeSet, Origin, Revision};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum EngineEvent {
    /// Agent edits appear live in the editor through this event.
    DocChanged { doc: DocId, revision: Revision, origin: Origin, label: Option<String>, changes: ChangeSet },
    DocOpened { doc: DocId },
    DocClosed { doc: DocId },
    SelectionChanged { doc: DocId },
    Run { run: RunEvent },
    ModelsChanged,
    /// The memory picture changed (a worker reported, a model moved, a worker stopped): status bar
    /// VRAM / RAM and the resident-model card.
    Memory { state: graft_engine::MemoryState },
    /// Plugins were reloaded, installed, updated or removed: node specs, categories and environments may differ.
    PluginsChanged,
    RecipesChanged,
    /// Progress of a declared model download (`download_models`).
    ModelDownload { progress: graft_registry::download::DownloadProgress },
    ApprovalRequested { req: ApprovalRequest },
    ApprovalResolved { id: String, decision: ApprovalDecision },
}
