//! Engine events: document changes from any origin plus runtime events.

use crate::{ApprovalDecision, ApprovalRequest, DocId, Preparation};
use graft_engine::RunEvent;
use graft_graph::{ChangeSet, Origin, Revision};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum EngineEvent {
    /// Agent edits appear live in the editor through this event.
    DocChanged {
        doc: DocId,
        revision: Revision,
        origin: Origin,
        label: Option<String>,
        changes: ChangeSet,
    },
    DocOpened {
        doc: DocId,
    },
    DocClosed {
        doc: DocId,
    },
    SelectionChanged {
        doc: DocId,
    },
    Run {
        run: RunEvent,
    },
    ModelsChanged,
    /// The outputs folder or the download folder is another one now.
    FoldersChanged,
    /// The memory picture changed (a worker reported, a model moved, a worker stopped): status bar
    /// VRAM / RAM and the resident-model card.
    Memory {
        state: graft_engine::MemoryState,
    },
    /// What Graft holds on the disk changed, or the queue paused for disk space or goes on (`state.paused`).
    Storage {
        state: graft_engine::StorageState,
        /// Previews that are no longer kept.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        removed: Vec<std::path::PathBuf>,
    },
    /// Outputs were marked, or lost their mark (`mark_outputs`, the Outputs panel).
    OutputsMarked {
        paths: Vec<std::path::PathBuf>,
        mark: Option<crate::OutputMark>,
    },
    /// Plugins were reloaded, installed, updated or removed: node specs, categories and environments may differ.
    PluginsChanged,
    RecipesChanged,
    /// Assets were made, changed, deleted or used, here or by another Graft on the same library. Empty: read all again.
    AssetsChanged {
        ids: Vec<graft_types::AssetId>,
    },
    /// Progress of a declared model download (`download_models`).
    ModelDownload {
        progress: graft_registry::download::DownloadProgress,
    },
    /// The work that makes a workflow ready to run went on (`prepare`): the whole card, each time.
    Preparation {
        preparation: Box<Preparation>,
    },
    ApprovalRequested {
        req: ApprovalRequest,
    },
    ApprovalResolved {
        id: String,
        decision: ApprovalDecision,
    },
}

impl EngineEvent {
    /// Progress a later event replaces (step counts, previews, log lines, memory pictures, download
    /// bytes): the only events a subscriber that fell far behind may miss. Job, node-state,
    /// document and approval events are always delivered.
    pub(crate) fn is_progress(&self) -> bool {
        match self {
            Self::Run { run } => matches!(
                run,
                RunEvent::NodeProgress { .. }
                    | RunEvent::NodePreview { .. }
                    | RunEvent::NodeImage { .. }
                    | RunEvent::Log { .. }
            ),
            Self::Memory { .. } => true,
            Self::ModelDownload { progress } => {
                progress.state == graft_registry::download::DownloadState::Downloading
                    && progress.message.is_none()
            }
            Self::Preparation { preparation } => {
                preparation.state == crate::PrepareState::Downloading
            }
            _ => false,
        }
    }
}
