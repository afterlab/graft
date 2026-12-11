//! Engine events: document changes from any origin plus runtime events.

use crate::{ApprovalDecision, ApprovalRequest, DocId};
use leaxer_engine::RunEvent;
use leaxer_graph::{ChangeSet, Origin, Revision};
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
    RecipesChanged,
    ApprovalRequested { req: ApprovalRequest },
    ApprovalResolved { id: String, decision: ApprovalDecision },
}
