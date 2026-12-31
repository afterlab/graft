//! Declared model downloads at the API level (`docs/contracts/core-api.md` §8): what plugins declare,
//! whether it is installed, and a download request with its outcome. Progress streams as
//! `EngineEvent::ModelDownload`.

use crate::ApprovalGrant;
use graft_graph::Origin;
use graft_registry::download::{DownloadError, DownloadPlan};
use graft_types::{DeclaredModel, Sha256};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// The OS-keychain entry holding the user's Hugging Face token (service `graft`). Used only for gated
/// models, sent only to huggingface.co, never written to a workflow, a config file or a log.
pub const HF_TOKEN_ACCOUNT: &str = "huggingface-token";

/// One model a loaded plugin declares.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeclaredModelInfo {
    pub plugin: String,
    pub model: DeclaredModel,
    /// Registry name once installed (`<kind>/<plugin>/<id>`).
    pub name: String,
    /// The content hash the installed model has (computed from the declared files).
    pub digest: Sha256,
    /// The registry name of the installed copy, when there is one.
    #[serde(default)]
    pub installed: Option<String>,
    /// A download of it is running now.
    #[serde(default)]
    pub downloading: bool,
    /// Sizes, what is left, free space, source and licence.
    pub plan: DownloadPlan,
    /// The id of the library card it is a version or an extra of (added in 0.1.5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelDownloadRequest {
    pub plugin: String,
    /// One model id; `None`: every model the plugin declares that is not installed.
    #[serde(default)]
    pub model: Option<String>,
    pub origin: Origin,
    /// Consent from the user's own CLI invocation (`graft models download` after its prompt). Honoured
    /// only when `origin` is `Cli`; never persisted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<ApprovalGrant>,
    /// The app showed the model (size, source, licence) and the user clicked Download: that click is
    /// the consent. Honoured only when `origin` is `Ui`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub asked: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DownloadOutcome {
    pub plugin: String,
    pub model: String,
    pub name: String,
    /// Installed path (host).
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// It was installed already.
    #[serde(default)]
    pub skipped: bool,
    #[serde(default)]
    pub error: Option<DownloadError>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelDownloadReport {
    pub outcomes: Vec<DownloadOutcome>,
}

impl ModelDownloadReport {
    pub fn failed(&self) -> bool {
        self.outcomes.iter().any(|o| o.error.is_some())
    }
}
