//! uv-managed Python and environments. Short paths for MAX_PATH: `<data>/py`, `<data>/e/<8 hex>`,
//! `<data>/uvc`. Environments are grouped by `EnvironmentSpec.group`; one worker per environment.

use leaxer_types::PluginManifest;
use std::path::PathBuf;

/// Where uv comes from: `LEAXER_UV` → bundled next to the executable → `uv` on PATH (development).
#[derive(Clone, Debug)]
pub struct UvLocator {
    pub explicit: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct EnvId(pub String);

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EnvInfo {
    pub id: EnvId,
    pub dir: PathBuf,
    pub python: PathBuf,
    pub group: String,
    pub plugins: Vec<String>,
    /// blake3 of the generated lock; recorded in manifests.
    pub lock_hash: String,
    pub state: EnvState,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvState {
    Missing,
    Syncing,
    Ready,
    /// Three crashes in 60 s; the user re-enables it from the UI.
    Disabled,
    Failed { message: String },
}

pub struct EnvManager {
    pub uv: UvLocator,
    pub data_dir: PathBuf,
}

#[derive(Debug, thiserror::Error)]
pub enum EnvError {
    #[error("uv not found; set LEAXER_UV or install uv")]
    UvMissing,
    #[error("uv failed: {0}")]
    Uv(String),
    #[error("dependency conflict in group {group}: {detail}")]
    Conflict { group: String, detail: String },
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

impl EnvManager {
    pub fn new(uv: UvLocator, data_dir: PathBuf) -> Self {
        Self { uv, data_dir }
    }
    /// Plan environments for the installed Python plugins (grouping, conflicts split off).
    pub fn plan(&self, plugins: &[(PluginManifest, PathBuf)]) -> Vec<EnvInfo> {
        let _ = plugins;
        todo!("workers lane")
    }
    /// Install uv-managed Python if needed, write the aggregate project, `uv lock`, `uv sync --frozen`.
    /// Stops the environment's worker first (Windows file locks). Approval-gated when it downloads.
    pub async fn ensure(&self, env: &EnvId) -> Result<EnvInfo, EnvError> {
        let _ = env;
        todo!("workers lane")
    }
    pub fn status(&self) -> Vec<EnvInfo> {
        todo!("workers lane")
    }
}
