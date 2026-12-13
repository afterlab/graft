//! Run manifest: resolved graph, seeds, model hashes, plugin versions, worker environments.
//! Absolute model paths are never written. PNG outputs embed it as iTXt `graft.manifest` plus the
//! resolved graph as `graft.graph`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const PNG_KEY_MANIFEST: &str = "graft.manifest";
pub const PNG_KEY_GRAPH: &str = "graft.graph";

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunManifest {
    /// `"graft.manifest"`.
    pub format: String,
    pub version: u32,
    pub job: String,
    pub created: String,
    pub app: AppInfo,
    /// The resolved graph (overrides applied, every seed fixed).
    pub graph: serde_json::Value,
    pub seeds: BTreeMap<String, u64>,
    pub models: Vec<graft_types::ModelRef>,
    pub plugins: Vec<PluginRecord>,
    pub workers: Vec<WorkerRecord>,
    pub outputs: Vec<OutputEntry>,
    pub timings: Timings,
    pub cache: CacheStats,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AppInfo {
    pub version: String,
    pub os: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginRecord {
    pub name: String,
    pub version: String,
    pub manifest_hash: String,
    pub code_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerRecord {
    pub env: String,
    pub python: Option<String>,
    pub torch: Option<String>,
    /// Device model name only (no host identifiers).
    pub device: Option<String>,
    pub lock_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutputEntry {
    pub node: String,
    pub port: String,
    pub index: u32,
    pub file: String,
    pub sha256: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Timings {
    pub total_ms: u64,
    pub nodes: BTreeMap<String, u64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CacheStats {
    pub hits: u32,
    pub misses: u32,
}

pub(crate) const MANIFEST_FORMAT: &str = "graft.manifest";
pub const MANIFEST_VERSION: u32 = 1;

/// Read `graft.graph` from a PNG (drop-to-restore, `graft graph from-png`).
pub fn graph_from_png(path: &std::path::Path) -> std::io::Result<Option<String>> {
    crate::png_meta::graph_from_png(path)
}

/// `<file>.graft-manifest.json` next to an output.
pub(crate) fn sidecar_path(file: &std::path::Path) -> std::path::PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".graft-manifest.json");
    std::path::PathBuf::from(name)
}

impl AppInfo {
    pub fn current() -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            os: std::env::consts::OS.to_owned(),
        }
    }
}
