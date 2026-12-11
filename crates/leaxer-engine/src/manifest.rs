//! Run manifest: resolved graph, seeds, model hashes, plugin versions, worker environments.
//! Absolute model paths are never written. PNG outputs embed it as iTXt `leaxer.manifest` plus the
//! resolved graph as `leaxer.graph`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const PNG_KEY_MANIFEST: &str = "leaxer.manifest";
pub const PNG_KEY_GRAPH: &str = "leaxer.graph";

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunManifest {
    /// `"leaxer.manifest"`.
    pub format: String,
    pub version: u32,
    pub job: String,
    pub created: String,
    pub app: AppInfo,
    /// The resolved graph (overrides applied, every seed fixed).
    pub graph: serde_json::Value,
    pub seeds: BTreeMap<String, u64>,
    pub models: Vec<leaxer_types::ModelRef>,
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

/// Read `leaxer.graph` from a PNG (drop-to-restore, `leaxer graph from-png`).
pub fn graph_from_png(path: &std::path::Path) -> std::io::Result<Option<String>> {
    let _ = path;
    todo!("core lane: PNG iTXt reader")
}
