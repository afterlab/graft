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

pub const MANIFEST_FORMAT: &str = "leaxer.manifest";
pub const MANIFEST_VERSION: u32 = 1;

/// Read `leaxer.graph` from a PNG (drop-to-restore, `leaxer graph from-png`).
pub fn graph_from_png(path: &std::path::Path) -> std::io::Result<Option<String>> {
    crate::png_meta::graph_from_png(path)
}

/// `<file>.leaxer-manifest.json` next to an output.
pub fn sidecar_path(file: &std::path::Path) -> std::path::PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".leaxer-manifest.json");
    std::path::PathBuf::from(name)
}

impl AppInfo {
    pub fn current() -> Self {
        Self { version: env!("CARGO_PKG_VERSION").to_owned(), os: std::env::consts::OS.to_owned() }
    }
}

/// UTC time as RFC 3339 (`2026-12-12T10:04:05Z`), without a date library.
pub fn now_rfc3339() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}
