//! Run manifest: resolved graph, seeds, model hashes, plugin versions, worker environments.
//! Absolute model paths are never written. PNG outputs embed it as iTXt `graft.manifest` plus the
//! resolved graph as `graft.graph`.

use graft_graph::{AssetReport, AssetSent};
use graft_types::{AssetId, FileKind, Sha256};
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
    /// The values the run was given in place of those of the workflow, by `node:port`; `graph` has them in it. Added in
    /// 0.1.6.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, serde_json::Value>,
    pub models: Vec<graft_types::ModelRef>,
    pub plugins: Vec<PluginRecord>,
    /// The assets the run used, and what the model called their files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<AssetRecord>,
    /// The texts with names of assets as the model got them; `graph` has them as they were written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompts: Vec<PromptRecord>,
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetRecord {
    pub name: String,
    pub id: AssetId,
    pub version: u32,
    /// Those that were used.
    pub files: Vec<AssetFileRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<AssetLoraRecord>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetFileRecord {
    pub label: String,
    pub kind: FileKind,
    pub sha256: Sha256,
    /// `<Picture 1>`; absent when no text calls it anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent_as: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AssetLoraRecord {
    pub name: String,
    pub sha256: Sha256,
    pub strength: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PromptRecord {
    /// The path of the node that got it, and its input.
    pub node: String,
    pub port: String,
    pub text: String,
}

/// What a report leaves in the manifest.
pub(crate) fn asset_records(report: &AssetReport) -> (Vec<AssetRecord>, Vec<PromptRecord>) {
    let mut assets: Vec<AssetRecord> = Vec::new();
    let named = report.prompts.iter().flat_map(|p| &p.names);
    let named = named
        .filter(|n| n.sent != AssetSent::Nothing)
        .map(|n| &n.asset);
    for a in named.chain(report.nodes.iter().map(|n| &n.asset)) {
        let at = assets.iter().position(|r| r.name == a.name);
        let at = at.unwrap_or_else(|| {
            assets.push(AssetRecord {
                name: a.name.clone(),
                id: a.id.clone(),
                version: a.version,
                files: Vec::new(),
                loras: Vec::new(),
            });
            assets.len() - 1
        });
        let record = &mut assets[at];
        for f in a.files.iter().filter(|f| f.used) {
            // An Asset node brings the file, and a prompt may name it too.
            let same = |r: &&mut AssetFileRecord| {
                let either = r.sent_as.is_none() || f.sent_as.is_none();
                r.label == f.label && (either || r.sent_as == f.sent_as)
            };
            match record.files.iter_mut().find(same) {
                Some(there) => there.sent_as = there.sent_as.take().or(f.sent_as.clone()),
                None => record.files.push(AssetFileRecord {
                    label: f.label.clone(),
                    kind: f.kind,
                    sha256: f.sha256.clone(),
                    sent_as: f.sent_as.clone(),
                }),
            }
        }
        for l in a.loras.iter().filter(|l| l.used) {
            let lora = AssetLoraRecord {
                name: l.name.clone(),
                sha256: l.sha256.clone(),
                strength: l.strength,
            };
            if !record.loras.contains(&lora) {
                record.loras.push(lora);
            }
        }
    }
    let prompts = report.prompts.iter().map(|p| PromptRecord {
        node: p.path.clone(),
        port: p.port.to_string(),
        text: p.sent.clone(),
    });
    (assets, prompts.collect())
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
    /// The paths of the nodes whose result was there already. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<String>,
}

pub(crate) const MANIFEST_FORMAT: &str = "graft.manifest";
pub const MANIFEST_VERSION: u32 = 1;

/// Read `graft.graph` from a PNG (drop-to-restore, `graft graph from-png`).
pub fn graph_from_png(path: &std::path::Path) -> std::io::Result<Option<String>> {
    crate::png_meta::graph_from_png(path)
}

/// `<file>.graft-manifest.json` next to an output.
pub fn sidecar_path(file: &std::path::Path) -> std::path::PathBuf {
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
