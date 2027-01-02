//! What memory and disks hold and what can be freed, in one answer (contract: core-api.md §12). Added in 0.1.6.

use graft_engine::MemUse;
use graft_graph::Origin;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryAsk {
    /// Names of loaded models, `all` (every model not in use) or `results`. Empty: only tells. A name that fits no
    /// loaded model refuses all.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub free: Vec<String>,
    /// An agent's call asks the user first when runs of theirs wait.
    pub origin: Origin,
}

fn is_none_left(n: &usize) -> bool {
    *n == 0
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemoryReport {
    /// None without a card Graft can ask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<CardUse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram: Option<MemUse>,
    pub disks: Vec<DiskUse>,
    pub models: Vec<LoadedModel>,
    /// Loaded models left out of `models`, the smallest ones, where an answer has to be short.
    #[serde(default, skip_serializing_if = "is_none_left")]
    pub more_models: usize,
    pub results: KeptResults,
    /// What this call freed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freed: Option<Freed>,
}

/// The graphics card. What the driver does not tell is missing, not zero.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CardUse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub vram: MemUse,
    /// How busy it is, in percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub busy: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub celsius: Option<i16>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DiskUse {
    pub holds: DiskHolds,
    pub path: PathBuf,
    pub free: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DiskHolds {
    Outputs,
    Models,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LoadedModel {
    pub name: String,
    pub bytes: u64,
    /// `gpu`, `cpu` or `mmap` (read from its file again when it is used).
    pub tier: graft_protocol::Tier,
    /// A node uses it now: it stays.
    pub in_use: bool,
}

/// Results kept for the next run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct KeptResults {
    pub count: usize,
    pub ram_bytes: u64,
    pub vram_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Freed {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    pub results: usize,
    pub bytes: u64,
    /// Models that stayed because a run uses them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub in_use: Vec<String>,
}
