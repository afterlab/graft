//! Configuration layers, each overriding the one before: built-in defaults → user config
//! (`<config dir>/leaxer/config.toml`) → the development layer: the file named by `LEAXER_DEV_CONFIG`
//! (an absolute path shared by several worktrees) or else `.leaxer-dev/config.toml` in the working
//! directory (gitignored) → environment variables (`LEAXER_MODEL_DIRS`, `LEAXER_DATA_DIR`,
//! `LEAXER_OUTPUT_DIR`, `LEAXER_UV`, `LEAXER_PLUGIN_DIRS`). Nothing machine-specific is tracked.

use leaxer_registry::ModelRoot;
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, time::Duration};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub data_dir: PathBuf,
    pub outputs_dir: PathBuf,
    #[serde(default)]
    pub models: ModelsConfig,
    #[serde(default)]
    pub plugin_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub wildcard_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub recipes_dir: Option<PathBuf>,
    #[serde(default)]
    pub uv: Option<PathBuf>,
    #[serde(default)]
    pub workers: WorkersSection,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModelsConfig {
    #[serde(default)]
    pub roots: Vec<ModelRoot>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkersSection {
    #[serde(with = "secs")]
    pub idle_timeout: Duration,
    /// `auto` | `gpu` | `model_offload` | `sequential_offload`.
    pub memory_mode: String,
    pub device_index: u32,
}

impl Default for WorkersSection {
    fn default() -> Self {
        Self { idle_timeout: Duration::from_secs(600), memory_mode: "auto".into(), device_index: 0 }
    }
}

mod secs {
    use std::time::Duration;
    pub fn serialize<S: serde::Serializer>(d: &Duration, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(d.as_secs())
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Duration, D::Error> {
        Ok(Duration::from_secs(serde::Deserialize::deserialize(d)?))
    }
}

impl Config {
    /// Load all layers. `cwd` locates `.leaxer-dev/config.toml`.
    pub fn load(cwd: &std::path::Path) -> Result<Self, String> {
        let _ = cwd;
        todo!("core lane: config layering")
    }
}
