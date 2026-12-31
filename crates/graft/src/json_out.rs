//! What the commands print as JSON (`--json`, and `nodes describe`), each with its type. Scripts read these fields, so
//! `tools/freeze.py` holds their schemas to the promise of 0.1.x: fields and values are added, never taken away.

use graft_core::{
    DeclaredModelInfo, EngineEvent, PluginInfo, PluginVersions, ReloadReport, StorageState,
    VariableInfo,
};
use graft_graph::Diagnostics;
use graft_registry::{ModelEntry, NodeSummary, download::DownloadProgress};
use graft_types::{Asset, AssetFileState, AssetList, AssetUse, NodeSpec};
use serde::Serialize;

/// One JSON text on one line, for output that is a stream of them.
fn line<T: Serialize>(value: &T) {
    println!("{}", serde_json::to_string(value).unwrap_or_default());
}

fn pretty<T: Serialize>(value: &T) {
    println!(
        "{}",
        serde_json::to_string_pretty(value).unwrap_or_default()
    );
}

macro_rules! outputs {
    ($($name:ident = $command:literal, $form:ident<$ty:ty>;)*) => {
        $(#[allow(clippy::ptr_arg)]
        pub fn $name(value: &$ty) {
            $form(value);
        })*

        /// Command → the schema of what it prints, for `examples/surface.rs`.
        #[allow(dead_code)]
        pub fn schemas() -> Vec<(&'static str, schemars::Schema)> {
            vec![$(($command, schema::<$ty>())),*]
        }
    };
}

outputs! {
    run = "graft run --json", line<EngineEvent>;
    validate = "graft validate --json", line<Diagnostics>;
    nodes_list = "graft nodes list --json", pretty<Vec<NodeSummary>>;
    nodes_describe = "graft nodes describe", pretty<NodeSpec>;
    models_list = "graft models list --json", pretty<Vec<ModelEntry>>;
    models_declared = "graft models declared --json", pretty<Vec<DeclaredModelInfo>>;
    models_download = "graft models download --json", line<DownloadProgress>;
    vars_list = "graft vars list --json", pretty<Vec<VariableInfo>>;
    env_status = "graft env status --json", pretty<EnvStatus>;
    env_plan = "graft env plan --json", pretty<EnvPlan>;
    assets_list = "graft assets list --json", pretty<AssetList>;
    assets_show = "graft assets show --json", pretty<AssetShown>;
    storage_status = "graft storage status --json", pretty<StorageState>;
    plugin_list = "graft plugin list --json", pretty<Vec<PluginInfo>>;
    plugin_versions = "graft plugin versions --json", pretty<PluginVersions>;
    plugin_reload = "graft plugin reload --json", pretty<ReloadReport>;
}

#[allow(dead_code)]
pub fn schema<T: schemars::JsonSchema>() -> schemars::Schema {
    schemars::generate::SchemaSettings::draft2020_12()
        .for_serialize()
        .into_generator()
        .into_root_schema_for::<T>()
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct AssetShown {
    pub asset: Asset,
    /// The files of its newest version and where they are.
    pub files: Vec<AssetFileState>,
    /// The workflows that use it.
    pub used_by: Vec<AssetUse>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct EnvStatus {
    pub environments: Vec<EnvEntry>,
    pub turned_off: Vec<TurnedOff>,
    /// Environments nothing uses any more, which `graft env gc` removes.
    pub old: Vec<OldEntry>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct OldEntry {
    pub id: String,
    pub path: std::path::PathBuf,
    /// The size of its files. Removing it frees at most this: files shared with uv's cache stay there.
    pub bytes: u64,
    /// The names of the plugins it was built for.
    pub plugins: Vec<String>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct EnvEntry {
    pub id: String,
    /// `missing`, `syncing`, `ready`, `outdated`, `disabled` or `failed`.
    pub state: String,
    /// What went wrong, when the state is `failed`.
    pub error: Option<String>,
    /// The interpreter.
    pub python: std::path::PathBuf,
    pub python_version: String,
    pub group: String,
    /// The PyTorch build it was made with (`cu130`, `cpu`).
    pub torch_index: Option<String>,
    pub plugins: Vec<NamedVersion>,
    pub notes: Vec<String>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct NamedVersion {
    pub name: String,
    pub version: String,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct TurnedOff {
    pub name: String,
    pub version: String,
    pub reason: String,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct EnvPlan {
    /// Nothing to download or build.
    pub ready: bool,
    pub download_bytes: u64,
    pub disk_needed: u64,
    pub disk_free: Option<u64>,
    pub disk_path: std::path::PathBuf,
    pub steps: Vec<EnvStep>,
    pub warnings: Vec<String>,
    pub notes: Vec<String>,
    /// Whether an ffmpeg was found, which video and audio nodes need.
    pub ffmpeg: bool,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct EnvStep {
    /// `uv`, `python`, `torch`, `packages` or `install`.
    pub step: String,
    pub title: String,
    pub detail: String,
    pub bytes: u64,
    /// `false`: the size is an estimate.
    pub exact: bool,
    /// `false`: it is there already.
    pub needed: bool,
}
