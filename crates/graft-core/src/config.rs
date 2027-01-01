//! Configuration layers, each overriding the one before: built-in defaults → user config
//! (`<config dir>/graft/config.toml`) → the development layer: the file named by `GRAFT_DEV_CONFIG`
//! (an absolute path shared by several worktrees) or else `.graft-dev/config.toml` in the working
//! directory (gitignored) → environment variables (`GRAFT_MODEL_DIRS`, `GRAFT_DATA_DIR`,
//! `GRAFT_OUTPUT_DIR`, `GRAFT_UV`, `GRAFT_PLUGIN_DIRS`). Nothing machine-specific is tracked.
//!
//! Files are TOML; tables merge key by key, every other value (including lists) is replaced by the
//! later layer. A file that exists but does not parse is an error naming it: a typo never silently
//! falls back to the defaults.

use graft_registry::{ModelRoot, RootLayout};
use graft_types::{folder, test_run};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub data_dir: PathBuf,
    pub outputs_dir: PathBuf,
    #[serde(default)]
    pub models: ModelsConfig,
    /// Plugin folders: a folder holding `graft-plugin.json`, or one holding such folders.
    #[serde(default)]
    pub plugin_dirs: Vec<PathBuf>,
    /// Extra wildcard folders, searched before `<data>/wildcards`.
    #[serde(default)]
    pub wildcard_dirs: Vec<PathBuf>,
    /// Defaults to `<data>/recipes`.
    #[serde(default)]
    pub recipes_dir: Option<PathBuf>,
    /// Where workflows are kept (default `Graft Workflows` in the user's documents, see
    /// [`Config::workflows_folder`]).
    #[serde(default)]
    pub workflows_dir: Option<PathBuf>,
    #[serde(default)]
    pub uv: Option<PathBuf>,
    #[serde(default)]
    pub workers: WorkersSection,
    #[serde(default)]
    pub preview: PreviewSection,
    #[serde(default)]
    pub cache: CacheSection,
    #[serde(default)]
    pub storage: StorageSection,
    #[serde(default)]
    pub outputs: OutputsSection,
    #[serde(default)]
    pub recovery: RecoverySection,
    #[serde(default)]
    pub media: MediaSection,
    /// `[approvals]`: Ask or Allow per kind of request (Preferences > Agents and Approvals).
    #[serde(default)]
    pub approvals: crate::ApprovalsSection,
    /// `[agents]`: whether agents may attach to the running app (Preferences > Agents and Approvals).
    #[serde(default)]
    pub agents: crate::AgentsSection,
    /// `[assistant]`: which model the built-in assistant uses, and whether it is there at all.
    #[serde(default)]
    pub assistant: AssistantSection,
    /// Plugin folders, besides `<data>/plugins`, whose manifest Graft rebuilds in the folder itself: the one
    /// `graft plugin new` just wrote. Never read from a config file.
    #[serde(skip)]
    pub manifest_in_place: Vec<PathBuf>,
    /// Read in place of this PC's saved network settings, for an engine beside the app's (tests). Never read from a
    /// config file.
    #[serde(skip)]
    pub network_file: Option<PathBuf>,
}

/// `[assistant]`. Neither `model` nor `file`: the model recommended for the card.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssistantSection {
    /// An id of the assistant's own list (`qwen3.5-9b`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// A model file of the user's own; wins over `model`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<PathBuf>,
    /// A program of the user's own answers instead of a model on the card: `claude` or `codex`. Wins over both.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Off: no button, no panel, no entry points.
    pub enabled: bool,
    /// Bytes the problems of a workflow take in what the model reads with a message. More of them are told in groups.
    pub problem_bytes: usize,
}

impl Default for AssistantSection {
    fn default() -> Self {
        Self {
            model: None,
            file: None,
            agent: None,
            enabled: true,
            problem_bytes: 1_500,
        }
    }
}

/// `[media]`: optional paths of the ffmpeg and ffprobe binaries. The app reads them; workers get
/// them as `GRAFT_FFMPEG` / `GRAFT_FFPROBE`. When unset, both look at those variables, then `PATH`
/// (control-media.md §7).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MediaSection {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffmpeg: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffprobe: Option<PathBuf>,
}

impl MediaSection {
    pub(crate) const VARS: [&str; 2] = ["GRAFT_FFMPEG", "GRAFT_FFPROBE"];

    /// Fills the paths still unset with the ffmpeg and ffprobe the setup downloaded into `bin`
    /// (`<data>/bin`), when they are there.
    pub fn with_managed(&self, bin: &std::path::Path) -> MediaSection {
        let mut out = self.clone();
        if let Some((ffmpeg, ffprobe)) = graft_workers::ffmpeg::managed(bin) {
            out.ffmpeg.get_or_insert(ffmpeg);
            out.ffprobe.get_or_insert(ffprobe);
        }
        out
    }

    /// The variables a worker process gets: the configured path, else the host's own variable.
    pub fn worker_env(&self, host: impl Fn(&str) -> Option<OsString>) -> Vec<(String, String)> {
        [
            ("GRAFT_FFMPEG", &self.ffmpeg),
            ("GRAFT_FFPROBE", &self.ffprobe),
        ]
        .into_iter()
        .filter_map(|(var, path)| {
            let value = path
                .as_ref()
                .map(|p| p.as_os_str().to_owned())
                .or_else(|| host(var).filter(|v| !v.is_empty()))?;
            Some((var.to_owned(), value.to_string_lossy().into_owned()))
        })
        .collect()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModelsConfig {
    #[serde(default)]
    pub roots: Vec<ModelRoot>,
    /// Graft's own model folder, where declared models are downloaded (default `<data>/models`). It is
    /// always one of the registry's roots.
    #[serde(default)]
    pub download_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkersSection {
    #[serde(with = "secs")]
    pub idle_timeout: Duration,
    /// `auto` | `gpu` | `model_offload` | `sequential_offload`.
    pub memory_mode: String,
    pub device_index: u32,
    /// Cap for the models kept in system memory (`WorkerSettings.ram_budget_bytes`). Not set: 60 % of the
    /// machine's RAM; 0: no cap.
    #[serde(default)]
    pub ram_budget_mb: Option<u64>,
    /// Emulated smaller card (`WorkerSettings.vram_budget_bytes`).
    #[serde(default)]
    pub vram_budget_mb: Option<u64>,
    /// `auto` | `sdpa` | `sdpa_flash` | `sdpa_efficient` | `sdpa_math` | `sage` | `flash`; workers get it as
    /// `GRAFT_ATTENTION`.
    #[serde(default = "default_attention")]
    pub attention: String,
    /// `off` | `blocks` | `full` (torch.compile); workers get it as `GRAFT_COMPILE`.
    #[serde(default = "default_compile")]
    pub compile: String,
}

fn default_attention() -> String {
    "auto".into()
}

fn default_compile() -> String {
    "off".into()
}

/// Puts `vars` into the variables of new workers in place of those named `names`; the others stay.
pub(crate) fn replace_vars(
    live: &mut Vec<(String, String)>,
    names: &[&str],
    vars: Vec<(String, String)>,
) {
    live.retain(|(k, _)| !names.contains(&k.as_str()));
    live.extend(vars);
}

impl WorkersSection {
    pub(crate) const VARS: [&str; 2] = ["GRAFT_ATTENTION", "GRAFT_COMPILE"];

    /// What the models kept in RAM may take, on a machine with `ram` bytes; `None`: no cap.
    pub fn models_ram(&self, ram: Option<u64>) -> Option<u64> {
        match self.ram_budget_mb {
            Some(0) => None,
            Some(mb) => Some(mb << 20),
            None => graft_engine::limits::models_ram(ram),
        }
    }

    /// Puts what these settings and `cache` say about memory into the settings of new workers.
    pub(crate) fn apply_memory(
        &self,
        cache: &CacheSection,
        ram: Option<u64>,
        to: &mut graft_protocol::WorkerSettings,
    ) {
        to.memory_mode = self.memory_mode.clone();
        to.ram_budget_bytes = self.models_ram(ram);
        to.ram_keep_free_bytes = Some(cache.result_limits(ram).keep_free);
    }

    /// The variables a worker gets for the attention backend and torch.compile.
    pub fn worker_env(&self) -> Vec<(String, String)> {
        vec![
            ("GRAFT_ATTENTION".into(), self.attention.clone()),
            ("GRAFT_COMPILE".into(), self.compile.clone()),
        ]
    }
}

/// `[preview]`: the step previews while a node samples.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PreviewSection {
    /// `latent_rgb` (cheap linear map) | `taesd` (tiny decoder where its weights exist) | `none`.
    pub method: String,
    /// The least time between two previews of one node.
    pub interval_ms: u32,
    /// The long side of a preview, in pixels.
    pub size: u32,
}

impl PreviewSection {
    /// What every task is told about its previews.
    pub fn spec(&self) -> graft_protocol::PreviewSpec {
        graft_protocol::PreviewSpec {
            enabled: true,
            max_side: self.size.max(32),
            min_interval_ms: self.interval_ms,
            method: self.method.clone(),
        }
    }
}

impl Default for PreviewSection {
    fn default() -> Self {
        Self {
            method: "latent_rgb".into(),
            interval_ms: 250,
            size: 320,
        }
    }
}

impl Default for WorkersSection {
    fn default() -> Self {
        Self {
            idle_timeout: Duration::from_secs(600),
            memory_mode: "auto".into(),
            device_index: 0,
            ram_budget_mb: None,
            vram_budget_mb: None,
            attention: default_attention(),
            compile: default_compile(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheSection {
    /// Disk cache bound in GB (10^9 bytes).
    pub disk_gb: u64,
    /// Memory cache bound in node entries.
    pub memory_entries: usize,
    /// RAM the results kept in memory may hold. Not set: an eighth of the machine's RAM, 1 to 16 GiB; 0:
    /// nothing is kept once its job has ended.
    #[serde(default)]
    pub memory_mb: Option<u64>,
    /// The same on the accelerator. Not set: a tenth of the card, at most 2 GiB.
    #[serde(default)]
    pub memory_vram_mb: Option<u64>,
    /// System memory left available: below it the oldest results go, then idle models. Not set: an eighth of
    /// the machine's RAM, 1 to 8 GiB; 0: not watched.
    #[serde(default)]
    pub memory_keep_free_mb: Option<u64>,
}

impl CacheSection {
    /// The bounds of the results kept in memory, on a machine with `ram` bytes.
    pub fn result_limits(&self, ram: Option<u64>) -> graft_engine::ResultLimits {
        let d = graft_engine::ResultLimits::for_ram(ram);
        let bytes = |mb: Option<u64>| mb.map(|mb| mb << 20);
        graft_engine::ResultLimits {
            entries: self.memory_entries,
            ram: bytes(self.memory_mb).unwrap_or(d.ram),
            vram: bytes(self.memory_vram_mb).or(d.vram),
            keep_free: bytes(self.memory_keep_free_mb).unwrap_or(d.keep_free),
        }
    }
}

impl Default for CacheSection {
    fn default() -> Self {
        Self {
            disk_gb: 20,
            memory_entries: 2048,
            memory_mb: None,
            memory_vram_mb: None,
            memory_keep_free_mb: None,
        }
    }
}

/// `[storage]`: the room Graft takes on the disk beside `[cache] disk_gb`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageSection {
    /// GB of temporary files (previews and what nodes pass on as files) one session keeps; the oldest go first. 0:
    /// only what is in use.
    pub temp_gb: f64,
    /// GB that stay free on the disk: below it the oldest previews go, then the oldest results of the disk cache, and
    /// when that is not enough the queue pauses. 0: not looked at.
    pub keep_free_gb: f64,
}

impl StorageSection {
    pub fn temp_bytes(&self) -> u64 {
        bytes(self.temp_gb)
    }

    pub fn keep_free_bytes(&self) -> u64 {
        bytes(self.keep_free_gb)
    }
}

/// `[outputs]`: what a run saves besides its outputs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputsSection {
    /// Write `<file>.graft-manifest.json` beside each saved output: the workflow and the settings that made it, for
    /// sharing the file and for other programs. Graft keeps the same in its own data folder either way.
    pub details_file: bool,
}

/// A negative number counts as 0.
fn bytes(gb: f64) -> u64 {
    (gb * 1e9) as u64
}

impl Default for StorageSection {
    fn default() -> Self {
        Self {
            temp_gb: 5.0,
            keep_free_gb: 10.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecoverySection {
    /// Seconds between autosaves of documents with unsaved changes (0 turns the autosave off).
    pub interval_secs: u64,
}

impl Default for RecoverySection {
    fn default() -> Self {
        Self { interval_secs: 30 }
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

/// The marker file that turns portable mode on: put it next to the executable.
pub const PORTABLE_MARKER: &str = "graft.portable";

/// The folder that holds [`PORTABLE_MARKER`]: portable mode keeps the user configuration (`config.toml`) and
/// the data folder (`data`) there instead of in the user's profile. It is the program's folder; for an
/// installed copy on Windows the one above it, where `Update.exe` is. `GRAFT_*` variables still win over it.
pub fn portable_root() -> Option<PathBuf> {
    portable_root_of(&std::env::current_exe().ok()?)
}

pub(crate) fn portable_root_of(exe: &Path) -> Option<PathBuf> {
    let dir = exe.parent()?;
    crate::program_folder::install_root(dir)
        .into_iter()
        .chain([dir])
        .find(|d| d.join(PORTABLE_MARKER).is_file())
        .map(Path::to_path_buf)
}

/// Where the layers come from. [`Layers::discover`] reads the real machine; tests and tools can build
/// one by hand.
#[derive(Clone, Debug, Default)]
pub struct Layers {
    pub user_file: Option<PathBuf>,
    pub dev_file: Option<PathBuf>,
    /// The `GRAFT_*` variables (name → value).
    pub env: BTreeMap<String, OsString>,
}

impl Layers {
    pub fn discover(cwd: &Path) -> Self {
        let env: BTreeMap<String, OsString> = std::env::vars_os()
            .filter_map(|(k, v)| {
                k.into_string()
                    .ok()
                    .filter(|k| k.starts_with("GRAFT_"))
                    .map(|k| (k, v))
            })
            .collect();
        let user_file = match portable_root() {
            Some(root) => Some(root.join("config.toml")),
            None if let Some(home) = test_run::home() => Some(home.join("config.toml")),
            None => directories::ProjectDirs::from("", "", "graft")
                .map(|d| d.config_dir().join("config.toml")),
        };
        let dev_file = match env.get("GRAFT_DEV_CONFIG").filter(|v| !v.is_empty()) {
            Some(path) => Some(PathBuf::from(path)),
            None => Some(cwd.join(".graft-dev").join("config.toml")),
        };
        Self {
            user_file,
            dev_file,
            env,
        }
    }
}

/// `Graft Workflows` in the documents of the person at this computer.
fn in_the_documents() -> Option<PathBuf> {
    let user = directories::UserDirs::new()?;
    let dir = user.document_dir().map(Path::to_path_buf);
    let dir = dir.unwrap_or_else(|| user.home_dir().join("Documents"));
    Some(dir.join("Graft Workflows"))
}

impl Config {
    /// The built-in defaults (a per-user data folder; outputs inside it).
    pub fn defaults() -> Self {
        // Windows: the local (non-roaming) AppData, since environments, caches and outputs run to many GB.
        // Portable mode: everything lives in `data` next to the executable.
        let beside = portable_root().or_else(|| test_run::home().map(Path::to_path_buf));
        let data_dir = beside.map(|r| r.join("data")).unwrap_or_else(|| {
            directories::ProjectDirs::from("", "", "graft")
                .map(|d| {
                    (if cfg!(windows) {
                        d.data_local_dir()
                    } else {
                        d.data_dir()
                    })
                    .to_path_buf()
                })
                .unwrap_or_else(|| std::env::temp_dir().join("graft"))
        });
        Self {
            outputs_dir: data_dir.join("outputs"),
            data_dir,
            models: ModelsConfig::default(),
            plugin_dirs: Vec::new(),
            wildcard_dirs: Vec::new(),
            recipes_dir: None,
            workflows_dir: None,
            uv: None,
            workers: WorkersSection::default(),
            preview: PreviewSection::default(),
            cache: CacheSection::default(),
            storage: StorageSection::default(),
            outputs: OutputsSection::default(),
            recovery: RecoverySection::default(),
            media: MediaSection::default(),
            approvals: crate::ApprovalsSection::default(),
            agents: crate::AgentsSection::default(),
            assistant: AssistantSection::default(),
            manifest_in_place: Vec::new(),
            network_file: None,
        }
    }

    /// Load all layers. `cwd` locates `.graft-dev/config.toml`.
    pub fn load(cwd: &Path) -> Result<Self, String> {
        Self::load_from(&Layers::discover(cwd)).map(|(config, _)| config)
    }

    /// Merges the layers; also returns one line per layer that took part (for logs and transcripts).
    pub fn load_from(layers: &Layers) -> Result<(Self, Vec<String>), String> {
        let mut merged =
            toml::Value::try_from(Self::defaults()).map_err(|e| format!("defaults: {e}"))?;
        let mut applied = vec!["built-in defaults".to_owned()];
        for (label, file, required) in [
            ("user config", &layers.user_file, false),
            (
                "development config",
                &layers.dev_file,
                layers.env.contains_key("GRAFT_DEV_CONFIG"),
            ),
        ] {
            let Some(path) = file else { continue };
            match std::fs::read_to_string(path) {
                Ok(text) => {
                    let layer: toml::Value = text
                        .parse()
                        .map_err(|e| format!("{label} {}: {e}", path.display()))?;
                    merge(&mut merged, layer);
                    applied.push(format!("{label} {}", path.display()));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !required => {}
                Err(e) => return Err(format!("{label} {}: {e}", path.display())),
            }
        }
        let mut config: Config = merged
            .try_into()
            .map_err(|e| format!("configuration: {e}"))?;
        config.apply_env(&layers.env, &mut applied);
        Ok((config, applied))
    }

    fn apply_env(&mut self, env: &BTreeMap<String, OsString>, applied: &mut Vec<String>) {
        let non_empty = |name: &str| env.get(name).filter(|v| !v.is_empty());
        let paths = |v: &OsString| {
            std::env::split_paths(v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect::<Vec<_>>()
        };
        let mut used = Vec::new();
        if let Some(v) = non_empty("GRAFT_DATA_DIR") {
            self.data_dir = PathBuf::from(v);
            used.push("GRAFT_DATA_DIR");
        }
        if let Some(v) = non_empty("GRAFT_OUTPUT_DIR") {
            self.outputs_dir = PathBuf::from(v);
            used.push("GRAFT_OUTPUT_DIR");
        }
        if let Some(v) = non_empty("GRAFT_UV") {
            self.uv = Some(PathBuf::from(v));
            used.push("GRAFT_UV");
        }
        if let Some(v) = non_empty("GRAFT_PLUGIN_DIRS") {
            self.plugin_dirs = paths(v);
            used.push("GRAFT_PLUGIN_DIRS");
        }
        if let Some(v) = non_empty("GRAFT_MODEL_DIRS") {
            // The list replaces the configured roots; a root the config already knows keeps its layout.
            let old = std::mem::take(&mut self.models.roots);
            self.models.roots = paths(v)
                .into_iter()
                .map(|path| {
                    old.iter()
                        .find(|r| r.path == path)
                        .cloned()
                        .unwrap_or(ModelRoot {
                            path,
                            layout: Default::default(),
                            read_only: true,
                        })
                })
                .collect();
            used.push("GRAFT_MODEL_DIRS");
        }
        if !used.is_empty() {
            applied.push(format!("environment {}", used.join(", ")));
        }
    }

    /// Where models are downloaded at the start (`LocalEngine::download_folder` is the one in use).
    pub(crate) fn download_folder(&self) -> PathBuf {
        self.models
            .download_dir
            .clone()
            .unwrap_or_else(|| self.own_models())
    }

    /// Graft's own model folder, `<data>/models`: the download folder unless another one is set.
    pub fn own_models(&self) -> PathBuf {
        self.data_dir.join("models")
    }

    /// The folders searched for models: the configured ones, then the download folder, then Graft's own one
    /// when it exists (models downloaded before another folder was set stay), then the merges folders. All in ComfyUI layout
    /// (`<kind>/…`) but the merges folders, whose files are told by their headers.
    pub(crate) fn model_roots(
        &self,
        configured: &[ModelRoot],
        download: &Path,
        merges: &[PathBuf],
    ) -> Vec<ModelRoot> {
        let mut roots = configured.to_vec();
        let own = Some(self.own_models()).filter(|d| d.is_dir());
        for dir in [Some(download.to_path_buf()), own].into_iter().flatten() {
            match roots.iter_mut().find(|r| folder::same(&r.path, &dir)) {
                Some(listed) => listed.read_only = false,
                None => roots.push(ModelRoot {
                    path: dir,
                    layout: Default::default(),
                    read_only: false,
                }),
            }
        }
        // Where Merge Checkpoints and Bake LoRAs saved to (the checkpoints are named by their headers): searched
        // like the others, listed in none of them.
        for dir in merges.iter().filter(|d| d.is_dir()) {
            if !roots.iter().any(|r| folder::same(&r.path, dir)) {
                roots.push(ModelRoot {
                    path: dir.clone(),
                    layout: RootLayout::Flat,
                    read_only: true,
                });
            }
        }
        roots
    }

    /// The recipes folder (`recipes_dir`, else `<data>/recipes`).
    pub(crate) fn recipes_folder(&self) -> PathBuf {
        self.recipes_dir
            .clone()
            .unwrap_or_else(|| self.data_dir.join("recipes"))
    }

    /// The folder workflows are saved in unless another one is chosen: `workflows_dir`, else `Graft Workflows` in
    /// the user's documents (in portable mode beside the data, in a test inside the data). Made at the first save, not here.
    pub fn workflows_folder(&self) -> PathBuf {
        self.workflows_dir
            .clone()
            .or_else(|| portable_root().map(|r| r.join("workflows")))
            .or_else(|| match test_run::home() {
                None => in_the_documents(),
                Some(_) => None,
            })
            .unwrap_or_else(|| self.data_dir.join("workflows"))
    }

    /// What the interface keeps between sessions (`<data>/ui`).
    pub fn ui_folder(&self) -> PathBuf {
        self.data_dir.join("ui")
    }

    /// Graft's own wildcard folder (`<data>/wildcards`): bank files put there are found by name.
    pub fn wildcards_folder(&self) -> PathBuf {
        self.data_dir.join("wildcards")
    }

    /// Where bank files are looked up: the configured `wildcard_dirs`, then Graft's own folder.
    pub(crate) fn wildcard_folders(&self) -> Vec<PathBuf> {
        let mut dirs = self.wildcard_dirs.clone();
        let own = self.wildcards_folder();
        if !dirs.contains(&own) {
            dirs.push(own);
        }
        dirs
    }
}

/// Tables merge recursively; anything else is replaced.
fn merge(base: &mut toml::Value, layer: toml::Value) {
    match (base, layer) {
        (toml::Value::Table(base), toml::Value::Table(layer)) => {
            for (key, value) in layer {
                match base.get_mut(&key) {
                    Some(slot) => merge(slot, value),
                    None => {
                        base.insert(key, value);
                    }
                }
            }
        }
        (slot, value) => *slot = value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graft_engine::ResultLimits;

    const GIB: u64 = 1 << 30;

    fn load(name: &str, text: &str) -> Config {
        let dir = std::env::temp_dir().join(format!("graft-config-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("config.toml");
        std::fs::write(&file, text).unwrap();
        let layers = Layers {
            user_file: Some(file),
            ..Default::default()
        };
        let (config, _) = Config::load_from(&layers).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        config
    }

    #[test]
    fn a_config_with_only_memory_entries_gets_the_default_limits() {
        let config = load("old", "[cache]\nmemory_entries = 100\n");
        let total = Some(64 * GIB);
        let limits = config.cache.result_limits(total);
        assert_eq!(
            limits,
            ResultLimits {
                entries: 100,
                ..ResultLimits::for_ram(total)
            }
        );
        assert_eq!(limits.ram, 8 * GIB);
        assert_eq!(config.cache.disk_gb, 20);
        assert_eq!(config.workers.ram_budget_mb, None);
    }

    #[test]
    fn the_room_on_the_disk_can_be_set() {
        let usual = load("no-storage", "").storage;
        let bytes = (usual.temp_bytes(), usual.keep_free_bytes());
        assert_eq!(bytes, (5_000_000_000, 10_000_000_000));
        let set = load("storage", "[storage]\ntemp_gb = 2\nkeep_free_gb = 0.5\n").storage;
        let bytes = (set.temp_bytes(), set.keep_free_bytes());
        assert_eq!(bytes, (2_000_000_000, 500_000_000));
        let none = load("storage-none", "[storage]\ntemp_gb = -1\n").storage;
        let bytes = (none.temp_bytes(), none.keep_free_bytes());
        assert_eq!(bytes, (0, 10_000_000_000));
    }

    #[test]
    fn a_details_file_beside_each_output_is_asked_for() {
        assert!(
            !load("no-details", "outputs_dir = \"/out\"\n")
                .outputs
                .details_file
        );
        let on = load("details", "[outputs]\ndetails_file = true\n");
        assert!(on.outputs.details_file);
    }

    #[test]
    fn the_workflows_folder_can_be_set() {
        let config = load("workflows", "workflows_dir = \"/shots\"\n");
        assert_eq!(config.workflows_folder(), PathBuf::from("/shots"));
        let own = in_the_documents().expect("the documents of a person");
        assert!(own.ends_with("Graft Workflows"), "{}", own.display());
    }

    #[test]
    fn a_test_cannot_reach_the_folders_of_the_person_who_runs_it() {
        let own = test_run::home().expect("this is a test");
        let config = Config::defaults();
        assert!(config.data_dir.starts_with(own) && config.outputs_dir.starts_with(own));
        assert!(config.workflows_folder().starts_with(own));
        let settings = Layers::discover(Path::new(".")).user_file;
        assert_eq!(settings, Some(own.join("config.toml")));
        let data_dir = own.join("another");
        let config = Config {
            data_dir: data_dir.clone(),
            ..config
        };
        assert_eq!(config.workflows_folder(), data_dir.join("workflows"));
    }

    #[test]
    fn the_assistants_model_can_be_set_and_is_the_recommended_one_else() {
        assert_eq!(
            load("no-assistant", "").assistant,
            AssistantSection::default()
        );
        let set = load("assistant", "[assistant]\nmodel = \"qwen3.5-4b\"\n").assistant;
        assert_eq!(
            (set.model.as_deref(), set.enabled),
            (Some("qwen3.5-4b"), true)
        );
        let off = load(
            "assistant-off",
            "[assistant]\nfile = \"/a.gguf\"\nenabled = false\n",
        );
        assert_eq!(off.assistant.file, Some(PathBuf::from("/a.gguf")));
        assert!(!off.assistant.enabled);
        assert_eq!(off.assistant.problem_bytes, 1_500);
        let less = load("assistant-less", "[assistant]\nproblem_bytes = 600\n");
        assert_eq!(less.assistant.problem_bytes, 600);
    }

    #[test]
    fn the_limits_can_be_set() {
        let text = "[cache]\nmemory_mb = 1024\nmemory_vram_mb = 0\nmemory_keep_free_mb = 3072\n";
        let limits = load("new", text).cache.result_limits(Some(64 * GIB));
        assert_eq!(
            limits,
            ResultLimits {
                entries: 2048,
                ram: GIB,
                vram: Some(0),
                keep_free: 3 * GIB,
            }
        );
    }
}
