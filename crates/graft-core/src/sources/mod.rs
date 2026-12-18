//! Where a model the user asks for comes from: a Hugging Face repo id or link, a Civitai model version or
//! link, or any HTTPS link. [`parse`] reads what was typed or pasted; [`resolve`] asks the source what it
//! is (file names, sizes, sha256, licence, whether it is gated) without downloading it, so the app can
//! show the consent row first. [`crate::download::install`] then fetches it with Graft's downloader.
//!
//! Secrets: the Hugging Face token is sent only to huggingface.co and only for a gated or private repo;
//! the optional Civitai API key (OS keychain, [`CIVITAI_KEY_ACCOUNT`]) only to civitai.com. Neither is
//! written to a workflow, a config file, an event or a log.

mod civitai;
mod hf;
mod http;
pub mod network;
pub mod origins;
pub mod starters;
mod web;

use graft_registry::download::{DownloadError, ErrorKind};
use graft_types::LicenseInfo;
use serde::{Deserialize, Serialize};

pub use network::NetworkSettings;
pub use starters::{Starter, starters};

/// The OS-keychain entry holding the user's Civitai API key (service `graft`). Optional: most Civitai
/// downloads work without one; some creators require a signed-in download.
pub const CIVITAI_KEY_ACCOUNT: &str = "civitai-key";

/// What the user typed or pasted, read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SourceInput {
    /// `owner/name`, optionally one file in it and a revision (branch, tag or commit).
    HuggingFace {
        repo: String,
        revision: Option<String>,
        path: Option<String>,
    },
    /// One model version on Civitai.
    CivitaiVersion { version: u64 },
    /// A Civitai model page without a version: its newest version.
    CivitaiModel { model: u64 },
    /// Any other HTTPS link to one file.
    Url { url: String },
    /// The Civitai model version whose file has this sha256 (only the hash is sent).
    CivitaiHash { sha256: String },
}

/// Where the files of a resolved model come from (also the progress key's first half).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Host {
    HuggingFace,
    Civitai,
    Web,
}

impl Host {
    pub fn label(self) -> &'static str {
        match self {
            Host::HuggingFace => "huggingface",
            Host::Civitai => "civitai",
            Host::Web => "web",
        }
    }
}

/// One file to install: `<folder>/<name>` under Graft's model folder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedFile {
    /// The file name it is installed as.
    pub name: String,
    /// The ComfyUI-style subfolder (`checkpoints`, `loras`, …) that tells the registry its kind.
    pub folder: String,
    pub size: u64,
    /// Lower-case hex; `None` for a plain link (the hash is computed while it arrives).
    #[serde(default)]
    pub sha256: Option<String>,
    /// Where it is fetched from (never carries a key: the installer adds the Civitai key itself).
    pub url: String,
    /// What a workflow records as this file's download source once it is installed
    /// ([`origins`]); never carries a key or a link's query.
    #[serde(default)]
    pub origin: Option<graft_types::ModelSource>,
}

impl ResolvedFile {
    /// The path under Graft's model folder, `/` separators.
    pub fn relative(&self) -> String {
        format!("{}/{}", self.folder, self.name)
    }
}

/// A model the source described, ready for the consent row and the download.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedModel {
    /// Stable key of this download (`<host>:<what>`), for progress and Cancel.
    pub key: String,
    pub title: String,
    pub host: Host,
    /// `huggingface.co/<repo>@<commit>`, `civitai.com model 123 version 456`, or the link's host.
    pub source: String,
    /// A page for the model and its terms.
    #[serde(default)]
    pub page: Option<String>,
    #[serde(default)]
    pub license: Option<LicenseInfo>,
    /// The source wants accepted terms and a token (Hugging Face gated repos).
    #[serde(default)]
    pub gated: bool,
    pub files: Vec<ResolvedFile>,
}

impl ResolvedModel {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// What a lookup found: one model, or several files of a repo to choose from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Resolution {
    Ready {
        model: ResolvedModel,
    },
    /// A Hugging Face repo with several weight files: pick one (`input` resolves it).
    Choose {
        repo: String,
        choices: Vec<Choice>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Choice {
    pub path: String,
    pub size: u64,
    /// Resolves exactly this file.
    pub input: SourceInput,
}

/// The secrets a lookup or a download may use, read from the OS keychain by the caller.
#[derive(Clone, Default)]
pub struct Auth {
    pub hf_token: Option<String>,
    pub civitai_key: Option<String>,
}

impl std::fmt::Debug for Auth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Auth")
            .field("hf_token", &self.hf_token.as_ref().map(|_| "set"))
            .field("civitai_key", &self.civitai_key.as_ref().map(|_| "set"))
            .finish()
    }
}

/// Reads what the user typed: a Hugging Face `owner/name` (optionally `/path/to/file`), a
/// huggingface.co or Civitai link, `civitai:<version>` or a bare Civitai version number, or any
/// HTTPS link.
pub fn parse(text: &str) -> Result<SourceInput, String> {
    let t = text.trim();
    if t.is_empty() {
        return Err(
            "type a Hugging Face repo (owner/name), a Civitai link or version, or an https link"
                .into(),
        );
    }
    if let Some(v) = t.strip_prefix("civitai:") {
        return v
            .trim()
            .parse()
            .map(|version| SourceInput::CivitaiVersion { version })
            .map_err(|_| format!("{v:?} is not a Civitai version number"));
    }
    if t.bytes().all(|b| b.is_ascii_digit()) {
        return t
            .parse()
            .map(|version| SourceInput::CivitaiVersion { version })
            .map_err(|_| format!("{t:?} is not a Civitai version number"));
    }
    if t.starts_with("http://") {
        return Err("only https links are downloaded".into());
    }
    if let Some(rest) = t.strip_prefix("https://") {
        let (host_port, path_query) = rest.split_once('/').unwrap_or((rest, ""));
        let host = host_port
            .split(':')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let (path, query) = path_query.split_once('?').unwrap_or((path_query, ""));
        let path = path.split('#').next().unwrap_or("");
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        if hf::is_hf_host(&host) {
            return hf::parse_link(&parts).ok_or_else(|| {
                "a huggingface.co link names a repo: huggingface.co/<owner>/<name>".into()
            });
        }
        if civitai::is_civitai_host(&host) {
            return civitai::parse_link(&parts, query)
                .ok_or_else(|| "a Civitai link names a model (civitai.com/models/<id>) or a download (civitai.com/api/download/models/<version>)".into());
        }
        if host.is_empty() || parts.is_empty() {
            return Err("the link names no file".into());
        }
        return Ok(SourceInput::Url { url: t.to_owned() });
    }
    let parts: Vec<&str> = t.split('/').collect();
    if parts.len() >= 2 && parts[..2].iter().all(|p| hf::is_repo_part(p)) {
        let path = (parts.len() > 2).then(|| parts[2..].join("/"));
        return Ok(SourceInput::HuggingFace {
            repo: format!("{}/{}", parts[0], parts[1]),
            revision: None,
            path,
        });
    }
    Err(format!(
        "{t:?} is not a Hugging Face repo (owner/name), a Civitai link or version, or an https link"
    ))
}

/// Asks the source what `input` is (blocking; a few small HTTPS requests, no model bytes).
pub fn resolve(
    input: &SourceInput,
    net: &NetworkSettings,
    auth: &Auth,
) -> Result<Resolution, DownloadError> {
    if net.offline {
        return Err(offline_error());
    }
    match input {
        SourceInput::HuggingFace {
            repo,
            revision,
            path,
        } => hf::resolve(net, auth, repo, revision.as_deref(), path.as_deref()),
        SourceInput::CivitaiVersion { version } => civitai::resolve_version(auth, *version),
        SourceInput::CivitaiModel { model } => civitai::resolve_model(auth, *model),
        SourceInput::CivitaiHash { sha256 } => civitai::resolve_hash(auth, sha256),
        SourceInput::Url { url } => web::resolve(url),
    }
}

/// The error every network step returns while Graft is set to offline.
pub fn offline_error() -> DownloadError {
    DownloadError {
        kind: ErrorKind::Offline,
        message: "Graft is set to work offline (Preferences > Network); nothing was downloaded"
            .into(),
    }
}

/// The model folder a file goes in, from its repo path or name (the registry then reads the header).
pub fn guess_folder(path: &str) -> &'static str {
    let lower = path.to_ascii_lowercase();
    let parts: Vec<&str> = lower.split('/').collect();
    let dirs = &parts[..parts.len().saturating_sub(1)];
    let has = |names: &[&str]| dirs.iter().any(|d| names.contains(d));
    if has(&["diffusion_models", "unet", "transformer"]) {
        return "diffusion_models";
    }
    if has(&["text_encoders", "text_encoder", "clip", "text_encoder_2"]) {
        return "text_encoders";
    }
    if has(&["vae"]) {
        return "vae";
    }
    if has(&["loras", "lora"]) {
        return "loras";
    }
    if has(&["controlnet"]) {
        return "controlnet";
    }
    if has(&["upscale_models"]) {
        return "upscale_models";
    }
    if has(&["embeddings"]) {
        return "embeddings";
    }
    let name = parts.last().copied().unwrap_or_default();
    if name.contains("lora") {
        "loras"
    } else if name.contains("vae") || name == "ae.safetensors" {
        "vae"
    } else if name.ends_with(".gguf") {
        "diffusion_models"
    } else {
        "checkpoints"
    }
}

/// Weight files a repo listing offers (the rest are configs, docs, images).
pub(crate) fn is_weights(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    [".safetensors", ".sft", ".gguf", ".ckpt", ".pt", ".pth"]
        .iter()
        .any(|e| p.ends_with(e))
}

/// A file name the model folder accepts: no separators, no leading dot, not empty.
pub(crate) fn safe_name(name: &str) -> Option<String> {
    let n = name.rsplit(['/', '\\']).next().unwrap_or("").trim();
    let ok = !n.is_empty()
        && !n.starts_with('.')
        && n.len() <= 200
        && !n
            .chars()
            .any(|c| c.is_control() || matches!(c, ':' | '*' | '?' | '"' | '<' | '>' | '|'));
    ok.then(|| n.to_owned())
}
