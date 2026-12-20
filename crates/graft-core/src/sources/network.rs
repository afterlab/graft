//! Network settings (Preferences > Network): work offline, check for app updates, a Hugging
//! Face mirror and a Python package index mirror. Kept in `network.toml` in Graft's data folder (the
//! `GRAFT_DATA_DIR` folder, else the per-user default), read at start-up and whenever a download starts.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NetworkSettings {
    /// Graft downloads nothing: model installs and lookups refuse, update checks stop, and Python
    /// environment setup runs uv offline.
    pub offline: bool,
    /// Look for a newer Graft release in the background.
    pub check_updates: bool,
    /// A Hugging Face mirror (`HF_ENDPOINT`); empty: huggingface.co.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_endpoint: Option<String>,
    /// A Python package index mirror for environment setup (uv's default index); empty: pypi.org.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pypi_index: Option<String>,
}

impl Default for NetworkSettings {
    fn default() -> Self {
        Self {
            offline: false,
            check_updates: true,
            hf_endpoint: None,
            pypi_index: None,
        }
    }
}

/// `network.toml` in Graft's data folder.
pub fn settings_path() -> PathBuf {
    let dir = std::env::var_os("GRAFT_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::Config::defaults().data_dir);
    dir.join("network.toml")
}

/// A mirror URL as stored: trimmed, without a trailing `/`; it must be http(s).
pub fn check_url(text: &str) -> Result<Option<String>, String> {
    let t = text.trim().trim_end_matches('/');
    if t.is_empty() {
        return Ok(None);
    }
    if !(t.starts_with("https://") || t.starts_with("http://")) || t.contains(char::is_whitespace) {
        return Err(format!("{t:?} is not an http(s) address"));
    }
    Ok(Some(t.to_owned()))
}

impl NetworkSettings {
    /// The saved settings; the defaults when there is no file or it cannot be read.
    pub fn load() -> Self {
        Self::load_from(&settings_path())
    }

    pub fn load_from(path: &std::path::Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                tracing::warn!(
                    "{}: {e}; using the default network settings",
                    path.display()
                );
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = settings_path();
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let text = toml::to_string(self).map_err(std::io::Error::other)?;
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, text)?;
        graft_types::fs_util::rename(&tmp, &path)
    }

    /// The Hugging Face endpoint Graft's lookups and downloads use.
    pub fn hf_endpoint(&self) -> String {
        self.hf_endpoint
            .as_deref()
            .map(|e| e.trim().trim_end_matches('/'))
            .filter(|e| !e.is_empty())
            .unwrap_or(DEFAULT_HF_ENDPOINT)
            .to_owned()
    }

    /// Background update checks are allowed (on, and not offline).
    pub fn updates_allowed(&self) -> bool {
        self.check_updates && !self.offline
    }

    /// `HF_ENDPOINT` for the workers.
    pub fn worker_env(&self) -> Vec<(&'static str, String)> {
        let mirror = self.hf_endpoint.as_deref().map(str::trim);
        mirror
            .filter(|e| !e.is_empty())
            .map(|e| ("HF_ENDPOINT", e.trim_end_matches('/').to_owned()))
            .into_iter()
            .collect()
    }

    /// `UV_DEFAULT_INDEX`, and `UV_OFFLINE` while offline, for uv.
    pub fn uv_env(&self) -> Vec<(&'static str, String)> {
        let index = self.pypi_index.as_deref().map(str::trim);
        let index = index.filter(|e| !e.is_empty());
        let offline = self.offline.then(|| ("UV_OFFLINE", "1".to_owned()));
        index
            .map(|ix| ("UV_DEFAULT_INDEX", ix.to_owned()))
            .into_iter()
            .chain(offline)
            .collect()
    }
}
