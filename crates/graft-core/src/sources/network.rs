//! Network settings (Preferences > Network and privacy): work offline, check for app updates, a Hugging
//! Face mirror and a Python package index mirror. Kept in `network.toml` in Graft's data folder (the
//! `GRAFT_DATA_DIR` folder, else the per-user default), read at start-up and whenever a download starts.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NetworkSettings {
    /// Graft downloads nothing: model installs and lookups refuse, update checks stop, and Python
    /// environment setup runs uv offline (from the next start).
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
        let path = settings_path();
        match std::fs::read_to_string(&path) {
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

    /// The variables child processes (uv, workers) get from these settings: `HF_ENDPOINT`,
    /// `UV_DEFAULT_INDEX`, and `UV_OFFLINE` while offline.
    pub fn child_env(&self) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        if let Some(ep) = self.hf_endpoint.as_deref().filter(|e| !e.trim().is_empty()) {
            out.push(("HF_ENDPOINT", ep.trim().trim_end_matches('/').to_owned()));
        }
        if let Some(ix) = self.pypi_index.as_deref().filter(|e| !e.trim().is_empty()) {
            out.push(("UV_DEFAULT_INDEX", ix.trim().to_owned()));
        }
        if self.offline {
            out.push(("UV_OFFLINE", "1".to_owned()));
        }
        out
    }

    /// Puts [`Self::child_env`] into this process's environment, so every uv and worker process
    /// started afterwards inherits it. Call once at start-up, before the engine starts processes.
    pub fn apply_to_process(&self) {
        for (k, v) in self.child_env() {
            if std::env::var_os(k).is_some() {
                // A variable the user set outside Graft wins.
                continue;
            }
            // SAFETY: called once at start-up from the UI thread, before the engine or any worker
            // thread reads the environment (the same pattern as the installer's GRAFT_PYTHON_ROOT).
            unsafe { std::env::set_var(k, v) };
        }
    }
}
