//! What a plugin can do, read from its files without running any of it: side-effect nodes, pickle
//! model loading, network use, other programs, native libraries, its Python environment and the
//! models it offers to download. The Plugins window, `graft plugin add` and the install approval show
//! this before anything is installed, as information inside the one install question. A text scan
//! cannot prove what code does: an installed plugin runs with your permissions whatever it shows.

use graft_registry::read_manifest;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// One thing a plugin can do.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginCapability {
    /// Stable id: `side_effect`, `pickle_models`, `network`, `subprocess`, `native_code`, `environment`, `model_downloads`.
    pub id: String,
    pub title: String,
    /// What was found and where.
    pub detail: String,
    /// Worth a look before installing (shown as "unsafe").
    pub risky: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginCapabilities {
    pub name: String,
    pub version: String,
    pub commit: Option<String>,
    pub capabilities: Vec<PluginCapability>,
    /// How many Python files were read.
    pub files_read: usize,
}

impl PluginCapabilities {
    /// Something is shown as unsafe.
    pub fn needs_approval(&self) -> bool {
        self.capabilities.iter().any(|c| c.risky)
    }

    /// One line per capability (the CLI and the approval card).
    pub fn lines(&self) -> Vec<String> {
        self.capabilities
            .iter()
            .map(|c| {
                format!(
                    "{}{}: {}",
                    if c.risky { "unsafe  " } else { "        " },
                    c.title,
                    c.detail
                )
            })
            .collect()
    }
}

/// The question for `plugin_capabilities`: a plugin source and the exact commit (as `resolve_plugin` gave it).
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CapabilityRequest {
    pub source: String,
    pub commit: String,
}

/// A pattern in Python source and the capability it shows.
struct Rule {
    id: &'static str,
    title: &'static str,
    note: &'static str,
    needles: &'static [&'static str],
}

const RULES: &[Rule] = &[
    Rule {
        id: "pickle_models",
        title: "Loads pickle model files",
        note: "a pickle file can run code when it is loaded",
        needles: &["pickle.load", "pickle.Unpickler", "weights_only=False"],
    },
    Rule {
        id: "network",
        title: "Network access from node code",
        note: "node code can send and fetch data over the network",
        needles: &[
            "import requests",
            "import httpx",
            "import aiohttp",
            "import urllib",
            "from urllib",
            "import socket",
            "http.client",
            "urlopen(",
            "import websocket",
            "import ftplib",
            "import smtplib",
        ],
    },
    Rule {
        id: "subprocess",
        title: "Starts other programs",
        note: "node code can run commands with your permissions",
        needles: &[
            "import subprocess",
            "from subprocess",
            "os.system(",
            "os.popen(",
            "os.exec",
            "os.spawn",
            "pty.spawn",
        ],
    },
    Rule {
        id: "native_code",
        title: "Loads native libraries",
        note: "node code can call compiled code outside Python",
        needles: &["import ctypes", "from ctypes", "import cffi", "from cffi"],
    },
];

const MAX_FILES: usize = 4000;
const MAX_FILE_BYTES: u64 = 2 << 20;

fn python_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ty) = entry.file_type() else { continue };
        let name = entry.file_name().to_string_lossy().into_owned();
        if ty.is_dir() {
            if !matches!(
                name.as_str(),
                ".git" | "__pycache__" | ".venv" | "node_modules"
            ) {
                python_files(&entry.path(), out);
            }
        } else if ty.is_file() && name.ends_with(".py") && out.len() < MAX_FILES {
            out.push(entry.path());
        }
    }
}

/// True when the needle stands in code (not a line comment).
fn in_code(line: &str, needle: &str) -> bool {
    line.find(needle)
        .is_some_and(|at| !line[..at].contains('#'))
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// Reads the plugin folder `root` (its manifest, `pyproject.toml` and Python files) and lists what it can do.
pub(crate) fn scan_plugin(root: &Path, commit: Option<&str>) -> Result<PluginCapabilities, String> {
    let manifest = read_manifest(root).map_err(|e| format!("cannot read the manifest: {e}"))?;
    let mut capabilities = Vec::new();

    let effects: Vec<String> = manifest
        .nodes
        .iter()
        .filter(|n| n.effect.is_some())
        .map(|n| n.id.to_string())
        .collect();
    if !effects.is_empty() {
        let kinds: std::collections::BTreeSet<String> = manifest
            .nodes
            .iter()
            .filter_map(|n| n.effect.as_ref())
            .map(|e| e.kind.clone())
            .collect();
        capabilities.push(PluginCapability {
            id: "side_effect".into(),
            title: "Nodes that act outside Graft".into(),
            detail: format!(
                "{} ({}); each asks before it runs, and never runs from a cached result",
                plural(effects.len(), "node", "nodes"),
                kinds.into_iter().collect::<Vec<_>>().join(", ")
            ),
            risky: true,
        });
    }

    let mut files = Vec::new();
    python_files(root, &mut files);
    let mut hits: Vec<(usize, Vec<String>)> = RULES.iter().map(|_| (0, Vec::new())).collect();
    for file in &files {
        if std::fs::metadata(file).is_ok_and(|m| m.len() > MAX_FILE_BYTES) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(file) else {
            continue;
        };
        let rel = file
            .strip_prefix(root)
            .unwrap_or(file)
            .display()
            .to_string();
        for (i, rule) in RULES.iter().enumerate() {
            if let Some(n) = text
                .lines()
                .position(|l| rule.needles.iter().any(|needle| in_code(l, needle)))
            {
                hits[i].0 += 1;
                if hits[i].1.len() < 2 {
                    hits[i].1.push(format!("{rel}:{}", n + 1));
                }
            }
        }
    }
    for (rule, (count, places)) in RULES.iter().zip(hits) {
        if count > 0 {
            let more = if count > places.len() {
                format!(" and {} more", count - places.len())
            } else {
                String::new()
            };
            capabilities.push(PluginCapability {
                id: rule.id.into(),
                title: rule.title.into(),
                detail: format!(
                    "{}: {}{more} ({})",
                    rule.note,
                    places.join(", "),
                    plural(count, "file", "files")
                ),
                risky: true,
            });
        }
    }

    if let Some(env) = &manifest.environment {
        let deps = std::fs::read_to_string(root.join("pyproject.toml"))
            .ok()
            .and_then(|t| t.parse::<toml::Table>().ok())
            .and_then(|t| {
                t.get("project")?
                    .get("dependencies")?
                    .as_array()
                    .map(|a| a.len())
            })
            .map(|n| format!("{} listed, ", plural(n, "package", "packages")))
            .unwrap_or_default();
        capabilities.push(PluginCapability {
            id: "environment".into(),
            title: "Its own Python environment".into(),
            detail: format!("{deps}environment group {}; packages are downloaded only after you approve the environment setup", env.group),
            risky: false,
        });
    }
    if !manifest.models.is_empty() {
        capabilities.push(PluginCapability {
            id: "model_downloads".into(),
            title: "Offers model downloads".into(),
            detail: format!(
                "{}; each download shows its size, source and licence and asks first",
                plural(manifest.models.len(), "model", "models")
            ),
            risky: false,
        });
    }
    Ok(PluginCapabilities {
        name: manifest.name.to_string(),
        version: manifest.version.to_string(),
        commit: commit.map(str::to_owned),
        capabilities,
        files_read: files.len(),
    })
}
