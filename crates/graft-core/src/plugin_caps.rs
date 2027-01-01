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
            "from requests",
            "import httpx",
            "from httpx",
            "import aiohttp",
            "from aiohttp",
            "import urllib",
            "from urllib",
            "import socket",
            "from socket",
            "http.client",
            "urlopen(",
            "import websocket",
            "from websocket",
            "huggingface_hub",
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

/// The code of a plugin folder.
#[derive(Default)]
struct Code {
    python: Vec<PathBuf>,
    /// Compiled modules and libraries it brings along.
    native: Vec<PathBuf>,
    /// Something in it cannot be looked at: a folder that does not open, a link, a file past the limits.
    unread: bool,
}

impl Code {
    fn of(root: &Path) -> Self {
        let mut code = Self::default();
        code.walk(root);
        code
    }

    fn walk(&mut self, root: &Path) {
        let Ok(entries) = std::fs::read_dir(root) else {
            self.unread = true;
            return;
        };
        for entry in entries {
            let Ok((entry, ty)) = entry.and_then(|e| e.file_type().map(|ty| (e, ty))) else {
                self.unread = true;
                continue;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let ends = |endings: &[&str]| endings.iter().any(|e| name.ends_with(e));
            if ty.is_dir() {
                if !matches!(
                    name.as_str(),
                    ".git" | "__pycache__" | ".venv" | "node_modules"
                ) {
                    self.walk(&entry.path());
                }
            } else if ty.is_symlink() {
                self.unread = true;
            } else if ends(&[".py"]) {
                match self.python.len() < MAX_FILES {
                    true => self.python.push(entry.path()),
                    false => self.unread = true,
                }
            } else if ends(&[".so", ".pyd", ".dll", ".dylib"]) {
                self.native.push(entry.path());
            }
        }
    }

    /// The text of each Python file that can be read, with its path in the plugin.
    fn texts(&mut self, root: &Path) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for file in &self.python {
            let small = std::fs::metadata(file).is_ok_and(|m| m.len() <= MAX_FILE_BYTES);
            match small.then(|| std::fs::read_to_string(file)) {
                Some(Ok(text)) => out.push((within(root, file), text)),
                _ => self.unread = true,
            }
        }
        out
    }
}

fn within(root: &Path, file: &Path) -> String {
    let rel = file.strip_prefix(root).unwrap_or(file);
    rel.display().to_string()
}

/// The first line of `text` that shows what `rule` looks for, from 1.
fn shows(rule: &Rule, text: &str) -> Option<usize> {
    let found = |l: &str| rule.needles.iter().any(|needle| in_code(l, needle));
    text.lines().position(found).map(|n| n + 1)
}

/// Why the nodes of the plugin in `root` may send something or start something that does: for a run that holds
/// requests. None: nothing in its code shows it.
pub(crate) fn may_reach(root: &Path) -> Option<String> {
    let mut code = Code::of(root);
    let texts = code.texts(root);
    for (id, what) in [
        ("network", "can reach the network"),
        ("subprocess", "can start other programs"),
        ("native_code", "can call compiled code"),
    ] {
        let rule = RULES.iter().find(|r| r.id == id)?;
        if let Some((rel, line)) = (texts.iter()).find_map(|(rel, t)| Some((rel, shows(rule, t)?)))
        {
            return Some(format!("{what} ({rel}:{line})"));
        }
    }
    if let Some(file) = code.native.first() {
        return Some(format!("brings compiled code ({})", within(root, file)));
    }
    (code.unread || texts.is_empty()).then(|| "has code that Graft could not look at".to_owned())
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

    let mut code = Code::of(root);
    let mut hits: Vec<(usize, Vec<String>)> = RULES.iter().map(|_| (0, Vec::new())).collect();
    for (rel, text) in code.texts(root) {
        for (i, rule) in RULES.iter().enumerate() {
            if let Some(line) = shows(rule, &text) {
                hits[i].0 += 1;
                if hits[i].1.len() < 2 {
                    hits[i].1.push(format!("{rel}:{line}"));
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
        files_read: code.python.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn why(files: &[(&str, &str)]) -> Option<String> {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("graft-caps-{}-{n}", std::process::id()));
        for (path, text) in files {
            let path = dir.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        let why = may_reach(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        why
    }

    #[test]
    fn what_a_plugin_may_reach_is_told_with_its_place() {
        let of = |code| why(&[("src/a/__init__.py", ""), ("src/a/nodes.py", code)]);
        for (code, says) in [
            ("import graft\nimport requests\n", "network"),
            ("from httpx import get\n", "network"),
            ("def run():\n    import socket\n", "network"),
            ("from huggingface_hub import hf_hub_download\n", "network"),
            ("x = 1\nimport subprocess\n", "other programs"),
            ("import os\nos.system('x')\n", "other programs"),
            ("import ctypes\n", "compiled code"),
        ] {
            let why = of(code).unwrap_or_else(|| panic!("{code}"));
            assert!(why.contains(says) && why.contains("nodes.py:"), "{why}");
        }
        assert_eq!(of("import graft\nimport torch\n# import requests\n"), None);
    }

    #[test]
    fn a_plugin_that_cannot_be_looked_at_is_not_trusted() {
        let plain = ("nodes.py", "import graft\n");
        assert!(
            why(&[plain, ("lib/fast.so", "")])
                .unwrap()
                .contains("fast.so")
        );
        let could_not = "could not look at";
        assert!(
            why(&[("readme.md", "")]).unwrap().contains(could_not),
            "no Python code"
        );
        let long = "x = 1\n".repeat(400_000);
        assert!(
            why(&[plain, ("big.py", &long)])
                .unwrap()
                .contains(could_not)
        );
        assert!(
            may_reach(Path::new("/nowhere/at/all"))
                .unwrap()
                .contains(could_not)
        );
        assert_eq!(why(&[plain]), None);
    }
}
