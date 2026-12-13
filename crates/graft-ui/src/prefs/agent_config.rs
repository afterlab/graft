//! The MCP configurations Preferences > Agents offers to copy: the exact command (this executable and
//! `mcp`), the Claude Code command and `.mcp.json` entry, Codex's TOML and a generic stdio entry.
//! When this app runs with `GRAFT_DATA_DIR` set, the agent's `graft mcp` gets the same value (without it,
//! it would look for another data folder and never find this window).

use std::path::{Path, PathBuf};

pub struct AgentSetup {
    pub exe: PathBuf,
    /// Variables the agent's `graft mcp` needs to reach this app.
    pub env: Vec<(String, String)>,
}

impl AgentSetup {
    pub fn detect(data_dir: Option<&Path>) -> Self {
        let exe = graft_exe();
        let explicit = graft_types::legacy::env_var_os("GRAFT_DATA_DIR").is_some_and(|v| !v.is_empty());
        let env = match data_dir.filter(|_| explicit) {
            Some(d) => vec![("GRAFT_DATA_DIR".to_owned(), d.to_string_lossy().into_owned())],
            None => Vec::new(),
        };
        Self { exe, env }
    }

    fn exe_text(&self) -> String {
        self.exe.to_string_lossy().into_owned()
    }

    /// What a terminal runs: `[VAR=value …] <exe> mcp` (Windows: `set VAR=value &&` would differ, so the
    /// variables are listed apart there).
    pub fn command(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if !cfg!(windows) {
            parts.extend(self.env.iter().map(|(k, v)| format!("{k}={}", quote(v))));
        }
        parts.push(quote(&self.exe_text()));
        parts.push("mcp".into());
        parts.join(" ")
    }

    /// `claude mcp add graft [--env K=V …] -- <exe> mcp`.
    pub fn claude_command(&self) -> String {
        let mut s = String::from("claude mcp add graft");
        for (k, v) in &self.env {
            s.push_str(&format!(" --env {}", quote(&format!("{k}={v}"))));
        }
        s.push_str(&format!(" -- {} mcp", quote(&self.exe_text())));
        s
    }

    fn server(&self, typed: bool) -> serde_json::Value {
        let mut v = serde_json::json!({ "command": self.exe_text(), "args": ["mcp"] });
        if typed {
            v["type"] = "stdio".into();
        }
        if !self.env.is_empty() {
            v["env"] = self.env.iter().map(|(k, val)| (k.clone(), serde_json::Value::String(val.clone()))).collect::<serde_json::Map<_, _>>().into();
        }
        v
    }

    /// The `.mcp.json` form (project scope) Claude Code reads.
    pub fn claude_json(&self) -> String {
        pretty(&serde_json::json!({ "mcpServers": { "graft": self.server(true) } }))
    }

    /// Codex: `~/.codex/config.toml`.
    pub fn codex_toml(&self) -> String {
        let mut s = format!("[mcp_servers.graft]\ncommand = {}\nargs = [\"mcp\"]\n", toml_str(&self.exe_text()));
        if !self.env.is_empty() {
            let pairs: Vec<String> = self.env.iter().map(|(k, v)| format!("{k} = {}", toml_str(v))).collect();
            s.push_str(&format!("env = {{ {} }}\n", pairs.join(", ")));
        }
        s
    }

    /// The `mcpServers` entry most stdio clients read.
    pub fn generic_json(&self) -> String {
        pretty(&serde_json::json!({ "mcpServers": { "graft": self.server(false) } }))
    }
}

/// This executable when it is Graft's; else the `graft` beside it (a development launcher), else this one.
fn graft_exe() -> PathBuf {
    let me = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("graft"));
    let name = if cfg!(windows) { "graft.exe" } else { "graft" };
    if me.file_name().is_some_and(|n| n == name) {
        return me;
    }
    let dir = me.parent().map(Path::to_path_buf).unwrap_or_default();
    [dir.join(name), dir.join("..").join(name)].into_iter().find(|p| p.is_file()).map(|p| p.canonicalize().unwrap_or(p)).unwrap_or(me)
}

/// Shell quoting: single quotes on Unix, double quotes on Windows; plain when nothing needs it.
fn quote(s: &str) -> String {
    let plain = !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "/._-=:+,@%".contains(c) || (cfg!(windows) && c == '\\'));
    if plain {
        s.to_owned()
    } else if cfg!(windows) {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn toml_str(s: &str) -> String {
    toml::Value::String(s.to_owned()).to_string()
}

fn pretty(v: &serde_json::Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}
