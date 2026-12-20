//! Agents attached to the app over MCP (`graft mcp` processes connected to its socket): who they are
//! (the client name and version from MCP `initialize`), and whether agents may attach at all
//! (Preferences > Agents and Approvals, config `[agents] allow_attach`). The IPC server registers connections here;
//! the app's status bar and Preferences read it.

use crate::util::lock;
use serde::{Deserialize, Serialize};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

/// The name the built-in assistant goes by where agents are named: history, approvals, the Log. Its origin is
/// `Mcp` with this client, so the rules for agents hold for it as they stand.
pub const ASSISTANT: &str = "Graft Assistant";

/// `[agents]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentsSection {
    /// Agents may attach to the running app (off: `graft mcp` is refused with a message naming this setting).
    #[serde(default = "yes")]
    pub allow_attach: bool,
}

fn yes() -> bool {
    true
}

impl Default for AgentsSection {
    fn default() -> Self {
        Self { allow_attach: true }
    }
}

/// One attached agent connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachedAgent {
    pub id: u64,
    /// The MCP client's name and version, once its `initialize` arrived (`claude-code`, `codex-mcp-client`, …).
    pub name: Option<String>,
    pub version: Option<String>,
}

impl AttachedAgent {
    /// "claude-code 2.1.0", or "an MCP client" before it named itself.
    pub fn label(&self) -> String {
        match (&self.name, &self.version) {
            (Some(n), Some(v)) if !v.is_empty() => format!("{n} {v}"),
            (Some(n), _) => n.clone(),
            _ => "an MCP client".to_owned(),
        }
    }
}

#[derive(Debug)]
pub struct AgentPresence {
    allow: AtomicBool,
    agents: Mutex<Vec<AttachedAgent>>,
    next: AtomicU64,
    revision: AtomicU64,
    gate: tokio::sync::watch::Sender<bool>,
}

impl AgentPresence {
    pub fn new(allow: bool) -> Self {
        Self {
            allow: AtomicBool::new(allow),
            agents: Mutex::default(),
            next: AtomicU64::new(1),
            revision: AtomicU64::new(0),
            gate: tokio::sync::watch::channel(allow).0,
        }
    }

    pub fn allows_attach(&self) -> bool {
        self.allow.load(Ordering::SeqCst)
    }

    /// Turning it off also ends the connections of agents attached now.
    pub fn set_allow_attach(&self, allow: bool) {
        self.allow.store(allow, Ordering::SeqCst);
        self.gate.send_replace(allow);
        self.bump();
    }

    /// Follows the switch (the IPC server drops agent connections when it turns off).
    pub fn watch_gate(&self) -> tokio::sync::watch::Receiver<bool> {
        self.gate.subscribe()
    }

    /// A new agent connection; returns its id.
    pub fn attach(&self) -> u64 {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        lock(&self.agents).push(AttachedAgent {
            id,
            name: None,
            version: None,
        });
        self.bump();
        id
    }

    /// The client named itself (MCP `initialize`).
    pub fn identify(&self, id: u64, name: &str, version: &str) {
        if let Some(a) = lock(&self.agents).iter_mut().find(|a| a.id == id) {
            a.name = Some(name.chars().take(80).collect());
            a.version = Some(version.chars().take(40).collect());
        }
        self.bump();
    }

    pub fn detach(&self, id: u64) {
        lock(&self.agents).retain(|a| a.id != id);
        self.bump();
    }

    /// The agents attached now, oldest first.
    pub fn list(&self) -> Vec<AttachedAgent> {
        lock(&self.agents).clone()
    }

    /// Changes with every attach, identify, detach and switch change (the UI redraws when it moves).
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::SeqCst)
    }

    fn bump(&self) {
        self.revision.fetch_add(1, Ordering::SeqCst);
    }
}
