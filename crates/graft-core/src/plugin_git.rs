//! What the app, the CLI and MCP see of git plugin sources: the versions of a repository, what a
//! requested version resolves to, and which plugins a workflow needs that are missing or different.
//! Contract: `docs/contracts/core-api.md` §7a.

use crate::gitsrc::versions::{RemoteVersions, Resolution};
use serde::{Deserialize, Serialize};

/// `plugin_versions`: the tags and branches of a plugin's repository.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginVersions {
    /// The plugin's identity (git path plus `//subdir`).
    pub source: String,
    pub url: String,
    pub versions: RemoteVersions,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResolvePlugin {
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// What installing would install: shown to the user before they agree.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResolvedPlugin {
    /// The plugin's identity.
    pub source: String,
    /// The repository (`host/path` or the `file://` URL).
    pub repo: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subdir: Option<String>,
    pub url: String,
    pub resolution: Resolution,
    /// The commit is already in the store (installing needs no download).
    pub in_store: bool,
}

/// Why a workflow's plugin needs attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NeedState {
    /// Not installed.
    Missing,
    /// Installed at another commit (or from another source).
    Different,
}

/// One plugin a workflow records that is not installed as recorded.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginNeed {
    pub name: String,
    pub state: NeedState,
    /// `builtin`, `local` or the git identity, as the workflow records it.
    pub source: String,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
    /// What is installed now under that name (version, commit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_commit: Option<String>,
    /// The recorded commit is in the store already (no download).
    pub in_store: bool,
    /// The exact command that installs it (`None`: Graft cannot install it, e.g. a built-in plugin of
    /// a newer Graft or a local folder).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginCheck {
    pub needs: Vec<PluginNeed>,
    /// Plugins the workflow uses that are installed as recorded.
    pub satisfied: Vec<String>,
}

impl PluginCheck {
    /// The lines a command line prints for the needs: one `graft plugin add …` per plugin.
    pub fn hint(&self, workflow: Option<&str>) -> String {
        let mut out = String::new();
        for n in &self.needs {
            let what = match n.state {
                NeedState::Missing => "is not installed".to_owned(),
                NeedState::Different => format!(
                    "is installed at {} ({}), the workflow uses {}",
                    n.installed_version.as_deref().unwrap_or("?"),
                    short(n.installed_commit.as_deref()),
                    n.version
                ),
            };
            match n.source.as_str() {
                "" => out.push_str(&format!(
                    "plugin {} {what} (version {})\n",
                    n.name, n.version
                )),
                _ => out.push_str(&format!(
                    "plugin {} {what}: {} {} {}\n",
                    n.name,
                    n.address(),
                    n.version,
                    short(n.commit.as_deref())
                )),
            }
            match &n.install {
                Some(cmd) => out.push_str(&format!("  {cmd}\n")),
                None => out.push_str(&format!("  {}\n", n.why_manual())),
            }
        }
        if let Some(path) = workflow.filter(|_| self.needs.iter().any(|n| n.install.is_some())) {
            out.push_str(&format!(
                "or install everything it needs: graft plugin sync {path}\n"
            ));
        }
        out
    }
}

impl PluginNeed {
    /// Where Graft gets it from: the source, or the address the workflow records beside it when that is another one.
    pub fn address(&self) -> String {
        crate::gitsrc::GitSource::parse_with_url(&self.source, self.url.as_deref())
            .map_or_else(|_| self.source.clone(), |src| src.install_arg())
    }

    /// Why Graft cannot install it from the workflow, and what the user can do (for a need without
    /// `install`).
    pub fn why_manual(&self) -> String {
        let name = &self.name;
        match self.source.as_str() {
            "" => format!(
                "{name} has no recorded source (the workflow asks only for version {}): install it with `graft plugin add <folder or git source>`",
                self.version
            ),
            "local" => format!(
                "{name} was a plugin folder on the computer that saved the workflow: install that folder with `graft plugin add <folder>`"
            ),
            other => format!(
                "{name} records {other} without a commit Graft can install: install it with `graft plugin add {other}`"
            ),
        }
    }
}

fn short(commit: Option<&str>) -> String {
    commit.map_or_else(|| "-".to_owned(), |c| c.chars().take(12).collect())
}

/// The version "update" moves a git plugin to: its branch's newest commit, the newest tag of the
/// major or minor it asked for (`v1`, `v1.2`), else (`latest`) the newest tag or the default branch.
/// `Err` says why it stays where it is: it is pinned, or it was installed at an exact tag or commit.
pub fn update_target(
    pinned: bool,
    branch: Option<&str>,
    requested: &str,
) -> Result<String, String> {
    if pinned {
        return Err(format!(
            "it is pinned at {requested}: `graft plugin pin <name> <version>` moves the pin, `graft plugin update <name> --to <version>` unpins it"
        ));
    }
    if let Some(b) = branch {
        return Ok(b.to_owned());
    }
    let digits = requested.strip_prefix('v').unwrap_or(requested);
    let parts: Vec<&str> = digits.split('.').collect();
    if (1..=2).contains(&parts.len())
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
    {
        return Ok(requested.to_owned());
    }
    if requested.is_empty() || requested == "latest" {
        return Ok("latest".into());
    }
    Err(format!(
        "it was installed at exactly {requested}, so there is nothing newer to move to: `graft plugin update <name> --to <version>` moves it (`--to latest` follows new releases)"
    ))
}

/// `sync_plugins`: install every plugin a workflow needs, as recorded.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginSync {
    pub graph: crate::GraphSource,
    /// The app and the user's command line set this after showing the list and asking.
    #[serde(default)]
    pub approved: bool,
    #[serde(default = "system")]
    pub origin: graft_graph::Origin,
}

fn system() -> graft_graph::Origin {
    graft_graph::Origin::System
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SyncReport {
    /// The plugins installed (name, version, commit).
    pub installed: Vec<crate::PluginInfo>,
    /// Plugins that could not be installed, with why.
    pub failed: Vec<(String, String)>,
    /// What the workflow still needs afterwards.
    pub remaining: PluginCheck,
}

/// Options of `export_workflow_with`.
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExportOptions {
    /// Put the source of every git plugin the workflow uses into the bundle (`plugins/<host>/<path>@<commit>/`),
    /// so that it can be installed also when its repository cannot be reached (the app asks then).
    #[serde(default)]
    pub vendor_plugins: bool,
    /// Whether the files of the assets the workflow names go along, with their descriptions. `None`: a workflow with
    /// assets is refused, so that nobody gives away a file or leaves one out without knowing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assets: Option<bool>,
    /// With `assets: true`: the names of those whose files stay out all the same, as if it were false for them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub leave_assets: Vec<String>,
}

/// One store entry nothing uses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginGcEntry {
    /// The repository: `github.com/owner/repo`.
    pub source: String,
    pub commit: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginGcReport {
    /// The unused versions (deleted when `removed`).
    pub entries: Vec<PluginGcEntry>,
    pub bytes: u64,
    /// Store entries kept: active in `plugins.lock` or recorded by an open document.
    pub kept: usize,
    pub removed: bool,
}
