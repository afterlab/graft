//! Plugin management as the app, the CLI and MCP see it: what is installed, what a reload did, and
//! the requests to install, update and remove plugins. Contract: `docs/contracts/core-api.md` §7.

use graft_registry::Severity;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Where a plugin comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PluginOrigin {
    /// Compiled into the binary (`graft.std`, `graft.flow`).
    Builtin,
    /// A plugin folder of the built-in packs or of a configured plugin folder (`GRAFT_PLUGIN_DIRS`).
    Pack,
    /// Installed by the user into the data directory (`graft plugin add`).
    User,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// Cloned from a git repository (a URL or the path of a local repository); `update` pulls.
    Git,
    /// Copied from a plain folder; `update` copies it again.
    Path,
    /// The installed folder is a link to the developer's own folder; edits show up at the next reload.
    Link,
}

/// What `plugin add` recorded about an installed plugin (`.graft-source.json` in its folder).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InstallSource {
    pub kind: SourceKind,
    /// The URL or path the plugin was installed from.
    pub location: String,
    /// The git commit installed (git sources).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// RFC 3339 time of the install or last update.
    pub installed: String,
    /// Git installs into the store (`plugins.lock`): the version asked for (`latest`, `v1.2`, a tag,
    /// a branch or a commit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// The tag the commit was chosen through.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    /// The branch the commit was chosen through.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// The fetch URL, when the git path does not imply it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Content hash of the store entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
    /// Pinned: "update" leaves it alone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
    /// Installed into the commit-addressed store (as opposed to a folder of its own).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub store: bool,
    /// The bundle whose copy of the code is used, since the repository could not be reached (since 0.1.7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
}

impl InstallSource {
    /// Where it was installed from, for people: the address of its repository, and the bundle when the code came from there.
    pub fn place(&self) -> String {
        let src = crate::gitsrc::GitSource::parse_with_url(&self.location, self.url.as_deref());
        let at = match src {
            Ok(src) if self.store => src.install_arg(),
            _ => self.location.clone(),
        };
        match &self.bundle {
            Some(bundle) => format!("the bundle {bundle}, not {at}"),
            None => at,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginEnvInfo {
    pub id: String,
    /// `ready`, `missing`, `outdated`, `syncing`, `failed` or `disabled`.
    pub state: String,
    pub group: String,
    pub python: String,
    /// Why a `failed` environment failed (the last build's error).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// A problem or note about one plugin (or about a folder that is not a plugin).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginIssue {
    pub severity: Severity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plugin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<PathBuf>,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginInfo {
    pub name: String,
    pub version: String,
    pub title: String,
    pub origin: PluginOrigin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<InstallSource>,
    /// The plugin folder (`None` for built-in plugins).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<PathBuf>,
    /// The Python environment serving it (`None` for plugins without one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<PluginEnvInfo>,
    /// Node types it provides (every version counts once).
    pub nodes: usize,
    /// False when the plugin was found but is not in use (a disabled plugin lists its reason in `issues`).
    pub active: bool,
    pub issues: Vec<PluginIssue>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReloadOptions {
    /// Only these plugins are regenerated (their manifests rebuilt); empty means every plugin. Every
    /// plugin folder is re-read either way.
    #[serde(default)]
    pub plugins: Vec<String>,
    /// Rebuild a manifest whose nodes or code changed since it was written (needs the plugin's
    /// environment); false only re-reads the manifests as they are.
    #[serde(default = "yes")]
    pub regenerate: bool,
}

fn yes() -> bool {
    true
}

impl Default for ReloadOptions {
    fn default() -> Self {
        Self {
            plugins: Vec::new(),
            regenerate: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Added,
    Updated,
    Removed,
    Unchanged,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginChange {
    pub plugin: String,
    pub change: ChangeKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ReloadReport {
    pub changes: Vec<PluginChange>,
    /// Plugins whose manifest was rebuilt from their code.
    pub regenerated: Vec<String>,
    /// Environments whose worker was stopped so the next run starts it on the new code.
    pub restarted_workers: Vec<String>,
    /// Manifest and plugin problems after the reload, per plugin.
    pub issues: Vec<PluginIssue>,
    /// Node types available now.
    pub nodes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AddPlugin {
    /// A git path (`github.com/owner/repo`, `owner/repo`, any `host/path`, optional `//subdir`), a git
    /// URL (`https://…`, `ssh://…`, `git://…`, `file://…`, `git@host:…`), the path of a git
    /// repository, or the path of a plugin folder. A trailing `@version` is read like `version`.
    pub source: String,
    /// For a plugin folder: link to it instead of copying (development).
    #[serde(default)]
    pub link: bool,
    /// Git sources: `latest` (default), `v1` / `v1.2` (newest matching tag), a tag, a branch or a commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Git sources: the exact commit the user was shown and agreed to (`resolve_plugin`). The install
    /// fails when the version no longer resolves to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// Replace an installed plugin of the same name (update, pin, a workflow's version).
    #[serde(default)]
    pub replace: bool,
    /// Pin it: "update" leaves it at this version.
    #[serde(default)]
    pub pin: bool,
    /// Who asks. The app (`ui`) and the user's own command line (`cli`) show repo, version and commit
    /// and ask before they send `commit`; any other origin (MCP) makes the engine ask the user
    /// (a headless engine denies with the command to run).
    #[serde(default = "default_origin")]
    pub origin: graft_graph::Origin,
}

fn default_origin() -> graft_graph::Origin {
    graft_graph::Origin::System
}

impl AddPlugin {
    pub fn new(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            link: false,
            version: None,
            commit: None,
            replace: false,
            pin: false,
            origin: default_origin(),
        }
    }
}

/// The result of installing, updating or removing a plugin.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginAction {
    /// The plugin after the action (`None` after a removal).
    pub plugin: Option<PluginInfo>,
    pub report: ReloadReport,
    /// Why nothing changed when the request was fine but there was nothing to do (an update of a
    /// pinned plugin or of one installed at an exact version).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}
